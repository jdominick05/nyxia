use std::ffi::c_void;
use std::mem::{offset_of, size_of};
use std::sync::Mutex;

use nyxia_hle::ExportRegistry;
use nyxia_hle::dstorage::{E_NOTIMPL, IID_IUNKNOWN};
use nyxia_hle::gdk::{
    E_HANDLE, E_INVALIDARG, E_NOINTERFACE, E_POINTER, IID_XSTORE_DURABLES, IID_XSTORE_PROVIDER,
    IN_APP_OFFER_TOKEN_MAX_SIZE, IXStoreProviderVtbl, PROVIDER_XSTORE, S_OK, SKU_ID_SIZE,
    STORE_SKU_ID_SIZE, TRIAL_UNIQUE_ID_MAX_SIZE, XAsyncBlock, XPACKAGE_IDENTIFIER_MAX_LENGTH,
    XSTORE_OFFLINE_LICENSE_EXPIRATION, XSTORE_OFFLINE_SKU_STORE_ID, XStoreAddonLicense,
    XStoreCanAcquireLicenseResult, XStoreContextHandle, XStoreGameLicense, XStoreLicenseHandle,
    XStorePackageUpdate, XStoreProductQueryHandle, XUserHandle, register_gdk_exports,
    win64_query_api_impl, win64_xasync_get_result_size, win64_xstore_close_context_handle,
    win64_xstore_close_license_handle, win64_xstore_close_products_query_handle,
    win64_xstore_create_context, win64_xstore_is_license_valid, win64_xuser_add_async,
    win64_xuser_add_result, win64_xuser_close_handle,
};
use nyxia_hle::pe::ImportSymbol;

#[repr(C)]
struct ComObject<V> {
    lp_vtbl: *const V,
}

static TRACE_LOCK: Mutex<()> = Mutex::new(());

fn unknown_guid() -> [u8; 16] {
    [
        0x78, 0x56, 0x34, 0x12, 0xBC, 0x9A, 0xF0, 0xDE, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
        0x88,
    ]
}

fn new_signed_in_user() -> XUserHandle {
    let mut block = XAsyncBlock::default();
    let mut user: XUserHandle = std::ptr::null_mut();
    unsafe {
        assert_eq!(win64_xuser_add_async(0, &mut block), S_OK);
        assert_eq!(win64_xuser_add_result(&mut block, &mut user), S_OK);
    }
    assert!(!user.is_null());
    user
}

fn dummy_callback() -> *const c_void {
    0x1000usize as *const c_void
}

#[test]
fn xstore_struct_layouts_match_gdk_abi() {
    assert_eq!(STORE_SKU_ID_SIZE, 18);
    assert_eq!(TRIAL_UNIQUE_ID_MAX_SIZE, 64);
    assert_eq!(IN_APP_OFFER_TOKEN_MAX_SIZE, 64);
    assert_eq!(XPACKAGE_IDENTIFIER_MAX_LENGTH, 33);
    assert_eq!(SKU_ID_SIZE, 5);

    // XStoreGameLicense: sku_store_id(0..18), 4 bools(18..22), pad(22..24),
    // trial_time_remaining_in_seconds(24..28), trial_unique_id(28..92),
    // pad(92..96), expiration_date(96..104).
    assert_eq!(size_of::<XStoreGameLicense>(), 104);
    assert_eq!(offset_of!(XStoreGameLicense, sku_store_id), 0);
    assert_eq!(offset_of!(XStoreGameLicense, is_active), 18);
    assert_eq!(
        offset_of!(XStoreGameLicense, is_trial_owned_by_this_user),
        19
    );
    assert_eq!(offset_of!(XStoreGameLicense, is_disc_license), 20);
    assert_eq!(offset_of!(XStoreGameLicense, is_trial), 21);
    assert_eq!(
        offset_of!(XStoreGameLicense, trial_time_remaining_in_seconds),
        24
    );
    assert_eq!(offset_of!(XStoreGameLicense, trial_unique_id), 28);
    assert_eq!(offset_of!(XStoreGameLicense, expiration_date), 96);

    // XStoreAddonLicense: sku_store_id(0..18), in_app_offer_token(18..82),
    // is_active(82), pad(83..88), expiration_date(88..96).
    assert_eq!(size_of::<XStoreAddonLicense>(), 96);
    assert_eq!(offset_of!(XStoreAddonLicense, sku_store_id), 0);
    assert_eq!(offset_of!(XStoreAddonLicense, in_app_offer_token), 18);
    assert_eq!(offset_of!(XStoreAddonLicense, is_active), 82);
    assert_eq!(offset_of!(XStoreAddonLicense, expiration_date), 88);

    // XStorePackageUpdate: package_identifier(0..33), is_mandatory(33).
    assert_eq!(size_of::<XStorePackageUpdate>(), 34);
    assert_eq!(offset_of!(XStorePackageUpdate, package_identifier), 0);
    assert_eq!(offset_of!(XStorePackageUpdate, is_mandatory), 33);

    // XStoreCanAcquireLicenseResult: licensable_sku(0..5), pad(5..8), status(8..12).
    assert_eq!(size_of::<XStoreCanAcquireLicenseResult>(), 12);
    assert_eq!(offset_of!(XStoreCanAcquireLicenseResult, licensable_sku), 0);
    assert_eq!(offset_of!(XStoreCanAcquireLicenseResult, status), 8);
}

#[test]
fn xstore_vtbl_slots_match_win64_com_offsets() {
    assert_eq!(size_of::<IXStoreProviderVtbl>(), 76 * size_of::<usize>());
    assert_eq!(offset_of!(IXStoreProviderVtbl, query_interface), 0x00);
    assert_eq!(offset_of!(IXStoreProviderVtbl, add_ref), 0x08);
    assert_eq!(offset_of!(IXStoreProviderVtbl, release), 0x10);
    assert_eq!(offset_of!(IXStoreProviderVtbl, create_context), 3 * 8);
    assert_eq!(offset_of!(IXStoreProviderVtbl, close_context_handle), 4 * 8);
    assert_eq!(
        offset_of!(IXStoreProviderVtbl, query_associated_products_async),
        5 * 8
    );
    assert_eq!(
        offset_of!(IXStoreProviderVtbl, query_associated_products_result),
        6 * 8
    );
    assert_eq!(
        offset_of!(IXStoreProviderVtbl, query_entitled_products_async),
        9 * 8
    );
    assert_eq!(
        offset_of!(IXStoreProviderVtbl, query_entitled_products_result),
        10 * 8
    );
    assert_eq!(
        offset_of!(IXStoreProviderVtbl, enumerate_products_query),
        15 * 8
    );
    assert_eq!(
        offset_of!(IXStoreProviderVtbl, products_query_has_more_pages),
        16 * 8
    );
    assert_eq!(
        offset_of!(IXStoreProviderVtbl, products_query_next_page_async),
        17 * 8
    );
    assert_eq!(
        offset_of!(IXStoreProviderVtbl, products_query_next_page_result),
        18 * 8
    );
    assert_eq!(
        offset_of!(IXStoreProviderVtbl, close_products_query_handle),
        19 * 8
    );
    assert_eq!(
        offset_of!(IXStoreProviderVtbl, acquire_license_for_package_async),
        20 * 8
    );
    assert_eq!(
        offset_of!(IXStoreProviderVtbl, acquire_license_for_package_result),
        21 * 8
    );
    assert_eq!(offset_of!(IXStoreProviderVtbl, is_license_valid), 22 * 8);
    assert_eq!(
        offset_of!(IXStoreProviderVtbl, close_license_handle),
        23 * 8
    );
    assert_eq!(
        offset_of!(IXStoreProviderVtbl, query_game_license_async),
        28 * 8
    );
    assert_eq!(
        offset_of!(IXStoreProviderVtbl, query_game_license_result),
        29 * 8
    );
    assert_eq!(
        offset_of!(IXStoreProviderVtbl, query_addon_licenses_async),
        30 * 8
    );
    assert_eq!(
        offset_of!(IXStoreProviderVtbl, query_addon_licenses_result_count),
        31 * 8
    );
    assert_eq!(
        offset_of!(IXStoreProviderVtbl, query_addon_licenses_result),
        32 * 8
    );
    assert_eq!(
        offset_of!(
            IXStoreProviderVtbl,
            query_game_and_dlc_package_updates_async
        ),
        55 * 8
    );
    assert_eq!(
        offset_of!(
            IXStoreProviderVtbl,
            query_game_and_dlc_package_updates_result_count
        ),
        56 * 8
    );
    assert_eq!(
        offset_of!(
            IXStoreProviderVtbl,
            query_game_and_dlc_package_updates_result
        ),
        57 * 8
    );
    assert_eq!(
        offset_of!(IXStoreProviderVtbl, register_game_license_changed),
        66 * 8
    );
    assert_eq!(
        offset_of!(IXStoreProviderVtbl, unregister_game_license_changed),
        67 * 8
    );
    assert_eq!(
        offset_of!(IXStoreProviderVtbl, register_package_license_lost),
        68 * 8
    );
    assert_eq!(
        offset_of!(IXStoreProviderVtbl, unregister_package_license_lost),
        69 * 8
    );
    assert_eq!(
        offset_of!(IXStoreProviderVtbl, is_availability_purchasable),
        70 * 8
    );
    assert_eq!(
        offset_of!(IXStoreProviderVtbl, acquire_license_for_durables_async),
        71 * 8
    );
    assert_eq!(
        offset_of!(IXStoreProviderVtbl, acquire_license_for_durables_result),
        72 * 8
    );
    assert_eq!(
        offset_of!(IXStoreProviderVtbl, query_license_token_result_size),
        75 * 8
    );
}

#[test]
fn xstore_exports_are_registered() {
    let mut reg = ExportRegistry::new();
    register_gdk_exports(&mut reg);

    let names = [
        "XStoreCreateContext",
        "XStoreCloseContextHandle",
        "XStoreQueryAssociatedProductsAsync",
        "XStoreQueryAssociatedProductsResult",
        "XStoreQueryEntitledProductsAsync",
        "XStoreQueryEntitledProductsResult",
        "XStoreQueryProductForCurrentGameAsync",
        "XStoreQueryProductForCurrentGameResult",
        "XStoreEnumerateProductsQuery",
        "XStoreProductsQueryHasMorePages",
        "XStoreProductsQueryNextPageAsync",
        "XStoreProductsQueryNextPageResult",
        "XStoreCloseProductsQueryHandle",
        "XStoreAcquireLicenseForPackageAsync",
        "XStoreAcquireLicenseForPackageResult",
        "XStoreIsLicenseValid",
        "XStoreCloseLicenseHandle",
        "XStoreQueryGameLicenseAsync",
        "XStoreQueryGameLicenseResult",
        "XStoreQueryAddOnLicensesAsync",
        "XStoreQueryAddOnLicensesResultCount",
        "XStoreQueryAddOnLicensesResult",
        "XStoreQueryGameAndDlcPackageUpdatesAsync",
        "XStoreQueryGameAndDlcPackageUpdatesResultCount",
        "XStoreQueryGameAndDlcPackageUpdatesResult",
        "XStoreRegisterGameLicenseChanged",
        "XStoreUnregisterGameLicenseChanged",
        "XStoreRegisterPackageLicenseLost",
        "XStoreUnregisterPackageLicenseLost",
        "XStoreAcquireLicenseForDurablesAsync",
        "XStoreAcquireLicenseForDurablesResult",
    ];
    for name in names {
        let sym = ImportSymbol::Name {
            hint: 0,
            name: name.to_string(),
        };
        assert!(
            reg.resolve("xgameruntime", &sym).is_some(),
            "missing xgameruntime export {name}"
        );
        assert!(
            reg.resolve("xgameplatform", &sym).is_some(),
            "missing xgameplatform alias export {name}"
        );
    }
}

#[test]
fn xstore_dual_iid_query_api_and_com_lifetime() {
    for iid in [
        IID_XSTORE_PROVIDER,
        IID_XSTORE_DURABLES,
        PROVIDER_XSTORE,
        IID_IUNKNOWN,
    ] {
        let mut obj: *mut c_void = std::ptr::null_mut();
        let hr = unsafe { win64_query_api_impl(&PROVIDER_XSTORE, &iid, &mut obj) };
        assert_eq!(hr, S_OK);
        assert!(!obj.is_null());

        let vtbl = unsafe { &*(*(obj as *const ComObject<IXStoreProviderVtbl>)).lp_vtbl };
        let qi = vtbl.query_interface;
        let add_ref = vtbl.add_ref;
        let release = vtbl.release;

        // Cross-IID QueryInterface between base and extended durables IIDs.
        let mut base_out: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { qi(obj, IID_XSTORE_PROVIDER.as_ptr(), &mut base_out) },
            S_OK
        );
        assert_eq!(base_out, obj);

        let mut durables_out: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            unsafe { qi(obj, IID_XSTORE_DURABLES.as_ptr(), &mut durables_out) },
            S_OK
        );
        assert_eq!(durables_out, obj);

        let mut bogus_out = 0xDEADusize as *mut c_void;
        let bogus = unknown_guid();
        assert_eq!(
            unsafe { qi(obj, bogus.as_ptr(), &mut bogus_out) },
            E_NOINTERFACE
        );
        assert!(bogus_out.is_null());

        assert_eq!(unsafe { add_ref(obj) }, 4);
        assert_eq!(unsafe { release(base_out) }, 3);
        assert_eq!(unsafe { release(durables_out) }, 2);
        assert_eq!(unsafe { release(obj) }, 1);
        assert_eq!(unsafe { release(obj) }, 0);
    }
}

#[test]
fn xstore_full_offline_lifecycle_via_com_vtbl() {
    let user = new_signed_in_user();
    let mut obj: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { win64_query_api_impl(&PROVIDER_XSTORE, &IID_XSTORE_DURABLES, &mut obj) },
        S_OK
    );
    let vtbl = unsafe { &*(*(obj as *const ComObject<IXStoreProviderVtbl>)).lp_vtbl };

    // CreateContext with null user and with signed-in user.
    let mut ctx_null: XStoreContextHandle = std::ptr::null_mut();
    let mut ctx: XStoreContextHandle = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            (vtbl.create_context)(std::ptr::null_mut(), std::ptr::null_mut(), &mut ctx),
            E_INVALIDARG
        );
        assert_eq!(
            (vtbl.create_context)(obj, std::ptr::null_mut(), std::ptr::null_mut()),
            E_POINTER
        );
        assert_eq!(
            (vtbl.create_context)(obj, 0xBAD0usize as XUserHandle, &mut ctx),
            E_HANDLE
        );
        assert_eq!(
            (vtbl.create_context)(obj, std::ptr::null_mut(), &mut ctx_null),
            S_OK
        );
        assert!(!ctx_null.is_null());
        (vtbl.close_context_handle)(obj, ctx_null);
        // Double close and null close are safe no-ops.
        (vtbl.close_context_handle)(obj, ctx_null);
        (vtbl.close_context_handle)(obj, std::ptr::null_mut());

        assert_eq!((vtbl.create_context)(obj, user, &mut ctx), S_OK);
        assert!(!ctx.is_null());
    }

    // QueryGameLicenseAsync / Result (active non-trial digital license).
    let mut gl_block = XAsyncBlock::default();
    let mut gl_size = 0usize;
    let mut game_license = XStoreGameLicense {
        sku_store_id: [0xFF; STORE_SKU_ID_SIZE],
        is_active: false,
        is_trial_owned_by_this_user: true,
        is_disc_license: true,
        is_trial: true,
        trial_time_remaining_in_seconds: 99,
        trial_unique_id: [0xAA; TRIAL_UNIQUE_ID_MAX_SIZE],
        expiration_date: 0,
    };
    unsafe {
        assert_eq!(
            (vtbl.query_game_license_async)(obj, std::ptr::null_mut(), &mut gl_block),
            E_HANDLE
        );
        assert_eq!(
            (vtbl.query_game_license_async)(obj, ctx, std::ptr::null_mut()),
            E_POINTER
        );
        assert_eq!(
            (vtbl.query_game_license_async)(obj, ctx, &mut gl_block),
            S_OK
        );
        assert_eq!(
            win64_xasync_get_result_size(&mut gl_block, &mut gl_size),
            S_OK
        );
        assert_eq!(gl_size, size_of::<XStoreGameLicense>());
        assert_eq!(
            (vtbl.query_game_license_result)(obj, &mut gl_block, &mut game_license),
            S_OK
        );
    }
    assert!(game_license.is_active);
    assert!(!game_license.is_trial);
    assert!(!game_license.is_disc_license);
    assert!(!game_license.is_trial_owned_by_this_user);
    assert_eq!(game_license.trial_time_remaining_in_seconds, 0);
    assert_eq!(
        &game_license.sku_store_id[..XSTORE_OFFLINE_SKU_STORE_ID.len()],
        XSTORE_OFFLINE_SKU_STORE_ID
    );
    assert_eq!(
        game_license.trial_unique_id,
        [0u8; TRIAL_UNIQUE_ID_MAX_SIZE]
    );
    assert_eq!(
        game_license.expiration_date,
        XSTORE_OFFLINE_LICENSE_EXPIRATION
    );

    // Product queries: empty query handles, 0 products, no more pages.
    let mut pq_block = XAsyncBlock::default();
    let mut pq_handle: XStoreProductQueryHandle = std::ptr::null_mut();
    let mut pq_next_block = XAsyncBlock::default();
    let mut pq_next: XStoreProductQueryHandle = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            (vtbl.query_associated_products_async)(obj, ctx, 0x07, 25, &mut pq_block),
            S_OK
        );
        assert_eq!(
            (vtbl.query_associated_products_result)(obj, &mut pq_block, &mut pq_handle),
            S_OK
        );
        assert!(!pq_handle.is_null());
        assert_eq!(
            (vtbl.enumerate_products_query)(obj, pq_handle, std::ptr::null_mut(), dummy_callback()),
            S_OK
        );
        assert!(!(vtbl.products_query_has_more_pages)(obj, pq_handle));
        assert_eq!(
            (vtbl.products_query_next_page_async)(obj, pq_handle, &mut pq_next_block),
            S_OK
        );
        assert_eq!(
            (vtbl.products_query_next_page_result)(obj, &mut pq_next_block, &mut pq_next),
            S_OK
        );
        assert!(!pq_next.is_null());
        (vtbl.close_products_query_handle)(obj, pq_next);
        (vtbl.close_products_query_handle)(obj, pq_handle);
        assert_eq!(
            (vtbl.enumerate_products_query)(obj, pq_handle, std::ptr::null_mut(), std::ptr::null()),
            E_HANDLE
        );
        assert_eq!(
            (vtbl.products_query_next_page_async)(obj, pq_handle, &mut pq_next_block),
            E_HANDLE
        );

        let mut ent_block = XAsyncBlock::default();
        let mut ent_handle: XStoreProductQueryHandle = std::ptr::null_mut();
        assert_eq!(
            (vtbl.query_entitled_products_async)(obj, ctx, 0x02, 10, &mut ent_block),
            S_OK
        );
        assert_eq!(
            (vtbl.query_entitled_products_result)(obj, &mut ent_block, &mut ent_handle),
            S_OK
        );
        assert!(!ent_handle.is_null());
        (vtbl.close_products_query_handle)(obj, ent_handle);
    }

    // AcquireLicenseForPackageAsync (slots 20..23).
    let pkg_id = b"NYXIA.PKG.0001\0";
    let mut pkg_block = XAsyncBlock::default();
    let mut pkg_lic_size = 0usize;
    let mut pkg_lic: XStoreLicenseHandle = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            (vtbl.acquire_license_for_package_async)(obj, ctx, std::ptr::null(), &mut pkg_block),
            E_INVALIDARG
        );
        assert_eq!(
            (vtbl.acquire_license_for_package_async)(obj, ctx, pkg_id.as_ptr(), &mut pkg_block),
            S_OK
        );
        assert_eq!(
            win64_xasync_get_result_size(&mut pkg_block, &mut pkg_lic_size),
            S_OK
        );
        assert_eq!(pkg_lic_size, size_of::<XStoreLicenseHandle>());
        assert_eq!(
            (vtbl.acquire_license_for_package_result)(obj, &mut pkg_block, &mut pkg_lic),
            S_OK
        );
        assert!((vtbl.is_license_valid)(obj, pkg_lic));
        assert!(!(vtbl.is_license_valid)(obj, std::ptr::null_mut()));
        assert!(!(vtbl.is_license_valid)(
            obj,
            0xDEADusize as XStoreLicenseHandle
        ));
    }

    // AcquireLicenseForDurablesAsync (slots 71..72).
    let store_id = b"9NBLGGH42RL1\0";
    let mut dur_block = XAsyncBlock::default();
    let mut dur_lic: XStoreLicenseHandle = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            (vtbl.acquire_license_for_durables_async)(obj, ctx, std::ptr::null(), &mut dur_block),
            E_INVALIDARG
        );
        assert_eq!(
            (vtbl.acquire_license_for_durables_async)(obj, ctx, store_id.as_ptr(), &mut dur_block),
            S_OK
        );
        assert_eq!(
            (vtbl.acquire_license_for_durables_result)(obj, &mut dur_block, &mut dur_lic),
            S_OK
        );
        assert!((vtbl.is_license_valid)(obj, dur_lic));
        assert_ne!(dur_lic, pkg_lic);
        (vtbl.close_license_handle)(obj, dur_lic);
        assert!(!(vtbl.is_license_valid)(obj, dur_lic));
    }

    // QueryGameAndDlcPackageUpdatesAsync / ResultCount / Result (slots 55..57).
    let mut upd_block = XAsyncBlock::default();
    let mut upd_count = 42u32;
    let mut upd_buf = [XStorePackageUpdate {
        package_identifier: [0x55; XPACKAGE_IDENTIFIER_MAX_LENGTH],
        is_mandatory: true,
    }];
    unsafe {
        assert_eq!(
            (vtbl.query_game_and_dlc_package_updates_async)(obj, ctx, &mut upd_block),
            S_OK
        );
        assert_eq!(
            (vtbl.query_game_and_dlc_package_updates_result_count)(
                obj,
                &mut upd_block,
                std::ptr::null_mut()
            ),
            E_POINTER
        );
        assert_eq!(
            (vtbl.query_game_and_dlc_package_updates_result_count)(
                obj,
                &mut upd_block,
                &mut upd_count
            ),
            S_OK
        );
        assert_eq!(upd_count, 0);
        assert_eq!(
            (vtbl.query_game_and_dlc_package_updates_result)(
                obj,
                &mut upd_block,
                0,
                std::ptr::null_mut()
            ),
            S_OK
        );
        assert_eq!(
            (vtbl.query_game_and_dlc_package_updates_result)(
                obj,
                &mut upd_block,
                1,
                std::ptr::null_mut()
            ),
            E_POINTER
        );
        assert_eq!(
            (vtbl.query_game_and_dlc_package_updates_result)(
                obj,
                &mut upd_block,
                1,
                upd_buf.as_mut_ptr()
            ),
            S_OK
        );
        // Zero updates returned, so caller buffer remains untouched.
        assert_eq!(
            upd_buf[0].package_identifier,
            [0x55; XPACKAGE_IDENTIFIER_MAX_LENGTH]
        );
    }

    // Register / Unregister GameLicenseChanged (slots 66..67) & PackageLicenseLost (slots 68..69).
    let mut game_tok = 0u64;
    let mut pkg_tok = 0u64;
    unsafe {
        assert_eq!(
            (vtbl.register_game_license_changed)(
                obj,
                ctx,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                dummy_callback(),
                std::ptr::null_mut(),
            ),
            E_POINTER
        );
        assert_eq!(
            (vtbl.register_game_license_changed)(
                obj,
                ctx,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null(),
                &mut game_tok,
            ),
            E_INVALIDARG
        );
        assert_eq!(
            (vtbl.register_game_license_changed)(
                obj,
                ctx,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                dummy_callback(),
                &mut game_tok,
            ),
            S_OK
        );
        assert_ne!(game_tok, 0);

        assert_eq!(
            (vtbl.register_package_license_lost)(
                obj,
                pkg_lic,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                dummy_callback(),
                &mut pkg_tok,
            ),
            S_OK
        );
        assert_ne!(pkg_tok, 0);
        assert_ne!(game_tok, pkg_tok);

        // Tokens are isolated per event kind.
        assert!(!(vtbl.unregister_game_license_changed)(
            obj, ctx, pkg_tok, false
        ));
        assert!(!(vtbl.unregister_package_license_lost)(
            obj, pkg_lic, game_tok, false
        ));

        assert!((vtbl.unregister_game_license_changed)(
            obj, ctx, game_tok, true
        ));
        assert!(!(vtbl.unregister_game_license_changed)(
            obj, ctx, game_tok, false
        ));

        assert!((vtbl.unregister_package_license_lost)(
            obj, pkg_lic, pkg_tok, false
        ));
        assert!(!(vtbl.unregister_package_license_lost)(
            obj, pkg_lic, pkg_tok, false
        ));
    }

    // Close handles and verify subsequent calls reject them.
    unsafe {
        (vtbl.close_license_handle)(obj, pkg_lic);
        assert!(!(vtbl.is_license_valid)(obj, pkg_lic));
        (vtbl.close_context_handle)(obj, ctx);
        assert_eq!(
            (vtbl.query_game_license_async)(obj, ctx, &mut gl_block),
            E_HANDLE
        );
        assert_eq!((vtbl.release)(obj), 0);
    }

    win64_xuser_close_handle(user);
}

#[test]
fn xstore_unimpl_slots_fail_safely_and_trace_only_when_enabled() {
    let _guard = TRACE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let prev = nyxia_hle::hle_trace_stderr_enabled();
    nyxia_hle::clear_hle_trace();
    nyxia_hle::set_hle_trace_stderr(false);

    let mut obj: *mut c_void = std::ptr::null_mut();
    assert_eq!(
        unsafe { win64_query_api_impl(&PROVIDER_XSTORE, &IID_XSTORE_PROVIDER, &mut obj) },
        S_OK
    );
    let vtbl = unsafe { &*(*(obj as *const ComObject<IXStoreProviderVtbl>)).lp_vtbl };

    unsafe {
        assert_eq!(
            (vtbl.query_consumable_balance_remaining_async)(
                obj,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null_mut()
            ),
            E_NOTIMPL
        );
        assert_eq!(
            (vtbl.show_purchase_ui_async)(
                obj,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null_mut()
            ),
            E_NOTIMPL
        );
        assert_eq!(
            (vtbl.download_and_install_packages_async)(
                obj,
                std::ptr::null_mut(),
                std::ptr::null(),
                0,
                std::ptr::null_mut()
            ),
            E_NOTIMPL
        );
        assert!(!(vtbl.is_availability_purchasable)(obj, std::ptr::null()));
        assert_eq!(
            (vtbl.query_license_token_result_size)(obj, std::ptr::null_mut(), std::ptr::null_mut()),
            E_NOTIMPL
        );
    }
    // Untraced runs must not record unimpl slot entries.
    assert!(
        !nyxia_hle::recent_hle_calls(16)
            .iter()
            .any(|line| line.contains("IXStoreProvider::"))
    );

    nyxia_hle::set_hle_trace_stderr(true);
    unsafe {
        assert_eq!(
            (vtbl.show_rate_and_review_ui_async)(obj, std::ptr::null_mut(), std::ptr::null_mut()),
            E_NOTIMPL
        );
    }
    let trace = nyxia_hle::recent_hle_calls(16);
    nyxia_hle::set_hle_trace_stderr(prev);
    assert!(
        trace
            .iter()
            .any(|line| line.contains("IXStoreProvider::ShowRateAndReviewUIAsync() -> E_NOTIMPL"))
    );

    unsafe {
        assert_eq!((vtbl.release)(obj), 0);
    }

    // Flat exports smoke check.
    let mut ctx: XStoreContextHandle = std::ptr::null_mut();
    unsafe {
        assert_eq!(
            win64_xstore_create_context(std::ptr::null_mut(), &mut ctx),
            S_OK
        );
        assert!(!win64_xstore_is_license_valid(ctx));
        win64_xstore_close_license_handle(std::ptr::null_mut());
        win64_xstore_close_products_query_handle(std::ptr::null_mut());
        win64_xstore_close_context_handle(ctx);
    }
}
