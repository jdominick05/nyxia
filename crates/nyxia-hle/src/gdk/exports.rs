use std::ffi::c_void;
use std::sync::atomic::AtomicU32;

use super::async_ops::{
    win64_xasync_cancel, win64_xasync_get_result_size, win64_xasync_get_status, win64_xasync_wait,
};
use super::common::{
    E_INVALIDARG, E_NOINTERFACE, E_POINTER, IID_XDISPLAY_PROVIDER, IID_XGAME_PROVIDER,
    IID_XGAMESAVE_PROVIDER, IID_XNETWORKING_PROVIDER, IID_XPACKAGE_PROVIDER,
    IID_XPERSISTENT_LOCAL_STORAGE_PROVIDER, IID_XSPEECH_PROVIDER, IID_XSTORE_DURABLES,
    IID_XSTORE_PROVIDER, IID_XSYSTEM_PROVIDER, IID_XUSER_DEVICE, IID_XUSER_GAMERTAG,
    IID_XUSER_PROVIDER, PROVIDER_XASYNC, PROVIDER_XDISPLAY, PROVIDER_XGAME, PROVIDER_XGAMESAVE,
    PROVIDER_XNETWORKING, PROVIDER_XPACKAGE, PROVIDER_XPERSISTENT_LOCAL_STORAGE, PROVIDER_XSPEECH,
    PROVIDER_XSTORE, PROVIDER_XSYSTEM, PROVIDER_XUSER, PROVIDER_XUSER_DEVICE, S_OK,
    format_mixed_endian_guid,
};
use super::provider_async::{XAsyncProviderObject, xasync_provider_vtbl};
use super::provider_display::{
    XDisplayProviderObject, win64_xdisplay_acquire_timeout_deferral,
    win64_xdisplay_close_timeout_deferral_handle, win64_xdisplay_try_enable_hdr_mode,
    xdisplay_provider_vtbl,
};
use super::provider_gamesave::{
    XGameSaveProviderObject, win64_xgame_save_close_container, win64_xgame_save_close_provider,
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
    win64_xgame_save_submit_update_result, xgame_save_provider_vtbl,
};
use super::provider_package::{
    XPackageProviderObject, win64_xpackage_change_chunk_install_order,
    win64_xpackage_close_installation_monitor_handle, win64_xpackage_close_mount_handle,
    win64_xpackage_create_installation_monitor, win64_xpackage_enumerate_packages,
    win64_xpackage_estimate_download_size, win64_xpackage_find_chunk_availability,
    win64_xpackage_get_current_process_package_identifier,
    win64_xpackage_get_installation_progress, win64_xpackage_get_mount_path,
    win64_xpackage_get_mount_path_size, win64_xpackage_install_chunks_async,
    win64_xpackage_install_chunks_result, win64_xpackage_is_packaged_process,
    win64_xpackage_mount_with_ui_async, win64_xpackage_mount_with_ui_result,
    win64_xpackage_register_installation_progress_changed, win64_xpackage_uninstall_chunks,
    win64_xpackage_unregister_installation_progress_changed,
    win64_xpackage_unregister_package_installed, win64_xpackage_update_installation_monitor,
    xpackage_provider_vtbl,
};
use super::provider_speech::{
    XSpeechProviderObject, win64_xspeech_synthesizer_close_handle,
    win64_xspeech_synthesizer_close_stream_handle, win64_xspeech_synthesizer_create,
    win64_xspeech_synthesizer_create_stream_from_ssml,
    win64_xspeech_synthesizer_create_stream_from_text,
    win64_xspeech_synthesizer_enumerate_installed_voices,
    win64_xspeech_synthesizer_get_stream_data, win64_xspeech_synthesizer_get_stream_data_size,
    win64_xspeech_synthesizer_set_custom_voice, win64_xspeech_synthesizer_set_default_voice,
    xspeech_provider_vtbl,
};
use super::provider_storage::{
    XPersistentLocalStorageProviderObject, win64_xpersistent_local_storage_get_path,
    win64_xpersistent_local_storage_get_path_size, win64_xpersistent_local_storage_get_space_info,
    win64_xpersistent_local_storage_prompt_user_for_space_async,
    win64_xpersistent_local_storage_prompt_user_for_space_result,
    xpersistent_local_storage_provider_vtbl,
};
use super::provider_store::{
    XStoreProviderObject, win64_xstore_acquire_license_for_durables_async,
    win64_xstore_acquire_license_for_durables_result,
    win64_xstore_acquire_license_for_package_async,
    win64_xstore_acquire_license_for_package_result, win64_xstore_close_context_handle,
    win64_xstore_close_license_handle, win64_xstore_close_products_query_handle,
    win64_xstore_create_context, win64_xstore_enumerate_products_query,
    win64_xstore_is_license_valid, win64_xstore_products_query_has_more_pages,
    win64_xstore_products_query_next_page_async, win64_xstore_products_query_next_page_result,
    win64_xstore_query_addon_licenses_async, win64_xstore_query_addon_licenses_result,
    win64_xstore_query_addon_licenses_result_count, win64_xstore_query_associated_products_async,
    win64_xstore_query_associated_products_result, win64_xstore_query_entitled_products_async,
    win64_xstore_query_entitled_products_result,
    win64_xstore_query_game_and_dlc_package_updates_async,
    win64_xstore_query_game_and_dlc_package_updates_result,
    win64_xstore_query_game_and_dlc_package_updates_result_count,
    win64_xstore_query_game_license_async, win64_xstore_query_game_license_result,
    win64_xstore_query_product_for_current_game_async,
    win64_xstore_query_product_for_current_game_result, win64_xstore_register_game_license_changed,
    win64_xstore_register_package_license_lost, win64_xstore_unregister_game_license_changed,
    win64_xstore_unregister_package_license_lost, xstore_provider_vtbl,
};
use super::provider_user::{
    XUserGamertagSubObject, XUserProviderObject, xuser_gamertag_provider_vtbl, xuser_provider_vtbl,
};
use super::provider_user_device::{XUserDeviceProviderObject, xuser_device_provider_vtbl};
use super::providers_system::{
    XGameProviderObject, XNetworkingProviderObject, XSystemProviderObject, xgame_provider_vtbl,
    xnetworking_provider_vtbl, xsystem_provider_vtbl,
};
use super::runtime::{
    win64_initialize_api_impl, win64_initialize_api_impl_ex, win64_initialize_api_impl_ex2,
    win64_uninitialize_api_impl, win64_xerror_report, win64_xerror_set_callback,
    win64_xerror_set_options, win64_xgame_runtime_initialize,
    win64_xgame_runtime_initialize_internal, win64_xgame_runtime_initialize_with_options,
    win64_xgame_runtime_uninitialize, win64_xthread_assert_not_time_sensitive,
    win64_xthread_is_time_sensitive, win64_xthread_set_time_sensitive,
};
use super::system::{
    win64_xgame_get_xbox_title_id, win64_xsystem_get_analytics_info,
    win64_xsystem_get_app_specific_device_id, win64_xsystem_get_console_id,
    win64_xsystem_get_device_type, win64_xsystem_get_installation_id,
    win64_xsystem_get_xbox_live_sandbox_id,
};
use super::task_queue::{
    win64_xtask_queue_close_handle, win64_xtask_queue_create, win64_xtask_queue_create_composite,
    win64_xtask_queue_dispatch, win64_xtask_queue_duplicate_handle,
    win64_xtask_queue_get_current_process_task_queue, win64_xtask_queue_get_port,
    win64_xtask_queue_set_current_process_task_queue, win64_xtask_queue_submit_callback,
    win64_xtask_queue_submit_delayed_callback,
};
use super::user::{
    win64_xuser_add_async, win64_xuser_add_result, win64_xuser_close_handle,
    win64_xuser_duplicate_handle, win64_xuser_get_gamertag, win64_xuser_get_id,
    win64_xuser_get_state,
};
use crate::dstorage::IID_IUNKNOWN;
use crate::exports::ExportRegistry;

nyxia_guest_fn! {
/// `QueryApiImpl(provider_id, interface_id, ppv_object) -> HRESULT`.
///
/// # Safety
///
/// Non-null `provider_id` and `interface_id` must point to 16-byte GUIDs, and
/// non-null `ppv_object` must be writable.
pub unsafe extern "win64" fn win64_query_api_impl(
    provider_id: *const [u8; 16],
    interface_id: *const [u8; 16],
    ppv_object: *mut *mut c_void,
) -> i32 {
    if !ppv_object.is_null() {
        // SAFETY: caller guarantees `ppv_object` is writable when non-null.
        unsafe {
            *ppv_object = std::ptr::null_mut();
        }
    } else {
        return E_POINTER;
    }
    if provider_id.is_null() || interface_id.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: caller guarantees non-null `provider_id` and `interface_id` point to 16-byte GUIDs.
    let provider_bytes = unsafe { *provider_id };
    // SAFETY: caller guarantees non-null `interface_id` points to a 16-byte GUID.
    let iid_bytes = unsafe { *interface_id };
    let provider_guid = format_mixed_endian_guid(&provider_bytes);
    let iid_guid = format_mixed_endian_guid(&iid_bytes);

    let obj_ptr = match (provider_bytes, iid_bytes) {
        (PROVIDER_XSYSTEM, IID_XSYSTEM_PROVIDER) => {
            let obj = Box::new(XSystemProviderObject {
                lp_vtbl: xsystem_provider_vtbl(),
                refcount: AtomicU32::new(1),
            });
            Box::into_raw(obj) as *mut c_void
        }
        (PROVIDER_XGAME, IID_XGAME_PROVIDER) => {
            let obj = Box::new(XGameProviderObject {
                lp_vtbl: xgame_provider_vtbl(),
                refcount: AtomicU32::new(1),
            });
            Box::into_raw(obj) as *mut c_void
        }
        (PROVIDER_XNETWORKING, iid) if iid == IID_XNETWORKING_PROVIDER || iid == IID_IUNKNOWN => {
            let obj = Box::new(XNetworkingProviderObject {
                lp_vtbl: xnetworking_provider_vtbl(),
                refcount: AtomicU32::new(1),
            });
            Box::into_raw(obj) as *mut c_void
        }
        (PROVIDER_XUSER, iid)
            if iid == IID_XUSER_PROVIDER || iid == PROVIDER_XUSER || iid == IID_IUNKNOWN =>
        {
            let obj = Box::new(XUserProviderObject {
                lp_vtbl: xuser_provider_vtbl(),
                gamertag_sub: XUserGamertagSubObject {
                    lp_vtbl: xuser_gamertag_provider_vtbl(),
                },
                refcount: AtomicU32::new(1),
            });
            Box::into_raw(obj) as *mut c_void
        }
        (PROVIDER_XUSER, IID_XUSER_GAMERTAG) => {
            let obj = Box::into_raw(Box::new(XUserProviderObject {
                lp_vtbl: xuser_provider_vtbl(),
                gamertag_sub: XUserGamertagSubObject {
                    lp_vtbl: xuser_gamertag_provider_vtbl(),
                },
                refcount: AtomicU32::new(1),
            }));
            // SAFETY: `obj` is a freshly allocated `Box<XUserProviderObject>`.
            unsafe { std::ptr::addr_of_mut!((*obj).gamertag_sub) as *mut c_void }
        }
        (PROVIDER_XUSER_DEVICE, iid)
            if iid == IID_XUSER_DEVICE || iid == PROVIDER_XUSER_DEVICE || iid == IID_IUNKNOWN =>
        {
            let obj = Box::new(XUserDeviceProviderObject {
                lp_vtbl: xuser_device_provider_vtbl(),
                refcount: AtomicU32::new(1),
            });
            Box::into_raw(obj) as *mut c_void
        }
        (PROVIDER_XASYNC, iid) if iid == PROVIDER_XASYNC || iid == IID_IUNKNOWN => {
            let obj = Box::new(XAsyncProviderObject {
                lp_vtbl: xasync_provider_vtbl(),
                refcount: AtomicU32::new(1),
            });
            Box::into_raw(obj) as *mut c_void
        }
        (PROVIDER_XPERSISTENT_LOCAL_STORAGE, iid)
            if iid == IID_XPERSISTENT_LOCAL_STORAGE_PROVIDER
                || iid == PROVIDER_XPERSISTENT_LOCAL_STORAGE
                || iid == IID_IUNKNOWN =>
        {
            let obj = Box::new(XPersistentLocalStorageProviderObject {
                lp_vtbl: xpersistent_local_storage_provider_vtbl(),
                refcount: AtomicU32::new(1),
            });
            Box::into_raw(obj) as *mut c_void
        }
        (PROVIDER_XGAMESAVE, iid)
            if iid == IID_XGAMESAVE_PROVIDER
                || iid == PROVIDER_XGAMESAVE
                || iid == IID_IUNKNOWN =>
        {
            let obj = Box::new(XGameSaveProviderObject {
                lp_vtbl: xgame_save_provider_vtbl(),
                refcount: AtomicU32::new(1),
            });
            Box::into_raw(obj) as *mut c_void
        }
        (PROVIDER_XPACKAGE, iid)
            if iid == IID_XPACKAGE_PROVIDER || iid == PROVIDER_XPACKAGE || iid == IID_IUNKNOWN =>
        {
            let obj = Box::new(XPackageProviderObject {
                lp_vtbl: xpackage_provider_vtbl(),
                refcount: AtomicU32::new(1),
            });
            Box::into_raw(obj) as *mut c_void
        }
        (PROVIDER_XDISPLAY, iid)
            if iid == IID_XDISPLAY_PROVIDER || iid == PROVIDER_XDISPLAY || iid == IID_IUNKNOWN =>
        {
            let obj = Box::new(XDisplayProviderObject {
                lp_vtbl: xdisplay_provider_vtbl(),
                refcount: AtomicU32::new(1),
            });
            Box::into_raw(obj) as *mut c_void
        }
        (PROVIDER_XSPEECH, iid)
            if iid == IID_XSPEECH_PROVIDER || iid == PROVIDER_XSPEECH || iid == IID_IUNKNOWN =>
        {
            let obj = Box::new(XSpeechProviderObject {
                lp_vtbl: xspeech_provider_vtbl(),
                refcount: AtomicU32::new(1),
            });
            Box::into_raw(obj) as *mut c_void
        }
        (PROVIDER_XSTORE, iid)
            if iid == IID_XSTORE_PROVIDER
                || iid == IID_XSTORE_DURABLES
                || iid == PROVIDER_XSTORE
                || iid == IID_IUNKNOWN =>
        {
            let obj = Box::new(XStoreProviderObject {
                lp_vtbl: xstore_provider_vtbl(),
                refcount: AtomicU32::new(1),
            });
            Box::into_raw(obj) as *mut c_void
        }
        _ => {
            crate::trace::record_hle_call(format!(
                "QueryApiImpl(provider={provider_guid}, iid={iid_guid}) -> E_NOINTERFACE"
            ));
            return E_NOINTERFACE;
        }
    };

    // SAFETY: `ppv_object` is non-null and writable.
    unsafe {
        *ppv_object = obj_ptr;
    }
    crate::trace::record_hle_call(format!(
        "QueryApiImpl(provider={provider_guid}, iid={iid_guid}) -> S_OK"
    ));
    S_OK
}
}

/// Register all Xbox GDK, XAudio2, and DirectStorage HLE exports in `registry`.
pub fn register_gdk_exports(registry: &mut ExportRegistry) {
    let gdk = "xgameruntime";
    registry.register_alias("xgameplatform", gdk);

    registry.register_fn(
        gdk,
        "XGameRuntimeInitialize",
        win64_xgame_runtime_initialize as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameRuntimeInitializeWithOptions",
        win64_xgame_runtime_initialize_with_options as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameRuntimeInitializeInternal",
        win64_xgame_runtime_initialize_internal as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameRuntimeUninitialize",
        win64_xgame_runtime_uninitialize as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "InitializeApiImpl",
        win64_initialize_api_impl as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "InitializeApiImplEx",
        win64_initialize_api_impl_ex as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "InitializeApiImplEx2",
        win64_initialize_api_impl_ex2 as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "UninitializeApiImpl",
        win64_uninitialize_api_impl as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "QueryApiImpl",
        win64_query_api_impl as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XTaskQueueCreate",
        win64_xtask_queue_create as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XTaskQueueCreateComposite",
        win64_xtask_queue_create_composite as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XTaskQueueGetPort",
        win64_xtask_queue_get_port as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XTaskQueueCloseHandle",
        win64_xtask_queue_close_handle as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XTaskQueueDuplicateHandle",
        win64_xtask_queue_duplicate_handle as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XTaskQueueGetCurrentProcessTaskQueue",
        win64_xtask_queue_get_current_process_task_queue as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XTaskQueueSetCurrentProcessTaskQueue",
        win64_xtask_queue_set_current_process_task_queue as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XTaskQueueSubmitCallback",
        win64_xtask_queue_submit_callback as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XTaskQueueSubmitDelayedCallback",
        win64_xtask_queue_submit_delayed_callback as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XTaskQueueDispatch",
        win64_xtask_queue_dispatch as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XAsyncGetStatus",
        win64_xasync_get_status as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XAsyncGetResultSize",
        win64_xasync_get_result_size as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XAsyncCancel",
        win64_xasync_cancel as *const () as usize,
    );
    registry.register_fn(gdk, "XAsyncWait", win64_xasync_wait as *const () as usize);
    registry.register_fn(
        gdk,
        "XUserAddAsync",
        win64_xuser_add_async as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XUserAddResult",
        win64_xuser_add_result as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XUserCloseHandle",
        win64_xuser_close_handle as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XUserDuplicateHandle",
        win64_xuser_duplicate_handle as *const () as usize,
    );
    registry.register_fn(gdk, "XUserGetId", win64_xuser_get_id as *const () as usize);
    registry.register_fn(
        gdk,
        "XUserGetGamertag",
        win64_xuser_get_gamertag as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XUserGetState",
        win64_xuser_get_state as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XSystemGetDeviceType",
        win64_xsystem_get_device_type as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XSystemGetConsoleId",
        win64_xsystem_get_console_id as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XSystemGetAppSpecificDeviceId",
        win64_xsystem_get_app_specific_device_id as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameGetXboxTitleId",
        win64_xgame_get_xbox_title_id as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XSystemGetXboxLiveSandboxId",
        win64_xsystem_get_xbox_live_sandbox_id as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XSystemGetAnalyticsInfo",
        win64_xsystem_get_analytics_info as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XSystemGetInstallationId",
        win64_xsystem_get_installation_id as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XErrorSetCallback",
        win64_xerror_set_callback as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XErrorSetOptions",
        win64_xerror_set_options as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XErrorReport",
        win64_xerror_report as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XThreadIsTimeSensitive",
        win64_xthread_is_time_sensitive as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XThreadSetTimeSensitive",
        win64_xthread_set_time_sensitive as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XThreadAssertNotTimeSensitive",
        win64_xthread_assert_not_time_sensitive as *const () as usize,
    );

    registry.register_fn(
        gdk,
        "XPersistentLocalStorageGetPathSize",
        win64_xpersistent_local_storage_get_path_size as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XPersistentLocalStorageGetPath",
        win64_xpersistent_local_storage_get_path as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XPersistentLocalStorageGetSpaceInfo",
        win64_xpersistent_local_storage_get_space_info as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XPersistentLocalStoragePromptUserForSpaceAsync",
        win64_xpersistent_local_storage_prompt_user_for_space_async as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XPersistentLocalStoragePromptUserForSpaceResult",
        win64_xpersistent_local_storage_prompt_user_for_space_result as *const () as usize,
    );

    registry.register_fn(
        gdk,
        "XGameSaveInitializeProvider",
        win64_xgame_save_initialize_provider as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameSaveInitializeProviderAsync",
        win64_xgame_save_initialize_provider_async as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameSaveInitializeProviderResult",
        win64_xgame_save_initialize_provider_result as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameSaveCloseProvider",
        win64_xgame_save_close_provider as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameSaveGetRemainingQuota",
        win64_xgame_save_get_remaining_quota as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameSaveGetRemainingQuotaAsync",
        win64_xgame_save_get_remaining_quota_async as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameSaveGetRemainingQuotaResult",
        win64_xgame_save_get_remaining_quota_result as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameSaveDeleteContainer",
        win64_xgame_save_delete_container as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameSaveDeleteContainerAsync",
        win64_xgame_save_delete_container_async as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameSaveDeleteContainerResult",
        win64_xgame_save_delete_container_result as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameSaveGetContainerInfo",
        win64_xgame_save_get_container_info as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameSaveEnumerateContainerInfo",
        win64_xgame_save_enumerate_container_info as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameSaveEnumerateContainerInfoByName",
        win64_xgame_save_enumerate_container_info_by_name as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameSaveCreateContainer",
        win64_xgame_save_create_container as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameSaveCloseContainer",
        win64_xgame_save_close_container as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameSaveEnumerateBlobInfo",
        win64_xgame_save_enumerate_blob_info as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameSaveEnumerateBlobInfoByName",
        win64_xgame_save_enumerate_blob_info_by_name as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameSaveReadBlobData",
        win64_xgame_save_read_blob_data as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameSaveReadBlobDataAsync",
        win64_xgame_save_read_blob_data_async as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameSaveReadBlobDataResult",
        win64_xgame_save_read_blob_data_result as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameSaveCreateUpdate",
        win64_xgame_save_create_update as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameSaveCloseUpdate",
        win64_xgame_save_close_update as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameSaveSubmitBlobWrite",
        win64_xgame_save_submit_blob_write as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameSaveSubmitBlobDelete",
        win64_xgame_save_submit_blob_delete as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameSaveSubmitUpdate",
        win64_xgame_save_submit_update as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameSaveSubmitUpdateAsync",
        win64_xgame_save_submit_update_async as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XGameSaveSubmitUpdateResult",
        win64_xgame_save_submit_update_result as *const () as usize,
    );

    registry.register_fn(
        gdk,
        "XPackageGetCurrentProcessPackageIdentifier",
        win64_xpackage_get_current_process_package_identifier as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XPackageIsPackagedProcess",
        win64_xpackage_is_packaged_process as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XPackageCreateInstallationMonitor",
        win64_xpackage_create_installation_monitor as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XPackageCloseInstallationMonitorHandle",
        win64_xpackage_close_installation_monitor_handle as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XPackageGetInstallationProgress",
        win64_xpackage_get_installation_progress as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XPackageUpdateInstallationMonitor",
        win64_xpackage_update_installation_monitor as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XPackageRegisterInstallationProgressChanged",
        win64_xpackage_register_installation_progress_changed as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XPackageUnregisterInstallationProgressChanged",
        win64_xpackage_unregister_installation_progress_changed as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XPackageFindChunkAvailability",
        win64_xpackage_find_chunk_availability as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XPackageChangeChunkInstallOrder",
        win64_xpackage_change_chunk_install_order as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XPackageInstallChunksAsync",
        win64_xpackage_install_chunks_async as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XPackageInstallChunksResult",
        win64_xpackage_install_chunks_result as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XPackageEstimateDownloadSize",
        win64_xpackage_estimate_download_size as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XPackageUninstallChunks",
        win64_xpackage_uninstall_chunks as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XPackageGetMountPathSize",
        win64_xpackage_get_mount_path_size as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XPackageGetMountPath",
        win64_xpackage_get_mount_path as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XPackageCloseMountHandle",
        win64_xpackage_close_mount_handle as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XPackageUnregisterPackageInstalled",
        win64_xpackage_unregister_package_installed as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XPackageMountWithUiAsync",
        win64_xpackage_mount_with_ui_async as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XPackageMountWithUiResult",
        win64_xpackage_mount_with_ui_result as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XPackageEnumeratePackages",
        win64_xpackage_enumerate_packages as *const () as usize,
    );

    registry.register_fn(
        gdk,
        "XDisplayAcquireTimeoutDeferral",
        win64_xdisplay_acquire_timeout_deferral as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XDisplayTryEnableHdrMode",
        win64_xdisplay_try_enable_hdr_mode as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XDisplayCloseTimeoutDeferralHandle",
        win64_xdisplay_close_timeout_deferral_handle as *const () as usize,
    );

    registry.register_fn(
        gdk,
        "XSpeechSynthesizerEnumerateInstalledVoices",
        win64_xspeech_synthesizer_enumerate_installed_voices as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XSpeechSynthesizerCreate",
        win64_xspeech_synthesizer_create as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XSpeechSynthesizerCloseHandle",
        win64_xspeech_synthesizer_close_handle as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XSpeechSynthesizerSetDefaultVoice",
        win64_xspeech_synthesizer_set_default_voice as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XSpeechSynthesizerSetCustomVoice",
        win64_xspeech_synthesizer_set_custom_voice as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XSpeechSynthesizerCreateStreamFromText",
        win64_xspeech_synthesizer_create_stream_from_text as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XSpeechSynthesizerCloseStreamHandle",
        win64_xspeech_synthesizer_close_stream_handle as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XSpeechSynthesizerGetStreamDataSize",
        win64_xspeech_synthesizer_get_stream_data_size as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XSpeechSynthesizerGetStreamData",
        win64_xspeech_synthesizer_get_stream_data as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XSpeechSynthesizerCreateStreamFromSsml",
        win64_xspeech_synthesizer_create_stream_from_ssml as *const () as usize,
    );

    registry.register_fn(
        gdk,
        "XStoreCreateContext",
        win64_xstore_create_context as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XStoreCloseContextHandle",
        win64_xstore_close_context_handle as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XStoreQueryAssociatedProductsAsync",
        win64_xstore_query_associated_products_async as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XStoreQueryAssociatedProductsResult",
        win64_xstore_query_associated_products_result as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XStoreQueryEntitledProductsAsync",
        win64_xstore_query_entitled_products_async as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XStoreQueryEntitledProductsResult",
        win64_xstore_query_entitled_products_result as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XStoreQueryProductForCurrentGameAsync",
        win64_xstore_query_product_for_current_game_async as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XStoreQueryProductForCurrentGameResult",
        win64_xstore_query_product_for_current_game_result as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XStoreEnumerateProductsQuery",
        win64_xstore_enumerate_products_query as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XStoreProductsQueryHasMorePages",
        win64_xstore_products_query_has_more_pages as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XStoreProductsQueryNextPageAsync",
        win64_xstore_products_query_next_page_async as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XStoreProductsQueryNextPageResult",
        win64_xstore_products_query_next_page_result as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XStoreCloseProductsQueryHandle",
        win64_xstore_close_products_query_handle as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XStoreAcquireLicenseForPackageAsync",
        win64_xstore_acquire_license_for_package_async as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XStoreAcquireLicenseForPackageResult",
        win64_xstore_acquire_license_for_package_result as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XStoreIsLicenseValid",
        win64_xstore_is_license_valid as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XStoreCloseLicenseHandle",
        win64_xstore_close_license_handle as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XStoreQueryGameLicenseAsync",
        win64_xstore_query_game_license_async as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XStoreQueryGameLicenseResult",
        win64_xstore_query_game_license_result as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XStoreQueryAddOnLicensesAsync",
        win64_xstore_query_addon_licenses_async as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XStoreQueryAddOnLicensesResultCount",
        win64_xstore_query_addon_licenses_result_count as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XStoreQueryAddOnLicensesResult",
        win64_xstore_query_addon_licenses_result as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XStoreQueryGameAndDlcPackageUpdatesAsync",
        win64_xstore_query_game_and_dlc_package_updates_async as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XStoreQueryGameAndDlcPackageUpdatesResultCount",
        win64_xstore_query_game_and_dlc_package_updates_result_count as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XStoreQueryGameAndDlcPackageUpdatesResult",
        win64_xstore_query_game_and_dlc_package_updates_result as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XStoreRegisterGameLicenseChanged",
        win64_xstore_register_game_license_changed as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XStoreUnregisterGameLicenseChanged",
        win64_xstore_unregister_game_license_changed as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XStoreRegisterPackageLicenseLost",
        win64_xstore_register_package_license_lost as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XStoreUnregisterPackageLicenseLost",
        win64_xstore_unregister_package_license_lost as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XStoreAcquireLicenseForDurablesAsync",
        win64_xstore_acquire_license_for_durables_async as *const () as usize,
    );
    registry.register_fn(
        gdk,
        "XStoreAcquireLicenseForDurablesResult",
        win64_xstore_acquire_license_for_durables_result as *const () as usize,
    );

    crate::xaudio2::register_xaudio2_exports(registry);
    crate::dstorage::register_dstorage_exports(registry);
}
