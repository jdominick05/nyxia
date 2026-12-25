//! Clean-room Xbox GDK / GameCore runtime HLE (`XGameRuntime`, `XTaskQueue`,
//! `XAsync`, `XUser`, `XSystem`, `XNetworking`, `XPersistentLocalStorage`,
//! `XGameSave`, `XDisplay`, `XSpeechSynthesizer`, `XStore`, `XPackage`).
//!
//! Implemented strictly from public Microsoft GDK documentation.

mod async_ops;
mod common;
mod exports;
mod provider_async;
mod provider_display;
mod provider_gamesave;
mod provider_package;
mod provider_speech;
mod provider_storage;
mod provider_store;
mod provider_user;
mod provider_user_device;
mod providers_system;
mod runtime;
mod system;
mod task_queue;
mod user;

pub use self::async_ops::{
    XAsyncBlock, complete_async_block, win64_xasync_cancel, win64_xasync_get_result_size,
    win64_xasync_get_status, win64_xasync_wait,
};
pub use self::common::{
    DEFAULT_USER_GAMERTAG, DEFAULT_USER_LOCAL_ID, DEFAULT_USER_XUID, E_ABORT, E_FAIL,
    E_GAMEUSER_FAILED_TO_GET_TOKEN, E_GAMEUSER_USER_NOT_FOUND, E_GS_BLOB_NOT_FOUND,
    E_GS_INVALID_CONTAINER_NAME, E_GS_PROVIDED_BUFFER_TOO_SMALL, E_GS_QUOTA_EXCEEDED,
    E_GS_UPDATE_TOO_BIG, E_HANDLE, E_INSUFFICIENT_BUFFER, E_INVALIDARG, E_NOINTERFACE, E_PENDING,
    E_POINTER, GdkGuid, IID_XDISPLAY_PROVIDER, IID_XGAME_PROVIDER, IID_XGAMESAVE_PROVIDER,
    IID_XNETWORKING_PROVIDER, IID_XPACKAGE_PROVIDER, IID_XPERSISTENT_LOCAL_STORAGE_PROVIDER,
    IID_XSPEECH_PROVIDER, IID_XSTORE_DURABLES, IID_XSTORE_PROVIDER, IID_XSYSTEM_PROVIDER,
    IID_XUSER_DEVICE, IID_XUSER_GAMERTAG, IID_XUSER_PROVIDER, LocalUserProfile,
    MAX_USER_GAMERTAG_BYTES, PROVIDER_XASYNC, PROVIDER_XDISPLAY, PROVIDER_XGAME,
    PROVIDER_XGAMESAVE, PROVIDER_XNETWORKING, PROVIDER_XPACKAGE,
    PROVIDER_XPERSISTENT_LOCAL_STORAGE, PROVIDER_XSPEECH, PROVIDER_XSTORE, PROVIDER_XSYSTEM,
    PROVIDER_XUSER, PROVIDER_XUSER_DEVICE, S_OK, SYNTHETIC_PACKAGE_IDENTIFIER,
    SYNTHETIC_XBOX_TITLE_ID, SYNTHETIC_XUID, XAsyncCompletionRoutine, XAsyncProviderCallback,
    XAsyncProviderData, XAsyncWorkCallback, XErrorCallback, XGameRuntimeOptions,
    XNETWORKING_CONNECTIVITY_COST_UNKNOWN, XNETWORKING_CONNECTIVITY_LEVEL_NONE,
    XNETWORKING_DEFAULT_UDP_MULTIPLAYER_PORT, XNetworkingConnectivityHint,
    XPACKAGE_IDENTIFIER_MAX_LENGTH, XPACKAGE_MOUNT_PATH, XPackageChunkAvailability,
    XPackageChunkSelector, XPackageChunkSelectorValue, XPackageDetails, XPackageEnumerationScope,
    XPackageInstallationProgress, XPackageKind, XSYSTEM_DEVICE_TYPE_XBOX_SERIES_S,
    XSYSTEM_DEVICE_TYPE_XBOX_SERIES_X, XSystemAnalyticsInfo, XTaskQueueCallback, XTaskQueueHandle,
    XTaskQueuePortHandle, XUSER_AGE_GROUP_ADULT, XUSER_GAMERTAG_COMPONENT_CLASSIC,
    XUSER_GAMERTAG_COMPONENT_MODERN, XUSER_GAMERTAG_COMPONENT_MODERN_SUFFIX,
    XUSER_GAMERTAG_COMPONENT_UNIQUE_MODERN, XUSER_STATE_SIGNED_IN, XUserHandle, XVersion,
    local_user_profile, sanitize_user_gamertag, set_local_user_profile,
};
pub use self::exports::{register_gdk_exports, win64_query_api_impl};
pub use self::provider_async::IXAsyncProviderVtbl;
pub use self::provider_display::{
    IXDisplayProviderVtbl, XDisplayHdrModeInfo, XDisplayHdrModePreference, XDisplayHdrModeResult,
    XDisplayTimeoutDeferralHandle, win64_xdisplay_acquire_timeout_deferral,
    win64_xdisplay_close_timeout_deferral_handle, win64_xdisplay_try_enable_hdr_mode,
};
pub use self::provider_gamesave::{
    GameSaveBlobSummary, GameSaveBrowseError, GameSaveContainerSummary, GameSaveExportError,
    GameSaveInventory, GameSavePartitionSummary, GameSaveRootGuard, IXGameSaveProviderVtbl,
    ImportConflictPolicy, LOOSE_EXPORT_FORMAT, LOOSE_EXPORT_MANIFEST_FILENAME,
    LOOSE_EXPORT_SCHEMA_VERSION, LooseExportSummary, LooseImportSummary,
    XGAMESAVE_DEFAULT_QUOTA_BYTES, XGAMESAVE_MAX_CONTAINER_NAME_LEN,
    XGAMESAVE_MAX_UPDATE_SIZE_BYTES, XGameSaveBlob, XGameSaveBlobInfo, XGameSaveBlobInfoCallback,
    XGameSaveContainerHandle, XGameSaveContainerInfo, XGameSaveContainerInfoCallback,
    XGameSaveProviderHandle, XGameSaveUpdateHandle, browse_gamesave_root, clear_gamesave_root,
    delete_gamesave_container, enter_gamesave_root, export_loose_saves, import_loose_saves,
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
pub use self::provider_package::{
    IXPackageProviderVtbl, XPackageEnumerationCallback, XPackageInstallationMonitorHandle,
    XPackageInstallationProgressCallback, XPackageMountHandle,
    win64_xpackage_change_chunk_install_order, win64_xpackage_close_installation_monitor_handle,
    win64_xpackage_close_mount_handle, win64_xpackage_create_installation_monitor,
    win64_xpackage_enumerate_packages, win64_xpackage_estimate_download_size,
    win64_xpackage_find_chunk_availability, win64_xpackage_get_current_process_package_identifier,
    win64_xpackage_get_installation_progress, win64_xpackage_get_mount_path,
    win64_xpackage_get_mount_path_size, win64_xpackage_install_chunks_async,
    win64_xpackage_install_chunks_result, win64_xpackage_is_packaged_process,
    win64_xpackage_mount_with_ui_async, win64_xpackage_mount_with_ui_result,
    win64_xpackage_register_installation_progress_changed, win64_xpackage_uninstall_chunks,
    win64_xpackage_unregister_installation_progress_changed,
    win64_xpackage_unregister_package_installed, win64_xpackage_update_installation_monitor,
};
pub use self::provider_speech::{
    IXSpeechProviderVtbl, XSPEECH_SILENT_WAV_BYTES, XSPEECH_SYNTHETIC_VOICE_DESCRIPTION,
    XSPEECH_SYNTHETIC_VOICE_DISPLAY_NAME, XSPEECH_SYNTHETIC_VOICE_ID,
    XSPEECH_SYNTHETIC_VOICE_LANGUAGE, XSpeechSynthesizerHandle,
    XSpeechSynthesizerInstalledVoicesCallback, XSpeechSynthesizerStreamHandle,
    XSpeechSynthesizerVoiceGender, XSpeechSynthesizerVoiceInformation,
    win64_xspeech_synthesizer_close_handle, win64_xspeech_synthesizer_close_stream_handle,
    win64_xspeech_synthesizer_create, win64_xspeech_synthesizer_create_stream_from_ssml,
    win64_xspeech_synthesizer_create_stream_from_text,
    win64_xspeech_synthesizer_enumerate_installed_voices,
    win64_xspeech_synthesizer_get_stream_data, win64_xspeech_synthesizer_get_stream_data_size,
    win64_xspeech_synthesizer_set_custom_voice, win64_xspeech_synthesizer_set_default_voice,
};
pub use self::provider_storage::{
    IXPersistentLocalStorageProviderVtbl, PERSISTENT_LOCAL_STORAGE_PATH,
    PERSISTENT_LOCAL_STORAGE_TOTAL_BYTES, XPersistentLocalStorageSpaceInfo,
    win64_xpersistent_local_storage_get_path, win64_xpersistent_local_storage_get_path_size,
    win64_xpersistent_local_storage_get_space_info,
    win64_xpersistent_local_storage_prompt_user_for_space_async,
    win64_xpersistent_local_storage_prompt_user_for_space_result,
};
pub use self::provider_store::{
    IN_APP_OFFER_TOKEN_MAX_SIZE, IXStoreProviderVtbl, SKU_ID_SIZE, STORE_SKU_ID_SIZE,
    TRIAL_UNIQUE_ID_MAX_SIZE, XSTORE_CAN_LICENSE_STATUS_LICENSABLE,
    XSTORE_CAN_LICENSE_STATUS_NOT_APPLICABLE, XSTORE_CAN_LICENSE_STATUS_NOT_LICENSABLE_TO_USER,
    XSTORE_OFFLINE_LICENSE_EXPIRATION, XSTORE_OFFLINE_SKU_STORE_ID, XStoreAddonLicense,
    XStoreCanAcquireLicenseResult, XStoreContextHandle, XStoreGameLicense, XStoreLicenseHandle,
    XStorePackageUpdate, XStoreProductQueryHandle, win64_xstore_acquire_license_for_durables_async,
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
    win64_xstore_unregister_package_license_lost,
};
pub use self::provider_user::{IXUserGamertagProviderVtbl, IXUserProviderVtbl};
pub use self::provider_user_device::IXUserDeviceProviderVtbl;
pub use self::providers_system::{
    IXGameProviderVtbl, IXNetworkingProviderVtbl, IXSystemProviderVtbl,
};
pub use self::runtime::{
    win64_initialize_api_impl, win64_initialize_api_impl_ex, win64_initialize_api_impl_ex2,
    win64_uninitialize_api_impl, win64_xerror_report, win64_xerror_set_callback,
    win64_xerror_set_options, win64_xgame_runtime_initialize,
    win64_xgame_runtime_initialize_internal, win64_xgame_runtime_initialize_with_options,
    win64_xgame_runtime_uninitialize, win64_xthread_assert_not_time_sensitive,
    win64_xthread_is_time_sensitive, win64_xthread_set_time_sensitive,
};
pub use self::system::{
    win64_xgame_get_xbox_title_id, win64_xsystem_get_analytics_info,
    win64_xsystem_get_app_specific_device_id, win64_xsystem_get_console_id,
    win64_xsystem_get_device_type, win64_xsystem_get_installation_id,
    win64_xsystem_get_xbox_live_sandbox_id,
};
pub use self::task_queue::{
    XTaskQueueDispatchMode, XTaskQueuePort, win64_xtask_queue_close_handle,
    win64_xtask_queue_create, win64_xtask_queue_create_composite, win64_xtask_queue_dispatch,
    win64_xtask_queue_duplicate_handle, win64_xtask_queue_get_current_process_task_queue,
    win64_xtask_queue_get_port, win64_xtask_queue_set_current_process_task_queue,
    win64_xtask_queue_submit_callback, win64_xtask_queue_submit_delayed_callback,
};
pub use self::user::{
    win64_xuser_add_async, win64_xuser_add_result, win64_xuser_close_handle,
    win64_xuser_duplicate_handle, win64_xuser_get_gamertag, win64_xuser_get_id,
    win64_xuser_get_state,
};
