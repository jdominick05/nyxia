//! Clean-room Xbox GDK / GameCore runtime HLE (`XGameRuntime`, `XTaskQueue`,
//! `XAsync`, `XUser`, `XSystem`, `XNetworking`).
//!
//! Implemented strictly from public Microsoft GDK documentation.

mod async_ops;
mod common;
mod exports;
mod provider_async;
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
    E_GAMEUSER_FAILED_TO_GET_TOKEN, E_GAMEUSER_USER_NOT_FOUND, E_HANDLE, E_INSUFFICIENT_BUFFER,
    E_INVALIDARG, E_NOINTERFACE, E_PENDING, E_POINTER, GdkGuid, IID_XGAME_PROVIDER,
    IID_XNETWORKING_PROVIDER, IID_XSYSTEM_PROVIDER, IID_XUSER_DEVICE, IID_XUSER_GAMERTAG,
    IID_XUSER_PROVIDER, LocalUserProfile, MAX_USER_GAMERTAG_BYTES, PROVIDER_XASYNC, PROVIDER_XGAME,
    PROVIDER_XNETWORKING, PROVIDER_XSYSTEM, PROVIDER_XUSER, PROVIDER_XUSER_DEVICE, S_OK,
    SYNTHETIC_XBOX_TITLE_ID, SYNTHETIC_XUID, XAsyncCompletionRoutine, XAsyncProviderCallback,
    XAsyncProviderData, XAsyncWorkCallback, XErrorCallback, XGameRuntimeOptions,
    XNETWORKING_CONNECTIVITY_COST_UNKNOWN, XNETWORKING_CONNECTIVITY_LEVEL_NONE,
    XNETWORKING_DEFAULT_UDP_MULTIPLAYER_PORT, XNetworkingConnectivityHint,
    XSYSTEM_DEVICE_TYPE_XBOX_SERIES_S, XSYSTEM_DEVICE_TYPE_XBOX_SERIES_X, XSystemAnalyticsInfo,
    XTaskQueueCallback, XTaskQueueHandle, XTaskQueuePortHandle, XUSER_AGE_GROUP_ADULT,
    XUSER_GAMERTAG_COMPONENT_CLASSIC, XUSER_GAMERTAG_COMPONENT_MODERN,
    XUSER_GAMERTAG_COMPONENT_MODERN_SUFFIX, XUSER_GAMERTAG_COMPONENT_UNIQUE_MODERN,
    XUSER_STATE_SIGNED_IN, XUserHandle, XVersion, local_user_profile, sanitize_user_gamertag,
    set_local_user_profile,
};
pub use self::exports::{register_gdk_exports, win64_query_api_impl};
pub use self::provider_async::IXAsyncProviderVtbl;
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
