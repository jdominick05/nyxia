//! Clean-room `XGameSave` provider (`IXGameSaveProvider`) keyed by `(SCID, XUID)`.
//!
//! Saves run strictly in memory by default (`None` persistence root). When a host
//! root is configured via [`enter_gamesave_root`], containers are lazily loaded and
//! atomically persisted using hashed ASCII filenames and a versioned binary format
//! that never embeds raw guest names in host paths.

mod browse;
mod export;
mod ffi;
mod persistence;
mod provider_vtbl;
mod state;
mod types;

#[cfg(test)]
mod tests;

pub use self::browse::{
    GameSaveBlobSummary, GameSaveBrowseError, GameSaveContainerSummary, GameSaveInventory,
    GameSavePartitionSummary, browse_gamesave_root, clear_gamesave_root, delete_gamesave_container,
};
pub use self::export::{
    GameSaveExportError, ImportConflictPolicy, LOOSE_EXPORT_FORMAT, LOOSE_EXPORT_MANIFEST_FILENAME,
    LOOSE_EXPORT_SCHEMA_VERSION, LooseExportSummary, LooseImportSummary, export_loose_saves,
    import_loose_saves,
};

pub use self::ffi::{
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
pub(super) use self::provider_vtbl::xgame_save_provider_vtbl;
pub use self::state::{GameSaveRootGuard, enter_gamesave_root};
pub(super) use self::types::XGameSaveProviderObject;
pub use self::types::{
    IXGameSaveProviderVtbl, XGAMESAVE_DEFAULT_QUOTA_BYTES, XGAMESAVE_MAX_CONTAINER_NAME_LEN,
    XGAMESAVE_MAX_UPDATE_SIZE_BYTES, XGameSaveBlob, XGameSaveBlobInfo, XGameSaveBlobInfoCallback,
    XGameSaveContainerHandle, XGameSaveContainerInfo, XGameSaveContainerInfoCallback,
    XGameSaveProviderHandle, XGameSaveUpdateHandle,
};
