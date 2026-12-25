use std::ffi::c_void;
use std::sync::atomic::AtomicU32;

use super::super::async_ops::XAsyncBlock;
use super::super::common::XUserHandle;

/// Opaque handle to an initialized `XGameSave` provider.
pub type XGameSaveProviderHandle = *mut c_void;
/// Opaque handle to an `XGameSave` container.
pub type XGameSaveContainerHandle = *mut c_void;
/// Opaque handle to an `XGameSave` update context.
pub type XGameSaveUpdateHandle = *mut c_void;

/// Maximum permitted length of an `XGameSave` container name (excluding NUL).
pub const XGAMESAVE_MAX_CONTAINER_NAME_LEN: usize = 256;
/// Maximum permitted total write size within a single `XGameSave` update context (16 MiB).
pub const XGAMESAVE_MAX_UPDATE_SIZE_BYTES: usize = 16 * 1024 * 1024;
/// Default per-provider/user `XGameSave` storage quota (256 MiB).
pub const XGAMESAVE_DEFAULT_QUOTA_BYTES: u64 = 256 * 1024 * 1024;

pub(super) const MAX_SCID_LEN: usize = 256;
pub(super) const MAX_BLOB_NAME_LEN: usize = 256;
pub(super) const MAX_DISPLAY_NAME_LEN: usize = 512;
pub(super) const MAX_READ_BLOBS_PER_CALL: usize = 1024;

/// Clean-room `XGameSaveContainerInfo` matching the public Win64 GDK ABI layout (48 bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct XGameSaveContainerInfo {
    /// NUL-terminated container name.
    pub name: *const u8,
    /// NUL-terminated display name.
    pub display_name: *const u8,
    /// Number of blobs stored inside the container.
    pub blob_count: u32,
    /// Total byte size of all blobs stored inside the container.
    pub total_size: u64,
    /// Unix epoch timestamp (`time_t`) when the container was last updated.
    pub last_modified_time: i64,
    /// Whether local data differs from server-side data (always `false` offline).
    pub needs_sync: bool,
}

/// Clean-room `XGameSaveBlobInfo` matching the public Win64 GDK ABI layout (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct XGameSaveBlobInfo {
    /// NUL-terminated blob name.
    pub name: *const u8,
    /// Size of the blob payload in bytes.
    pub size: u32,
}

/// Clean-room `XGameSaveBlob` matching the public Win64 GDK ABI layout (24 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct XGameSaveBlob {
    /// Blob metadata (`name` and `size`).
    pub info: XGameSaveBlobInfo,
    /// Pointer to the blob payload bytes.
    pub data: *mut u8,
}

/// `XGameSaveContainerInfoCallback` signature (`extern "win64"`).
pub type XGameSaveContainerInfoCallback = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(info: *const XGameSaveContainerInfo, context: *mut c_void) -> bool
);

/// `XGameSaveBlobInfoCallback` signature (`extern "win64"`).
pub type XGameSaveBlobInfoCallback = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(info: *const XGameSaveBlobInfo, context: *mut c_void) -> bool
);

/// COM vtable for the `XGameSave` `QueryApiImpl` provider (30 slots matching `XGameSave.h`).
#[repr(C)]
pub struct IXGameSaveProviderVtbl {
    /// `IUnknown::QueryInterface` (slot 0, `+0x00`).
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, riid: *const u8, ppv: *mut *mut c_void) -> i32
    ),
    /// `IUnknown::AddRef` (slot 1, `+0x08`).
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IUnknown::Release` (slot 2, `+0x10`).
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `InitializeProvider` (slot 3, `+0x18`).
    pub initialize_provider: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            requesting_user: XUserHandle,
            configuration_id: *const u8,
            sync_on_demand: bool,
            provider: *mut XGameSaveProviderHandle,
        ) -> i32
    ),
    /// `InitializeProviderAsync` (slot 4, `+0x20`).
    pub initialize_provider_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            requesting_user: XUserHandle,
            configuration_id: *const u8,
            sync_on_demand: bool,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `InitializeProviderResult` (slot 5, `+0x28`).
    pub initialize_provider_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            provider: *mut XGameSaveProviderHandle,
        ) -> i32
    ),
    /// `CloseProvider` (slot 6, `+0x30`).
    pub close_provider: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, provider: XGameSaveProviderHandle)
    ),
    /// `GetRemainingQuota` (slot 7, `+0x38`).
    pub get_remaining_quota: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            provider: XGameSaveProviderHandle,
            remaining_quota: *mut i64,
        ) -> i32
    ),
    /// `GetRemainingQuotaAsync` (slot 8, `+0x40`).
    pub get_remaining_quota_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            provider: XGameSaveProviderHandle,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `GetRemainingQuotaResult` (slot 9, `+0x48`).
    pub get_remaining_quota_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            remaining_quota: *mut i64,
        ) -> i32
    ),
    /// `DeleteContainer` (slot 10, `+0x50`).
    pub delete_container: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            provider: XGameSaveProviderHandle,
            container_name: *const u8,
        ) -> i32
    ),
    /// `DeleteContainerAsync` (slot 11, `+0x58`).
    pub delete_container_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            provider: XGameSaveProviderHandle,
            container_name: *const u8,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `DeleteContainerResult` (slot 12, `+0x60`).
    pub delete_container_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, async_block: *mut XAsyncBlock) -> i32
    ),
    /// `GetContainerInfo` (slot 13, `+0x68`).
    pub get_container_info: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            provider: XGameSaveProviderHandle,
            container_name: *const u8,
            context: *mut c_void,
            callback: Option<XGameSaveContainerInfoCallback>,
        ) -> i32
    ),
    /// `EnumerateContainerInfo` (slot 14, `+0x70`).
    pub enumerate_container_info: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            provider: XGameSaveProviderHandle,
            context: *mut c_void,
            callback: Option<XGameSaveContainerInfoCallback>,
        ) -> i32
    ),
    /// `EnumerateContainerInfoByName` (slot 15, `+0x78`).
    pub enumerate_container_info_by_name: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            provider: XGameSaveProviderHandle,
            container_name_prefix: *const u8,
            context: *mut c_void,
            callback: Option<XGameSaveContainerInfoCallback>,
        ) -> i32
    ),
    /// `CreateContainer` (slot 16, `+0x80`).
    pub create_container: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            provider: XGameSaveProviderHandle,
            container_name: *const u8,
            container_context: *mut XGameSaveContainerHandle,
        ) -> i32
    ),
    /// `CloseContainer` (slot 17, `+0x88`).
    pub close_container: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, container: XGameSaveContainerHandle)
    ),
    /// `EnumerateBlobInfo` (slot 18, `+0x90`).
    pub enumerate_blob_info: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            container: XGameSaveContainerHandle,
            context: *mut c_void,
            callback: Option<XGameSaveBlobInfoCallback>,
        ) -> i32
    ),
    /// `EnumerateBlobInfoByName` (slot 19, `+0x98`).
    pub enumerate_blob_info_by_name: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            container: XGameSaveContainerHandle,
            blob_name_prefix: *const u8,
            context: *mut c_void,
            callback: Option<XGameSaveBlobInfoCallback>,
        ) -> i32
    ),
    /// `ReadBlobData` (slot 20, `+0xA0`).
    pub read_blob_data: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            container: XGameSaveContainerHandle,
            blob_names: *const *const u8,
            count_of_blobs: *mut u32,
            blobs_size: usize,
            blob_data: *mut XGameSaveBlob,
        ) -> i32
    ),
    /// `ReadBlobDataAsync` (slot 21, `+0xA8`).
    pub read_blob_data_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            container: XGameSaveContainerHandle,
            blob_names: *const *const u8,
            count_of_blobs: u32,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `ReadBlobDataResult` (slot 22, `+0xB0`).
    pub read_blob_data_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            async_block: *mut XAsyncBlock,
            blobs_size: usize,
            blob_data: *mut XGameSaveBlob,
            count_of_blobs: *mut u32,
        ) -> i32
    ),
    /// `CreateUpdate` (slot 23, `+0xB8`).
    pub create_update: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            container: XGameSaveContainerHandle,
            container_display_name: *const u8,
            update_context: *mut XGameSaveUpdateHandle,
        ) -> i32
    ),
    /// `CloseUpdate` (slot 24, `+0xC0`).
    pub close_update: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, update_context: XGameSaveUpdateHandle)
    ),
    /// `SubmitBlobWrite` (slot 25, `+0xC8`).
    pub submit_blob_write: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            update_context: XGameSaveUpdateHandle,
            blob_name: *const u8,
            data: *const u8,
            byte_count: usize,
        ) -> i32
    ),
    /// `SubmitBlobDelete` (slot 26, `+0xD0`).
    pub submit_blob_delete: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            update_context: XGameSaveUpdateHandle,
            blob_name: *const u8,
        ) -> i32
    ),
    /// `SubmitUpdate` (slot 27, `+0xD8`).
    pub submit_update: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, update_context: XGameSaveUpdateHandle) -> i32
    ),
    /// `SubmitUpdateAsync` (slot 28, `+0xE0`).
    pub submit_update_async: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            update_context: XGameSaveUpdateHandle,
            async_block: *mut XAsyncBlock,
        ) -> i32
    ),
    /// `SubmitUpdateResult` (slot 29, `+0xE8`).
    pub submit_update_result: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, async_block: *mut XAsyncBlock) -> i32
    ),
}

#[repr(C)]
pub(in super::super) struct XGameSaveProviderObject {
    pub(in super::super) lp_vtbl: *const IXGameSaveProviderVtbl,
    pub(in super::super) refcount: AtomicU32,
}
