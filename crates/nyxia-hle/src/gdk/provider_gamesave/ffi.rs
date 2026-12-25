use std::collections::BTreeMap;
use std::ffi::c_void;

use super::super::async_ops::{
    AsyncStatus, XAsyncBlock, complete_async_block, complete_async_block_with_size,
    init_async_block, lookup_async_block, win64_xasync_get_status,
};
use super::super::common::{
    E_ABORT, E_FAIL, E_GS_BLOB_NOT_FOUND, E_GS_INVALID_CONTAINER_NAME, E_GS_UPDATE_TOO_BIG,
    E_HANDLE, E_INVALIDARG, E_PENDING, E_POINTER, S_OK, XUserHandle,
};
use super::persistence::{
    alloc_provider_for_user, commit_update, delete_container_from_disk, deserialize_blobs,
    invoke_blob_callbacks, invoke_container_callbacks, pack_blobs_into_buffer, packed_blobs_size,
    query_remaining_quota, read_container_name, read_cstr_bounded, resolve_requested_blobs,
    serialize_blobs, snapshot_blobs, snapshot_containers, trace_gamesave_persist_diag,
};
use super::state::{ContainerState, GAMESAVE, PartitionKey, PendingBlobOp, UpdateState};
use super::types::{
    MAX_BLOB_NAME_LEN, MAX_DISPLAY_NAME_LEN, XGAMESAVE_MAX_CONTAINER_NAME_LEN,
    XGAMESAVE_MAX_UPDATE_SIZE_BYTES, XGameSaveBlob, XGameSaveBlobInfoCallback,
    XGameSaveContainerHandle, XGameSaveContainerInfoCallback, XGameSaveProviderHandle,
    XGameSaveUpdateHandle,
};

#[inline]
fn trace_gamesave_err(op: &str, hr: i32) -> i32 {
    if hr < 0 && crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!("{op} -> {:#010x}", hr as u32));
    }
    hr
}

nyxia_guest_fn! {
/// `XGameSaveInitializeProvider(requesting_user, configuration_id, sync_on_demand, provider) -> HRESULT`.
///
/// # Safety
///
/// `configuration_id` must be a readable NUL-terminated UTF-8 string and `provider` must be writable.
pub unsafe extern "win64" fn win64_xgame_save_initialize_provider(
    requesting_user: XUserHandle,
    configuration_id: *const u8,
    _sync_on_demand: bool,
    provider: *mut XGameSaveProviderHandle,
) -> i32 {
    if provider.is_null() {
        return trace_gamesave_err("XGameSaveInitializeProvider", E_POINTER);
    }
    // SAFETY: `provider` is non-null and writable.
    unsafe {
        *provider = std::ptr::null_mut();
    }
    match alloc_provider_for_user(requesting_user, configuration_id) {
        Ok(handle) => {
            // SAFETY: `provider` is non-null and writable.
            unsafe {
                *provider = handle;
            }
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "XGameSaveInitializeProvider() -> S_OK (handle={:#x})",
                    handle as usize
                ));
            }
            S_OK
        }
        Err(hr) => trace_gamesave_err("XGameSaveInitializeProvider", hr),
    }
}
}

nyxia_guest_fn! {
/// `XGameSaveInitializeProviderAsync(requesting_user, configuration_id, sync_on_demand, async_block) -> HRESULT`.
///
/// # Safety
///
/// `configuration_id` must be readable and `async_block` must be valid and writable.
pub unsafe extern "win64" fn win64_xgame_save_initialize_provider_async(
    requesting_user: XUserHandle,
    configuration_id: *const u8,
    _sync_on_demand: bool,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if async_block.is_null() {
        return trace_gamesave_err("XGameSaveInitializeProviderAsync", E_POINTER);
    }
    let handle = match alloc_provider_for_user(requesting_user, configuration_id) {
        Ok(h) => h,
        Err(hr) => return trace_gamesave_err("XGameSaveInitializeProviderAsync", hr),
    };
    // SAFETY: `async_block` is non-null and writable.
    if unsafe { init_async_block(async_block) }.is_none() {
        win64_xgame_save_close_provider(handle);
        return trace_gamesave_err("XGameSaveInitializeProviderAsync", E_FAIL);
    }
    let raw = handle as usize as u64;
    // SAFETY: `async_block` was initialized above.
    unsafe {
        complete_async_block(async_block, S_OK, raw.to_le_bytes().to_vec());
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "XGameSaveInitializeProviderAsync() -> S_OK (handle={:#x})",
            handle as usize
        ));
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XGameSaveInitializeProviderResult(async_block, provider) -> HRESULT`.
///
/// # Safety
///
/// `async_block` and `provider` must be valid pointers.
pub unsafe extern "win64" fn win64_xgame_save_initialize_provider_result(
    async_block: *mut XAsyncBlock,
    provider: *mut XGameSaveProviderHandle,
) -> i32 {
    if async_block.is_null() || provider.is_null() {
        return trace_gamesave_err("XGameSaveInitializeProviderResult", E_POINTER);
    }
    // SAFETY: `provider` is non-null and writable.
    unsafe {
        *provider = std::ptr::null_mut();
    }
    // SAFETY: caller guarantees `async_block` is valid.
    let Some(state) = (unsafe { lookup_async_block(async_block) }) else {
        return trace_gamesave_err("XGameSaveInitializeProviderResult", E_INVALIDARG);
    };
    let guard = state.status.lock().unwrap_or_else(|e| e.into_inner());
    match &*guard {
        AsyncStatus::Pending => E_PENDING,
        AsyncStatus::Canceled => trace_gamesave_err("XGameSaveInitializeProviderResult", E_ABORT),
        AsyncStatus::Completed {
            result, payload, ..
        } => {
            if *result != S_OK {
                return trace_gamesave_err("XGameSaveInitializeProviderResult", *result);
            }
            if payload.len() < 8 {
                return trace_gamesave_err("XGameSaveInitializeProviderResult", E_FAIL);
            }
            let raw = u64::from_le_bytes(payload[0..8].try_into().unwrap_or([0; 8]));
            // SAFETY: `provider` is non-null and writable.
            unsafe {
                *provider = raw as usize as XGameSaveProviderHandle;
            }
            if crate::trace::hle_trace_stderr_enabled() {
                crate::trace::record_hle_call(format!(
                    "XGameSaveInitializeProviderResult() -> S_OK (handle={:#x})",
                    raw as usize
                ));
            }
            S_OK
        }
    }
}
}

nyxia_guest_fn! {
/// `XGameSaveCloseProvider(provider)`.
pub extern "win64" fn win64_xgame_save_close_provider(provider: XGameSaveProviderHandle) {
    if provider.is_null() {
        return;
    }
    let mut guard = GAMESAVE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(removed) = guard.providers.remove(&(provider as usize))
        && let Some(root) = removed.root.as_deref()
    {
        guard.gc_root_if_idle(root);
    }
}
}

nyxia_guest_fn! {
/// `XGameSaveGetRemainingQuota(provider, remaining_quota) -> HRESULT`.
///
/// # Safety
///
/// `remaining_quota` must be a valid writable pointer.
pub unsafe extern "win64" fn win64_xgame_save_get_remaining_quota(
    provider: XGameSaveProviderHandle,
    remaining_quota: *mut i64,
) -> i32 {
    if remaining_quota.is_null() {
        return trace_gamesave_err("XGameSaveGetRemainingQuota", E_POINTER);
    }
    match query_remaining_quota(provider) {
        Ok(rem) => {
            // SAFETY: `remaining_quota` is non-null and writable.
            unsafe {
                std::ptr::write_unaligned(remaining_quota, rem);
            }
            S_OK
        }
        Err(hr) => trace_gamesave_err("XGameSaveGetRemainingQuota", hr),
    }
}
}

nyxia_guest_fn! {
/// `XGameSaveGetRemainingQuotaAsync(provider, async_block) -> HRESULT`.
///
/// # Safety
///
/// `async_block` must be valid and writable.
pub unsafe extern "win64" fn win64_xgame_save_get_remaining_quota_async(
    provider: XGameSaveProviderHandle,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if async_block.is_null() {
        return trace_gamesave_err("XGameSaveGetRemainingQuotaAsync", E_POINTER);
    }
    let rem = match query_remaining_quota(provider) {
        Ok(v) => v,
        Err(hr) => return trace_gamesave_err("XGameSaveGetRemainingQuotaAsync", hr),
    };
    // SAFETY: `async_block` is non-null and writable.
    if unsafe { init_async_block(async_block) }.is_none() {
        return trace_gamesave_err("XGameSaveGetRemainingQuotaAsync", E_FAIL);
    }
    // SAFETY: `async_block` was initialized above.
    unsafe {
        complete_async_block(async_block, S_OK, rem.to_le_bytes().to_vec());
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XGameSaveGetRemainingQuotaResult(async_block, remaining_quota) -> HRESULT`.
///
/// # Safety
///
/// `async_block` and `remaining_quota` must be valid pointers.
pub unsafe extern "win64" fn win64_xgame_save_get_remaining_quota_result(
    async_block: *mut XAsyncBlock,
    remaining_quota: *mut i64,
) -> i32 {
    if async_block.is_null() || remaining_quota.is_null() {
        return trace_gamesave_err("XGameSaveGetRemainingQuotaResult", E_POINTER);
    }
    // SAFETY: caller guarantees `async_block` is valid.
    let Some(state) = (unsafe { lookup_async_block(async_block) }) else {
        return trace_gamesave_err("XGameSaveGetRemainingQuotaResult", E_INVALIDARG);
    };
    let guard = state.status.lock().unwrap_or_else(|e| e.into_inner());
    match &*guard {
        AsyncStatus::Pending => E_PENDING,
        AsyncStatus::Canceled => trace_gamesave_err("XGameSaveGetRemainingQuotaResult", E_ABORT),
        AsyncStatus::Completed {
            result, payload, ..
        } => {
            if *result != S_OK {
                return trace_gamesave_err("XGameSaveGetRemainingQuotaResult", *result);
            }
            if payload.len() < 8 {
                return trace_gamesave_err("XGameSaveGetRemainingQuotaResult", E_FAIL);
            }
            let rem = i64::from_le_bytes(payload[0..8].try_into().unwrap_or([0; 8]));
            // SAFETY: `remaining_quota` is non-null and writable.
            unsafe {
                std::ptr::write_unaligned(remaining_quota, rem);
            }
            S_OK
        }
    }
}
}

nyxia_guest_fn! {
/// `XGameSaveDeleteContainer(provider, container_name) -> HRESULT`.
///
/// # Safety
///
/// `container_name` must be a readable NUL-terminated string.
pub unsafe extern "win64" fn win64_xgame_save_delete_container(
    provider: XGameSaveProviderHandle,
    container_name: *const u8,
) -> i32 {
    if provider.is_null() {
        return trace_gamesave_err("XGameSaveDeleteContainer", E_HANDLE);
    }
    // SAFETY: validates bounded container name.
    let name = match unsafe { read_container_name(container_name) } {
        Ok(n) => n,
        Err(hr) => return trace_gamesave_err("XGameSaveDeleteContainer", hr),
    };
    let mut guard = GAMESAVE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(pk) = guard.providers.get(&(provider as usize)).map(|p| PartitionKey {
        root: p.root.clone(),
        key: p.key.clone(),
    }) else {
        return trace_gamesave_err("XGameSaveDeleteContainer", E_HANDLE);
    };
    guard.ensure_partition_loaded(&pk);
    if let Some(root) = pk.root.as_deref()
        && let Err(reason) = delete_container_from_disk(root, &pk.key, &name)
    {
        trace_gamesave_persist_diag("delete", reason);
        return trace_gamesave_err("XGameSaveDeleteContainer", E_FAIL);
    }
    if let Some(partition) = guard.partitions.get_mut(&pk) {
        partition.containers.remove(&name);
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XGameSaveDeleteContainerAsync(provider, container_name, async_block) -> HRESULT`.
///
/// # Safety
///
/// `container_name` must be readable and `async_block` must be valid and writable.
pub unsafe extern "win64" fn win64_xgame_save_delete_container_async(
    provider: XGameSaveProviderHandle,
    container_name: *const u8,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if async_block.is_null() {
        return trace_gamesave_err("XGameSaveDeleteContainerAsync", E_POINTER);
    }
    // SAFETY: delegates validation and delete.
    let hr = unsafe { win64_xgame_save_delete_container(provider, container_name) };
    if hr != S_OK {
        return trace_gamesave_err("XGameSaveDeleteContainerAsync", hr);
    }
    // SAFETY: `async_block` is non-null and writable.
    if unsafe { init_async_block(async_block) }.is_none() {
        return trace_gamesave_err("XGameSaveDeleteContainerAsync", E_FAIL);
    }
    // SAFETY: `async_block` was initialized above.
    unsafe {
        complete_async_block(async_block, S_OK, Vec::new());
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XGameSaveDeleteContainerResult(async_block) -> HRESULT`.
///
/// # Safety
///
/// `async_block` must point to a valid [`XAsyncBlock`].
pub unsafe extern "win64" fn win64_xgame_save_delete_container_result(
    async_block: *mut XAsyncBlock,
) -> i32 {
    if async_block.is_null() {
        return trace_gamesave_err("XGameSaveDeleteContainerResult", E_POINTER);
    }
    // SAFETY: delegates to `win64_xasync_get_status`.
    let hr = unsafe { win64_xasync_get_status(async_block, false) };
    trace_gamesave_err("XGameSaveDeleteContainerResult", hr)
}
}

nyxia_guest_fn! {
/// `XGameSaveGetContainerInfo(provider, container_name, context, callback) -> HRESULT`.
///
/// # Safety
///
/// `container_name` must be readable and `callback` (if present) must match
/// [`XGameSaveContainerInfoCallback`].
pub unsafe extern "win64" fn win64_xgame_save_get_container_info(
    provider: XGameSaveProviderHandle,
    container_name: *const u8,
    context: *mut c_void,
    callback: Option<XGameSaveContainerInfoCallback>,
) -> i32 {
    let Some(cb) = callback else {
        return trace_gamesave_err("XGameSaveGetContainerInfo", E_INVALIDARG);
    };
    // SAFETY: validates bounded container name.
    let name = match unsafe { read_container_name(container_name) } {
        Ok(n) => n,
        Err(hr) => return trace_gamesave_err("XGameSaveGetContainerInfo", hr),
    };
    let snapshots = match snapshot_containers(provider, Some(&name), true) {
        Ok(s) => s,
        Err(hr) => return trace_gamesave_err("XGameSaveGetContainerInfo", hr),
    };
    // Lock is dropped before invoking the guest callback.
    invoke_container_callbacks(snapshots, context, cb);
    S_OK
}
}

nyxia_guest_fn! {
/// `XGameSaveEnumerateContainerInfo(provider, context, callback) -> HRESULT`.
///
/// # Safety
///
/// `callback` (if present) must match [`XGameSaveContainerInfoCallback`].
pub unsafe extern "win64" fn win64_xgame_save_enumerate_container_info(
    provider: XGameSaveProviderHandle,
    context: *mut c_void,
    callback: Option<XGameSaveContainerInfoCallback>,
) -> i32 {
    let Some(cb) = callback else {
        return trace_gamesave_err("XGameSaveEnumerateContainerInfo", E_INVALIDARG);
    };
    let snapshots = match snapshot_containers(provider, None, false) {
        Ok(s) => s,
        Err(hr) => return trace_gamesave_err("XGameSaveEnumerateContainerInfo", hr),
    };
    let count = snapshots.len();
    // Lock is dropped before invoking the guest callback.
    invoke_container_callbacks(snapshots, context, cb);
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "XGameSaveEnumerateContainerInfo(count={count}) -> S_OK"
        ));
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XGameSaveEnumerateContainerInfoByName(provider, container_name_prefix, context, callback) -> HRESULT`.
///
/// # Safety
///
/// `container_name_prefix` (if non-null) must be readable and `callback` (if present)
/// must match [`XGameSaveContainerInfoCallback`].
pub unsafe extern "win64" fn win64_xgame_save_enumerate_container_info_by_name(
    provider: XGameSaveProviderHandle,
    container_name_prefix: *const u8,
    context: *mut c_void,
    callback: Option<XGameSaveContainerInfoCallback>,
) -> i32 {
    let Some(cb) = callback else {
        return trace_gamesave_err("XGameSaveEnumerateContainerInfoByName", E_INVALIDARG);
    };
    let prefix = if container_name_prefix.is_null() {
        None
    } else {
        // SAFETY: scan bounded prefix string.
        let Some(p) = (unsafe {
            read_cstr_bounded(container_name_prefix, XGAMESAVE_MAX_CONTAINER_NAME_LEN)
        }) else {
            return trace_gamesave_err(
                "XGameSaveEnumerateContainerInfoByName",
                E_GS_INVALID_CONTAINER_NAME,
            );
        };
        Some(p)
    };
    let snapshots = match snapshot_containers(provider, prefix.as_deref(), false) {
        Ok(s) => s,
        Err(hr) => return trace_gamesave_err("XGameSaveEnumerateContainerInfoByName", hr),
    };
    let count = snapshots.len();
    // Lock is dropped before invoking the guest callback.
    invoke_container_callbacks(snapshots, context, cb);
    if crate::trace::hle_trace_stderr_enabled() {
        let prefix_len = prefix.as_ref().map_or(0, String::len);
        crate::trace::record_hle_call(format!(
            "XGameSaveEnumerateContainerInfoByName(prefix_len={prefix_len}, count={count}) -> S_OK"
        ));
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XGameSaveCreateContainer(provider, container_name, container_context) -> HRESULT`.
///
/// # Safety
///
/// `container_name` must be readable and `container_context` must be writable.
pub unsafe extern "win64" fn win64_xgame_save_create_container(
    provider: XGameSaveProviderHandle,
    container_name: *const u8,
    container_context: *mut XGameSaveContainerHandle,
) -> i32 {
    if container_context.is_null() {
        return trace_gamesave_err("XGameSaveCreateContainer", E_POINTER);
    }
    // SAFETY: `container_context` is non-null and writable.
    unsafe {
        *container_context = std::ptr::null_mut();
    }
    if provider.is_null() {
        return trace_gamesave_err("XGameSaveCreateContainer", E_HANDLE);
    }
    // SAFETY: validates bounded container name.
    let name = match unsafe { read_container_name(container_name) } {
        Ok(n) => n,
        Err(hr) => return trace_gamesave_err("XGameSaveCreateContainer", hr),
    };
    let mut guard = GAMESAVE.lock().unwrap_or_else(|e| e.into_inner());
    let Some((root, key)) = guard
        .providers
        .get(&(provider as usize))
        .map(|p| (p.root.clone(), p.key.clone()))
    else {
        return trace_gamesave_err("XGameSaveCreateContainer", E_HANDLE);
    };
    let id = guard.alloc_id();
    let name_len = name.len();
    guard
        .containers
        .insert(id, ContainerState { root, key, name });
    // SAFETY: `container_context` is non-null and writable.
    unsafe {
        *container_context = id as XGameSaveContainerHandle;
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "XGameSaveCreateContainer(name_len={name_len}) -> S_OK (handle={id:#x})"
        ));
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XGameSaveCloseContainer(container)`.
pub extern "win64" fn win64_xgame_save_close_container(container: XGameSaveContainerHandle) {
    if container.is_null() {
        return;
    }
    let mut guard = GAMESAVE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(removed) = guard.containers.remove(&(container as usize))
        && let Some(root) = removed.root.as_deref()
    {
        guard.gc_root_if_idle(root);
    }
}
}

nyxia_guest_fn! {
/// `XGameSaveEnumerateBlobInfo(container, context, callback) -> HRESULT`.
///
/// # Safety
///
/// `callback` (if present) must match [`XGameSaveBlobInfoCallback`].
pub unsafe extern "win64" fn win64_xgame_save_enumerate_blob_info(
    container: XGameSaveContainerHandle,
    context: *mut c_void,
    callback: Option<XGameSaveBlobInfoCallback>,
) -> i32 {
    let Some(cb) = callback else {
        return trace_gamesave_err("XGameSaveEnumerateBlobInfo", E_INVALIDARG);
    };
    let snapshots = match snapshot_blobs(container, None) {
        Ok(s) => s,
        Err(hr) => return trace_gamesave_err("XGameSaveEnumerateBlobInfo", hr),
    };
    // Lock is dropped before invoking the guest callback.
    invoke_blob_callbacks(snapshots, context, cb);
    S_OK
}
}

nyxia_guest_fn! {
/// `XGameSaveEnumerateBlobInfoByName(container, blob_name_prefix, context, callback) -> HRESULT`.
///
/// # Safety
///
/// `blob_name_prefix` (if non-null) must be readable and `callback` (if present)
/// must match [`XGameSaveBlobInfoCallback`].
pub unsafe extern "win64" fn win64_xgame_save_enumerate_blob_info_by_name(
    container: XGameSaveContainerHandle,
    blob_name_prefix: *const u8,
    context: *mut c_void,
    callback: Option<XGameSaveBlobInfoCallback>,
) -> i32 {
    let Some(cb) = callback else {
        return trace_gamesave_err("XGameSaveEnumerateBlobInfoByName", E_INVALIDARG);
    };
    let prefix = if blob_name_prefix.is_null() {
        None
    } else {
        // SAFETY: scan bounded prefix string.
        let Some(p) = (unsafe { read_cstr_bounded(blob_name_prefix, MAX_BLOB_NAME_LEN) }) else {
            return trace_gamesave_err("XGameSaveEnumerateBlobInfoByName", E_INVALIDARG);
        };
        Some(p)
    };
    let snapshots = match snapshot_blobs(container, prefix.as_deref()) {
        Ok(s) => s,
        Err(hr) => return trace_gamesave_err("XGameSaveEnumerateBlobInfoByName", hr),
    };
    // Lock is dropped before invoking the guest callback.
    invoke_blob_callbacks(snapshots, context, cb);
    S_OK
}
}

nyxia_guest_fn! {
/// `XGameSaveReadBlobData(container, blob_names, count_of_blobs, blobs_size, blob_data) -> HRESULT`.
///
/// # Safety
///
/// `count_of_blobs` must be writable, `blob_names` must contain `*count_of_blobs` readable
/// NUL-terminated strings, and `blob_data` (if non-null) must be writable for `blobs_size` bytes.
pub unsafe extern "win64" fn win64_xgame_save_read_blob_data(
    container: XGameSaveContainerHandle,
    blob_names: *const *const u8,
    count_of_blobs: *mut u32,
    blobs_size: usize,
    blob_data: *mut XGameSaveBlob,
) -> i32 {
    if count_of_blobs.is_null() {
        return trace_gamesave_err("XGameSaveReadBlobData", E_POINTER);
    }
    // SAFETY: `count_of_blobs` is non-null and readable.
    let count = unsafe { std::ptr::read_unaligned(count_of_blobs) } as usize;
    // SAFETY: reads `count` entries from `blob_names`.
    let blobs = match unsafe {
        resolve_requested_blobs(
            container,
            blob_names,
            count,
            Some((blobs_size, !blob_data.is_null())),
        )
    } {
        Ok(b) => b,
        Err(hr) => {
            // SAFETY: `count_of_blobs` is non-null and writable.
            unsafe {
                std::ptr::write_unaligned(count_of_blobs, 0);
            }
            return trace_gamesave_err("XGameSaveReadBlobData", hr);
        }
    };
    // SAFETY: packs into caller buffer only if `blobs_size >= required`.
    let hr = unsafe { pack_blobs_into_buffer(&blobs, blobs_size, blob_data, count_of_blobs) };
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "XGameSaveReadBlobData(count={}) -> {:#010x}",
            blobs.len(),
            hr as u32
        ));
    }
    hr
}
}

nyxia_guest_fn! {
/// `XGameSaveReadBlobDataAsync(container, blob_names, count_of_blobs, async_block) -> HRESULT`.
///
/// # Safety
///
/// `blob_names` must contain `count_of_blobs` readable strings and `async_block` must be writable.
pub unsafe extern "win64" fn win64_xgame_save_read_blob_data_async(
    container: XGameSaveContainerHandle,
    blob_names: *const *const u8,
    count_of_blobs: u32,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if async_block.is_null() {
        return trace_gamesave_err("XGameSaveReadBlobDataAsync", E_POINTER);
    }
    // SAFETY: reads `count_of_blobs` entries from `blob_names`.
    let res =
        unsafe { resolve_requested_blobs(container, blob_names, count_of_blobs as usize, None) };
    // Immediate argument/handle errors fail synchronously; missing blobs complete asynchronously.
    let (completion_hr, payload, required_size) = match res {
        Ok(blobs) => {
            let required = packed_blobs_size(&blobs);
            let encoded = serialize_blobs(&blobs);
            (S_OK, encoded, required)
        }
        Err(E_GS_BLOB_NOT_FOUND) => (E_GS_BLOB_NOT_FOUND, Vec::new(), 0),
        Err(hr) => return trace_gamesave_err("XGameSaveReadBlobDataAsync", hr),
    };
    // SAFETY: `async_block` is non-null and writable.
    if unsafe { init_async_block(async_block) }.is_none() {
        return trace_gamesave_err("XGameSaveReadBlobDataAsync", E_FAIL);
    }
    // SAFETY: `async_block` was initialized above.
    unsafe {
        complete_async_block_with_size(async_block, completion_hr, payload, required_size);
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "XGameSaveReadBlobDataAsync(count={count_of_blobs}, completion_hr={:#010x}) -> S_OK",
            completion_hr as u32
        ));
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XGameSaveReadBlobDataResult(async_block, blobs_size, blob_data, count_of_blobs) -> HRESULT`.
///
/// # Safety
///
/// `async_block` must be valid, `blob_data` (if non-null) must be writable for `blobs_size`
/// bytes, and `count_of_blobs` (if non-null) must be writable.
pub unsafe extern "win64" fn win64_xgame_save_read_blob_data_result(
    async_block: *mut XAsyncBlock,
    blobs_size: usize,
    blob_data: *mut XGameSaveBlob,
    count_of_blobs: *mut u32,
) -> i32 {
    if async_block.is_null() {
        return trace_gamesave_err("XGameSaveReadBlobDataResult", E_POINTER);
    }
    // SAFETY: caller guarantees `async_block` is valid.
    let Some(state) = (unsafe { lookup_async_block(async_block) }) else {
        return trace_gamesave_err("XGameSaveReadBlobDataResult", E_INVALIDARG);
    };
    let (result, payload) = {
        let guard = state.status.lock().unwrap_or_else(|e| e.into_inner());
        match &*guard {
            AsyncStatus::Pending => return E_PENDING,
            AsyncStatus::Canceled => {
                return trace_gamesave_err("XGameSaveReadBlobDataResult", E_ABORT);
            }
            AsyncStatus::Completed {
                result, payload, ..
            } => (*result, payload.clone()),
        }
    };
    if result != S_OK {
        if !count_of_blobs.is_null() {
            // SAFETY: caller validated `count_of_blobs`.
            unsafe {
                std::ptr::write_unaligned(count_of_blobs, 0);
            }
        }
        return trace_gamesave_err("XGameSaveReadBlobDataResult", result);
    }
    let Some(blobs) = deserialize_blobs(&payload) else {
        return trace_gamesave_err("XGameSaveReadBlobDataResult", E_FAIL);
    };
    // SAFETY: packs into caller buffer only if `blobs_size >= required`.
    let hr = unsafe { pack_blobs_into_buffer(&blobs, blobs_size, blob_data, count_of_blobs) };
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "XGameSaveReadBlobDataResult(count={}) -> {:#010x}",
            blobs.len(),
            hr as u32
        ));
    }
    hr
}
}

nyxia_guest_fn! {
/// `XGameSaveCreateUpdate(container, container_display_name, update_context) -> HRESULT`.
///
/// # Safety
///
/// `container_display_name` (if non-null) must be readable and `update_context` must be writable.
pub unsafe extern "win64" fn win64_xgame_save_create_update(
    container: XGameSaveContainerHandle,
    container_display_name: *const u8,
    update_context: *mut XGameSaveUpdateHandle,
) -> i32 {
    if update_context.is_null() {
        return trace_gamesave_err("XGameSaveCreateUpdate", E_POINTER);
    }
    // SAFETY: `update_context` is non-null and writable.
    unsafe {
        *update_context = std::ptr::null_mut();
    }
    if container.is_null() {
        return trace_gamesave_err("XGameSaveCreateUpdate", E_HANDLE);
    }
    let display_name = if container_display_name.is_null() {
        None
    } else {
        // SAFETY: scan bounded display name string.
        let Some(dn) = (unsafe { read_cstr_bounded(container_display_name, MAX_DISPLAY_NAME_LEN) })
        else {
            return trace_gamesave_err("XGameSaveCreateUpdate", E_INVALIDARG);
        };
        Some(dn)
    };
    let mut guard = GAMESAVE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(c_state) = guard.containers.get(&(container as usize)) else {
        return trace_gamesave_err("XGameSaveCreateUpdate", E_HANDLE);
    };
    let root = c_state.root.clone();
    let key = c_state.key.clone();
    let container_name = c_state.name.clone();
    let id = guard.alloc_id();
    guard.updates.insert(
        id,
        UpdateState {
            root,
            key,
            container_name,
            display_name,
            ops: BTreeMap::new(),
            submitted: false,
        },
    );
    // SAFETY: `update_context` is non-null and writable.
    unsafe {
        *update_context = id as XGameSaveUpdateHandle;
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XGameSaveCloseUpdate(update_context)`.
///
/// Discards any uncommitted blob writes or deletes staged in `update_context`.
pub extern "win64" fn win64_xgame_save_close_update(update_context: XGameSaveUpdateHandle) {
    if update_context.is_null() {
        return;
    }
    let mut guard = GAMESAVE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(removed) = guard.updates.remove(&(update_context as usize))
        && let Some(root) = removed.root.as_deref()
    {
        guard.gc_root_if_idle(root);
    }
}
}

nyxia_guest_fn! {
/// `XGameSaveSubmitBlobWrite(update_context, blob_name, data, byte_count) -> HRESULT`.
///
/// # Safety
///
/// `blob_name` must be readable and `data` (if `byte_count > 0`) must be readable for `byte_count` bytes.
pub unsafe extern "win64" fn win64_xgame_save_submit_blob_write(
    update_context: XGameSaveUpdateHandle,
    blob_name: *const u8,
    data: *const u8,
    byte_count: usize,
) -> i32 {
    if update_context.is_null() {
        return trace_gamesave_err("XGameSaveSubmitBlobWrite", E_HANDLE);
    }
    if blob_name.is_null() {
        return trace_gamesave_err("XGameSaveSubmitBlobWrite", E_INVALIDARG);
    }
    // SAFETY: scan bounded blob name string.
    let Some(name) = (unsafe { read_cstr_bounded(blob_name, MAX_BLOB_NAME_LEN) }) else {
        return trace_gamesave_err("XGameSaveSubmitBlobWrite", E_INVALIDARG);
    };
    if name.is_empty() {
        return trace_gamesave_err("XGameSaveSubmitBlobWrite", E_INVALIDARG);
    }
    if byte_count > 0 && data.is_null() {
        return trace_gamesave_err("XGameSaveSubmitBlobWrite", E_POINTER);
    }
    if byte_count > XGAMESAVE_MAX_UPDATE_SIZE_BYTES {
        return trace_gamesave_err("XGameSaveSubmitBlobWrite", E_GS_UPDATE_TOO_BIG);
    }

    let mut guard = GAMESAVE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(update) = guard.updates.get_mut(&(update_context as usize)) else {
        return trace_gamesave_err("XGameSaveSubmitBlobWrite", E_HANDLE);
    };
    if update.submitted {
        return trace_gamesave_err("XGameSaveSubmitBlobWrite", E_INVALIDARG);
    }

    let replaced_len = match update.ops.get(&name) {
        Some(PendingBlobOp::Write(existing)) => existing.len(),
        _ => 0,
    };
    let projected = update
        .staged_write_bytes()
        .saturating_sub(replaced_len)
        .saturating_add(byte_count);
    if projected > XGAMESAVE_MAX_UPDATE_SIZE_BYTES {
        return trace_gamesave_err("XGameSaveSubmitBlobWrite", E_GS_UPDATE_TOO_BIG);
    }

    let payload = if byte_count == 0 {
        Vec::new()
    } else {
        // SAFETY: `data` is non-null and readable for `byte_count` bytes (<= 16 MiB).
        unsafe { std::slice::from_raw_parts(data, byte_count) }.to_vec()
    };
    update.ops.insert(name, PendingBlobOp::Write(payload));
    S_OK
}
}

nyxia_guest_fn! {
/// `XGameSaveSubmitBlobDelete(update_context, blob_name) -> HRESULT`.
///
/// # Safety
///
/// `blob_name` must be a readable NUL-terminated string.
pub unsafe extern "win64" fn win64_xgame_save_submit_blob_delete(
    update_context: XGameSaveUpdateHandle,
    blob_name: *const u8,
) -> i32 {
    if update_context.is_null() {
        return trace_gamesave_err("XGameSaveSubmitBlobDelete", E_HANDLE);
    }
    if blob_name.is_null() {
        return trace_gamesave_err("XGameSaveSubmitBlobDelete", E_INVALIDARG);
    }
    // SAFETY: scan bounded blob name string.
    let Some(name) = (unsafe { read_cstr_bounded(blob_name, MAX_BLOB_NAME_LEN) }) else {
        return trace_gamesave_err("XGameSaveSubmitBlobDelete", E_INVALIDARG);
    };
    if name.is_empty() {
        return trace_gamesave_err("XGameSaveSubmitBlobDelete", E_INVALIDARG);
    }
    let mut guard = GAMESAVE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(update) = guard.updates.get_mut(&(update_context as usize)) else {
        return trace_gamesave_err("XGameSaveSubmitBlobDelete", E_HANDLE);
    };
    if update.submitted {
        return trace_gamesave_err("XGameSaveSubmitBlobDelete", E_INVALIDARG);
    }
    update.ops.insert(name, PendingBlobOp::Delete);
    S_OK
}
}

nyxia_guest_fn! {
/// `XGameSaveSubmitUpdate(update_context) -> HRESULT`.
pub extern "win64" fn win64_xgame_save_submit_update(
    update_context: XGameSaveUpdateHandle,
) -> i32 {
    let hr = commit_update(update_context);
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "XGameSaveSubmitUpdate(handle={:#x}) -> {:#010x}",
            update_context as usize, hr as u32
        ));
    }
    hr
}
}

nyxia_guest_fn! {
/// `XGameSaveSubmitUpdateAsync(update_context, async_block) -> HRESULT`.
///
/// # Safety
///
/// `async_block` must point to a valid, writable [`XAsyncBlock`].
pub unsafe extern "win64" fn win64_xgame_save_submit_update_async(
    update_context: XGameSaveUpdateHandle,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if async_block.is_null() {
        return trace_gamesave_err("XGameSaveSubmitUpdateAsync", E_POINTER);
    }
    if update_context.is_null() {
        return trace_gamesave_err("XGameSaveSubmitUpdateAsync", E_HANDLE);
    }
    // SAFETY: `async_block` is non-null and writable.
    if unsafe { init_async_block(async_block) }.is_none() {
        return trace_gamesave_err("XGameSaveSubmitUpdateAsync", E_FAIL);
    }
    let hr = commit_update(update_context);
    // SAFETY: `async_block` was initialized above.
    unsafe {
        complete_async_block(async_block, hr, Vec::new());
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "XGameSaveSubmitUpdateAsync(handle={:#x}, completion_hr={:#010x}) -> S_OK",
            update_context as usize, hr as u32
        ));
    }
    S_OK
}
}

nyxia_guest_fn! {
/// `XGameSaveSubmitUpdateResult(async_block) -> HRESULT`.
///
/// # Safety
///
/// `async_block` must point to a valid [`XAsyncBlock`].
pub unsafe extern "win64" fn win64_xgame_save_submit_update_result(
    async_block: *mut XAsyncBlock,
) -> i32 {
    if async_block.is_null() {
        return trace_gamesave_err("XGameSaveSubmitUpdateResult", E_POINTER);
    }
    // SAFETY: delegates to `win64_xasync_get_status`.
    let hr = unsafe { win64_xasync_get_status(async_block, false) };
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "XGameSaveSubmitUpdateResult() -> {:#010x}",
            hr as u32
        ));
    }
    hr
}
}
