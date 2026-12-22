//! Clean-room `XGameSave` provider (`IXGameSaveProvider`) backed by an in-memory
//! per-process store keyed by `(SCID, XUID)`.
//!
//! Saves live strictly in memory for the lifetime of the current process; they do
//! not persist across process restarts and are intentionally decoupled from
//! host-backed `p:\` persistent local storage.

use std::collections::{BTreeMap, HashMap};
use std::ffi::{CString, c_void};
use std::mem::size_of;
use std::sync::atomic::AtomicU32;
use std::sync::{LazyLock, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use super::async_ops::{
    AsyncStatus, XAsyncBlock, complete_async_block, complete_async_block_with_size,
    init_async_block, lookup_async_block, win64_xasync_get_status,
};
use super::common::{
    E_ABORT, E_FAIL, E_GS_BLOB_NOT_FOUND, E_GS_INVALID_CONTAINER_NAME,
    E_GS_PROVIDED_BUFFER_TOO_SMALL, E_GS_QUOTA_EXCEEDED, E_GS_UPDATE_TOO_BIG, E_HANDLE,
    E_INVALIDARG, E_PENDING, E_POINTER, IID_XGAMESAVE_PROVIDER, PROVIDER_XGAMESAVE, S_OK,
    XUserHandle, com_add_ref_count, com_query_interface_multi, com_release_obj,
};
use super::user::lookup_user_xuid;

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

const MAX_SCID_LEN: usize = 256;
const MAX_BLOB_NAME_LEN: usize = 256;
const MAX_DISPLAY_NAME_LEN: usize = 512;
const MAX_READ_BLOBS_PER_CALL: usize = 1024;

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
pub(super) struct XGameSaveProviderObject {
    pub(super) lp_vtbl: *const IXGameSaveProviderVtbl,
    pub(super) refcount: AtomicU32,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct SaveKey {
    scid: String,
    xuid: u64,
}

#[derive(Default)]
struct ContainerEntry {
    display_name: String,
    blobs: BTreeMap<String, Vec<u8>>,
    last_modified_time: i64,
}

impl ContainerEntry {
    fn total_size(&self) -> u64 {
        self.blobs
            .values()
            .fold(0u64, |acc, data| acc.saturating_add(data.len() as u64))
    }
}

#[derive(Default)]
struct StorePartition {
    containers: BTreeMap<String, ContainerEntry>,
}

impl StorePartition {
    fn used_bytes(&self) -> u64 {
        self.containers
            .values()
            .fold(0u64, |acc, c| acc.saturating_add(c.total_size()))
    }

    fn remaining_quota(&self) -> i64 {
        let used = self.used_bytes().min(i64::MAX as u64) as i64;
        (XGAMESAVE_DEFAULT_QUOTA_BYTES as i64).saturating_sub(used)
    }
}

struct ContainerState {
    key: SaveKey,
    name: String,
}

enum PendingBlobOp {
    Write(Vec<u8>),
    Delete,
}

struct UpdateState {
    key: SaveKey,
    container_name: String,
    display_name: Option<String>,
    ops: BTreeMap<String, PendingBlobOp>,
    submitted: bool,
}

impl UpdateState {
    fn staged_write_bytes(&self) -> usize {
        self.ops.values().fold(0usize, |acc, op| match op {
            PendingBlobOp::Write(data) => acc.saturating_add(data.len()),
            PendingBlobOp::Delete => acc,
        })
    }
}

struct GameSaveTables {
    next_id: usize,
    partitions: HashMap<SaveKey, StorePartition>,
    providers: HashMap<usize, SaveKey>,
    containers: HashMap<usize, ContainerState>,
    updates: HashMap<usize, UpdateState>,
}

impl GameSaveTables {
    fn new() -> Self {
        Self {
            next_id: 0x4753_0001,
            partitions: HashMap::new(),
            providers: HashMap::new(),
            containers: HashMap::new(),
            updates: HashMap::new(),
        }
    }

    fn alloc_id(&mut self) -> usize {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(0x4753_0001);
        id
    }
}

static GAMESAVE: LazyLock<Mutex<GameSaveTables>> =
    LazyLock::new(|| Mutex::new(GameSaveTables::new()));

struct ContainerSnapshot {
    name: CString,
    display_name: CString,
    blob_count: u32,
    total_size: u64,
    last_modified_time: i64,
}

struct BlobSnapshot {
    name: CString,
    size: u32,
}

fn unix_timestamp_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs().min(i64::MAX as u64) as i64)
}

/// Validate a container name according to public Microsoft GDK rules (`XGameSave.h`):
/// - Non-empty and at most 256 bytes.
/// - Optional path portion up to the final `/`: only `A-Z`, `a-z`, `0-9`, `_`, `/`.
/// - Final file name portion: non-empty, only `A-Z`, `a-z`, `0-9`, `_`, `.`, `-`,
///   must not end with `.`, and must not contain `..`.
fn is_valid_container_name(name: &str) -> bool {
    if name.is_empty() || name.len() > XGAMESAVE_MAX_CONTAINER_NAME_LEN {
        return false;
    }
    let (path, file) = match name.rfind('/') {
        Some(idx) => (&name[..idx], &name[idx + 1..]),
        None => ("", name),
    };
    if file.is_empty() || file.ends_with('.') || file.contains("..") {
        return false;
    }
    if !path
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'/')
    {
        return false;
    }
    file.bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}

unsafe fn read_cstr_bounded(ptr: *const u8, max_len: usize) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let mut bytes = Vec::new();
    for i in 0..=max_len {
        // SAFETY: caller guarantees `ptr` points to a readable NUL-terminated string.
        let b = unsafe { *ptr.add(i) };
        if b == 0 {
            return String::from_utf8(bytes).ok();
        }
        bytes.push(b);
    }
    None
}

unsafe fn read_container_name(ptr: *const u8) -> Result<String, i32> {
    if ptr.is_null() {
        return Err(E_GS_INVALID_CONTAINER_NAME);
    }
    // SAFETY: scan at most `XGAMESAVE_MAX_CONTAINER_NAME_LEN` bytes plus NUL.
    let Some(name) = (unsafe { read_cstr_bounded(ptr, XGAMESAVE_MAX_CONTAINER_NAME_LEN) }) else {
        return Err(E_GS_INVALID_CONTAINER_NAME);
    };
    if !is_valid_container_name(&name) {
        return Err(E_GS_INVALID_CONTAINER_NAME);
    }
    Ok(name)
}

fn packed_blobs_size(blobs: &[(String, Vec<u8>)]) -> usize {
    let mut total = blobs.len().saturating_mul(size_of::<XGameSaveBlob>());
    for (name, data) in blobs {
        total = total.saturating_add(name.len().saturating_add(1));
        total = total.saturating_add(data.len());
    }
    total
}

unsafe fn pack_blobs_into_buffer(
    blobs: &[(String, Vec<u8>)],
    blobs_size: usize,
    blob_data: *mut XGameSaveBlob,
    count_of_blobs: *mut u32,
) -> i32 {
    if blobs.is_empty() {
        if !count_of_blobs.is_null() {
            // SAFETY: caller validated `count_of_blobs`.
            unsafe {
                std::ptr::write_unaligned(count_of_blobs, 0);
            }
        }
        return S_OK;
    }
    let required = packed_blobs_size(blobs);
    if blob_data.is_null() || blobs_size < required {
        if !count_of_blobs.is_null() {
            // SAFETY: caller validated `count_of_blobs`.
            unsafe {
                std::ptr::write_unaligned(count_of_blobs, 0);
            }
        }
        return E_GS_PROVIDED_BUFFER_TOO_SMALL;
    }

    let base = blob_data as *mut u8;
    let mut cursor = blobs.len() * size_of::<XGameSaveBlob>();
    for (i, (name, data)) in blobs.iter().enumerate() {
        // SAFETY: `blobs_size >= required` guarantees every slice fits within `blob_data`.
        unsafe {
            let name_ptr = base.add(cursor);
            std::ptr::copy_nonoverlapping(name.as_ptr(), name_ptr, name.len());
            *name_ptr.add(name.len()) = 0;
            cursor += name.len() + 1;

            let data_ptr = base.add(cursor);
            if !data.is_empty() {
                std::ptr::copy_nonoverlapping(data.as_ptr(), data_ptr, data.len());
                cursor += data.len();
            }

            let entry = XGameSaveBlob {
                info: XGameSaveBlobInfo {
                    name: name_ptr,
                    size: data.len() as u32,
                },
                data: data_ptr,
            };
            std::ptr::write_unaligned(blob_data.add(i), entry);
        }
    }

    if !count_of_blobs.is_null() {
        // SAFETY: caller validated `count_of_blobs`.
        unsafe {
            std::ptr::write_unaligned(count_of_blobs, blobs.len() as u32);
        }
    }
    S_OK
}

fn serialize_blobs(blobs: &[(String, Vec<u8>)]) -> Vec<u8> {
    if blobs.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    out.extend_from_slice(&(blobs.len() as u32).to_le_bytes());
    for (name, data) in blobs {
        out.extend_from_slice(&(name.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(data);
    }
    out
}

fn deserialize_blobs(payload: &[u8]) -> Option<Vec<(String, Vec<u8>)>> {
    if payload.is_empty() {
        return Some(Vec::new());
    }
    if payload.len() < 4 {
        return None;
    }
    let count = u32::from_le_bytes(payload[0..4].try_into().ok()?) as usize;
    let mut pos = 4usize;
    let mut blobs = Vec::with_capacity(count);
    for _ in 0..count {
        if pos.checked_add(8)? > payload.len() {
            return None;
        }
        let name_len = u32::from_le_bytes(payload[pos..pos + 4].try_into().ok()?) as usize;
        let data_len = u32::from_le_bytes(payload[pos + 4..pos + 8].try_into().ok()?) as usize;
        pos += 8;
        let name_end = pos.checked_add(name_len)?;
        if name_end > payload.len() {
            return None;
        }
        let name = String::from_utf8(payload[pos..name_end].to_vec()).ok()?;
        pos = name_end;
        let data_end = pos.checked_add(data_len)?;
        if data_end > payload.len() {
            return None;
        }
        let data = payload[pos..data_end].to_vec();
        pos = data_end;
        blobs.push((name, data));
    }
    if pos != payload.len() {
        return None;
    }
    Some(blobs)
}

fn invoke_container_callbacks(
    snapshots: Vec<ContainerSnapshot>,
    context: *mut c_void,
    callback: XGameSaveContainerInfoCallback,
) {
    if !crate::error::may_invoke_guest_callback(callback as usize) {
        return;
    }
    let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
    for snap in &snapshots {
        let info = XGameSaveContainerInfo {
            name: snap.name.as_ptr() as *const u8,
            display_name: snap.display_name.as_ptr() as *const u8,
            blob_count: snap.blob_count,
            total_size: snap.total_size,
            last_modified_time: snap.last_modified_time,
            needs_sync: false,
        };
        // SAFETY: `callback` is validated as invocable and `snap`'s `CString`s outlive the call.
        let keep_going = unsafe { callback(&info, context) };
        if !keep_going {
            break;
        }
    }
}

fn invoke_blob_callbacks(
    snapshots: Vec<BlobSnapshot>,
    context: *mut c_void,
    callback: XGameSaveBlobInfoCallback,
) {
    if !crate::error::may_invoke_guest_callback(callback as usize) {
        return;
    }
    let _exec_scope = crate::tls_bridge::GuestTlsExecScope::enter();
    for snap in &snapshots {
        let info = XGameSaveBlobInfo {
            name: snap.name.as_ptr() as *const u8,
            size: snap.size,
        };
        // SAFETY: `callback` is validated as invocable and `snap`'s `CString`s outlive the call.
        let keep_going = unsafe { callback(&info, context) };
        if !keep_going {
            break;
        }
    }
}

fn snapshot_containers(
    provider: XGameSaveProviderHandle,
    filter: Option<&str>,
    exact: bool,
) -> Result<Vec<ContainerSnapshot>, i32> {
    if provider.is_null() {
        return Err(E_HANDLE);
    }
    let guard = GAMESAVE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(key) = guard.providers.get(&(provider as usize)) else {
        return Err(E_HANDLE);
    };
    let Some(partition) = guard.partitions.get(key) else {
        return Ok(Vec::new());
    };
    let mut snapshots = Vec::new();
    for (name, entry) in &partition.containers {
        if let Some(f) = filter {
            let matched = if exact {
                name == f
            } else {
                name.starts_with(f)
            };
            if !matched {
                continue;
            }
        }
        let Ok(name_c) = CString::new(name.as_str()) else {
            continue;
        };
        let display_c = CString::new(entry.display_name.as_str())
            .unwrap_or_else(|_| CString::new(name.as_str()).unwrap_or_default());
        snapshots.push(ContainerSnapshot {
            name: name_c,
            display_name: display_c,
            blob_count: entry.blobs.len() as u32,
            total_size: entry.total_size(),
            last_modified_time: entry.last_modified_time,
        });
    }
    Ok(snapshots)
}

fn snapshot_blobs(
    container: XGameSaveContainerHandle,
    prefix: Option<&str>,
) -> Result<Vec<BlobSnapshot>, i32> {
    if container.is_null() {
        return Err(E_HANDLE);
    }
    let guard = GAMESAVE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.containers.get(&(container as usize)) else {
        return Err(E_HANDLE);
    };
    let Some(entry) = guard
        .partitions
        .get(&state.key)
        .and_then(|p| p.containers.get(&state.name))
    else {
        return Ok(Vec::new());
    };
    let mut snapshots = Vec::new();
    for (name, data) in &entry.blobs {
        if let Some(p) = prefix
            && !name.starts_with(p)
        {
            continue;
        }
        let Ok(name_c) = CString::new(name.as_str()) else {
            continue;
        };
        snapshots.push(BlobSnapshot {
            name: name_c,
            size: data.len() as u32,
        });
    }
    Ok(snapshots)
}

unsafe fn resolve_requested_blobs(
    container: XGameSaveContainerHandle,
    blob_names: *const *const u8,
    count: usize,
    sync_buf: Option<(usize, bool)>,
) -> Result<Vec<(String, Vec<u8>)>, i32> {
    if container.is_null() {
        return Err(E_HANDLE);
    }
    if count > MAX_READ_BLOBS_PER_CALL {
        return Err(E_INVALIDARG);
    }
    {
        let guard = GAMESAVE.lock().unwrap_or_else(|e| e.into_inner());
        if !guard.containers.contains_key(&(container as usize)) {
            return Err(E_HANDLE);
        }
    }
    if count == 0 {
        return Ok(Vec::new());
    }
    if blob_names.is_null() {
        return Err(E_INVALIDARG);
    }
    let mut names = Vec::with_capacity(count);
    for i in 0..count {
        // SAFETY: caller guarantees `blob_names` has at least `count` entries.
        let name_ptr = unsafe { *blob_names.add(i) };
        // SAFETY: scan up to `MAX_BLOB_NAME_LEN` bytes plus NUL.
        let Some(name) = (unsafe { read_cstr_bounded(name_ptr, MAX_BLOB_NAME_LEN) }) else {
            return Err(E_INVALIDARG);
        };
        if name.is_empty() {
            return Err(E_INVALIDARG);
        }
        names.push(name);
    }

    let guard = GAMESAVE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = guard.containers.get(&(container as usize)) else {
        return Err(E_HANDLE);
    };
    let Some(entry) = guard
        .partitions
        .get(&state.key)
        .and_then(|p| p.containers.get(&state.name))
    else {
        return Err(E_GS_BLOB_NOT_FOUND);
    };
    let mut required = names.len().saturating_mul(size_of::<XGameSaveBlob>());
    for name in &names {
        let Some(data) = entry.blobs.get(name) else {
            return Err(E_GS_BLOB_NOT_FOUND);
        };
        required = required
            .saturating_add(name.len().saturating_add(1))
            .saturating_add(data.len());
    }
    if let Some((buf_size, non_null)) = sync_buf
        && (!non_null || buf_size < required)
    {
        return Err(E_GS_PROVIDED_BUFFER_TOO_SMALL);
    }
    let mut out = Vec::with_capacity(names.len());
    for name in names {
        let Some(data) = entry.blobs.get(&name) else {
            return Err(E_GS_BLOB_NOT_FOUND);
        };
        out.push((name, data.clone()));
    }
    Ok(out)
}

fn alloc_provider_for_user(
    requesting_user: XUserHandle,
    configuration_id: *const u8,
) -> Result<XGameSaveProviderHandle, i32> {
    let Some(xuid) = lookup_user_xuid(requesting_user) else {
        return Err(E_HANDLE);
    };
    if configuration_id.is_null() {
        return Err(E_INVALIDARG);
    }
    // SAFETY: scan bounded SCID string.
    let Some(scid) = (unsafe { read_cstr_bounded(configuration_id, MAX_SCID_LEN) }) else {
        return Err(E_INVALIDARG);
    };
    if scid.is_empty() {
        return Err(E_INVALIDARG);
    }
    let key = SaveKey { scid, xuid };
    let mut guard = GAMESAVE.lock().unwrap_or_else(|e| e.into_inner());
    let id = guard.alloc_id();
    guard.partitions.entry(key.clone()).or_default();
    guard.providers.insert(id, key);
    Ok(id as XGameSaveProviderHandle)
}

fn query_remaining_quota(provider: XGameSaveProviderHandle) -> Result<i64, i32> {
    if provider.is_null() {
        return Err(E_HANDLE);
    }
    let guard = GAMESAVE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(key) = guard.providers.get(&(provider as usize)) else {
        return Err(E_HANDLE);
    };
    let remaining = guard
        .partitions
        .get(key)
        .map_or(XGAMESAVE_DEFAULT_QUOTA_BYTES as i64, |p| {
            p.remaining_quota()
        });
    Ok(remaining)
}

fn commit_update(update_context: XGameSaveUpdateHandle) -> i32 {
    if update_context.is_null() {
        return E_HANDLE;
    }
    let mut guard = GAMESAVE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(update) = guard.updates.get(&(update_context as usize)) else {
        return E_HANDLE;
    };
    if update.submitted {
        return E_INVALIDARG;
    }
    if update.staged_write_bytes() > XGAMESAVE_MAX_UPDATE_SIZE_BYTES {
        return E_GS_UPDATE_TOO_BIG;
    }

    let key = update.key.clone();
    let container_name = update.container_name.clone();
    let (used_bytes, delta_bytes) = {
        let partition = guard.partitions.get(&key);
        let used = partition.map_or(0u64, StorePartition::used_bytes);
        let existing_container = partition.and_then(|p| p.containers.get(&container_name));
        let mut delta = 0i128;
        for (blob_name, op) in &update.ops {
            let old_len = existing_container
                .and_then(|c| c.blobs.get(blob_name))
                .map_or(0u64, |b| b.len() as u64);
            let new_len = match op {
                PendingBlobOp::Write(data) => data.len() as u64,
                PendingBlobOp::Delete => 0u64,
            };
            delta += (new_len as i128) - (old_len as i128);
        }
        (used, delta)
    };

    if (used_bytes as i128) + delta_bytes > (XGAMESAVE_DEFAULT_QUOTA_BYTES as i128) {
        return E_GS_QUOTA_EXCEEDED;
    }

    // Take ownership of the staged ops and mark submitted before mutating the store.
    let (display_name, ops) = {
        let Some(update_mut) = guard.updates.get_mut(&(update_context as usize)) else {
            return E_HANDLE;
        };
        update_mut.submitted = true;
        (
            update_mut.display_name.take(),
            std::mem::take(&mut update_mut.ops),
        )
    };

    let partition = guard.partitions.entry(key).or_default();
    let container = partition
        .containers
        .entry(container_name.clone())
        .or_insert_with(|| ContainerEntry {
            display_name: container_name.clone(),
            blobs: BTreeMap::new(),
            last_modified_time: unix_timestamp_secs(),
        });
    if let Some(dn) = display_name {
        container.display_name = dn;
    }
    for (blob_name, op) in ops {
        match op {
            PendingBlobOp::Write(data) => {
                container.blobs.insert(blob_name, data);
            }
            PendingBlobOp::Delete => {
                container.blobs.remove(&blob_name);
            }
        }
    }
    container.last_modified_time = unix_timestamp_secs();
    S_OK
}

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
    GAMESAVE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .providers
        .remove(&(provider as usize));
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
    let Some(key) = guard.providers.get(&(provider as usize)).cloned() else {
        return trace_gamesave_err("XGameSaveDeleteContainer", E_HANDLE);
    };
    if let Some(partition) = guard.partitions.get_mut(&key) {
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
    let Some(key) = guard.providers.get(&(provider as usize)).cloned() else {
        return trace_gamesave_err("XGameSaveCreateContainer", E_HANDLE);
    };
    let id = guard.alloc_id();
    let name_len = name.len();
    guard.containers.insert(id, ContainerState { key, name });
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
    GAMESAVE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .containers
        .remove(&(container as usize));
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
    let key = c_state.key.clone();
    let container_name = c_state.name.clone();
    let id = guard.alloc_id();
    guard.updates.insert(
        id,
        UpdateState {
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
    GAMESAVE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .updates
        .remove(&(update_context as usize));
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

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_query_interface(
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
    // SAFETY: `this` points to a live `XGameSaveProviderObject`.
    let obj = unsafe { &*(this as *const XGameSaveProviderObject) };
    // SAFETY: `ppv` and `riid` are validated inside `com_query_interface_multi`.
    unsafe {
        com_query_interface_multi(
            this,
            &obj.refcount,
            &[IID_XGAMESAVE_PROVIDER, PROVIDER_XGAMESAVE],
            riid,
            ppv,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: `this` points to a live `XGameSaveProviderObject`.
    let obj = unsafe { &*(this as *const XGameSaveProviderObject) };
    com_add_ref_count(&obj.refcount)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = this as *mut XGameSaveProviderObject;
    // SAFETY: `obj` points to a live `XGameSaveProviderObject`.
    let refcount_ptr = unsafe { std::ptr::addr_of!((*obj).refcount) };
    // SAFETY: `obj` was allocated as `Box<XGameSaveProviderObject>`.
    unsafe { com_release_obj(obj, refcount_ptr) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_initialize_provider(
    this: *mut c_void,
    requesting_user: XUserHandle,
    configuration_id: *const u8,
    sync_on_demand: bool,
    provider: *mut XGameSaveProviderHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe {
        win64_xgame_save_initialize_provider(
            requesting_user,
            configuration_id,
            sync_on_demand,
            provider,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_initialize_provider_async(
    this: *mut c_void,
    requesting_user: XUserHandle,
    configuration_id: *const u8,
    sync_on_demand: bool,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe {
        win64_xgame_save_initialize_provider_async(
            requesting_user,
            configuration_id,
            sync_on_demand,
            async_block,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_initialize_provider_result(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
    provider: *mut XGameSaveProviderHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe { win64_xgame_save_initialize_provider_result(async_block, provider) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_close_provider(
    this: *mut c_void,
    provider: XGameSaveProviderHandle,
) {
    if this.is_null() {
        return;
    }
    win64_xgame_save_close_provider(provider);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_get_remaining_quota(
    this: *mut c_void,
    provider: XGameSaveProviderHandle,
    remaining_quota: *mut i64,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe { win64_xgame_save_get_remaining_quota(provider, remaining_quota) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_get_remaining_quota_async(
    this: *mut c_void,
    provider: XGameSaveProviderHandle,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe { win64_xgame_save_get_remaining_quota_async(provider, async_block) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_get_remaining_quota_result(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
    remaining_quota: *mut i64,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe { win64_xgame_save_get_remaining_quota_result(async_block, remaining_quota) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_delete_container(
    this: *mut c_void,
    provider: XGameSaveProviderHandle,
    container_name: *const u8,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe { win64_xgame_save_delete_container(provider, container_name) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_delete_container_async(
    this: *mut c_void,
    provider: XGameSaveProviderHandle,
    container_name: *const u8,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe { win64_xgame_save_delete_container_async(provider, container_name, async_block) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_delete_container_result(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe { win64_xgame_save_delete_container_result(async_block) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_get_container_info(
    this: *mut c_void,
    provider: XGameSaveProviderHandle,
    container_name: *const u8,
    context: *mut c_void,
    callback: Option<XGameSaveContainerInfoCallback>,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe { win64_xgame_save_get_container_info(provider, container_name, context, callback) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_enumerate_container_info(
    this: *mut c_void,
    provider: XGameSaveProviderHandle,
    context: *mut c_void,
    callback: Option<XGameSaveContainerInfoCallback>,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe { win64_xgame_save_enumerate_container_info(provider, context, callback) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_enumerate_container_info_by_name(
    this: *mut c_void,
    provider: XGameSaveProviderHandle,
    container_name_prefix: *const u8,
    context: *mut c_void,
    callback: Option<XGameSaveContainerInfoCallback>,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe {
        win64_xgame_save_enumerate_container_info_by_name(
            provider,
            container_name_prefix,
            context,
            callback,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_create_container(
    this: *mut c_void,
    provider: XGameSaveProviderHandle,
    container_name: *const u8,
    container_context: *mut XGameSaveContainerHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe { win64_xgame_save_create_container(provider, container_name, container_context) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_close_container(
    this: *mut c_void,
    container: XGameSaveContainerHandle,
) {
    if this.is_null() {
        return;
    }
    win64_xgame_save_close_container(container);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_enumerate_blob_info(
    this: *mut c_void,
    container: XGameSaveContainerHandle,
    context: *mut c_void,
    callback: Option<XGameSaveBlobInfoCallback>,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe { win64_xgame_save_enumerate_blob_info(container, context, callback) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_enumerate_blob_info_by_name(
    this: *mut c_void,
    container: XGameSaveContainerHandle,
    blob_name_prefix: *const u8,
    context: *mut c_void,
    callback: Option<XGameSaveBlobInfoCallback>,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe {
        win64_xgame_save_enumerate_blob_info_by_name(
            container,
            blob_name_prefix,
            context,
            callback,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_read_blob_data(
    this: *mut c_void,
    container: XGameSaveContainerHandle,
    blob_names: *const *const u8,
    count_of_blobs: *mut u32,
    blobs_size: usize,
    blob_data: *mut XGameSaveBlob,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe {
        win64_xgame_save_read_blob_data(
            container,
            blob_names,
            count_of_blobs,
            blobs_size,
            blob_data,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_read_blob_data_async(
    this: *mut c_void,
    container: XGameSaveContainerHandle,
    blob_names: *const *const u8,
    count_of_blobs: u32,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe {
        win64_xgame_save_read_blob_data_async(container, blob_names, count_of_blobs, async_block)
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_read_blob_data_result(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
    blobs_size: usize,
    blob_data: *mut XGameSaveBlob,
    count_of_blobs: *mut u32,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe {
        win64_xgame_save_read_blob_data_result(async_block, blobs_size, blob_data, count_of_blobs)
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_create_update(
    this: *mut c_void,
    container: XGameSaveContainerHandle,
    container_display_name: *const u8,
    update_context: *mut XGameSaveUpdateHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe { win64_xgame_save_create_update(container, container_display_name, update_context) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_close_update(
    this: *mut c_void,
    update_context: XGameSaveUpdateHandle,
) {
    if this.is_null() {
        return;
    }
    win64_xgame_save_close_update(update_context);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_submit_blob_write(
    this: *mut c_void,
    update_context: XGameSaveUpdateHandle,
    blob_name: *const u8,
    data: *const u8,
    byte_count: usize,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe { win64_xgame_save_submit_blob_write(update_context, blob_name, data, byte_count) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_submit_blob_delete(
    this: *mut c_void,
    update_context: XGameSaveUpdateHandle,
    blob_name: *const u8,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe { win64_xgame_save_submit_blob_delete(update_context, blob_name) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_submit_update(
    this: *mut c_void,
    update_context: XGameSaveUpdateHandle,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    win64_xgame_save_submit_update(update_context)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_submit_update_async(
    this: *mut c_void,
    update_context: XGameSaveUpdateHandle,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe { win64_xgame_save_submit_update_async(update_context, async_block) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn gs_provider_submit_update_result(
    this: *mut c_void,
    async_block: *mut XAsyncBlock,
) -> i32 {
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: delegates to direct C implementation.
    unsafe { win64_xgame_save_submit_update_result(async_block) }
}
}

pub(super) fn xgame_save_provider_vtbl() -> &'static IXGameSaveProviderVtbl {
    static VTBL: LazyLock<IXGameSaveProviderVtbl> = LazyLock::new(|| {
        let mut v = IXGameSaveProviderVtbl {
            query_interface: gs_provider_query_interface,
            add_ref: gs_provider_add_ref,
            release: gs_provider_release,
            initialize_provider: gs_provider_initialize_provider,
            initialize_provider_async: gs_provider_initialize_provider_async,
            initialize_provider_result: gs_provider_initialize_provider_result,
            close_provider: gs_provider_close_provider,
            get_remaining_quota: gs_provider_get_remaining_quota,
            get_remaining_quota_async: gs_provider_get_remaining_quota_async,
            get_remaining_quota_result: gs_provider_get_remaining_quota_result,
            delete_container: gs_provider_delete_container,
            delete_container_async: gs_provider_delete_container_async,
            delete_container_result: gs_provider_delete_container_result,
            get_container_info: gs_provider_get_container_info,
            enumerate_container_info: gs_provider_enumerate_container_info,
            enumerate_container_info_by_name: gs_provider_enumerate_container_info_by_name,
            create_container: gs_provider_create_container,
            close_container: gs_provider_close_container,
            enumerate_blob_info: gs_provider_enumerate_blob_info,
            enumerate_blob_info_by_name: gs_provider_enumerate_blob_info_by_name,
            read_blob_data: gs_provider_read_blob_data,
            read_blob_data_async: gs_provider_read_blob_data_async,
            read_blob_data_result: gs_provider_read_blob_data_result,
            create_update: gs_provider_create_update,
            close_update: gs_provider_close_update,
            submit_blob_write: gs_provider_submit_blob_write,
            submit_blob_delete: gs_provider_submit_blob_delete,
            submit_update: gs_provider_submit_update,
            submit_update_async: gs_provider_submit_update_async,
            submit_update_result: gs_provider_submit_update_result,
        };
        // SAFETY: `IXGameSaveProviderVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    });
    &VTBL
}
