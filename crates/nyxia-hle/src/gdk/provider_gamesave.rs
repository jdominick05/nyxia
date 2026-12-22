//! Clean-room `XGameSave` provider (`IXGameSaveProvider`) keyed by `(SCID, XUID)`.
//!
//! Saves run strictly in memory by default (`None` persistence root). When a host
//! root is configured via [`enter_gamesave_root`], containers are lazily loaded and
//! atomically persisted using hashed ASCII filenames and a versioned binary format
//! that never embeds raw guest names in host paths.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::{CString, c_void};
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::mem::size_of;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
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

#[derive(Clone, Default)]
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

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct PartitionKey {
    root: Option<PathBuf>,
    key: SaveKey,
}

struct ProviderState {
    root: Option<PathBuf>,
    key: SaveKey,
}

struct ContainerState {
    root: Option<PathBuf>,
    key: SaveKey,
    name: String,
}

enum PendingBlobOp {
    Write(Vec<u8>),
    Delete,
}

struct UpdateState {
    root: Option<PathBuf>,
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

struct RootGuardEntry {
    id: u64,
    root: Option<PathBuf>,
}

struct GameSaveTables {
    next_id: usize,
    next_guard_id: u64,
    root_stack: Vec<RootGuardEntry>,
    loaded_partitions: HashSet<PartitionKey>,
    partitions: HashMap<PartitionKey, StorePartition>,
    providers: HashMap<usize, ProviderState>,
    containers: HashMap<usize, ContainerState>,
    updates: HashMap<usize, UpdateState>,
}

impl GameSaveTables {
    fn new() -> Self {
        Self {
            next_id: 0x4753_0001,
            next_guard_id: 1,
            root_stack: Vec::new(),
            loaded_partitions: HashSet::new(),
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

    fn active_fallback_root(&self) -> Option<PathBuf> {
        self.root_stack.last().and_then(|entry| entry.root.clone())
    }

    fn push_root_guard(&mut self, root: Option<PathBuf>) -> u64 {
        let id = self.next_guard_id;
        self.next_guard_id = self.next_guard_id.wrapping_add(1).max(1);
        self.root_stack.push(RootGuardEntry { id, root });
        id
    }

    fn remove_root_guard(&mut self, id: u64) {
        if let Some(idx) = self.root_stack.iter().position(|e| e.id == id) {
            let removed = self.root_stack.remove(idx);
            if let Some(root) = removed.root.as_deref() {
                self.gc_root_if_idle(root);
            }
        }
    }

    /// Evict cached partitions for a disk-backed `root` once no active root guard
    /// and no open provider/container/update handle references it.
    ///
    /// Ephemeral in-memory (`None`) partitions are never evicted automatically so
    /// closing a provider handle does not discard in-memory state mid-session.
    fn gc_root_if_idle(&mut self, root: &Path) {
        let held_by_guard = self
            .root_stack
            .iter()
            .any(|e| e.root.as_deref() == Some(root));
        let held_by_provider = self
            .providers
            .values()
            .any(|s| s.root.as_deref() == Some(root));
        let held_by_container = self
            .containers
            .values()
            .any(|s| s.root.as_deref() == Some(root));
        let held_by_update = self
            .updates
            .values()
            .any(|s| s.root.as_deref() == Some(root));
        if !held_by_guard && !held_by_provider && !held_by_container && !held_by_update {
            self.partitions
                .retain(|pk, _| pk.root.as_deref() != Some(root));
            self.loaded_partitions
                .retain(|pk| pk.root.as_deref() != Some(root));
        }
    }

    /// Lazily load all valid persisted containers for `pk` from its backing root, if any.
    ///
    /// Called before every partition read, quota query, commit, or delete while holding
    /// the `GAMESAVE` mutex so cached state always reflects disk contents for that handle's root.
    fn ensure_partition_loaded(&mut self, pk: &PartitionKey) {
        if self.loaded_partitions.contains(pk) {
            return;
        }
        self.loaded_partitions.insert(pk.clone());
        let Some(root) = pk.root.as_deref() else {
            return;
        };
        let loaded = load_partition_from_disk(root, &pk.key);
        self.partitions.entry(pk.clone()).or_insert(loaded);
    }
}

static GAMESAVE: LazyLock<Mutex<GameSaveTables>> =
    LazyLock::new(|| Mutex::new(GameSaveTables::new()));

/// RAII guard that pushes a fallback `XGameSave` host persistence root onto an
/// order-independent guard stack and removes its own entry when dropped.
///
/// Sessions running inside a [`crate::KernelContext`] always resolve their
/// session-scoped [`crate::KernelContext::gamesave_root`] directly and are
/// unaffected by this fallback stack. Open provider/container/update handles stay
/// pinned to the root under which they were allocated, and cached partitions for a
/// disk-backed root are evicted only once no active guard or open handle holds it.
#[must_use = "dropping GameSaveRootGuard immediately removes its XGameSave fallback root"]
pub struct GameSaveRootGuard {
    id: u64,
}

impl Drop for GameSaveRootGuard {
    fn drop(&mut self) {
        let mut guard = GAMESAVE.lock().unwrap_or_else(|e| e.into_inner());
        guard.remove_root_guard(self.id);
    }
}

/// Push a fallback `XGameSave` host persistence root for callers running without
/// a [`crate::KernelContext`] for the lifetime of the returned [`GameSaveRootGuard`].
///
/// Guards may be dropped in any order without clobbering other active roots or
/// handles allocated under them. Passing `None` keeps fallback callers strictly
/// in memory with zero host disk I/O.
pub fn enter_gamesave_root(root: Option<PathBuf>) -> GameSaveRootGuard {
    let mut guard = GAMESAVE.lock().unwrap_or_else(|e| e.into_inner());
    let id = guard.push_root_guard(root);
    GameSaveRootGuard { id }
}

// -----------------------------------------------------------------------------
// On-disk persistence (pure `std`, stable SHA-256 keys, atomic container files)
// -----------------------------------------------------------------------------

const GAMESAVE_FILE_MAGIC: [u8; 8] = *b"NXGSAVE1";
const GAMESAVE_FILE_VERSION: u32 = 1;
const GAMESAVE_HEADER_LEN: usize = 24;
const GAMESAVE_BODY_FIXED_LEN: usize = 32; // scid_len(4)+xuid(8)+cname_len(4)+dname_len(4)+mtime(8)+blob_count(4)
const GAMESAVE_MAX_CONTAINER_BLOBS: usize = 65_536;
const GAMESAVE_KEY_HEX_BYTES: usize = 16; // 32 lowercase ASCII hex chars (128-bit)
const GAMESAVE_MAX_TEMP_ATTEMPTS: usize = 64;
const GAMESAVE_MAX_BODY_LEN: u64 = (GAMESAVE_BODY_FIXED_LEN as u64)
    + (MAX_SCID_LEN as u64)
    + (XGAMESAVE_MAX_CONTAINER_NAME_LEN as u64)
    + (MAX_DISPLAY_NAME_LEN as u64)
    + (GAMESAVE_MAX_CONTAINER_BLOBS as u64) * (8 + MAX_BLOB_NAME_LEN as u64)
    + XGAMESAVE_DEFAULT_QUOTA_BYTES;
const GAMESAVE_MAX_FILE_LEN: u64 = (GAMESAVE_HEADER_LEN as u64) + GAMESAVE_MAX_BODY_LEN;

static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(1);

#[cfg(test)]
static FAIL_NEXT_PERSIST: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg = Vec::with_capacity(data.len() + 9 + 64);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while (msg.len() % 64) != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, word) in w[..16].iter_mut().enumerate() {
            let off = i * 4;
            *word =
                u32::from_be_bytes([chunk[off], chunk[off + 1], chunk[off + 2], chunk[off + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn hex_prefix_lower(bytes: &[u8], count: usize) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let n = count.min(bytes.len());
    let mut out = String::with_capacity(n * 2);
    for &b in &bytes[..n] {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

const fn build_crc32_ieee_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0u32;
    while i < 256 {
        let mut crc = i;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xedb8_8320;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i as usize] = crc;
        i += 1;
    }
    table
}

const CRC32_IEEE_TABLE: [u32; 256] = build_crc32_ieee_table();

fn crc32_ieee_update(mut crc: u32, data: &[u8]) -> u32 {
    for &byte in data {
        let idx = ((crc ^ u32::from(byte)) & 0xff) as usize;
        crc = (crc >> 8) ^ CRC32_IEEE_TABLE[idx];
    }
    crc
}

fn crc32_ieee(data: &[u8]) -> u32 {
    !crc32_ieee_update(!0u32, data)
}

fn partition_key_hex(key: &SaveKey) -> String {
    let mut input = Vec::with_capacity(32 + key.scid.len() + 16);
    input.extend_from_slice(b"nyxia-xgamesave-partition-v1\0");
    input.extend_from_slice(&(key.scid.len() as u64).to_le_bytes());
    input.extend_from_slice(key.scid.as_bytes());
    input.extend_from_slice(&key.xuid.to_le_bytes());
    hex_prefix_lower(&sha256(&input), GAMESAVE_KEY_HEX_BYTES)
}

fn container_key_hex(key: &SaveKey, container_name: &str) -> String {
    let mut input = Vec::with_capacity(48 + key.scid.len() + container_name.len());
    input.extend_from_slice(b"nyxia-xgamesave-container-v1\0");
    input.extend_from_slice(&(key.scid.len() as u64).to_le_bytes());
    input.extend_from_slice(key.scid.as_bytes());
    input.extend_from_slice(&key.xuid.to_le_bytes());
    input.extend_from_slice(&(container_name.len() as u64).to_le_bytes());
    input.extend_from_slice(container_name.as_bytes());
    hex_prefix_lower(&sha256(&input), GAMESAVE_KEY_HEX_BYTES)
}

fn partition_dir_path(root: &Path, key: &SaveKey) -> PathBuf {
    root.join(format!("p_{}", partition_key_hex(key)))
}

fn container_file_path(root: &Path, key: &SaveKey, container_name: &str) -> PathBuf {
    partition_dir_path(root, key).join(format!("c_{}.gs", container_key_hex(key, container_name)))
}

fn trace_gamesave_persist_diag(op: &str, reason: &str) {
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!("XGameSave persistence {op} (reason={reason})"));
    }
}

fn serialize_container_file(
    key: &SaveKey,
    container_name: &str,
    entry: &ContainerEntry,
) -> Result<Vec<u8>, &'static str> {
    if key.scid.is_empty()
        || key.scid.len() > MAX_SCID_LEN
        || !is_valid_container_name(container_name)
        || entry.display_name.len() > MAX_DISPLAY_NAME_LEN
        || entry.blobs.len() > GAMESAVE_MAX_CONTAINER_BLOBS
    {
        return Err("invalid_metadata");
    }
    let mut total_blob_bytes = 0u64;
    for (blob_name, blob_data) in &entry.blobs {
        if blob_name.is_empty() || blob_name.len() > MAX_BLOB_NAME_LEN {
            return Err("invalid_blob_name");
        }
        if blob_data.len() > u32::MAX as usize {
            return Err("blob_too_large");
        }
        total_blob_bytes = total_blob_bytes.saturating_add(blob_data.len() as u64);
        if total_blob_bytes > XGAMESAVE_DEFAULT_QUOTA_BYTES {
            return Err("quota_exceeded");
        }
    }

    let mut body = Vec::with_capacity(
        GAMESAVE_BODY_FIXED_LEN
            + key.scid.len()
            + container_name.len()
            + entry.display_name.len()
            + entry
                .blobs
                .iter()
                .map(|(n, d)| 8 + n.len() + d.len())
                .sum::<usize>(),
    );
    body.extend_from_slice(&(key.scid.len() as u32).to_le_bytes());
    body.extend_from_slice(&key.xuid.to_le_bytes());
    body.extend_from_slice(&(container_name.len() as u32).to_le_bytes());
    body.extend_from_slice(&(entry.display_name.len() as u32).to_le_bytes());
    body.extend_from_slice(&entry.last_modified_time.to_le_bytes());
    body.extend_from_slice(&(entry.blobs.len() as u32).to_le_bytes());
    body.extend_from_slice(key.scid.as_bytes());
    body.extend_from_slice(container_name.as_bytes());
    body.extend_from_slice(entry.display_name.as_bytes());
    for (blob_name, blob_data) in &entry.blobs {
        body.extend_from_slice(&(blob_name.len() as u32).to_le_bytes());
        body.extend_from_slice(&(blob_data.len() as u32).to_le_bytes());
        body.extend_from_slice(blob_name.as_bytes());
        body.extend_from_slice(blob_data);
    }

    let crc = crc32_ieee(&body);
    let mut out = Vec::with_capacity(GAMESAVE_HEADER_LEN + body.len());
    out.extend_from_slice(&GAMESAVE_FILE_MAGIC);
    out.extend_from_slice(&GAMESAVE_FILE_VERSION.to_le_bytes());
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&(body.len() as u64).to_le_bytes());
    out.extend_from_slice(&body);
    Ok(out)
}

fn read_u32_le(buf: &[u8], pos: &mut usize) -> Result<u32, &'static str> {
    let end = pos.checked_add(4).ok_or("malformed_payload")?;
    let slice = buf.get(*pos..end).ok_or("malformed_payload")?;
    *pos = end;
    Ok(u32::from_le_bytes(
        slice.try_into().map_err(|_| "malformed_payload")?,
    ))
}

fn read_u64_le(buf: &[u8], pos: &mut usize) -> Result<u64, &'static str> {
    let end = pos.checked_add(8).ok_or("malformed_payload")?;
    let slice = buf.get(*pos..end).ok_or("malformed_payload")?;
    *pos = end;
    Ok(u64::from_le_bytes(
        slice.try_into().map_err(|_| "malformed_payload")?,
    ))
}

fn read_i64_le(buf: &[u8], pos: &mut usize) -> Result<i64, &'static str> {
    let end = pos.checked_add(8).ok_or("malformed_payload")?;
    let slice = buf.get(*pos..end).ok_or("malformed_payload")?;
    *pos = end;
    Ok(i64::from_le_bytes(
        slice.try_into().map_err(|_| "malformed_payload")?,
    ))
}

fn read_utf8_field(buf: &[u8], pos: &mut usize, len: usize) -> Result<String, &'static str> {
    let end = pos.checked_add(len).ok_or("malformed_payload")?;
    let slice = buf.get(*pos..end).ok_or("malformed_payload")?;
    *pos = end;
    let s = std::str::from_utf8(slice).map_err(|_| "invalid_utf8")?;
    Ok(s.to_owned())
}

fn parse_container_file(
    path: &Path,
    expected_key: &SaveKey,
) -> Result<(String, ContainerEntry), &'static str> {
    let mut file = fs::File::open(path).map_err(|_| "io_error")?;
    let file_len = file.metadata().map_err(|_| "io_error")?.len();
    if file_len < GAMESAVE_HEADER_LEN as u64 {
        return Err("truncated_header");
    }
    if file_len > GAMESAVE_MAX_FILE_LEN {
        return Err("file_too_large");
    }

    let mut header = [0u8; GAMESAVE_HEADER_LEN];
    file.read_exact(&mut header)
        .map_err(|_| "truncated_header")?;
    if header[0..8] != GAMESAVE_FILE_MAGIC {
        return Err("invalid_magic");
    }
    let version = u32::from_le_bytes(header[8..12].try_into().unwrap_or([0; 4]));
    if version != GAMESAVE_FILE_VERSION {
        return Err("unsupported_version");
    }
    let expected_crc = u32::from_le_bytes(header[12..16].try_into().unwrap_or([0; 4]));
    let body_len = u64::from_le_bytes(header[16..24].try_into().unwrap_or([0; 8]));
    if body_len > GAMESAVE_MAX_BODY_LEN || body_len < GAMESAVE_BODY_FIXED_LEN as u64 {
        return Err("invalid_body_length");
    }
    if (GAMESAVE_HEADER_LEN as u64).checked_add(body_len) != Some(file_len) {
        return Err("length_mismatch");
    }

    let body_len_usize = usize::try_from(body_len).map_err(|_| "file_too_large")?;
    let mut body = vec![0u8; body_len_usize];
    file.read_exact(&mut body).map_err(|_| "truncated_body")?;
    if crc32_ieee(&body) != expected_crc {
        return Err("checksum_mismatch");
    }

    let mut pos = 0usize;
    let scid_len = read_u32_le(&body, &mut pos)? as usize;
    let xuid = read_u64_le(&body, &mut pos)?;
    let container_name_len = read_u32_le(&body, &mut pos)? as usize;
    let display_name_len = read_u32_le(&body, &mut pos)? as usize;
    let last_modified_time = read_i64_le(&body, &mut pos)?;
    let blob_count = read_u32_le(&body, &mut pos)? as usize;

    if scid_len == 0
        || scid_len > MAX_SCID_LEN
        || container_name_len == 0
        || container_name_len > XGAMESAVE_MAX_CONTAINER_NAME_LEN
        || display_name_len > MAX_DISPLAY_NAME_LEN
        || blob_count > GAMESAVE_MAX_CONTAINER_BLOBS
    {
        return Err("field_bounds_exceeded");
    }

    let scid = read_utf8_field(&body, &mut pos, scid_len)?;
    let container_name = read_utf8_field(&body, &mut pos, container_name_len)?;
    let display_name = read_utf8_field(&body, &mut pos, display_name_len)?;

    if scid != expected_key.scid || xuid != expected_key.xuid {
        return Err("identity_mismatch");
    }
    if !is_valid_container_name(&container_name) {
        return Err("invalid_container_name");
    }

    let mut blobs = BTreeMap::new();
    let mut total_blob_bytes = 0u64;
    for _ in 0..blob_count {
        let name_len = read_u32_le(&body, &mut pos)? as usize;
        let data_len = read_u32_le(&body, &mut pos)? as usize;
        if name_len == 0 || name_len > MAX_BLOB_NAME_LEN {
            return Err("invalid_blob_name");
        }
        total_blob_bytes = total_blob_bytes
            .checked_add(data_len as u64)
            .ok_or("quota_exceeded")?;
        if total_blob_bytes > XGAMESAVE_DEFAULT_QUOTA_BYTES {
            return Err("quota_exceeded");
        }
        let blob_name = read_utf8_field(&body, &mut pos, name_len)?;
        let data_end = pos.checked_add(data_len).ok_or("malformed_payload")?;
        let data_slice = body.get(pos..data_end).ok_or("malformed_payload")?;
        pos = data_end;
        if blobs.contains_key(&blob_name) {
            return Err("duplicate_blob_name");
        }
        blobs.insert(blob_name, data_slice.to_vec());
    }
    if pos != body.len() {
        return Err("trailing_bytes");
    }

    Ok((
        container_name,
        ContainerEntry {
            display_name,
            blobs,
            last_modified_time,
        },
    ))
}

/// Stream-verify a container file's magic, version, length, CRC-32, and identity
/// header without allocating or cloning blob payloads.
fn parse_container_header_identity(
    path: &Path,
    expected_key: &SaveKey,
) -> Result<String, &'static str> {
    let mut file = fs::File::open(path).map_err(|_| "io_error")?;
    let file_len = file.metadata().map_err(|_| "io_error")?.len();
    if file_len < GAMESAVE_HEADER_LEN as u64 {
        return Err("truncated_header");
    }
    if file_len > GAMESAVE_MAX_FILE_LEN {
        return Err("file_too_large");
    }

    let mut header = [0u8; GAMESAVE_HEADER_LEN];
    file.read_exact(&mut header)
        .map_err(|_| "truncated_header")?;
    if header[0..8] != GAMESAVE_FILE_MAGIC {
        return Err("invalid_magic");
    }
    let version = u32::from_le_bytes(header[8..12].try_into().unwrap_or([0; 4]));
    if version != GAMESAVE_FILE_VERSION {
        return Err("unsupported_version");
    }
    let expected_crc = u32::from_le_bytes(header[12..16].try_into().unwrap_or([0; 4]));
    let body_len = u64::from_le_bytes(header[16..24].try_into().unwrap_or([0; 8]));
    if body_len > GAMESAVE_MAX_BODY_LEN || body_len < GAMESAVE_BODY_FIXED_LEN as u64 {
        return Err("invalid_body_length");
    }
    if (GAMESAVE_HEADER_LEN as u64).checked_add(body_len) != Some(file_len) {
        return Err("length_mismatch");
    }

    const MAX_IDENTITY_PREFIX: usize =
        GAMESAVE_BODY_FIXED_LEN + MAX_SCID_LEN + XGAMESAVE_MAX_CONTAINER_NAME_LEN;
    let mut prefix = Vec::with_capacity((body_len as usize).min(MAX_IDENTITY_PREFIX));
    let mut buf = [0u8; 64 * 1024];
    let mut crc = !0u32;
    let mut remaining = body_len;
    while remaining > 0 {
        let to_read = (remaining as usize).min(buf.len());
        let n = file.read(&mut buf[..to_read]).map_err(|_| "io_error")?;
        if n == 0 {
            return Err("truncated_body");
        }
        crc = crc32_ieee_update(crc, &buf[..n]);
        if prefix.len() < MAX_IDENTITY_PREFIX {
            let take = n.min(MAX_IDENTITY_PREFIX - prefix.len());
            prefix.extend_from_slice(&buf[..take]);
        }
        remaining -= n as u64;
    }
    if (!crc) != expected_crc {
        return Err("checksum_mismatch");
    }

    let mut pos = 0usize;
    let scid_len = read_u32_le(&prefix, &mut pos)? as usize;
    let xuid = read_u64_le(&prefix, &mut pos)?;
    let container_name_len = read_u32_le(&prefix, &mut pos)? as usize;
    let display_name_len = read_u32_le(&prefix, &mut pos)? as usize;
    let _last_modified_time = read_i64_le(&prefix, &mut pos)?;
    let blob_count = read_u32_le(&prefix, &mut pos)? as usize;

    if scid_len == 0
        || scid_len > MAX_SCID_LEN
        || container_name_len == 0
        || container_name_len > XGAMESAVE_MAX_CONTAINER_NAME_LEN
        || display_name_len > MAX_DISPLAY_NAME_LEN
        || blob_count > GAMESAVE_MAX_CONTAINER_BLOBS
    {
        return Err("field_bounds_exceeded");
    }

    let scid = read_utf8_field(&prefix, &mut pos, scid_len)?;
    let container_name = read_utf8_field(&prefix, &mut pos, container_name_len)?;
    if scid != expected_key.scid || xuid != expected_key.xuid {
        return Err("identity_mismatch");
    }
    if !is_valid_container_name(&container_name) {
        return Err("invalid_container_name");
    }
    Ok(container_name)
}

fn verify_existing_container_identity(
    path: &Path,
    expected_key: &SaveKey,
    expected_container_name: &str,
) -> Result<(), &'static str> {
    let meta = match fs::metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
        Err(_) => return Err("io_error"),
    };
    if !meta.is_file() {
        // Let atomic rename fail cleanly (exercising temp cleanup) for non-file destinations.
        return Ok(());
    }
    match parse_container_header_identity(path, expected_key) {
        Ok(existing_name) => {
            if existing_name != expected_container_name {
                return Err("identity_mismatch");
            }
            Ok(())
        }
        Err("identity_mismatch") => Err("identity_mismatch"),
        Err("io_error") => Err("io_error"),
        Err(corrupt_reason) => {
            // Unparseable/corrupt files carry no provable foreign identity; allow atomic
            // replacement so a damaged file cannot permanently block commits.
            trace_gamesave_persist_diag("replace_corrupt", corrupt_reason);
            Ok(())
        }
    }
}

fn load_partition_from_disk(root: &Path, key: &SaveKey) -> StorePartition {
    let mut partition = StorePartition::default();
    let dir = partition_dir_path(root, key);
    let entries = match fs::read_dir(&dir) {
        Ok(e) => e,
        Err(e) if e.kind() == ErrorKind::NotFound => return partition,
        Err(_) => {
            trace_gamesave_persist_diag("load_dir", "io_error");
            return partition;
        }
    };
    let mut used_bytes = 0u64;
    for item in entries {
        let Ok(entry) = item else {
            trace_gamesave_persist_diag("load_entry", "io_error");
            continue;
        };
        let path = entry.path();
        let is_gs = path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| ext == "gs");
        if !is_gs {
            continue;
        }
        let Ok(file_type) = entry.file_type() else {
            trace_gamesave_persist_diag("load_entry", "io_error");
            continue;
        };
        if !file_type.is_file() {
            continue;
        }
        match parse_container_file(&path, key) {
            Ok((container_name, container_entry)) => {
                let expected_path = container_file_path(root, key, &container_name);
                if path.file_name() != expected_path.file_name() {
                    trace_gamesave_persist_diag("skip", "filename_identity_mismatch");
                    continue;
                }
                let entry_size = container_entry.total_size();
                if used_bytes.saturating_add(entry_size) > XGAMESAVE_DEFAULT_QUOTA_BYTES {
                    trace_gamesave_persist_diag("skip", "quota_exceeded");
                    continue;
                }
                used_bytes = used_bytes.saturating_add(entry_size);
                partition.containers.insert(container_name, container_entry);
            }
            Err(reason) => {
                trace_gamesave_persist_diag("skip", reason);
            }
        }
    }
    partition
}

fn write_container_file_atomic(path: &Path, bytes: &[u8]) -> Result<(), &'static str> {
    #[cfg(test)]
    if FAIL_NEXT_PERSIST.swap(false, Ordering::SeqCst) {
        return Err("injected_write_failure");
    }
    let Some(parent) = path.parent() else {
        return Err("invalid_path");
    };
    let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
        return Err("invalid_path");
    };
    fs::create_dir_all(parent).map_err(|_| "create_dir_failed")?;

    let pid = std::process::id();
    let mut created = None;
    for _ in 0..GAMESAVE_MAX_TEMP_ATTEMPTS {
        let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent.join(format!(".{file_name}.{pid}.{seq}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(f) => {
                created = Some((f, tmp_path));
                break;
            }
            Err(e) if e.kind() == ErrorKind::AlreadyExists => continue,
            Err(_) => return Err("temp_create_failed"),
        }
    }
    let Some((mut tmp_file, tmp_path)) = created else {
        return Err("temp_create_exhausted");
    };

    if tmp_file.write_all(bytes).is_err() {
        drop(tmp_file);
        let _ = fs::remove_file(&tmp_path);
        return Err("temp_write_failed");
    }
    if tmp_file.sync_all().is_err() {
        drop(tmp_file);
        let _ = fs::remove_file(&tmp_path);
        return Err("temp_sync_failed");
    }
    let expected_len = bytes.len() as u64;
    let actual_len = match tmp_file.metadata() {
        Ok(m) => m.len(),
        Err(_) => {
            drop(tmp_file);
            let _ = fs::remove_file(&tmp_path);
            return Err("temp_stat_failed");
        }
    };
    if actual_len != expected_len {
        drop(tmp_file);
        let _ = fs::remove_file(&tmp_path);
        return Err("temp_size_mismatch");
    }
    drop(tmp_file);
    if fs::rename(&tmp_path, path).is_err() {
        let _ = fs::remove_file(&tmp_path);
        return Err("rename_failed");
    }
    Ok(())
}

fn persist_container_to_disk(
    root: &Path,
    key: &SaveKey,
    container_name: &str,
    entry: &ContainerEntry,
) -> Result<(), &'static str> {
    let dest = container_file_path(root, key, container_name);
    verify_existing_container_identity(&dest, key, container_name)?;
    let bytes = serialize_container_file(key, container_name, entry)?;
    write_container_file_atomic(&dest, &bytes)
}

fn delete_container_from_disk(
    root: &Path,
    key: &SaveKey,
    container_name: &str,
) -> Result<(), &'static str> {
    let dest = container_file_path(root, key, container_name);
    match fs::remove_file(&dest) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        Err(_) => Err("remove_failed"),
    }
}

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
    let mut guard = GAMESAVE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(pk) = guard
        .providers
        .get(&(provider as usize))
        .map(|p| PartitionKey {
            root: p.root.clone(),
            key: p.key.clone(),
        })
    else {
        return Err(E_HANDLE);
    };
    guard.ensure_partition_loaded(&pk);
    let Some(partition) = guard.partitions.get(&pk) else {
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
    let mut guard = GAMESAVE.lock().unwrap_or_else(|e| e.into_inner());
    let Some((pk, container_name)) = guard.containers.get(&(container as usize)).map(|s| {
        (
            PartitionKey {
                root: s.root.clone(),
                key: s.key.clone(),
            },
            s.name.clone(),
        )
    }) else {
        return Err(E_HANDLE);
    };
    guard.ensure_partition_loaded(&pk);
    let Some(entry) = guard
        .partitions
        .get(&pk)
        .and_then(|p| p.containers.get(&container_name))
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

    let mut guard = GAMESAVE.lock().unwrap_or_else(|e| e.into_inner());
    let Some((pk, container_name)) = guard.containers.get(&(container as usize)).map(|s| {
        (
            PartitionKey {
                root: s.root.clone(),
                key: s.key.clone(),
            },
            s.name.clone(),
        )
    }) else {
        return Err(E_HANDLE);
    };
    guard.ensure_partition_loaded(&pk);
    let Some(entry) = guard
        .partitions
        .get(&pk)
        .and_then(|p| p.containers.get(&container_name))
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
    let session_root = crate::kernel::KernelContext::current()
        .map(|ctx| ctx.gamesave_root().map(Path::to_path_buf));
    let mut guard = GAMESAVE.lock().unwrap_or_else(|e| e.into_inner());
    let root = match session_root {
        Some(scoped) => scoped,
        None => guard.active_fallback_root(),
    };
    let pk = PartitionKey {
        root: root.clone(),
        key: key.clone(),
    };
    guard.ensure_partition_loaded(&pk);
    let id = guard.alloc_id();
    guard.partitions.entry(pk).or_default();
    guard.providers.insert(id, ProviderState { root, key });
    Ok(id as XGameSaveProviderHandle)
}

fn query_remaining_quota(provider: XGameSaveProviderHandle) -> Result<i64, i32> {
    if provider.is_null() {
        return Err(E_HANDLE);
    }
    let mut guard = GAMESAVE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(pk) = guard
        .providers
        .get(&(provider as usize))
        .map(|p| PartitionKey {
            root: p.root.clone(),
            key: p.key.clone(),
        })
    else {
        return Err(E_HANDLE);
    };
    guard.ensure_partition_loaded(&pk);
    let remaining = guard
        .partitions
        .get(&pk)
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
    let (pk, container_name) = {
        let Some(update) = guard.updates.get(&(update_context as usize)) else {
            return E_HANDLE;
        };
        if update.submitted {
            return E_INVALIDARG;
        }
        if update.staged_write_bytes() > XGAMESAVE_MAX_UPDATE_SIZE_BYTES {
            return E_GS_UPDATE_TOO_BIG;
        }
        (
            PartitionKey {
                root: update.root.clone(),
                key: update.key.clone(),
            },
            update.container_name.clone(),
        )
    };

    guard.ensure_partition_loaded(&pk);

    let proposed = {
        let Some(update) = guard.updates.get(&(update_context as usize)) else {
            return E_HANDLE;
        };
        let partition = guard.partitions.get(&pk);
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
        if (used as i128) + delta > (XGAMESAVE_DEFAULT_QUOTA_BYTES as i128) {
            return E_GS_QUOTA_EXCEEDED;
        }

        // Build proposed container state on a clone so disk write failures never
        // diverge in-memory state or consume the caller's pending update.
        let mut entry = existing_container
            .cloned()
            .unwrap_or_else(|| ContainerEntry {
                display_name: container_name.clone(),
                blobs: BTreeMap::new(),
                last_modified_time: unix_timestamp_secs(),
            });
        if let Some(dn) = &update.display_name {
            entry.display_name = dn.clone();
        }
        for (blob_name, op) in &update.ops {
            match op {
                PendingBlobOp::Write(data) => {
                    entry.blobs.insert(blob_name.clone(), data.clone());
                }
                PendingBlobOp::Delete => {
                    entry.blobs.remove(blob_name);
                }
            }
        }
        entry.last_modified_time = unix_timestamp_secs();
        entry
    };

    if let Some(root) = pk.root.as_deref()
        && let Err(reason) = persist_container_to_disk(root, &pk.key, &container_name, &proposed)
    {
        trace_gamesave_persist_diag("write", reason);
        return E_FAIL;
    }

    let Some(update_mut) = guard.updates.get_mut(&(update_context as usize)) else {
        return E_HANDLE;
    };
    update_mut.submitted = true;
    update_mut.display_name = None;
    update_mut.ops.clear();

    guard
        .partitions
        .entry(pk)
        .or_default()
        .containers
        .insert(container_name, proposed);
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    static PERSIST_TEST_LOCK: Mutex<()> = Mutex::new(());

    struct TestDir(PathBuf);

    impl TestDir {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(1);
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "nyxia-gamesave-test-{tag}-{}-{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create test dir");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct RecordedContainer {
        name: String,
        display_name: String,
        blob_count: u32,
        total_size: u64,
        last_modified_time: i64,
    }

    extern "win64" fn collect_containers(
        info: *const XGameSaveContainerInfo,
        context: *mut c_void,
    ) -> bool {
        // SAFETY: called synchronously by `invoke_container_callbacks` with live pointers.
        unsafe {
            let info = &*info;
            let out = &mut *(context as *mut Vec<RecordedContainer>);
            let name = CStr::from_ptr(info.name as *const i8)
                .to_string_lossy()
                .into_owned();
            let display_name = CStr::from_ptr(info.display_name as *const i8)
                .to_string_lossy()
                .into_owned();
            out.push(RecordedContainer {
                name,
                display_name,
                blob_count: info.blob_count,
                total_size: info.total_size,
                last_modified_time: info.last_modified_time,
            });
        }
        true
    }

    fn open_provider(xuid: u64, scid: &str) -> (XUserHandle, XGameSaveProviderHandle) {
        let user = super::super::user::alloc_user(xuid, 1);
        let scid_c = CString::new(scid).expect("scid cstr");
        let mut provider: XGameSaveProviderHandle = std::ptr::null_mut();
        // SAFETY: valid CString and writable out-pointer.
        let hr = unsafe {
            win64_xgame_save_initialize_provider(
                user,
                scid_c.as_ptr() as *const u8,
                false,
                &mut provider,
            )
        };
        assert_eq!(hr, S_OK);
        assert!(!provider.is_null());
        (user, provider)
    }

    fn close_provider_and_user(user: XUserHandle, provider: XGameSaveProviderHandle) {
        win64_xgame_save_close_provider(provider);
        super::super::user::win64_xuser_close_handle(user);
    }

    fn list_containers(provider: XGameSaveProviderHandle) -> Vec<RecordedContainer> {
        let mut out = Vec::new();
        // SAFETY: `out` lives for the entire synchronous enumeration call.
        let hr = unsafe {
            win64_xgame_save_enumerate_container_info(
                provider,
                (&mut out as *mut Vec<RecordedContainer>).cast(),
                Some(collect_containers),
            )
        };
        assert_eq!(hr, S_OK);
        out
    }

    fn read_blob(
        provider: XGameSaveProviderHandle,
        container_name: &str,
        blob_name: &str,
    ) -> Result<Vec<u8>, i32> {
        let cname = CString::new(container_name).unwrap();
        let mut container: XGameSaveContainerHandle = std::ptr::null_mut();
        // SAFETY: valid pointers.
        let hr = unsafe {
            win64_xgame_save_create_container(provider, cname.as_ptr() as *const u8, &mut container)
        };
        if hr != S_OK {
            return Err(hr);
        }
        let bname = CString::new(blob_name).unwrap();
        let names = [bname.as_ptr() as *const u8];
        let mut count = 1u32;
        let mut buf = vec![0u8; size_of::<XGameSaveBlob>() + blob_name.len() + 1 + 4096];
        // SAFETY: valid pointers and sized buffer.
        let mut read_hr = unsafe {
            win64_xgame_save_read_blob_data(
                container,
                names.as_ptr(),
                &mut count,
                buf.len(),
                buf.as_mut_ptr().cast(),
            )
        };
        if read_hr == E_GS_PROVIDED_BUFFER_TOO_SMALL {
            // Re-read with a larger buffer when testing multi-megabyte blobs.
            let mut async_block = XAsyncBlock::default();
            // SAFETY: valid pointers.
            let async_hr = unsafe {
                win64_xgame_save_read_blob_data_async(
                    container,
                    names.as_ptr(),
                    1,
                    &mut async_block,
                )
            };
            if async_hr != S_OK {
                win64_xgame_save_close_container(container);
                return Err(async_hr);
            }
            let mut needed = 0usize;
            // SAFETY: valid async block.
            let _ = unsafe {
                super::super::async_ops::win64_xasync_get_result_size(&mut async_block, &mut needed)
            };
            buf.resize(needed.max(size_of::<XGameSaveBlob>()), 0);
            let mut out_count = 0u32;
            // SAFETY: valid buffer of exact size `needed`.
            read_hr = unsafe {
                win64_xgame_save_read_blob_data_result(
                    &mut async_block,
                    buf.len(),
                    buf.as_mut_ptr().cast(),
                    &mut out_count,
                )
            };
            count = out_count;
        }
        win64_xgame_save_close_container(container);
        if read_hr != S_OK {
            return Err(read_hr);
        }
        assert_eq!(count, 1);
        // SAFETY: `pack_blobs_into_buffer` initialized entry 0 inside `buf`.
        let blob = unsafe { std::ptr::read_unaligned(buf.as_ptr().cast::<XGameSaveBlob>()) };
        // SAFETY: `blob.data` points inside `buf` for `blob.info.size` bytes.
        let data = unsafe { std::slice::from_raw_parts(blob.data, blob.info.size as usize) };
        Ok(data.to_vec())
    }

    fn write_container_update(
        provider: XGameSaveProviderHandle,
        container_name: &str,
        display_name: Option<&str>,
        writes: &[(&str, &[u8])],
        deletes: &[&str],
    ) -> i32 {
        let cname = CString::new(container_name).unwrap();
        let mut container: XGameSaveContainerHandle = std::ptr::null_mut();
        // SAFETY: valid pointers.
        let hr = unsafe {
            win64_xgame_save_create_container(provider, cname.as_ptr() as *const u8, &mut container)
        };
        assert_eq!(hr, S_OK);

        let dn_c = display_name.map(|s| CString::new(s).unwrap());
        let dn_ptr = dn_c
            .as_ref()
            .map_or(std::ptr::null(), |c| c.as_ptr() as *const u8);
        let mut update: XGameSaveUpdateHandle = std::ptr::null_mut();
        // SAFETY: valid pointers.
        assert_eq!(
            unsafe { win64_xgame_save_create_update(container, dn_ptr, &mut update) },
            S_OK
        );
        for (blob_name, payload) in writes {
            let bn = CString::new(*blob_name).unwrap();
            // SAFETY: valid pointers and lengths.
            assert_eq!(
                unsafe {
                    win64_xgame_save_submit_blob_write(
                        update,
                        bn.as_ptr() as *const u8,
                        payload.as_ptr(),
                        payload.len(),
                    )
                },
                S_OK
            );
        }
        for blob_name in deletes {
            let bn = CString::new(*blob_name).unwrap();
            // SAFETY: valid pointers.
            assert_eq!(
                unsafe { win64_xgame_save_submit_blob_delete(update, bn.as_ptr() as *const u8) },
                S_OK
            );
        }
        let submit_hr = win64_xgame_save_submit_update(update);
        win64_xgame_save_close_update(update);
        win64_xgame_save_close_container(container);
        submit_hr
    }

    fn collect_all_rel_paths(root: &Path) -> Vec<String> {
        let mut out = Vec::new();
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            let Ok(rd) = fs::read_dir(&dir) else {
                continue;
            };
            for entry in rd.flatten() {
                let p = entry.path();
                if let Ok(rel) = p.strip_prefix(root) {
                    out.push(rel.to_string_lossy().into_owned());
                }
                if p.is_dir() {
                    stack.push(p);
                }
            }
        }
        out.sort();
        out
    }

    #[test]
    fn sha256_and_crc32_match_standard_vectors() {
        assert_eq!(
            hex_prefix_lower(&sha256(b""), 32),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex_prefix_lower(&sha256(b"abc"), 32),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex_prefix_lower(
                &sha256(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
                32
            ),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        assert_eq!(crc32_ieee(b"123456789"), 0xcbf4_3926);
    }

    #[test]
    fn default_none_root_stays_in_memory_and_isolates_roots() {
        let _lock = PERSIST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir_a = TestDir::new("iso-a");
        let dir_b = TestDir::new("iso-b");
        let scid = "00000000-0000-0000-0000-000000000101";
        let xuid = 0x1111_2222_3333_4444;

        {
            let _g = enter_gamesave_root(None);
            let (u, p) = open_provider(xuid, scid);
            assert_eq!(
                write_container_update(p, "mem_only", Some("Mem"), &[("b", b"inmem")], &[]),
                S_OK
            );
            assert_eq!(read_blob(p, "mem_only", "b"), Ok(b"inmem".to_vec()));
            close_provider_and_user(u, p);
        }
        assert!(collect_all_rel_paths(dir_a.path()).is_empty());

        {
            let _g = enter_gamesave_root(Some(dir_a.path().to_path_buf()));
            let (u, p) = open_provider(xuid, scid);
            assert!(list_containers(p).is_empty());
            assert_eq!(
                write_container_update(p, "root_a", Some("Root A"), &[("b", b"alpha")], &[]),
                S_OK
            );
            close_provider_and_user(u, p);
        }

        {
            let _g = enter_gamesave_root(Some(dir_b.path().to_path_buf()));
            let (u, p) = open_provider(xuid, scid);
            assert!(list_containers(p).is_empty());
            assert_eq!(read_blob(p, "root_a", "b"), Err(E_GS_BLOB_NOT_FOUND));
            close_provider_and_user(u, p);
        }
    }

    #[test]
    fn persistence_round_trip_covers_paths_case_empty_delete_and_quota() {
        let _lock = PERSIST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = TestDir::new("round-trip");
        let scid = "secret-scid-00000000-0000-0000-0001";
        let xuid = 0x0102_0304_0506_0708;

        let expected_before: Vec<RecordedContainer>;
        let expected_quota: i64;
        {
            let _g = enter_gamesave_root(Some(dir.path().to_path_buf()));
            let (u, p) = open_provider(xuid, scid);

            // CreateContainer alone must remain handle-only (not persisted yet).
            let cname = CString::new("uncommitted").unwrap();
            let mut ch: XGameSaveContainerHandle = std::ptr::null_mut();
            // SAFETY: valid pointers.
            assert_eq!(
                unsafe {
                    win64_xgame_save_create_container(p, cname.as_ptr() as *const u8, &mut ch)
                },
                S_OK
            );
            win64_xgame_save_close_container(ch);
            assert!(list_containers(p).is_empty());

            // Nested /, case-distinct (SaveA vs savea), Windows reserved (CON), and empty update.
            assert_eq!(
                write_container_update(
                    p,
                    "dir/sub/slot_1",
                    Some("Nested Slot"),
                    &[("header", b"HDR1"), ("payload", &[0xaa; 512])],
                    &[],
                ),
                S_OK
            );
            assert_eq!(
                write_container_update(p, "SaveA", Some("Upper"), &[("v", b"UPPER")], &[]),
                S_OK
            );
            assert_eq!(
                write_container_update(p, "savea", Some("Lower"), &[("v", b"lower")], &[]),
                S_OK
            );
            assert_eq!(
                write_container_update(p, "CON", Some("Reserved"), &[("k", b"reserved")], &[]),
                S_OK
            );
            assert_eq!(
                write_container_update(p, "empty_box", Some("Empty Box"), &[], &[]),
                S_OK
            );
            // Delete one blob from nested container and keep the other.
            assert_eq!(
                write_container_update(p, "dir/sub/slot_1", None, &[], &["header"]),
                S_OK
            );
            // Create then delete a container.
            assert_eq!(
                write_container_update(p, "temp_del", Some("Temp"), &[("x", b"gone")], &[]),
                S_OK
            );
            let del_name = CString::new("temp_del").unwrap();
            // SAFETY: valid pointers.
            assert_eq!(
                unsafe { win64_xgame_save_delete_container(p, del_name.as_ptr() as *const u8) },
                S_OK
            );
            // Deleting a missing container succeeds cleanly.
            let missing_name = CString::new("does_not_exist").unwrap();
            // SAFETY: valid pointers.
            assert_eq!(
                unsafe { win64_xgame_save_delete_container(p, missing_name.as_ptr() as *const u8) },
                S_OK
            );

            expected_before = list_containers(p);
            let mut rem = 0i64;
            // SAFETY: valid writable pointer.
            assert_eq!(
                unsafe { win64_xgame_save_get_remaining_quota(p, &mut rem) },
                S_OK
            );
            expected_quota = rem;
            close_provider_and_user(u, p);
        }

        // Verify no raw guest strings appear anywhere in host paths.
        let rel_paths = collect_all_rel_paths(dir.path());
        assert_eq!(rel_paths.len(), 6); // 1 partition dir + 5 container files
        for rel in &rel_paths {
            assert!(!rel.contains("secret-scid"));
            assert!(!rel.contains("SaveA"));
            assert!(!rel.contains("savea"));
            assert!(!rel.contains("CON"));
            assert!(!rel.contains("slot_1"));
            assert!(!rel.contains("empty_box"));
        }

        // Simulated restart: re-enter root and verify fresh load from disk.
        {
            let _g = enter_gamesave_root(Some(dir.path().to_path_buf()));
            let (u, p) = open_provider(xuid, scid);

            let after = list_containers(p);
            assert_eq!(after, expected_before);
            assert_eq!(after.len(), 5);
            assert!(after.iter().all(|c| c.name != "uncommitted"));
            assert!(after.iter().all(|c| c.name != "temp_del"));

            let mut rem_after = 0i64;
            // SAFETY: valid writable pointer.
            assert_eq!(
                unsafe { win64_xgame_save_get_remaining_quota(p, &mut rem_after) },
                S_OK
            );
            assert_eq!(rem_after, expected_quota);

            assert_eq!(
                read_blob(p, "dir/sub/slot_1", "header"),
                Err(E_GS_BLOB_NOT_FOUND)
            );
            assert_eq!(
                read_blob(p, "dir/sub/slot_1", "payload"),
                Ok(vec![0xaa; 512])
            );
            assert_eq!(read_blob(p, "SaveA", "v"), Ok(b"UPPER".to_vec()));
            assert_eq!(read_blob(p, "savea", "v"), Ok(b"lower".to_vec()));
            assert_eq!(read_blob(p, "CON", "k"), Ok(b"reserved".to_vec()));
            close_provider_and_user(u, p);
        }
    }

    #[test]
    fn corrupt_and_foreign_files_are_skipped_with_privacy_safe_diag() {
        let _lock = PERSIST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _trace_lock = crate::trace::lock_trace_for_test();
        let prev_trace = crate::trace::hle_trace_stderr_enabled();
        crate::trace::clear_hle_trace();
        crate::trace::set_hle_trace_stderr(true);

        let dir = TestDir::new("corrupt");
        let scid = "scid-corrupt-test";
        let xuid = 0x5555_6666_7777_8888;
        let key = SaveKey {
            scid: scid.to_string(),
            xuid,
        };

        {
            let _g = enter_gamesave_root(Some(dir.path().to_path_buf()));
            let (u, p) = open_provider(xuid, scid);
            assert_eq!(
                write_container_update(p, "good", Some("Good"), &[("b", b"ok")], &[]),
                S_OK
            );
            close_provider_and_user(u, p);
        }

        let pdir = partition_dir_path(dir.path(), &key);
        // Truncated header.
        fs::write(pdir.join("c_00000000000000000000000000000001.gs"), b"NXGS").unwrap();
        // Valid magic, bad checksum.
        let mut bad_crc = serialize_container_file(
            &key,
            "bad_crc",
            &ContainerEntry {
                display_name: "Bad".to_string(),
                blobs: BTreeMap::new(),
                last_modified_time: 123,
            },
        )
        .unwrap();
        let last = bad_crc.len() - 1;
        bad_crc[last] ^= 0xff;
        fs::write(container_file_path(dir.path(), &key, "bad_crc"), &bad_crc).unwrap();
        // Foreign container identity stored inside this partition.
        let foreign_key = SaveKey {
            scid: "other-scid".to_string(),
            xuid: 99,
        };
        let foreign_bytes = serialize_container_file(
            &foreign_key,
            "foreign",
            &ContainerEntry {
                display_name: "Foreign".to_string(),
                blobs: BTreeMap::new(),
                last_modified_time: 456,
            },
        )
        .unwrap();
        fs::write(
            container_file_path(dir.path(), &key, "foreign"),
            &foreign_bytes,
        )
        .unwrap();
        // Valid header/identity but filename does not match container_name hash.
        let renamed_bytes = serialize_container_file(
            &key,
            "real_name",
            &ContainerEntry {
                display_name: "Renamed".to_string(),
                blobs: BTreeMap::new(),
                last_modified_time: 789,
            },
        )
        .unwrap();
        fs::write(
            container_file_path(dir.path(), &key, "wrong_name"),
            &renamed_bytes,
        )
        .unwrap();

        {
            let _g = enter_gamesave_root(Some(dir.path().to_path_buf()));
            let (u, p) = open_provider(xuid, scid);
            let containers = list_containers(p);
            assert_eq!(containers.len(), 1);
            assert_eq!(containers[0].name, "good");
            assert_eq!(read_blob(p, "good", "b"), Ok(b"ok".to_vec()));
            close_provider_and_user(u, p);
        }

        let recent = crate::trace::recent_hle_calls(64);
        crate::trace::set_hle_trace_stderr(prev_trace);
        let skip_lines: Vec<&String> = recent
            .iter()
            .filter(|l| l.contains("XGameSave persistence skip"))
            .collect();
        assert!(
            skip_lines.len() >= 4,
            "expected skip diagnostics, got {recent:?}"
        );
        let dir_str = dir.path().to_string_lossy();
        for line in skip_lines {
            assert!(!line.contains(dir_str.as_ref()));
            assert!(!line.contains(scid));
            assert!(!line.contains("other-scid"));
            assert!(!line.contains("foreign"));
        }
    }

    #[test]
    fn write_and_delete_failures_keep_memory_and_disk_consistent() {
        let _lock = PERSIST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = TestDir::new("failures");
        let scid = "scid-failure-test";
        let xuid = 0xaaaa_bbbb_cccc_dddd;
        let key = SaveKey {
            scid: scid.to_string(),
            xuid,
        };

        let _g = enter_gamesave_root(Some(dir.path().to_path_buf()));
        let (u, p) = open_provider(xuid, scid);

        // Initial valid v1 write.
        assert_eq!(
            write_container_update(p, "slot1", Some("V1"), &[("data", b"v1-bytes")], &[]),
            S_OK
        );

        // Case 1: injected atomic write failure preserves v1 in memory, v1 on disk, and leaves update unsubmitted.
        let cname = CString::new("slot1").unwrap();
        let mut ch: XGameSaveContainerHandle = std::ptr::null_mut();
        // SAFETY: valid pointers.
        assert_eq!(
            unsafe { win64_xgame_save_create_container(p, cname.as_ptr() as *const u8, &mut ch) },
            S_OK
        );
        let mut upd: XGameSaveUpdateHandle = std::ptr::null_mut();
        let v2_dn = CString::new("V2").unwrap();
        // SAFETY: valid pointers.
        assert_eq!(
            unsafe { win64_xgame_save_create_update(ch, v2_dn.as_ptr() as *const u8, &mut upd) },
            S_OK
        );
        let bn = CString::new("data").unwrap();
        // SAFETY: valid pointers.
        assert_eq!(
            unsafe {
                win64_xgame_save_submit_blob_write(
                    upd,
                    bn.as_ptr() as *const u8,
                    b"v2-bytes".as_ptr(),
                    8,
                )
            },
            S_OK
        );
        FAIL_NEXT_PERSIST.store(true, Ordering::SeqCst);
        assert_eq!(win64_xgame_save_submit_update(upd), E_FAIL);
        assert_eq!(read_blob(p, "slot1", "data"), Ok(b"v1-bytes".to_vec()));
        let slot1_path = container_file_path(dir.path(), &key, "slot1");
        let (_, disk_entry) = parse_container_file(&slot1_path, &key).unwrap();
        assert_eq!(disk_entry.display_name, "V1");
        assert_eq!(disk_entry.blobs.get("data").unwrap(), b"v1-bytes");

        // Retry with the same unsubmitted update handle succeeds.
        assert_eq!(win64_xgame_save_submit_update(upd), S_OK);
        win64_xgame_save_close_update(upd);
        win64_xgame_save_close_container(ch);
        assert_eq!(read_blob(p, "slot1", "data"), Ok(b"v2-bytes".to_vec()));

        // Case 2: directory at destination causes rename failure + temp cleanup.
        let blocked_path = container_file_path(dir.path(), &key, "blocked");
        fs::create_dir_all(&blocked_path).unwrap();
        assert_eq!(
            write_container_update(p, "blocked", Some("Blocked"), &[("k", b"v")], &[]),
            E_FAIL
        );
        assert!(list_containers(p).iter().all(|c| c.name != "blocked"));
        let pdir = partition_dir_path(dir.path(), &key);
        let leftover_tmps: Vec<_> = fs::read_dir(&pdir)
            .unwrap()
            .flatten()
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("tmp"))
            .collect();
        assert!(leftover_tmps.is_empty());

        // Case 3: foreign file at destination refuses overwrite and preserves foreign bytes.
        let foreign_dest = container_file_path(dir.path(), &key, "collision");
        let foreign_key = SaveKey {
            scid: "foreign-scid".to_string(),
            xuid: 1234,
        };
        let foreign_bytes = serialize_container_file(
            &foreign_key,
            "other",
            &ContainerEntry {
                display_name: "Foreign".to_string(),
                blobs: BTreeMap::new(),
                last_modified_time: 1,
            },
        )
        .unwrap();
        fs::write(&foreign_dest, &foreign_bytes).unwrap();
        assert_eq!(
            write_container_update(p, "collision", Some("Mine"), &[("k", b"v")], &[]),
            E_FAIL
        );
        assert_eq!(fs::read(&foreign_dest).unwrap(), foreign_bytes);
        assert!(list_containers(p).iter().all(|c| c.name != "collision"));

        // Case 4: DeleteContainer fails with E_FAIL if removal fails (directory at path),
        // keeping the in-memory entry intact.
        fs::remove_file(&slot1_path).unwrap();
        fs::create_dir_all(&slot1_path).unwrap();
        assert_eq!(
            unsafe { win64_xgame_save_delete_container(p, cname.as_ptr() as *const u8) },
            E_FAIL
        );
        assert!(list_containers(p).iter().any(|c| c.name == "slot1"));

        close_provider_and_user(u, p);
    }

    #[test]
    fn container_accumulating_above_16mib_persists_and_reloads() {
        let _lock = PERSIST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = TestDir::new("large-container");
        let scid = "scid-large-container";
        let xuid = 0x9999_0000_1111_2222;
        let nine_mib = vec![0x5a_u8; 9 * 1024 * 1024];

        {
            let _g = enter_gamesave_root(Some(dir.path().to_path_buf()));
            let (u, p) = open_provider(xuid, scid);
            assert_eq!(
                write_container_update(p, "big", Some("Big"), &[("part1", &nine_mib)], &[]),
                S_OK
            );
            assert_eq!(
                write_container_update(p, "big", None, &[("part2", &nine_mib)], &[]),
                S_OK
            );
            close_provider_and_user(u, p);
        }

        {
            let _g = enter_gamesave_root(Some(dir.path().to_path_buf()));
            let (u, p) = open_provider(xuid, scid);
            let containers = list_containers(p);
            assert_eq!(containers.len(), 1);
            assert_eq!(containers[0].blob_count, 2);
            assert_eq!(containers[0].total_size, (18 * 1024 * 1024) as u64);
            let mut rem = 0i64;
            // SAFETY: valid writable pointer.
            assert_eq!(
                unsafe { win64_xgame_save_get_remaining_quota(p, &mut rem) },
                S_OK
            );
            assert_eq!(
                rem,
                (XGAMESAVE_DEFAULT_QUOTA_BYTES as i64) - (18 * 1024 * 1024) as i64
            );
            close_provider_and_user(u, p);
        }
    }

    #[test]
    fn overlapping_guards_and_out_of_order_drops_preserve_roots_and_handles() {
        let _lock = PERSIST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir_a = TestDir::new("ooo-a");
        let dir_b = TestDir::new("ooo-b");
        let scid = "scid-overlap-test";
        let xuid = 0x1234_5678_9abc_def0;

        let g_a = enter_gamesave_root(Some(dir_a.path().to_path_buf()));
        let (u_a, p_a) = open_provider(xuid, scid);
        assert_eq!(
            write_container_update(p_a, "slot", Some("A"), &[("v", b"from-a")], &[]),
            S_OK
        );

        let g_b = enter_gamesave_root(Some(dir_b.path().to_path_buf()));
        let (u_b, p_b) = open_provider(xuid, scid);
        assert_eq!(
            write_container_update(p_b, "slot", Some("B"), &[("v", b"from-b")], &[]),
            S_OK
        );

        // Enter an ephemeral fallback guard and drop g_a out of order while p_a/p_b remain live.
        let g_none = enter_gamesave_root(None);
        drop(g_a);

        // Both open handles must stay pinned to the exact roots they were opened under.
        assert_eq!(read_blob(p_a, "slot", "v"), Ok(b"from-a".to_vec()));
        assert_eq!(read_blob(p_b, "slot", "v"), Ok(b"from-b".to_vec()));

        // Updates through p_a must still persist to dir_a, never dir_b or memory-only.
        assert_eq!(
            write_container_update(p_a, "slot", Some("A2"), &[("v", b"from-a-v2")], &[]),
            S_OK
        );
        drop(g_none);
        assert_eq!(read_blob(p_b, "slot", "v"), Ok(b"from-b".to_vec()));

        // A new provider allocated while g_b is still top of stack sees dir_b, not dir_a.
        let (u_b2, p_b2) = open_provider(xuid, scid);
        assert_eq!(read_blob(p_b2, "slot", "v"), Ok(b"from-b".to_vec()));
        close_provider_and_user(u_b2, p_b2);
        close_provider_and_user(u_b, p_b);
        drop(g_b);
        close_provider_and_user(u_a, p_a);

        // Fresh reload from dir_a confirms A2 persisted accurately.
        let _g_reload = enter_gamesave_root(Some(dir_a.path().to_path_buf()));
        let (u_r, p_r) = open_provider(xuid, scid);
        assert_eq!(read_blob(p_r, "slot", "v"), Ok(b"from-a-v2".to_vec()));
        close_provider_and_user(u_r, p_r);
    }

    #[test]
    fn concurrent_kernel_contexts_isolate_persistent_and_ephemeral_sessions() {
        let _lock = PERSIST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir_a = TestDir::new("ctx-a");
        let dir_b = TestDir::new("ctx-b");
        let scid = "scid-concurrent-ctx";
        let xuid = 0xfeed_face_cafe_babe;

        let make_ctx = |console_dir: Option<PathBuf>, gamesave_dir: Option<PathBuf>| {
            let vfs: std::sync::Arc<dyn nyxia_vfs::TitleVfs> =
                std::sync::Arc::new(nyxia_vfs::LooseDirVfs::open(dir_a.path()).unwrap());
            let mem: std::sync::Arc<dyn nyxia_os::HostMemory> =
                std::sync::Arc::from(nyxia_os::default_memory());
            let clock: std::sync::Arc<dyn nyxia_os::HostClock> =
                std::sync::Arc::from(nyxia_os::default_clock());
            match console_dir {
                Some(cdir) => crate::kernel::KernelContext::with_storage_roots(
                    vfs,
                    mem,
                    clock,
                    cdir,
                    gamesave_dir,
                ),
                None => crate::kernel::KernelContext::new(vfs, mem, clock),
            }
        };

        // Even if a global fallback root is active, KernelContext::new stays strictly ephemeral.
        let _g_fallback = enter_gamesave_root(Some(dir_b.path().to_path_buf()));
        let ctx_a = make_ctx(
            Some(dir_a.path().join("console")),
            Some(dir_a.path().join("gamesave")),
        );
        let ctx_mem = make_ctx(None, None);

        let t1 = std::thread::spawn(move || {
            let _guard = crate::kernel::KernelContext::enter(&ctx_a);
            let (u, p) = open_provider(xuid, scid);
            assert_eq!(
                write_container_update(p, "slot", Some("CtxA"), &[("v", b"persist-a")], &[]),
                S_OK
            );
            close_provider_and_user(u, p);
        });
        let t2 = std::thread::spawn(move || {
            let _guard = crate::kernel::KernelContext::enter(&ctx_mem);
            let (u, p) = open_provider(xuid, scid);
            assert_eq!(
                write_container_update(p, "slot", Some("Mem"), &[("v", b"ephemeral")], &[]),
                S_OK
            );
            assert_eq!(read_blob(p, "slot", "v"), Ok(b"ephemeral".to_vec()));
            close_provider_and_user(u, p);
        });
        t1.join().unwrap();
        t2.join().unwrap();

        // Ephemeral session must never write to either persistent directory.
        assert!(collect_all_rel_paths(dir_b.path()).is_empty());
        assert_eq!(
            collect_all_rel_paths(&dir_a.path().join("gamesave")).len(),
            2
        );

        // Reload ctx_a fresh and confirm persisted bytes are intact.
        let ctx_a_reload = make_ctx(
            Some(dir_a.path().join("console")),
            Some(dir_a.path().join("gamesave")),
        );
        {
            let _guard = crate::kernel::KernelContext::enter(&ctx_a_reload);
            let (u, p) = open_provider(xuid, scid);
            assert_eq!(read_blob(p, "slot", "v"), Ok(b"persist-a".to_vec()));
            close_provider_and_user(u, p);
        }
    }

    #[test]
    fn corrupt_destination_file_is_replaced_on_commit_while_foreign_is_refused() {
        let _lock = PERSIST_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = TestDir::new("corrupt-overwrite");
        let scid = "scid-corrupt-overwrite";
        let xuid = 0x2468_1357_2468_1357;
        let key = SaveKey {
            scid: scid.to_string(),
            xuid,
        };

        // Write a corrupt truncated file directly at the container's hashed destination.
        let dest = container_file_path(dir.path(), &key, "slot_corrupt");
        fs::create_dir_all(dest.parent().unwrap()).unwrap();
        fs::write(&dest, b"NXGSAVE1-corrupt-garbage").unwrap();

        {
            let _g = enter_gamesave_root(Some(dir.path().to_path_buf()));
            let (u, p) = open_provider(xuid, scid);
            assert!(list_containers(p).is_empty());
            assert_eq!(
                write_container_update(p, "slot_corrupt", Some("Healed"), &[("v", b"good")], &[]),
                S_OK
            );
            close_provider_and_user(u, p);
        }

        {
            let _g = enter_gamesave_root(Some(dir.path().to_path_buf()));
            let (u, p) = open_provider(xuid, scid);
            let containers = list_containers(p);
            assert_eq!(containers.len(), 1);
            assert_eq!(containers[0].display_name, "Healed");
            assert_eq!(read_blob(p, "slot_corrupt", "v"), Ok(b"good".to_vec()));
            close_provider_and_user(u, p);
        }
    }
}
