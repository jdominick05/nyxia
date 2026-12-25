use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};

use super::persistence::load_partition_from_disk;
use super::types::XGAMESAVE_DEFAULT_QUOTA_BYTES;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct SaveKey {
    pub(super) scid: String,
    pub(super) xuid: u64,
}

#[derive(Clone, Default)]
pub(super) struct ContainerEntry {
    pub(super) display_name: String,
    pub(super) blobs: BTreeMap<String, Vec<u8>>,
    pub(super) last_modified_time: i64,
}

impl ContainerEntry {
    pub(super) fn total_size(&self) -> u64 {
        self.blobs
            .values()
            .fold(0u64, |acc, data| acc.saturating_add(data.len() as u64))
    }
}

#[derive(Default)]
pub(super) struct StorePartition {
    pub(super) containers: BTreeMap<String, ContainerEntry>,
}

impl StorePartition {
    pub(super) fn used_bytes(&self) -> u64 {
        self.containers
            .values()
            .fold(0u64, |acc, c| acc.saturating_add(c.total_size()))
    }

    pub(super) fn remaining_quota(&self) -> i64 {
        let used = self.used_bytes().min(i64::MAX as u64) as i64;
        (XGAMESAVE_DEFAULT_QUOTA_BYTES as i64).saturating_sub(used)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) struct PartitionKey {
    pub(super) root: Option<PathBuf>,
    pub(super) key: SaveKey,
}

pub(super) struct ProviderState {
    pub(super) root: Option<PathBuf>,
    pub(super) key: SaveKey,
}

pub(super) struct ContainerState {
    pub(super) root: Option<PathBuf>,
    pub(super) key: SaveKey,
    pub(super) name: String,
}

pub(super) enum PendingBlobOp {
    Write(Vec<u8>),
    Delete,
}

pub(super) struct UpdateState {
    pub(super) root: Option<PathBuf>,
    pub(super) key: SaveKey,
    pub(super) container_name: String,
    pub(super) display_name: Option<String>,
    pub(super) ops: BTreeMap<String, PendingBlobOp>,
    pub(super) submitted: bool,
}

impl UpdateState {
    pub(super) fn staged_write_bytes(&self) -> usize {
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

pub(super) struct GameSaveTables {
    next_id: usize,
    next_guard_id: u64,
    root_stack: Vec<RootGuardEntry>,
    loaded_partitions: HashSet<PartitionKey>,
    pub(super) partitions: HashMap<PartitionKey, StorePartition>,
    pub(super) providers: HashMap<usize, ProviderState>,
    pub(super) containers: HashMap<usize, ContainerState>,
    pub(super) updates: HashMap<usize, UpdateState>,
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

    pub(super) fn alloc_id(&mut self) -> usize {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(0x4753_0001);
        id
    }

    pub(super) fn active_fallback_root(&self) -> Option<PathBuf> {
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
    pub(super) fn gc_root_if_idle(&mut self, root: &Path) {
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
    pub(super) fn ensure_partition_loaded(&mut self, pk: &PartitionKey) {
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

pub(super) static GAMESAVE: LazyLock<Mutex<GameSaveTables>> =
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
