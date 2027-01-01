//! Guest memory calls that move pages out from under a pin.
//!
//! A pin keeps guest pages where they are: a GPU import holds one for as long as it lives, and a
//! host read or write holds one for a moment. A call that unmaps or remaps pinned pages asks the
//! owners of the imports to let them go and tries again for a bounded time. Pages are never taken
//! away while a pin is held.

use std::collections::HashMap;
use std::sync::{Arc, Weak};

pub use nyxia_os::pin_retry::PinReleaseScope;

use crate::kernel::KernelContext;

/// Lets go of the imports over `[start, end)` ranges matching `scope` and returns those it found,
/// as `(base, bytes)`. An import that work in flight still reads is let go once that work is done,
/// and its pin stays until then. Must not be called while a lock of the guest memory state is held.
pub type GuestPinReleaser =
    Arc<dyn Fn(&[(u64, u64)], PinReleaseScope) -> Vec<(u64, u64)> + Send + Sync>;

/// Weak handle to a [`GuestPinReleaser`] retained by a live device/importer so dropped devices are
/// pruned instead of accumulating in [`KernelContext`].
pub type WeakGuestPinReleaser =
    Weak<dyn Fn(&[(u64, u64)], PinReleaseScope) -> Vec<(u64, u64)> + Send + Sync>;

/// Clears tracked sparse GPU VA aliases overlapping `[start, end)` ranges without evicting slabs
/// or waiting on GPU work. Must not be called while a lock of the guest memory state is held.
pub type GuestSparseAliasClearer = Arc<dyn Fn(&[(u64, u64)]) + Send + Sync>;

/// Weak handle to a [`GuestSparseAliasClearer`] retained by a live device/importer so dropped
/// devices are pruned instead of accumulating in [`KernelContext`].
pub type WeakGuestSparseAliasClearer = Weak<dyn Fn(&[(u64, u64)]) + Send + Sync>;

/// Ranges whose releases are counted one by one.
const TRACKED_RANGES: usize = 4096;

#[derive(Clone)]
struct Releaser(WeakGuestPinReleaser);

impl std::fmt::Debug for Releaser {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("WeakGuestPinReleaser")
    }
}

#[derive(Clone)]
struct AliasClearer(WeakGuestSparseAliasClearer);

impl std::fmt::Debug for AliasClearer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("WeakGuestSparseAliasClearer")
    }
}

/// The owners of imports, sparse-alias clearers, and how often each range has been let go.
#[derive(Debug, Default)]
pub(in crate::kernel) struct PinReleaseState {
    releasers: Vec<Releaser>,
    alias_clearers: Vec<AliasClearer>,
    times: HashMap<u64, u32>,
}

impl KernelContext {
    /// Add a weak owner of imports to ask when a memory call meets an import pin.
    ///
    /// Dead entries (whose owner has dropped) are pruned on every insert and duplicate
    /// registrations of the same releaser are ignored.
    pub fn add_guest_pin_releaser(&self, releaser: WeakGuestPinReleaser) {
        let mut guard = self
            .virtual_memory
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let releasers = &mut guard.pin_release.releasers;
        releasers.retain(|entry| entry.0.strong_count() > 0);
        if releaser.strong_count() == 0 || releasers.iter().any(|entry| entry.0.ptr_eq(&releaser)) {
            return;
        }
        releasers.push(Releaser(releaser));
    }

    /// Ask every live owner to let go of the imports over `ranges` matching `scope`, without a
    /// lock of this context held. Dead entries are pruned when encountered.
    pub(super) fn release_guest_imports(
        &self,
        ranges: &[(u64, u64)],
        scope: PinReleaseScope,
    ) -> Vec<(u64, u64)> {
        let (live, saw_dead) = {
            let guard = self
                .virtual_memory
                .read()
                .unwrap_or_else(|e| e.into_inner());
            let mut live = Vec::with_capacity(guard.pin_release.releasers.len());
            let mut saw_dead = false;
            for entry in &guard.pin_release.releasers {
                if let Some(releaser) = entry.0.upgrade() {
                    live.push(releaser);
                } else {
                    saw_dead = true;
                }
            }
            (live, saw_dead)
        };
        if saw_dead {
            let mut guard = self
                .virtual_memory
                .write()
                .unwrap_or_else(|e| e.into_inner());
            guard
                .pin_release
                .releasers
                .retain(|entry| entry.0.strong_count() > 0);
        }
        live.iter()
            .flat_map(|releaser| releaser(ranges, scope))
            .collect()
    }

    /// Number of stored pin-releaser slots (test helper).
    #[cfg(test)]
    pub(crate) fn guest_pin_releaser_count(&self) -> usize {
        self.virtual_memory
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .pin_release
            .releasers
            .len()
    }

    /// Add a weak listener notified whenever `page_mapping_aliases.clear_range` actually clears or
    /// splits an alias on `VirtualFree`, `MEM_DECOMMIT`, `XMemUnmapPhysicalPages`, or
    /// `XMemMapPhysicalPages`.
    ///
    /// Dead entries (whose owner has dropped) are pruned on every insert and duplicate
    /// registrations of the same clearer are ignored.
    pub fn add_guest_sparse_alias_clearer(&self, clearer: WeakGuestSparseAliasClearer) {
        let mut guard = self
            .virtual_memory
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let clearers = &mut guard.pin_release.alias_clearers;
        clearers.retain(|entry| entry.0.strong_count() > 0);
        if clearer.strong_count() == 0 || clearers.iter().any(|entry| entry.0.ptr_eq(&clearer)) {
            return;
        }
        clearers.push(AliasClearer(clearer));
    }

    /// Notify every live sparse-alias clearer that `page_mapping_aliases` removed or split entries
    /// overlapping `ranges`, without holding any lock of this context. Dead entries are pruned
    /// when encountered.
    pub(super) fn notify_guest_sparse_aliases_cleared(&self, ranges: &[(u64, u64)]) {
        if ranges.is_empty() {
            return;
        }
        let (live, saw_dead) = {
            let guard = self
                .virtual_memory
                .read()
                .unwrap_or_else(|e| e.into_inner());
            if guard.pin_release.alias_clearers.is_empty() {
                return;
            }
            let mut live = Vec::with_capacity(guard.pin_release.alias_clearers.len());
            let mut saw_dead = false;
            for entry in &guard.pin_release.alias_clearers {
                if let Some(clearer) = entry.0.upgrade() {
                    live.push(clearer);
                } else {
                    saw_dead = true;
                }
            }
            (live, saw_dead)
        };
        if saw_dead {
            let mut guard = self
                .virtual_memory
                .write()
                .unwrap_or_else(|e| e.into_inner());
            guard
                .pin_release
                .alias_clearers
                .retain(|entry| entry.0.strong_count() > 0);
        }
        for clearer in live {
            clearer(ranges);
        }
    }

    /// Number of stored sparse-alias clearer slots (test helper).
    #[cfg(test)]
    pub(crate) fn guest_sparse_alias_clearer_count(&self) -> usize {
        self.virtual_memory
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .pin_release
            .alias_clearers
            .len()
    }

    /// Count a call that met a pin, and report it at each power of two, as well as a range that
    /// keeps being imported and let go.
    pub(super) fn note_pinned_change(
        &self,
        op: &str,
        released: &[(u64, u64)],
        retries: usize,
        refused: bool,
    ) {
        let bytes: u64 = released.iter().map(|&(_, bytes)| bytes).sum();
        let mut repeats = Vec::new();
        let calls = if released.is_empty() {
            let guard = self
                .virtual_memory
                .read()
                .unwrap_or_else(|e| e.into_inner());
            guard.ledger.record_pinned_change(0, 0, refused)
        } else {
            let mut guard = self
                .virtual_memory
                .write()
                .unwrap_or_else(|e| e.into_inner());
            for &(base, _) in released {
                let state = &mut guard.pin_release;
                if state.times.len() >= TRACKED_RANGES && !state.times.contains_key(&base) {
                    continue;
                }
                let times = state.times.entry(base).or_insert(0);
                *times = times.saturating_add(1);
                if *times >= 2 && times.is_power_of_two() {
                    repeats.push((base, *times));
                }
            }
            guard
                .ledger
                .record_pinned_change(released.len(), bytes, refused)
        };
        if calls.is_power_of_two() {
            eprintln!(
                "[nyxia-xmem] note op={op} met a pin: calls={calls} imports={} mib={} \
                 retries={retries} refused={refused}",
                released.len(),
                bytes >> 20,
            );
        }
        for (base, times) in repeats {
            eprintln!("[nyxia-xmem] note the import at 0x{base:x} has been let go {times} times");
        }
    }
}
