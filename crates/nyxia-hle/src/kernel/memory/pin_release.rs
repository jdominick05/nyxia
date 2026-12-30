//! Guest memory calls that move pages out from under a pin.
//!
//! A pin keeps guest pages where they are: a GPU import holds one for as long as it lives, and a
//! host read or write holds one for a moment. A call that unmaps or remaps pinned pages asks the
//! owners of the imports to let them go and tries again for a bounded time. Pages are never taken
//! away while a pin is held.

use std::collections::HashMap;
use std::sync::Arc;

use crate::kernel::KernelContext;

/// Lets go of the imports over `[start, end)` ranges and returns those it found, as
/// `(base, bytes)`. An import that work in flight still reads is let go once that work is done, and
/// its pin stays until then. Must not be called while a lock of the guest memory state is held.
pub type GuestPinReleaser = Arc<dyn Fn(&[(u64, u64)]) -> Vec<(u64, u64)> + Send + Sync>;

/// Ranges whose releases are counted one by one.
const TRACKED_RANGES: usize = 4096;

#[derive(Clone)]
struct Releaser(GuestPinReleaser);

impl std::fmt::Debug for Releaser {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("GuestPinReleaser")
    }
}

/// The owners of imports, and how often each range has been let go.
#[derive(Debug, Default)]
pub(in crate::kernel) struct PinReleaseState {
    releasers: Vec<Releaser>,
    times: HashMap<u64, u32>,
}

impl KernelContext {
    /// Add an owner of imports to ask when a memory call meets an import pin.
    pub fn add_guest_pin_releaser(&self, releaser: GuestPinReleaser) {
        self.virtual_memory
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .pin_release
            .releasers
            .push(Releaser(releaser));
    }

    /// Ask every owner to let go of the imports over `ranges`, without a lock of this context held.
    pub(super) fn release_guest_imports(&self, ranges: &[(u64, u64)]) -> Vec<(u64, u64)> {
        let releasers = {
            self.virtual_memory
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .pin_release
                .releasers
                .clone()
        };
        releasers
            .iter()
            .flat_map(|releaser| (releaser.0)(ranges))
            .collect()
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
