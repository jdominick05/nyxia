//! What a left-out dispatch would have written. It holds last frame's contents, or nothing, so an
//! `ExecuteIndirect` that reads its arguments or count there is left out too: garbage there can
//! fault or hang the card.
//!
//! # Entry lifecycle
//!
//! `STALE` maps each compute pipeline template's monotonic `u64` identity (never reused after
//! drop) to one [`Entry`] tagged with its owning device's monotonic `u64` identity.
//!
//! Every entry is in one of four states (plus **Absent**, i.e., not in the map):
//!
//! 1. **`Waiting`** (`phase = Phase::Waiting`, `waiters > 0`):
//!    No dispatch of this pipeline has been left out yet; at least one thread is actively blocked
//!    in `wait_for_compute` on a compile whose `job.result()` was `None`.
//!    - Entered by: [`begin_wait`] (returns an RAII [`WaitGuard`]).
//!    - Moved on by:
//!      - `WaitGuard::drop` (on any exit or unwind of `wait_for_compute`): decrements
//!        `waiters`; when `waiters` reaches `0` while still `Waiting`, removes the entry.
//!      - [`mark`] (when a wait times out and leaves out the dispatch): promotes to `Compiling`.
//!      - [`compiled`]`(id, false)` (compile failed): removes the entry.
//!      - [`clear_device`] (device drop): removes the entry.
//!    - Why it cannot stay forever: every wait in `wait_for_compute` is bounded by `CEILING` or
//!      compile completion/cancellation, and `WaitGuard::drop` always runs when it exits.
//!
//! 2. **`Compiling`** (`phase = Phase::Compiling`):
//!    At least one dispatch was left out while the compile had not yet finished.
//!    - Entered by: [`mark`] (from Absent or `Waiting`).
//!    - Moved on by:
//!      - [`compiled`]`(id, true)` (from `Job::finish` or `wait_for_compute`'s post-`mark`
//!        `job.result()` check): moves to `Compiled { expires: None }`.
//!      - [`compiled`]`(id, false)` (compile failed or cancelled): removes the entry.
//!      - [`ran`] / [`clear_device`]: removes the entry.
//!    - Why it cannot stay forever: every compile `Job` always runs `Job::finish` (including on
//!      cancellation or caught panic). `Job::finish` publishes `state.result = Some` before
//!      calling [`compiled`], whereas `wait_for_compute` calls [`mark`] before checking
//!      `job.result()`; the mutex Release/Acquire pair across `Job::state` and `STALE` guarantees
//!      at least one side observes the other on x86-64 and ARM64, so no entry can remain
//!      `Compiling` after its job ends.
//!
//! 3. **`Compiled` with `unknown == true`** (`phase = Phase::Compiled { expires }`, `unknown`):
//!    The compile succeeded after a left-out dispatch whose written addresses could not all be
//!    determined. Blocks every non-`Upload` `ExecuteIndirect` read until forgotten.
//!    - Entered by: [`compiled`]`(id, true)` from `Compiling`.
//!    - Moved on by:
//!      - [`ran`] (once a dispatch of this pipeline actually records on the host): removes it.
//!      - [`blocks`] (once `UNKNOWN_KEPT_PRESENTS` presents elapse from the first check in
//!        `Compiled`): removes it.
//!      - [`clear_device`] (device drop): removes it.
//!    - Why it cannot stay forever: bounded by `UNKNOWN_KEPT_PRESENTS` presents after compile.
//!
//! 4. **`Compiled` with `unknown == false`** (`phase = Phase::Compiled { expires: None }`):
//!    The compile succeeded after left-out dispatch(es) with known guest address ranges. Blocks
//!    only non-`Upload` `ExecuteIndirect` reads overlapping those ranges (or address `0`).
//!    - Entered by: [`compiled`]`(id, true)` from `Compiling`.
//!    - Moved on by:
//!      - [`ran`] (once a dispatch of this pipeline actually records on the host): removes it.
//!      - [`clear_device`] (when its owning device drops via `pipeline_wait::drain`): removes it.
//!    - Why it cannot stay forever: cleared when the pipeline runs again, and bounded by the
//!      device's lifetime (`DeviceState::drop` -> `drain` -> `clear_device`).
//!
//! # Memory ordering
//!
//! `ENTRIES` is updated with `Ordering::Release` strictly under the `STALE` mutex and read with
//! `Ordering::Acquire` on lock-free fast paths (`any`, `ran`, `compiled`, `clear_device`,
//! `WaitGuard::drop`). Observing `ENTRIES == 0` with `Acquire` happens-after the `Release` store
//! that emptied `STALE`, and any non-zero observation acquires the `STALE` mutex for the
//! authoritative map state.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use super::UNKNOWN_KEPT_PRESENTS;

/// Merged, disjoint `start -> end` ranges of guest addresses.
#[derive(Default)]
struct Ranges(BTreeMap<u64, u64>);

impl Ranges {
    fn overlaps(&self, address: u64, len: u64) -> bool {
        self.0
            .range(..address.saturating_add(len.max(1)))
            .next_back()
            .is_some_and(|(_, &e)| address < e)
    }

    fn add(&mut self, address: u64, len: u64) {
        let (mut start, mut end) = (address, address.saturating_add(len.max(1)));
        while let Some((&s, &e)) = self.0.range(..=end).next_back() {
            if e < start {
                break;
            }
            self.0.remove(&s);
            start = start.min(s);
            end = end.max(e);
        }
        self.0.insert(start, end);
    }
}

/// What a dispatch may write, as its bindings tell it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Writes {
    /// `(guest address, bytes)`.
    pub(crate) ranges: Vec<(u64, u64)>,
    /// It may write anywhere.
    pub(crate) unknown: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Waiting,
    Compiling,
    Compiled { expires: Option<u64> },
}

struct Entry {
    device: u64,
    ranges: Ranges,
    unknown: bool,
    phase: Phase,
    waiters: usize,
}

/// Keyed by the pipeline template's monotonic `u64` identity.
static STALE: Mutex<Option<HashMap<u64, Entry>>> = Mutex::new(None);
/// So that a run with nothing stale takes no lock.
static ENTRIES: AtomicUsize = AtomicUsize::new(0);

fn entries() -> MutexGuard<'static, Option<HashMap<u64, Entry>>> {
    STALE.lock().unwrap_or_else(|p| p.into_inner())
}

/// RAII guard for a `Waiting` mark held only while a thread blocks in `wait_for_compute`.
///
/// Dropping it decrements `waiters` and removes the entry if no dispatch was left out
/// (`Phase::Waiting` and `waiters == 0`).
pub(crate) struct WaitGuard {
    pipeline: u64,
}

impl Drop for WaitGuard {
    fn drop(&mut self) {
        if ENTRIES.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut all = entries();
        let Some(all) = all.as_mut() else {
            return;
        };
        let remove = match all.get_mut(&self.pipeline) {
            Some(entry) => {
                entry.waiters = entry.waiters.saturating_sub(1);
                entry.phase == Phase::Waiting && entry.waiters == 0
            }
            None => false,
        };
        if remove {
            all.remove(&self.pipeline);
            ENTRIES.store(all.len(), Ordering::Release);
        }
    }
}

/// Record that a thread is waiting for `pipeline` on `device` to finish compiling.
///
/// Returns `None` when `writes` is empty (taking no lock). Otherwise returns a [`WaitGuard`] that
/// cleans up a waiting-only entry when the wait finishes without leaving out work.
pub(crate) fn begin_wait(pipeline: u64, device: u64, writes: &Writes) -> Option<WaitGuard> {
    if writes.ranges.is_empty() && !writes.unknown {
        return None;
    }
    let mut all = entries();
    let all = all.get_or_insert_with(HashMap::new);
    let entry = all.entry(pipeline).or_insert_with(|| Entry {
        device,
        ranges: Ranges::default(),
        unknown: false,
        phase: Phase::Waiting,
        waiters: 0,
    });
    entry.device = device;
    entry.waiters += 1;
    entry.unknown |= writes.unknown;
    for &(address, len) in &writes.ranges {
        entry.ranges.add(address, len);
    }
    ENTRIES.store(all.len(), Ordering::Release);
    Some(WaitGuard { pipeline })
}

/// A dispatch of `pipeline` on `device` was left out while compiling.
pub(crate) fn mark(pipeline: u64, device: u64, writes: &Writes) {
    if writes.ranges.is_empty() && !writes.unknown {
        return;
    }
    let mut all = entries();
    let all = all.get_or_insert_with(HashMap::new);
    let entry = all.entry(pipeline).or_insert_with(|| Entry {
        device,
        ranges: Ranges::default(),
        unknown: false,
        phase: Phase::Compiling,
        waiters: 0,
    });
    entry.device = device;
    entry.unknown |= writes.unknown;
    entry.phase = Phase::Compiling;
    for &(address, len) in &writes.ranges {
        entry.ranges.add(address, len);
    }
    ENTRIES.store(all.len(), Ordering::Release);
}

fn forget(pipeline: u64) {
    let mut all = entries();
    if let Some(all) = all.as_mut() {
        all.remove(&pipeline);
        ENTRIES.store(all.len(), Ordering::Release);
    }
}

/// Forget every stale entry recorded for `device` (called when that device tears down).
pub(super) fn clear_device(device: u64) {
    if ENTRIES.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut all = entries();
    if let Some(all) = all.as_mut() {
        all.retain(|_, entry| entry.device != device);
        ENTRIES.store(all.len(), Ordering::Release);
    }
}

/// Clear all stale entries between tests holding `TEST_LOCK`.
#[cfg(test)]
pub(crate) fn clear_all() {
    let mut all = entries();
    if let Some(all) = all.as_mut() {
        all.clear();
    }
    ENTRIES.store(0, Ordering::Release);
}

/// A dispatch of `pipeline` has recorded on the host: its outputs are no longer stale.
pub(crate) fn ran(pipeline: u64) {
    if ENTRIES.load(Ordering::Acquire) != 0 {
        forget(pipeline);
    }
}

/// The compile ended. A pipeline that cannot be made is left out for good, as ever.
pub(crate) fn compiled(pipeline: u64, ok: bool) {
    if ENTRIES.load(Ordering::Acquire) == 0 {
        return;
    }
    if !ok {
        forget(pipeline);
    } else if let Some(entry) = entries().as_mut().and_then(|all| all.get_mut(&pipeline))
        && entry.phase == Phase::Compiling
    {
        entry.phase = Phase::Compiled { expires: None };
    }
}

/// Whether anything is stale.
pub(crate) fn any() -> bool {
    ENTRIES.load(Ordering::Acquire) != 0
}

/// Whether `len` bytes at a guest address may be stale. An unknown address is, while anything is.
pub(crate) fn blocks(address: u64, len: u64, presents: u64) -> bool {
    let mut all = entries();
    let Some(all) = all.as_mut() else {
        return false;
    };
    all.retain(|_, entry| match &mut entry.phase {
        Phase::Compiled { expires } if entry.unknown => {
            let until = *expires.get_or_insert(presents.saturating_add(UNKNOWN_KEPT_PRESENTS));
            presents < until
        }
        _ => true,
    });
    ENTRIES.store(all.len(), Ordering::Release);
    all.values()
        .any(|entry| entry.unknown || address == 0 || entry.ranges.overlaps(address, len))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_merge_and_tell_an_overlap_from_a_neighbour() {
        let mut ranges = Ranges::default();
        ranges.add(100, 100);
        ranges.add(300, 100);
        ranges.add(200, 50);
        assert_eq!(ranges.0.len(), 2);
        assert!(ranges.overlaps(249, 11) && !ranges.overlaps(250, 50));
        assert!(!ranges.overlaps(0, 100) && ranges.overlaps(0, 101));
        ranges.add(0, 1000);
        assert_eq!(ranges.0.len(), 1);
    }
}
