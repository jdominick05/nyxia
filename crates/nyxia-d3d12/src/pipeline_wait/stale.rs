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
//!    - Entered by: [`begin_wait_for_host`] (returns an RAII [`WaitGuard`]).
//!    - Moved on by:
//!      - `WaitGuard::drop` (on any exit or unwind of `wait_for_compute`): decrements
//!        `waiters`; when `waiters` reaches `0` while still `Waiting`, removes the entry.
//!      - [`mark_for_host`] (when a wait times out and leaves out the dispatch): promotes to
//!        `Compiling`.
//!      - [`compiled`]`(id, false)` (compile failed): removes the entry.
//!      - [`clear_device`] (device drop): removes the entry.
//!    - Why it cannot stay forever: every wait in `wait_for_compute` is bounded by `CEILING` or
//!      compile completion/cancellation, and `WaitGuard::drop` always runs when it exits.
//!
//! 2. **`Compiling`** (`phase = Phase::Compiling`):
//!    At least one dispatch was left out while the compile had not yet finished.
//!    - Entered by: [`mark_for_host`] (from Absent or `Waiting`, called under `Job::state`).
//!    - Moved on by:
//!      - [`compiled`]`(id, true)` (from `Job::finish` under `Job::state`): moves to
//!        `Compiled { expires: None }`.
//!      - [`compiled`]`(id, false)` (compile failed or cancelled): removes the entry.
//!      - [`ran`] / [`clear_device`] / [`clear_revoked_sessions`]: removes the entry.
//!    - Why it cannot stay forever: every compile `Job` always runs `Job::finish` (including on
//!      cancellation or caught panic). `Job::finish` and `Job::mark_left_out_stale` both hold the
//!      same `Job::state` mutex across writing/reading `state.result` and updating `STALE` (lock
//!      order `Recording` -> `Job::state` -> `STALE`, with `STALE` a strict leaf), so at least
//!      one side observes the other on x86-64 and ARM64 without cross-lock Store-Load reordering:
//!      no entry can remain `Compiling` after its job ends.
//!
//! 3. **`Compiled` with `unknown == true`** (`phase = Phase::Compiled { expires }`, `unknown`):
//!    The compile succeeded after a left-out dispatch whose written addresses could not all be
//!    determined. Blocks every non-`Upload` `ExecuteIndirect` read until forgotten.
//!    - Entered by: [`compiled`]`(id, true)` from `Compiling`, or [`mark_compiled_for_host`] when
//!      a left-out dispatch observes `state.result == Some(Ok(()))` under `Job::state`.
//!    - Moved on by:
//!      - [`ran`] (once a dispatch of this pipeline actually records on the host): removes it.
//!      - [`blocks`] (once `UNKNOWN_KEPT_PRESENTS` presents elapse from the first check in
//!        `Compiled`): removes it.
//!      - [`clear_device`] (device drop) / [`clear_revoked_sessions`] (session revoke): removes it.
//!    - Why it cannot stay forever: bounded by `UNKNOWN_KEPT_PRESENTS` presents after compile.
//!
//! 4. **`Compiled` with `unknown == false`** (`phase = Phase::Compiled { expires: None }`):
//!    The compile succeeded after left-out dispatch(es) with known guest address ranges. Blocks
//!    only non-`Upload` `ExecuteIndirect` reads overlapping those ranges (or address `0`).
//!    - Entered by: [`compiled`]`(id, true)` from `Compiling`, or [`mark_compiled_for_host`].
//!    - Moved on by:
//!      - [`ran`] (once a dispatch of this pipeline actually records on the host): removes it.
//!      - [`clear_device`] (when its owning device drops via `pipeline_wait::drain`) or
//!        [`clear_revoked_sessions`] (when its owning `SessionHostGpu` is revoked without
//!        destroying the device): removes it.
//!    - Why it cannot stay forever: cleared when the pipeline runs again, and bounded by the
//!      session or device lifetime.
//!
//! # Memory ordering
//!
//! `ENTRIES` is updated with `Ordering::Release` strictly under the `STALE` mutex and read with
//! `Ordering::Acquire` on lock-free fast paths (`any`, `ran`, `compiled`, `clear_device`,
//! `clear_revoked_sessions`, `forget`, `WaitGuard::drop`). Observing `ENTRIES == 0` with
//! `Acquire` happens-after the `Release` store that emptied `STALE`, and any non-zero observation
//! acquires the `STALE` mutex for the authoritative map state.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, Weak};

use gantry_host_api::{GpuError, HostGpu};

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
    /// Which entry of this pipeline it is: a failed compile's is removed, and a retry's follows.
    generation: u64,
    device: u64,
    /// Weak reference to the command list's backing host (when known), so revoking a
    /// `SessionHostGpu` without dropping its device removes its stale entries without retaining a
    /// strong reference to the host.
    host: Option<Weak<dyn HostGpu>>,
    ranges: Ranges,
    unknown: bool,
    phase: Phase,
    waiters: usize,
}

/// Keyed by the pipeline template's monotonic `u64` identity.
static STALE: Mutex<Option<HashMap<u64, Entry>>> = Mutex::new(None);
/// So that a run with nothing stale takes no lock.
static ENTRIES: AtomicUsize = AtomicUsize::new(0);
/// The next entry's [`Entry::generation`].
static GENERATION: AtomicU64 = AtomicU64::new(0);

fn entries() -> MutexGuard<'static, Option<HashMap<u64, Entry>>> {
    STALE.lock().unwrap_or_else(|p| p.into_inner())
}

#[cfg(test)]
thread_local! {
    static HANDOFF_HOOK: std::cell::RefCell<Option<Box<dyn FnMut()>>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(super) struct HandoffHookGuard;

#[cfg(test)]
impl Drop for HandoffHookGuard {
    fn drop(&mut self) {
        HANDOFF_HOOK.with(|slot| {
            *slot.borrow_mut() = None;
        });
    }
}

#[cfg(test)]
pub(super) fn install_handoff_hook(hook: impl FnMut() + 'static) -> HandoffHookGuard {
    HANDOFF_HOOK.with(|slot| {
        *slot.borrow_mut() = Some(Box::new(hook));
    });
    HandoffHookGuard
}

#[cfg(test)]
fn run_handoff_hook() {
    HANDOFF_HOOK.with(|slot| {
        if let Some(hook) = slot.borrow_mut().as_mut() {
            hook();
        }
    });
}

/// RAII guard for a `Waiting` mark held only while a thread blocks in `wait_for_compute`.
///
/// Dropping it decrements `waiters` and removes the entry if no dispatch was left out
/// (`Phase::Waiting` and `waiters == 0`). It leaves the entry of a retry alone.
pub(crate) struct WaitGuard {
    pipeline: u64,
    generation: u64,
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
            Some(entry) if entry.generation == self.generation => {
                entry.waiters = entry.waiters.saturating_sub(1);
                entry.phase == Phase::Waiting && entry.waiters == 0
            }
            _ => false,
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
pub(super) fn begin_wait_for_host(
    pipeline: u64,
    device: u64,
    host: Option<Weak<dyn HostGpu>>,
    writes: &Writes,
) -> Option<WaitGuard> {
    if writes.ranges.is_empty() && !writes.unknown {
        return None;
    }
    let mut all = entries();
    let all = all.get_or_insert_with(HashMap::new);
    let entry = all.entry(pipeline).or_insert_with(|| Entry {
        generation: GENERATION.fetch_add(1, Ordering::Relaxed),
        device,
        host: None,
        ranges: Ranges::default(),
        unknown: false,
        phase: Phase::Waiting,
        waiters: 0,
    });
    entry.device = device;
    if let Some(host) = host {
        entry.host = Some(host);
    }
    entry.waiters += 1;
    let generation = entry.generation;
    entry.unknown |= writes.unknown;
    for &(address, len) in &writes.ranges {
        entry.ranges.add(address, len);
    }
    ENTRIES.store(all.len(), Ordering::Release);
    Some(WaitGuard {
        pipeline,
        generation,
    })
}

#[cfg(test)]
pub(super) fn begin_wait(pipeline: u64, device: u64, writes: &Writes) -> Option<WaitGuard> {
    begin_wait_for_host(pipeline, device, None, writes)
}

fn mark_with_phase(
    pipeline: u64,
    device: u64,
    host: Option<Weak<dyn HostGpu>>,
    writes: &Writes,
    phase: Phase,
) {
    if writes.ranges.is_empty() && !writes.unknown {
        return;
    }
    #[cfg(test)]
    run_handoff_hook();
    let mut all = entries();
    let all = all.get_or_insert_with(HashMap::new);
    let entry = all.entry(pipeline).or_insert_with(|| Entry {
        generation: GENERATION.fetch_add(1, Ordering::Relaxed),
        device,
        host: None,
        ranges: Ranges::default(),
        unknown: false,
        phase,
        waiters: 0,
    });
    entry.device = device;
    if let Some(host) = host {
        entry.host = Some(host);
    }
    entry.unknown |= writes.unknown;
    entry.phase = phase;
    for &(address, len) in &writes.ranges {
        entry.ranges.add(address, len);
    }
    ENTRIES.store(all.len(), Ordering::Release);
}

/// A dispatch of `pipeline` on `device` was left out while compiling.
pub(super) fn mark_for_host(
    pipeline: u64,
    device: u64,
    host: Option<Weak<dyn HostGpu>>,
    writes: &Writes,
) {
    mark_with_phase(pipeline, device, host, writes, Phase::Compiling);
}

/// A dispatch of `pipeline` on `device` was left out right after its compile succeeded: record
/// its skipped writes directly in `Phase::Compiled` so the entry is never stranded in
/// `Phase::Compiling` after `Job::finish` already ran.
pub(super) fn mark_compiled_for_host(
    pipeline: u64,
    device: u64,
    host: Option<Weak<dyn HostGpu>>,
    writes: &Writes,
) {
    mark_with_phase(
        pipeline,
        device,
        host,
        writes,
        Phase::Compiled { expires: None },
    );
}

#[cfg(test)]
pub(crate) fn mark(pipeline: u64, device: u64, writes: &Writes) {
    mark_for_host(pipeline, device, None, writes);
}

pub(crate) fn forget(pipeline: u64) {
    if ENTRIES.load(Ordering::Acquire) == 0 {
        return;
    }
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

/// Forget every stale entry whose backing host is a revoked `SessionHostGpu` or has already been
/// dropped, without waiting for running compiles.
///
/// Host probes and upgraded `Arc` drops run strictly outside `STALE` so `STALE` remains a leaf
/// lock.
pub(super) fn clear_revoked_sessions() {
    if ENTRIES.load(Ordering::Acquire) == 0 {
        return;
    }
    let candidates: Vec<(u64, Weak<dyn HostGpu>)> = {
        let all = entries();
        let Some(all) = all.as_ref() else {
            return;
        };
        all.iter()
            .filter_map(|(&pipeline, entry)| {
                entry
                    .host
                    .as_ref()
                    .map(|host| (pipeline, Weak::clone(host)))
            })
            .collect()
    };
    if candidates.is_empty() {
        return;
    }
    let mut to_remove = Vec::new();
    for (pipeline, weak) in candidates {
        let remove = match weak.upgrade() {
            None => true,
            Some(host) => {
                crate::session_host::refused_by_closed_session(&*host, &GpuError::DeviceLost)
            }
        };
        if remove {
            to_remove.push(pipeline);
        }
    }
    if to_remove.is_empty() {
        return;
    }
    let mut all = entries();
    if let Some(all) = all.as_mut() {
        for pipeline in to_remove {
            all.remove(&pipeline);
        }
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

#[cfg(test)]
pub(super) fn is_compiling(pipeline: u64) -> bool {
    entries()
        .as_ref()
        .and_then(|all| all.get(&pipeline))
        .is_some_and(|entry| entry.phase == Phase::Compiling)
}

/// A dispatch of `pipeline` has recorded on the host: its outputs are no longer stale.
pub(crate) fn ran(pipeline: u64) {
    forget(pipeline);
}

/// The compile ended. A pipeline that cannot be made is left out for good, as ever.
pub(super) fn compiled(pipeline: u64, ok: bool) {
    #[cfg(test)]
    run_handoff_hook();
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
