//! What the further windows cost and when one may go. The driver counts every import in full
//! against the host's heap, also over pages that are imported already. When the budget or the
//! number of imports is used up, further windows that no list holds and whose submissions are
//! done on the GPU are destroyed, the least recently submitted first.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex, RwLock};

use super::*;
use crate::cmdlist::CommandListState;
use crate::queue::ScratchBufferReaper;

/// Host imports, the reserved ones and the further ones together, from which on no further
/// window is made. Each is a device allocation; drivers must take 4096 of those, and the
/// host's own blocks and the driver's need the rest.
const MAX_IMPORTS: usize = 2048;

/// Bytes of further windows at most while the budget is not known.
const FURTHER_BYTES_UNKNOWN: u64 = 3 << 30;

/// MiB an address has behind it at least, as far as its guest allocation goes, unless
/// `NYXIA_WINDOW_REACH_MB` says otherwise. 0 turns the further windows off.
const DEFAULT_REACH_MB: u64 = 8;

static HOST_BUDGET: AtomicU64 = AtomicU64::new(0);

/// Counts the submissions that name a further window, for the order in which they are dropped.
static SUBMISSIONS: AtomicU64 = AtomicU64::new(0);

/// Bytes of host memory that imports may take, for importers made from now on. 0: not known.
pub fn set_host_import_budget(bytes: u64) {
    HOST_BUDGET.store(bytes, Relaxed);
}

/// The reach the switch asks for, in bytes.
fn reach_from(switch: Option<&str>) -> u64 {
    switch
        .and_then(|value| value.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_REACH_MB)
        .saturating_mul(1 << 20)
}

/// The reach an importer starts with. Tests of the crate turn it on where they mean to.
fn default_reach() -> u64 {
    let switch = std::env::var("NYXIA_WINDOW_REACH_MB").ok();
    if cfg!(test) && switch.is_none() {
        return 0;
    }
    reach_from(switch.as_deref())
}

/// One further window as the lists know it. Every list that bound it keeps a clone until its
/// `Reset`, and each submission of such a list is noted here.
#[derive(Default)]
pub(crate) struct WindowHold {
    /// The newest submission that named it, 0 before the first.
    used: AtomicU64,
    /// Per queue, the newest ticket of the submissions that named it and are not seen done.
    submitted: Mutex<Vec<(Arc<ScratchBufferReaper>, u64)>>,
}

impl std::fmt::Debug for WindowHold {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let used = self.used.load(Relaxed);
        f.debug_struct("WindowHold").field("used", &used).finish()
    }
}

impl WindowHold {
    #[cfg(test)]
    pub(crate) fn was_submitted(&self) -> bool {
        self.used.load(Relaxed) > 0
    }

    fn note_submission(&self, reaper: &Arc<ScratchBufferReaper>, ticket: u64) {
        self.used
            .store(SUBMISSIONS.fetch_add(1, Relaxed) + 1, Relaxed);
        let mut queues = self.submitted.lock().unwrap_or_else(|p| p.into_inner());
        match queues
            .iter_mut()
            .find(|(queue, _)| Arc::ptr_eq(queue, reaper))
        {
            Some((_, newest)) => *newest = (*newest).max(ticket),
            None => queues.push((Arc::clone(reaper), ticket)),
        }
    }

    /// Whether every submission that named it is done. A failed fence says no.
    fn done(&self) -> bool {
        let mut queues = self.submitted.lock().unwrap_or_else(|p| p.into_inner());
        queues.retain(|(queue, ticket)| queue.is_ticket_completed(*ticket) != Ok(true));
        queues.is_empty()
    }
}

/// A list's hold on a further window it bound.
pub(crate) type HeldWindow = Arc<WindowHold>;

/// Add `hold` to the windows a list holds, unless it is among them.
pub(super) fn keep(held: &mut Vec<HeldWindow>, hold: &HeldWindow) {
    if !held.iter().rev().any(|other| Arc::ptr_eq(other, hold)) {
        held.push(Arc::clone(hold));
    }
}

/// The importer's further windows.
pub(super) struct Further {
    /// Where root views find them. Nothing else looks here.
    pub(super) registry: BufferAddressRegistry,
    /// A lookup takes a hold under the read lock, a drop looks for holds under the write lock,
    /// so a window is not dropped under a lookup.
    named: RwLock<HashMap<BufferId, HeldWindow>>,
    pub(super) reach_bytes: AtomicU64,
    pub(super) import_cap: AtomicUsize,
    pub(super) host_budget: AtomicU64,
    /// Bytes of further windows at most while the budget is not known.
    unknown_cap: AtomicU64,
    /// Ranges the driver would not import a second time.
    pub(super) refused: Mutex<HashSet<(u64, u64)>>,
    /// Ranges that memory calls are taking away just now.
    unmapping: Mutex<Vec<(u64, u64)>>,
}

impl Default for Further {
    fn default() -> Self {
        Self {
            registry: BufferAddressRegistry::default(),
            named: RwLock::default(),
            reach_bytes: AtomicU64::new(default_reach()),
            import_cap: AtomicUsize::new(MAX_IMPORTS),
            host_budget: AtomicU64::new(HOST_BUDGET.load(Relaxed)),
            unknown_cap: AtomicU64::new(FURTHER_BYTES_UNKNOWN),
            refused: Mutex::default(),
            unmapping: Mutex::default(),
        }
    }
}

impl Further {
    /// The further window of `buffer` was made. It is not dropped while the hold is kept.
    pub(super) fn add(&self, buffer: BufferId) -> HeldWindow {
        let hold = HeldWindow::default();
        let mut named = self.named.write().unwrap_or_else(|p| p.into_inner());
        named.insert(buffer, Arc::clone(&hold));
        hold
    }

    /// Take the window of `buffer` out of sight. The caller destroys the buffer.
    pub(super) fn remove(&self, buffer: BufferId) {
        self.registry.remove_by_id(buffer);
        let mut named = self.named.write().unwrap_or_else(|p| p.into_inner());
        named.remove(&buffer);
    }
}

impl CommandListState {
    /// Whether the list bound a further window since its `Reset`.
    pub(crate) fn holds_further_windows(&self) -> bool {
        let rec = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        !rec.held_windows.is_empty()
    }

    /// The list is about to be submitted as `ticket` of `reaper`'s queue: the further windows it
    /// holds stay until that is done, also if the list is reset before then.
    pub(crate) fn note_windows_submitted(&self, reaper: &Arc<ScratchBufferReaper>, ticket: u64) {
        let rec = self.recording.lock().unwrap_or_else(|p| p.into_inner());
        for hold in &rec.held_windows {
            hold.note_submission(reaper, ticket);
        }
    }
}

/// Keeps further windows off the ranges a memory call takes away, until it is dropped.
pub(crate) struct Unmapping<'a> {
    further: &'a Further,
    ranges: Vec<(u64, u64)>,
}

impl Drop for Unmapping<'_> {
    fn drop(&mut self) {
        let mut all = self
            .further
            .unmapping
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        for range in &self.ranges {
            if let Some(index) = all.iter().position(|other| other == range) {
                all.swap_remove(index);
            }
        }
    }
}

impl UmaAutoImporter {
    /// Take `slab` out of the registry that lists it. The caller destroys the buffer.
    pub(super) fn unlist(&self, slab: &ImportedUmaSlab) {
        if slab.range_guard.is_further() {
            self.further.remove(slab.buf_id);
        } else {
            self.buffer_addrs.remove_by_id(slab.buf_id);
        }
    }

    /// The bytes an address has behind it at least, as far as its guest allocation goes.
    pub(crate) fn reach_bytes(&self) -> u64 {
        self.further.reach_bytes.load(Relaxed)
    }

    /// Make no further window over `ranges`, half-open, while the result lives.
    pub(crate) fn hold_off_further(&self, ranges: Vec<(u64, u64)>) -> Unmapping<'_> {
        let mut all = self
            .further
            .unmapping
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        all.extend_from_slice(&ranges);
        drop(all);
        Unmapping {
            further: &self.further,
            ranges,
        }
    }

    pub(super) fn is_unmapping(&self, start: u64, end: u64) -> bool {
        let all = self
            .further
            .unmapping
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        all.iter().any(|&(from, to)| start < to && from < end)
    }

    /// Bytes by which an import of `bytes` would go past the host's budget, or `None` when the
    /// budget is not known. The one place to ask for the budget.
    fn past_budget(&self, bytes: u64) -> Option<u64> {
        match self.further.host_budget.load(Relaxed) {
            0 => None,
            budget => Some(
                self.active_host_imports
                    .imported_bytes()
                    .saturating_add(bytes)
                    .saturating_sub(budget),
            ),
        }
    }

    /// The further window with `wanted` bytes behind `va`, which is added to `held`.
    pub(super) fn find_further(
        &self,
        va: u64,
        wanted: u64,
        held: &mut Vec<HeldWindow>,
    ) -> Option<(BufferId, u64, u64, BackingProvenance)> {
        let named = self.further.named.read().unwrap_or_else(|p| p.into_inner());
        let found = self
            .further
            .registry
            .resolve_host_address_covering_raw_with_full_provenance(&*self.host, va, wanted)?;
        keep(held, named.get(&found.0)?);
        Some(found)
    }

    /// Bytes that have to go before a further window of `bytes` may be made.
    fn too_much(&self, bytes: u64) -> u64 {
        self.past_budget(bytes).unwrap_or_else(|| {
            let (_, further) = self.active_host_imports.further();
            further
                .saturating_add(bytes)
                .saturating_sub(self.further.unknown_cap.load(Relaxed))
        })
    }

    /// Make room for a further window of `bytes`, by dropping others where that is needed.
    /// Nothing is dropped unless that makes enough room.
    pub(super) fn make_room(&self, state: &mut UmaImporterState, bytes: u64) -> bool {
        let reserved = self.active_host_imports.live();
        let (count, _) = self.active_host_imports.further();
        let cap = self.further.import_cap.load(Relaxed);
        // The reserved imports alone fill the count: dropping further ones cannot help.
        if reserved >= cap {
            return false;
        }
        let over = (reserved + count + 1).saturating_sub(cap);
        let short = self.too_much(bytes);
        if over == 0 && short == 0 {
            return true;
        }
        if !self.drop_unused(&mut state.slabs, over, short, true) {
            return false;
        }
        // A range that was refused for want of memory may be taken now.
        let mut refused = self
            .further
            .refused
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        refused.clear();
        true
    }

    /// Before a window of `bytes` that a view needs now: further windows give way to it, as far
    /// as there are any to drop. It is made either way.
    pub(super) fn give_way_to(&self, slabs: &mut Vec<ImportedUmaSlab>, bytes: u64) {
        // The new window's reservation is among the live ones already.
        let reserved = self.active_host_imports.live();
        let (count, _) = self.active_host_imports.further();
        let cap = self.further.import_cap.load(Relaxed);
        let over = (reserved + count).saturating_sub(cap);
        let short = self.too_much(bytes);
        if over > 0 || short > 0 {
            self.drop_unused(slabs, over, short, false);
        }
    }

    /// Further windows that a list holds, and those that only wait for the GPU.
    pub(super) fn further_held_and_pending(&self) -> (usize, usize) {
        let named = self.further.named.read().unwrap_or_else(|p| p.into_inner());
        let held = named.values().filter(|hold| Arc::strong_count(hold) > 1);
        let pending = named
            .values()
            .filter(|hold| Arc::strong_count(hold) == 1 && !hold.done());
        (held.count(), pending.count())
    }

    /// Destroy further windows that no list holds and whose submissions are done, the least
    /// recently submitted first, until `count` of them and `bytes` are gone. With
    /// `all_or_nothing`, none goes unless both can be met. Says whether they were.
    fn drop_unused(
        &self,
        slabs: &mut Vec<ImportedUmaSlab>,
        count: usize,
        bytes: u64,
        all_or_nothing: bool,
    ) -> bool {
        if self
            .device_timeline
            .as_ref()
            .is_some_and(|timeline| timeline.any_queue_failed())
        {
            return false;
        }
        let mut named = self
            .further
            .named
            .write()
            .unwrap_or_else(|p| p.into_inner());
        let mut unused: Vec<(u64, BufferId, u64)> = slabs
            .iter()
            .filter(|slab| slab.range_guard.is_further())
            .filter_map(|slab| {
                let hold = named.get(&slab.buf_id)?;
                (Arc::strong_count(hold) == 1 && hold.done()).then(|| {
                    let used = hold.used.load(Relaxed);
                    (used, slab.buf_id, slab.size)
                })
            })
            .collect();
        let total: u64 = unused.iter().map(|&(_, _, size)| size).sum();
        if all_or_nothing && (unused.len() < count || total < bytes) {
            return false;
        }
        unused.sort_unstable_by_key(|&(used, _, _)| used);
        let (mut gone, mut freed) = (0, 0);
        let mut dropped = HashSet::new();
        for (_, buffer, size) in unused {
            if gone >= count && freed >= bytes {
                break;
            }
            named.remove(&buffer);
            self.further.registry.remove_by_id(buffer);
            dropped.insert(buffer);
            gone += 1;
            freed += size;
        }
        drop(named);
        let (out, kept): (Vec<_>, Vec<_>) = std::mem::take(slabs)
            .into_iter()
            .partition(|slab| dropped.contains(&slab.buf_id));
        *slabs = kept;
        for slab in out {
            self.host.destroy_buffer(slab.buf_id);
            drop(slab.pin);
            drop(slab.range_guard);
            crate::short_views::forget_window(slab.buf_id);
        }
        gone >= count && freed >= bytes
    }
}

#[cfg(test)]
impl UmaAutoImporter {
    pub(crate) fn set_reach_for_test(&self, bytes: u64) {
        self.further.reach_bytes.store(bytes, Relaxed);
    }

    pub(crate) fn set_import_cap_for_test(&self, imports: usize) {
        self.further.import_cap.store(imports, Relaxed);
    }

    pub(crate) fn set_host_budget_for_test(&self, bytes: u64) {
        self.further.host_budget.store(bytes, Relaxed);
    }

    pub(crate) fn set_unknown_cap_for_test(&self, bytes: u64) {
        self.further.unknown_cap.store(bytes, Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_reach_switch_is_in_mib_and_0_turns_the_windows_off() {
        assert_eq!(reach_from(None), DEFAULT_REACH_MB << 20);
        assert_eq!(reach_from(Some("0")), 0);
        assert_eq!(reach_from(Some(" 4 ")), 4 << 20);
        assert_eq!(reach_from(Some("x")), DEFAULT_REACH_MB << 20);
    }
}
