//! Reading only the written pages of a placed shader-visible heap, or, to earn that trust,
//! reading all of it and counting what the written pages would have missed.
//!
//! Off unless [`WriteTrackingMode::ENV`] asks for it. Where the heap's writes cannot be noted,
//! every sync reads the whole heap as before. Where noting them costs more than that
//! ([`Budget`]), the heap is read whole for a while with its pages left writable.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use gantry_host_api::HostGpu;
use nyxia_os::write_track::{Cover, TrackedWrites, WriteTracker};

use super::encoding::DESCRIPTOR_HANDLE_INCREMENT;
use super::registry::{DescriptorRegistry, HeapVisit};
use super::storage::{HeapCpuBacking, HeapEntry};
use super::track_budget::{Budget, WARMUP_FULL_READS};

/// What is done with the written pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WriteTrackingMode {
    /// Read the whole heap as without tracking, and count the changed slots that the written
    /// pages did not hold.
    Check,
    /// Read only the written pages.
    On,
}

impl WriteTrackingMode {
    /// `check` or `on`; anything else leaves tracking off.
    pub const ENV: &str = nyxia_os::write_track::ENV;

    pub(crate) fn from_env() -> Option<Self> {
        match std::env::var(Self::ENV).ok()?.as_str() {
            "check" => Some(Self::Check),
            "on" => Some(Self::On),
            _ => None,
        }
    }
}

/// Syncs a heap waits before it is offered to the tracker again after a refusal or a loss.
const RETRY_AFTER: u32 = 256;
/// Stale runs kept before the whole heap is read instead.
const MAX_STALE_RUNS: usize = 4096;
/// Unwatched runs named in one line.
const MAX_COVER_RUNS: usize = 16;

pub(super) struct Tracking {
    tracker: Arc<dyn WriteTracker>,
    mode: WriteTrackingMode,
    /// Full reads timed before a heap is tracked in `On`.
    warmup: AtomicUsize,
    stats: Stats,
}

#[derive(Default)]
struct Stats {
    syncs: AtomicU64,
    started: AtomicU64,
    refused: AtomicU64,
    lost: AtomicU64,
    written_slots: AtomicU64,
    differing_slots: AtomicU64,
    missed_slots: AtomicU64,
    misses_reported: AtomicU64,
    written_pages: AtomicU64,
    changed_pages: AtomicU64,
    gave_up: AtomicU64,
}

/// What a heap keeps for this.
#[derive(Default)]
pub(crate) struct HeapTracking {
    /// Held across a whole sync, so that what one submission takes is synced before another
    /// submission finds nothing left to take.
    state: Mutex<State>,
    /// Slots whose synced word no longer stands for what their memory holds, which no write
    /// shows. Noted only while the heap is tracked.
    stale: Mutex<Vec<Range<u32>>>,
    tracked: AtomicBool,
    /// The frame whose changed pages are being collected, and those already counted in it.
    changed: Mutex<(u64, Vec<u64>)>,
}

#[derive(Default)]
struct State {
    writes: Option<Box<dyn TrackedWrites>>,
    wait: u32,
    /// Unwatched pages when their causes were last printed.
    described: Option<usize>,
    budget: Budget,
    /// Last `Taken::placed_buffer_only` byte ranges observed from `writes`.
    last_placed_buffer_bytes: Vec<Range<usize>>,
    /// Whole-page slot runs inside `last_placed_buffer_bytes` verified to have `last_synced == 0`
    /// on every slot and no pending stale overlap.
    empty_placed_buffer_runs: Vec<Range<u32>>,
    /// Number of full 4 KiB pages covered by `empty_placed_buffer_runs`.
    empty_placed_buffer_pages: usize,
}

impl State {
    fn clear_placed_buffer_cache(&mut self) {
        self.last_placed_buffer_bytes.clear();
        self.empty_placed_buffer_runs.clear();
        self.empty_placed_buffer_pages = 0;
    }

    /// Print what keeps pages of the heap unwatched, at the start and where their number changes.
    fn describe_cover(&mut self, slots: u32) {
        let Some(writes) = &self.writes else {
            return;
        };
        let (_, unwatched) = writes.unwatched_pages();
        if self.described != Some(unwatched) {
            self.described = Some(unwatched);
            let watched = writes.pages().saturating_sub(unwatched);
            eprintln!("{}", cover_line(slots, watched, unwatched, &writes.cover()));
        }
    }
}

fn cover_line(slots: u32, watched: usize, unwatched: usize, cover: &[Cover]) -> String {
    let mut line = format!(
        "[nyxia-d3d12] descriptor write tracking heap_slots={slots} watched_pages={watched} \
         unwatched_pages={unwatched}"
    );
    for (index, run) in cover.iter().take(MAX_COVER_RUNS).enumerate() {
        line.push_str(if index == 0 { ": " } else { ", " });
        line.push_str(&run.to_string());
    }
    if let Some(more) = cover
        .len()
        .checked_sub(MAX_COVER_RUNS)
        .filter(|&more| more > 0)
    {
        line.push_str(&format!(", {more} more runs"));
    }
    line
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|p| p.into_inner())
}

impl HeapTracking {
    /// The next sync must judge these slots again although their memory was not written.
    pub(super) fn note_stale(&self, slots: Range<u32>) {
        if !self.tracked.load(Ordering::SeqCst) || slots.is_empty() {
            return;
        }
        let mut stale = lock(&self.stale);
        if let Some(last) = stale.last_mut()
            && slots.start >= last.start
            && slots.start <= last.end
        {
            last.end = last.end.max(slots.end);
        } else if stale.len() >= MAX_STALE_RUNS {
            stale.clear();
            stale.push(0..u32::MAX);
        } else {
            stale.push(slots);
        }
    }
}

/// What a submission learns of a heap synced here: whether it is covered, and the slots
/// another sync disturbed.
fn visit(up_to_date: bool, left: Vec<u32>) -> HeapVisit {
    HeapVisit {
        covered: up_to_date,
        left: left.into_iter().map(|slot| (slot, 1)).collect(),
    }
}

/// The pages a placed heap's changed slots lie in, counted from its first page: how many this
/// sync changed, and how many of those no sync of this frame had yet.
pub(super) fn changed_pages(
    entry: &HeapEntry,
    address: usize,
    slots: impl Iterator<Item = u32>,
    frame: u64,
) -> (u64, u64) {
    const PAGE: usize = 4096;
    let mut pages: Vec<usize> = slots
        .map(|slot| (address + slot as usize * DESCRIPTOR_HANDLE_INCREMENT) / PAGE - address / PAGE)
        .collect();
    pages.sort_unstable();
    pages.dedup();
    let Some(&last) = pages.last() else {
        return (0, 0);
    };
    let mut seen = lock(&entry.tracking.changed);
    if seen.0 != frame {
        seen.0 = frame;
        seen.1.clear();
    }
    if seen.1.len() <= last / 64 {
        seen.1.resize(last / 64 + 1, 0);
    }
    let mut first_in_frame = 0;
    for &page in &pages {
        let (word, bit) = (&mut seen.1[page / 64], 1 << (page % 64));
        first_in_frame += u64::from(*word & bit == 0);
        *word |= bit;
    }
    (pages.len() as u64, first_in_frame)
}

/// The slots that byte ranges of a heap touch.
fn slots_of(bytes: &[Range<usize>]) -> impl Iterator<Item = Range<u32>> + '_ {
    bytes.iter().map(|range| {
        let first = range.start / DESCRIPTOR_HANDLE_INCREMENT;
        let end = range.end.div_ceil(DESCRIPTOR_HANDLE_INCREMENT);
        first as u32..end as u32
    })
}

/// The slots that lie completely inside byte ranges of a heap (rounding inward so an unaligned
/// range never excludes a partially overlapping slot).
fn full_slots_of(bytes: &[Range<usize>]) -> impl Iterator<Item = Range<u32>> + '_ {
    bytes.iter().filter_map(|range| {
        let first = range.start.div_ceil(DESCRIPTOR_HANDLE_INCREMENT);
        let end = range.end / DESCRIPTOR_HANDLE_INCREMENT;
        (first < end).then_some(first as u32..end as u32)
    })
}

const SLOTS_PER_PAGE: u32 = (4096 / DESCRIPTOR_HANDLE_INCREMENT) as u32;

/// Remove every slot covered by `remove` from `runs`. Both inputs must be sorted and disjoint.
fn subtract_runs(runs: Vec<Range<u32>>, remove: &[Range<u32>]) -> Vec<Range<u32>> {
    if remove.is_empty() || runs.is_empty() {
        return runs;
    }
    let mut out = Vec::with_capacity(runs.len());
    let mut rem_idx = 0;
    for mut run in runs {
        while rem_idx < remove.len() && remove[rem_idx].end <= run.start {
            rem_idx += 1;
        }
        let mut idx = rem_idx;
        while idx < remove.len() && remove[idx].start < run.end {
            let cut = &remove[idx];
            if cut.start > run.start {
                out.push(run.start..cut.start);
            }
            if cut.end >= run.end {
                run.start = run.end;
                break;
            }
            run.start = cut.end;
            idx += 1;
        }
        if !run.is_empty() {
            out.push(run);
        }
    }
    out
}

/// Whether `target` overlaps any sorted, disjoint run in `runs`.
fn runs_overlap(runs: &[Range<u32>], target: &Range<u32>) -> bool {
    if target.is_empty() {
        return false;
    }
    let idx = runs.partition_point(|run| run.end <= target.start);
    idx < runs.len() && runs[idx].start < target.end
}

fn count_full_pages(runs: &[Range<u32>]) -> usize {
    runs.iter()
        .map(|run| (run.end - run.start) as usize / SLOTS_PER_PAGE as usize)
        .sum()
}

/// Filter `placed_buffer_bytes` (whole-page byte ranges from `Taken::placed_buffer_only`) down
/// to the 4 KiB chunks where every slot has `last_synced == 0`.
/// Returns `(slot_runs, full_skipped_pages)`.
fn filter_empty_placed_buffer_runs(
    entry: &HeapEntry,
    placed_buffer_bytes: &[Range<usize>],
    count: u32,
) -> (Vec<Range<u32>>, usize) {
    if placed_buffer_bytes.is_empty() || entry.last_synced.is_empty() {
        return (Vec::new(), 0);
    }
    let last_synced = entry.last_synced.as_slice();
    let max_slots = count.min(last_synced.len() as u32);
    let mut found: Vec<Range<u32>> = Vec::new();
    for slot_run in full_slots_of(placed_buffer_bytes) {
        let start = slot_run.start.min(max_slots);
        let end = slot_run.end.min(max_slots);
        let mut at = start;
        while at < end {
            let chunk_end = (at + SLOTS_PER_PAGE).min(end);
            let all_zero = last_synced[at as usize..chunk_end as usize]
                .iter()
                .all(|word| super::synced_words::load(word) == 0);
            if all_zero {
                match found.last_mut() {
                    Some(last) if last.end == at => last.end = chunk_end,
                    _ => found.push(at..chunk_end),
                }
            }
            at = chunk_end;
        }
    }
    let skipped_pages = count_full_pages(&found);
    (found, skipped_pages)
}

/// Sorted runs without overlap, below `count`.
fn merged(mut runs: Vec<Range<u32>>, count: u32) -> Vec<Range<u32>> {
    runs.sort_unstable_by_key(|run| run.start);
    let mut found: Vec<Range<u32>> = Vec::with_capacity(runs.len());
    for run in runs {
        let run = run.start.min(count)..run.end.min(count);
        if run.is_empty() {
            continue;
        }
        match found.last_mut() {
            Some(last) if run.start <= last.end => last.end = last.end.max(run.end),
            _ => found.push(run),
        }
    }
    found
}

fn covers(runs: &[Range<u32>], slot: u32) -> bool {
    let after = runs.partition_point(|run| run.start <= slot);
    after > 0 && slot < runs[after - 1].end
}

impl DescriptorRegistry {
    /// Sync placed shader-visible heaps by their written pages, as `mode` says. Set once.
    pub(crate) fn set_write_tracking(
        &self,
        tracker: Arc<dyn WriteTracker>,
        mode: WriteTrackingMode,
    ) {
        let _ = self.write_tracking.set(Tracking {
            tracker,
            mode,
            warmup: AtomicUsize::new(WARMUP_FULL_READS),
            stats: Stats::default(),
        });
    }

    /// Note how long a full scan-only read of a heap takes (excluding resolve, commit, and host
    /// writes), as a sync without tracking would do it.
    fn read_whole(&self, host: &dyn HostGpu, entry: &HeapEntry, budget: &mut Budget) -> HeapVisit {
        let count = entry.desc.num_descriptors;
        let mut left = Vec::new();
        let mut scan_took = Duration::ZERO;
        let all = self.sync_heap_range_observed(
            host,
            entry,
            0,
            count,
            "heap_scan",
            &mut left,
            None,
            Some(&mut scan_took),
        );
        budget.full_read(scan_took);
        visit(all, left)
    }

    /// Sync a whole placed heap with the help of write tracking. `None` when it takes no part,
    /// and the caller does with it what it would do without.
    pub(super) fn sync_written(
        &self,
        host: &dyn HostGpu,
        entry: &HeapEntry,
        whole: bool,
    ) -> Option<HeapVisit> {
        let tracking = self.write_tracking.get()?;
        let HeapCpuBacking::Placed(backing) = &entry.cpu_backing else {
            return None;
        };
        let count = entry.desc.num_descriptors;
        let mut state = lock(&entry.tracking.state);
        if state.writes.is_none() {
            // Tracking begins with a read of the whole heap, so only where one is due.
            if !whole {
                return None;
            }
            let warming = tracking.mode == WriteTrackingMode::On
                && state.budget.full_reads() < tracking.warmup.load(Ordering::Relaxed);
            if state.wait > 0 || warming {
                state.wait = state.wait.saturating_sub(1);
                return Some(self.read_whole(host, entry, &mut state.budget));
            }
            entry.tracking.tracked.store(true, Ordering::SeqCst);
            lock(&entry.tracking.stale).clear();
            state.writes = tracking.tracker.track(backing.address, backing.byte_len);
            state.clear_placed_buffer_cache();
            if state.writes.is_none() {
                entry.tracking.tracked.store(false, Ordering::SeqCst);
                state.wait = RETRY_AFTER;
                tracking.stats.refused.fetch_add(1, Ordering::Relaxed);
                tracking.report(None);
                return Some(self.read_whole(host, entry, &mut state.budget));
            }
            tracking.stats.started.fetch_add(1, Ordering::Relaxed);
            // Noting began before this read, so a write made during it is reported later.
            let mut left = Vec::new();
            let all = self.sync_heap_range_observed(
                host,
                entry,
                0,
                count,
                "heap_scan",
                &mut left,
                None,
                None,
            );
            if !all {
                entry.tracking.note_stale(0..count);
            }
            state.described = None;
            state.describe_cover(count);
            return Some(visit(all, left));
        }

        let take_began = Instant::now();
        let Some(taken) = state.writes.as_ref()?.take() else {
            state.writes = None;
            state.clear_placed_buffer_cache();
            state.wait = RETRY_AFTER;
            entry.tracking.tracked.store(false, Ordering::SeqCst);
            tracking.stats.lost.fetch_add(1, Ordering::Relaxed);
            tracking.report(None);
            return whole.then(|| self.read_whole(host, entry, &mut state.budget));
        };
        let stale = std::mem::take(&mut *lock(&entry.tracking.stale));
        let mut skipped_placed_buffer_pages = 0usize;
        let written: Vec<Range<u32>> = if tracking.mode == WriteTrackingMode::On {
            if taken.placed_buffer_only != state.last_placed_buffer_bytes {
                let (runs, pages) =
                    filter_empty_placed_buffer_runs(entry, &taken.placed_buffer_only, count);
                state.empty_placed_buffer_runs = runs;
                state.empty_placed_buffer_pages = pages;
                state.last_placed_buffer_bytes = taken.placed_buffer_only.clone();
            }
            if !state.empty_placed_buffer_runs.is_empty() && !stale.is_empty() {
                let stale_pages: Vec<Range<u32>> = stale
                    .iter()
                    .filter(|s| runs_overlap(&state.empty_placed_buffer_runs, s))
                    .map(|s| {
                        let start = s.start / SLOTS_PER_PAGE * SLOTS_PER_PAGE;
                        let end = s
                            .end
                            .div_ceil(SLOTS_PER_PAGE)
                            .saturating_mul(SLOTS_PER_PAGE)
                            .min(count);
                        start..end
                    })
                    .collect();
                if !stale_pages.is_empty() {
                    let stale_pages = merged(stale_pages, count);
                    state.empty_placed_buffer_runs = subtract_runs(
                        std::mem::take(&mut state.empty_placed_buffer_runs),
                        &stale_pages,
                    );
                    state.empty_placed_buffer_pages =
                        count_full_pages(&state.empty_placed_buffer_runs);
                    if state.empty_placed_buffer_runs.is_empty() {
                        state.last_placed_buffer_bytes.clear();
                    }
                }
            }
            skipped_placed_buffer_pages = state.empty_placed_buffer_pages;
            let dirty = subtract_runs(
                merged(slots_of(&taken.ranges).collect(), count),
                &state.empty_placed_buffer_runs,
            );
            merged(dirty.into_iter().chain(stale).collect(), count)
        } else {
            merged(slots_of(&taken.ranges).chain(stale).collect(), count)
        };
        let take_took = take_began.elapsed();
        tracking.stats.written_slots.fetch_add(
            written
                .iter()
                .map(|run| u64::from(run.end - run.start))
                .sum(),
            Ordering::Relaxed,
        );
        tracking
            .stats
            .written_pages
            .fetch_add(taken.written_pages as u64, Ordering::Relaxed);
        crate::frame_cost::add_descriptor_written_pages(taken.written_pages as u64);

        let mut left = Vec::new();
        let mut scan_took = Duration::ZERO;
        let writes = state.writes.as_ref()?;
        let up_to_date = match tracking.mode {
            WriteTrackingMode::On => {
                let all = self.sync_heap_runs(
                    host,
                    entry,
                    &written,
                    "dirty_page",
                    &mut left,
                    None,
                    Some(&mut scan_took),
                );
                if !all {
                    for run in &written {
                        entry.tracking.note_stale(run.clone());
                    }
                }
                all
            }
            WriteTrackingMode::Check => {
                let mut differing = Vec::new();
                let all = self.sync_heap_range_observed(
                    host,
                    entry,
                    0,
                    count,
                    "heap_scan",
                    &mut left,
                    Some(&mut differing),
                    None,
                );
                // What was written while the heap was read is noted by now: a write raises its
                // fault before it lands.
                if let Some(since) = writes.peek() {
                    let marked = lock(&entry.tracking.stale).clone();
                    let covered = written.into_iter().chain(marked).chain(slots_of(&since));
                    tracking.compare(&differing, &merged(covered.collect(), count));
                }
                if !all {
                    entry.tracking.note_stale(0..count);
                }
                all
            }
        };
        let tracked_took = take_took.saturating_add(scan_took);
        let (_, unwatched) = writes.unwatched_pages();
        let total_pages = writes.pages();
        let watched_pages = total_pages.saturating_sub(unwatched);
        let effective_total_pages = total_pages.saturating_sub(skipped_placed_buffer_pages);
        tracking.report(Some(&**writes));
        state.describe_cover(count);
        if tracking.mode == WriteTrackingMode::On
            && let Some(wait) = state.budget.tracked_with_coverage(
                tracked_took,
                taken.written_pages,
                watched_pages,
                effective_total_pages,
            )
        {
            // Dropping the tracked range gives every page its protection back.
            state.writes = None;
            state.clear_placed_buffer_cache();
            state.wait = wait;
            entry.tracking.tracked.store(false, Ordering::SeqCst);
            tracking.stats.gave_up.fetch_add(1, Ordering::Relaxed);
        }
        Some(visit(up_to_date, left))
    }

    /// How often tracking was started and given up, and the pages the takes found written.
    #[cfg(test)]
    pub(super) fn write_tracking_totals(&self) -> (u64, u64, u64) {
        self.write_tracking.get().map_or((0, 0, 0), |t| {
            let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
            (
                load(&t.stats.started),
                load(&t.stats.gave_up),
                load(&t.stats.written_pages),
            )
        })
    }

    #[cfg(test)]
    pub(super) fn set_write_tracking_warmup(&self, full_reads: usize) {
        if let Some(tracking) = self.write_tracking.get() {
            tracking.warmup.store(full_reads, Ordering::Relaxed);
        }
    }

    /// Slots the written pages missed since tracking began, in check mode.
    #[cfg(test)]
    pub(crate) fn write_tracking_misses(&self) -> u64 {
        self.write_tracking
            .get()
            .map_or(0, |t| t.stats.missed_slots.load(Ordering::Relaxed))
    }
}

impl DescriptorRegistry {
    /// Add to the totals of the tracking report.
    pub(super) fn note_changed_pages(&self, pages: u64) {
        if let Some(tracking) = self.write_tracking.get() {
            tracking
                .stats
                .changed_pages
                .fetch_add(pages, Ordering::Relaxed);
        }
    }

    pub(crate) fn tracks_writes(&self) -> bool {
        self.write_tracking.get().is_some()
    }

    /// Return `true` when `On`-mode write tracking covers `[start_slot, start_slot + count)` on
    /// `entry` and reports it clean (no unconsumed write, hot/excluded/held page, or pending stale
    /// mark). Non-blocking: returns `false` whenever tracking state is contended.
    pub(super) fn is_range_clean_tracked(
        &self,
        entry: &HeapEntry,
        start_slot: u32,
        count: u32,
    ) -> bool {
        if count == 0 {
            return true;
        }
        let Some(tracking) = self.write_tracking.get() else {
            return false;
        };
        if tracking.mode != WriteTrackingMode::On || !entry.tracking.tracked.load(Ordering::Acquire)
        {
            return false;
        }
        let Some(end_slot) = start_slot.checked_add(count) else {
            return false;
        };
        let (Some(byte_start), Some(byte_len)) = (
            (start_slot as usize).checked_mul(DESCRIPTOR_HANDLE_INCREMENT),
            (count as usize).checked_mul(DESCRIPTOR_HANDLE_INCREMENT),
        ) else {
            return false;
        };
        let Ok(state) = entry.tracking.state.try_lock() else {
            return false;
        };
        let Some(writes) = state.writes.as_ref() else {
            return false;
        };
        let Ok(stale) = entry.tracking.stale.try_lock() else {
            return false;
        };
        if stale
            .iter()
            .any(|run| run.start < end_slot && start_slot < run.end)
        {
            return false;
        }
        writes.is_range_clean(byte_start, byte_len)
    }
}

impl Tracking {
    fn compare(&self, differing: &[u32], covered: &[Range<u32>]) {
        self.stats
            .differing_slots
            .fetch_add(differing.len() as u64, Ordering::Relaxed);
        let mut missed = differing.iter().filter(|&&slot| !covers(covered, slot));
        let Some(&first) = missed.next() else {
            return;
        };
        let count = 1 + missed.count() as u64;
        self.stats.missed_slots.fetch_add(count, Ordering::Relaxed);
        if self.stats.misses_reported.fetch_add(1, Ordering::Relaxed) < 16 {
            eprintln!("[nyxia-d3d12] descriptor write tracking missed slots={count} first={first}");
        }
    }

    /// The running totals, often enough that a launch that is stopped has printed them.
    fn report(&self, writes: Option<&dyn TrackedWrites>) {
        let stats = &self.stats;
        let syncs = stats.syncs.fetch_add(1, Ordering::Relaxed) + 1;
        if !syncs.is_power_of_two() && syncs % 1024 != 0 {
            return;
        }
        let (hot, unwatched) = writes.map_or((0, 0), TrackedWrites::unwatched_pages);
        let watched = writes.map_or(0, |writes| writes.pages().saturating_sub(unwatched));
        let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
        eprintln!(
            "[nyxia-d3d12] descriptor write tracking mode={:?} syncs={syncs} written_slots={} \
             differing_slots={} missed_slots={} faults={} written_pages={} changed_pages={} \
             hot_pages={hot} watched_pages={watched} unwatched_pages={unwatched} started={} \
             refused={} lost={} gave_up={}",
            self.mode,
            load(&stats.written_slots),
            load(&stats.differing_slots),
            load(&stats.missed_slots),
            nyxia_os::write_track::faults(),
            load(&stats.written_pages),
            load(&stats.changed_pages),
            load(&stats.started),
            load(&stats.refused),
            load(&stats.lost),
            load(&stats.gave_up),
        );
    }
}

#[cfg(test)]
#[path = "tracked_tests.rs"]
mod tests;
