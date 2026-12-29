//! Reads of raw descriptor token slots: a block filter in front of the per-slot rules, split
//! across a few threads when the range is large.
//!
//! Every slot is read on every scan; nothing here assumes that memory stayed unchanged. The
//! filter only decides which blocks need
//! [`DescriptorRegistry::collect_slot_changes`](super::registry::DescriptorRegistry), and it
//! passes a block on exactly when that function would report something for one of its slots (or
//! reject a half-written token), so a torn write is treated as it was before.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::frame_cost;
use crate::resource::UploadPreparePool;

use super::encoding::XBOX_DESC_TOKEN_MAGIC;
use super::registry::{ChangedTokenCandidate, ClearedTokenCandidate, DescriptorRegistry};

/// Slots the filter folds into one check.
pub(super) const BLOCK_SLOTS: usize = 64;
/// Slots in one job: 512 KiB of descriptor memory.
pub(super) const CHUNK_SLOTS: u32 = 16 * 1024;
/// Smaller ranges stay on the calling thread.
pub(super) const PARALLEL_MIN_SLOTS: u32 = 4 * CHUNK_SLOTS;
/// Most threads one scan uses, the calling thread included. A large scan is bound by memory
/// bandwidth, so more than two gain nothing.
const MAX_SCAN_THREADS: usize = 2;

/// Threads for large scans: a quarter of the logical processors, at most
/// [`MAX_SCAN_THREADS`], so the title's own threads keep the rest. The calling thread takes
/// jobs too, so a scan goes on when the other has no processor.
fn scan_threads() -> usize {
    let processors = std::thread::available_parallelism().map_or(1, |n| n.get());
    (processors / 4).clamp(1, MAX_SCAN_THREADS)
}

/// The pool large scans share. Its threads start on the first large scan.
pub(super) fn new_scan_pool() -> UploadPreparePool {
    UploadPreparePool::new(scan_threads())
}

/// What a scan found, in slot order.
#[derive(Default)]
pub(super) struct Found {
    pub(super) changed: Vec<ChangedTokenCandidate>,
    pub(super) cleared: Vec<ClearedTokenCandidate>,
    /// Blocks the filter passed on: those whose tokens differ from `last_synced`.
    pub(super) changed_blocks: u64,
}

/// One range of slots to read and what they are compared with.
#[derive(Clone, Copy)]
struct Range {
    slots: *const [AtomicU64; 4],
    base: u32,
    count: u32,
    last_synced: *const u64,
    last_synced_len: usize,
    clear_untracked_owned: bool,
}

// SAFETY: A `Range` only reads. `scan_slots` waits for every job before it returns, so the slot
// memory and the `last_synced` words outlive all reads.
unsafe impl Send for Range {}

impl Range {
    /// Read the range on this thread.
    fn scan(&self, found: &mut Found) {
        // SAFETY: Built from a live slice in `scan_slots`, which outlives this call.
        let last_synced =
            unsafe { std::slice::from_raw_parts(self.last_synced, self.last_synced_len) };
        let (changed, cleared) = (&mut found.changed, &mut found.cleared);
        let mut rules = |first: u32, count: u32| {
            // SAFETY: `first..first + count` lies inside this range's slots.
            let slots = unsafe { self.slots.add((first - self.base) as usize) };
            DescriptorRegistry::collect_slot_changes(
                slots,
                first,
                count,
                last_synced,
                self.clear_untracked_owned,
                changed,
                cleared,
            );
        };
        if last_synced.is_empty() {
            rules(self.base, self.count);
            return;
        }
        // The per-slot rules stop at the first slot without a `last_synced` word.
        let tracked = last_synced
            .len()
            .saturating_sub(self.base as usize)
            .min(self.count as usize);
        let Some(words) = last_synced.get(self.base as usize..self.base as usize + tracked) else {
            return;
        };
        for (block, words) in words.chunks(BLOCK_SLOTS).enumerate() {
            let offset = block * BLOCK_SLOTS;
            let mut differs = 0u64;
            for (i, &prev) in words.iter().enumerate() {
                // SAFETY: `offset + i < tracked <= count`, so the slot is inside the range.
                let cell = unsafe { &*self.slots.add(offset + i) };
                let magic = cell[0].load(Ordering::Relaxed);
                let w1 = cell[1].load(Ordering::Relaxed);
                let token = if magic == XBOX_DESC_TOKEN_MAGIC {
                    w1
                } else {
                    0
                };
                differs |= token ^ prev;
            }
            if differs != 0 {
                found.changed_blocks += 1;
                rules(self.base + offset as u32, words.len() as u32);
            }
        }
    }
}

/// Read `count` slots starting at heap slot `base`, whose memory starts at `slots`, and report
/// the ones that differ from `last_synced`.
///
/// `slots` must cover `count` readable, 8-byte-aligned slots for the whole call, as for
/// [`DescriptorRegistry::collect_slot_changes`](super::registry::DescriptorRegistry).
pub(super) fn scan_slots(
    pool: &UploadPreparePool,
    slots: *const [AtomicU64; 4],
    base: u32,
    count: u32,
    last_synced: &[u64],
    clear_untracked_owned: bool,
    found: &mut Found,
) {
    let whole = Range {
        slots,
        base,
        count,
        last_synced: last_synced.as_ptr(),
        last_synced_len: last_synced.len(),
        clear_untracked_owned,
    };
    let timed = frame_cost::enabled().then(Instant::now);
    let blocks_before = found.changed_blocks;
    let large = count >= PARALLEL_MIN_SLOTS;
    let mut cpu_cycles = None;
    if large && pool.max_workers() > 1 {
        cpu_cycles = scan_parallel(pool, whole, found);
    }
    if cpu_cycles.is_none() {
        let start = (timed.is_some() && large).then(frame_cost::thread_cycles);
        whole.scan(found);
        cpu_cycles = start.map(|start| frame_cost::thread_cycles().saturating_sub(start));
    }
    if let Some(started) = timed {
        frame_cost::add_descriptor_scan(u64::from(count), started.elapsed(), cpu_cycles);
        frame_cost::add_descriptor_changed_blocks(found.changed_blocks - blocks_before);
    }
}

/// Split `whole` into jobs for the pool. Returns the CPU cycles of all jobs, or `None`, with
/// `found` untouched, when a job failed and the range has to be read again.
fn scan_parallel(pool: &UploadPreparePool, whole: Range, found: &mut Found) -> Option<u64> {
    let jobs: Vec<Range> = (0..whole.count.div_ceil(CHUNK_SLOTS))
        .map(|chunk| {
            let offset = chunk * CHUNK_SLOTS;
            Range {
                // SAFETY: `offset < whole.count`, inside the caller's slots.
                slots: unsafe { whole.slots.add(offset as usize) },
                base: whole.base + offset,
                count: CHUNK_SLOTS.min(whole.count - offset),
                ..whole
            }
        })
        .collect();
    let outcomes = pool.execute_batch(
        jobs,
        pool.max_workers(),
        |job: &Range| {
            let start = frame_cost::thread_cycles();
            let mut found = Found::default();
            job.scan(&mut found);
            Some((found, frame_cost::thread_cycles().saturating_sub(start)))
        },
        |_| None,
    );
    let outcomes: Vec<(Found, u64)> = outcomes.into_iter().collect::<Option<_>>()?;
    let mut cycles = 0u64;
    for (part, part_cycles) in outcomes {
        found.changed.extend(part.changed);
        found.cleared.extend(part.cleared);
        found.changed_blocks += part.changed_blocks;
        cycles = cycles.saturating_add(part_cycles);
    }
    Some(cycles)
}

#[cfg(test)]
mod tests {
    use super::super::encoding::encode_xbox_desc_token;
    use super::*;

    type Slots = Vec<[AtomicU64; 4]>;

    fn zeroed(count: usize) -> Slots {
        (0..count)
            .map(|_| std::array::from_fn(|_| AtomicU64::new(0)))
            .collect()
    }

    fn write(slots: &Slots, at: usize, words: [u64; 4]) {
        for i in [3, 2, 1] {
            slots[at][i].store(words[i], Ordering::Relaxed);
        }
        slots[at][0].store(words[0], Ordering::Release);
    }

    fn token(id: u32) -> [u64; 4] {
        encode_xbox_desc_token(id, 1)
    }

    type Report = (Vec<(u32, u64, u64)>, Vec<(u32, u64)>);

    fn report(found: &Found) -> Report {
        (
            found
                .changed
                .iter()
                .map(|c| (c.slot, c.prev_w1, c.packed_w1))
                .collect(),
            found.cleared.iter().map(|c| (c.slot, c.prev_w1)).collect(),
        )
    }

    /// What the per-slot rules alone report.
    fn per_slot(slots: &Slots, base: u32, last_synced: &[u64], owned: bool) -> Report {
        let mut found = Found::default();
        DescriptorRegistry::collect_slot_changes(
            slots.as_ptr(),
            base,
            slots.len() as u32,
            last_synced,
            owned,
            &mut found.changed,
            &mut found.cleared,
        );
        report(&found)
    }

    fn scanned(
        pool: &UploadPreparePool,
        slots: &Slots,
        base: u32,
        last_synced: &[u64],
        owned: bool,
    ) -> Report {
        let mut found = Found::default();
        scan_slots(
            pool,
            slots.as_ptr(),
            base,
            slots.len() as u32,
            last_synced,
            owned,
            &mut found,
        );
        report(&found)
    }

    /// Both sides of every block and job edge of a range of `count` slots.
    fn edges(count: usize) -> Vec<usize> {
        let mut at = vec![0, 1, count - 2, count - 1];
        for step in [BLOCK_SLOTS, CHUNK_SLOTS as usize] {
            for edge in [step, 2 * step, (count - 1) / step * step] {
                at.extend(
                    [edge - 1, edge, edge + 1]
                        .into_iter()
                        .filter(|&i| i < count),
                );
            }
        }
        at.sort_unstable();
        at.dedup();
        at
    }

    #[test]
    fn a_change_at_any_edge_is_reported_on_one_thread_and_on_several() {
        let count = PARALLEL_MIN_SLOTS as usize + BLOCK_SLOTS + 7;
        let base = 5u32;
        let pools = [UploadPreparePool::new(1), UploadPreparePool::new(4)];
        let slots = zeroed(count);
        let mut last_synced = vec![0u64; base as usize + count];
        for pool in &pools {
            assert_eq!(
                scanned(pool, &slots, base, &last_synced, false),
                Report::default()
            );
        }
        for at in edges(count) {
            let slot = base as usize + at;
            // A new token, the same slot unchanged, another token over it, then a plain erase.
            write(&slots, at, token(7));
            for pool in &pools {
                let (changed, cleared) = scanned(pool, &slots, base, &last_synced, false);
                assert_eq!(
                    changed,
                    [(slot as u32, 0, token(7)[1])],
                    "new token at {at}"
                );
                assert!(cleared.is_empty());
                let mut found = Found::default();
                scan_slots(
                    pool,
                    slots.as_ptr(),
                    base,
                    count as u32,
                    &last_synced,
                    false,
                    &mut found,
                );
                assert_eq!(found.changed_blocks, 1, "at {at}");
            }
            last_synced[slot] = token(7)[1];
            for pool in &pools {
                assert_eq!(
                    scanned(pool, &slots, base, &last_synced, false),
                    Report::default()
                );
            }
            write(&slots, at, token(8));
            for pool in &pools {
                let (changed, _) = scanned(pool, &slots, base, &last_synced, false);
                assert_eq!(
                    changed,
                    [(slot as u32, token(7)[1], token(8)[1])],
                    "at {at}"
                );
            }
            write(&slots, at, [0; 4]);
            for pool in &pools {
                let (changed, cleared) = scanned(pool, &slots, base, &last_synced, false);
                assert!(changed.is_empty());
                assert_eq!(cleared, [(slot as u32, token(7)[1])], "erased at {at}");
            }
            last_synced[slot] = 0;
        }
    }

    #[test]
    fn the_filter_and_the_threads_report_what_the_per_slot_rules_report() {
        let count = PARALLEL_MIN_SLOTS as usize + 3 * BLOCK_SLOTS + 11;
        let base = 33u32;
        let pools = [UploadPreparePool::new(1), UploadPreparePool::new(4)];
        let slots = zeroed(count);
        // Words end before the range does: the rules stop there.
        let mut last_synced = vec![0u64; base as usize + count - 5];
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut random = |below: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % below
        };
        for round in 0..4 {
            for _ in 0..600 {
                let at = random(count as u64) as usize;
                let id = 1 + random(9) as u32;
                let mut words = token(id);
                match random(6) {
                    0 => words = [0; 4],
                    // Half-written tokens: a stale checksum, or no id yet.
                    1 => words[2] ^= 1,
                    2 => words[1] = 0,
                    3 => words[0] ^= 1,
                    _ => {}
                }
                write(&slots, at, words);
                if let Some(last) =
                    last_synced.get_mut(base as usize + random(count as u64) as usize)
                {
                    *last = if random(3) == 0 { 0 } else { token(id)[1] };
                }
            }
            for owned in [false, true] {
                for words in [last_synced.as_slice(), &[]] {
                    let expected = per_slot(&slots, base, words, owned);
                    if !words.is_empty() {
                        assert!(!expected.0.is_empty() && !expected.1.is_empty());
                    }
                    for pool in &pools {
                        assert_eq!(
                            scanned(pool, &slots, base, words, owned),
                            expected,
                            "round {round} owned {owned}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn writes_made_while_a_scan_runs_are_reported_by_the_next_scan_at_the_latest() {
        let count = PARALLEL_MIN_SLOTS as usize * 2;
        let pool = UploadPreparePool::new(4);
        let slots = zeroed(count);
        let mut last_synced = vec![0u64; count];
        let written: Vec<usize> = (0..count).step_by(97).collect();
        let done = std::sync::atomic::AtomicBool::new(false);
        let record = |last_synced: &mut Vec<u64>| {
            for (slot, _, packed) in scanned(&pool, &slots, 0, last_synced, false).0 {
                assert_eq!(
                    packed,
                    token(1 + slot)[1],
                    "a half-written token was reported"
                );
                last_synced[slot as usize] = packed;
            }
        };
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for &at in &written {
                    write(&slots, at, token(1 + at as u32));
                }
                done.store(true, Ordering::Release);
            });
            while !done.load(Ordering::Acquire) {
                record(&mut last_synced);
            }
        });
        // Every write happened before this scan.
        record(&mut last_synced);
        for &at in &written {
            assert_eq!(last_synced[at], token(1 + at as u32)[1], "slot {at}");
        }
    }
}
