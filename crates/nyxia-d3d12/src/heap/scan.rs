//! Reads of raw descriptor token slots: a branchless, unrolled block filter in front of the
//! per-slot rules, split across up to eight threads when the range is large.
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

use super::registry::{ChangedTokenCandidate, ClearedTokenCandidate, DescriptorRegistry};
use super::synced_words;
use super::view_token::is_token_word;

/// Slots the filter folds into one check.
pub(super) const BLOCK_SLOTS: usize = 64;
/// Slots processed per unrolled inner-loop step.
const UNROLL_SLOTS: usize = 4;
/// Slots in one job: 512 KiB of descriptor memory (plus 128 KiB of `last_synced`).
pub(super) const CHUNK_SLOTS: u32 = 16 * 1024;
/// Minimum slots per worker thread (2 chunks = 1 MiB of descriptor memory + 256 KiB of
/// `last_synced`), keeping at least two chunks per thread for work-stealing balance and
/// amortizing background-worker wake-up cost.
const SLOTS_PER_THREAD: u32 = 2 * CHUNK_SLOTS;
/// Smaller ranges stay on the calling thread (`2 * SLOTS_PER_THREAD` = 65,536 slots, 2.5 MiB
/// of slots plus `last_synced`).
pub(super) const PARALLEL_MIN_SLOTS: u32 = 2 * SLOTS_PER_THREAD;
/// Most threads one scan uses, the calling thread included.
const MAX_SCAN_THREADS: usize = 8;

const _: () = assert!(BLOCK_SLOTS % UNROLL_SLOTS == 0);
const _: () = assert!((CHUNK_SLOTS as usize) % BLOCK_SLOTS == 0);
const _: () = assert!(PARALLEL_MIN_SLOTS == 4 * CHUNK_SLOTS);

/// Pool thread cap for a host with `processors` logical processors: half the logical processors,
/// clamped to `1..=MAX_SCAN_THREADS` (8), leaving at least half the machine for the title's own
/// threads while still parallelizing on 4-thread hosts and scaling up to 8 threads on 16+-thread
/// hosts. The calling thread takes jobs too, so a scan still makes progress when background
/// workers contend for a processor.
fn scan_pool_threads(processors: usize) -> usize {
    (processors / 2).clamp(1, MAX_SCAN_THREADS)
}

/// Threads to use for `count` slots on a pool capped at `pool_max_workers` threads.
fn workers_for_slots(count: u32, pool_max_workers: usize) -> usize {
    let cap = pool_max_workers.min(MAX_SCAN_THREADS);
    if count < PARALLEL_MIN_SLOTS || cap <= 1 {
        return 1;
    }
    ((count / SLOTS_PER_THREAD) as usize).clamp(1, cap)
}

/// Choose the number of scan threads from `count` slots and `processors` logical processors,
/// capped at [`MAX_SCAN_THREADS`] (8).
///
/// Ranges below [`PARALLEL_MIN_SLOTS`] (65,536 slots = 2.5 MiB total) stay on the calling thread
/// because a single-core pass takes tens of microseconds, comparable to waking sleeping pool
/// workers. Larger ranges scale at one thread per [`SLOTS_PER_THREAD`] (32,768 slots = 2 chunks
/// = 1.25 MiB total) up to `min(processors / 2, 8)` so every participating thread receives at
/// least two work-stealing chunks.
#[cfg(test)]
fn scan_threads_for(count: u32, processors: usize) -> usize {
    workers_for_slots(count, scan_pool_threads(processors))
}

/// The pool large scans share. Its threads start on the first large scan.
pub(super) fn new_scan_pool() -> UploadPreparePool {
    let processors = std::thread::available_parallelism().map_or(1, |n| n.get());
    UploadPreparePool::new(scan_pool_threads(processors))
}

/// Branchless per-slot difference word against `last_synced`.
///
/// Returns `0` if and only if
/// [`DescriptorRegistry::collect_slot_changes`](super::registry::DescriptorRegistry) would
/// neither clear the slot nor attempt to decode a token from it (when `last_synced` is
/// non-empty):
/// - `w0` not a token's: returns `prev` (`0` iff empty/non-token, non-zero iff cleared or marked
///   retired).
/// - `w0` a token's ([`is_token_word`]): returns `w1 ^ prev` (`0` iff unchanged token, non-zero
///   iff new, changed, marked retired, or torn with differing `w1`).
#[inline(always)]
pub(super) fn slot_diff(cell: &[AtomicU64; 4], prev: &AtomicU64) -> u64 {
    // Before the slot, see `SyncedWords`.
    let prev = synced_words::load(prev);
    let magic = cell[0].load(Ordering::Relaxed);
    let w1 = cell[1].load(Ordering::Relaxed);
    let mask = 0u64.wrapping_sub(u64::from(is_token_word(magic)));
    (w1 & mask) ^ prev
}

/// Branchless per-slot difference word against an already-acquired `prev` word.
#[inline(always)]
fn slot_diff_acquired(cell: &[AtomicU64; 4], prev: u64) -> u64 {
    let magic = cell[0].load(Ordering::Relaxed);
    let w1 = cell[1].load(Ordering::Relaxed);
    let mask = 0u64.wrapping_sub(u64::from(is_token_word(magic)));
    (w1 & mask) ^ prev
}

/// Branchless 4-slot-at-a-time scalar scan of a full [`BLOCK_SLOTS`]-slot block.
///
/// Batches each 4-slot group's `last_synced` reads with `Ordering::Relaxed` followed by a single
/// `Ordering::Acquire` fence (C++20 / Rust `[atomics.fences]`), keeping `prev` in registers with
/// zero stack buffer and preserving the `SyncedWords` acquire-before-slot contract on all
/// architectures.
///
/// # Safety
///
/// `slots` must cover `BLOCK_SLOTS` readable, 8-byte-aligned `[AtomicU64; 4]` slots for the
/// duration of this call.
#[inline]
unsafe fn block_differs_full_scalar(
    slots: *const [AtomicU64; 4],
    words: &[AtomicU64; BLOCK_SLOTS],
) -> bool {
    let mut d0 = 0u64;
    let mut d1 = 0u64;
    let mut d2 = 0u64;
    let mut d3 = 0u64;
    for (g, group) in words.chunks_exact(UNROLL_SLOTS).enumerate() {
        let offset = g * UNROLL_SLOTS;
        let p0 = group[0].load(Ordering::Relaxed);
        let p1 = group[1].load(Ordering::Relaxed);
        let p2 = group[2].load(Ordering::Relaxed);
        let p3 = group[3].load(Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: `offset + 3 < BLOCK_SLOTS`, inside the caller's readable block.
        unsafe {
            d0 |= slot_diff_acquired(&*slots.add(offset), p0);
            d1 |= slot_diff_acquired(&*slots.add(offset + 1), p1);
            d2 |= slot_diff_acquired(&*slots.add(offset + 2), p2);
            d3 |= slot_diff_acquired(&*slots.add(offset + 3), p3);
        }
    }
    (d0 | d1 | d2 | d3) != 0
}

/// Branchless x86_64 AVX2 8-slot-at-a-time scan (2x-wide unrolled 4-slot groups with two
/// independent accumulators) of a full [`BLOCK_SLOTS`]-slot block using pre-broadcast magic/tag
/// constants so callers can hoist them across an entire chunk.
///
/// Loads each 4-slot group's `last_synced` words directly into a YMM register via
/// [`synced_words::load`] (`Ordering::Acquire`, which compiles to plain `mov` instructions on
/// x86_64 TSO with no stack copy round-trip and no full scheduling barrier) immediately before
/// reading the corresponding slots. Each slot word is loaded via `AtomicU64::load(Ordering::Relaxed)`
/// so concurrent guest writes stay data-race-free under the Rust memory model.
///
/// # Safety
///
/// - Caller must verify AVX2 support at runtime (`std::arch::is_x86_feature_detected!("avx2")`).
/// - `slots` must cover `BLOCK_SLOTS` readable, 8-byte-aligned `[AtomicU64; 4]` slots for the
///   duration of this call.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn block_differs_full_avx2_with_consts(
    slots: *const [AtomicU64; 4],
    words: &[AtomicU64; BLOCK_SLOTS],
    v_magic: std::arch::x86_64::__m256i,
    v_low16: std::arch::x86_64::__m256i,
    v_tag: std::arch::x86_64::__m256i,
) -> bool {
    use std::arch::x86_64::{
        _mm256_and_si256, _mm256_cmpeq_epi64, _mm256_or_si256, _mm256_set_epi64x,
        _mm256_setzero_si256, _mm256_testz_si256, _mm256_xor_si256,
    };

    const _: () = assert!(BLOCK_SLOTS % (2 * UNROLL_SLOTS) == 0);

    let mut v_acc0 = _mm256_setzero_si256();
    let mut v_acc1 = _mm256_setzero_si256();
    let mut offset = 0usize;
    while offset < BLOCK_SLOTS {
        // Group 0: acquire words `offset..offset + 4` before reading slots `offset..offset + 4`.
        let v_prev0 = _mm256_set_epi64x(
            synced_words::load(&words[offset + 3]) as i64,
            synced_words::load(&words[offset + 2]) as i64,
            synced_words::load(&words[offset + 1]) as i64,
            synced_words::load(&words[offset]) as i64,
        );
        // SAFETY: `offset + 3 < BLOCK_SLOTS`, inside the caller's readable block.
        let (s0, s1, s2, s3) = unsafe {
            (
                &*slots.add(offset),
                &*slots.add(offset + 1),
                &*slots.add(offset + 2),
                &*slots.add(offset + 3),
            )
        };
        let v_w0_a = _mm256_set_epi64x(
            s3[0].load(Ordering::Relaxed) as i64,
            s2[0].load(Ordering::Relaxed) as i64,
            s1[0].load(Ordering::Relaxed) as i64,
            s0[0].load(Ordering::Relaxed) as i64,
        );
        let v_w1_a = _mm256_set_epi64x(
            s3[1].load(Ordering::Relaxed) as i64,
            s2[1].load(Ordering::Relaxed) as i64,
            s1[1].load(Ordering::Relaxed) as i64,
            s0[1].load(Ordering::Relaxed) as i64,
        );
        let v_mask_a = _mm256_or_si256(
            _mm256_cmpeq_epi64(v_w0_a, v_magic),
            _mm256_cmpeq_epi64(_mm256_and_si256(v_w0_a, v_low16), v_tag),
        );
        v_acc0 = _mm256_or_si256(
            v_acc0,
            _mm256_xor_si256(_mm256_and_si256(v_w1_a, v_mask_a), v_prev0),
        );

        // Group 1: acquire words `offset + 4..offset + 8` before reading slots `offset + 4..offset + 8`.
        let v_prev1 = _mm256_set_epi64x(
            synced_words::load(&words[offset + 7]) as i64,
            synced_words::load(&words[offset + 6]) as i64,
            synced_words::load(&words[offset + 5]) as i64,
            synced_words::load(&words[offset + 4]) as i64,
        );
        // SAFETY: `offset + 7 < BLOCK_SLOTS`, inside the caller's readable block.
        let (s4, s5, s6, s7) = unsafe {
            (
                &*slots.add(offset + 4),
                &*slots.add(offset + 5),
                &*slots.add(offset + 6),
                &*slots.add(offset + 7),
            )
        };
        let v_w0_b = _mm256_set_epi64x(
            s7[0].load(Ordering::Relaxed) as i64,
            s6[0].load(Ordering::Relaxed) as i64,
            s5[0].load(Ordering::Relaxed) as i64,
            s4[0].load(Ordering::Relaxed) as i64,
        );
        let v_w1_b = _mm256_set_epi64x(
            s7[1].load(Ordering::Relaxed) as i64,
            s6[1].load(Ordering::Relaxed) as i64,
            s5[1].load(Ordering::Relaxed) as i64,
            s4[1].load(Ordering::Relaxed) as i64,
        );
        let v_mask_b = _mm256_or_si256(
            _mm256_cmpeq_epi64(v_w0_b, v_magic),
            _mm256_cmpeq_epi64(_mm256_and_si256(v_w0_b, v_low16), v_tag),
        );
        v_acc1 = _mm256_or_si256(
            v_acc1,
            _mm256_xor_si256(_mm256_and_si256(v_w1_b, v_mask_b), v_prev1),
        );

        offset += 2 * UNROLL_SLOTS;
    }
    let v_acc = _mm256_or_si256(v_acc0, v_acc1);
    _mm256_testz_si256(v_acc, v_acc) == 0
}

/// Standalone wrapper around [`block_differs_full_avx2_with_consts`] for unit tests.
///
/// # Safety
///
/// Same preconditions as [`block_differs_full_avx2_with_consts`].
#[cfg(all(test, target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn block_differs_full_avx2(
    slots: *const [AtomicU64; 4],
    words: &[AtomicU64; BLOCK_SLOTS],
) -> bool {
    use super::encoding::XBOX_DESC_TOKEN_MAGIC;
    use super::view_token::TAG;
    use std::arch::x86_64::_mm256_set1_epi64x;

    let v_magic = _mm256_set1_epi64x(XBOX_DESC_TOKEN_MAGIC as i64);
    let v_low16 = _mm256_set1_epi64x(0xFFFF);
    let v_tag = _mm256_set1_epi64x(TAG as i64);
    // SAFETY: Caller guarantees AVX2 support and valid `slots`.
    unsafe { block_differs_full_avx2_with_consts(slots, words, v_magic, v_low16, v_tag) }
}

/// Scan all full [`BLOCK_SLOTS`]-slot blocks in a chunk under one `target_feature("avx2")`
/// boundary so constants stay hoisted and there are no per-block call or `vzeroupper`
/// transitions.
///
/// # Safety
///
/// - Caller must verify AVX2 support at runtime (`std::arch::is_x86_feature_detected!("avx2")`).
/// - `slots` must cover `block_count * BLOCK_SLOTS` readable, 8-byte-aligned `[AtomicU64; 4]`
///   slots, matching `words.chunks_exact(BLOCK_SLOTS)`.
#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn scan_blocks_avx2(
    range: &Range,
    last_synced: &[AtomicU64],
    words: &[AtomicU64],
    found: &mut Found,
) {
    use super::encoding::XBOX_DESC_TOKEN_MAGIC;
    use super::view_token::TAG;
    use std::arch::x86_64::_mm256_set1_epi64x;

    let v_magic = _mm256_set1_epi64x(XBOX_DESC_TOKEN_MAGIC as i64);
    let v_low16 = _mm256_set1_epi64x(0xFFFF);
    let v_tag = _mm256_set1_epi64x(TAG as i64);
    for (block, chunk) in words.chunks_exact(BLOCK_SLOTS).enumerate() {
        let offset = block * BLOCK_SLOTS;
        let block_words: &[AtomicU64; BLOCK_SLOTS] = chunk.try_into().expect("exact block");
        // SAFETY: Caller guarantees `range.slots` covers all full blocks in `words` and AVX2 is
        // available.
        let differs = unsafe {
            block_differs_full_avx2_with_consts(
                range.slots.add(offset),
                block_words,
                v_magic,
                v_low16,
                v_tag,
            )
        };
        if differs {
            found.changed_blocks += 1;
            // SAFETY: `offset..offset + BLOCK_SLOTS` lies inside `range.slots`.
            let block_slots = unsafe { range.slots.add(offset) };
            DescriptorRegistry::collect_slot_changes(
                block_slots,
                range.base + offset as u32,
                BLOCK_SLOTS as u32,
                last_synced,
                range.clear_untracked_owned,
                &mut found.changed,
                &mut found.cleared,
            );
        }
    }
}

/// Branchless scan of a full [`BLOCK_SLOTS`]-slot block (test entrypoint dispatching AVX2/scalar).
///
/// # Safety
///
/// `slots` must cover `BLOCK_SLOTS` readable, 8-byte-aligned `[AtomicU64; 4]` slots for the
/// duration of this call.
#[cfg(test)]
#[inline]
unsafe fn block_differs_full(
    slots: *const [AtomicU64; 4],
    words: &[AtomicU64; BLOCK_SLOTS],
) -> bool {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 support verified above and caller guarantees `slots` is valid.
        return unsafe { block_differs_full_avx2(slots, words) };
    }
    // SAFETY: Caller guarantees `slots` is valid for `BLOCK_SLOTS`.
    unsafe { block_differs_full_scalar(slots, words) }
}

/// Branchless scan of a partial trailing block (`words.len() < BLOCK_SLOTS`).
///
/// # Safety
///
/// `slots` must cover `words.len()` readable, 8-byte-aligned `[AtomicU64; 4]` slots for the
/// duration of this call.
#[inline]
unsafe fn block_differs_tail(slots: *const [AtomicU64; 4], words: &[AtomicU64]) -> bool {
    if words.is_empty() {
        return false;
    }
    debug_assert!(words.len() < BLOCK_SLOTS);
    let mut d0 = 0u64;
    let mut d1 = 0u64;
    let mut d2 = 0u64;
    let mut d3 = 0u64;
    let groups = words.chunks_exact(UNROLL_SLOTS);
    let tail = groups.remainder();
    for (g, group) in groups.enumerate() {
        let offset = g * UNROLL_SLOTS;
        let p0 = group[0].load(Ordering::Relaxed);
        let p1 = group[1].load(Ordering::Relaxed);
        let p2 = group[2].load(Ordering::Relaxed);
        let p3 = group[3].load(Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: `offset + 3 < words.len()`, inside the caller's readable range.
        unsafe {
            d0 |= slot_diff_acquired(&*slots.add(offset), p0);
            d1 |= slot_diff_acquired(&*slots.add(offset + 1), p1);
            d2 |= slot_diff_acquired(&*slots.add(offset + 2), p2);
            d3 |= slot_diff_acquired(&*slots.add(offset + 3), p3);
        }
    }
    if !tail.is_empty() {
        let tail_offset = words.len() - tail.len();
        for (i, word) in tail.iter().enumerate() {
            // SAFETY: `tail_offset + i < words.len()`, inside the caller's readable range.
            d0 |= slot_diff(unsafe { &*slots.add(tail_offset + i) }, word);
        }
    }
    (d0 | d1 | d2 | d3) != 0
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
    last_synced: *const AtomicU64,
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
        if last_synced.is_empty() {
            DescriptorRegistry::collect_slot_changes(
                self.slots,
                self.base,
                self.count,
                last_synced,
                self.clear_untracked_owned,
                &mut found.changed,
                &mut found.cleared,
            );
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
        let chunks = words.chunks_exact(BLOCK_SLOTS);
        let rem = chunks.remainder();
        #[cfg(all(target_arch = "x86_64", not(miri)))]
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support verified above and `tracked <= count`, so every full block in
            // `words` lies strictly inside `self.slots`.
            unsafe { scan_blocks_avx2(self, last_synced, words, found) };
        } else {
            for (block, chunk) in chunks.enumerate() {
                let offset = block * BLOCK_SLOTS;
                let block_words: &[AtomicU64; BLOCK_SLOTS] = chunk.try_into().expect("exact block");
                // SAFETY: `offset + BLOCK_SLOTS <= tracked <= count`, so the block is readable.
                if unsafe { block_differs_full_scalar(self.slots.add(offset), block_words) } {
                    found.changed_blocks += 1;
                    // SAFETY: `offset..offset + BLOCK_SLOTS` lies inside `self.slots`.
                    let block_slots = unsafe { self.slots.add(offset) };
                    DescriptorRegistry::collect_slot_changes(
                        block_slots,
                        self.base + offset as u32,
                        BLOCK_SLOTS as u32,
                        last_synced,
                        self.clear_untracked_owned,
                        &mut found.changed,
                        &mut found.cleared,
                    );
                }
            }
        }
        #[cfg(not(all(target_arch = "x86_64", not(miri))))]
        for (block, chunk) in chunks.enumerate() {
            let offset = block * BLOCK_SLOTS;
            let block_words: &[AtomicU64; BLOCK_SLOTS] = chunk.try_into().expect("exact block");
            // SAFETY: `offset + BLOCK_SLOTS <= tracked <= count`, so the block is readable.
            if unsafe { block_differs_full_scalar(self.slots.add(offset), block_words) } {
                found.changed_blocks += 1;
                // SAFETY: `offset..offset + BLOCK_SLOTS` lies inside `self.slots`.
                let block_slots = unsafe { self.slots.add(offset) };
                DescriptorRegistry::collect_slot_changes(
                    block_slots,
                    self.base + offset as u32,
                    BLOCK_SLOTS as u32,
                    last_synced,
                    self.clear_untracked_owned,
                    &mut found.changed,
                    &mut found.cleared,
                );
            }
        }
        if !rem.is_empty() {
            let offset = words.len() - rem.len();
            // SAFETY: `offset + rem.len() == tracked <= count`, so the tail is readable.
            if unsafe { block_differs_tail(self.slots.add(offset), rem) } {
                found.changed_blocks += 1;
                // SAFETY: `offset..offset + rem.len()` lies inside `self.slots`.
                let tail_slots = unsafe { self.slots.add(offset) };
                DescriptorRegistry::collect_slot_changes(
                    tail_slots,
                    self.base + offset as u32,
                    rem.len() as u32,
                    last_synced,
                    self.clear_untracked_owned,
                    &mut found.changed,
                    &mut found.cleared,
                );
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
    last_synced: &[AtomicU64],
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
    let workers = workers_for_slots(count, pool.max_workers());
    let mut parallel_ok = false;
    let mut cpu_cycles = None;
    if workers > 1
        && let Some(cycles) = scan_parallel(pool, whole, workers, timed.is_some(), found)
    {
        parallel_ok = true;
        cpu_cycles = cycles;
    }
    if !parallel_ok {
        let start = (timed.is_some() && large).then(frame_cost::thread_cycles);
        whole.scan(found);
        cpu_cycles = start.map(|start| frame_cost::thread_cycles().saturating_sub(start));
    }
    if let Some(started) = timed {
        frame_cost::add_descriptor_scan(u64::from(count), started.elapsed(), cpu_cycles);
        frame_cost::add_descriptor_changed_blocks(found.changed_blocks - blocks_before);
    }
}

/// Split `whole` into jobs for the pool. Returns `Some(cpu_cycles)` (with `Some(cycles)` when
/// `timed` is `true` and `None` when accounting is off), or `None`, with `found` untouched, when a
/// job failed and the range has to be read again.
fn scan_parallel(
    pool: &UploadPreparePool,
    whole: Range,
    workers: usize,
    timed: bool,
    found: &mut Found,
) -> Option<Option<u64>> {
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
        workers,
        frame_cost::Category::Descriptors,
        move |job: &Range| {
            let start = timed.then(frame_cost::thread_cycles);
            let mut found = Found::default();
            job.scan(&mut found);
            let cycles = start.map(|s| frame_cost::thread_cycles().saturating_sub(s));
            Some((found, cycles))
        },
        |_| None,
    );
    if outcomes.iter().any(Option::is_none) {
        return None;
    }
    let mut total_changed = 0usize;
    let mut total_cleared = 0usize;
    for outcome in &outcomes {
        if let Some((part, _)) = outcome {
            total_changed += part.changed.len();
            total_cleared += part.cleared.len();
        }
    }
    found.changed.reserve(total_changed);
    found.cleared.reserve(total_cleared);
    let mut cycles = 0u64;
    for outcome in outcomes {
        let Some((part, part_cycles)) = outcome else {
            return None;
        };
        found.changed.extend(part.changed);
        found.cleared.extend(part.cleared);
        found.changed_blocks += part.changed_blocks;
        if let Some(part_cycles) = part_cycles {
            cycles = cycles.saturating_add(part_cycles);
        }
    }
    Some(timed.then_some(cycles))
}

#[cfg(test)]
mod tests {
    use super::super::encoding::{XBOX_DESC_TOKEN_MAGIC, encode_xbox_desc_token};
    use super::super::registry::RETIRED_LAST_SYNCED_SENTINEL;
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

    fn words(of: &[u64]) -> Vec<AtomicU64> {
        of.iter().copied().map(AtomicU64::new).collect()
    }

    /// What the per-slot rules alone report.
    fn per_slot(slots: &Slots, base: u32, last_synced: &[u64], owned: bool) -> Report {
        let mut found = Found::default();
        DescriptorRegistry::collect_slot_changes(
            slots.as_ptr(),
            base,
            slots.len() as u32,
            &words(last_synced),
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
            &words(last_synced),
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
                    &words(&last_synced),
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

    fn per_slot_raw(
        slots: *const [AtomicU64; 4],
        base: u32,
        count: u32,
        last_synced: &[u64],
        owned: bool,
    ) -> Report {
        let mut found = Found::default();
        DescriptorRegistry::collect_slot_changes(
            slots,
            base,
            count,
            &words(last_synced),
            owned,
            &mut found.changed,
            &mut found.cleared,
        );
        report(&found)
    }

    fn scanned_raw(
        pool: &UploadPreparePool,
        slots: *const [AtomicU64; 4],
        base: u32,
        count: u32,
        last_synced: &[u64],
        owned: bool,
    ) -> (Report, u64) {
        let mut found = Found::default();
        scan_slots(
            pool,
            slots,
            base,
            count,
            &words(last_synced),
            owned,
            &mut found,
        );
        (report(&found), found.changed_blocks)
    }

    fn next_rand(seed: &mut u64) -> u64 {
        let mut x = *seed;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *seed = x;
        x
    }

    /// Random words for a slot, the id they are made from, and the word 1 that a sync of them
    /// would keep.
    fn random_slot_words(seed: &mut u64) -> ([u64; 4], u32, u64) {
        let id = 1 + (next_rand(seed) % 17) as u32;
        let mut words = token(id);
        let mut kept = token(id)[1];
        match next_rand(seed) % 12 {
            // A view's token: another word 0, and word 1 a hash.
            10 | 11 => {
                let view = gantry_host_api::descriptor::BufferView::raw(u64::from(id) << 8, 64);
                words = crate::heap::view_token::encode(id, 0, &view, None).expect("fits");
                kept = words[1];
            }
            0 | 1 => words = [0; 4],
            2 => words = [0xDEAD_BEEF_0000_0000 | u64::from(id), 0xCAFE_BABE, 1, 2],
            // Erased magic leaving stale `w1` behind.
            3 => words[0] ^= 1,
            // Half-written / malformed tokens with the magic word intact.
            4 => words[2] ^= 1,
            5 => words[1] = 0,
            6 => words[3] = 1,
            7 => words = [XBOX_DESC_TOKEN_MAGIC, RETIRED_LAST_SYNCED_SENTINEL, 0, 0],
            _ => {}
        }
        (words, id, kept)
    }

    fn random_prev_word(seed: &mut u64, id: u32, kept: u64) -> u64 {
        match next_rand(seed) % 5 {
            0 => 0,
            1 => kept,
            2 => token(1 + (id % 17))[1],
            3 => RETIRED_LAST_SYNCED_SENTINEL,
            _ => 0,
        }
    }

    #[test]
    fn scan_threads_scales_with_slots_and_processors_up_to_eight() {
        for processors in [0, 1, 2, 4, 8, 16, 32] {
            for count in [
                0,
                1,
                BLOCK_SLOTS as u32,
                CHUNK_SLOTS,
                PARALLEL_MIN_SLOTS - 1,
            ] {
                assert_eq!(
                    scan_threads_for(count, processors),
                    1,
                    "count={count} processors={processors}"
                );
            }
        }
        for processors in [0, 1, 2, 3] {
            assert_eq!(scan_threads_for(1_245_184, processors), 1);
        }
        assert_eq!(scan_threads_for(PARALLEL_MIN_SLOTS, 16), 2);
        assert_eq!(scan_threads_for(3 * SLOTS_PER_THREAD - 1, 16), 2);
        assert_eq!(scan_threads_for(3 * SLOTS_PER_THREAD, 16), 3);
        assert_eq!(scan_threads_for(4 * SLOTS_PER_THREAD - 1, 16), 3);
        assert_eq!(scan_threads_for(4 * SLOTS_PER_THREAD, 16), 4);
        assert_eq!(scan_threads_for(5 * SLOTS_PER_THREAD, 16), 5);
        assert_eq!(scan_threads_for(8 * SLOTS_PER_THREAD - 1, 16), 7);
        assert_eq!(scan_threads_for(8 * SLOTS_PER_THREAD, 16), 8);
        assert_eq!(scan_threads_for(1_245_184, 16), 8);
        assert_eq!(scan_threads_for(1_245_184, 4), 2);
        assert_eq!(scan_threads_for(1_245_184, 6), 3);
        assert_eq!(scan_threads_for(1_245_184, 8), 4);
        assert_eq!(scan_threads_for(1_245_184, 12), 6);
        assert_eq!(scan_threads_for(1_245_184, 32), 8);
        assert_eq!(scan_threads_for(1_245_184, 64), 8);
    }

    #[test]
    fn randomized_equivalence_across_unaligned_ranges_and_marker_cases() {
        let pools = [UploadPreparePool::new(1), UploadPreparePool::new(4)];
        let mut seed = 0xD1B5_4A32_D192_ED03u64;
        let cases: &[(u32, usize, usize)] = &[
            (0, 0, 0),
            (3, 0, 10),
            (0, 1, 1),
            (1, 1, 2),
            (3, 2, 5),
            (5, 3, 8),
            (1, 4, 5),
            (3, 5, 8),
            (7, 7, 14),
            (5, BLOCK_SLOTS - 1, 5 + BLOCK_SLOTS - 1),
            (1, BLOCK_SLOTS, 1 + BLOCK_SLOTS),
            (3, BLOCK_SLOTS + 1, 3 + BLOCK_SLOTS + 1),
            (63, BLOCK_SLOTS + 3, 63 + BLOCK_SLOTS + 3),
            (65, 2 * BLOCK_SLOTS + 1, 65 + 2 * BLOCK_SLOTS + 1),
            // `last_synced` shorter than `base`, equal to `base`, mid-group, and mid-block.
            (11, 70, 5),
            (11, 70, 11),
            (11, 70, 14),
            (11, 70, 76),
            // Crossing the parallel and 4-thread thresholds with unaligned base and tail.
            (
                5,
                PARALLEL_MIN_SLOTS as usize - 1,
                5 + PARALLEL_MIN_SLOTS as usize - 1,
            ),
            (
                7,
                PARALLEL_MIN_SLOTS as usize + 5,
                7 + PARALLEL_MIN_SLOTS as usize + 2,
            ),
            (
                3,
                2 * PARALLEL_MIN_SLOTS as usize + 13,
                3 + 2 * PARALLEL_MIN_SLOTS as usize + 10,
            ),
        ];
        for &(base, count, synced_len) in cases {
            let slots = zeroed(count);
            let mut last_synced = vec![0u64; synced_len];
            let writes = count.min(1024);
            for step in 0..writes {
                let at = if count <= 1024 {
                    step
                } else {
                    (next_rand(&mut seed) % count as u64) as usize
                };
                let (words, id, kept) = random_slot_words(&mut seed);
                write(&slots, at, words);
                if let Some(prev) = last_synced.get_mut(base as usize + at) {
                    *prev = random_prev_word(&mut seed, id, kept);
                }
            }
            for owned in [false, true] {
                for words in [last_synced.as_slice(), &[]] {
                    let expected = per_slot(&slots, base, words, owned);
                    for pool in &pools {
                        assert_eq!(
                            scanned(pool, &slots, base, words, owned),
                            expected,
                            "base={base} count={count} synced_len={} owned={owned}",
                            words.len()
                        );
                    }
                }
            }
        }

        // Also check an 8-byte-aligned (non-16/32-byte-aligned) `slots` pointer.
        let count = 197usize;
        let base = 5u32;
        let raw: Vec<AtomicU64> = (0..1 + 4 * count).map(|_| AtomicU64::new(0)).collect();
        let mut last_synced = vec![0u64; base as usize + count - 2];
        for at in 0..count {
            let (words, id, kept) = random_slot_words(&mut seed);
            let word_base = 1 + at * 4;
            for k in [3, 2, 1] {
                raw[word_base + k].store(words[k], Ordering::Relaxed);
            }
            raw[word_base].store(words[0], Ordering::Release);
            if let Some(prev) = last_synced.get_mut(base as usize + at) {
                *prev = random_prev_word(&mut seed, id, kept);
            }
        }
        // SAFETY: `raw` holds `1 + 4 * count` elements, so offset 1 covers `count` contiguous,
        // 8-byte-aligned `[AtomicU64; 4]` slots.
        let misaligned = unsafe { raw.as_ptr().add(1).cast::<[AtomicU64; 4]>() };
        for owned in [false, true] {
            for words in [last_synced.as_slice(), &[]] {
                let expected = per_slot_raw(misaligned, base, count as u32, words, owned);
                for pool in &pools {
                    let (actual, _) =
                        scanned_raw(pool, misaligned, base, count as u32, words, owned);
                    assert_eq!(
                        actual,
                        expected,
                        "misaligned ptr synced_len={} owned={owned}",
                        words.len()
                    );
                }
            }
        }
    }

    #[test]
    fn all_changed_and_none_changed_ranges_match_per_slot_rules() {
        let pools = [UploadPreparePool::new(1), UploadPreparePool::new(4)];
        for (base, count) in [
            (5u32, 2 * BLOCK_SLOTS + 3),
            (3u32, 2 * PARALLEL_MIN_SLOTS as usize + 19),
        ] {
            let expected_blocks = count.div_ceil(BLOCK_SLOTS) as u64;
            let slots = zeroed(count);
            let mut last_synced = vec![0u64; base as usize + count];

            // 1) None changed: all zeroed.
            for pool in &pools {
                let (rep, blocks) = scanned_raw(
                    pool,
                    slots.as_ptr(),
                    base,
                    count as u32,
                    &last_synced,
                    false,
                );
                assert_eq!(rep, Report::default());
                assert_eq!(blocks, 0);
            }

            // 2) None changed: mixed non-magic junk, live unchanged tokens, and synthetic magic
            // slots whose `w1 == prev`.
            for at in 0..count {
                let slot = base as usize + at;
                match at % 5 {
                    0 => {
                        write(&slots, at, [0; 4]);
                        last_synced[slot] = 0;
                    }
                    1 => {
                        write(&slots, at, [0x1111_2222, 0x3333_4444, 0x5555, 0x6666]);
                        last_synced[slot] = 0;
                    }
                    2 => {
                        let tok = token(1 + (at % 50_000) as u32);
                        write(&slots, at, tok);
                        last_synced[slot] = tok[1];
                    }
                    3 => {
                        write(&slots, at, [XBOX_DESC_TOKEN_MAGIC, 0, 0, 0]);
                        last_synced[slot] = 0;
                    }
                    _ => {
                        write(
                            &slots,
                            at,
                            [XBOX_DESC_TOKEN_MAGIC, RETIRED_LAST_SYNCED_SENTINEL, 0, 0],
                        );
                        last_synced[slot] = RETIRED_LAST_SYNCED_SENTINEL;
                    }
                }
            }
            for pool in &pools {
                let (rep, blocks) = scanned_raw(
                    pool,
                    slots.as_ptr(),
                    base,
                    count as u32,
                    &last_synced,
                    false,
                );
                assert_eq!(rep, Report::default(), "mixed unchanged count={count}");
                assert_eq!(blocks, 0, "mixed unchanged count={count}");
            }

            // 3) All changed: every slot has a brand-new valid token.
            last_synced.fill(0);
            for at in 0..count {
                write(&slots, at, token(1 + (at % 50_000) as u32));
            }
            let expected = per_slot(&slots, base, &last_synced, false);
            assert_eq!(expected.0.len(), count);
            assert!(expected.1.is_empty());
            for pool in &pools {
                let (rep, blocks) = scanned_raw(
                    pool,
                    slots.as_ptr(),
                    base,
                    count as u32,
                    &last_synced,
                    false,
                );
                assert_eq!(rep, expected, "all new tokens count={count}");
                assert_eq!(blocks, expected_blocks);
            }

            // 4) All changed: every slot updated to a different token.
            let tok_old = token(1);
            let tok_new = token(2);
            for at in 0..count {
                last_synced[base as usize + at] = tok_old[1];
                write(&slots, at, tok_new);
            }
            let expected = per_slot(&slots, base, &last_synced, false);
            assert_eq!(expected.0.len(), count);
            for pool in &pools {
                let (rep, blocks) = scanned_raw(
                    pool,
                    slots.as_ptr(),
                    base,
                    count as u32,
                    &last_synced,
                    false,
                );
                assert_eq!(rep, expected, "all updated tokens count={count}");
                assert_eq!(blocks, expected_blocks);
            }

            // 5) All cleared: zeroed slots and erased-magic slots with stale `w1 == prev`.
            for at in 0..count {
                last_synced[base as usize + at] = tok_new[1];
                if at % 2 == 0 {
                    write(&slots, at, [0; 4]);
                } else {
                    let mut stale = tok_new;
                    stale[0] ^= 1;
                    write(&slots, at, stale);
                }
            }
            let expected = per_slot(&slots, base, &last_synced, false);
            assert!(expected.0.is_empty());
            assert_eq!(expected.1.len(), count);
            for pool in &pools {
                let (rep, blocks) = scanned_raw(
                    pool,
                    slots.as_ptr(),
                    base,
                    count as u32,
                    &last_synced,
                    false,
                );
                assert_eq!(rep, expected, "all cleared count={count}");
                assert_eq!(blocks, expected_blocks);
            }

            // 6) All retired-sentinel marked slots: alternating zeroed and live token.
            for at in 0..count {
                last_synced[base as usize + at] = RETIRED_LAST_SYNCED_SENTINEL;
                if at % 2 == 0 {
                    write(&slots, at, [0; 4]);
                } else {
                    write(&slots, at, tok_new);
                }
            }
            let expected = per_slot(&slots, base, &last_synced, false);
            assert_eq!(expected.0.len() + expected.1.len(), count);
            for pool in &pools {
                let (rep, blocks) = scanned_raw(
                    pool,
                    slots.as_ptr(),
                    base,
                    count as u32,
                    &last_synced,
                    false,
                );
                assert_eq!(rep, expected, "all retired count={count}");
                assert_eq!(blocks, expected_blocks);
            }
        }
    }

    #[test]
    fn marker_slots_at_every_position_of_a_block_match_per_slot_rules() {
        let pools = [UploadPreparePool::new(1), UploadPreparePool::new(4)];
        let tail_len = 13usize;
        let count = 2 * BLOCK_SLOTS + tail_len;
        let base = 3u32;
        let slots = zeroed(count);
        let mut last_synced = vec![0u64; base as usize + count];

        // Fill background with unchanged empty, non-magic junk, and live tokens.
        let bg_token = token(99);
        for at in 0..count {
            let slot = base as usize + at;
            match at % 3 {
                0 => {
                    write(&slots, at, [0; 4]);
                    last_synced[slot] = 0;
                }
                1 => {
                    write(&slots, at, [0xABCD_EF01, 0x2345_6789, 0, 0]);
                    last_synced[slot] = 0;
                }
                _ => {
                    write(&slots, at, bg_token);
                    last_synced[slot] = bg_token[1];
                }
            }
        }

        let tok_a = token(11);
        let tok_b = token(12);
        let mut torn_checksum = tok_a;
        torn_checksum[2] ^= 1;
        let mut bad_w3 = tok_a;
        bad_w3[3] = 1;
        let mut erased_magic = tok_a;
        erased_magic[0] ^= 1;

        let scenarios: &[(&str, [u64; 4], u64, u64)] = &[
            ("new_token", tok_a, 0, 1),
            ("unchanged_token", tok_a, tok_a[1], 0),
            ("updated_token", tok_b, tok_a[1], 1),
            ("torn_checksum", torn_checksum, 0, 1),
            (
                "magic_zero_w1_zero_prev",
                [XBOX_DESC_TOKEN_MAGIC, 0, tok_a[2], 0],
                0,
                0,
            ),
            (
                "magic_zero_w1_nonzero_prev",
                [XBOX_DESC_TOKEN_MAGIC, 0, tok_a[2], 0],
                tok_a[1],
                1,
            ),
            ("magic_nonzero_w3", bad_w3, 0, 1),
            ("erased_magic_stale_w1", erased_magic, tok_a[1], 1),
            ("retired_zeroed", [0; 4], RETIRED_LAST_SYNCED_SENTINEL, 1),
            ("retired_live_token", tok_a, RETIRED_LAST_SYNCED_SENTINEL, 1),
            (
                "retired_non_magic_junk",
                [0x1234, tok_a[1], 0, 0],
                RETIRED_LAST_SYNCED_SENTINEL,
                1,
            ),
        ];

        // Every position of a full 64-slot block (block 1) and every position of the partial tail.
        let positions = (BLOCK_SLOTS..2 * BLOCK_SLOTS).chain(2 * BLOCK_SLOTS..count);
        for at in positions {
            let slot = base as usize + at;
            let saved_words = std::array::from_fn(|k| slots[at][k].load(Ordering::Relaxed));
            let saved_prev = last_synced[slot];
            for &(name, words, prev, expected_blocks) in scenarios {
                write(&slots, at, words);
                last_synced[slot] = prev;
                let expected = per_slot(&slots, base, &last_synced, false);
                for pool in &pools {
                    let (actual, blocks) = scanned_raw(
                        pool,
                        slots.as_ptr(),
                        base,
                        count as u32,
                        &last_synced,
                        false,
                    );
                    assert_eq!(actual, expected, "{name} at {at}");
                    assert_eq!(blocks, expected_blocks, "{name} blocks at {at}");
                }
            }
            write(&slots, at, saved_words);
            last_synced[slot] = saved_prev;
        }

        // Also check representative positions in a parallel-sized range across chunk boundaries.
        let par_count = 2 * PARALLEL_MIN_SLOTS as usize + tail_len;
        let par_base = 5u32;
        let par_slots = zeroed(par_count);
        let mut par_synced = vec![0u64; par_base as usize + par_count];
        for pos in [0, 1, 2, 3, 4, 31, 32, 60, 61, 62, 63] {
            let at = CHUNK_SLOTS as usize + pos;
            let slot = par_base as usize + at;
            for &(name, words, prev, expected_blocks) in &[
                ("new_token", tok_a, 0, 1),
                ("erased_magic_stale_w1", erased_magic, tok_a[1], 1),
                ("retired_live_token", tok_a, RETIRED_LAST_SYNCED_SENTINEL, 1),
            ] {
                write(&par_slots, at, words);
                par_synced[slot] = prev;
                let expected = per_slot(&par_slots, par_base, &par_synced, false);
                for pool in &pools {
                    let (actual, blocks) = scanned_raw(
                        pool,
                        par_slots.as_ptr(),
                        par_base,
                        par_count as u32,
                        &par_synced,
                        false,
                    );
                    assert_eq!(actual, expected, "parallel {name} at {at}");
                    assert_eq!(blocks, expected_blocks, "parallel {name} blocks at {at}");
                }
                write(&par_slots, at, [0; 4]);
                par_synced[slot] = 0;
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_descriptor_scan_1m2_slots_320_scans() {
        const BENCH_SLOTS: usize = 1_245_184;
        const BENCH_SCANS: usize = 320;
        const CHANGED_SLOTS: usize = BENCH_SLOTS / 1000;

        let slots = zeroed(BENCH_SLOTS);
        let mut last_synced = vec![0u64; BENCH_SLOTS];
        // Populate 5% of slots with live unchanged tokens to mirror a populated heap.
        for at in (0..BENCH_SLOTS).step_by(20) {
            let tok = token(1 + (at % 60_000) as u32);
            write(&slots, at, tok);
            last_synced[at] = tok[1];
        }

        let measure = |label: &str, slots: &Slots, last_synced: &[u64]| {
            let last_synced = words(last_synced);
            for workers in [1, 2, 4, 8] {
                let pool = UploadPreparePool::new(workers);
                let scan = || {
                    let mut found = Found::default();
                    let count = BENCH_SLOTS as u32;
                    scan_slots(
                        &pool,
                        slots.as_ptr(),
                        0,
                        count,
                        &last_synced,
                        false,
                        &mut found,
                    );
                    (
                        found.changed.len(),
                        found.cleared.len(),
                        found.changed_blocks,
                    )
                };
                // The first scan starts the threads and fills the caches.
                let found = scan();
                let start = Instant::now();
                for _ in 0..BENCH_SCANS {
                    assert_eq!(std::hint::black_box(scan()), found);
                }
                println!(
                    "[descriptor-scan-bench] {label}, {workers} threads: {:.3} ms per scan of \
                     {BENCH_SLOTS} slots, (changed, cleared, blocks) = {found:?}",
                    start.elapsed().as_secs_f64() * 1000.0 / BENCH_SCANS as f64
                );
            }
        };

        measure("none_changed", &slots, &last_synced);

        // Mutate 0.1% of slots: mix of new tokens, updated tokens, cleared slots, and retired
        // sentinel markers.
        let new_tok = token(77_777);
        for i in 0..CHANGED_SLOTS {
            let at = i * 1000;
            match i % 4 {
                0 => {
                    write(&slots, at, new_tok);
                    last_synced[at] = 0;
                }
                1 => {
                    write(&slots, at, new_tok);
                    last_synced[at] = token(88_888)[1];
                }
                2 => {
                    write(&slots, at, [0; 4]);
                    last_synced[at] = token(88_888)[1];
                }
                _ => {
                    write(&slots, at, new_tok);
                    last_synced[at] = RETIRED_LAST_SYNCED_SENTINEL;
                }
            }
        }
        measure("0.1pct_changed", &slots, &last_synced);
    }

    #[test]
    fn parallel_scan_asks_the_cycle_clock_only_when_timed() {
        let count = (CHUNK_SLOTS * 2) as usize;
        let pool = UploadPreparePool::new(1);
        let slots = zeroed(count);
        let last_synced = words(&vec![0u64; count]);
        let whole = Range {
            slots: slots.as_ptr(),
            base: 0,
            count: count as u32,
            last_synced: last_synced.as_ptr(),
            last_synced_len: last_synced.len(),
            clear_untracked_owned: false,
        };

        let mut found = Found::default();
        let before = frame_cost::thread_cycle_calls();
        let off = scan_parallel(&pool, whole, 1, false, &mut found);
        assert_eq!(off, Some(None));
        assert_eq!(
            frame_cost::thread_cycle_calls() - before,
            0,
            "disabled parallel scan must not query thread cycles"
        );

        let before = frame_cost::thread_cycle_calls();
        let on = scan_parallel(&pool, whole, 1, true, &mut found);
        assert!(matches!(on, Some(Some(_))));
        assert_eq!(
            frame_cost::thread_cycle_calls() - before,
            4,
            "enabled parallel scan must query thread cycles for each chunk"
        );
    }

    #[test]
    fn block_differs_full_matches_slot_diff_exhaustively() {
        use super::super::view_token::TAG;

        let check = |slots: *const [AtomicU64; 4], prev: &[AtomicU64; BLOCK_SLOTS], label: &str| {
            // SAFETY: Test provides `BLOCK_SLOTS` readable, 8-byte-aligned slots.
            let expected = (0..BLOCK_SLOTS).fold(0u64, |acc, i| {
                acc | slot_diff(unsafe { &*slots.add(i) }, &prev[i])
            }) != 0;
            // SAFETY: `slots` is valid for `BLOCK_SLOTS`.
            let actual = unsafe { block_differs_full(slots, prev) };
            assert_eq!(actual, expected, "mismatch on {label}");
            // SAFETY: `slots` is valid for `BLOCK_SLOTS`.
            let scalar = unsafe { block_differs_full_scalar(slots, prev) };
            assert_eq!(scalar, expected, "scalar mismatch on {label}");
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 support verified above and `slots` is valid for `BLOCK_SLOTS`.
                let avx2 = unsafe { block_differs_full_avx2(slots, prev) };
                assert_eq!(avx2, expected, "avx2 mismatch on {label}");
            }
            expected
        };

        // Empty block.
        let empty = zeroed(BLOCK_SLOTS);
        let zero_prev: [AtomicU64; BLOCK_SLOTS] = std::array::from_fn(|_| AtomicU64::new(0));
        assert!(!check(empty.as_ptr(), &zero_prev, "all zero"));

        // Every single slot position 0..64 across token magic, view token tag (with non-zero
        // upper bits), near-miss non-token words, and prev = 0 / match / differ / retired.
        let view_w0_cases = [TAG, 0xDEAD_BEEF_1234_0000 | TAG, (u64::MAX << 16) | TAG];
        let near_miss_w0_cases = [
            0u64,
            XBOX_DESC_TOKEN_MAGIC ^ 1,
            XBOX_DESC_TOKEN_MAGIC ^ (1 << 63),
            XBOX_DESC_TOKEN_MAGIC & !0xFFFF,
            TAG + 1,
            TAG - 1,
            0xDEAD_BEEF_0000_4E55,
            0x4E56_0000_0000_0000,
            u64::MAX,
        ];
        for at in 0..BLOCK_SLOTS {
            let slots = zeroed(BLOCK_SLOTS);
            let prev: [AtomicU64; BLOCK_SLOTS] = std::array::from_fn(|_| AtomicU64::new(0));
            let w1 = 0x1234_5678_9ABC_DEF0u64 ^ (at as u64).wrapping_mul(0x9E37);

            // Standard Xbox token magic.
            write(&slots, at, [XBOX_DESC_TOKEN_MAGIC, w1, 0, 0]);
            prev[at].store(0, Ordering::Relaxed);
            assert!(check(slots.as_ptr(), &prev, &format!("magic new at {at}")));
            prev[at].store(w1, Ordering::Relaxed);
            assert!(!check(slots.as_ptr(), &prev, &format!("magic eq at {at}")));
            prev[at].store(w1 ^ 1, Ordering::Relaxed);
            assert!(check(slots.as_ptr(), &prev, &format!("magic diff at {at}")));
            prev[at].store(RETIRED_LAST_SYNCED_SENTINEL, Ordering::Relaxed);
            assert!(check(slots.as_ptr(), &prev, &format!("magic ret at {at}")));

            // View token tag with arbitrary upper bits.
            for &vw0 in &view_w0_cases {
                write(&slots, at, [vw0, w1, 0, 0]);
                prev[at].store(0, Ordering::Relaxed);
                assert!(check(slots.as_ptr(), &prev, &format!("view new at {at}")));
                prev[at].store(w1, Ordering::Relaxed);
                assert!(!check(slots.as_ptr(), &prev, &format!("view eq at {at}")));
                prev[at].store(w1 ^ (1 << 63), Ordering::Relaxed);
                assert!(check(slots.as_ptr(), &prev, &format!("view diff at {at}")));
                prev[at].store(RETIRED_LAST_SYNCED_SENTINEL, Ordering::Relaxed);
                assert!(check(slots.as_ptr(), &prev, &format!("view ret at {at}")));
            }

            // Near-miss non-token words: must ignore w1 and only compare prev against 0.
            for &nw0 in &near_miss_w0_cases {
                write(&slots, at, [nw0, w1, 0, 0]);
                prev[at].store(0, Ordering::Relaxed);
                assert!(!check(slots.as_ptr(), &prev, &format!("miss0 at {at}")));
                prev[at].store(w1, Ordering::Relaxed);
                assert!(check(slots.as_ptr(), &prev, &format!("miss_prev at {at}")));
                prev[at].store(RETIRED_LAST_SYNCED_SENTINEL, Ordering::Relaxed);
                assert!(check(slots.as_ptr(), &prev, &format!("miss_ret at {at}")));
            }
        }

        // Unaligned (8-byte-aligned, non-16/32-byte-aligned) base pointer + randomized stress.
        let raw: Vec<AtomicU64> = (0..1 + 4 * BLOCK_SLOTS)
            .map(|_| AtomicU64::new(0))
            .collect();
        // SAFETY: `raw` holds `1 + 4 * BLOCK_SLOTS` elements, so offset 1 covers `BLOCK_SLOTS`
        // contiguous, 8-byte-aligned `[AtomicU64; 4]` slots.
        let misaligned = unsafe { raw.as_ptr().add(1).cast::<[AtomicU64; 4]>() };
        let mut seed = 0x517C_C1B7_2722_0A95u64;
        let mut saw_true = false;
        let mut saw_false = false;
        for round in 0..500 {
            let prev: [AtomicU64; BLOCK_SLOTS] = std::array::from_fn(|_| AtomicU64::new(0));
            let force_match = round % 2 == 0;
            for at in 0..BLOCK_SLOTS {
                let (words, id, kept) = random_slot_words(&mut seed);
                let word_base = 1 + at * 4;
                for k in [3, 2, 1] {
                    raw[word_base + k].store(words[k], Ordering::Relaxed);
                }
                raw[word_base].store(words[0], Ordering::Release);
                let p = if force_match {
                    if is_token_word(words[0]) { words[1] } else { 0 }
                } else {
                    random_prev_word(&mut seed, id, kept)
                };
                prev[at].store(p, Ordering::Relaxed);
            }
            if check(misaligned, &prev, &format!("stress round {round}")) {
                saw_true = true;
            } else {
                saw_false = true;
            }
        }
        assert!(saw_true && saw_false, "stress must exercise both outcomes");
    }

    #[test]
    fn block_differs_tail_matches_slot_diff_for_all_lengths() {
        use super::super::view_token::TAG;

        let tok = token(42);
        let mut torn = tok;
        torn[2] ^= 1;
        let view_w0 = 0x1234_5678_0000 | TAG;

        for len in 0..BLOCK_SLOTS {
            let slots = zeroed(len);
            let prev: Vec<AtomicU64> = (0..len).map(|_| AtomicU64::new(0)).collect();
            // Empty tail must return false.
            assert!(
                !unsafe { block_differs_tail(slots.as_ptr(), &prev) },
                "len={len} empty"
            );
            if len == 0 {
                continue;
            }
            // Non-token junk with zero prev must return false.
            for at in 0..len {
                write(&slots, at, [0xDEAD_BEEF, tok[1], 0, 0]);
            }
            assert!(
                !unsafe { block_differs_tail(slots.as_ptr(), &prev) },
                "len={len} junk"
            );

            // Check every position in the tail with torn write, unchanged token, view tag, and
            // retired sentinel against `slot_diff`.
            for pos in [0, len / 2, len - 1] {
                for &(words, p) in &[
                    (tok, 0u64),
                    (tok, tok[1]),
                    (torn, 0u64),
                    ([view_w0, tok[1], 0, 0], 0u64),
                    ([view_w0, tok[1], 0, 0], tok[1]),
                    ([0; 4], RETIRED_LAST_SYNCED_SENTINEL),
                ] {
                    write(&slots, pos, words);
                    prev[pos].store(p, Ordering::Relaxed);
                    let expected =
                        (0..len).fold(0u64, |acc, i| acc | slot_diff(&slots[i], &prev[i])) != 0;
                    let actual = unsafe { block_differs_tail(slots.as_ptr(), &prev) };
                    assert_eq!(actual, expected, "len={len} pos={pos} prev={p:#x}");
                    write(&slots, pos, [0xDEAD_BEEF, tok[1], 0, 0]);
                    prev[pos].store(0, Ordering::Relaxed);
                }
            }
        }
    }
}
