//! Lock-free written-slot tracking for host-backed descriptor heaps.
//!
//! `ensure_table_ranges_written` runs on recording threads before binding a descriptor table so
//! never-written slots receive a valid null descriptor on the host. Once every slot in a heap—or
//! every slot in the bound table range—is already populated, [`WrittenSlotTracker`] answers that
//! check with atomic loads only, avoiding `HeapEntry::slots` lock contention across recording
//! threads.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use super::MAX_DESCRIPTOR_HEAP_DESCRIPTORS;

/// Compute the bitmask covering bits `lo_bit..hi_bit` within one 64-bit word
/// (`0 <= lo_bit < hi_bit <= 64`).
#[inline]
const fn word_bit_mask(lo_bit: u32, hi_bit: u32) -> u64 {
    let width = hi_bit - lo_bit;
    let ones = if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    };
    ones << lo_bit
}

#[repr(align(128))]
struct CacheAlignedAtomicU64(AtomicU64);

/// Process-wide monotonic counter bumped whenever a previously written host descriptor slot is
/// overwritten back to [`crate::heap::CpuDescriptorSlot::Empty`] (for example via
/// `CopyDescriptors` from an unwritten staging slot).
///
/// Cache-line aligned (`128` bytes to cover both x86-64 64 B and ARM64 128 B lines) so it never
/// false-shares with neighboring `.bss` statics. Read-mostly outside the rare re-empty path:
/// command-list flushes compare a per-phase cached epoch against one `Acquire` load of this
/// counter to detect whether any unchanged bound descriptor table needs
/// `ensure_table_ranges_written` re-run without walking bound tables on steady-state
/// draws/dispatches.
static EMPTY_SLOT_EPOCH: CacheAlignedAtomicU64 = CacheAlignedAtomicU64(AtomicU64::new(0));

/// Lock-free bitmap and unwritten-slot counter for one host-backed descriptor heap.
///
/// Bit `i` in `words[i / 64]` is `1` only after slot `i` has been written to the host (with
/// `host.descriptors_written` notified) and `HeapEntry::slots[i]` is non-`Empty`.
/// `unwritten_count` tracks the exact number of `0` bits in `0..tracked_slots` (or `1` when
/// tracking is disabled because `num_descriptors` exceeded `MAX_DESCRIPTOR_HEAP_DESCRIPTORS`).
///
/// # Locking and Memory Ordering (x86-64 and ARM64)
///
/// - **Writers**:
///   - `mark_written_slot` and `mark_written_range` MUST hold `HeapEntry::slots` (read or write
///     lock) and run only after the host descriptor write and `slots` mirror update have
///     completed. Multiple threads may call them concurrently under `slots.read()`.
///   - `mark_empty_slot` MUST hold `HeapEntry::slots.write()`, which is mutually exclusive with
///     all `mark_written_*` and `mark_empty_slot` calls.
/// - **Order between `words`, `unwritten_count`, and `EMPTY_SLOT_EPOCH`**:
///   - On `0 -> 1` (`mark_written_*`): set bit(s) in `words` via `fetch_or(..., Ordering::AcqRel)`
///     FIRST, then subtract `(mask & !prev).count_ones()` from `unwritten_count` via
///     `fetch_sub(..., Ordering::AcqRel)`. Each `0 -> 1` transition is counted once even under
///     concurrent `slots.read()` holders, and `unwritten_count` can reach `0` only after every
///     bit in `0..tracked_slots` is `1`.
///   - On `1 -> 0` (`mark_empty_slot`, exclusive under `slots.write()`): test whether the bit is
///     currently `1`; if so, increment `unwritten_count` via `fetch_add(1, Ordering::AcqRel)`
///     FIRST, clear the bit via `fetch_and(!bit, Ordering::AcqRel)`, and FINALLY bump
///     `EMPTY_SLOT_EPOCH` via `fetch_add(1, Ordering::AcqRel)`. Because `slots.write()` excludes
///     concurrent bit mutations, no lock-free reader can observe `unwritten_count == 0` after a
///     bit has been cleared, and any reader observing the bumped `EMPTY_SLOT_EPOCH` with
///     `Ordering::Acquire` happens-after both the bitmap clear and `slots[slot] = Empty`.
/// - **Lock-free readers** (`all_written`, `range_all_written`, `empty_slot_epoch`):
///   - Load `unwritten_count` with `Ordering::Acquire`. Seeing `0` synchronizes with the `AcqRel`
///     RMW chain on `unwritten_count` and thus transitively happens-after every preceding
///     `words[w].fetch_or(..., Ordering::AcqRel)` and every host descriptor write.
///   - Otherwise load each covering word in `words` with `Ordering::Acquire`; seeing all range
///     bits set synchronizes with the `AcqRel` RMW chain on each word and happens-after every
///     slot write in that range.
///   - Load `EMPTY_SLOT_EPOCH` with `Ordering::Acquire` before checking bound tables, and store
///     only that pre-check snapshot so concurrent re-empties during a check remain visible to the
///     next draw/dispatch.
#[derive(Debug)]
pub(crate) struct WrittenSlotTracker {
    tracked_slots: u32,
    unwritten_count: AtomicU32,
    words: Box<[AtomicU64]>,
}

impl WrittenSlotTracker {
    /// Allocate a tracker for `total_slots` slots, all initially marked unwritten (`0`).
    ///
    /// If `total_slots > MAX_DESCRIPTOR_HEAP_DESCRIPTORS` (only reachable from synthetic tests),
    /// tracking stays disabled so callers fall back to locking `HeapEntry::slots`.
    pub(crate) fn new(total_slots: u32) -> Self {
        if total_slots == 0 {
            return Self {
                tracked_slots: 0,
                unwritten_count: AtomicU32::new(0),
                words: Box::default(),
            };
        }
        if total_slots > MAX_DESCRIPTOR_HEAP_DESCRIPTORS {
            return Self {
                tracked_slots: 0,
                unwritten_count: AtomicU32::new(1),
                words: Box::default(),
            };
        }
        let word_count = (total_slots as usize).div_ceil(64);
        let mut words = Vec::with_capacity(word_count);
        words.resize_with(word_count, || AtomicU64::new(0));
        Self {
            tracked_slots: total_slots,
            unwritten_count: AtomicU32::new(total_slots),
            words: words.into_boxed_slice(),
        }
    }

    /// Monotonic epoch bumped whenever a written host descriptor slot is overwritten back to
    /// `Empty`.
    #[inline]
    pub(crate) fn empty_slot_epoch() -> u64 {
        EMPTY_SLOT_EPOCH.0.load(Ordering::Acquire)
    }

    /// Single-load fast check: `true` when every slot in the heap is proven written.
    #[inline]
    pub(crate) fn all_written(&self) -> bool {
        self.unwritten_count.load(Ordering::Acquire) == 0
    }

    /// Lock-free fast check: `true` when every slot in `[first, first + count)` is proven
    /// written to the host and non-`Empty`.
    #[inline]
    pub(crate) fn range_all_written(&self, first: u32, count: u32) -> bool {
        if count == 0 {
            return true;
        }
        if self.all_written() {
            return true;
        }
        let Some(end) = first.checked_add(count) else {
            return false;
        };
        if end > self.tracked_slots {
            return false;
        }
        let first_word = (first / 64) as usize;
        let last_word = ((end - 1) / 64) as usize;
        for w in first_word..=last_word {
            let lo_bit = if w == first_word { first % 64 } else { 0 };
            let hi_bit = if w == last_word {
                let rem = end % 64;
                if rem == 0 { 64 } else { rem }
            } else {
                64
            };
            let mask = word_bit_mask(lo_bit, hi_bit);
            if (self.words[w].load(Ordering::Acquire) & mask) != mask {
                return false;
            }
        }
        true
    }

    /// Mark one slot as written to the host and non-`Empty`.
    ///
    /// Caller MUST hold `HeapEntry::slots` (read or write lock).
    #[inline]
    pub(crate) fn mark_written_slot(&self, slot: u32) {
        if slot >= self.tracked_slots {
            return;
        }
        let w = (slot / 64) as usize;
        let bit = 1u64 << (slot % 64);
        // Avoid dirtying the shared bitmap cache line when overwriting an already-written slot.
        if (self.words[w].load(Ordering::Acquire) & bit) != 0 {
            return;
        }
        let prev = self.words[w].fetch_or(bit, Ordering::AcqRel);
        if (prev & bit) == 0 {
            self.unwritten_count.fetch_sub(1, Ordering::AcqRel);
        }
    }

    /// Mark `[first, first + count)` as written to the host and non-`Empty`.
    ///
    /// Caller MUST hold `HeapEntry::slots` (read or write lock).
    pub(crate) fn mark_written_range(&self, first: u32, count: u32) {
        if count == 0 || first >= self.tracked_slots {
            return;
        }
        let end = first.saturating_add(count).min(self.tracked_slots);
        if end <= first {
            return;
        }
        let first_word = (first / 64) as usize;
        let last_word = ((end - 1) / 64) as usize;
        let mut newly_set = 0u32;
        for w in first_word..=last_word {
            let lo_bit = if w == first_word { first % 64 } else { 0 };
            let hi_bit = if w == last_word {
                let rem = end % 64;
                if rem == 0 { 64 } else { rem }
            } else {
                64
            };
            let mask = word_bit_mask(lo_bit, hi_bit);
            if (self.words[w].load(Ordering::Acquire) & mask) == mask {
                continue;
            }
            let prev = self.words[w].fetch_or(mask, Ordering::AcqRel);
            newly_set += (mask & !prev).count_ones();
        }
        if newly_set > 0 {
            self.unwritten_count.fetch_sub(newly_set, Ordering::AcqRel);
        }
    }

    /// Mark one slot as unwritten (`CpuDescriptorSlot::Empty`).
    ///
    /// Caller MUST hold `HeapEntry::slots.write()`.
    #[inline]
    pub(crate) fn mark_empty_slot(&self, slot: u32) {
        if self.tracked_slots == 0 {
            // Tracking is disabled for oversized synthetic heaps (`> MAX_DESCRIPTOR_HEAP_DESCRIPTORS`,
            // distinguished from 0-slot heaps by `unwritten_count != 0`): notify readers so
            // unchanged bound tables re-scan `HeapEntry::slots`.
            if self.unwritten_count.load(Ordering::Relaxed) != 0 {
                EMPTY_SLOT_EPOCH.0.fetch_add(1, Ordering::AcqRel);
            }
            return;
        }
        if slot >= self.tracked_slots {
            return;
        }
        let w = (slot / 64) as usize;
        let bit = 1u64 << (slot % 64);
        // Under exclusive `slots.write()`, no other thread can mutate `self.words[w]`.
        // Increment `unwritten_count` BEFORE clearing the bit so lock-free readers never see
        // `all_written() == true` after a bit becomes `0`, then bump `EMPTY_SLOT_EPOCH` AFTER
        // the bit is cleared so `Acquire` readers observing the new epoch happen-after the clear.
        if (self.words[w].load(Ordering::Relaxed) & bit) != 0 {
            self.unwritten_count.fetch_add(1, Ordering::AcqRel);
            self.words[w].fetch_and(!bit, Ordering::AcqRel);
            EMPTY_SLOT_EPOCH.0.fetch_add(1, Ordering::AcqRel);
        }
    }

    /// Current unwritten slot count (for unit tests).
    #[cfg(test)]
    pub(crate) fn unwritten_count(&self) -> u32 {
        self.unwritten_count.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracks_single_word_and_cross_word_ranges_and_re_emptying() {
        let tracker = WrittenSlotTracker::new(130);
        assert!(!tracker.all_written());
        assert_eq!(tracker.unwritten_count(), 130);
        assert!(tracker.range_all_written(0, 0));
        assert!(!tracker.range_all_written(0, 1));
        assert!(!tracker.range_all_written(63, 2));

        // Cross-word range [60..70)
        tracker.mark_written_range(60, 10);
        assert_eq!(tracker.unwritten_count(), 120);
        assert!(tracker.range_all_written(60, 10));
        assert!(tracker.range_all_written(63, 2));
        assert!(!tracker.range_all_written(59, 11));
        assert!(!tracker.range_all_written(60, 11));
        assert!(!tracker.all_written());

        // Overlapping re-mark must not double-decrement `unwritten_count`.
        tracker.mark_written_range(62, 6);
        tracker.mark_written_slot(64);
        assert_eq!(tracker.unwritten_count(), 120);

        // Mark remaining slots -> `all_written` becomes true.
        tracker.mark_written_range(0, 60);
        tracker.mark_written_range(70, 60);
        assert_eq!(tracker.unwritten_count(), 0);
        assert!(tracker.all_written());
        assert!(tracker.range_all_written(0, 130));

        // Re-emptying one slot clears `all_written`, invalidates covering ranges, and bumps
        // `empty_slot_epoch`.
        let epoch_before = WrittenSlotTracker::empty_slot_epoch();
        tracker.mark_empty_slot(64);
        let epoch_after = WrittenSlotTracker::empty_slot_epoch();
        assert!(epoch_after > epoch_before);
        assert!(!tracker.all_written());
        assert_eq!(tracker.unwritten_count(), 1);
        assert!(!tracker.range_all_written(63, 2));
        assert!(!tracker.range_all_written(64, 1));
        assert!(tracker.range_all_written(0, 64));
        assert!(tracker.range_all_written(65, 65));

        // Re-emptying an already-empty slot is idempotent and does not bump `empty_slot_epoch`
        // (note another parallel test may still bump the process-global counter, so check that
        // unwritten_count stays 1; epoch monotonicity is asserted via `>=`).
        tracker.mark_empty_slot(64);
        assert_eq!(tracker.unwritten_count(), 1);
        assert!(WrittenSlotTracker::empty_slot_epoch() >= epoch_after);

        // Re-writing slot 64 restores `all_written`.
        tracker.mark_written_slot(64);
        assert_eq!(tracker.unwritten_count(), 0);
        assert!(tracker.all_written());
    }

    #[test]
    fn zero_and_oversized_heaps_are_safe() {
        let zero = WrittenSlotTracker::new(0);
        assert!(zero.all_written());
        assert!(zero.range_all_written(0, 0));

        let oversized = WrittenSlotTracker::new(MAX_DESCRIPTOR_HEAP_DESCRIPTORS + 1);
        assert!(!oversized.all_written());
        assert!(!oversized.range_all_written(0, 1));
        oversized.mark_written_range(0, 64);
        assert!(!oversized.all_written());
        assert!(!oversized.range_all_written(0, 1));
        let epoch_before = WrittenSlotTracker::empty_slot_epoch();
        oversized.mark_empty_slot(0);
        assert!(WrittenSlotTracker::empty_slot_epoch() > epoch_before);
    }
}
