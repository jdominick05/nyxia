//! Sharded slab table for guest virtual-memory range pins.
//!
//! # Lock Order
//!
//! 1. `KernelContext::virtual_memory` (`RwLock` read or write) always precedes any
//!    `PinShard::slab` `Mutex`.
//! 2. At most one `PinShard::slab` `Mutex` is held at a time; cross-shard scans visit shards
//!    in index order `0..SHARD_COUNT`, unlocking each shard before locking the next.
//! 3. `VirtualRangePin::drop` locks only its own `PinShard::slab` and never touches
//!    `virtual_memory`.
//!
//! # Concurrency and Memory Ordering
//!
//! - Pin creation holds `virtual_memory.read()` across both page-state validation and shard
//!   insertion (`PinShard::slab` lock + `live_count.store(..., Ordering::Release)`).
//! - Any mutation that frees, decommits, unmaps, or revokes protection holds
//!   `virtual_memory.write()`, excluding all concurrent pin creations and ordering every prior
//!   pin insertion before the mutator's scan via the `RwLock` release/acquire edge.
//! - While `virtual_memory.write()` is held, other threads may still drop live pins on their
//!   own shards. `PinShard::live_count` is written only under `PinShard::slab` with
//!   `Ordering::Release` and read by mutators with `Ordering::Acquire` before skipping an empty
//!   shard:
//!   - A pin inserted before `virtual_memory.write()` happened-before the `RwLock` read-unlock,
//!     which synchronizes-with `virtual_memory.write()`, so the mutator cannot read `0` unless
//!     that pin (and every other pin in the shard) has already been dropped.
//!   - When a mutator reads `0` with `Ordering::Acquire`, that load synchronizes-with the
//!     `Ordering::Release` store that dropped the last live pin in that shard (and, via the
//!     shard `Mutex`, every earlier drop in that shard), guaranteeing all guest memory accesses
//!     under those pins happened-before the OS unmap/decommit/protect.
//!   - When a mutator reads non-zero, it locks `PinShard::slab` (`Acquire`), synchronizing with
//!     any concurrent drop on that shard, and checks exact `[start, end)` byte ranges.

use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use nyxia_os::current_thread_id;

/// Power-of-two shard count; sequential thread IDs map without collision up to this count.
const SHARD_COUNT: usize = 32;

/// Intrusive free-list terminator (`slots.len()` is always far below `usize::MAX`).
const EMPTY_FREE: usize = usize::MAX;

const _: () = {
    assert!(SHARD_COUNT.is_power_of_two());
};

#[derive(Debug, Clone, Copy)]
struct PinEntry {
    start: NonZeroUsize,
    end: usize,
    writable: bool,
    import: bool,
}

#[derive(Debug, Clone, Copy)]
enum PinSlot {
    Occupied(PinEntry),
    Vacant { next_free: usize },
}

#[derive(Debug)]
struct PinSlab {
    slots: Vec<PinSlot>,
    free_head: usize,
    live: usize,
    writable_live: usize,
    import_live: usize,
    #[cfg(test)]
    pins_taken: u64,
}

impl PinSlab {
    const fn new() -> Self {
        Self {
            slots: Vec::new(),
            free_head: EMPTY_FREE,
            live: 0,
            writable_live: 0,
            import_live: 0,
            #[cfg(test)]
            pins_taken: 0,
        }
    }

    fn insert_entry(&mut self, entry: PinEntry) -> usize {
        debug_assert!(entry.start.get() < entry.end);
        let slot = match self.slots.get(self.free_head).copied() {
            Some(PinSlot::Vacant { next_free }) => {
                let idx = self.free_head;
                self.free_head = next_free;
                self.slots[idx] = PinSlot::Occupied(entry);
                idx
            }
            Some(PinSlot::Occupied(_)) | None => {
                debug_assert_eq!(self.free_head, EMPTY_FREE);
                self.free_head = EMPTY_FREE;
                let idx = self.slots.len();
                self.slots.push(PinSlot::Occupied(entry));
                idx
            }
        };
        self.live += 1;
        if entry.writable {
            self.writable_live += 1;
        }
        if entry.import {
            self.import_live += 1;
        }
        #[cfg(test)]
        {
            self.pins_taken = self.pins_taken.wrapping_add(1);
        }
        slot
    }

    fn remove_slot(&mut self, slot: usize) {
        let Some(entry) = self.slots.get(slot).copied().and_then(|s| match s {
            PinSlot::Occupied(entry) => Some(entry),
            PinSlot::Vacant { .. } => None,
        }) else {
            debug_assert!(false, "pin slot {slot} was out of bounds or vacant");
            return;
        };
        self.slots[slot] = PinSlot::Vacant {
            next_free: self.free_head,
        };
        self.free_head = slot;
        self.live -= 1;
        if entry.writable {
            self.writable_live -= 1;
        }
        if entry.import {
            self.import_live -= 1;
        }
    }

    fn reset_if_empty(&mut self) {
        if self.live == 0 {
            debug_assert_eq!(self.writable_live, 0);
            debug_assert_eq!(self.import_live, 0);
            self.slots.clear();
            self.free_head = EMPTY_FREE;
        }
    }
}

/// One cache-line-isolated shard of the pin table.
///
/// Aligned to 128 bytes to prevent false sharing on both 64-byte (x86-64) and 128-byte (ARM64)
/// cache lines, and individually wrapped in `Arc` so each shard keeps its own reference-count
/// cache line.
#[repr(align(128))]
#[derive(Debug)]
struct PinShard {
    live_count: AtomicUsize,
    slab: Mutex<PinSlab>,
}

impl PinShard {
    const fn new() -> Self {
        Self {
            live_count: AtomicUsize::new(0),
            slab: Mutex::new(PinSlab::new()),
        }
    }

    fn insert(&self, entry: PinEntry) -> usize {
        let mut slab = self.slab.lock().unwrap_or_else(|e| e.into_inner());
        let slot = slab.insert_entry(entry);
        self.live_count.store(slab.live, Ordering::Release);
        slot
    }

    fn insert_batch(
        &self,
        entries: &[(NonZeroUsize, usize)],
        writable: bool,
        import: bool,
    ) -> Vec<usize> {
        if entries.is_empty() {
            return Vec::new();
        }
        let mut slab = self.slab.lock().unwrap_or_else(|e| e.into_inner());
        let mut slots = Vec::with_capacity(entries.len());
        for &(start, end) in entries {
            slots.push(slab.insert_entry(PinEntry {
                start,
                end,
                writable,
                import,
            }));
        }
        self.live_count.store(slab.live, Ordering::Release);
        slots
    }

    fn remove(&self, slot: usize) {
        let mut slab = self.slab.lock().unwrap_or_else(|e| e.into_inner());
        slab.remove_slot(slot);
        slab.reset_if_empty();
        self.live_count.store(slab.live, Ordering::Release);
    }

    fn remove_batch(&self, slots: &[usize]) {
        if slots.is_empty() {
            return;
        }
        let mut slab = self.slab.lock().unwrap_or_else(|e| e.into_inner());
        for &slot in slots {
            slab.remove_slot(slot);
        }
        slab.reset_if_empty();
        self.live_count.store(slab.live, Ordering::Release);
    }
}

/// Result of checking a release or decommit range against all live pins in a single scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PinOverlap {
    /// No live pin overlaps the range.
    None,
    /// At least one non-import live pin overlaps the range, and no import pin does.
    Other,
    /// At least one live import pin overlaps the range.
    Import,
}

#[derive(Debug)]
pub(super) struct PinTable {
    shards: [Arc<PinShard>; SHARD_COUNT],
}

impl Default for PinTable {
    fn default() -> Self {
        Self::new()
    }
}

impl PinTable {
    pub(super) fn new() -> Self {
        Self {
            shards: std::array::from_fn(|_| Arc::new(PinShard::new())),
        }
    }

    #[inline]
    fn current_shard(&self) -> &Arc<PinShard> {
        let idx = (current_thread_id() as usize) & (SHARD_COUNT - 1);
        &self.shards[idx]
    }

    /// Insert a live pin for `[start, end)` into the calling thread's shard.
    ///
    /// Callers must hold `virtual_memory` (for reading or writing) across both page-state
    /// validation and this insertion.
    pub(super) fn insert(
        &self,
        start: NonZeroUsize,
        end: usize,
        writable: bool,
        import: bool,
    ) -> VirtualRangePin {
        let shard = self.current_shard();
        let slot = shard.insert(PinEntry {
            start,
            end,
            writable,
            import,
        });
        VirtualRangePin {
            shard: Arc::clone(shard),
            slot,
        }
    }

    /// Insert live pins for every `[start, end)` entry in `entries` into the calling thread's
    /// shard under a single `PinShard::slab` lock.
    ///
    /// Callers must hold `virtual_memory` (for reading or writing) across both page-state
    /// validation and this insertion.
    pub(super) fn insert_batch(
        &self,
        entries: &[(NonZeroUsize, usize)],
        writable: bool,
        import: bool,
    ) -> VirtualRangePinBatch {
        if entries.is_empty() {
            return VirtualRangePinBatch::empty();
        }
        let shard = self.current_shard();
        let slots = shard.insert_batch(entries, writable, import);
        VirtualRangePinBatch {
            shard: Some(Arc::clone(shard)),
            slots,
        }
    }

    /// Return `true` if any live pin in any shard overlaps `[start, end)`.
    ///
    /// Callers must hold `virtual_memory` for writing.
    pub(super) fn has_overlapping_pin(&self, start: usize, end: usize) -> bool {
        if start >= end {
            return false;
        }
        for shard in &self.shards {
            if shard.live_count.load(Ordering::Acquire) == 0 {
                continue;
            }
            let slab = shard.slab.lock().unwrap_or_else(|e| e.into_inner());
            if slab.live == 0 {
                continue;
            }
            for slot in &slab.slots {
                if let PinSlot::Occupied(pin) = slot
                    && start < pin.end
                    && pin.start.get() < end
                {
                    return true;
                }
            }
        }
        false
    }

    /// Return `true` if any live writable pin in any shard overlaps `[start, end)`.
    ///
    /// Callers must hold `virtual_memory` for writing.
    pub(super) fn has_overlapping_writable_pin(&self, start: usize, end: usize) -> bool {
        if start >= end {
            return false;
        }
        for shard in &self.shards {
            if shard.live_count.load(Ordering::Acquire) == 0 {
                continue;
            }
            let slab = shard.slab.lock().unwrap_or_else(|e| e.into_inner());
            if slab.writable_live == 0 {
                continue;
            }
            for slot in &slab.slots {
                if let PinSlot::Occupied(pin) = slot
                    && pin.writable
                    && start < pin.end
                    && pin.start.get() < end
                {
                    return true;
                }
            }
        }
        false
    }

    /// Check `[start, end)` against all shards in one pass, classifying any overlap as
    /// import-pinned vs non-import for `GuestMemoryLedger` accounting.
    ///
    /// Callers must hold `virtual_memory` for writing.
    pub(super) fn check_overlap_for_free(&self, start: usize, end: usize) -> PinOverlap {
        if start >= end {
            return PinOverlap::None;
        }
        let mut found_other = false;
        for shard in &self.shards {
            if shard.live_count.load(Ordering::Acquire) == 0 {
                continue;
            }
            let slab = shard.slab.lock().unwrap_or_else(|e| e.into_inner());
            if slab.live == 0 || (found_other && slab.import_live == 0) {
                continue;
            }
            for slot in &slab.slots {
                if let PinSlot::Occupied(pin) = slot
                    && start < pin.end
                    && pin.start.get() < end
                {
                    if pin.import {
                        return PinOverlap::Import;
                    }
                    found_other = true;
                    if slab.import_live == 0 {
                        break;
                    }
                }
            }
        }
        if found_other {
            PinOverlap::Other
        } else {
            PinOverlap::None
        }
    }

    /// Total pins ever inserted into this table (test-only counter for `virtual_pins_taken`).
    #[cfg(test)]
    pub(super) fn pins_taken(&self) -> u64 {
        let mut total = 0u64;
        for shard in &self.shards {
            let slab = shard.slab.lock().unwrap_or_else(|e| e.into_inner());
            total = total.wrapping_add(slab.pins_taken);
        }
        total
    }
}

/// Lifetime guard pinning a committed, CPU-readable guest virtual-memory range against
/// `VirtualFree(MEM_DECOMMIT | MEM_RELEASE)` and `VirtualProtect` calls that revoke readability.
pub struct VirtualRangePin {
    shard: Arc<PinShard>,
    slot: usize,
}

impl Drop for VirtualRangePin {
    fn drop(&mut self) {
        self.shard.remove(self.slot);
    }
}

/// Lifetime guard pinning a batch of committed, CPU-readable guest virtual-memory ranges
/// inserted under a single `PinShard::slab` lock and released together in one lock on drop.
///
/// An empty batch carries no shard reference and performs zero locks on drop.
pub struct VirtualRangePinBatch {
    shard: Option<Arc<PinShard>>,
    slots: Vec<usize>,
}

impl VirtualRangePinBatch {
    /// Construct an empty batch pin guard that touches no shard lock or refcount on drop.
    pub(super) const fn empty() -> Self {
        Self {
            shard: None,
            slots: Vec::new(),
        }
    }
}

impl Drop for VirtualRangePinBatch {
    fn drop(&mut self) {
        if let Some(shard) = &self.shard
            && !self.slots.is_empty()
        {
            shard.remove_batch(&self.slots);
        }
    }
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<VirtualRangePin>();
    assert_send_sync::<VirtualRangePinBatch>();
};

#[cfg(test)]
mod tests {
    use super::*;

    fn nz(addr: usize) -> NonZeroUsize {
        NonZeroUsize::new(addr).expect("non-zero test address")
    }

    #[test]
    fn slab_reuses_freed_slots_and_resets_when_empty() {
        let table = PinTable::new();
        let shard = Arc::clone(table.current_shard());

        let p0 = table.insert(nz(0x1000), 0x2000, false, false);
        let p1 = table.insert(nz(0x2000), 0x3000, true, false);
        let p2 = table.insert(nz(0x3000), 0x4000, false, true);
        assert_eq!((p0.slot, p1.slot, p2.slot), (0, 1, 2));
        assert_eq!(shard.live_count.load(Ordering::Acquire), 3);
        assert_eq!(table.pins_taken(), 3);

        // Dropping the middle slot pushes it onto the free list for O(1) reuse.
        drop(p1);
        assert_eq!(shard.live_count.load(Ordering::Acquire), 2);
        {
            let slab = shard.slab.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(slab.slots.len(), 3);
            assert_eq!(slab.live, 2);
            assert_eq!(slab.writable_live, 0);
            assert_eq!(slab.import_live, 1);
        }

        let p3 = table.insert(nz(0x4000), 0x5000, true, false);
        assert_eq!(p3.slot, 1, "freed slot must be reused without growing slab");
        assert_eq!(table.pins_taken(), 4);
        {
            let slab = shard.slab.lock().unwrap_or_else(|e| e.into_inner());
            assert_eq!(slab.slots.len(), 3);
            assert_eq!(slab.live, 3);
            assert_eq!(slab.writable_live, 1);
            assert_eq!(slab.import_live, 1);
        }

        drop(p0);
        drop(p2);
        drop(p3);
        assert_eq!(shard.live_count.load(Ordering::Acquire), 0);
        {
            let slab = shard.slab.lock().unwrap_or_else(|e| e.into_inner());
            assert!(slab.slots.is_empty());
            assert_eq!(slab.free_head, EMPTY_FREE);
            assert_eq!(slab.live, 0);
            assert_eq!(slab.writable_live, 0);
            assert_eq!(slab.import_live, 0);
        }

        let p4 = table.insert(nz(0x5000), 0x6000, false, false);
        assert_eq!(p4.slot, 0);
        assert_eq!(table.pins_taken(), 5);
        drop(p4);
    }

    #[test]
    fn overlap_checks_enforce_exact_byte_ranges_and_flags() {
        let table = PinTable::new();
        let ro = table.insert(nz(0x1100), 0x1200, false, false);
        let rw = table.insert(nz(0x1200), 0x1300, true, false);
        let imp = table.insert(nz(0x1300), 0x1400, false, true);

        // Adjacent ranges before and after do not overlap.
        assert!(!table.has_overlapping_pin(0x1000, 0x1100));
        assert!(!table.has_overlapping_pin(0x1400, 0x1500));
        assert_eq!(
            table.check_overlap_for_free(0x1000, 0x1100),
            PinOverlap::None
        );
        assert_eq!(
            table.check_overlap_for_free(0x1400, 0x1500),
            PinOverlap::None
        );

        // Empty and inverted intervals never report an overlap.
        assert!(!table.has_overlapping_pin(0x1150, 0x1150));
        assert!(!table.has_overlapping_pin(0x1200, 0x1100));
        assert!(!table.has_overlapping_writable_pin(0x1250, 0x1250));
        assert_eq!(
            table.check_overlap_for_free(0x1150, 0x1150),
            PinOverlap::None
        );

        // Exact single-byte boundary overlaps.
        assert!(table.has_overlapping_pin(0x10FF, 0x1101));
        assert!(!table.has_overlapping_writable_pin(0x10FF, 0x1200));
        assert!(table.has_overlapping_writable_pin(0x11FF, 0x1201));
        assert_eq!(
            table.check_overlap_for_free(0x1100, 0x1300),
            PinOverlap::Other
        );
        // Overlapping both transient and import reports Import.
        assert_eq!(
            table.check_overlap_for_free(0x1150, 0x1350),
            PinOverlap::Import
        );

        drop(imp);
        assert_eq!(
            table.check_overlap_for_free(0x1150, 0x1350),
            PinOverlap::Other
        );

        drop(rw);
        assert!(!table.has_overlapping_writable_pin(0x1000, 0x2000));
        assert!(table.has_overlapping_pin(0x1100, 0x1200));

        drop(ro);
        assert!(!table.has_overlapping_pin(0x1000, 0x2000));
        assert_eq!(
            table.check_overlap_for_free(0x1000, 0x2000),
            PinOverlap::None
        );
    }

    #[test]
    fn cross_thread_drop_and_cross_shard_import_precedence() {
        let table = Arc::new(PinTable::new());

        let t1 = Arc::clone(&table);
        let other_pin = std::thread::spawn(move || t1.insert(nz(0x2000), 0x3000, false, false))
            .join()
            .expect("spawn other pin");
        let t2 = Arc::clone(&table);
        let import_pin = std::thread::spawn(move || t2.insert(nz(0x2000), 0x3000, false, true))
            .join()
            .expect("spawn import pin");

        // Both pins live on worker threads' shards and must both be visible from this thread.
        assert!(table.has_overlapping_pin(0x2800, 0x2801));
        assert_eq!(
            table.check_overlap_for_free(0x2000, 0x3000),
            PinOverlap::Import
        );

        // Drop each pin on a fresh thread that did not create it.
        std::thread::spawn(move || drop(import_pin))
            .join()
            .expect("drop import pin");
        assert_eq!(
            table.check_overlap_for_free(0x2000, 0x3000),
            PinOverlap::Other
        );

        std::thread::spawn(move || drop(other_pin))
            .join()
            .expect("drop other pin");
        assert_eq!(
            table.check_overlap_for_free(0x2000, 0x3000),
            PinOverlap::None
        );
        assert!(
            table
                .shards
                .iter()
                .all(|s| s.live_count.load(Ordering::Acquire) == 0)
        );
    }

    #[test]
    fn batch_insert_and_drop_reuses_slots_and_resets_when_empty() {
        let table = PinTable::new();
        let shard = Arc::clone(table.current_shard());

        // Empty batch holds no shard reference and performs no lock on drop.
        let empty = table.insert_batch(&[], false, false);
        assert!(empty.shard.is_none());
        assert!(empty.slots.is_empty());
        assert_eq!(table.pins_taken(), 0);
        drop(empty);

        let single = table.insert(nz(0x1000), 0x2000, false, false);
        let batch = table.insert_batch(&[(nz(0x2000), 0x3000), (nz(0x3000), 0x4000)], false, false);
        assert_eq!(batch.slots, vec![1, 2]);
        assert_eq!(shard.live_count.load(Ordering::Acquire), 3);
        assert_eq!(table.pins_taken(), 3);
        assert!(table.has_overlapping_pin(0x2500, 0x2501));
        assert!(table.has_overlapping_pin(0x3500, 0x3501));

        // Dropping the batch frees both slots onto the free list while keeping `single`.
        drop(batch);
        assert_eq!(shard.live_count.load(Ordering::Acquire), 1);
        assert!(!table.has_overlapping_pin(0x2500, 0x2501));
        assert!(table.has_overlapping_pin(0x1500, 0x1501));

        let reused = table.insert_batch(&[(nz(0x4000), 0x5000), (nz(0x5000), 0x6000)], true, true);
        assert_eq!(reused.slots, vec![2, 1]);
        assert_eq!(shard.live_count.load(Ordering::Acquire), 3);
        assert_eq!(table.pins_taken(), 5);
        assert_eq!(
            table.check_overlap_for_free(0x4500, 0x4501),
            PinOverlap::Import
        );
        assert!(table.has_overlapping_writable_pin(0x5500, 0x5501));

        drop(reused);
        drop(single);
        assert_eq!(shard.live_count.load(Ordering::Acquire), 0);
        let slab = shard.slab.lock().unwrap_or_else(|e| e.into_inner());
        assert!(slab.slots.is_empty());
        assert_eq!(slab.free_head, EMPTY_FREE);
        assert_eq!(slab.live, 0);
        assert_eq!(slab.writable_live, 0);
        assert_eq!(slab.import_live, 0);
    }
}
