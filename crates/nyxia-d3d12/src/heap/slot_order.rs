//! Keeps the writes to one descriptor slot in order, without holding up those to other slots.
//!
//! A write goes to the host first and to the heap's CPU mirror after it. Two writes of one slot
//! must not cross in between, or the mirror names what the host does not hold. The mirror's own
//! lock could keep them apart, but then the threads that record command lists would take turns
//! for every table they bind, host calls included.
//!
//! Lock order: `scrub_gate` -> [`SlotOrder`] -> `slots` -> the heap's side tables. The mirror is
//! never locked across a host call by someone who holds only some slots.

use std::sync::{Mutex, MutexGuard, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

/// Neighbouring slots are mostly written together, so they share a lock.
const SLOTS_PER_BLOCK: u32 = 64;
/// Blocks share locks too, this many of them; a bit of a `u64` stands for each.
const LOCKS: usize = u64::BITS as usize;

/// The write locks of a heap's slots.
#[derive(Debug)]
pub struct SlotOrder {
    /// Held shared by those who take `blocks`, and exclusively for all slots at once.
    all: RwLock<()>,
    blocks: [Mutex<()>; LOCKS],
}

impl Default for SlotOrder {
    fn default() -> Self {
        Self {
            all: RwLock::new(()),
            blocks: std::array::from_fn(|_| Mutex::new(())),
        }
    }
}

/// Some slots of a heap, held for writing.
#[must_use = "the slots are held only as long as this lives"]
pub(crate) struct SomeSlots<'a> {
    // Dropped in this order: stripe guards before the shared `all` lock.
    _blocks: [Option<MutexGuard<'a, ()>>; LOCKS],
    _shared: RwLockReadGuard<'a, ()>,
}

impl SlotOrder {
    /// Hold `slots` for writing. A thread asks once for all it needs of a heap, and for heaps in
    /// the order of their addresses if it needs several.
    pub(crate) fn some(&self, slots: impl Iterator<Item = u32>) -> SomeSlots<'_> {
        self.ranges(slots.map(|slot| (slot, 1)))
    }

    /// [`Self::some`] for ranges of a first slot and a count.
    pub(crate) fn ranges(&self, ranges: impl Iterator<Item = (u32, u32)>) -> SomeSlots<'_> {
        let wanted = ranges.fold(0u64, |wanted, (first, count)| {
            let last = first.saturating_add(count.saturating_sub(1)) / SLOTS_PER_BLOCK;
            let blocks = (first / SLOTS_PER_BLOCK..=last).take(LOCKS);
            blocks.fold(wanted, |wanted, block| {
                wanted | 1 << (block as usize % LOCKS)
            })
        });
        let shared = self.all.read().unwrap_or_else(PoisonError::into_inner);
        // Always from the first to the last, so that two callers cannot wait for each other.
        let mut blocks: [Option<MutexGuard<'_, ()>>; LOCKS] = [const { None }; LOCKS];
        let mut count = 0;
        let mut remaining = wanted;
        while remaining != 0 {
            let at = remaining.trailing_zeros() as usize;
            remaining &= remaining - 1;
            blocks[count] = Some(
                self.blocks[at]
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner),
            );
            count += 1;
        }
        SomeSlots {
            _blocks: blocks,
            _shared: shared,
        }
    }

    /// Hold every slot of the heap for writing.
    pub(crate) fn all(&self) -> RwLockWriteGuard<'_, ()> {
        self.all.write().unwrap_or_else(PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writers_of_different_blocks_do_not_wait_for_each_other() {
        let order = SlotOrder::default();
        let held = order.some([3, 5, 200].into_iter());
        let free = |slot: u32| {
            order.blocks[(slot / SLOTS_PER_BLOCK) as usize]
                .try_lock()
                .is_ok()
        };
        assert!(!free(0) && !free(200));
        assert!(free(64) && free(128));
        assert!(order.all.try_write().is_err());
        drop(held);
        // From the last slot of one block to the first of the next but one.
        let held = order.ranges([(63, 66)].into_iter());
        assert!(!free(0) && !free(64) && !free(128) && free(192));
        drop(held);
        // More slots than there are locks for.
        let held = order.ranges([(100, 1 << 20)].into_iter());
        assert!((0..LOCKS as u32).all(|block| !free(block * SLOTS_PER_BLOCK)));
        drop(held);
        assert!(free(0) && order.all.try_write().is_ok());
    }

    #[test]
    fn a_slot_is_written_by_one_at_a_time() {
        let order = SlotOrder::default();
        let counter = Mutex::new((0u32, 0u32));
        std::thread::scope(|scope| {
            for slots in [[7u32, 900], [900, 7], [63, 7]] {
                let (order, counter) = (&order, &counter);
                scope.spawn(move || {
                    for _ in 0..500 {
                        let _held = order.some(slots.into_iter());
                        counter.lock().unwrap().0 += 1;
                        std::hint::spin_loop();
                        let mut seen = counter.lock().unwrap();
                        assert_eq!(seen.0, 1);
                        seen.0 = 0;
                        seen.1 += 1;
                    }
                });
            }
            for _ in 0..50 {
                let _held = order.all();
                assert_eq!(counter.lock().unwrap().0, 0);
            }
        });
        assert_eq!(counter.lock().unwrap().1, 1500);
    }

    #[test]
    fn stack_guards_cover_all_64_stripes_without_deadlock() {
        let order = SlotOrder::default();
        let all_stripes: Vec<u32> = (0..LOCKS as u32).map(|b| b * SLOTS_PER_BLOCK).collect();
        let held = order.some(all_stripes.iter().copied().rev());
        for &slot in &all_stripes {
            let block = (slot / SLOTS_PER_BLOCK) as usize;
            assert!(order.blocks[block].try_lock().is_err());
        }
        assert!(order.all.try_write().is_err());
        drop(held);
        assert!(order.all.try_write().is_ok());

        // Concurrent overlapping multi-stripe acquisitions in opposite input order never deadlock.
        let counter = Mutex::new(0u32);
        std::thread::scope(|scope| {
            for rev in [false, true] {
                let (order, counter, all_stripes) = (&order, &counter, &all_stripes);
                scope.spawn(move || {
                    for _ in 0..100 {
                        let _held = if rev {
                            order.some(all_stripes.iter().copied().rev())
                        } else {
                            order.some(all_stripes.iter().copied())
                        };
                        *counter.lock().unwrap() += 1;
                    }
                });
            }
        });
        assert_eq!(*counter.lock().unwrap(), 200);
    }
}
