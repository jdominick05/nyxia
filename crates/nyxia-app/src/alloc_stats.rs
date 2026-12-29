//! Live bytes and blocks of Rust allocations, by size class.
//!
//! The process allocator is `System` plus two relaxed adds per call, on counters that threads
//! spread over separate cache lines. What the process heap holds beyond these totals belongs to
//! the driver and other C code. `std` only, so that a bench can include this file alone.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicI64, AtomicUsize, Ordering};

/// Class `c` holds the sizes from `2^(c-1)` up to but not including `2^c`; the last one holds
/// everything from `2^30` up.
pub(crate) const CLASSES: usize = 32;
const SHARDS: usize = 32;

/// The counters of the threads that share a shard. A block freed by another thread leaves one
/// shard short and another long, so only the sums over all shards mean anything.
#[repr(align(64))]
struct Shard {
    bytes: [AtomicI64; CLASSES],
    blocks: [AtomicI64; CLASSES],
}

pub(crate) struct Counters {
    shards: [Shard; SHARDS],
    next_shard: AtomicUsize,
}

/// The live totals of each class at one moment.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Snapshot {
    pub(crate) bytes: [u64; CLASSES],
    pub(crate) blocks: [u64; CLASSES],
}

thread_local! {
    static SHARD: Cell<usize> = const { Cell::new(usize::MAX) };
}

fn class(size: usize) -> usize {
    ((usize::BITS - size.leading_zeros()) as usize).min(CLASSES - 1)
}

impl Counters {
    pub(crate) const fn new() -> Self {
        Self {
            shards: [const {
                Shard {
                    bytes: [const { AtomicI64::new(0) }; CLASSES],
                    blocks: [const { AtomicI64::new(0) }; CLASSES],
                }
            }; SHARDS],
            next_shard: AtomicUsize::new(0),
        }
    }

    fn shard(&self) -> &Shard {
        let index = SHARD.with(|cell| {
            let mut index = cell.get();
            if index == usize::MAX {
                index = self.next_shard.fetch_add(1, Ordering::Relaxed) % SHARDS;
                cell.set(index);
            }
            index
        });
        &self.shards[index]
    }

    /// Count a block of `size` bytes as made (`blocks` is 1) or freed (-1).
    fn add(&self, size: usize, blocks: i64) {
        let shard = self.shard();
        let class = class(size);
        // A size that was allocated fits in `isize`.
        shard.bytes[class].fetch_add(size as i64 * blocks, Ordering::Relaxed);
        shard.blocks[class].fetch_add(blocks, Ordering::Relaxed);
    }

    pub(crate) fn snapshot(&self) -> Snapshot {
        let mut out = Snapshot::default();
        for class in 0..CLASSES {
            let sum = |of: fn(&Shard) -> &[AtomicI64; CLASSES]| {
                let total: i64 = self
                    .shards
                    .iter()
                    .map(|shard| of(shard)[class].load(Ordering::Relaxed))
                    .sum();
                // Threads keep allocating while the shards are read.
                u64::try_from(total).unwrap_or(0)
            };
            out.bytes[class] = sum(|shard| &shard.bytes);
            out.blocks[class] = sum(|shard| &shard.blocks);
        }
        out
    }
}

/// `System`, counted in the [`Counters`] it is given.
pub(crate) struct CountingAllocator(pub(crate) &'static Counters);

// SAFETY: Every block comes from and goes back to `System` with the caller's layout; counting
// does not touch the blocks and does not allocate.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: The caller's contract is `System`'s.
        let block = unsafe { System.alloc(layout) };
        if !block.is_null() {
            self.0.add(layout.size(), 1);
        }
        block
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: The caller's contract is `System`'s.
        let block = unsafe { System.alloc_zeroed(layout) };
        if !block.is_null() {
            self.0.add(layout.size(), 1);
        }
        block
    }

    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        self.0.add(layout.size(), -1);
        // SAFETY: The block came from `System` with this layout.
        unsafe { System.dealloc(block, layout) }
    }

    unsafe fn realloc(&self, block: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: The caller's contract is `System`'s.
        let grown = unsafe { System.realloc(block, layout, new_size) };
        if !grown.is_null() {
            self.0.add(layout.size(), -1);
            self.0.add(new_size, 1);
        }
        grown
    }
}

/// The counters of the process allocator.
pub(crate) static PROCESS: Counters = Counters::new();

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_class_holds_the_sizes_below_its_power_of_two() {
        for (size, expected) in [(1, 1), (2, 2), (3, 2), (4, 3), (1023, 10), (1024, 11)] {
            assert_eq!(class(size), expected, "size {size}");
        }
        assert_eq!(class(1 << 30), 31);
        assert_eq!(class(usize::MAX), 31);
    }

    #[test]
    fn totals_add_up_across_threads_that_free_each_others_blocks() {
        static COUNTERS: Counters = Counters::new();
        let allocator = CountingAllocator(&COUNTERS);
        let layout = Layout::from_size_align(100, 8).expect("layout");
        // SAFETY: The layout has a non-zero size.
        let block = unsafe { allocator.alloc(layout) } as usize;
        assert_ne!(block, 0);
        let live = COUNTERS.snapshot();
        assert_eq!((live.bytes[7], live.blocks[7]), (100, 1));
        // SAFETY: The block and layout of the allocation above.
        let grown = unsafe { allocator.realloc(block as *mut u8, layout, 5000) } as usize;
        assert_ne!(grown, 0);
        let live = COUNTERS.snapshot();
        assert_eq!((live.bytes[7], live.blocks[7]), (0, 0));
        assert_eq!((live.bytes[13], live.blocks[13]), (5000, 1));
        let layout = Layout::from_size_align(5000, 8).expect("layout");
        std::thread::spawn(move || {
            let allocator = CountingAllocator(&COUNTERS);
            // SAFETY: The block and layout of the reallocation above, freed once.
            unsafe { allocator.dealloc(grown as *mut u8, layout) };
        })
        .join()
        .expect("freeing thread");
        let live = COUNTERS.snapshot();
        assert_eq!((live.bytes[13], live.blocks[13]), (0, 0));
    }
}
