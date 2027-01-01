//! Per-thread totals for multi-threaded slow-frame accounting.
//!
//! Each active thread writes only to its own 128-byte-aligned [`ThreadTotals`] using relaxed
//! loads and stores (single writer per slot, zero atomic read-modify-write instructions and zero
//! cross-thread cache-line sharing). Readers (`on_present`, `snapshot`, `gpu_fault`) sum the
//! retired `exited` totals and all live threads' slots under the registry mutex, which is only
//! locked once when a thread first records a total, once when that thread exits, and once per
//! frame or fault read.
//!
//! Memory ordering (Windows, Linux, macOS; x86-64 and ARM64):
//! - Per-thread counter writes use `Ordering::Relaxed`: only the owning thread writes to its own
//!   [`ThreadTotals`], so same-thread program order guarantees it observes its own prior writes
//!   and every counter is monotonically non-decreasing.
//! - Registering a new [`ThreadTotals`] and retiring a thread's [`ThreadTotals`] on exit both run
//!   under the registry `Mutex` (`Release` on unlock); readers acquire the same `Mutex` (`Acquire`
//!   on lock). This publishes zero-initialization before any reader observes a live slot, and
//!   ensures an exiting thread's final values are folded into `exited` before its slot leaves
//!   `live` so no time or count is lost or double-counted.
//! - Per-location coherence ensures consecutive reads see monotonically non-decreasing totals for
//!   each live thread. A scope that ends concurrently with a present appears in either that frame
//!   or the next, never neither and never both.

use std::ops::Deref;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, TryLockError};

use super::{COUNT, lock};

/// Aligns a value to 128 bytes so hot shared data cannot share a cache line on 64-byte (x86-64,
/// Linux ARM64) or 128-byte (Apple Silicon ARM64, x86-64 spatial prefetcher) systems.
#[repr(align(128))]
pub(super) struct CachePadded<T>(T);

impl<T> CachePadded<T> {
    pub(super) const fn new(value: T) -> Self {
        Self(value)
    }
}

impl<T> Deref for CachePadded<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

pub(super) const DESCRIPTOR_COUNT: usize = 25;
pub(super) const UPLOAD_COUNT: usize = 7;
pub(super) const MISC_COUNT: usize = 6;

/// Indices into [`ThreadTotals::descriptors`] and [`TotalsSnapshot::descriptors`].
pub(super) mod desc {
    pub(in crate::frame_cost) const SUBMISSIONS: usize = 0;
    pub(in crate::frame_cost) const SLOTS: usize = 1;
    pub(in crate::frame_cost) const CHANGED_BLOCKS: usize = 2;
    pub(in crate::frame_cost) const MIRRORED_SLOTS: usize = 3;
    pub(in crate::frame_cost) const CLEARED_SLOTS: usize = 4;
    pub(in crate::frame_cost) const LEFT_SLOTS: usize = 5;
    pub(in crate::frame_cost) const WALL_NS: usize = 6;
    pub(in crate::frame_cost) const CYCLES: usize = 7;
    pub(in crate::frame_cost) const UNMEASURED_NS: usize = 8;
    pub(in crate::frame_cost) const HOST_WRITES: usize = 9;
    pub(in crate::frame_cost) const LOCK_NS: usize = 10;
    pub(in crate::frame_cost) const RESOLVE_NS: usize = 11;
    pub(in crate::frame_cost) const COMMIT_NS: usize = 12;
    pub(in crate::frame_cost) const HOST_NS: usize = 13;
    pub(in crate::frame_cost) const HEAPLESS_SUBMISSIONS: usize = 14;
    pub(in crate::frame_cost) const OFF_SUBMIT_SYNCS: usize = 15;
    pub(in crate::frame_cost) const OFF_SUBMIT_SLOTS: usize = 16;
    pub(in crate::frame_cost) const OFF_SUBMIT_NS: usize = 17;
    pub(in crate::frame_cost) const TOKEN_EXCLUSIVE_LOCKS: usize = 18;
    pub(in crate::frame_cost) const TOKEN_SHARED_HITS: usize = 19;
    pub(in crate::frame_cost) const COPIED_SLOTS: usize = 20;
    pub(in crate::frame_cost) const COPIED_RUNS: usize = 21;
    pub(in crate::frame_cost) const CHANGED_PAGES: usize = 22;
    pub(in crate::frame_cost) const CHANGED_PAGES_FRAME: usize = 23;
    pub(in crate::frame_cost) const WRITTEN_PAGES: usize = 24;
}

/// Indices into [`ThreadTotals::uploads`] and [`TotalsSnapshot::uploads`].
pub(super) mod upload {
    pub(in crate::frame_cost) const SNAPSHOT_BYTES: usize = 0;
    pub(in crate::frame_cost) const STAGED_BYTES: usize = 1;
    pub(in crate::frame_cost) const BASELINE_BYTES: usize = 2;
    pub(in crate::frame_cost) const FRESH_BUFFERS: usize = 3;
    pub(in crate::frame_cost) const SCAN_US: usize = 4;
    pub(in crate::frame_cost) const PREPARE_US: usize = 5;
    pub(in crate::frame_cost) const STAGE_US: usize = 6;
}

/// Indices into [`ThreadTotals::misc`] and [`TotalsSnapshot::misc`].
pub(super) mod misc {
    pub(in crate::frame_cost) const SHADOW_BYTES_HASHED: usize = 0;
    pub(in crate::frame_cost) const SUBMITS: usize = 1;
    pub(in crate::frame_cost) const LISTS_CREATED: usize = 2;
    pub(in crate::frame_cost) const LISTS_REBEGUN: usize = 3;
    pub(in crate::frame_cost) const VA_TABLE_BUILDS: usize = 4;
    pub(in crate::frame_cost) const VA_TABLE_REPEAT_GEN_BUILDS: usize = 5;
}

/// Spare snapshot buffer bytes held across all devices; tracked even while accounting is off.
/// Kept on its own cache line because allocation and release can happen on different threads.
pub(super) static UPLOAD_SPARE_BYTES: CachePadded<AtomicI64> = CachePadded::new(AtomicI64::new(0));

/// One thread's monotonic totals, aligned to its own 128-byte cache-line boundary.
#[repr(align(128))]
pub(super) struct ThreadTotals {
    other_ns: [AtomicU64; COUNT],
    descriptors: [AtomicU64; DESCRIPTOR_COUNT],
    uploads: [AtomicU64; UPLOAD_COUNT],
    misc: [AtomicU64; MISC_COUNT],
}

impl ThreadTotals {
    fn new() -> Self {
        Self {
            other_ns: [const { AtomicU64::new(0) }; COUNT],
            descriptors: [const { AtomicU64::new(0) }; DESCRIPTOR_COUNT],
            uploads: [const { AtomicU64::new(0) }; UPLOAD_COUNT],
            misc: [const { AtomicU64::new(0) }; MISC_COUNT],
        }
    }

    #[inline]
    fn add_single_writer(slot: &AtomicU64, delta: u64) {
        if delta == 0 {
            return;
        }
        // Single writer: only the owning thread writes here, so relaxed load+store needs no RMW.
        let next = slot.load(Ordering::Relaxed).saturating_add(delta);
        slot.store(next, Ordering::Relaxed);
    }

    #[inline]
    pub(super) fn add_other_ns(&self, category: usize, ns: u64) {
        Self::add_single_writer(&self.other_ns[category], ns);
    }

    #[inline]
    pub(super) fn other_ns_snapshot(&self) -> [u64; COUNT] {
        std::array::from_fn(|i| self.other_ns[i].load(Ordering::Relaxed))
    }

    #[inline]
    pub(super) fn add_descriptor(&self, index: usize, delta: u64) {
        Self::add_single_writer(&self.descriptors[index], delta);
    }

    #[inline]
    pub(super) fn add_upload(&self, index: usize, delta: u64) {
        Self::add_single_writer(&self.uploads[index], delta);
    }

    #[inline]
    pub(super) fn add_misc(&self, index: usize, delta: u64) {
        Self::add_single_writer(&self.misc[index], delta);
    }
}

/// Point-in-time cumulative totals across all live and exited threads.
#[derive(Clone, Copy)]
pub(super) struct TotalsSnapshot {
    pub(super) other_ns: [u64; COUNT],
    pub(super) descriptors: [u64; DESCRIPTOR_COUNT],
    pub(super) uploads: [u64; UPLOAD_COUNT],
    pub(super) misc: [u64; MISC_COUNT],
}

impl TotalsSnapshot {
    const fn zero() -> Self {
        Self {
            other_ns: [0; COUNT],
            descriptors: [0; DESCRIPTOR_COUNT],
            uploads: [0; UPLOAD_COUNT],
            misc: [0; MISC_COUNT],
        }
    }
}

struct RegistryState {
    exited: TotalsSnapshot,
    live: Vec<Arc<ThreadTotals>>,
}

struct TotalsRegistry {
    state: Mutex<RegistryState>,
}

fn registry() -> &'static TotalsRegistry {
    static REGISTRY: OnceLock<TotalsRegistry> = OnceLock::new();
    REGISTRY.get_or_init(|| TotalsRegistry {
        state: Mutex::new(RegistryState {
            exited: TotalsSnapshot::zero(),
            live: Vec::new(),
        }),
    })
}

/// Register a new thread's [`ThreadTotals`]. Called at most once per thread.
pub(super) fn register() -> Arc<ThreadTotals> {
    let slot = Arc::new(ThreadTotals::new());
    lock(&registry().state).live.push(Arc::clone(&slot));
    slot
}

fn add_array<const N: usize>(dst: &mut [u64; N], src: &[AtomicU64; N]) {
    for (out, counter) in dst.iter_mut().zip(src.iter()) {
        *out = out.saturating_add(counter.load(Ordering::Relaxed));
    }
}

/// Fold an exiting thread's totals into `exited` and remove it from `live` atomically.
pub(super) fn retire(slot: Arc<ThreadTotals>) {
    let mut reg = lock(&registry().state);
    add_array(&mut reg.exited.other_ns, &slot.other_ns);
    add_array(&mut reg.exited.descriptors, &slot.descriptors);
    add_array(&mut reg.exited.uploads, &slot.uploads);
    add_array(&mut reg.exited.misc, &slot.misc);
    if let Some(pos) = reg.live.iter().position(|entry| Arc::ptr_eq(entry, &slot)) {
        reg.live.swap_remove(pos);
    }
}

/// Read all monotonic totals across exited and live threads.
pub(super) fn read_all() -> TotalsSnapshot {
    sum(&lock(&registry().state))
}

/// [`read_all`], or `None` while another thread holds the registry.
pub(super) fn try_read_all() -> Option<TotalsSnapshot> {
    match registry().state.try_lock() {
        Ok(reg) => Some(sum(&reg)),
        Err(TryLockError::Poisoned(reg)) => Some(sum(&reg.into_inner())),
        Err(TryLockError::WouldBlock) => None,
    }
}

fn sum(reg: &RegistryState) -> TotalsSnapshot {
    let mut total = reg.exited;
    for slot in &reg.live {
        add_array(&mut total.other_ns, &slot.other_ns);
        add_array(&mut total.descriptors, &slot.descriptors);
        add_array(&mut total.uploads, &slot.uploads);
        add_array(&mut total.misc, &slot.misc);
    }
    total
}

/// Read only `other_ns` across exited and live threads (used on GPU fault).
pub(super) fn read_other_ns() -> [u64; COUNT] {
    let reg = lock(&registry().state);
    let mut total = reg.exited.other_ns;
    for slot in &reg.live {
        add_array(&mut total, &slot.other_ns);
    }
    total
}

/// Fallback add when thread-local storage is unavailable (e.g. during thread teardown).
pub(super) fn add_descriptor_fallback(index: usize, delta: u64) {
    if delta == 0 {
        return;
    }
    let mut reg = lock(&registry().state);
    reg.exited.descriptors[index] = reg.exited.descriptors[index].saturating_add(delta);
}

pub(super) fn add_upload_fallback(index: usize, delta: u64) {
    if delta == 0 {
        return;
    }
    let mut reg = lock(&registry().state);
    reg.exited.uploads[index] = reg.exited.uploads[index].saturating_add(delta);
}

pub(super) fn add_misc_fallback(index: usize, delta: u64) {
    if delta == 0 {
        return;
    }
    let mut reg = lock(&registry().state);
    reg.exited.misc[index] = reg.exited.misc[index].saturating_add(delta);
}
