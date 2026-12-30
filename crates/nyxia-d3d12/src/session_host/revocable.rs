//! Lock-free, cache-line-sharded revocable handle for [`SessionHostGpu`].
//!
//! Each calling thread maps to a fixed slot via a `const`-initialized thread-local
//! index and borrows the slot's `Arc<dyn HostGpu>` by incrementing a slot-private
//! atomic lease counter rather than locking a shared mutex or touching the shared
//! `Arc` reference count. Revocation closes every slot once, takes idle slots'
//! `Arc` clones immediately without blocking on in-flight calls, and lets the last
//! returning in-flight call on a busy slot drop that slot's `Arc` on its own thread.

use std::cell::{Cell, UnsafeCell};
use std::ops::Deref;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering, fence};
use std::sync::{Arc, Mutex};

use gantry_host_api::HostGpu;

#[cfg(doc)]
use super::SessionHostGpu;

/// Number of cache-line-isolated thread slots (power of two for cheap masking).
///
/// Covers 8 recording threads plus submit, present, prewarm, and background
/// threads without slot collisions.
pub(super) const SLOT_COUNT: usize = 64;

/// Top bit of `HostSlot::state`: set once by [`RevocableHost::revoke`].
const CLOSED_BIT: usize = 1usize << (usize::BITS - 1);
/// Low bits of `HostSlot::state`: reference count for `HostSlot::host`.
///
/// Initialized to `1` (the slot's own ownership) and incremented by `1` for
/// each live [`HostLease`]. Reaches `0` only after `CLOSED_BIT` is set and
/// every live lease on the slot has dropped.
const COUNT_MASK: usize = !CLOSED_BIT;
/// Defensive ceiling well below `CLOSED_BIT` so `cur + 1` can never carry into
/// `CLOSED_BIT` even under pathological re-entrant nesting.
const MAX_SLOT_LEASES: usize = CLOSED_BIT >> 1;

const _: () = assert!(SLOT_COUNT.is_power_of_two());
const _: () = assert!(MAX_SLOT_LEASES < CLOSED_BIT);

/// Monotonic counter assigning threads round-robin to distinct slots.
static NEXT_THREAD_SLOT: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// Cached slot index for the current thread, or `usize::MAX` before first use.
    ///
    /// Uses `const` initialization so TLS lookup never registers a destructor and
    /// remains usable even during thread teardown.
    static THREAD_SLOT: Cell<usize> = const { Cell::new(usize::MAX) };
}

/// Assign the next slot index in `0..SLOT_COUNT` from `counter`.
#[inline]
pub(super) fn assign_slot(counter: &AtomicUsize) -> usize {
    counter.fetch_add(1, Ordering::Relaxed) & (SLOT_COUNT - 1)
}

/// Return the slot index for the current thread in `0..SLOT_COUNT`.
#[inline]
pub(super) fn current_slot_index() -> usize {
    let idx = THREAD_SLOT.get();
    if idx < SLOT_COUNT {
        return idx;
    }
    let assigned = assign_slot(&NEXT_THREAD_SLOT);
    THREAD_SLOT.set(assigned);
    assigned
}

/// Aligns `T` to a 128-byte boundary so adjacent fields cannot false-share on
/// 64-byte (x86-64, most ARM64) or 128-byte (Apple Silicon, some server ARM64)
/// cache lines.
#[repr(align(128))]
pub(super) struct CachePadded<T>(T);

impl<T> CachePadded<T> {
    #[inline]
    pub(super) const fn new(value: T) -> Self {
        Self(value)
    }
}

impl<T: Default> Default for CachePadded<T> {
    fn default() -> Self {
        Self(T::default())
    }
}

impl<T> Deref for CachePadded<T> {
    type Target = T;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

/// One cache-line-isolated host slot.
///
/// Both `state` and `host` live in the same 128-byte cache line, so an active
/// call touches only this single line after checking `ReadMostly::revoked`.
#[repr(align(128))]
struct HostSlot {
    state: AtomicUsize,
    host: UnsafeCell<Option<Arc<dyn HostGpu>>>,
}

const _: () = assert!(std::mem::align_of::<HostSlot>() == 128);
const _: () = assert!(std::mem::size_of::<HostSlot>() == 128);

// SAFETY: `HostSlot::host` is written only at construction (before sharing) and
// once by the unique thread whose atomic RMW transitions `state & COUNT_MASK`
// from `1` to `0` with `CLOSED_BIT` set. Every reader holds `count >= 2` while
// open (or `>= 1` after `revoke` until its own drop) and releases its accesses
// with `Ordering::Release` in `HostLease::drop`, which synchronizes with the
// `Ordering::Acquire` (or `AcqRel`) on the unique `1 -> 0` transition before
// taking `host`. `Arc<dyn HostGpu>` is `Send + Sync`.
unsafe impl Send for HostSlot {}
// SAFETY: See `Send` impl above.
unsafe impl Sync for HostSlot {}

/// Read-mostly header isolated on its own 128-byte cache line.
///
/// `slots` is immutable after construction and `revoked` transitions `false -> true`
/// at most once, so cores keep this line in Shared state throughout normal recording.
#[repr(align(128))]
struct ReadMostly {
    revoked: AtomicBool,
    slots: Box<[HostSlot]>,
}

const _: () = assert!(std::mem::align_of::<ReadMostly>() == 128);

/// Revocable shared owner of an `Arc<dyn HostGpu>`.
pub(super) struct RevocableHost {
    read_mostly: ReadMostly,
    /// Serializes `revoke` calls and holds the session's primary `Arc<dyn HostGpu>`
    /// so `revoke` drops the inner host at the caller's `drop(owner)` when no calls
    /// or mappings remain active.
    shutdown_lock: Mutex<Option<Arc<dyn HostGpu>>>,
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Arc<dyn HostGpu>>();
    assert_send_sync::<RevocableHost>();
};

impl RevocableHost {
    /// Wrap `inner`, populating all [`SLOT_COUNT`] thread slots once.
    pub(super) fn new(inner: Arc<dyn HostGpu>) -> Self {
        let mut slots = Vec::with_capacity(SLOT_COUNT);
        for _ in 0..SLOT_COUNT {
            slots.push(HostSlot {
                state: AtomicUsize::new(1),
                host: UnsafeCell::new(Some(Arc::clone(&inner))),
            });
        }
        Self {
            read_mostly: ReadMostly {
                revoked: AtomicBool::new(false),
                slots: slots.into_boxed_slice(),
            },
            shutdown_lock: Mutex::new(Some(inner)),
        }
    }

    /// Returns `true` once [`revoke`](Self::revoke) has started revoking the host.
    #[inline]
    pub(super) fn is_revoked(&self) -> bool {
        self.read_mostly.revoked.load(Ordering::Acquire)
    }

    /// Borrow the inner host for the duration of one call, or return `None` if revoked.
    #[inline]
    pub(super) fn acquire(&self) -> Option<HostLease<'_>> {
        self.acquire_in_slot(current_slot_index())
    }

    /// Borrow the inner host through an explicit slot index (masked to `0..SLOT_COUNT`).
    #[inline]
    pub(super) fn acquire_in_slot(&self, slot_idx: usize) -> Option<HostLease<'_>> {
        if self.read_mostly.revoked.load(Ordering::Relaxed) {
            // Synchronize with `revoke`'s `revoked.store(true, Release)` so a caller
            // observing refusal also sees state published before shutdown (such as
            // `FrameSink::request_exit`) on weakly ordered architectures.
            fence(Ordering::Acquire);
            return None;
        }
        let slot = &self.read_mostly.slots[slot_idx & (SLOT_COUNT - 1)];
        let mut cur = slot.state.load(Ordering::Relaxed);
        loop {
            if cur & CLOSED_BIT != 0 {
                // Synchronize with `revoke`'s `fetch_add(CLOSED_BIT - 1, AcqRel)` (which
                // is sequenced after `revoked.store(true, Release)` and pre-shutdown state).
                fence(Ordering::Acquire);
                return None;
            }
            if cur >= MAX_SLOT_LEASES {
                return None;
            }
            match slot.state.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some(HostLease { slot }),
                Err(next) => cur = next,
            }
        }
    }

    /// Revoke all future [`acquire`](Self::acquire) calls and return the primary
    /// `Arc<dyn HostGpu>` on the first call, or `None` on subsequent calls.
    ///
    /// Never waits for in-flight [`HostLease`] guards. Concurrent callers to
    /// `revoke` wait only on `shutdown_lock` until all slots are marked closed,
    /// matching the prior single-mutex revocation barrier.
    pub(super) fn revoke(&self) -> Option<Arc<dyn HostGpu>> {
        let mut guard = self.shutdown_lock.lock().unwrap_or_else(|e| e.into_inner());
        let owner = guard.take()?;
        self.read_mostly.revoked.store(true, Ordering::Release);

        let mut taken: [Option<Arc<dyn HostGpu>>; SLOT_COUNT] = [const { None }; SLOT_COUNT];
        for (slot, dst) in self.read_mostly.slots.iter().zip(taken.iter_mut()) {
            // Atomically set `CLOSED_BIT` and decrement the slot's own `+1` count.
            // Because `CLOSED_BIT` is unset before this single `revoke` call,
            // `c.wrapping_add(CLOSED_BIT - 1) == CLOSED_BIT | (c - 1)`.
            let prev = slot.state.fetch_add(CLOSED_BIT - 1, Ordering::AcqRel);
            debug_assert_eq!(prev & CLOSED_BIT, 0, "HostSlot closed more than once");
            debug_assert!(prev & COUNT_MASK >= 1, "HostSlot count underflow");
            if prev & COUNT_MASK == 1 {
                // SAFETY: `prev & COUNT_MASK == 1` means `count` transitioned `1 -> 0`
                // with `CLOSED_BIT` now set. No future `acquire` can succeed, and the
                // `Acquire` part of `AcqRel` synchronizes with every prior
                // `HostLease::drop`'s `Release` decrement on this slot.
                *dst = unsafe { &mut *slot.host.get() }.take();
            }
        }
        drop(guard);
        // Dropping idle slot clones only lowers the inner `Arc` strong count while
        // `owner` remains alive, so the inner `HostGpu` itself is never dropped here.
        drop(taken);
        Some(owner)
    }
}

/// Active borrow of a [`HostSlot`]'s `Arc<dyn HostGpu>` for one forwarded call.
///
/// Stores only `&HostSlot` (not a direct `&Arc<dyn HostGpu>`) so no shared reference
/// into `slot.host` remains live when `Drop::drop` takes `slot.host` on a `1 -> 0`
/// transition after revocation.
pub(super) struct HostLease<'a> {
    slot: &'a HostSlot,
}

impl HostLease<'_> {
    /// Borrow the underlying `&Arc<dyn HostGpu>` for cold paths that need an `Arc`
    /// (such as `map_buffer` and one-time `GpuTimer` initialization).
    #[inline]
    pub(super) fn as_arc(&self) -> &Arc<dyn HostGpu> {
        // SAFETY: While `self` exists, `self.slot.state & COUNT_MASK >= 1` and cannot
        // reach `0` until `HostLease::drop` runs, so `self.slot.host` remains `Some`
        // and immutable for the lifetime of `&self`.
        unsafe { &*self.slot.host.get() }
            .as_ref()
            .expect("HostLease held on empty HostSlot")
    }

    /// Clone the underlying `Arc<dyn HostGpu>` (used only by `map_buffer`).
    #[inline]
    pub(super) fn clone_arc(&self) -> Arc<dyn HostGpu> {
        Arc::clone(self.as_arc())
    }
}

impl Deref for HostLease<'_> {
    type Target = dyn HostGpu;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &**self.as_arc()
    }
}

impl Drop for HostLease<'_> {
    #[inline]
    fn drop(&mut self) {
        // Release all accesses through `slot.host` to whichever thread performs the
        // final `1 -> 0` transition after revocation.
        let prev = self.slot.state.fetch_sub(1, Ordering::Release);
        debug_assert!(prev & COUNT_MASK >= 1, "HostSlot count underflow on drop");
        if prev & COUNT_MASK == 1 {
            debug_assert_ne!(
                prev & CLOSED_BIT,
                0,
                "HostSlot count reached zero while still open"
            );
            // Synchronize with every earlier `Release` decrement on this slot (other
            // leases and `revoke`'s `AcqRel` close) before taking `host`.
            fence(Ordering::Acquire);
            // SAFETY: `CLOSED_BIT` is set and `count` just transitioned `1 -> 0`, so
            // this thread has unique access to `slot.host`, and no `&Arc` derived from
            // `self` can outlive the call to `Drop::drop`.
            let taken = unsafe { &mut *self.slot.host.get() }.take();
            drop(taken);
        }
    }
}
