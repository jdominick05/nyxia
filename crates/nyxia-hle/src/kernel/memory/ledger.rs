//! Guest committed bytes by allocation origin, and `VirtualFree` calls rejected by a range pin.
//!
//! Each `KernelContext` owns one [`GuestMemoryLedger`]. Every tracked allocation carries a
//! [`GuestCharge`] that subtracts its bytes when the allocation is dropped, so release, split,
//! coalesce, rejected insert and teardown paths balance without explicit bookkeeping.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock};

use crate::kernel::KernelContext;

use super::types::VirtualAllocationOrigin;

const ORIGIN_COUNT: usize = 5;

const fn origin_index(origin: VirtualAllocationOrigin) -> usize {
    match origin {
        VirtualAllocationOrigin::XMemGraphics => 0,
        VirtualAllocationOrigin::XMemVirtualAlloc => 1,
        VirtualAllocationOrigin::VirtualAlloc => 2,
        VirtualAllocationOrigin::XMemAllocDefault => 3,
        VirtualAllocationOrigin::MemPhysical => 4,
    }
}

/// Live guest byte counters and cumulative pin-rejection counters.
#[derive(Debug, Default)]
pub struct GuestMemoryLedger {
    committed: [AtomicU64; ORIGIN_COUNT],
    private: AtomicU64,
    import_pin_rejected_frees: AtomicU64,
    import_pin_rejected_bytes: AtomicU64,
    other_pin_rejected_frees: AtomicU64,
    other_pin_rejected_bytes: AtomicU64,
    remap_pinned_calls: AtomicU64,
    remap_released_imports: AtomicU64,
    remap_released_bytes: AtomicU64,
    remap_pin_refusals: AtomicU64,
}

/// Point-in-time copy of a [`GuestMemoryLedger`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GuestMemoryLedgerSnapshot {
    /// Committed bytes of `XMemAlloc` graphics allocations.
    pub xmem_graphics_committed_bytes: u64,
    /// Committed bytes of `XMemVirtualAlloc` allocations.
    pub xmem_virtual_alloc_committed_bytes: u64,
    /// Committed bytes of Win32 `VirtualAlloc` allocations.
    pub virtual_alloc_committed_bytes: u64,
    /// Bytes of default-allocator `XMemAlloc` allocations.
    pub xmem_alloc_default_committed_bytes: u64,
    /// Mapped `MEM_PHYSICAL` bytes (section views, not process private commit).
    pub mem_physical_committed_bytes: u64,
    /// Committed bytes that are process private commit: every committed byte above except
    /// section-backed pages and external GPU-heap slabs.
    pub private_committed_bytes: u64,
    /// Release/decommit calls rejected while an import pin overlapped the range (cumulative).
    pub import_pin_rejected_frees: u64,
    /// Bytes those calls tried to release or decommit (cumulative).
    pub import_pin_rejected_bytes: u64,
    /// Release/decommit calls rejected only by other (short-lived) pins (cumulative).
    pub other_pin_rejected_frees: u64,
    /// Bytes those calls tried to release or decommit (cumulative).
    pub other_pin_rejected_bytes: u64,
    /// Map and unmap calls that met a pin (cumulative).
    pub remap_pinned_calls: u64,
    /// GPU imports let go for those calls (cumulative).
    pub remap_released_imports: u64,
    /// Bytes of those imports (cumulative).
    pub remap_released_bytes: u64,
    /// Those calls that still failed (cumulative).
    pub remap_pin_refusals: u64,
}

impl GuestMemoryLedgerSnapshot {
    /// Field-wise saturating sum of two snapshots.
    #[must_use]
    pub const fn saturating_add(self, o: Self) -> Self {
        Self {
            xmem_graphics_committed_bytes: self
                .xmem_graphics_committed_bytes
                .saturating_add(o.xmem_graphics_committed_bytes),
            xmem_virtual_alloc_committed_bytes: self
                .xmem_virtual_alloc_committed_bytes
                .saturating_add(o.xmem_virtual_alloc_committed_bytes),
            virtual_alloc_committed_bytes: self
                .virtual_alloc_committed_bytes
                .saturating_add(o.virtual_alloc_committed_bytes),
            xmem_alloc_default_committed_bytes: self
                .xmem_alloc_default_committed_bytes
                .saturating_add(o.xmem_alloc_default_committed_bytes),
            mem_physical_committed_bytes: self
                .mem_physical_committed_bytes
                .saturating_add(o.mem_physical_committed_bytes),
            private_committed_bytes: self
                .private_committed_bytes
                .saturating_add(o.private_committed_bytes),
            import_pin_rejected_frees: self
                .import_pin_rejected_frees
                .saturating_add(o.import_pin_rejected_frees),
            import_pin_rejected_bytes: self
                .import_pin_rejected_bytes
                .saturating_add(o.import_pin_rejected_bytes),
            other_pin_rejected_frees: self
                .other_pin_rejected_frees
                .saturating_add(o.other_pin_rejected_frees),
            other_pin_rejected_bytes: self
                .other_pin_rejected_bytes
                .saturating_add(o.other_pin_rejected_bytes),
            remap_pinned_calls: self.remap_pinned_calls.saturating_add(o.remap_pinned_calls),
            remap_released_imports: self
                .remap_released_imports
                .saturating_add(o.remap_released_imports),
            remap_released_bytes: self
                .remap_released_bytes
                .saturating_add(o.remap_released_bytes),
            remap_pin_refusals: self.remap_pin_refusals.saturating_add(o.remap_pin_refusals),
        }
    }
}

impl GuestMemoryLedger {
    /// Copy the current counters without taking any lock.
    #[must_use]
    pub fn snapshot(&self) -> GuestMemoryLedgerSnapshot {
        let by = |origin| self.committed[origin_index(origin)].load(Ordering::Relaxed);
        GuestMemoryLedgerSnapshot {
            xmem_graphics_committed_bytes: by(VirtualAllocationOrigin::XMemGraphics),
            xmem_virtual_alloc_committed_bytes: by(VirtualAllocationOrigin::XMemVirtualAlloc),
            virtual_alloc_committed_bytes: by(VirtualAllocationOrigin::VirtualAlloc),
            xmem_alloc_default_committed_bytes: by(VirtualAllocationOrigin::XMemAllocDefault),
            mem_physical_committed_bytes: by(VirtualAllocationOrigin::MemPhysical),
            private_committed_bytes: self.private.load(Ordering::Relaxed),
            import_pin_rejected_frees: self.import_pin_rejected_frees.load(Ordering::Relaxed),
            import_pin_rejected_bytes: self.import_pin_rejected_bytes.load(Ordering::Relaxed),
            other_pin_rejected_frees: self.other_pin_rejected_frees.load(Ordering::Relaxed),
            other_pin_rejected_bytes: self.other_pin_rejected_bytes.load(Ordering::Relaxed),
            remap_pinned_calls: self.remap_pinned_calls.load(Ordering::Relaxed),
            remap_released_imports: self.remap_released_imports.load(Ordering::Relaxed),
            remap_released_bytes: self.remap_released_bytes.load(Ordering::Relaxed),
            remap_pin_refusals: self.remap_pin_refusals.load(Ordering::Relaxed),
        }
    }

    /// Count a map or unmap call that met a pin, and return how many there have been.
    pub(super) fn record_pinned_change(&self, imports: usize, bytes: u64, refused: bool) -> u64 {
        self.remap_released_imports
            .fetch_add(imports as u64, Ordering::Relaxed);
        self.remap_released_bytes
            .fetch_add(bytes, Ordering::Relaxed);
        if refused {
            self.remap_pin_refusals.fetch_add(1, Ordering::Relaxed);
        }
        self.remap_pinned_calls.fetch_add(1, Ordering::Relaxed) + 1
    }

    pub(super) fn record_rejected_free(&self, import_pinned: bool, bytes: usize) {
        let (count, total) = if import_pinned {
            (
                &self.import_pin_rejected_frees,
                &self.import_pin_rejected_bytes,
            )
        } else {
            (
                &self.other_pin_rejected_frees,
                &self.other_pin_rejected_bytes,
            )
        };
        count.fetch_add(1, Ordering::Relaxed);
        total.fetch_add(bytes as u64, Ordering::Relaxed);
    }
}

/// Ledger for default `XMemAlloc` allocations made without a `KernelContext`.
pub(crate) fn detached_ledger() -> &'static Arc<GuestMemoryLedger> {
    static DETACHED: LazyLock<Arc<GuestMemoryLedger>> = LazyLock::new(Arc::default);
    &DETACHED
}

/// Snapshot default `XMemAlloc` allocations that no `KernelContext` owns.
#[must_use]
pub fn detached_guest_memory_snapshot() -> GuestMemoryLedgerSnapshot {
    detached_ledger().snapshot()
}

/// The bytes one allocation currently contributes to a [`GuestMemoryLedger`].
///
/// A default-constructed charge is detached and counts nothing.
#[derive(Debug, Default)]
pub(crate) struct GuestCharge {
    ledger: Option<Arc<GuestMemoryLedger>>,
    origin: VirtualAllocationOrigin,
    /// External GPU-heap slabs are not process private commit.
    external: bool,
    committed: u64,
    /// Bytes of `committed` backed by physical section views.
    section: u64,
}

impl GuestCharge {
    pub(crate) fn new(
        ledger: Arc<GuestMemoryLedger>,
        origin: VirtualAllocationOrigin,
        external: bool,
        committed: usize,
        section: usize,
    ) -> Self {
        let mut charge = Self {
            ledger: Some(ledger),
            origin,
            external,
            committed: 0,
            section: 0,
        };
        charge.update(|c| {
            c.committed = committed as u64;
            c.section = section as u64;
        });
        charge
    }

    pub(super) const fn is_attached(&self) -> bool {
        self.ledger.is_some()
    }

    const fn private(&self) -> u64 {
        if self.external {
            0
        } else {
            self.committed.saturating_sub(self.section)
        }
    }

    fn update(&mut self, change: impl FnOnce(&mut Self)) {
        let (old_origin, old_committed, old_private) =
            (self.origin, self.committed, self.private());
        change(self);
        let new_private = self.private();
        let Some(ledger) = &self.ledger else {
            return;
        };
        ledger.committed[origin_index(self.origin)].fetch_add(self.committed, Ordering::Relaxed);
        ledger.committed[origin_index(old_origin)].fetch_sub(old_committed, Ordering::Relaxed);
        ledger.private.fetch_add(new_private, Ordering::Relaxed);
        ledger.private.fetch_sub(old_private, Ordering::Relaxed);
    }

    pub(super) fn set_origin(&mut self, origin: VirtualAllocationOrigin) {
        self.update(|c| c.origin = origin);
    }

    pub(super) fn replace_committed(&mut self, removed: usize, added: usize) {
        self.update(|c| {
            c.committed = c
                .committed
                .saturating_add(added as u64)
                .saturating_sub(removed as u64);
        });
    }

    pub(super) fn add_section(&mut self, bytes: usize) {
        self.update(|c| c.section = c.section.saturating_add(bytes as u64));
    }

    pub(super) fn remove_section(&mut self, bytes: usize) {
        self.update(|c| c.section = c.section.saturating_sub(bytes as u64));
    }

    pub(super) fn clear(&mut self) {
        self.update(|c| {
            c.committed = 0;
            c.section = 0;
        });
    }
}

impl Drop for GuestCharge {
    fn drop(&mut self) {
        self.clear();
    }
}

impl KernelContext {
    /// This context's guest memory counters. Holds no reference back to the context and takes no
    /// lock.
    #[must_use]
    pub fn guest_memory_ledger(&self) -> Arc<GuestMemoryLedger> {
        Arc::clone(&self.guest_ledger)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use nyxia_os::{default_clock, default_memory};
    use nyxia_vfs::LooseDirVfs;

    use super::*;

    #[test]
    fn guest_memory_ledger_and_try_query_do_not_block_when_virtual_memory_write_locked() {
        let dir = std::env::temp_dir().join(format!(
            "nyxia-guest-ledger-lockfree-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let vfs = Arc::new(LooseDirVfs::open(&dir).expect("open temp vfs"));
        let ctx = KernelContext::new(vfs, default_memory().into(), default_clock().into());
        let expected = ctx.guest_memory_ledger();

        // Hold `virtual_memory.write()` on this thread to simulate a concurrent OS VM syscall.
        let _write_held = ctx
            .virtual_memory
            .write()
            .unwrap_or_else(|e| e.into_inner());
        assert!(Arc::ptr_eq(&ctx.guest_memory_ledger(), &expected));
        assert_eq!(
            ctx.try_query_virtual_allocation(0x1_0000),
            Err(super::super::VirtualMemoryBusy)
        );

        drop(_write_held);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
