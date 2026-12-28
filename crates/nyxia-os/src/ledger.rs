//! Byte counters for anonymous physical sections and their guest-visible views.
//!
//! Each counted object holds a [`SectionCharge`] that adds on construction and subtracts on drop,
//! so every error and teardown path balances without explicit bookkeeping.

use std::sync::atomic::{AtomicU64, Ordering};

/// Counters for one group of physical sections (the process uses [`PROCESS`]).
#[derive(Debug, Default)]
pub(crate) struct SectionLedger {
    committed: AtomicU64,
    mapped: AtomicU64,
}

/// Point-in-time physical section byte totals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SectionLedgerSnapshot {
    /// Bytes of live `PhysicalSection` backing stores (commit charged by the OS when created).
    pub committed_bytes: u64,
    /// Bytes of section views currently mapped into guest placeholder reservations. Only the
    /// Windows backend tracks views; other hosts report zero.
    pub mapped_bytes: u64,
}

pub(crate) static PROCESS: SectionLedger = SectionLedger::new();

impl SectionLedger {
    pub(crate) const fn new() -> Self {
        Self {
            committed: AtomicU64::new(0),
            mapped: AtomicU64::new(0),
        }
    }

    pub(crate) fn snapshot(&self) -> SectionLedgerSnapshot {
        SectionLedgerSnapshot {
            committed_bytes: self.committed.load(Ordering::Relaxed),
            mapped_bytes: self.mapped.load(Ordering::Relaxed),
        }
    }

    pub(crate) fn charge_committed(&'static self, bytes: usize) -> SectionCharge {
        SectionCharge::new(&self.committed, bytes)
    }

    #[cfg(windows)]
    pub(crate) fn charge_mapped(&'static self, bytes: usize) -> SectionCharge {
        SectionCharge::new(&self.mapped, bytes)
    }
}

/// RAII addition to one counter.
#[derive(Debug)]
pub(crate) struct SectionCharge {
    counter: &'static AtomicU64,
    bytes: u64,
}

impl SectionCharge {
    fn new(counter: &'static AtomicU64, bytes: usize) -> Self {
        let bytes = bytes as u64;
        counter.fetch_add(bytes, Ordering::Relaxed);
        Self { counter, bytes }
    }
}

impl Drop for SectionCharge {
    fn drop(&mut self) {
        self.counter.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

/// Snapshot the process-wide physical section byte totals.
#[must_use]
pub fn section_ledger_snapshot() -> SectionLedgerSnapshot {
    PROCESS.snapshot()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::ALLOCATION_GRANULARITY;
    use crate::physical::PhysicalSection;

    #[test]
    fn section_bytes_return_to_baseline_after_drop_and_failed_create() {
        static LEDGER: SectionLedger = SectionLedger::new();
        let size = 2 * ALLOCATION_GRANULARITY;
        let first = PhysicalSection::allocate_in(size, &LEDGER).unwrap();
        let second = PhysicalSection::allocate_in(size, &LEDGER).unwrap();
        assert_eq!(LEDGER.snapshot().committed_bytes, 2 * size as u64);
        assert!(PhysicalSection::allocate_in(0, &LEDGER).is_err());
        assert!(PhysicalSection::allocate_in(4096, &LEDGER).is_err());
        assert_eq!(LEDGER.snapshot().committed_bytes, 2 * size as u64);
        drop(first);
        drop(second);
        assert_eq!(LEDGER.snapshot(), SectionLedgerSnapshot::default());
    }

    #[cfg(windows)]
    #[test]
    fn mapped_view_bytes_return_to_baseline_after_unmap_and_free() {
        use std::sync::Arc;

        use crate::default_memory;
        use crate::memory::PhysicalMapping;

        static LEDGER: SectionLedger = SectionLedger::new();
        let size = 2 * ALLOCATION_GRANULARITY;
        let memory = default_memory();
        let section = Arc::new(PhysicalSection::allocate_in(size, &LEDGER).unwrap());
        let region = memory
            .reserve_physical_at(None, size, ALLOCATION_GRANULARITY)
            .unwrap();
        let run = PhysicalMapping {
            va_offset: 0,
            len: size,
            section: Arc::clone(&section),
            section_offset: 0,
        };
        memory
            .map_physical_runs(&region, 0, size, std::slice::from_ref(&run))
            .unwrap();
        assert_eq!(LEDGER.snapshot().mapped_bytes, size as u64);
        memory
            .unmap_physical(&region, 0, ALLOCATION_GRANULARITY)
            .unwrap();
        assert_eq!(
            LEDGER.snapshot().mapped_bytes,
            ALLOCATION_GRANULARITY as u64
        );
        memory.free(region).unwrap();
        drop((run, section));
        assert_eq!(LEDGER.snapshot(), SectionLedgerSnapshot::default());
    }
}
