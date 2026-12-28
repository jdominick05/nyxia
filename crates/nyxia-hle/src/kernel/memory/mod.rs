//! Guest virtual memory tracking, run-length page state, pinning, and `Virtual*` methods.

mod allocation;
mod backing;
mod helpers;
mod ledger;
mod physical_ops;
mod state;
mod types;
mod virtual_ops;

#[cfg(test)]
#[path = "tests.rs"]
mod physical_backing_tests;

#[cfg(test)]
pub(super) use self::allocation::{GuestAllocation, PageState};
pub(crate) use self::backing::PhysicalMapTargetOutcome;
pub use self::backing::{BackingAlias, PhysicalPageMappingOp, PhysicalPageMappingOutcome};
#[cfg(test)]
pub(super) use self::helpers::is_readable_win32_protection;
pub(crate) use self::ledger::{GuestCharge, detached_ledger};
pub use self::ledger::{
    GuestMemoryLedger, GuestMemoryLedgerSnapshot, detached_guest_memory_snapshot,
};
#[cfg(test)]
pub(super) use self::state::PinnedRange;
pub(super) use self::state::VirtualMemoryState;
pub use self::state::{VirtualAllocationInfo, VirtualRangePin};
pub use self::types::{
    GUEST_VA_LIMIT_40BIT, GpuHeapAllocation, GuestGpuHeapAllocator, VirtualAllocationOrigin,
};
