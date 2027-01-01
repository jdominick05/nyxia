//! Windows (`windows-sys`) implementations of [`HostMemory`], [`PageWatch`],
//! [`HostClock`], [`SignedLibraryLoader`], and [`LocalIpcListener`].
//!
//! [`HostMemory`]: crate::memory::HostMemory
//! [`PageWatch`]: crate::watch::PageWatch
//! [`HostClock`]: crate::clock::HostClock
//! [`SignedLibraryLoader`]: crate::library::SignedLibraryLoader
//! [`LocalIpcListener`]: crate::ipc::LocalIpcListener

mod clock;
mod ipc;
mod library;
mod memory;
mod system_memory;
#[cfg(test)]
mod tests;
mod watch;
pub(crate) mod write_fault;
#[cfg(test)]
mod write_fault_cost;

pub use clock::{HighResTimerGuard, WindowsClock};
pub use ipc::{WindowsLocalIpcListener, WindowsPipeStream, connect_windows_local_ipc};
pub use library::WindowsSignedLibraryLoader;
pub use memory::WindowsMemory;
pub(crate) use memory::WindowsPhysicalSection;
pub use system_memory::WindowsSystemMemory;
pub use watch::WindowsPageWatch;

#[cfg(test)]
use clock::{acquire_high_res_timer_with, release_high_res_timer_with};
#[cfg(all(test, target_pointer_width = "64"))]
use memory::{GUEST_GPU_VA_CEILING, GUEST_GPU_VA_PREFERRED_FLOOR};
#[cfg(test)]
use memory::{is_within_guest_va_limit, load_virtual_alloc2};
