//! Linux (`libc`) implementations of [`HostMemory`], [`PageWatch`], and [`HostClock`].
//!
//! [`HostMemory`]: crate::memory::HostMemory
//! [`PageWatch`]: crate::watch::PageWatch
//! [`HostClock`]: crate::clock::HostClock

mod clock;
mod memory;
#[cfg(test)]
mod tests;
mod uapi;
mod watch;

pub use clock::LinuxClock;
pub use memory::LinuxMemory;
pub(crate) use memory::LinuxPhysicalSection;
pub use watch::LinuxPageWatch;
