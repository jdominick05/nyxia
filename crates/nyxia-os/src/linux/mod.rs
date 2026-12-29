//! Linux (`libc`) implementations of [`HostMemory`], [`PageWatch`], [`HostClock`], and
//! the fallback of [`SignedLibraryLoader`].
//!
//! [`HostMemory`]: crate::memory::HostMemory
//! [`PageWatch`]: crate::watch::PageWatch
//! [`HostClock`]: crate::clock::HostClock
//! [`SignedLibraryLoader`]: crate::library::SignedLibraryLoader

mod clock;
mod library;
mod memory;
#[cfg(test)]
mod tests;
mod uapi;
mod watch;

pub use clock::LinuxClock;
pub use library::LinuxSignedLibraryLoader;
pub use memory::LinuxMemory;
pub(crate) use memory::LinuxPhysicalSection;
pub use watch::LinuxPageWatch;
