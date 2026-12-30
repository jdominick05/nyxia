//! Linux (`libc`) implementations of [`HostMemory`], [`PageWatch`], [`HostClock`],
//! [`LocalIpcListener`], and the fallback of [`SignedLibraryLoader`].
//!
//! [`HostMemory`]: crate::memory::HostMemory
//! [`PageWatch`]: crate::watch::PageWatch
//! [`HostClock`]: crate::clock::HostClock
//! [`LocalIpcListener`]: crate::ipc::LocalIpcListener
//! [`SignedLibraryLoader`]: crate::library::SignedLibraryLoader

mod clock;
mod library;
mod memory;
mod system_memory;
#[cfg(test)]
mod tests;
mod uapi;
mod watch;

pub use crate::unix_ipc::{UnixIpcStream, UnixLocalIpcListener, connect_unix_local_ipc};
pub use clock::LinuxClock;
pub use library::LinuxSignedLibraryLoader;
pub use memory::LinuxMemory;
pub(crate) use memory::LinuxPhysicalSection;
pub use system_memory::LinuxSystemMemory;
pub use watch::LinuxPageWatch;
