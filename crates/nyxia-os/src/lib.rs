//! Neutral cross-platform host OS abstraction layer for Nyxia.
//!
//! Public trait signatures expose **zero** Win32 or POSIX types so guest/runtime
//! crates remain strictly platform-independent while allowing Windows-first
//! shipping and Linux (`ubuntu-24.04`) verification.

pub mod clock;
pub mod error;
pub mod memory;
pub mod stubs;
pub mod watch;

#[cfg(target_os = "linux")]
pub mod linux;
#[cfg(windows)]
pub mod windows;

pub use clock::HostClock;
pub use error::{OsError, OsResult};
pub use memory::{ALLOCATION_GRANULARITY, HostMemory, MemoryProtection, VirtualRegion};
pub use stubs::{HostAudio, HostInput, HostThread, InputEvent, ThreadPriority};
pub use watch::{PageWatch, WatchCallback, WatchHandle};

#[cfg(target_os = "linux")]
pub use linux::{LinuxClock, LinuxMemory, LinuxPageWatch};
#[cfg(windows)]
pub use windows::{WindowsClock, WindowsMemory, WindowsPageWatch};

/// Return the default platform [`HostMemory`] implementation.
#[must_use]
pub fn default_memory() -> Box<dyn HostMemory> {
    #[cfg(windows)]
    {
        Box::new(WindowsMemory::new())
    }
    #[cfg(target_os = "linux")]
    {
        Box::new(LinuxMemory::new())
    }
}

/// Return the default platform [`PageWatch`] implementation.
#[must_use]
pub fn default_page_watch() -> Box<dyn PageWatch> {
    #[cfg(windows)]
    {
        Box::new(WindowsPageWatch::new())
    }
    #[cfg(target_os = "linux")]
    {
        Box::new(LinuxPageWatch::new())
    }
}

/// Return the default platform [`HostClock`] implementation.
#[must_use]
pub fn default_clock() -> Box<dyn HostClock> {
    #[cfg(windows)]
    {
        Box::new(WindowsClock::new())
    }
    #[cfg(target_os = "linux")]
    {
        Box::new(LinuxClock::new())
    }
}
