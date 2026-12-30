//! Neutral cross-platform host OS abstraction layer for Nyxia.
//!
//! Public trait signatures expose **zero** Win32 or POSIX types so guest/runtime
//! crates remain strictly platform-independent while allowing Windows-first
//! shipping and Linux (`ubuntu-24.04`) verification.

pub mod access;
pub mod audio;
pub mod clock;
pub mod error;
pub mod input;
mod ledger;
pub mod library;
pub mod memory;
pub mod physical;
pub mod pin_retry;
pub mod scratch;
pub mod stubs;
pub mod surface;
pub mod sync;
pub mod system_memory;
pub mod test_wait;
pub mod thread;
pub mod watch;

#[cfg(target_os = "linux")]
pub mod linux;
#[cfg(target_os = "macos")]
pub mod macos;
#[cfg(windows)]
pub mod windows;

pub use audio::{AudioMetrics, AudioPlaybackStream, RingBufferAudio};
pub use clock::HostClock;
pub use error::{OsError, OsResult};
pub use input::{
    GamepadState, HostGamepadPoller, MAX_GAMEPAD_SLOTS, VirtualInput, merge_gamepad_with_keyboard,
};
pub use ledger::{SectionLedgerSnapshot, section_ledger_snapshot};
pub use library::{
    LibraryLoadError, LoadedLibrary, SignedLibraryLoader, UnsupportedSignedLibraryLoader,
    normalize_signer_name, signer_matches_vendor, validate_library_in_dir,
};
pub use memory::{
    ALLOCATION_GRANULARITY, HostMemory, MemoryProtection, PhysicalMapping, VirtualRegion,
};
pub use physical::PhysicalSection;
pub use scratch::{HostScratch, NativeScratch, ScratchFile};
pub use stubs::{HostAudio, HostInput, InputEvent, ThreadPriority};
pub use sync::{
    AddressWaitTable, EventResetMode, HostEvent, HostMutex, HostSemaphore, MultiWaitResult,
    WaitResult, Waitable, wait_multiple,
};
pub use system_memory::{HostSystemMemory, SystemMemoryStatus, UnknownSystemMemory};
pub use thread::{
    HostThread, HostThreadHandle, StdHostThread, ThreadConfig, current_thread_id,
    current_thread_name,
};
pub use watch::{PageWatch, WatchCallback, WatchHandle};

#[cfg(target_os = "linux")]
pub use linux::{
    LinuxClock, LinuxMemory, LinuxPageWatch, LinuxSignedLibraryLoader, LinuxSystemMemory,
};
#[cfg(target_os = "macos")]
pub use macos::{DarwinClock, DarwinMemory, DarwinPageWatch, DarwinSignedLibraryLoader};
#[cfg(windows)]
pub use windows::{
    HighResTimerGuard, WindowsClock, WindowsMemory, WindowsPageWatch, WindowsSignedLibraryLoader,
    WindowsSystemMemory,
};

/// No-op high-resolution timer period guard on non-Windows platforms.
#[cfg(not(windows))]
#[derive(Debug, Default)]
pub struct HighResTimerGuard;

#[cfg(not(windows))]
impl HighResTimerGuard {
    /// Acquire a no-op guard on non-Windows platforms.
    #[must_use]
    pub const fn acquire() -> Self {
        Self
    }

    /// Always returns `true` on non-Windows platforms (no OS timer-period call needed).
    #[must_use]
    pub const fn is_active(&self) -> bool {
        true
    }
}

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
    #[cfg(target_os = "macos")]
    {
        Box::new(DarwinMemory::new())
    }
}

/// Return the default platform [`HostSystemMemory`] implementation.
///
/// macOS has no query yet and answers unknown.
#[must_use]
pub fn default_system_memory() -> Box<dyn HostSystemMemory> {
    #[cfg(windows)]
    {
        Box::new(WindowsSystemMemory)
    }
    #[cfg(target_os = "linux")]
    {
        Box::new(LinuxSystemMemory)
    }
    #[cfg(target_os = "macos")]
    {
        Box::new(UnknownSystemMemory)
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
    #[cfg(target_os = "macos")]
    {
        Box::new(DarwinPageWatch::new())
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
    #[cfg(target_os = "macos")]
    {
        Box::new(DarwinClock::new())
    }
}

/// Return the default platform [`HostThread`] implementation.
#[must_use]
pub fn default_thread() -> Box<dyn HostThread> {
    Box::new(StdHostThread::new())
}

/// Return the default platform [`SignedLibraryLoader`] implementation.
///
/// - **Windows:** Verifies Authenticode signature (`WinVerifyTrust`) and vendor
///   signer before loading by full path via `LoadLibraryExW`.
/// - **Linux and macOS:** Enforces path checks and returns
///   [`LibraryLoadError::UnsupportedPlatform`] so callers use their built-in fallback.
#[must_use]
pub fn default_signed_library_loader() -> Box<dyn SignedLibraryLoader> {
    #[cfg(windows)]
    {
        Box::new(WindowsSignedLibraryLoader::new())
    }
    #[cfg(target_os = "linux")]
    {
        Box::new(LinuxSignedLibraryLoader::new())
    }
    #[cfg(target_os = "macos")]
    {
        Box::new(DarwinSignedLibraryLoader::new())
    }
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
compile_error!("nyxia-os supports Windows, Linux, and macOS targets");
