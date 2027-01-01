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
pub mod ipc;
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
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod unix_ipc;
#[cfg(any(target_os = "linux", target_os = "macos"))]
mod unix_ipc_lock;
pub mod watch;
pub mod write_track;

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
pub use ipc::{
    LOCAL_IPC_UNSUPPORTED, LocalIpcListener, LocalIpcStream, MAX_IPC_NAME_LEN, UnsupportedLocalIpc,
    UnsupportedLocalIpcListener, UnsupportedLocalIpcStream, read_exact_timeout, validate_ipc_name,
    write_all_timeout,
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
    UnixIpcStream, UnixLocalIpcListener, connect_unix_local_ipc,
};
#[cfg(target_os = "macos")]
pub use macos::{
    DarwinClock, DarwinMemory, DarwinPageWatch, DarwinSignedLibraryLoader, UnixIpcStream,
    UnixLocalIpcListener, connect_unix_local_ipc,
};
#[cfg(windows)]
pub use windows::{
    HighResTimerGuard, WindowsClock, WindowsLocalIpcListener, WindowsMemory, WindowsPageWatch,
    WindowsPipeStream, WindowsSignedLibraryLoader, WindowsSystemMemory, connect_windows_local_ipc,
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

/// Bind a platform-native local same-user IPC listener for `name`.
///
/// - **Windows:** Single-instance local-only named pipe (`\\.\pipe\<name>`) restricted to the
///   current user SID.
/// - **Linux and macOS:** Mode-`0600` `AF_UNIX` stream socket inside a mode-`0700` user-owned
///   directory with kernel peer-UID verification.
/// - **Other platforms:** Returns [`OsError::Unsupported`].
pub fn bind_local_ipc(name: &str) -> OsResult<Box<dyn LocalIpcListener>> {
    #[cfg(windows)]
    {
        Ok(Box::new(WindowsLocalIpcListener::bind(name)?))
    }
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        Ok(Box::new(UnixLocalIpcListener::bind(name)?))
    }
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    {
        UnsupportedLocalIpc::bind(name)
    }
}

/// Connect as a local client to a listener bound with [`bind_local_ipc`].
///
/// On Windows, a busy single-instance pipe maps `ERROR_PIPE_BUSY` to
/// [`std::io::ErrorKind::WouldBlock`].
pub fn connect_local_ipc(name: &str) -> OsResult<Box<dyn LocalIpcStream>> {
    #[cfg(windows)]
    {
        Ok(Box::new(connect_windows_local_ipc(name)?))
    }
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        Ok(Box::new(connect_unix_local_ipc(name)?))
    }
    #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
    {
        UnsupportedLocalIpc::connect(name)
    }
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
compile_error!("nyxia-os supports Windows, Linux, and macOS targets");
