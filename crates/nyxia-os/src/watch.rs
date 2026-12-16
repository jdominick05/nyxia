//! Neutral dirty-page / guard-page watch trait.

use std::sync::Arc;

use crate::error::OsResult;
use crate::memory::VirtualRegion;

/// Callback invoked for each dirty page address observed by [`PageWatch::poll_dirty_pages`].
pub type WatchCallback = Arc<dyn Fn(usize) + Send + Sync>;

/// Opaque handle representing a registered page watch over a [`VirtualRegion`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WatchHandle {
    pub(crate) id: u64,
    pub(crate) base: usize,
    pub(crate) size: usize,
}

impl WatchHandle {
    /// Base virtual address monitored by this watch.
    #[must_use]
    pub const fn base(&self) -> usize {
        self.base
    }

    /// Byte length monitored by this watch.
    #[must_use]
    pub const fn size(&self) -> usize {
        self.size
    }
}

/// Platform-neutral dirty-page / guard-page tracking interface.
///
/// - **Windows:** Implemented via `MEM_WRITE_WATCH` + `GetWriteWatch` / `ResetWriteWatch`.
/// - **Linux:** Slice 1 returns [`OsError::Unsupported`](crate::OsError::Unsupported);
///   Slice 2+ will implement `userfaultfd` (`UFFDIO_WRITEPROTECT`) and/or `SIGSEGV`
///   `mprotect` guard-page handlers without changing this trait.
pub trait PageWatch: Send + Sync {
    /// Register dirty-page tracking over a write-watched [`VirtualRegion`].
    fn register_watch(
        &self,
        region: &VirtualRegion,
        callback: Option<WatchCallback>,
    ) -> OsResult<WatchHandle>;

    /// Query dirty page base addresses since the last reset.
    ///
    /// When `reset` is `true`, clears the OS dirty-page bits atomically during the query.
    fn poll_dirty_pages(&self, handle: &WatchHandle, reset: bool) -> OsResult<Vec<usize>>;

    /// Clear recorded dirty-page bits for `handle`.
    fn reset_dirty_pages(&self, handle: &WatchHandle) -> OsResult<()>;

    /// Unregister an active page watch.
    fn unregister_watch(&self, handle: WatchHandle) -> OsResult<()>;
}
