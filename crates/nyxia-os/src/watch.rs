//! Neutral dirty-page / guard-page watch trait.

use std::sync::Arc;

use crate::error::{OsError, OsResult};
use crate::memory::VirtualRegion;

/// Callback invoked for each dirty page address observed by [`PageWatch::poll_dirty_pages`]
/// or [`PageWatch::poll_dirty_pages_in_range`].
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

/// Validate `[offset, offset + size)` inside a watched region `[base, base + total_size)`
/// against the host page size.
///
/// Returns `base + offset` on success.
#[cfg(any(windows, target_os = "linux", test))]
pub(crate) fn validate_watch_subrange(
    base: usize,
    total_size: usize,
    offset: usize,
    size: usize,
    page_size: usize,
) -> OsResult<usize> {
    if page_size == 0 || !page_size.is_power_of_two() {
        return Err(OsError::InvalidArgument("invalid host page size"));
    }
    if size == 0 {
        return Err(OsError::InvalidArgument("subrange size must be non-zero"));
    }
    if !offset.is_multiple_of(page_size) || !size.is_multiple_of(page_size) {
        return Err(OsError::InvalidArgument(
            "offset and size must be page-aligned",
        ));
    }
    let end = offset
        .checked_add(size)
        .ok_or(OsError::InvalidArgument("offset + size overflow"))?;
    if end > total_size {
        return Err(OsError::InvalidAddress);
    }
    base.checked_add(offset).ok_or(OsError::InvalidAddress)
}

/// Platform-neutral dirty-page / guard-page tracking interface.
///
/// - **Windows:** Implemented via `MEM_WRITE_WATCH` + `GetWriteWatch` / `ResetWriteWatch`.
/// - **Linux:** Implemented via per-watch `userfaultfd` asynchronous write-protection
///   (`UFFD_FEATURE_WP_ASYNC` + `UFFD_USER_MODE_ONLY`) and `/proc/self/pagemap`
///   `PAGEMAP_SCAN` (`PM_SCAN_WP_MATCHING | PM_SCAN_CHECK_WPASYNC`). Requires Linux
///   kernel `>= 6.7` with `CONFIG_USERFAULTFD` and architecture write-protect support;
///   older kernels, restricted `vm.unprivileged_userfaultfd` / seccomp environments, or
///   unsupported VMA/page types return [`OsError::Unsupported`] at registration so callers
///   fall back to hashing.
/// - **macOS:** Returns [`OsError::Unsupported`].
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

    /// Query dirty page base addresses within `[offset, offset + size)` of `handle`
    /// since the last reset.
    ///
    /// When `reset` is `true`, clears the OS dirty-page bits for `[offset, offset + size)`
    /// atomically during the query without disturbing dirty state outside that subrange.
    /// Callers inspecting part of a watched region must use this method with `reset = true`
    /// rather than calling [`Self::reset_dirty_pages`] on the whole region, which would lose
    /// writes outside the inspected subrange.
    ///
    /// `offset` and `size` must be multiples of the host page size, `size` must be non-zero,
    /// and `offset + size` must lie within `handle.size()`.
    fn poll_dirty_pages_in_range(
        &self,
        handle: &WatchHandle,
        offset: usize,
        size: usize,
        reset: bool,
    ) -> OsResult<Vec<usize>> {
        let _ = (handle, offset, size, reset);
        Err(OsError::Unsupported(
            "subrange dirty-page polling is not supported by this PageWatch backend",
        ))
    }

    /// Clear recorded dirty-page bits for `handle`.
    fn reset_dirty_pages(&self, handle: &WatchHandle) -> OsResult<()>;

    /// Unregister an active page watch.
    fn unregister_watch(&self, handle: WatchHandle) -> OsResult<()>;
}

#[cfg(test)]
mod tests {
    use crate::error::OsError;

    use super::validate_watch_subrange;

    #[test]
    fn validate_watch_subrange_checks_alignment_bounds_and_overflow() {
        for page in [4096usize, 16 * 1024, 64 * 1024] {
            let base = 0x1000_0000usize;
            let total = page * 8;

            assert_eq!(
                validate_watch_subrange(base, total, 0, total, page).unwrap(),
                base
            );
            assert_eq!(
                validate_watch_subrange(base, total, page * 2, page * 3, page).unwrap(),
                base + page * 2
            );
            assert!(matches!(
                validate_watch_subrange(base, total, 0, 0, page),
                Err(OsError::InvalidArgument(_))
            ));
            assert!(matches!(
                validate_watch_subrange(base, total, 1, page, page),
                Err(OsError::InvalidArgument(_))
            ));
            assert!(matches!(
                validate_watch_subrange(base, total, 0, page + 1, page),
                Err(OsError::InvalidArgument(_))
            ));
            assert!(matches!(
                validate_watch_subrange(base, total, page * 6, page * 3, page),
                Err(OsError::InvalidAddress)
            ));
            assert!(matches!(
                validate_watch_subrange(base, total, usize::MAX - page + 1, page, page),
                Err(OsError::InvalidArgument(_))
            ));
            assert!(matches!(
                validate_watch_subrange(usize::MAX - page + 1, total, page, page, page),
                Err(OsError::InvalidAddress)
            ));
        }
    }
}
