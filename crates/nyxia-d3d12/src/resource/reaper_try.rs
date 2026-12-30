//! Non-blocking memory-ledger readers for [`DeferredBufferReaper`].
//!
//! Kept in a small sibling module so `buffer_reaper.rs` does not grow.

use std::sync::TryLockError;

use super::buffer_reaper::DeferredBufferReaper;

impl DeferredBufferReaper {
    /// Non-blocking `(pending_count, pending_bytes)` snapshot for live inspection.
    ///
    /// Returns `None` immediately when another thread holds `inner` (for example while
    /// `reap_completed` polls timeline fences).
    pub(crate) fn try_pending_counts(&self) -> Option<(u64, u64)> {
        let inner = match self.inner.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(p)) => p.into_inner(),
            Err(TryLockError::WouldBlock) => return None,
        };
        Some((inner.retired.len() as u64, inner.retired_bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn try_pending_counts_returns_none_when_reaper_inner_is_held() {
        let reaper = DeferredBufferReaper::new_detached();
        assert_eq!(reaper.try_pending_counts(), Some((0, 0)));
        let _held = reaper.inner.lock().unwrap_or_else(|p| p.into_inner());
        assert_eq!(reaper.try_pending_counts(), None);
    }
}
