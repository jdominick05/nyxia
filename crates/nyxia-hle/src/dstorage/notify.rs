//! Host-side completion notification hook for DirectStorage writes into guest memory.
//!
//! Lets the D3D12 upload tracker invalidate or prioritize resources whose guest virtual range
//! was just populated by an uncompressed read, zlib decompression, BCPack decompression, or
//! mapped physical-page write.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

/// Callback invoked after DirectStorage commits bytes into `[guest_va, guest_va + byte_len)`.
pub type DStorageGuestWriteNotifier = Arc<dyn Fn(u64, usize) + Send + Sync>;

static NOTIFIER_ACTIVE: AtomicBool = AtomicBool::new(false);
static NOTIFIER_GENERATION: AtomicU64 = AtomicU64::new(0);
static NOTIFIER: RwLock<Option<(u64, DStorageGuestWriteNotifier)>> = RwLock::new(None);

/// Install (or clear when `None`) the process-wide DirectStorage guest-write completion hook.
///
/// Returns the generation token assigned to the installed hook (or `0` when cleared) so scoped
/// callers can clear only their own registration without disturbing a newer session.
pub fn set_dstorage_guest_write_notifier(notifier: Option<DStorageGuestWriteNotifier>) -> u64 {
    let mut guard = NOTIFIER.write().unwrap_or_else(|e| e.into_inner());
    match notifier {
        Some(cb) => {
            let token = NOTIFIER_GENERATION.fetch_add(1, Ordering::Relaxed) + 1;
            *guard = Some((token, cb));
            NOTIFIER_ACTIVE.store(true, Ordering::Release);
            token
        }
        None => {
            NOTIFIER_ACTIVE.store(false, Ordering::Release);
            *guard = None;
            0
        }
    }
}

/// Clear the installed guest-write notifier only if it still matches `generation`.
pub fn clear_dstorage_guest_write_notifier_if_generation(generation: u64) {
    if generation == 0 {
        return;
    }
    let mut guard = NOTIFIER.write().unwrap_or_else(|e| e.into_inner());
    if guard
        .as_ref()
        .is_some_and(|(token, _)| *token == generation)
    {
        NOTIFIER_ACTIVE.store(false, Ordering::Release);
        *guard = None;
    }
}

/// Notify the registered listener (if any) that DirectStorage committed `byte_len` bytes into
/// guest virtual memory starting at `guest_va`.
#[inline]
pub(super) fn notify_guest_write(guest_va: u64, byte_len: usize) {
    if byte_len == 0 || guest_va == 0 || !NOTIFIER_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let cb = NOTIFIER
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|(_, cb)| Arc::clone(cb));
    if let Some(cb) = cb {
        cb(guest_va, byte_len);
    }
}

/// Notify the registered listener (if any) for every guest virtual address range currently
/// mapped onto the physical pages written by `[page_offset .. page_offset + byte_len)`.
#[inline]
pub(super) fn notify_physical_write(pfns: &[u64], page_offset: usize, byte_len: usize) {
    if byte_len == 0 || !NOTIFIER_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    let ranges = crate::gamecore::mapped_ranges_for_physical_write(pfns, page_offset, byte_len);
    if ranges.is_empty() {
        return;
    }
    let cb = NOTIFIER
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|(_, cb)| Arc::clone(cb));
    if let Some(cb) = cb {
        for (va, len) in ranges {
            cb(va, len);
        }
    }
}
