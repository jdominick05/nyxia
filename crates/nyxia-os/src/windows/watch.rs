use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use windows_sys::Win32::Foundation::ERROR_INSUFFICIENT_BUFFER;
use windows_sys::Win32::System::Memory::{GetWriteWatch, ResetWriteWatch};

use crate::error::{OsError, OsResult};
use crate::memory::VirtualRegion;
use crate::watch::{PageWatch, WatchCallback, WatchHandle, validate_watch_subrange};

use super::memory::query_page_size;

const WRITE_WATCH_FLAG_RESET: u32 = 0x0000_0001;

struct WatchEntry {
    base: usize,
    size: usize,
    callback: Option<WatchCallback>,
}

/// Windows `MEM_WRITE_WATCH` + `GetWriteWatch` / `ResetWriteWatch` [`PageWatch`] backend.
pub struct WindowsPageWatch {
    page_size: usize,
    next_id: AtomicU64,
    entries: Mutex<HashMap<u64, WatchEntry>>,
    /// Lazily grown scratch buffer for watched regions larger than `STACK_PROBE_CAP` pages
    /// so repeated dirty polls reuse storage instead of reallocating per submit.
    pub(super) scratch: Mutex<Vec<usize>>,
}

const _: () = {
    assert!(std::mem::size_of::<usize>() == std::mem::size_of::<*mut c_void>());
    assert!(std::mem::align_of::<usize>() == std::mem::align_of::<*mut c_void>());
};

impl std::fmt::Debug for WindowsPageWatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WindowsPageWatch")
            .field("page_size", &self.page_size)
            .finish()
    }
}

impl WindowsPageWatch {
    /// Create a [`WindowsPageWatch`] tracker.
    #[must_use]
    pub fn new() -> Self {
        Self {
            page_size: query_page_size(),
            next_id: AtomicU64::new(1),
            entries: Mutex::new(HashMap::new()),
            scratch: Mutex::new(Vec::new()),
        }
    }

    fn poll_dirty_pages_full(
        &self,
        base: usize,
        size: usize,
        max_pages: usize,
        flags: u32,
    ) -> OsResult<Vec<usize>> {
        let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        if scratch.len() < max_pages {
            scratch.resize(max_pages, 0);
        }
        let mut full_count = max_pages;
        let mut granularity = 0u32;
        // SAFETY: `base..base+size` is a live `MEM_WRITE_WATCH` reservation,
        // `scratch.len() >= max_pages`, and `usize` matches `*mut c_void` size and alignment.
        let status = unsafe {
            GetWriteWatch(
                flags,
                base as *const c_void,
                size,
                scratch.as_mut_ptr().cast::<*mut c_void>(),
                &mut full_count,
                &mut granularity,
            )
        };
        if status != 0 {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }
        if full_count == 0 {
            Ok(Vec::new())
        } else {
            Ok(scratch[..full_count].to_vec())
        }
    }

    fn poll_range(
        &self,
        base: usize,
        size: usize,
        reset: bool,
        callback: Option<WatchCallback>,
    ) -> OsResult<Vec<usize>> {
        const STACK_PROBE_CAP: usize = 512;

        let max_pages = size.div_ceil(self.page_size).max(1);
        let flags = if reset { WRITE_WATCH_FLAG_RESET } else { 0 };
        let mut stack_buf: [*mut c_void; STACK_PROBE_CAP] = [std::ptr::null_mut(); STACK_PROBE_CAP];
        let mut granularity = 0u32;

        let dirty: Vec<usize> = if max_pages <= STACK_PROBE_CAP {
            // The entire range fits in the stack buffer: issue one single atomic
            // `GetWriteWatch` call with the caller's exact `flags` and zero heap allocation.
            let mut count = max_pages;
            // SAFETY: `base..base+size` is a validated subrange of a live `MEM_WRITE_WATCH`
            // reservation and `stack_buf` has `STACK_PROBE_CAP >= max_pages` slots.
            let status = unsafe {
                GetWriteWatch(
                    flags,
                    base as *const c_void,
                    size,
                    stack_buf.as_mut_ptr(),
                    &mut count,
                    &mut granularity,
                )
            };
            if status != 0 {
                return Err(OsError::Io(std::io::Error::last_os_error()));
            }
            if count == 0 {
                Vec::new()
            } else {
                stack_buf[..count].iter().map(|&p| p as usize).collect()
            }
        } else {
            // Range exceeds 512 pages: probe FIRST with `flags = 0` (never passing
            // `WRITE_WATCH_FLAG_RESET` to a truncated probe buffer) so zero-dirty polls and
            // small `reset == false` polls avoid touching the full-sized scratch buffer.
            let mut count = STACK_PROBE_CAP;
            // SAFETY: `base..base+size` is a validated subrange of a live `MEM_WRITE_WATCH`
            // reservation and `stack_buf` holds `STACK_PROBE_CAP` slots.
            let probe_status = unsafe {
                GetWriteWatch(
                    0,
                    base as *const c_void,
                    size,
                    stack_buf.as_mut_ptr(),
                    &mut count,
                    &mut granularity,
                )
            };
            if probe_status == 0 {
                if count == 0 {
                    Vec::new()
                } else if !reset && count < STACK_PROBE_CAP {
                    stack_buf[..count].iter().map(|&p| p as usize).collect()
                } else {
                    // Either `reset == true` with >=1 dirty page, or the probe filled all
                    // 512 slots: issue one single atomic `GetWriteWatch` with the caller's
                    // exact `flags` into the lazily grown scratch buffer.
                    self.poll_dirty_pages_full(base, size, max_pages, flags)?
                }
            } else {
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() != Some(ERROR_INSUFFICIENT_BUFFER as i32) {
                    return Err(OsError::Io(err));
                }
                self.poll_dirty_pages_full(base, size, max_pages, flags)?
            }
        };

        if let Some(cb) = callback {
            for &addr in &dirty {
                cb(addr);
            }
        }
        Ok(dirty)
    }
}

impl Default for WindowsPageWatch {
    fn default() -> Self {
        Self::new()
    }
}

impl PageWatch for WindowsPageWatch {
    fn register_watch(
        &self,
        region: &VirtualRegion,
        callback: Option<WatchCallback>,
    ) -> OsResult<WatchHandle> {
        if !region.is_write_watched() {
            return Err(OsError::InvalidArgument(
                "VirtualRegion was not reserved with MEM_WRITE_WATCH",
            ));
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let mut guard = self.entries.lock().map_err(|_| OsError::InvalidAddress)?;
        guard.insert(
            id,
            WatchEntry {
                base: region.base(),
                size: region.size(),
                callback,
            },
        );
        Ok(WatchHandle {
            id,
            base: region.base(),
            size: region.size(),
        })
    }

    fn poll_dirty_pages(&self, handle: &WatchHandle, reset: bool) -> OsResult<Vec<usize>> {
        let (base, size, callback) = {
            let guard = self.entries.lock().map_err(|_| OsError::InvalidAddress)?;
            let entry = guard.get(&handle.id).ok_or(OsError::InvalidAddress)?;
            (entry.base, entry.size, entry.callback.clone())
        };
        self.poll_range(base, size, reset, callback)
    }

    fn poll_dirty_pages_in_range(
        &self,
        handle: &WatchHandle,
        offset: usize,
        size: usize,
        reset: bool,
    ) -> OsResult<Vec<usize>> {
        let (base, total_size, callback) = {
            let guard = self.entries.lock().map_err(|_| OsError::InvalidAddress)?;
            let entry = guard.get(&handle.id).ok_or(OsError::InvalidAddress)?;
            (entry.base, entry.size, entry.callback.clone())
        };
        let range_base = validate_watch_subrange(base, total_size, offset, size, self.page_size)?;
        self.poll_range(range_base, size, reset, callback)
    }

    fn reset_dirty_pages(&self, handle: &WatchHandle) -> OsResult<()> {
        let (base, size) = {
            let guard = self.entries.lock().map_err(|_| OsError::InvalidAddress)?;
            let entry = guard.get(&handle.id).ok_or(OsError::InvalidAddress)?;
            (entry.base, entry.size)
        };
        // SAFETY: `base..base+size` is a live `MEM_WRITE_WATCH` reservation.
        let status = unsafe { ResetWriteWatch(base as *const c_void, size) };
        if status != 0 {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }
        Ok(())
    }

    fn unregister_watch(&self, handle: WatchHandle) -> OsResult<()> {
        let mut guard = self.entries.lock().map_err(|_| OsError::InvalidAddress)?;
        if guard.remove(&handle.id).is_none() {
            return Err(OsError::InvalidAddress);
        }
        Ok(())
    }
}
