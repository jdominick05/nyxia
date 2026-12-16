//! Windows (`windows-sys`) implementations of [`HostMemory`], [`PageWatch`], and [`HostClock`].

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use windows_sys::Win32::System::Memory::{
    GetWriteWatch, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE,
    PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS, PAGE_PROTECTION_FLAGS, PAGE_READONLY,
    PAGE_READWRITE, ResetWriteWatch, VIRTUAL_ALLOCATION_TYPE, VirtualAlloc, VirtualFree,
    VirtualProtect,
};

const MEM_WRITE_WATCH: VIRTUAL_ALLOCATION_TYPE = 0x0020_0000;
const WRITE_WATCH_FLAG_RESET: u32 = 0x0000_0001;
use windows_sys::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};

use crate::clock::HostClock;
use crate::error::{OsError, OsResult};
use crate::memory::{
    ALLOCATION_GRANULARITY, HostMemory, MemoryProtection, VirtualRegion, validate_reserve_args,
    validate_subrange,
};
use crate::watch::{PageWatch, WatchCallback, WatchHandle};

fn query_page_size() -> usize {
    let mut info = SYSTEM_INFO::default();
    // SAFETY: `SYSTEM_INFO` is POD and initialized cleanly via `GetSystemInfo`.
    unsafe { GetSystemInfo(&mut info) };
    (info.dwPageSize as usize).max(4096)
}

fn to_win32_prot(prot: MemoryProtection) -> PAGE_PROTECTION_FLAGS {
    match prot {
        MemoryProtection::NoAccess => PAGE_NOACCESS,
        MemoryProtection::ReadOnly => PAGE_READONLY,
        MemoryProtection::ReadWrite => PAGE_READWRITE,
        MemoryProtection::Execute => PAGE_EXECUTE,
        MemoryProtection::ExecuteRead => PAGE_EXECUTE_READ,
        MemoryProtection::ExecuteReadWrite => PAGE_EXECUTE_READWRITE,
    }
}

/// Windows `VirtualAlloc` / `VirtualProtect` / `VirtualFree` [`HostMemory`] backend.
#[derive(Debug)]
pub struct WindowsMemory {
    page_size: usize,
}

impl WindowsMemory {
    /// Create a [`WindowsMemory`] instance querying the host page size.
    #[must_use]
    pub fn new() -> Self {
        Self {
            page_size: query_page_size(),
        }
    }

    fn reserve_internal(
        &self,
        size: usize,
        alignment: usize,
        write_watch: bool,
    ) -> OsResult<VirtualRegion> {
        let align = validate_reserve_args(size, alignment)?;
        let flags = MEM_RESERVE | if write_watch { MEM_WRITE_WATCH } else { 0 };

        if align <= ALLOCATION_GRANULARITY {
            // SAFETY: reserving unbacked virtual address space with PAGE_NOACCESS.
            let ptr = unsafe { VirtualAlloc(std::ptr::null(), size, flags, PAGE_NOACCESS) };
            if ptr.is_null() {
                return Err(OsError::OutOfMemory);
            }
            return Ok(VirtualRegion::from_raw(ptr as usize, size, write_watch));
        }

        // For alignments larger than 64 KiB, probe a free VA hole of `size + align`
        // and reserve at the aligned sub-address.
        for _ in 0..16 {
            let probe_size = size
                .checked_add(align)
                .ok_or(OsError::InvalidArgument("size + alignment overflow"))?;
            // SAFETY: probing virtual address space; immediately released before aligned reserve.
            let probe =
                unsafe { VirtualAlloc(std::ptr::null(), probe_size, MEM_RESERVE, PAGE_NOACCESS) };
            if probe.is_null() {
                return Err(OsError::OutOfMemory);
            }
            let probe_addr = probe as usize;
            // SAFETY: `probe` was returned by `VirtualAlloc(..., MEM_RESERVE, ...)`.
            let freed = unsafe { VirtualFree(probe, 0, MEM_RELEASE) };
            if freed == 0 {
                return Err(OsError::Io(std::io::Error::last_os_error()));
            }
            let aligned = (probe_addr + align - 1) & !(align - 1);
            // SAFETY: attempting exact aligned reservation inside just-released hole.
            let ptr = unsafe { VirtualAlloc(aligned as *const c_void, size, flags, PAGE_NOACCESS) };
            if !ptr.is_null() {
                return Ok(VirtualRegion::from_raw(ptr as usize, size, write_watch));
            }
        }

        Err(OsError::OutOfMemory)
    }
}

impl Default for WindowsMemory {
    fn default() -> Self {
        Self::new()
    }
}

impl HostMemory for WindowsMemory {
    fn page_size(&self) -> usize {
        self.page_size
    }

    fn reserve(&self, size: usize, alignment: usize) -> OsResult<VirtualRegion> {
        self.reserve_internal(size, alignment, false)
    }

    fn reserve_at(
        &self,
        preferred_base: Option<usize>,
        size: usize,
        alignment: usize,
    ) -> OsResult<VirtualRegion> {
        let align = validate_reserve_args(size, alignment)?;
        if let Some(hint) = preferred_base
            && hint != 0
            && hint.is_multiple_of(align)
        {
            // SAFETY: probing exact preferred base address with PAGE_NOACCESS; falls back if unavailable.
            let ptr =
                unsafe { VirtualAlloc(hint as *const c_void, size, MEM_RESERVE, PAGE_NOACCESS) };
            if !ptr.is_null() {
                return Ok(VirtualRegion::from_raw(ptr as usize, size, false));
            }
        }
        self.reserve(size, alignment)
    }

    fn reserve_watched(&self, size: usize, alignment: usize) -> OsResult<VirtualRegion> {
        self.reserve_internal(size, alignment, true)
    }

    fn commit(
        &self,
        region: &VirtualRegion,
        offset: usize,
        size: usize,
        prot: MemoryProtection,
    ) -> OsResult<()> {
        let addr = validate_subrange(region, offset, size, self.page_size)?;
        // SAFETY: `addr..addr+size` is strictly within the reserved `VirtualRegion`.
        let ptr =
            unsafe { VirtualAlloc(addr as *const c_void, size, MEM_COMMIT, to_win32_prot(prot)) };
        if ptr.is_null() {
            return Err(OsError::OutOfMemory);
        }
        Ok(())
    }

    fn decommit(&self, region: &VirtualRegion, offset: usize, size: usize) -> OsResult<()> {
        let addr = validate_subrange(region, offset, size, self.page_size)?;
        // SAFETY: `addr..addr+size` is strictly within `region`.
        let ok = unsafe { VirtualFree(addr as *mut c_void, size, MEM_DECOMMIT) };
        if ok == 0 {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }
        Ok(())
    }

    fn protect(
        &self,
        region: &VirtualRegion,
        offset: usize,
        size: usize,
        prot: MemoryProtection,
    ) -> OsResult<()> {
        let addr = validate_subrange(region, offset, size, self.page_size)?;
        let mut old: PAGE_PROTECTION_FLAGS = 0;
        // SAFETY: `addr..addr+size` is strictly within `region`.
        let ok =
            unsafe { VirtualProtect(addr as *const c_void, size, to_win32_prot(prot), &mut old) };
        if ok == 0 {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }
        Ok(())
    }

    fn free(&self, region: VirtualRegion) -> OsResult<()> {
        if region.base() == 0 {
            return Err(OsError::InvalidAddress);
        }
        // SAFETY: `region.base()` is the base address of a `VirtualAlloc(MEM_RESERVE)` block.
        let ok = unsafe { VirtualFree(region.base() as *mut c_void, 0, MEM_RELEASE) };
        if ok == 0 {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }
        Ok(())
    }
}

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
}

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
        }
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

        let max_pages = size.div_ceil(self.page_size).max(1);
        let mut addrs: Vec<*mut c_void> = vec![std::ptr::null_mut(); max_pages];
        let mut count = max_pages;
        let mut granularity = 0u32;
        let flags = if reset { WRITE_WATCH_FLAG_RESET } else { 0 };

        // SAFETY: `base..base+size` is a live `MEM_WRITE_WATCH` reservation and `addrs` holds `count` slots.
        let status = unsafe {
            GetWriteWatch(
                flags,
                base as *const c_void,
                size,
                addrs.as_mut_ptr(),
                &mut count,
                &mut granularity,
            )
        };
        if status != 0 {
            return Err(OsError::Io(std::io::Error::last_os_error()));
        }

        let dirty: Vec<usize> = addrs[..count].iter().map(|&p| p as usize).collect();
        if let Some(cb) = callback {
            for &addr in &dirty {
                cb(addr);
            }
        }
        Ok(dirty)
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

/// Windows `QueryPerformanceCounter` / `QueryPerformanceFrequency` [`HostClock`] backend.
#[derive(Debug, Clone, Copy)]
pub struct WindowsClock {
    frequency_hz: u64,
}

impl WindowsClock {
    /// Construct a [`WindowsClock`] caching `QueryPerformanceFrequency`.
    #[must_use]
    pub fn new() -> Self {
        let mut freq = 0i64;
        // SAFETY: `QueryPerformanceFrequency` always succeeds on Windows Vista+.
        unsafe { QueryPerformanceFrequency(&mut freq) };
        Self {
            frequency_hz: (freq.max(1)) as u64,
        }
    }
}

impl Default for WindowsClock {
    fn default() -> Self {
        Self::new()
    }
}

impl HostClock for WindowsClock {
    fn now_ticks(&self) -> u64 {
        let mut count = 0i64;
        // SAFETY: `QueryPerformanceCounter` always succeeds on Windows Vista+.
        unsafe { QueryPerformanceCounter(&mut count) };
        count.max(0) as u64
    }

    fn frequency_hz(&self) -> u64 {
        self.frequency_hz
    }

    fn sleep(&self, duration: Duration) {
        std::thread::sleep(duration);
    }
}
