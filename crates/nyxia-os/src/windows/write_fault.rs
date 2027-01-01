//! The Windows half of [`crate::write_track`]: protection changes and the handler that receives
//! the write faults.

use std::ffi::c_void;
use std::sync::OnceLock;

use windows_sys::Win32::Foundation::{GetLastError, SetLastError};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_PROTECTION_FLAGS, PAGE_READONLY, PAGE_READWRITE,
    VirtualProtect, VirtualQuery,
};
use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};

pub(crate) const SUPPORTED: bool = true;

const EXCEPTION_ACCESS_VIOLATION: u32 = 0xC000_0005;
const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
const EXCEPTION_CONTINUE_SEARCH: i32 = 0;

#[repr(C)]
pub(super) struct ExceptionRecord {
    pub(super) code: u32,
    flags: u32,
    record: *const ExceptionRecord,
    address: *const c_void,
    pub(super) parameters: u32,
    pub(super) information: [usize; 15],
}

#[repr(C)]
pub(super) struct ExceptionPointers {
    pub(super) record: *const ExceptionRecord,
    context: *const c_void,
}

pub(super) type Handler = unsafe extern "system" fn(*const ExceptionPointers) -> i32;

#[link(name = "kernel32")]
unsafe extern "system" {
    pub(super) fn AddVectoredExceptionHandler(first: u32, handler: Handler) -> *mut c_void;
}

/// Let a write to a tracked page through. It may run with another program's thread locals
/// installed, so it uses none, and it leaves the last error as it found it.
unsafe extern "system" fn on_exception(pointers: *const ExceptionPointers) -> i32 {
    if pointers.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: the system passes live exception pointers to a vectored handler.
    let record = unsafe { (*pointers).record };
    if record.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: checked non-null; the record lives until the handler returns.
    let record = unsafe { &*record };
    // Parameter 0 is 1 for a write, parameter 1 the address.
    if record.code != EXCEPTION_ACCESS_VIOLATION
        || record.parameters < 2
        || record.information[0] != 1
    {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    // SAFETY: reads and writes the calling thread's own last-error value.
    let error = unsafe { GetLastError() };
    let handled = crate::write_track::on_write_fault(record.information[1]);
    // SAFETY: as above.
    unsafe { SetLastError(error) };
    if handled {
        EXCEPTION_CONTINUE_EXECUTION
    } else {
        EXCEPTION_CONTINUE_SEARCH
    }
}

pub(crate) fn page_size() -> usize {
    static PAGE: OnceLock<usize> = OnceLock::new();
    *PAGE.get_or_init(|| {
        let mut info = SYSTEM_INFO::default();
        // SAFETY: writes one `SYSTEM_INFO` into the local.
        unsafe { GetSystemInfo(&raw mut info) };
        (info.dwPageSize as usize).max(4096)
    })
}

/// Register the handler, ahead of those already registered. It stays for the process's life.
pub(crate) fn install_handler() -> bool {
    static INSTALLED: OnceLock<bool> = OnceLock::new();
    *INSTALLED.get_or_init(|| {
        // Read the page size here, so that the handler never initialises it.
        page_size();
        // SAFETY: `on_exception` matches the handler signature and is never removed.
        !unsafe { AddVectoredExceptionHandler(1, on_exception) }.is_null()
    })
}

/// Set committed pages of one allocation to read and write, or to read only.
pub(crate) fn set_writable(addr: usize, len: usize, writable: bool) -> bool {
    let protection = if writable {
        PAGE_READWRITE
    } else {
        PAGE_READONLY
    };
    let mut old: PAGE_PROTECTION_FLAGS = 0;
    // SAFETY: changing the protection of an address range touches no Rust object; a range that
    // is not committed memory of one allocation is refused by the call.
    unsafe { VirtualProtect(addr as *const c_void, len, protection, &mut old) != 0 }
}

/// Whether all of `[addr, addr + len)` is committed, read and write.
pub(crate) fn is_read_write(addr: usize, len: usize) -> bool {
    let Some(end) = addr.checked_add(len) else {
        return false;
    };
    let mut at = addr;
    while at < end {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: `VirtualQuery` takes the address as a value and writes at most `size_of`
        // bytes into `info`.
        let written = unsafe {
            VirtualQuery(
                at as *const c_void,
                &raw mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if written == 0 || info.State != MEM_COMMIT || info.Protect != PAGE_READWRITE || next <= at
        {
            return false;
        }
        at = next;
    }
    true
}
