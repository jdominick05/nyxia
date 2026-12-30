use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

use crate::system_memory::{HostSystemMemory, SystemMemoryStatus};

/// Windows `GlobalMemoryStatusEx` [`HostSystemMemory`] backend.
#[derive(Debug, Clone, Copy, Default)]
pub struct WindowsSystemMemory;

impl HostSystemMemory for WindowsSystemMemory {
    fn status(&self) -> SystemMemoryStatus {
        let mut status = MEMORYSTATUSEX {
            dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
            dwMemoryLoad: 0,
            ullTotalPhys: 0,
            ullAvailPhys: 0,
            ullTotalPageFile: 0,
            ullAvailPageFile: 0,
            ullTotalVirtual: 0,
            ullAvailVirtual: 0,
            ullAvailExtendedVirtual: 0,
        };
        // SAFETY: `status.dwLength` is the size of the structure, which is valid for writes.
        if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 {
            return SystemMemoryStatus::default();
        }
        SystemMemoryStatus {
            total_physical_bytes: Some(status.ullTotalPhys).filter(|&bytes| bytes > 0),
            available_physical_bytes: Some(status.ullAvailPhys),
            available_commit_bytes: Some(status.ullAvailPageFile),
        }
    }
}
