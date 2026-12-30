use crate::system_memory::{HostSystemMemory, SystemMemoryStatus, parse_meminfo};

/// Linux `/proc/meminfo` [`HostSystemMemory`] backend.
#[derive(Debug, Clone, Copy, Default)]
pub struct LinuxSystemMemory;

impl HostSystemMemory for LinuxSystemMemory {
    fn status(&self) -> SystemMemoryStatus {
        std::fs::read_to_string("/proc/meminfo")
            .map(|text| parse_meminfo(&text))
            .unwrap_or_default()
    }
}
