//! Without tracking asked for, the hooks keep nothing and nothing can be tracked. A program of
//! its own: the unit tests turn tracking on for their whole process.

#![cfg(windows)]

use std::sync::Arc;

use nyxia_os::memory::{HostMemory, MemoryProtection, PhysicalMapping};
use nyxia_os::physical::PhysicalSection;
use nyxia_os::{WindowsMemory, write_track};

#[test]
fn with_tracking_off_mapping_reading_and_device_access_keep_nothing() {
    if std::env::var_os(write_track::ENV).is_some() {
        return;
    }
    let size = 64 * 1024;
    let memory = WindowsMemory::new();
    let section = Arc::new(PhysicalSection::allocate(size).expect("section"));
    let region = memory
        .reserve_physical_at(None, size, size)
        .expect("reserve");
    memory
        .map_physical_runs(
            &region,
            0,
            size,
            &[PhysicalMapping {
                va_offset: 0,
                len: size,
                section: Arc::clone(&section),
                section_offset: 0,
            }],
        )
        .expect("map");
    let base = region.base();
    drop(write_track::host_write(base, size));
    write_track::device_access(base, size);
    assert!(
        write_track::default_write_tracker()
            .track(base, size)
            .is_none()
    );
    memory
        .protect(&region, 0, size, MemoryProtection::ReadOnly)
        .expect("protect");
    memory.free(region).expect("free");
    assert!(!write_track::noted_anything());
}
