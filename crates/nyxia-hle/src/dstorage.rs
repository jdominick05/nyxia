//! Clean-room Win64 COM `DirectStorage` HLE backed by [`nyxia_vfs::TitleVfs`].
//!
//! Implemented strictly from public Microsoft DirectStorage documentation.

use std::cell::{Cell, RefCell};
use std::collections::{HashSet, VecDeque};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use nyxia_vfs::{TitleVfs, VfsFileHandle};

use crate::bcpack::{BcPackError, BcPackMode, BcPackTableSet, BcPackTables};
use crate::exports::ExportRegistry;
use crate::gamecore::{
    PhysicalPageIoError, XMEM_PAGE_SIZE_DEFAULT, read_physical_pages, validate_physical_pages,
    write_physical_pages,
};
use crate::gdk::{E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_POINTER, S_OK};
use crate::kernel::{KernelContext, VirtualRangePin, translate_guest_path};

/// Canonical `IID_IUnknown` (`{00000000-0000-0000-C000-000000000046}`).
pub const IID_IUNKNOWN: [u8; 16] = [
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xC0, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x46,
];
/// Canonical `IID_IDStorageFactory` (`{6924ea0c-c3cd-4826-b10a-f64f4ed927c1}`).
pub const IID_IDSTORAGE_FACTORY: [u8; 16] = [
    0x0c, 0xea, 0x24, 0x69, 0xcd, 0xc3, 0x26, 0x48, 0xb1, 0x0a, 0xf6, 0x4f, 0x4e, 0xd9, 0x27, 0xc1,
];
/// Canonical `IID_IDStorageFactoryX` (`{fb3b54ac-bf82-463a-b777-73195837864d}`).
pub const IID_IDSTORAGE_FACTORY_X: [u8; 16] = [
    0xac, 0x54, 0x3b, 0xfb, 0x82, 0xbf, 0x3a, 0x46, 0xb7, 0x77, 0x73, 0x19, 0x58, 0x37, 0x86, 0x4d,
];
/// Canonical `IID_IDStorageFactoryX1` (`{c74c2a5b-1e43-46a5-a224-9116358e1118}`).
pub const IID_IDSTORAGE_FACTORY_X1: [u8; 16] = [
    0x5b, 0x2a, 0x4c, 0xc7, 0x43, 0x1e, 0xa5, 0x46, 0xa2, 0x24, 0x91, 0x16, 0x35, 0x8e, 0x11, 0x18,
];
/// Canonical `IID_IDStorageFactoryX2` (`{62959d11-d45f-4884-a0a3-f7862ea243ae}`).
pub const IID_IDSTORAGE_FACTORY_X2: [u8; 16] = [
    0x11, 0x9d, 0x95, 0x62, 0x5f, 0xd4, 0x84, 0x48, 0xa0, 0xa3, 0xf7, 0x86, 0x2e, 0xa2, 0x43, 0xae,
];
/// Canonical `IID_IDStorageFile` (`{5de95e7b-955a-4868-a73c-243b29f4b8da}`, `dstorage.h`).
pub const IID_IDSTORAGE_FILE: [u8; 16] = [
    0x7b, 0x5e, 0xe9, 0x5d, 0x5a, 0x95, 0x68, 0x48, 0xa7, 0x3c, 0x24, 0x3b, 0x29, 0xf4, 0xb8, 0xda,
];
/// Canonical `IID_IDStorageStatusArray` (`{82397587-7cd5-453b-a02e-31379bd64656}`, `dstorage.h`).
pub const IID_IDSTORAGE_STATUS_ARRAY: [u8; 16] = [
    0x87, 0x75, 0x39, 0x82, 0xd5, 0x7c, 0x3b, 0x45, 0xa0, 0x2e, 0x31, 0x37, 0x9b, 0xd6, 0x46, 0x56,
];
/// Canonical `IID_IDStorageQueue` (`{cfdbd83f-9e06-4fda-8ea5-69042137f49b}`, `dstorage.h`).
pub const IID_IDSTORAGE_QUEUE: [u8; 16] = [
    0x3f, 0xd8, 0xdb, 0xcf, 0x06, 0x9e, 0xda, 0x4f, 0x8e, 0xa5, 0x69, 0x04, 0x21, 0x37, 0xf4, 0x9b,
];
/// Canonical `IID_IDStorageQueueX` (`{a3f6649a-8c2c-4b3a-8b6e-10186a04b9bc}`, `dstorage_xs.h`).
pub const IID_IDSTORAGE_QUEUE_X: [u8; 16] = [
    0x9a, 0x64, 0xf6, 0xa3, 0x2c, 0x8c, 0x3a, 0x4b, 0x8b, 0x6e, 0x10, 0x18, 0x6a, 0x04, 0xb9, 0xbc,
];
/// Canonical `IID_IDStorageQueueX1` (`{3c02cb0c-c050-4195-99a1-a1ce94ba33c5}`, `dstorage_xs.h`).
pub const IID_IDSTORAGE_QUEUE_X1: [u8; 16] = [
    0x0c, 0xcb, 0x02, 0x3c, 0x50, 0xc0, 0x95, 0x41, 0x99, 0xa1, 0xa1, 0xce, 0x94, 0xba, 0x33, 0xc5,
];
/// Canonical `IID_IDStorageQueueX2` (`{3af5c948-6297-426c-bffc-8f18959fb87b}`, `dstorage_xs.h`).
pub const IID_IDSTORAGE_QUEUE_X2: [u8; 16] = [
    0x48, 0xc9, 0xf5, 0x3a, 0x97, 0x62, 0x6c, 0x42, 0xbf, 0xfc, 0x8f, 0x18, 0x95, 0x9f, 0xb8, 0x7b,
];

/// Shared COM `IUnknown::QueryInterface` validation helper.
///
/// Mirrors the canonical `factory_query_interface` contract:
/// - `ppv == null` -> `E_POINTER`
/// - `this == null` -> `E_INVALIDARG`
/// - `riid == null` -> `*ppv = null`, returns `E_POINTER`
/// - `riid` in `supported_iids` -> invokes `add_ref(this)`, `*ppv = this`, returns `S_OK`
/// - otherwise -> `*ppv = null`, returns `E_NOINTERFACE`
///
/// # Safety
///
/// When non-null, `ppv` must be writable, `riid` must point to 16 readable bytes,
/// and `this` must be valid to pass to `add_ref`.
pub(crate) unsafe fn query_interface_checked(
    this: *mut c_void,
    riid: *const u8,
    ppv: *mut *mut c_void,
    supported_iids: &[[u8; 16]],
    add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if this.is_null() {
        return E_INVALIDARG;
    }
    if riid.is_null() {
        // SAFETY: `ppv` is non-null and writable.
        unsafe { *ppv = std::ptr::null_mut() };
        return E_POINTER;
    }
    // SAFETY: `riid` is non-null and points to a 16-byte COM GUID.
    let iid = unsafe { *(riid as *const [u8; 16]) };
    if supported_iids.contains(&iid) {
        // SAFETY: `this` is non-null and valid for `add_ref`; `ppv` is writable.
        unsafe {
            add_ref(this);
            *ppv = this;
        }
        S_OK
    } else {
        // SAFETY: `ppv` is non-null and writable.
        unsafe { *ppv = std::ptr::null_mut() };
        E_NOINTERFACE
    }
}

/// Format a 16-byte COM `GUID` pointer as `{XXXXXXXX-XXXX-XXXX-XXXX-XXXXXXXXXXXX}` or `<null>`.
///
/// # Safety
///
/// When `riid` is non-null, it must point to at least 16 readable bytes.
pub(crate) unsafe fn format_riid(riid: *const u8) -> String {
    if riid.is_null() {
        return "<null>".to_string();
    }
    // SAFETY: caller guarantees `riid` points to a readable 16-byte COM GUID when non-null.
    let b = unsafe { std::slice::from_raw_parts(riid, 16) };
    let d1 = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let d2 = u16::from_le_bytes([b[4], b[5]]);
    let d3 = u16::from_le_bytes([b[6], b[7]]);
    format!(
        "{{{d1:08X}-{d2:04X}-{d3:04X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}}}",
        b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]
    )
}

/// `E_NOTIMPL` (`0x80004001`).
pub const E_NOTIMPL: i32 = 0x8000_4001u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_FILE_NOT_FOUND)` (`0x80070002`).
pub const E_FILE_NOT_FOUND: i32 = 0x8007_0002u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_HANDLE_EOF)` (`0x80070026`).
pub const E_HANDLE_EOF: i32 = 0x8007_0026u32 as i32;
/// `DSTORAGE_REQUEST_SOURCE_FILE` (`0`).
pub const DSTORAGE_REQUEST_SOURCE_FILE: u64 = 0;
/// `DSTORAGE_REQUEST_SOURCE_MEMORY` (`1`).
pub const DSTORAGE_REQUEST_SOURCE_MEMORY: u64 = 1;
/// `DSTORAGE_REQUEST_DESTINATION_MEMORY` (`0`).
pub const DSTORAGE_REQUEST_DESTINATION_MEMORY: u32 = 0;

/// Public `DSTORAGE_CONFIGURATION` (`#[repr(C)]`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DStorageConfiguration {
    /// Number of submit threads.
    pub num_submit_threads: u32,
    /// Number of built-in CPU decompression threads.
    pub num_built_in_cpu_decompression_threads: i32,
    /// Force mapping layer (`BOOL`).
    pub force_mapping_layer: u32,
    /// Disable BypassIO (`BOOL`).
    pub disable_bypass_io: u32,
    /// Disable telemetry (`BOOL`).
    pub disable_telemetry: u32,
    /// Disable GPU decompression metacommand (`BOOL`).
    pub disable_gpu_decompression_metacommand: u32,
    /// Disable GPU decompression (`BOOL`).
    pub disable_gpu_decompression: u32,
}

/// Public `DSTORAGE_QUEUE_DESC` (Windows `dstorage.h`, `#[repr(C)]`, 32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DStorageQueueDesc {
    /// Source type (`DSTORAGE_REQUEST_SOURCE_FILE` or `DSTORAGE_REQUEST_SOURCE_MEMORY`).
    pub source_type: u64,
    /// Maximum number of requests the queue can hold.
    pub capacity: u16,
    /// Queue priority (`DSTORAGE_PRIORITY`).
    pub priority: i8,
    /// Optional ANSI queue name.
    pub name: *const u8,
    /// Optional `ID3D12Device*`.
    pub device: *mut c_void,
}

impl Default for DStorageQueueDesc {
    fn default() -> Self {
        Self {
            source_type: DSTORAGE_REQUEST_SOURCE_FILE,
            capacity: 256,
            priority: 0,
            name: std::ptr::null(),
            device: std::ptr::null_mut(),
        }
    }
}

/// Public GDK `DSTORAGE_QUEUE_DESC` (Xbox `dstorage_xs.h`, `#[repr(C)]`, 24 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DStorageQueueDescXbox {
    /// Source type (`DSTORAGE_REQUEST_SOURCE_FILE` or `DSTORAGE_REQUEST_SOURCE_MEMORY`).
    pub source_type: u64,
    /// Maximum number of requests the queue can hold.
    pub capacity: u16,
    /// Queue priority (`DSTORAGE_PRIORITY`).
    pub priority: i8,
    /// Optional ANSI queue name.
    pub name: *const u8,
}

impl Default for DStorageQueueDescXbox {
    fn default() -> Self {
        Self {
            source_type: DSTORAGE_REQUEST_SOURCE_FILE,
            capacity: 256,
            priority: 0,
            name: std::ptr::null(),
        }
    }
}

/// Public GDK `DSTORAGE_QUEUE_DESC1` (Xbox `dstorage_xs.h`, `#[repr(C)]`, 32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DStorageQueueDesc1 {
    /// Source type (`DSTORAGE_REQUEST_SOURCE_FILE` or `DSTORAGE_REQUEST_SOURCE_MEMORY`).
    pub source_type: u64,
    /// Maximum number of requests the queue can hold.
    pub capacity: u16,
    /// Queue priority (`DSTORAGE_PRIORITY`).
    pub priority: i8,
    /// Optional ANSI queue name.
    pub name: *const u8,
    /// Queue creation options (`DSTORAGE_QUEUE_OPTIONS`).
    pub options: u64,
}

impl Default for DStorageQueueDesc1 {
    fn default() -> Self {
        Self {
            source_type: DSTORAGE_REQUEST_SOURCE_FILE,
            capacity: 256,
            priority: 0,
            name: std::ptr::null(),
            options: 0,
        }
    }
}

/// Public GDK `DSTORAGE_PRIORITY_STATS` (`#[repr(C)]`, 48 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DStoragePriorityStats {
    /// Current number of queues at this priority.
    pub current_queue_count: u32,
    /// Peak number of queues at this priority.
    pub max_queue_count: u32,
    /// Cumulative number of queues created at this priority.
    pub cumulative_queue_count: u32,
    /// Total number of status entries enqueued.
    pub total_status_count: u32,
    /// Total number of fence signals enqueued.
    pub total_fence_count: u32,
    /// Number of pending requests.
    pub pending_request_count: u32,
    /// Total number of requests processed.
    pub total_request_count: u32,
    /// Total source bytes across requests.
    pub total_request_source_byte_count: u64,
    /// Total destination bytes across requests.
    pub total_request_destination_byte_count: u64,
}

/// Public GDK `DSTORAGE_STATS` (`#[repr(C)]`, 256 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DStorageStats {
    /// Statistics for low-priority queues.
    pub low_priority_stats: DStoragePriorityStats,
    /// Statistics for normal-priority queues.
    pub normal_priority_stats: DStoragePriorityStats,
    /// Statistics for high-priority queues.
    pub high_priority_stats: DStoragePriorityStats,
    /// Statistics for realtime-priority queues.
    pub realtime_priority_stats: DStoragePriorityStats,
    /// Current number of open virtual disks.
    pub current_open_virtual_disk_count: u8,
    /// Peak number of open virtual disks.
    pub max_open_virtual_disk_count: u8,
    /// Cumulative number of virtual disks opened.
    pub cumulative_open_virtual_disk_count: u32,
    /// Number of pending storage requests.
    pub pending_storage_request_count: u32,
    /// Total number of storage requests.
    pub total_storage_request_count: u32,
    /// Number of storage retries.
    pub storage_retries: u32,
    /// Number of storage errors.
    pub storage_errors: u32,
    /// Number of pending decompression requests.
    pub pending_decompression_request_count: u32,
    /// Total number of decompression requests.
    pub total_decompression_request_count: u32,
    /// Number of decompression errors.
    pub decompression_errors: u32,
    /// Number of staging buffer stalls.
    pub staging_buffer_stall_count: u32,
    /// Current number of open files.
    pub current_open_file_count: u32,
    /// Peak number of open files.
    pub max_open_file_count: u32,
    /// Cumulative number of files opened.
    pub cumulative_open_file_count: u32,
    /// Current title memory usage in bytes.
    pub current_title_memory_usage_bytes: u32,
    /// Peak title memory usage in bytes.
    pub max_title_memory_usage_bytes: u32,
    /// Total error count.
    pub error_count: u32,
}

/// Public `DSTORAGE_REQUEST_OPTIONS` 128-bit bitfield (`#[repr(C)]`, 16 bytes).
///
/// Matches `dstorage.h`:
/// - `words[0]` bits `0..8`: `CompressionFormat` (`0` = None)
/// - `words[0]` bits `8..64`: `GaclTransformType` / `Reserved1`
/// - `words[1]` bit `0`: `SourceType` (`0` = File, `1` = Memory)
/// - `words[1]` bits `1..8`: `DestinationType` (`0` = Memory)
/// - `words[1]` bits `8..64`: `Reserved`
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DStorageRequestOptions {
    /// Raw 128-bit options storage (`[lo, hi]`).
    pub words: [u64; 2],
}

impl DStorageRequestOptions {
    /// Construct request options from `source_type`, `destination_type`, and `compression_format`.
    #[must_use]
    pub const fn new(source_type: u64, destination_type: u32, compression_format: u32) -> Self {
        let lo = (compression_format as u64) & 0xFF;
        let hi = (source_type & 0x1) | (((destination_type as u64) & 0x7F) << 1);
        Self { words: [lo, hi] }
    }

    /// Extract `CompressionFormat` (`0` = None).
    #[must_use]
    pub const fn compression_format(self) -> u32 {
        (self.words[0] & 0xFF) as u32
    }

    /// Extract `SourceType` bit (`0` = File, `1` = Memory).
    #[must_use]
    pub const fn source_type(self) -> u64 {
        self.words[1] & 0x1
    }

    /// Extract `DestinationType` bits (`0` = Memory).
    #[must_use]
    pub const fn destination_type(self) -> u32 {
        ((self.words[1] >> 1) & 0x7F) as u32
    }
}

/// Public `DSTORAGE_SOURCE_FILE` (`#[repr(C)]`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DStorageSourceFile {
    /// `IDStorageFile*` pointer.
    pub source: *mut c_void,
    /// Byte offset within the file.
    pub offset: u64,
    /// Number of bytes to read.
    pub size: u32,
}

/// Public `DSTORAGE_SOURCE_MEMORY` (`#[repr(C)]`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DStorageSourceMemory {
    /// Source memory pointer.
    pub source: *const c_void,
    /// Number of bytes to copy.
    pub size: u32,
}

/// Public `DSTORAGE_SOURCE` union (`#[repr(C)]`).
#[repr(C)]
#[derive(Clone, Copy)]
pub union DStorageSource {
    /// File source descriptor.
    pub file: DStorageSourceFile,
    /// Memory source descriptor.
    pub memory: DStorageSourceMemory,
}

/// Public `DSTORAGE_DESTINATION_MEMORY` (`#[repr(C)]`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DStorageDestinationMemory {
    /// Destination memory pointer.
    pub buffer: *mut c_void,
    /// Destination buffer size in bytes.
    pub size: u32,
}

/// Public `DSTORAGE_DESTINATION` union (`#[repr(C)]`, 40 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub union DStorageDestination {
    /// Memory destination descriptor.
    pub memory: DStorageDestinationMemory,
    /// Raw union sizing padding matching `DSTORAGE_DESTINATION` in `dstorage.h`.
    pub raw: [u8; 40],
}

/// Maximum single DirectStorage Xbox request transfer size (512 MiB).
const MAX_DSTORAGE_REQUEST_BYTES: usize = 512 * 1024 * 1024;

/// Public `DSTORAGE_REQUEST` (`#[repr(C)]`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DStorageRequest {
    /// Request options bitfield.
    pub options: DStorageRequestOptions,
    /// Source descriptor.
    pub source: DStorageSource,
    /// Destination descriptor.
    pub destination: DStorageDestination,
    /// Uncompressed size in bytes.
    pub uncompressed_size: u32,
    /// User-defined cancellation tag.
    pub cancellation_tag: u64,
    /// Optional ANSI request name.
    pub name: *const u8,
}

/// Public Xbox GDK `DSTORAGE_REQUEST_OPTIONS` (`dstorage_xs.h`, `#[repr(C)]`, 8 bytes).
///
/// Bit layout of `as_u64`:
/// - bit `0`: `ZlibDecompress` (`bool`)
/// - bits `1..=4`: `BcpackMode` (`0` = None)
/// - bits `5..=20`: `SwizzleMode` (`0` = None)
/// - bit `21`: `DestinationIsPhysicalPages` (`bool`)
/// - bit `22`: `SourceType` (`0` = File, `1` = Memory)
/// - bit `23`: `SourceIsPhysicalPages` (`bool`)
/// - bits `24..=63`: reserved
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DStorageRequestOptionsXbox {
    /// Raw 64-bit options bitfield (`AsUINT64`).
    pub as_u64: u64,
}

impl DStorageRequestOptionsXbox {
    /// Construct Xbox request options from individual bitfield components.
    #[must_use]
    pub const fn new(
        source_type: u32,
        zlib_decompress: bool,
        bcpack_mode: u32,
        swizzle_mode: u16,
        destination_is_physical_pages: bool,
        source_is_physical_pages: bool,
    ) -> Self {
        let as_u64 = (zlib_decompress as u64)
            | (((bcpack_mode as u64) & 0xF) << 1)
            | ((swizzle_mode as u64) << 5)
            | ((destination_is_physical_pages as u64) << 21)
            | (((source_type as u64) & 0x1) << 22)
            | ((source_is_physical_pages as u64) << 23);
        Self { as_u64 }
    }

    /// Return `true` when RFC 1950 zlib decompression is requested (bit 0).
    #[must_use]
    pub const fn zlib_decompress(self) -> bool {
        (self.as_u64 & 0x1) != 0
    }

    /// Return `BcpackMode` (bits `1..=4`, `0` = None).
    #[must_use]
    pub const fn bcpack_mode(self) -> u32 {
        ((self.as_u64 >> 1) & 0xF) as u32
    }

    /// Return `SwizzleMode` (bits `5..=20`, `0` = None).
    #[must_use]
    pub const fn swizzle_mode(self) -> u16 {
        ((self.as_u64 >> 5) & 0xFFFF) as u16
    }

    /// Return `true` when the destination uses physical pages (bit 21).
    #[must_use]
    pub const fn destination_is_physical_pages(self) -> bool {
        ((self.as_u64 >> 21) & 0x1) != 0
    }

    /// Return `SourceType` (bit 22: `0` = File, `1` = Memory).
    #[must_use]
    pub const fn source_type(self) -> u32 {
        ((self.as_u64 >> 22) & 0x1) as u32
    }

    /// Return `true` when the source uses physical pages (bit 23).
    #[must_use]
    pub const fn source_is_physical_pages(self) -> bool {
        ((self.as_u64 >> 23) & 0x1) != 0
    }
}

/// Physical-page destination variant of Xbox GDK `DSTORAGE_REQUEST`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DStorageRequestDestinationPagesXbox {
    /// Array of destination physical page numbers.
    pub destination_page_array: *const usize,
    /// Byte offset within the first destination page.
    pub destination_page_offset: u16,
}

/// Destination union of Xbox GDK `DSTORAGE_REQUEST` (`#[repr(C)]`, 16 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub union DStorageRequestDestinationXbox {
    /// Virtual destination memory pointer.
    pub destination: *mut c_void,
    /// Physical-page destination descriptor.
    pub pages: DStorageRequestDestinationPagesXbox,
}

/// File source variant of Xbox GDK `DSTORAGE_REQUEST` (`#[repr(C)]`, 16 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DStorageRequestSourceFileXbox {
    /// `IDStorageFile*` pointer.
    pub file: *mut c_void,
    /// Byte offset within the file.
    pub file_offset: u64,
}

/// Physical-page source variant of Xbox GDK `DSTORAGE_REQUEST` (`#[repr(C)]`, 16 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DStorageRequestSourcePagesXbox {
    /// Array of source physical page numbers.
    pub source_page_array: *const usize,
    /// Byte offset within the first source page.
    pub source_page_offset: u16,
}

/// Source union of Xbox GDK `DSTORAGE_REQUEST` (`#[repr(C)]`, 16 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub union DStorageRequestSourceXbox {
    /// File source descriptor.
    pub file: DStorageRequestSourceFileXbox,
    /// Virtual source memory pointer.
    pub source: *const c_void,
    /// Physical-page source descriptor.
    pub pages: DStorageRequestSourcePagesXbox,
}

/// Public Xbox GDK `DSTORAGE_REQUEST` (`dstorage_xs.h`, `#[repr(C)]`, 72 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct DStorageRequestXbox {
    /// Request options bitfield (`+0x00`, 8 bytes).
    pub options: DStorageRequestOptionsXbox,
    /// Destination descriptor (`+0x08`, 16 bytes).
    pub destination: DStorageRequestDestinationXbox,
    /// Destination buffer size in bytes (`+0x18`, 4 bytes + 4 pad).
    pub destination_size: u32,
    /// Source descriptor (`+0x20`, 16 bytes).
    pub source: DStorageRequestSourceXbox,
    /// Source read/copy size in bytes (`+0x30`, 4 bytes).
    pub source_size: u32,
    /// Intermediate decompression/transform buffer size in bytes (`+0x34`, 4 bytes).
    pub intermediate_size: u32,
    /// User-defined cancellation tag (`+0x38`, 8 bytes).
    pub cancellation_tag: u64,
    /// Optional ANSI request name (`+0x40`, 8 bytes).
    pub name: *const u8,
}

/// Win32 `BY_HANDLE_FILE_INFORMATION` (`#[repr(C)]`, 52 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ByHandleFileInformation {
    /// File attributes (`1` = read-only).
    pub dw_file_attributes: u32,
    /// Creation time (`FILETIME`).
    pub ft_creation_time: [u32; 2],
    /// Last access time (`FILETIME`).
    pub ft_last_access_time: [u32; 2],
    /// Last write time (`FILETIME`).
    pub ft_last_write_time: [u32; 2],
    /// Volume serial number.
    pub dw_volume_serial_number: u32,
    /// High 32 bits of file size.
    pub n_file_size_high: u32,
    /// Low 32 bits of file size.
    pub n_file_size_low: u32,
    /// Number of links.
    pub n_number_of_links: u32,
    /// High 32 bits of file index.
    pub n_file_index_high: u32,
    /// Low 32 bits of file index.
    pub n_file_index_low: u32,
}

/// Public `DSTORAGE_QUEUE_INFO` (`#[repr(C)]`, 40 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DStorageQueueInfo {
    /// Queue creation descriptor.
    pub desc: DStorageQueueDesc,
    /// Number of empty slots available in the queue.
    pub empty_slot_count: u16,
    /// Number of requests until auto-submit triggers.
    pub request_count_until_auto_submit: u16,
}

/// Public GDK `DSTORAGE_QUEUE_INFO` (Xbox `dstorage_xs.h`, `#[repr(C)]`, 32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DStorageQueueInfoXbox {
    /// Xbox queue creation descriptor.
    pub desc: DStorageQueueDescXbox,
    /// Number of empty slots available in the queue.
    pub empty_slot_count: u16,
    /// Number of requests until auto-submit triggers.
    pub request_count_until_auto_submit: u16,
}

/// Public GDK `DSTORAGE_QUEUE_INFO1` (Xbox `dstorage_xs.h`, `#[repr(C)]`, 40 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DStorageQueueInfo1 {
    /// Xbox queue1 creation descriptor (includes `options` at +24).
    pub desc: DStorageQueueDesc1,
    /// Number of empty slots available in the queue.
    pub empty_slot_count: u16,
    /// Number of requests until auto-submit triggers.
    pub request_count_until_auto_submit: u16,
}

/// Clean-room `DSTORAGE_ERROR_RECORD` (`#[repr(C)]`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DStorageErrorRecord {
    /// Total number of failed requests since the last `RetrieveErrorRecord`.
    pub failure_count: u32,
    /// `HRESULT` of the first failure.
    pub first_failure_hresult: i32,
    /// Command type of the first failure.
    pub first_failure_command_type: u32,
    /// Cancellation tag of the failed request.
    pub failed_request_tag: u64,
}

/// COM vtable for Windows `IDStorageFactory` (`dstorage.h`, 8 slots).
#[repr(C)]
pub struct IDStorageFactoryVtbl {
    /// `IUnknown::QueryInterface`.
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, riid: *const u8, ppv: *mut *mut c_void) -> i32
    ),
    /// `IUnknown::AddRef`.
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IUnknown::Release`.
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IDStorageFactory::CreateQueue`.
    pub create_queue: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            desc: *const DStorageQueueDesc,
            riid: *const u8,
            ppv: *mut *mut c_void,
        ) -> i32
    ),
    /// `IDStorageFactory::OpenFile`.
    pub open_file: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            path: *const u16,
            riid: *const u8,
            ppv: *mut *mut c_void,
        ) -> i32
    ),
    /// `IDStorageFactory::CreateStatusArray`.
    pub create_status_array: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            capacity: u32,
            name: *const u8,
            riid: *const u8,
            ppv: *mut *mut c_void,
        ) -> i32
    ),
    /// `IDStorageFactory::SetDebugFlags`.
    pub set_debug_flags:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void, flags: u32)),
    /// `IDStorageFactory::SetStagingBufferSize`.
    pub set_staging_buffer_size:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void, size: u32) -> i32),
}

/// COM vtable for Xbox GDK `IDStorageFactoryX` / `X1` / `X2` (`dstorage_xs.h`, 11 slots).
#[repr(C)]
pub struct IDStorageFactoryX2Vtbl {
    /// `IUnknown::QueryInterface` (slot 0).
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, riid: *const u8, ppv: *mut *mut c_void) -> i32
    ),
    /// `IUnknown::AddRef` (slot 1).
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IUnknown::Release` (slot 2).
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IDStorageFactoryX::CreateQueue` (slot 3).
    pub create_queue: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            desc: *const DStorageQueueDescXbox,
            riid: *const u8,
            ppv: *mut *mut c_void,
        ) -> i32
    ),
    /// `IDStorageFactoryX::OpenFile` (slot 4).
    pub open_file: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            path: *const u16,
            riid: *const u8,
            ppv: *mut *mut c_void,
        ) -> i32
    ),
    /// `IDStorageFactoryX::CreateStatusArray` (slot 5).
    pub create_status_array: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            capacity: u32,
            name: *const u8,
            riid: *const u8,
            ppv: *mut *mut c_void,
        ) -> i32
    ),
    /// `IDStorageFactoryX::SetCpuAffinity` (slot 6).
    pub set_cpu_affinity:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void, affinity: u64)),
    /// `IDStorageFactoryX::SetDebugFlags` (slot 7).
    pub set_debug_flags:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void, flags: u32)),
    /// `IDStorageFactoryX::SetStagingBufferSize` (slot 8).
    pub set_staging_buffer_size:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void, size: u32) -> i32),
    /// `IDStorageFactoryX1::GetStats` (slot 9).
    pub get_stats:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void, stats: *mut DStorageStats)),
    /// `IDStorageFactoryX2::CreateQueue1` (slot 10).
    pub create_queue1: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(
            this: *mut c_void,
            desc: *const DStorageQueueDesc1,
            riid: *const u8,
            ppv: *mut *mut c_void,
        ) -> i32
    ),
}

/// COM vtable for `IDStorageFile`.
#[repr(C)]
pub struct IDStorageFileVtbl {
    /// `IUnknown::QueryInterface`.
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, riid: *const u8, ppv: *mut *mut c_void) -> i32
    ),
    /// `IUnknown::AddRef`.
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IUnknown::Release`.
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IDStorageFile::Close`.
    pub close: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void)),
    /// `IDStorageFile::GetFileInformation`.
    pub get_file_information: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, info: *mut ByHandleFileInformation) -> i32
    ),
}

/// COM vtable for `IDStorageQueue`.
#[repr(C)]
pub struct IDStorageQueueVtbl {
    /// `IUnknown::QueryInterface`.
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, riid: *const u8, ppv: *mut *mut c_void) -> i32
    ),
    /// `IUnknown::AddRef`.
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IUnknown::Release`.
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IDStorageQueue::EnqueueRequest`.
    pub enqueue_request: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, request: *const DStorageRequest)
    ),
    /// `IDStorageQueue::EnqueueStatus`.
    pub enqueue_status: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, status_array: *mut c_void, index: u32)
    ),
    /// `IDStorageQueue::EnqueueSignal`.
    pub enqueue_signal: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, fence: *mut c_void, value: u64)
    ),
    /// `IDStorageQueue::EnqueueSetEvent`.
    pub enqueue_set_event:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void, handle: *mut c_void)),
    /// `IDStorageQueue::Submit`.
    pub submit: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void)),
    /// `IDStorageQueue::CancelRequestsWithTag`.
    pub cancel_requests_with_tag:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void, mask: u64, value: u64)),
    /// `IDStorageQueue::Close`.
    pub close: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void)),
    /// `IDStorageQueue::RetrieveErrorRecord`.
    pub retrieve_error_record: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, record: *mut DStorageErrorRecord)
    ),
    /// `IDStorageQueue::Query`.
    pub query: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, info: *mut DStorageQueueInfo)
    ),
}

/// COM vtable for Xbox GDK `IDStorageQueueX` / `X1` / `X2` (`dstorage_xs.h`, 14 slots).
#[repr(C)]
pub struct IDStorageQueueX2Vtbl {
    /// `IUnknown::QueryInterface` (slot 0).
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, riid: *const u8, ppv: *mut *mut c_void) -> i32
    ),
    /// `IUnknown::AddRef` (slot 1).
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IUnknown::Release` (slot 2).
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IDStorageQueueX::EnqueueRequest` (slot 3).
    pub enqueue_request: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, request: *const DStorageRequestXbox)
    ),
    /// `IDStorageQueueX::EnqueueStatus` (slot 4).
    pub enqueue_status: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, status_array: *mut c_void, index: u32)
    ),
    /// `IDStorageQueueX::EnqueueSignal` (slot 5).
    pub enqueue_signal: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, fence: *mut c_void, value: u64)
    ),
    /// `IDStorageQueueX::Submit` (slot 6).
    pub submit: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void)),
    /// `IDStorageQueueX::CancelRequestsWithTag` (slot 7).
    pub cancel_requests_with_tag:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void, mask: u64, value: u64)),
    /// `IDStorageQueueX::Close` (slot 8).
    pub close: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void)),
    /// `IDStorageQueueX::GetErrorEvent` (slot 9).
    pub get_error_event:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> *mut c_void),
    /// `IDStorageQueueX::RetrieveErrorRecord` (slot 10).
    pub retrieve_error_record: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, record: *mut DStorageErrorRecord)
    ),
    /// `IDStorageQueueX::Query` (slot 11).
    pub query: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, info: *mut DStorageQueueInfoXbox)
    ),
    /// `IDStorageQueueX1::EnqueueSetEvent` (slot 12).
    pub enqueue_set_event:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void, handle: *mut c_void)),
    /// `IDStorageQueueX2::Query1` (slot 13).
    pub query1: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, info: *mut DStorageQueueInfo1)
    ),
}

/// COM vtable for `IDStorageStatusArray`.
#[repr(C)]
pub struct IDStorageStatusArrayVtbl {
    /// `IUnknown::QueryInterface`.
    pub query_interface: nyxia_guest_fn_ptr!(
        unsafe extern "win64" fn(this: *mut c_void, riid: *const u8, ppv: *mut *mut c_void) -> i32
    ),
    /// `IUnknown::AddRef`.
    pub add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IUnknown::Release`.
    pub release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void) -> u32),
    /// `IDStorageStatusArray::IsComplete`.
    pub is_complete:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void, index: u32) -> bool),
    /// `IDStorageStatusArray::GetHResult`.
    pub get_hresult:
        nyxia_guest_fn_ptr!(unsafe extern "win64" fn(this: *mut c_void, index: u32) -> i32),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FactoryFlavor {
    Windows,
    Xbox,
}

#[repr(C)]
struct DStorageFactoryObject {
    lp_vtbl: *const c_void,
    refcount: AtomicU32,
    flavor: FactoryFlavor,
    vfs: Arc<dyn TitleVfs>,
}

#[repr(C)]
struct DStorageFileObject {
    lp_vtbl: *const IDStorageFileVtbl,
    refcount: AtomicU32,
    vfs: Arc<dyn TitleVfs>,
    handle: VfsFileHandle,
    file_size: u64,
    closed: AtomicBool,
}

#[derive(Clone, Copy)]
struct StatusEntry {
    complete: bool,
    hresult: i32,
}

#[repr(C)]
struct DStorageStatusArrayObject {
    lp_vtbl: *const IDStorageStatusArrayVtbl,
    refcount: AtomicU32,
    entries: Mutex<Vec<StatusEntry>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DStorageRequestResult {
    hr: i32,
    reason: &'static str,
    detail: u64,
}

impl DStorageRequestResult {
    const OK: Self = Self {
        hr: S_OK,
        reason: "ok",
        detail: 0,
    };

    const fn err(hr: i32, reason: &'static str, detail: u64) -> Self {
        Self { hr, reason, detail }
    }
}

static BCPACK_TABLES: Mutex<Option<Arc<BcPackTableSet>>> = Mutex::new(None);

/// Installs (or clears when `None`) the process-wide runtime BCPack reconstruction tables.
///
/// Each enqueued Xbox DirectStorage request clones the current `Arc<BcPackTableSet>` at
/// enqueue time, so concurrent reloads never alter in-flight request semantics.
pub fn set_bcpack_tables(tables: Option<Arc<BcPackTableSet>>) {
    let mut guard = BCPACK_TABLES.lock().unwrap_or_else(|e| e.into_inner());
    *guard = tables;
}

/// Returns a cloned handle to the currently installed runtime BCPack tables, if any.
#[must_use]
pub fn bcpack_tables() -> Option<Arc<BcPackTableSet>> {
    BCPACK_TABLES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

struct QueuedRequestXbox {
    req: DStorageRequestXbox,
    dst_pages: Option<Vec<u64>>,
    dst_page_offset: usize,
    src_pages: Option<Vec<u64>>,
    src_page_offset: usize,
    enqueue_error: Option<DStorageRequestResult>,
    bcpack_tables: Option<Arc<BcPackTableSet>>,
}

/// Number of 4-bit Xbox DirectStorage `BcpackMode` slots (`0..=15`, with `0` = none).
pub const DSTORAGE_BCPACK_MODE_COUNT: usize = 16;

/// Maximum number of distinct BCPack destination pages tracked before saturating.
pub const DSTORAGE_BCPACK_DISTINCT_DST_CAP: usize = 65_536;

/// High-bit tag distinguishing physical-page BCPack destination keys from virtual pages.
const BCPACK_DST_KEY_PHYS_BIT: u64 = 1u64 << 63;

/// Process-wide snapshot of DirectStorage completion-mechanism and BCPack telemetry.
///
/// Exposes aggregate counts only; raw guest addresses and physical page numbers (PFNs)
/// are never returned or formatted.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DStorageTelemetrySnapshot {
    /// Total `EnqueueStatus` operations accepted into queues.
    pub status_enqueued: u64,
    /// Total status array completions recorded with a success `HRESULT` (`>= 0`).
    pub status_completed_ok: u64,
    /// Total status array completions recorded with a failure `HRESULT` (`< 0`) or invalid slot.
    pub status_completed_err: u64,
    /// Total `EnqueueSetEvent` operations accepted into queues.
    pub event_enqueued: u64,
    /// Total queued event notifications successfully signaled during `Submit`.
    pub event_signaled: u64,
    /// Total queued event notifications that failed during `Submit`
    /// (missing `KernelContext` or invalid/closed event handle).
    pub event_failed: u64,
    /// Total `EnqueueSignal` operations accepted into queues.
    pub signal_enqueued: u64,
    /// Total queued `ID3D12Fence::Signal` invocations that returned a success `HRESULT` (`>= 0`).
    pub signal_signaled: u64,
    /// Total queued `ID3D12Fence::Signal` invocations that failed
    /// (null vtable/slot, uncallable slot, or `HRESULT < 0`).
    pub signal_failed: u64,
    /// Number of Xbox requests enqueued per 4-bit `BcpackMode` (`1..=15`; index `0` is unused).
    pub bcpack_requests: [u64; DSTORAGE_BCPACK_MODE_COUNT],
    /// Total destination bytes (`destination_size`) requested per 4-bit `BcpackMode`.
    pub bcpack_dst_bytes: [u64; DSTORAGE_BCPACK_MODE_COUNT],
    /// Number of physical-page-destination Xbox requests per 4-bit `BcpackMode`.
    pub bcpack_dst_phys_requests: [u64; DSTORAGE_BCPACK_MODE_COUNT],
    /// Number of Xbox BCPack requests that decompressed and wrote output with `S_OK` per mode.
    pub bcpack_completed: [u64; DSTORAGE_BCPACK_MODE_COUNT],
    /// Number of Xbox BCPack requests that failed validation, decompression, or write-back per
    /// mode (excluding `bcpack_missing_tables`).
    pub bcpack_failed: [u64; DSTORAGE_BCPACK_MODE_COUNT],
    /// Number of Xbox BCPack requests rejected with `E_NOTIMPL` due to missing runtime tables
    /// per mode.
    pub bcpack_missing_tables: [u64; DSTORAGE_BCPACK_MODE_COUNT],
    /// Count of distinct BCPack destination virtual pages / first PFNs observed across all
    /// non-zero BCPack modes (bounded by [`DSTORAGE_BCPACK_DISTINCT_DST_CAP`]).
    pub bcpack_distinct_dst_count: u64,
    /// `true` once distinct BCPack destination tracking exceeded
    /// [`DSTORAGE_BCPACK_DISTINCT_DST_CAP`] and stopped recording new keys.
    pub distinct_dst_saturated: bool,
}

static TELEMETRY_STATUS_ENQUEUED: AtomicU64 = AtomicU64::new(0);
static TELEMETRY_STATUS_COMPLETED_OK: AtomicU64 = AtomicU64::new(0);
static TELEMETRY_STATUS_COMPLETED_ERR: AtomicU64 = AtomicU64::new(0);
static TELEMETRY_EVENT_ENQUEUED: AtomicU64 = AtomicU64::new(0);
static TELEMETRY_EVENT_SIGNALED: AtomicU64 = AtomicU64::new(0);
static TELEMETRY_EVENT_FAILED: AtomicU64 = AtomicU64::new(0);
static TELEMETRY_SIGNAL_ENQUEUED: AtomicU64 = AtomicU64::new(0);
static TELEMETRY_SIGNAL_SIGNALED: AtomicU64 = AtomicU64::new(0);
static TELEMETRY_SIGNAL_FAILED: AtomicU64 = AtomicU64::new(0);
static TELEMETRY_BCPACK_REQUESTS: [AtomicU64; DSTORAGE_BCPACK_MODE_COUNT] =
    [const { AtomicU64::new(0) }; DSTORAGE_BCPACK_MODE_COUNT];
static TELEMETRY_BCPACK_DST_BYTES: [AtomicU64; DSTORAGE_BCPACK_MODE_COUNT] =
    [const { AtomicU64::new(0) }; DSTORAGE_BCPACK_MODE_COUNT];
static TELEMETRY_BCPACK_DST_PHYS_REQUESTS: [AtomicU64; DSTORAGE_BCPACK_MODE_COUNT] =
    [const { AtomicU64::new(0) }; DSTORAGE_BCPACK_MODE_COUNT];
static TELEMETRY_BCPACK_COMPLETED: [AtomicU64; DSTORAGE_BCPACK_MODE_COUNT] =
    [const { AtomicU64::new(0) }; DSTORAGE_BCPACK_MODE_COUNT];
static TELEMETRY_BCPACK_FAILED: [AtomicU64; DSTORAGE_BCPACK_MODE_COUNT] =
    [const { AtomicU64::new(0) }; DSTORAGE_BCPACK_MODE_COUNT];
static TELEMETRY_BCPACK_MISSING_TABLES: [AtomicU64; DSTORAGE_BCPACK_MODE_COUNT] =
    [const { AtomicU64::new(0) }; DSTORAGE_BCPACK_MODE_COUNT];
static TELEMETRY_BCPACK_DST_SATURATED: AtomicBool = AtomicBool::new(false);
static TELEMETRY_BCPACK_DISTINCT_DST: OnceLock<Mutex<DistinctDstTracker>> = OnceLock::new();

struct DistinctDstTracker {
    seen: HashSet<u64>,
    cap: usize,
    saturated: bool,
}

impl DistinctDstTracker {
    fn with_cap(cap: usize) -> Self {
        Self {
            seen: HashSet::new(),
            cap,
            saturated: false,
        }
    }

    /// Record a destination key; returns `true` when the tracker is saturated.
    fn record(&mut self, key: u64) -> bool {
        if self.saturated {
            return true;
        }
        if self.seen.contains(&key) {
            return false;
        }
        if self.seen.len() >= self.cap {
            self.saturated = true;
            return true;
        }
        self.seen.insert(key);
        false
    }

    fn count_and_saturated(&self) -> (u64, bool) {
        (self.seen.len() as u64, self.saturated)
    }

    #[cfg(test)]
    fn clear(&mut self) {
        self.seen.clear();
        self.saturated = false;
    }
}

fn record_bcpack_distinct_dst(key: u64) {
    if TELEMETRY_BCPACK_DST_SATURATED.load(Ordering::Relaxed) {
        return;
    }
    let tracker = TELEMETRY_BCPACK_DISTINCT_DST.get_or_init(|| {
        Mutex::new(DistinctDstTracker::with_cap(
            DSTORAGE_BCPACK_DISTINCT_DST_CAP,
        ))
    });
    let mut guard = tracker.lock().unwrap_or_else(|e| e.into_inner());
    if guard.record(key) {
        TELEMETRY_BCPACK_DST_SATURATED.store(true, Ordering::Relaxed);
    }
}

fn capture_bcpack_dst_key(req: &DStorageRequestXbox) -> Option<u64> {
    if req.options.destination_is_physical_pages() {
        // SAFETY: `destination.pages` is active when `destination_is_physical_pages()` is set.
        let pages = unsafe { req.destination.pages };
        if pages.destination_page_array.is_null() || req.destination_size == 0 {
            return None;
        }
        let arr_addr = pages.destination_page_array as usize;
        let entry_bytes = std::mem::size_of::<usize>();
        let _pin = if let Some(ctx) = KernelContext::current() {
            if let Some(pin) = ctx.pin_virtual_range(arr_addr, entry_bytes) {
                Some(pin)
            } else if range_touches_tracked_virtual_allocation(&ctx, arr_addr, entry_bytes) {
                // Tracked guest memory that is uncommitted or inaccessible: fail closed.
                return None;
            } else {
                // Untracked host/test slice (same trust model as `queue_enqueue_request_xbox`).
                None
            }
        } else {
            None
        };
        // SAFETY: `destination_page_array` is non-null, `destination_size > 0`, and either
        // pinned in tracked guest memory or an untracked host slice.
        let first_pfn = unsafe { std::ptr::read_unaligned(pages.destination_page_array) as u64 };
        Some(BCPACK_DST_KEY_PHYS_BIT | (first_pfn & !BCPACK_DST_KEY_PHYS_BIT))
    } else {
        // SAFETY: `destination.destination` is active when `!destination_is_physical_pages()`.
        let dst_ptr = unsafe { req.destination.destination };
        if dst_ptr.is_null() {
            return None;
        }
        let page = (dst_ptr as u64) >> 12;
        Some(page & !BCPACK_DST_KEY_PHYS_BIT)
    }
}

fn record_bcpack_enqueue(req: &DStorageRequestXbox) {
    let mode = req.options.bcpack_mode() as usize;
    if mode == 0 || mode >= DSTORAGE_BCPACK_MODE_COUNT {
        return;
    }
    TELEMETRY_BCPACK_REQUESTS[mode].fetch_add(1, Ordering::Relaxed);
    TELEMETRY_BCPACK_DST_BYTES[mode].fetch_add(u64::from(req.destination_size), Ordering::Relaxed);
    if req.options.destination_is_physical_pages() {
        TELEMETRY_BCPACK_DST_PHYS_REQUESTS[mode].fetch_add(1, Ordering::Relaxed);
    }
    if let Some(key) = capture_bcpack_dst_key(req) {
        record_bcpack_distinct_dst(key);
    }
}

fn record_bcpack_outcome(mode_raw: u8, res: &DStorageRequestResult) {
    let mode = mode_raw as usize;
    if mode == 0 || mode >= DSTORAGE_BCPACK_MODE_COUNT {
        return;
    }
    if res.hr == S_OK {
        TELEMETRY_BCPACK_COMPLETED[mode].fetch_add(1, Ordering::Relaxed);
    } else if res.reason == "bcpack_missing_tables" {
        TELEMETRY_BCPACK_MISSING_TABLES[mode].fetch_add(1, Ordering::Relaxed);
    } else {
        TELEMETRY_BCPACK_FAILED[mode].fetch_add(1, Ordering::Relaxed);
    }
}

/// Capture a process-wide snapshot of DirectStorage completion and BCPack telemetry counters.
#[must_use]
pub fn dstorage_telemetry_snapshot() -> DStorageTelemetrySnapshot {
    let mut bcpack_requests = [0u64; DSTORAGE_BCPACK_MODE_COUNT];
    let mut bcpack_dst_bytes = [0u64; DSTORAGE_BCPACK_MODE_COUNT];
    let mut bcpack_dst_phys_requests = [0u64; DSTORAGE_BCPACK_MODE_COUNT];
    let mut bcpack_completed = [0u64; DSTORAGE_BCPACK_MODE_COUNT];
    let mut bcpack_failed = [0u64; DSTORAGE_BCPACK_MODE_COUNT];
    let mut bcpack_missing_tables = [0u64; DSTORAGE_BCPACK_MODE_COUNT];
    for mode in 0..DSTORAGE_BCPACK_MODE_COUNT {
        bcpack_requests[mode] = TELEMETRY_BCPACK_REQUESTS[mode].load(Ordering::Relaxed);
        bcpack_dst_bytes[mode] = TELEMETRY_BCPACK_DST_BYTES[mode].load(Ordering::Relaxed);
        bcpack_dst_phys_requests[mode] =
            TELEMETRY_BCPACK_DST_PHYS_REQUESTS[mode].load(Ordering::Relaxed);
        bcpack_completed[mode] = TELEMETRY_BCPACK_COMPLETED[mode].load(Ordering::Relaxed);
        bcpack_failed[mode] = TELEMETRY_BCPACK_FAILED[mode].load(Ordering::Relaxed);
        bcpack_missing_tables[mode] = TELEMETRY_BCPACK_MISSING_TABLES[mode].load(Ordering::Relaxed);
    }
    let (bcpack_distinct_dst_count, distinct_dst_saturated) =
        if let Some(tracker) = TELEMETRY_BCPACK_DISTINCT_DST.get() {
            let guard = tracker.lock().unwrap_or_else(|e| e.into_inner());
            guard.count_and_saturated()
        } else {
            (0, false)
        };
    DStorageTelemetrySnapshot {
        status_enqueued: TELEMETRY_STATUS_ENQUEUED.load(Ordering::Relaxed),
        status_completed_ok: TELEMETRY_STATUS_COMPLETED_OK.load(Ordering::Relaxed),
        status_completed_err: TELEMETRY_STATUS_COMPLETED_ERR.load(Ordering::Relaxed),
        event_enqueued: TELEMETRY_EVENT_ENQUEUED.load(Ordering::Relaxed),
        event_signaled: TELEMETRY_EVENT_SIGNALED.load(Ordering::Relaxed),
        event_failed: TELEMETRY_EVENT_FAILED.load(Ordering::Relaxed),
        signal_enqueued: TELEMETRY_SIGNAL_ENQUEUED.load(Ordering::Relaxed),
        signal_signaled: TELEMETRY_SIGNAL_SIGNALED.load(Ordering::Relaxed),
        signal_failed: TELEMETRY_SIGNAL_FAILED.load(Ordering::Relaxed),
        bcpack_requests,
        bcpack_dst_bytes,
        bcpack_dst_phys_requests,
        bcpack_completed,
        bcpack_failed,
        bcpack_missing_tables,
        bcpack_distinct_dst_count,
        distinct_dst_saturated,
    }
}

/// Format a sanitized, single-line diagnostic summary of a [`DStorageTelemetrySnapshot`].
///
/// Only aggregate counters are included; no addresses, PFNs, or paths are ever emitted.
#[must_use]
pub fn format_dstorage_telemetry_summary(snap: &DStorageTelemetrySnapshot) -> String {
    use std::fmt::Write;

    let mut total_bcpack_reqs = 0u64;
    let mut total_bcpack_bytes = 0u64;
    let mut total_bcpack_phys = 0u64;
    for mode in 1..DSTORAGE_BCPACK_MODE_COUNT {
        total_bcpack_reqs = total_bcpack_reqs.saturating_add(snap.bcpack_requests[mode]);
        total_bcpack_bytes = total_bcpack_bytes.saturating_add(snap.bcpack_dst_bytes[mode]);
        total_bcpack_phys = total_bcpack_phys.saturating_add(snap.bcpack_dst_phys_requests[mode]);
    }

    let mut out = format!(
        "dstorage: status(enq={}, ok={}, err={}) event(enq={}, ok={}, fail={}) signal(enq={}, ok={}, fail={}) bcpack(reqs={total_bcpack_reqs}, bytes={total_bcpack_bytes}, phys={total_bcpack_phys}, distinct_dst={}, saturated={}, modes=[",
        snap.status_enqueued,
        snap.status_completed_ok,
        snap.status_completed_err,
        snap.event_enqueued,
        snap.event_signaled,
        snap.event_failed,
        snap.signal_enqueued,
        snap.signal_signaled,
        snap.signal_failed,
        snap.bcpack_distinct_dst_count,
        snap.distinct_dst_saturated,
    );
    let mut first = true;
    for mode in 1..DSTORAGE_BCPACK_MODE_COUNT {
        let reqs = snap.bcpack_requests[mode];
        let ok = snap.bcpack_completed[mode];
        let fail = snap.bcpack_failed[mode];
        let missing = snap.bcpack_missing_tables[mode];
        if reqs == 0 && ok == 0 && fail == 0 && missing == 0 {
            continue;
        }
        if !first {
            out.push_str(", ");
        }
        first = false;
        let _ = write!(
            out,
            "m{mode}:{reqs}/{}B/phys={}/ok={ok}/fail={fail}/no_tbl={missing}",
            snap.bcpack_dst_bytes[mode], snap.bcpack_dst_phys_requests[mode]
        );
    }
    out.push_str("])");
    out
}

/// Public Win64 COM vtable slot index for `IUnknown::AddRef` (`+0x08`).
const COM_SLOT_ADD_REF: usize = 1;
/// Public Win64 COM vtable slot index for `IUnknown::Release` (`+0x10`).
const COM_SLOT_RELEASE: usize = 2;
/// Public Win64 COM vtable slot index for `ID3D12Fence::Signal` (`+0x50`).
const ID3D12_FENCE_SLOT_SIGNAL: usize = 10;

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(COM_SLOT_ADD_REF * std::mem::size_of::<usize>() == 0x08);
    assert!(COM_SLOT_RELEASE * std::mem::size_of::<usize>() == 0x10);
    assert!(ID3D12_FENCE_SLOT_SIGNAL * std::mem::size_of::<usize>() == 0x50);
};

/// Read a COM vtable slot address safely without forming references over null slots.
unsafe fn read_vtbl_slot(obj_addr: usize, slot_index: usize) -> usize {
    if obj_addr == 0 {
        return 0;
    }
    // SAFETY: caller guarantees `obj_addr` points to a live COM interface with a vtable pointer.
    let vtbl_addr = unsafe { std::ptr::read_unaligned(obj_addr as *const usize) };
    if vtbl_addr == 0 {
        return 0;
    }
    let Some(byte_offset) = slot_index.checked_mul(std::mem::size_of::<usize>()) else {
        return 0;
    };
    let Some(slot_addr) = vtbl_addr.checked_add(byte_offset) else {
        return 0;
    };
    // SAFETY: `slot_index` is within the public COM interface vtable layout.
    unsafe { std::ptr::read_unaligned(slot_addr as *const usize) }
}

/// Invoke `IUnknown::AddRef` (slot 1 / `+0x08`) on a COM object if its vtable and slot are valid.
///
/// Returns `true` when `AddRef` was invoked and must be balanced by [`invoke_com_release`].
unsafe fn invoke_com_add_ref(obj_addr: usize) -> bool {
    // SAFETY: caller guarantees `obj_addr` points to a live COM interface when non-zero.
    let fn_addr = unsafe { read_vtbl_slot(obj_addr, COM_SLOT_ADD_REF) };
    if !crate::error::may_invoke_guest_callback(fn_addr) {
        return false;
    }
    type AddRefFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32);
    // SAFETY: slot 1 (`+0x08`) matches `IUnknown::AddRef(this) -> u32`.
    let f: AddRefFn = unsafe { std::mem::transmute(fn_addr) };
    let _exec = crate::seh::lookup_module_base_for_pc(fn_addr)
        .map(|_| crate::tls_bridge::GuestTlsExecScope::enter());
    let _ = unsafe { f(obj_addr as *mut c_void) };
    true
}

/// Invoke `IUnknown::Release` (slot 2 / `+0x10`) on a COM object if its vtable and slot are valid.
unsafe fn invoke_com_release(obj_addr: usize) {
    // SAFETY: caller guarantees `obj_addr` points to a live COM interface when non-zero.
    let fn_addr = unsafe { read_vtbl_slot(obj_addr, COM_SLOT_RELEASE) };
    if !crate::error::may_invoke_guest_callback(fn_addr) {
        return;
    }
    type ReleaseFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32);
    // SAFETY: slot 2 (`+0x10`) matches `IUnknown::Release(this) -> u32`.
    let f: ReleaseFn = unsafe { std::mem::transmute(fn_addr) };
    let _exec = crate::seh::lookup_module_base_for_pc(fn_addr)
        .map(|_| crate::tls_bridge::GuestTlsExecScope::enter());
    let _ = unsafe { f(obj_addr as *mut c_void) };
}

/// Invoke `ID3D12Fence::Signal` (slot 10 / `+0x50`) on a COM fence if its vtable and slot are valid.
///
/// Returns `Some(hr)` when invoked, or `None` if the vtable/slot is null or uncallable.
unsafe fn invoke_fence_signal(fence_addr: usize, value: u64) -> Option<i32> {
    // SAFETY: caller guarantees `fence_addr` points to a live COM interface when non-zero.
    let fn_addr = unsafe { read_vtbl_slot(fence_addr, ID3D12_FENCE_SLOT_SIGNAL) };
    if !crate::error::may_invoke_guest_callback(fn_addr) {
        return None;
    }
    type SignalFn = nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u64) -> i32);
    // SAFETY: slot 10 (`+0x50`) matches `ID3D12Fence::Signal(this, value) -> HRESULT`.
    let f: SignalFn = unsafe { std::mem::transmute(fn_addr) };
    let _exec = crate::seh::lookup_module_base_for_pc(fn_addr)
        .map(|_| crate::tls_bridge::GuestTlsExecScope::enter());
    Some(unsafe { f(fence_addr as *mut c_void, value) })
}

fn release_queued_ops(ops: Vec<QueuedOp>) {
    for op in ops {
        if let QueuedOp::Signal {
            fence,
            ref_held: true,
            ..
        } = op
        {
            // SAFETY: `fence` had `IUnknown::AddRef` invoked on enqueue and has not been released.
            unsafe { invoke_com_release(fence) };
        }
    }
}

enum QueuedOp {
    Request(DStorageRequest),
    RequestXbox(QueuedRequestXbox),
    Status {
        array: usize,
        index: u32,
    },
    Signal {
        fence: usize,
        value: u64,
        ref_held: bool,
    },
    SetEvent(usize),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum QueueFlavor {
    Windows,
    Xbox,
    Xbox1,
}

#[derive(Default)]
struct QueueErrorState {
    record: DStorageErrorRecord,
    error_events: Vec<u64>,
}

#[repr(C)]
struct DStorageQueueObject {
    lp_vtbl: *const c_void,
    refcount: AtomicU32,
    flavor: QueueFlavor,
    desc: DStorageQueueDesc,
    options: u64,
    closed: AtomicBool,
    pending: Mutex<Vec<QueuedOp>>,
    error_state: Mutex<QueueErrorState>,
}

impl Drop for DStorageQueueObject {
    fn drop(&mut self) {
        let drained = {
            let mut guard = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *guard)
        };
        release_queued_ops(drained);
    }
}

unsafe fn read_utf16_z(ptr: *const u16) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let mut units = Vec::new();
    let mut i = 0usize;
    loop {
        // SAFETY: guest passed NUL-terminated UTF-16 string pointer.
        let ch = unsafe { *ptr.add(i) };
        if ch == 0 {
            break;
        }
        units.push(ch);
        i += 1;
        if i > 32_768 {
            return None;
        }
    }
    String::from_utf16(&units).ok()
}

// ============================================================================
// IDStorageFactory
// ============================================================================

nyxia_guest_fn! {
unsafe extern "win64" fn factory_query_interface(
    this: *mut c_void,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        if crate::trace::hle_trace_stderr_enabled() {
            let riid_str = unsafe { format_riid(riid) };
            crate::trace::record_hle_call(format!(
                "IDStorageFactory::QueryInterface(riid={riid_str}, ppv=0x0) -> {E_POINTER:#x}"
            ));
        }
        return E_POINTER;
    }
    if this.is_null() {
        if crate::trace::hle_trace_stderr_enabled() {
            let riid_str = unsafe { format_riid(riid) };
            crate::trace::record_hle_call(format!(
                "IDStorageFactory::QueryInterface(riid={riid_str}) -> {E_INVALIDARG:#x}"
            ));
        }
        return E_INVALIDARG;
    }
    if riid.is_null() {
        // SAFETY: `ppv` is non-null and writable.
        unsafe { *ppv = std::ptr::null_mut() };
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "IDStorageFactory::QueryInterface(riid=<null>) -> {E_POINTER:#x}"
            ));
        }
        return E_POINTER;
    }
    // SAFETY: `this` is a valid `DStorageFactoryObject`.
    let factory = unsafe { &*(this as *const DStorageFactoryObject) };
    let supported: &[[u8; 16]] = match factory.flavor {
        FactoryFlavor::Windows => &[IID_IUNKNOWN, IID_IDSTORAGE_FACTORY],
        FactoryFlavor::Xbox => &[
            IID_IUNKNOWN,
            IID_IDSTORAGE_FACTORY_X,
            IID_IDSTORAGE_FACTORY_X1,
            IID_IDSTORAGE_FACTORY_X2,
        ],
    };
    // SAFETY: `this`, `riid`, and `ppv` were validated above.
    let hr = unsafe { query_interface_checked(this, riid, ppv, supported, factory_add_ref) };
    if crate::trace::hle_trace_stderr_enabled() {
        let riid_str = unsafe { format_riid(riid) };
        crate::trace::record_hle_call(format!(
            "IDStorageFactory::QueryInterface(riid={riid_str}) -> {hr:#x}"
        ));
    }
    hr
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const DStorageFactoryObject) };
    obj.refcount.fetch_add(1, Ordering::AcqRel) + 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const DStorageFactoryObject) };
    let prev = obj.refcount.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        unsafe {
            drop(Box::from_raw(this as *mut DStorageFactoryObject));
        }
        0
    } else {
        prev - 1
    }
}
}

unsafe fn create_queue_impl(
    flavor: QueueFlavor,
    q_desc: DStorageQueueDesc,
    options: u64,
    ppv: *mut *mut c_void,
) -> *mut c_void {
    let lp_vtbl = match flavor {
        QueueFlavor::Windows => dstorage_queue_vtbl() as *const IDStorageQueueVtbl as *const c_void,
        QueueFlavor::Xbox | QueueFlavor::Xbox1 => {
            dstorage_queue_x2_vtbl() as *const IDStorageQueueX2Vtbl as *const c_void
        }
    };
    let queue = Box::new(DStorageQueueObject {
        lp_vtbl,
        refcount: AtomicU32::new(1),
        flavor,
        desc: q_desc,
        options,
        closed: AtomicBool::new(false),
        pending: Mutex::new(Vec::new()),
        error_state: Mutex::new(QueueErrorState::default()),
    });
    let ptr = Box::into_raw(queue) as *mut c_void;
    // SAFETY: `ppv` is non-null and writable.
    unsafe {
        *ppv = ptr;
    }
    ptr
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_create_queue(
    this: *mut c_void,
    desc: *const DStorageQueueDesc,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if this.is_null() || desc.is_null() || ppv.is_null() {
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "IDStorageFactory::CreateQueue() -> {E_POINTER:#x}"
            ));
        }
        return E_POINTER;
    }
    // SAFETY: `desc` is non-null and readable.
    let q_desc = unsafe { *desc };
    let ptr = unsafe { create_queue_impl(QueueFlavor::Windows, q_desc, 0, ppv) };
    if crate::trace::hle_trace_stderr_enabled() {
        let riid_str = unsafe { format_riid(riid) };
        crate::trace::record_hle_call(format!(
            "IDStorageFactory::CreateQueue(source_type={}, capacity={}, priority={}, riid={riid_str}) -> S_OK ({:#x})",
            q_desc.source_type, q_desc.capacity, q_desc.priority, ptr as usize
        ));
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_create_queue_xbox(
    this: *mut c_void,
    desc: *const DStorageQueueDescXbox,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if this.is_null() || desc.is_null() || ppv.is_null() {
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "IDStorageFactoryX::CreateQueue() -> {E_POINTER:#x}"
            ));
        }
        return E_POINTER;
    }
    // SAFETY: `desc` is non-null and readable.
    let dx = unsafe { *desc };
    let q_desc = DStorageQueueDesc {
        source_type: dx.source_type,
        capacity: dx.capacity,
        priority: dx.priority,
        name: dx.name,
        device: std::ptr::null_mut(),
    };
    let ptr = unsafe { create_queue_impl(QueueFlavor::Xbox, q_desc, 0, ppv) };
    if crate::trace::hle_trace_stderr_enabled() {
        let riid_str = unsafe { format_riid(riid) };
        crate::trace::record_hle_call(format!(
            "IDStorageFactoryX::CreateQueue(source_type={}, capacity={}, priority={}, riid={riid_str}) -> S_OK ({:#x})",
            dx.source_type, dx.capacity, dx.priority, ptr as usize
        ));
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_open_file(
    this: *mut c_void,
    path: *const u16,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if this.is_null() || path.is_null() || ppv.is_null() {
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "IDStorageFactory::OpenFile(path=<null>) -> {E_POINTER:#x}"
            ));
        }
        return E_POINTER;
    }
    // SAFETY: `this` is a valid `DStorageFactoryObject`.
    let factory = unsafe { &*(this as *const DStorageFactoryObject) };
    let Some(raw_path) = (unsafe { read_utf16_z(path) }) else {
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "IDStorageFactory::OpenFile(path=<invalid-utf16>) -> {E_INVALIDARG:#x}"
            ));
        }
        return E_INVALIDARG;
    };
    let Ok(norm_path) = translate_guest_path(&raw_path) else {
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "IDStorageFactory::OpenFile(path=\"{raw_path}\") -> {E_FILE_NOT_FOUND:#x}"
            ));
        }
        return E_FILE_NOT_FOUND;
    };
    let Ok(handle) = factory.vfs.open(&norm_path) else {
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "IDStorageFactory::OpenFile(path=\"{norm_path}\") -> {E_FILE_NOT_FOUND:#x}"
            ));
        }
        return E_FILE_NOT_FOUND;
    };
    let file_size = factory
        .vfs
        .stat(&norm_path)
        .map(|m| m.size)
        .unwrap_or_else(|_| handle.size());

    let file = Box::new(DStorageFileObject {
        lp_vtbl: dstorage_file_vtbl(),
        refcount: AtomicU32::new(1),
        vfs: Arc::clone(&factory.vfs),
        handle,
        file_size,
        closed: AtomicBool::new(false),
    });
    let ptr = Box::into_raw(file) as *mut c_void;
    // SAFETY: `ppv` is non-null and writable.
    unsafe {
        *ppv = ptr;
    }
    if crate::trace::hle_trace_stderr_enabled() {
        let riid_str = unsafe { format_riid(riid) };
        crate::trace::record_hle_call(format!(
            "IDStorageFactory::OpenFile(path=\"{norm_path}\", riid={riid_str}) -> S_OK ({:#x})",
            ptr as usize
        ));
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_create_status_array(
    _this: *mut c_void,
    capacity: u32,
    _name: *const u8,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "IDStorageFactory::CreateStatusArray(capacity={capacity}, ppv=0x0) -> {E_POINTER:#x}"
            ));
        }
        return E_POINTER;
    }
    if capacity == 0 {
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "IDStorageFactory::CreateStatusArray(capacity=0) -> {E_INVALIDARG:#x}"
            ));
        }
        return E_INVALIDARG;
    }
    let arr = Box::new(DStorageStatusArrayObject {
        lp_vtbl: dstorage_status_array_vtbl(),
        refcount: AtomicU32::new(1),
        entries: Mutex::new(vec![
            StatusEntry {
                complete: false,
                hresult: S_OK,
            };
            capacity as usize
        ]),
    });
    let ptr = Box::into_raw(arr) as *mut c_void;
    // SAFETY: `ppv` is non-null and writable.
    unsafe {
        *ppv = ptr;
    }
    if crate::trace::hle_trace_stderr_enabled() {
        let riid_str = unsafe { format_riid(riid) };
        crate::trace::record_hle_call(format!(
            "IDStorageFactory::CreateStatusArray(capacity={capacity}, riid={riid_str}) -> S_OK ({:#x})",
            ptr as usize
        ));
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_set_debug_flags(_this: *mut c_void, flags: u32) {
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!("IDStorageFactory::SetDebugFlags(flags={flags:#x})"));
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_set_staging_buffer_size(_this: *mut c_void, size: u32) -> i32 {
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "IDStorageFactory::SetStagingBufferSize(size={size}) -> S_OK"
        ));
    }
    S_OK
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_set_cpu_affinity(_this: *mut c_void, affinity: u64) {
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "IDStorageFactoryX::SetCpuAffinity(affinity={affinity:#x})"
        ));
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_get_stats(this: *mut c_void, stats: *mut DStorageStats) {
    if this.is_null() || stats.is_null() {
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "IDStorageFactoryX1::GetStats(stats={:#x}) -> <null>",
                stats as usize
            ));
        }
        return;
    }
    // SAFETY: `stats` is non-null and writable.
    unsafe {
        *stats = DStorageStats::default();
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "IDStorageFactoryX1::GetStats(stats={:#x})",
            stats as usize
        ));
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn factory_create_queue1(
    this: *mut c_void,
    desc: *const DStorageQueueDesc1,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if this.is_null() || desc.is_null() || ppv.is_null() {
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "IDStorageFactoryX2::CreateQueue1() -> {E_POINTER:#x}"
            ));
        }
        return E_POINTER;
    }
    // SAFETY: `desc` is non-null and readable.
    let d1 = unsafe { *desc };
    let q_desc = DStorageQueueDesc {
        source_type: d1.source_type,
        capacity: d1.capacity,
        priority: d1.priority,
        name: d1.name,
        device: std::ptr::null_mut(),
    };
    let ptr = unsafe { create_queue_impl(QueueFlavor::Xbox1, q_desc, d1.options, ppv) };
    if crate::trace::hle_trace_stderr_enabled() {
        let riid_str = unsafe { format_riid(riid) };
        crate::trace::record_hle_call(format!(
            "IDStorageFactoryX2::CreateQueue1(source_type={}, capacity={}, priority={}, options={:#x}, riid={riid_str}) -> S_OK ({:#x})",
            d1.source_type, d1.capacity, d1.priority, d1.options, ptr as usize
        ));
    }
    S_OK
}
}

fn dstorage_factory_vtbl() -> &'static IDStorageFactoryVtbl {
    static VTBL: std::sync::OnceLock<IDStorageFactoryVtbl> = std::sync::OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = IDStorageFactoryVtbl {
            query_interface: factory_query_interface,
            add_ref: factory_add_ref,
            release: factory_release,
            create_queue: factory_create_queue,
            open_file: factory_open_file,
            create_status_array: factory_create_status_array,
            set_debug_flags: factory_set_debug_flags,
            set_staging_buffer_size: factory_set_staging_buffer_size,
        };
        // SAFETY: `IDStorageFactoryVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}

fn dstorage_factory_x2_vtbl() -> &'static IDStorageFactoryX2Vtbl {
    static VTBL: std::sync::OnceLock<IDStorageFactoryX2Vtbl> = std::sync::OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = IDStorageFactoryX2Vtbl {
            query_interface: factory_query_interface,
            add_ref: factory_add_ref,
            release: factory_release,
            create_queue: factory_create_queue_xbox,
            open_file: factory_open_file,
            create_status_array: factory_create_status_array,
            set_cpu_affinity: factory_set_cpu_affinity,
            set_debug_flags: factory_set_debug_flags,
            set_staging_buffer_size: factory_set_staging_buffer_size,
            get_stats: factory_get_stats,
            create_queue1: factory_create_queue1,
        };
        // SAFETY: `IDStorageFactoryX2Vtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}

// ============================================================================
// IDStorageFile
// ============================================================================

nyxia_guest_fn! {
unsafe extern "win64" fn file_query_interface(
    this: *mut c_void,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    // SAFETY: `this`, `riid`, and `ppv` are forwarded directly to `query_interface_checked`.
    unsafe {
        query_interface_checked(
            this,
            riid,
            ppv,
            &[IID_IUNKNOWN, IID_IDSTORAGE_FILE],
            file_add_ref,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn file_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const DStorageFileObject) };
    obj.refcount.fetch_add(1, Ordering::AcqRel) + 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn file_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const DStorageFileObject) };
    let prev = obj.refcount.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        unsafe {
            drop(Box::from_raw(this as *mut DStorageFileObject));
        }
        0
    } else {
        prev - 1
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn file_close(this: *mut c_void) {
    if this.is_null() {
        return;
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!("IDStorageFile::Close(this={:#x})", this as usize));
    }
    let obj = unsafe { &*(this as *const DStorageFileObject) };
    obj.closed.store(true, Ordering::Release);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn file_get_file_information(
    this: *mut c_void,
    info: *mut ByHandleFileInformation,
) -> i32 {
    if this.is_null() || info.is_null() {
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "IDStorageFile::GetFileInformation(this={:#x}, info={:#x}) -> {E_POINTER:#x}",
                this as usize, info as usize
            ));
        }
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const DStorageFileObject) };
    if obj.closed.load(Ordering::Acquire) {
        if crate::trace::hle_trace_stderr_enabled() {
            crate::trace::record_hle_call(format!(
                "IDStorageFile::GetFileInformation(this={:#x}) -> {E_INVALIDARG:#x}",
                this as usize
            ));
        }
        return E_INVALIDARG;
    }
    let out = ByHandleFileInformation {
        dw_file_attributes: 1, // FILE_ATTRIBUTE_READONLY
        n_file_size_high: (obj.file_size >> 32) as u32,
        n_file_size_low: obj.file_size as u32,
        n_number_of_links: 1,
        ..Default::default()
    };
    // SAFETY: `info` is non-null and writable.
    unsafe {
        *info = out;
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "IDStorageFile::GetFileInformation(this={:#x}, size={}) -> S_OK",
            this as usize, obj.file_size
        ));
    }
    S_OK
}
}

fn dstorage_file_vtbl() -> &'static IDStorageFileVtbl {
    static VTBL: std::sync::OnceLock<IDStorageFileVtbl> = std::sync::OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = IDStorageFileVtbl {
            query_interface: file_query_interface,
            add_ref: file_add_ref,
            release: file_release,
            close: file_close,
            get_file_information: file_get_file_information,
        };
        // SAFETY: `IDStorageFileVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}

// ============================================================================
// IDStorageStatusArray
// ============================================================================

nyxia_guest_fn! {
unsafe extern "win64" fn status_query_interface(
    this: *mut c_void,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    // SAFETY: `this`, `riid`, and `ppv` are forwarded directly to `query_interface_checked`.
    unsafe {
        query_interface_checked(
            this,
            riid,
            ppv,
            &[IID_IUNKNOWN, IID_IDSTORAGE_STATUS_ARRAY],
            status_add_ref,
        )
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn status_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const DStorageStatusArrayObject) };
    obj.refcount.fetch_add(1, Ordering::AcqRel) + 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn status_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const DStorageStatusArrayObject) };
    let prev = obj.refcount.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        unsafe {
            drop(Box::from_raw(this as *mut DStorageStatusArrayObject));
        }
        0
    } else {
        prev - 1
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn status_is_complete(this: *mut c_void, index: u32) -> bool {
    if this.is_null() {
        return false;
    }
    let obj = unsafe { &*(this as *const DStorageStatusArrayObject) };
    let guard = obj.entries.lock().unwrap_or_else(|e| e.into_inner());
    guard.get(index as usize).is_some_and(|e| e.complete)
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn status_get_hresult(this: *mut c_void, index: u32) -> i32 {
    if this.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const DStorageStatusArrayObject) };
    let hr = {
        let guard = obj.entries.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .get(index as usize)
            .map_or(E_INVALIDARG, |e| e.hresult)
    };
    if hr < 0
        && crate::trace::hle_trace_stderr_enabled()
        && crate::trace::should_trace_capped(crate::trace::HleTraceCategory::DStorageStatusError)
    {
        crate::trace::record_hle_call(format!(
            "IDStorageStatusArray::GetHResult(this={:#x}, index={index}) -> {hr:#x}",
            this as usize
        ));
    }
    hr
}
}

fn dstorage_status_array_vtbl() -> &'static IDStorageStatusArrayVtbl {
    static VTBL: std::sync::OnceLock<IDStorageStatusArrayVtbl> = std::sync::OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = IDStorageStatusArrayVtbl {
            query_interface: status_query_interface,
            add_ref: status_add_ref,
            release: status_release,
            is_complete: status_is_complete,
            get_hresult: status_get_hresult,
        };
        // SAFETY: `IDStorageStatusArrayVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}

// ============================================================================
// IDStorageQueue
// ============================================================================

nyxia_guest_fn! {
unsafe extern "win64" fn queue_query_interface(
    this: *mut c_void,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if this.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: `this` is non-null and points to a live `DStorageQueueObject`.
    let queue = unsafe { &*(this as *const DStorageQueueObject) };
    let supported: &[[u8; 16]] = match queue.flavor {
        QueueFlavor::Windows => &[IID_IUNKNOWN, IID_IDSTORAGE_QUEUE],
        QueueFlavor::Xbox | QueueFlavor::Xbox1 => &[
            IID_IUNKNOWN,
            IID_IDSTORAGE_QUEUE_X,
            IID_IDSTORAGE_QUEUE_X1,
            IID_IDSTORAGE_QUEUE_X2,
        ],
    };
    // SAFETY: `this`, `riid`, and `ppv` satisfy `query_interface_checked` preconditions.
    unsafe { query_interface_checked(this, riid, ppv, supported, queue_add_ref) }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn queue_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    obj.refcount.fetch_add(1, Ordering::AcqRel) + 1
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn queue_release(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    let prev = obj.refcount.fetch_sub(1, Ordering::AcqRel);
    if prev == 1 {
        let drained = {
            let mut guard = obj.pending.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *guard)
        };
        release_queued_ops(drained);
        unsafe {
            drop(Box::from_raw(this as *mut DStorageQueueObject));
        }
        0
    } else {
        prev - 1
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn queue_enqueue_request(this: *mut c_void, request: *const DStorageRequest) {
    if this.is_null() || request.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    if obj.closed.load(Ordering::Acquire) {
        return;
    }
    // SAFETY: `request` is non-null and readable.
    let req = unsafe { *request };
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "IDStorageQueue::EnqueueRequest(this={:#x}, src={}, dst={}, uncompressed_size={}, tag={:#x})",
            this as usize,
            req.options.source_type(),
            req.options.destination_type(),
            req.uncompressed_size,
            req.cancellation_tag
        ));
    }
    obj.pending
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(QueuedOp::Request(req));
}
}

fn snapshot_page_array(
    page_array: *const usize,
    page_offset: u16,
    byte_len: usize,
) -> Result<Vec<u64>, DStorageRequestResult> {
    if byte_len == 0 {
        return Ok(Vec::new());
    }
    if byte_len > MAX_DSTORAGE_REQUEST_BYTES {
        return Err(DStorageRequestResult::err(
            E_INVALIDARG,
            "enqueue_size_too_large",
            byte_len as u64,
        ));
    }
    if page_array.is_null() {
        return Err(DStorageRequestResult::err(
            E_POINTER,
            "enqueue_null_page_array",
            0,
        ));
    }
    let span = (page_offset as usize)
        .checked_add(byte_len)
        .ok_or(DStorageRequestResult::err(
            E_INVALIDARG,
            "enqueue_offset_overflow",
            page_offset as u64,
        ))?;
    let num_pages = span.div_ceil(XMEM_PAGE_SIZE_DEFAULT);
    let mut pfns = Vec::with_capacity(num_pages);
    for i in 0..num_pages {
        // SAFETY: caller guarantees `page_array` points to at least `num_pages` readable entries.
        let pfn = unsafe { std::ptr::read_unaligned(page_array.add(i)) as u64 };
        pfns.push(pfn);
    }
    Ok(pfns)
}

fn map_physical_io_error(err: PhysicalPageIoError, is_dst: bool) -> DStorageRequestResult {
    match (err, is_dst) {
        (PhysicalPageIoError::InvalidPfn(pfn), true) => {
            DStorageRequestResult::err(E_INVALIDARG, "dst_invalid_pfn", pfn)
        }
        (PhysicalPageIoError::InvalidPfn(pfn), false) => {
            DStorageRequestResult::err(E_INVALIDARG, "src_invalid_pfn", pfn)
        }
        (PhysicalPageIoError::OutOfBounds, true) => {
            DStorageRequestResult::err(E_INVALIDARG, "dst_out_of_bounds", 0)
        }
        (PhysicalPageIoError::OutOfBounds, false) => {
            DStorageRequestResult::err(E_INVALIDARG, "src_out_of_bounds", 0)
        }
        (PhysicalPageIoError::AllocationFailed, true) => {
            DStorageRequestResult::err(E_FAIL, "dst_alloc_failed", 0)
        }
        (PhysicalPageIoError::AllocationFailed, false) => {
            DStorageRequestResult::err(E_FAIL, "src_alloc_failed", 0)
        }
    }
}

nyxia_guest_fn! {
unsafe extern "win64" fn queue_enqueue_request_xbox(
    this: *mut c_void,
    request: *const DStorageRequestXbox,
) {
    if this.is_null() || request.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    if obj.closed.load(Ordering::Acquire) {
        return;
    }
    // SAFETY: `request` is non-null and readable.
    let req = unsafe { *request };
    let opts = req.options;
    let mut dst_pages = None;
    let mut dst_page_offset = 0usize;
    let mut src_pages = None;
    let mut src_page_offset = 0usize;
    let mut enqueue_error = None;

    if opts.swizzle_mode() == 0 {
        let dst_len = req.destination_size as usize;
        let src_len = req.source_size as usize;
        if dst_len > MAX_DSTORAGE_REQUEST_BYTES || src_len > MAX_DSTORAGE_REQUEST_BYTES {
            let bad = if dst_len > MAX_DSTORAGE_REQUEST_BYTES {
                dst_len
            } else {
                src_len
            };
            enqueue_error = Some(DStorageRequestResult::err(
                E_INVALIDARG,
                "enqueue_size_too_large",
                bad as u64,
            ));
        } else {
            if opts.destination_is_physical_pages() {
                // SAFETY: `destination.pages` is active when `destination_is_physical_pages()` is set.
                let pages = unsafe { req.destination.pages };
                dst_page_offset = pages.destination_page_offset as usize;
                match snapshot_page_array(
                    pages.destination_page_array,
                    pages.destination_page_offset,
                    dst_len,
                ) {
                    Ok(v) => dst_pages = Some(v),
                    Err(err) => enqueue_error = Some(err),
                }
            }
            if enqueue_error.is_none() && opts.source_is_physical_pages() {
                // SAFETY: `source.pages` is active when `source_is_physical_pages()` is set.
                let pages = unsafe { req.source.pages };
                src_page_offset = pages.source_page_offset as usize;
                match snapshot_page_array(
                    pages.source_page_array,
                    pages.source_page_offset,
                    src_len,
                ) {
                    Ok(v) => src_pages = Some(v),
                    Err(err) => enqueue_error = Some(err),
                }
            }
        }
    }

    if crate::trace::hle_trace_stderr_enabled() {
        let src_off = if opts.source_is_physical_pages() {
            // SAFETY: `source.pages` is active when `source_is_physical_pages()` is set.
            unsafe { u64::from(req.source.pages.source_page_offset) }
        } else if opts.source_type() == 0 {
            // SAFETY: `source.file` is active when `source_type == 0` and
            // `!opts.source_is_physical_pages()`.
            unsafe { req.source.file.file_offset }
        } else {
            // SAFETY: `source.source` is active when `source_type == 1` and
            // `!opts.source_is_physical_pages()`.
            unsafe { req.source.source as u64 }
        };
        crate::trace::record_hle_call(format!(
            "IDStorageQueueX::EnqueueRequest(this={:#x}, opts={:#x}, src_type={}, zlib={}, bcpack={}, swizzle={}, dst_phys={}, src_phys={}, dst_size={}, src_off={:#x}, src_size={}, tag={:#x})",
            this as usize,
            opts.as_u64,
            opts.source_type(),
            opts.zlib_decompress(),
            opts.bcpack_mode(),
            opts.swizzle_mode(),
            opts.destination_is_physical_pages(),
            opts.source_is_physical_pages(),
            req.destination_size,
            src_off,
            req.source_size,
            req.cancellation_tag
        ));
    }
    let queued_bcpack_tables = if opts.bcpack_mode() != 0 {
        bcpack_tables()
    } else {
        None
    };
    let accepted = {
        let mut guard = obj.pending.lock().unwrap_or_else(|e| e.into_inner());
        if obj.closed.load(Ordering::Acquire) {
            false
        } else {
            guard.push(QueuedOp::RequestXbox(QueuedRequestXbox {
                req,
                dst_pages,
                dst_page_offset,
                src_pages,
                src_page_offset,
                enqueue_error,
                bcpack_tables: queued_bcpack_tables,
            }));
            true
        }
    };
    if accepted && opts.bcpack_mode() != 0 {
        record_bcpack_enqueue(&req);
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn queue_enqueue_status(
    this: *mut c_void,
    status_array: *mut c_void,
    index: u32,
) {
    if this.is_null() || status_array.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    if obj.closed.load(Ordering::Acquire) {
        return;
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "IDStorageQueue::EnqueueStatus(this={:#x}, status_array={:#x}, index={index})",
            this as usize, status_array as usize
        ));
    }
    let accepted = {
        let mut guard = obj.pending.lock().unwrap_or_else(|e| e.into_inner());
        if obj.closed.load(Ordering::Acquire) {
            false
        } else {
            guard.push(QueuedOp::Status {
                array: status_array as usize,
                index,
            });
            true
        }
    };
    if accepted {
        TELEMETRY_STATUS_ENQUEUED.fetch_add(1, Ordering::Relaxed);
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn queue_enqueue_signal(this: *mut c_void, fence: *mut c_void, value: u64) {
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "IDStorageQueue::EnqueueSignal(this={:#x}, fence={:#x}, value={value})",
            this as usize, fence as usize
        ));
    }
    if this.is_null() || fence.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    if obj.closed.load(Ordering::Acquire) {
        return;
    }
    let fence_addr = fence as usize;
    // SAFETY: `fence` is a non-null COM `ID3D12Fence*` supplied by the caller.
    let ref_held = unsafe { invoke_com_add_ref(fence_addr) };
    let accepted = {
        let mut guard = obj.pending.lock().unwrap_or_else(|e| e.into_inner());
        if obj.closed.load(Ordering::Acquire) {
            false
        } else {
            guard.push(QueuedOp::Signal {
                fence: fence_addr,
                value,
                ref_held,
            });
            true
        }
    };
    if accepted {
        TELEMETRY_SIGNAL_ENQUEUED.fetch_add(1, Ordering::Relaxed);
    } else if ref_held {
        // Queue closed concurrently between the pre-check and acquiring `pending`.
        // SAFETY: balances the `IUnknown::AddRef` invoked above.
        unsafe { invoke_com_release(fence_addr) };
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn queue_enqueue_set_event(this: *mut c_void, handle: *mut c_void) {
    if this.is_null() || handle.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    if obj.closed.load(Ordering::Acquire) {
        return;
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "IDStorageQueue::EnqueueSetEvent(this={:#x}, handle={:#x})",
            this as usize, handle as usize
        ));
    }
    let accepted = {
        let mut guard = obj.pending.lock().unwrap_or_else(|e| e.into_inner());
        if obj.closed.load(Ordering::Acquire) {
            false
        } else {
            guard.push(QueuedOp::SetEvent(handle as usize));
            true
        }
    };
    if accepted {
        TELEMETRY_EVENT_ENQUEUED.fetch_add(1, Ordering::Relaxed);
    }
}
}

fn execute_request(req: &DStorageRequest) -> i32 {
    if req.options.compression_format() != 0 {
        return E_NOTIMPL;
    }
    if req.options.destination_type() != DSTORAGE_REQUEST_DESTINATION_MEMORY {
        return E_INVALIDARG;
    }
    // SAFETY: `destination.memory` is the active union variant when `destination_type == 0`.
    let dst = unsafe { req.destination.memory };
    if dst.buffer.is_null() {
        return E_POINTER;
    }
    let dst_len = dst.size as usize;
    let _dst_pin = match pin_virtual_buffer(dst.buffer as usize, dst_len, true) {
        Ok(pin) => pin,
        Err(hr) => return hr,
    };

    match req.options.source_type() {
        DSTORAGE_REQUEST_SOURCE_FILE => {
            // SAFETY: `source.file` is the active union variant when `source_type == 0`.
            let src = unsafe { req.source.file };
            if src.source.is_null() {
                return E_POINTER;
            }
            // SAFETY: `src.source` is an `IDStorageFile*` (`DStorageFileObject`).
            let file = unsafe { &*(src.source as *const DStorageFileObject) };
            if file.closed.load(Ordering::Acquire) {
                return E_INVALIDARG;
            }
            let read_len = src.size as usize;
            if read_len > dst_len {
                return E_INVALIDARG;
            }
            let Some(end) = src.offset.checked_add(u64::from(src.size)) else {
                return E_HANDLE_EOF;
            };
            if end > file.file_size {
                return E_HANDLE_EOF;
            }
            if read_len == 0 {
                return S_OK;
            }
            // SAFETY: `_dst_pin` guarantees `[dst.buffer, dst.buffer + dst_len)` is committed,
            // writable, and pinned for this call (or verified host memory in untracked tests).
            let dst_slice =
                unsafe { std::slice::from_raw_parts_mut(dst.buffer as *mut u8, read_len) };
            match file.vfs.read_at(&file.handle, src.offset, dst_slice) {
                Ok(n) if n == read_len => S_OK,
                Ok(_) => E_HANDLE_EOF,
                Err(_) => E_FAIL,
            }
        }
        DSTORAGE_REQUEST_SOURCE_MEMORY => {
            // SAFETY: `source.memory` is the active union variant when `source_type == 1`.
            let src = unsafe { req.source.memory };
            if src.source.is_null() {
                return E_POINTER;
            }
            let copy_len = (src.size as usize).min(dst_len);
            if copy_len == 0 {
                return S_OK;
            }
            let _src_pin = match pin_virtual_buffer(src.source as usize, copy_len, false) {
                Ok(pin) => pin,
                Err(hr) => return hr,
            };
            // SAFETY: `_src_pin` and `_dst_pin` keep both ranges readable/writable for `copy_len`
            // bytes; `ptr::copy` handles any intra-request overlap without aliasing `&mut` UB.
            unsafe {
                std::ptr::copy(src.source as *const u8, dst.buffer as *mut u8, copy_len);
            }
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

fn decompress_zlib_into(compressed: &[u8], dst: &mut [u8]) -> Result<usize, i32> {
    use std::io::Read;

    let mut decoder = flate2::read::ZlibDecoder::new(compressed);
    let mut written = 0usize;
    while written < dst.len() {
        match decoder.read(&mut dst[written..]) {
            Ok(0) => return Ok(written),
            Ok(n) => written += n,
            Err(_) => return Err(E_FAIL),
        }
    }
    // Probe one extra byte so `ZlibDecoder` completes EOF + Adler-32 validation
    // and rejects streams whose decompressed length exceeds `dst.len()`.
    let mut extra = [0u8; 1];
    match decoder.read(&mut extra) {
        Ok(0) => Ok(written),
        Ok(_) | Err(_) => Err(E_FAIL),
    }
}

fn read_file_into_xbox(
    src: DStorageRequestSourceFileXbox,
    dst: &mut [u8],
) -> DStorageRequestResult {
    if src.file.is_null() {
        return DStorageRequestResult::err(E_POINTER, "null_src_file", 0);
    }
    // SAFETY: `src.file` is an `IDStorageFile*` (`DStorageFileObject`).
    let file = unsafe { &*(src.file as *const DStorageFileObject) };
    if file.closed.load(Ordering::Acquire) {
        return DStorageRequestResult::err(E_INVALIDARG, "src_file_closed", 0);
    }
    let Some(end) = src.file_offset.checked_add(dst.len() as u64) else {
        return DStorageRequestResult::err(E_HANDLE_EOF, "src_eof", src.file_offset);
    };
    if end > file.file_size {
        return DStorageRequestResult::err(E_HANDLE_EOF, "src_eof", file.file_size);
    }
    match file.vfs.read_at(&file.handle, src.file_offset, dst) {
        Ok(n) if n == dst.len() => DStorageRequestResult::OK,
        Ok(n) => DStorageRequestResult::err(E_HANDLE_EOF, "src_eof", n as u64),
        Err(_) => DStorageRequestResult::err(E_FAIL, "src_read_failed", 0),
    }
}

fn range_touches_tracked_virtual_allocation(
    ctx: &KernelContext,
    addr: usize,
    byte_span: usize,
) -> bool {
    if byte_span == 0 {
        return false;
    }
    const PROBE_STEP: usize = 4096;
    let Some(end) = addr.checked_add(byte_span) else {
        return true;
    };
    let mut probe = addr;
    while probe < end {
        if ctx.query_virtual_allocation(probe).is_some() {
            return true;
        }
        let Some(next) = (probe & !(PROBE_STEP - 1)).checked_add(PROBE_STEP) else {
            break;
        };
        probe = next;
    }
    ctx.query_virtual_allocation(end - 1).is_some()
}

#[cfg(target_os = "linux")]
fn is_host_range_accessible(addr: usize, len: usize, writable: bool) -> bool {
    let Some(end) = addr.checked_add(len) else {
        return false;
    };
    let Ok(maps) = std::fs::read_to_string("/proc/self/maps") else {
        return false;
    };
    let mut cursor = addr;
    for line in maps.lines() {
        let mut fields = line.split_ascii_whitespace();
        let Some(range) = fields.next() else {
            continue;
        };
        let Some(perms) = fields.next() else {
            continue;
        };
        let Some((lo_hex, hi_hex)) = range.split_once('-') else {
            continue;
        };
        let (Ok(lo), Ok(hi)) = (
            usize::from_str_radix(lo_hex, 16),
            usize::from_str_radix(hi_hex, 16),
        ) else {
            continue;
        };
        if hi <= cursor {
            continue;
        }
        if lo > cursor {
            return false;
        }
        let perms_bytes = perms.as_bytes();
        let readable_ok = perms_bytes.first() == Some(&b'r');
        let writable_ok = !writable || perms_bytes.get(1) == Some(&b'w');
        if !readable_ok || !writable_ok {
            return false;
        }
        cursor = hi.min(end);
        if cursor >= end {
            return true;
        }
    }
    false
}

/// Pin a guest virtual buffer `[addr, addr + len)` when a [`KernelContext`] is current.
///
/// - When `len == 0`, returns `Ok(None)` without touching memory.
/// - When a `KernelContext` is current:
///   1. Pins tracked committed guest virtual memory via `pin_virtual_range_writable` /
///      `pin_virtual_range` and returns `Ok(Some(pin))` held for the request's lifetime.
///   2. Fails closed (`Err(E_INVALIDARG)`) if the range touches any tracked guest allocation
///      (uncommitted, read-only destination, no-access, guard, placeholder, or partial span).
///   3. For untracked addresses (host test buffers vs unmapped/released pointers), verifies
///      OS-level readability/writability on Windows x86-64 (`VirtualQuery`) and Linux
///      (`/proc/self/maps`), failing closed with `Err(E_INVALIDARG)` for unmapped or
///      read-only destinations while preserving host-buffer test compatibility.
/// - When no `KernelContext` is current (host-only unit tests), keeps the untracked fallback.
fn pin_virtual_buffer(
    addr: usize,
    len: usize,
    writable: bool,
) -> Result<Option<VirtualRangePin>, i32> {
    if len == 0 {
        return Ok(None);
    }
    if addr == 0 {
        return Err(E_POINTER);
    }
    if addr.checked_add(len).is_none() {
        return Err(E_INVALIDARG);
    }
    if let Some(ctx) = KernelContext::current() {
        let pin = if writable {
            ctx.pin_virtual_range_writable(addr, len)
        } else {
            ctx.pin_virtual_range(addr, len)
        };
        if let Some(pin) = pin {
            return Ok(Some(pin));
        }
        if range_touches_tracked_virtual_allocation(&ctx, addr, len) {
            return Err(E_INVALIDARG);
        }
        #[cfg(all(windows, target_arch = "x86_64"))]
        {
            let accessible = if writable {
                crate::exception_dispatch::is_writable_argument_range(addr, len)
            } else {
                crate::exception_dispatch::is_readable_argument_range(addr, len)
            };
            return if accessible {
                Ok(None)
            } else {
                Err(E_INVALIDARG)
            };
        }
        #[cfg(target_os = "linux")]
        {
            return if is_host_range_accessible(addr, len, writable) {
                Ok(None)
            } else {
                Err(E_INVALIDARG)
            };
        }
        #[cfg(not(any(all(windows, target_arch = "x86_64"), target_os = "linux")))]
        {
            return Ok(None);
        }
    }
    Ok(None)
}

/// Re-read a live physical-page array at `Submit()` time when the enqueue-time snapshot
/// contains any PFN touched by `[page_offset .. page_offset + io_len)` that is not currently
/// live/valid (for example, `0x0` entries populated after `EnqueueRequest()`).
///
/// Valid enqueue-time snapshots are never re-read so short-lived stack arrays overwritten or
/// dropped after `EnqueueRequest()` keep working.
fn refresh_physical_pages_at_submit(
    page_array: *const usize,
    page_offset: usize,
    byte_len: usize,
    io_len: usize,
    pages_slot: &mut Option<Vec<u64>>,
) {
    if page_array.is_null() || byte_len == 0 || io_len == 0 {
        return;
    }
    let Some(existing) = pages_slot.as_deref() else {
        return;
    };
    if validate_physical_pages(existing, page_offset, io_len).is_ok() {
        return;
    }
    let Ok(page_offset_u16) = u16::try_from(page_offset) else {
        return;
    };
    let Some(span) = page_offset.checked_add(byte_len) else {
        return;
    };
    let num_pages = span.div_ceil(XMEM_PAGE_SIZE_DEFAULT);
    let Some(byte_span) = num_pages.checked_mul(std::mem::size_of::<usize>()) else {
        return;
    };
    let addr = page_array as usize;
    let _pin = if let Some(ctx) = KernelContext::current() {
        if let Some(pin) = ctx.pin_virtual_range(addr, byte_span) {
            Some(pin)
        } else if range_touches_tracked_virtual_allocation(&ctx, addr, byte_span) {
            // Tracked guest memory that is uncommitted, protected, placeholder, or only
            // partially tracked: fail closed instead of dereferencing it.
            return;
        } else {
            // Untracked host/test allocation (same trust model as `queue_enqueue_request_xbox`).
            None
        }
    } else {
        None
    };
    if let Ok(refreshed) = snapshot_page_array(page_array, page_offset_u16, byte_len) {
        *pages_slot = Some(refreshed);
    }
}

/// Maximum per-buffer capacity retained in thread-local DirectStorage scratch
/// after a request finishes (prevents one-off giant requests from pinning RAM).
const MAX_RETAINED_SCRATCH_BYTES: usize = 16 * 1024 * 1024;
/// Maximum number of scoped worker threads spawned for a parallel `Submit` segment.
const MAX_SUBMIT_WORKERS: usize = 12;

#[derive(Default)]
struct DStorageScratch {
    src: Vec<u8>,
    dst: Vec<u8>,
}

impl DStorageScratch {
    fn trim_oversized(&mut self) {
        if self.src.capacity() > MAX_RETAINED_SCRATCH_BYTES {
            self.src = Vec::new();
        }
        if self.dst.capacity() > MAX_RETAINED_SCRATCH_BYTES {
            self.dst = Vec::new();
        }
    }
}

#[inline]
fn ensure_scratch_len(buf: &mut Vec<u8>, len: usize) -> &mut [u8] {
    if buf.len() < len {
        buf.resize(len, 0);
    }
    &mut buf[..len]
}

thread_local! {
    static THREAD_DSTORAGE_SCRATCH: RefCell<DStorageScratch> =
        RefCell::new(DStorageScratch::default());
}

fn with_thread_scratch<R>(f: impl FnOnce(&mut DStorageScratch) -> R) -> R {
    THREAD_DSTORAGE_SCRATCH.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            let res = f(&mut guard);
            guard.trim_oversized();
            res
        } else {
            let mut local = DStorageScratch::default();
            f(&mut local)
        }
    })
}

struct PinnedSourceBytes<'a> {
    bytes: &'a [u8],
    _pin: Option<VirtualRangePin>,
}

fn read_request_source_xbox<'a>(
    queued: &QueuedRequestXbox,
    src_is_phys: bool,
    src_len: usize,
    src_scratch: &'a mut Vec<u8>,
) -> Result<PinnedSourceBytes<'a>, DStorageRequestResult> {
    let req = &queued.req;
    let opts = req.options;
    if src_is_phys {
        let Some(src_pfns) = queued.src_pages.as_deref() else {
            return Err(DStorageRequestResult::err(
                E_POINTER,
                "null_src_page_array",
                0,
            ));
        };
        let buf = ensure_scratch_len(src_scratch, src_len);
        if let Err(err) = read_physical_pages(src_pfns, queued.src_page_offset, buf) {
            return Err(map_physical_io_error(err, false));
        }
        return Ok(PinnedSourceBytes {
            bytes: &*buf,
            _pin: None,
        });
    }
    match opts.source_type() {
        0 => {
            // SAFETY: `source.file` is active when `source_type == 0` and `!src_is_phys`.
            let src = unsafe { req.source.file };
            let buf = ensure_scratch_len(src_scratch, src_len);
            let read_res = read_file_into_xbox(src, buf);
            if read_res.hr != S_OK {
                return Err(read_res);
            }
            Ok(PinnedSourceBytes {
                bytes: &*buf,
                _pin: None,
            })
        }
        1 => {
            // SAFETY: `source.source` is active when `source_type == 1` and `!src_is_phys`.
            let src_ptr = unsafe { req.source.source };
            if src_len > 0 && src_ptr.is_null() {
                return Err(DStorageRequestResult::err(
                    E_POINTER,
                    "null_src_ptr",
                    src_len as u64,
                ));
            }
            if src_len == 0 {
                Ok(PinnedSourceBytes {
                    bytes: &[],
                    _pin: None,
                })
            } else {
                let pin = match pin_virtual_buffer(src_ptr as usize, src_len, false) {
                    Ok(pin) => pin,
                    Err(hr) => {
                        return Err(DStorageRequestResult::err(
                            hr,
                            "src_unpinned",
                            src_len as u64,
                        ));
                    }
                };
                // SAFETY: `pin` guarantees `[src_ptr, src_ptr + src_len)` is committed, readable,
                // and pinned for the lifetime of `PinnedSourceBytes` (or verified host memory).
                let bytes = unsafe { std::slice::from_raw_parts(src_ptr as *const u8, src_len) };
                Ok(PinnedSourceBytes { bytes, _pin: pin })
            }
        }
        _ => Err(DStorageRequestResult::err(
            E_INVALIDARG,
            "invalid_source_type",
            u64::from(opts.source_type()),
        )),
    }
}

fn execute_bcpack_request_xbox(
    queued: &QueuedRequestXbox,
    mode: BcPackMode,
    tables: &BcPackTables<'_>,
    dst_is_phys: bool,
    src_is_phys: bool,
    dst_len: usize,
    src_len: usize,
    scratch: &mut DStorageScratch,
) -> DStorageRequestResult {
    let req = &queued.req;
    let dst_ptr = if dst_is_phys {
        std::ptr::null_mut()
    } else {
        // SAFETY: `destination.destination` is active when `!dst_is_phys`.
        let ptr = unsafe { req.destination.destination };
        if ptr.is_null() {
            return DStorageRequestResult::err(E_POINTER, "null_dst_ptr", 0);
        }
        ptr
    };
    let _dst_pin = if dst_is_phys {
        None
    } else {
        match pin_virtual_buffer(dst_ptr as usize, dst_len, true) {
            Ok(pin) => pin,
            Err(hr) => return DStorageRequestResult::err(hr, "dst_unpinned", dst_len as u64),
        }
    };
    let src_pinned = match read_request_source_xbox(queued, src_is_phys, src_len, &mut scratch.src)
    {
        Ok(b) => b,
        Err(err) => return err,
    };
    let decompressed = ensure_scratch_len(&mut scratch.dst, dst_len);
    match crate::bcpack::decompress_with_tables(mode, src_pinned.bytes, decompressed, tables) {
        Ok(written) if written == dst_len => {}
        Ok(_) => {
            return DStorageRequestResult::err(E_FAIL, "bcpack_decompress_failed", src_len as u64);
        }
        Err(BcPackError::MissingTables) => {
            return DStorageRequestResult::err(
                E_NOTIMPL,
                "bcpack_missing_tables",
                u64::from(mode.as_raw()),
            );
        }
        Err(BcPackError::UnsupportedMode(_)) => {
            return DStorageRequestResult::err(
                E_INVALIDARG,
                "bcpack_invalid_mode",
                u64::from(mode.as_raw()),
            );
        }
        Err(
            BcPackError::TruncatedInput
            | BcPackError::InvalidHeader
            | BcPackError::OutputTooSmall { .. }
            | BcPackError::OutputSizeMismatch { .. }
            | BcPackError::InvalidFinState
            | BcPackError::CorruptStream,
        ) => {
            return DStorageRequestResult::err(E_FAIL, "bcpack_decompress_failed", src_len as u64);
        }
    }
    // Release the source pin before forming `&mut [u8]` over the destination in case the
    // request specified overlapping virtual source/destination buffers.
    drop(src_pinned);
    if dst_is_phys {
        let Some(dst_pfns) = queued.dst_pages.as_deref() else {
            return DStorageRequestResult::err(E_POINTER, "null_dst_page_array", 0);
        };
        match write_physical_pages(dst_pfns, queued.dst_page_offset, decompressed) {
            Ok(()) => DStorageRequestResult::OK,
            Err(err) => map_physical_io_error(err, true),
        }
    } else {
        // SAFETY: `_dst_pin` guarantees `[dst_ptr, dst_ptr + dst_len)` is committed, writable,
        // and pinned for this write (or verified host memory in untracked tests).
        let dst_slice = unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut u8, dst_len) };
        dst_slice.copy_from_slice(decompressed);
        DStorageRequestResult::OK
    }
}

fn execute_request_xbox(
    queued: &mut QueuedRequestXbox,
    scratch: &mut DStorageScratch,
) -> DStorageRequestResult {
    if let Some(err) = queued.enqueue_error {
        return err;
    }
    let opts = queued.req.options;
    let bcpack_mode_raw = opts.bcpack_mode();
    let bcpack_mode = if bcpack_mode_raw != 0 {
        if opts.zlib_decompress() || opts.swizzle_mode() != 0 {
            return DStorageRequestResult::err(
                E_INVALIDARG,
                "bcpack_combined_unsupported",
                u64::from(bcpack_mode_raw),
            );
        }
        match BcPackMode::from_raw(bcpack_mode_raw as u8) {
            Ok(BcPackMode::Bc2) | Err(_) => {
                return DStorageRequestResult::err(
                    E_INVALIDARG,
                    "bcpack_invalid_mode",
                    u64::from(bcpack_mode_raw),
                );
            }
            Ok(mode) => Some(mode),
        }
    } else {
        None
    };
    if opts.swizzle_mode() != 0 {
        return DStorageRequestResult::err(
            E_NOTIMPL,
            "swizzle_unsupported",
            u64::from(opts.swizzle_mode()),
        );
    }
    let dst_len = queued.req.destination_size as usize;
    let src_len = queued.req.source_size as usize;
    if dst_len > MAX_DSTORAGE_REQUEST_BYTES {
        return DStorageRequestResult::err(E_INVALIDARG, "size_too_large", dst_len as u64);
    }
    if src_len > MAX_DSTORAGE_REQUEST_BYTES {
        return DStorageRequestResult::err(E_INVALIDARG, "size_too_large", src_len as u64);
    }
    if dst_len == 0 {
        return if src_len == 0 {
            DStorageRequestResult::OK
        } else {
            DStorageRequestResult::err(E_INVALIDARG, "zero_dst_nonzero_src", src_len as u64)
        };
    }
    if let Some(mode) = bcpack_mode
        && queued
            .bcpack_tables
            .as_deref()
            .and_then(|set| set.as_tables(mode))
            .is_none()
    {
        return DStorageRequestResult::err(
            E_NOTIMPL,
            "bcpack_missing_tables",
            u64::from(mode.as_raw()),
        );
    }
    if !opts.zlib_decompress() && bcpack_mode.is_none() && src_len > dst_len {
        return DStorageRequestResult::err(E_INVALIDARG, "src_gt_dst", src_len as u64);
    }

    let dst_is_phys = opts.destination_is_physical_pages();
    let src_is_phys = opts.source_is_physical_pages();
    let dst_io_len = if opts.zlib_decompress() || bcpack_mode.is_some() {
        dst_len
    } else {
        src_len
    };
    if dst_is_phys {
        // SAFETY: `destination.pages` is active when `dst_is_phys` is true.
        let dst_array = unsafe { queued.req.destination.pages.destination_page_array };
        refresh_physical_pages_at_submit(
            dst_array,
            queued.dst_page_offset,
            dst_len,
            dst_io_len,
            &mut queued.dst_pages,
        );
    }
    if src_is_phys {
        // SAFETY: `source.pages` is active when `src_is_phys` is true.
        let src_array = unsafe { queued.req.source.pages.source_page_array };
        refresh_physical_pages_at_submit(
            src_array,
            queued.src_page_offset,
            src_len,
            src_len,
            &mut queued.src_pages,
        );
    }

    if let Some(mode) = bcpack_mode {
        let Some(table_set) = queued.bcpack_tables.as_deref() else {
            return DStorageRequestResult::err(
                E_NOTIMPL,
                "bcpack_missing_tables",
                u64::from(mode.as_raw()),
            );
        };
        let Some(tables) = table_set.as_tables(mode) else {
            return DStorageRequestResult::err(
                E_NOTIMPL,
                "bcpack_missing_tables",
                u64::from(mode.as_raw()),
            );
        };
        return execute_bcpack_request_xbox(
            queued,
            mode,
            &tables,
            dst_is_phys,
            src_is_phys,
            dst_len,
            src_len,
            scratch,
        );
    }

    let req = &queued.req;

    if !dst_is_phys {
        // SAFETY: `destination.destination` is active when `!dst_is_phys`.
        let dst_ptr = unsafe { req.destination.destination };
        if dst_ptr.is_null() {
            return DStorageRequestResult::err(E_POINTER, "null_dst_ptr", 0);
        }
        let _dst_pin = match pin_virtual_buffer(dst_ptr as usize, dst_len, true) {
            Ok(pin) => pin,
            Err(hr) => return DStorageRequestResult::err(hr, "dst_unpinned", dst_len as u64),
        };

        if !src_is_phys && !opts.zlib_decompress() {
            return match opts.source_type() {
                0 => {
                    // SAFETY: `source.file` is active when `source_type == 0` and `!src_is_phys`.
                    let src = unsafe { req.source.file };
                    // SAFETY: `_dst_pin` guarantees `[dst_ptr, dst_ptr + dst_len)` is committed,
                    // writable, and pinned (`src_len <= dst_len`).
                    let dst_slice =
                        unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut u8, src_len) };
                    read_file_into_xbox(src, dst_slice)
                }
                1 => {
                    // SAFETY: `source.source` is active when `source_type == 1` and `!src_is_phys`.
                    let src_ptr = unsafe { req.source.source };
                    if src_len > 0 && src_ptr.is_null() {
                        return DStorageRequestResult::err(
                            E_POINTER,
                            "null_src_ptr",
                            src_len as u64,
                        );
                    }
                    if src_len > 0 {
                        let _src_pin = match pin_virtual_buffer(src_ptr as usize, src_len, false) {
                            Ok(pin) => pin,
                            Err(hr) => {
                                return DStorageRequestResult::err(
                                    hr,
                                    "src_unpinned",
                                    src_len as u64,
                                );
                            }
                        };
                        // SAFETY: `_src_pin` and `_dst_pin` keep both ranges readable/writable for
                        // `src_len` bytes (`src_len <= dst_len`); `ptr::copy` handles any
                        // intra-request overlap without aliasing `&mut` UB.
                        unsafe {
                            std::ptr::copy(src_ptr as *const u8, dst_ptr as *mut u8, src_len);
                        }
                    }
                    DStorageRequestResult::OK
                }
                _ => DStorageRequestResult::err(
                    E_INVALIDARG,
                    "invalid_source_type",
                    u64::from(opts.source_type()),
                ),
            };
        }

        if src_is_phys {
            let Some(src_pfns) = queued.src_pages.as_deref() else {
                return DStorageRequestResult::err(E_POINTER, "null_src_page_array", 0);
            };
            // SAFETY: `_dst_pin` guarantees `[dst_ptr, dst_ptr + dst_len)` is committed, writable,
            // and pinned for this call (physical page storage is disjoint from guest VA).
            let dst_slice = unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut u8, dst_len) };
            if !opts.zlib_decompress() {
                return match read_physical_pages(
                    src_pfns,
                    queued.src_page_offset,
                    &mut dst_slice[..src_len],
                ) {
                    Ok(()) => DStorageRequestResult::OK,
                    Err(err) => map_physical_io_error(err, false),
                };
            }
            let compressed = ensure_scratch_len(&mut scratch.src, src_len);
            if let Err(err) = read_physical_pages(src_pfns, queued.src_page_offset, compressed) {
                return map_physical_io_error(err, false);
            }
            return match decompress_zlib_into(compressed, dst_slice) {
                Ok(_) => DStorageRequestResult::OK,
                Err(hr) => DStorageRequestResult::err(hr, "zlib_decompress_failed", src_len as u64),
            };
        }

        // `!dst_is_phys && !src_is_phys && opts.zlib_decompress()`
        return match opts.source_type() {
            0 => {
                // SAFETY: `source.file` is active when `source_type == 0` and `!src_is_phys`.
                let src = unsafe { req.source.file };
                let compressed = ensure_scratch_len(&mut scratch.src, src_len);
                let read_res = read_file_into_xbox(src, compressed);
                if read_res.hr != S_OK {
                    return read_res;
                }
                // SAFETY: `_dst_pin` guarantees `[dst_ptr, dst_ptr + dst_len)` is committed,
                // writable, and pinned for this decompression.
                let dst_slice =
                    unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut u8, dst_len) };
                match decompress_zlib_into(compressed, dst_slice) {
                    Ok(_) => DStorageRequestResult::OK,
                    Err(hr) => {
                        DStorageRequestResult::err(hr, "zlib_decompress_failed", src_len as u64)
                    }
                }
            }
            1 => {
                // SAFETY: `source.source` is active when `source_type == 1` and `!src_is_phys`.
                let src_ptr = unsafe { req.source.source };
                if src_len > 0 && src_ptr.is_null() {
                    return DStorageRequestResult::err(E_POINTER, "null_src_ptr", src_len as u64);
                }
                let _src_pin = if src_len == 0 {
                    None
                } else {
                    match pin_virtual_buffer(src_ptr as usize, src_len, false) {
                        Ok(pin) => pin,
                        Err(hr) => {
                            return DStorageRequestResult::err(hr, "src_unpinned", src_len as u64);
                        }
                    }
                };
                // Avoid forming overlapping `&[u8]` and `&mut [u8]` if the guest passed
                // overlapping virtual source and destination buffers for zlib decompression.
                let src_addr = src_ptr as usize;
                let dst_addr = dst_ptr as usize;
                let overlaps = src_len > 0
                    && src_addr < dst_addr.saturating_add(dst_len)
                    && dst_addr < src_addr.saturating_add(src_len);
                let src_slice: &[u8] = if src_len == 0 {
                    &[]
                } else if overlaps {
                    let copied = ensure_scratch_len(&mut scratch.src, src_len);
                    // SAFETY: `_src_pin` guarantees `[src_ptr, src_ptr + src_len)` is readable.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            src_ptr as *const u8,
                            copied.as_mut_ptr(),
                            src_len,
                        );
                    }
                    &*copied
                } else {
                    // SAFETY: `_src_pin` guarantees `[src_ptr, src_ptr + src_len)` is readable and
                    // disjoint from `[dst_ptr, dst_ptr + dst_len)`.
                    unsafe { std::slice::from_raw_parts(src_ptr as *const u8, src_len) }
                };
                // SAFETY: `_dst_pin` guarantees `[dst_ptr, dst_ptr + dst_len)` is committed,
                // writable, pinned, and disjoint from `src_slice`.
                let dst_slice =
                    unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut u8, dst_len) };
                match decompress_zlib_into(src_slice, dst_slice) {
                    Ok(_) => DStorageRequestResult::OK,
                    Err(hr) => {
                        DStorageRequestResult::err(hr, "zlib_decompress_failed", src_len as u64)
                    }
                }
            }
            _ => DStorageRequestResult::err(
                E_INVALIDARG,
                "invalid_source_type",
                u64::from(opts.source_type()),
            ),
        };
    }

    // Physical-page destination path (`dst_is_phys == true`).
    let Some(dst_pfns) = queued.dst_pages.as_deref() else {
        return DStorageRequestResult::err(E_POINTER, "null_dst_page_array", 0);
    };
    let src_pinned = match read_request_source_xbox(queued, src_is_phys, src_len, &mut scratch.src)
    {
        Ok(b) => b,
        Err(err) => return err,
    };

    if !opts.zlib_decompress() {
        return match write_physical_pages(dst_pfns, queued.dst_page_offset, src_pinned.bytes) {
            Ok(()) => DStorageRequestResult::OK,
            Err(err) => map_physical_io_error(err, true),
        };
    }

    let decompressed = ensure_scratch_len(&mut scratch.dst, dst_len);
    let written = match decompress_zlib_into(src_pinned.bytes, decompressed) {
        Ok(n) => n,
        Err(hr) => return DStorageRequestResult::err(hr, "zlib_decompress_failed", src_len as u64),
    };
    match write_physical_pages(dst_pfns, queued.dst_page_offset, &decompressed[..written]) {
        Ok(()) => DStorageRequestResult::OK,
        Err(err) => map_physical_io_error(err, true),
    }
}

fn record_request_failure(obj: &DStorageQueueObject, hr: i32, cancellation_tag: u64) {
    let mut state = obj.error_state.lock().unwrap_or_else(|e| e.into_inner());
    if state.record.failure_count == 0 {
        state.record.first_failure_hresult = hr;
        state.record.first_failure_command_type = 0;
        state.record.failed_request_tag = cancellation_tag;
    }
    state.record.failure_count = state.record.failure_count.saturating_add(1);
    if let Some(ctx) = KernelContext::current() {
        state.error_events.retain(|&h| ctx.set_event(h).is_ok());
    }
}

enum SegmentRequest {
    Windows(DStorageRequest),
    Xbox(QueuedRequestXbox),
}

// SAFETY: `queue_submit` blocks on per-wave completion before returning, so COM
// file objects and any untracked host test buffers outlive worker execution.
// Dependency-wave partitioning guarantees no two requests executing concurrently
// in the same wave write overlapping destinations or race read/write memory
// spans, and each worker pins tracked guest virtual ranges via
// `KernelContext::pin_virtual_range_writable` / `pin_virtual_range` across its
// slice accesses while entering the submitting `KernelContext`.
unsafe impl Send for SegmentRequest {}

enum SegmentOutcome {
    Windows {
        hr: i32,
        cancellation_tag: u64,
    },
    Xbox {
        req: QueuedRequestXbox,
        res: DStorageRequestResult,
    },
}

// SAFETY: Moves the completed `QueuedRequestXbox` back to the submitting thread
// solely for ordered telemetry, tracing, and `record_request_failure` after all
// buffer accesses have completed and pins have been released.
unsafe impl Send for SegmentOutcome {}

fn execute_segment_request(req: SegmentRequest, scratch: &mut DStorageScratch) -> SegmentOutcome {
    match req {
        SegmentRequest::Windows(req) => SegmentOutcome::Windows {
            hr: execute_request(&req),
            cancellation_tag: req.cancellation_tag,
        },
        SegmentRequest::Xbox(mut req) => {
            let res = execute_request_xbox(&mut req, scratch);
            SegmentOutcome::Xbox { req, res }
        }
    }
}

fn apply_segment_outcome(
    obj: &DStorageQueueObject,
    this_addr: usize,
    ok_count: &mut usize,
    fail_count: &mut usize,
    first_hr: &mut i32,
    batch_hr: &mut i32,
    outcome: SegmentOutcome,
) {
    match outcome {
        SegmentOutcome::Windows {
            hr,
            cancellation_tag,
        } => {
            if hr == S_OK {
                *ok_count += 1;
            } else {
                *fail_count += 1;
                if *first_hr == S_OK {
                    *first_hr = hr;
                }
                if *batch_hr == S_OK {
                    *batch_hr = hr;
                }
                record_request_failure(obj, hr, cancellation_tag);
            }
        }
        SegmentOutcome::Xbox { req, res } => {
            let bcpack_mode = req.req.options.bcpack_mode();
            if bcpack_mode != 0 {
                record_bcpack_outcome(bcpack_mode as u8, &res);
            }
            if res.hr == S_OK {
                *ok_count += 1;
            } else {
                *fail_count += 1;
                if *first_hr == S_OK {
                    *first_hr = res.hr;
                }
                if *batch_hr == S_OK {
                    *batch_hr = res.hr;
                }
                let trace_cat = if matches!(
                    res.reason,
                    "bcpack_missing_tables"
                        | "bcpack_decompress_failed"
                        | "bcpack_invalid_mode"
                        | "bcpack_combined_unsupported"
                ) {
                    crate::trace::HleTraceCategory::DStorageBcpackFailure
                } else {
                    crate::trace::HleTraceCategory::DStorageFailure
                };
                if crate::trace::should_trace_capped(trace_cat) {
                    use std::fmt::Write;
                    let opts = req.req.options;
                    let dst_phys = opts.destination_is_physical_pages();
                    let src_phys = opts.source_is_physical_pages();
                    let (dst_pfn_count, first_dst_pfn, last_dst_pfn) =
                        req.dst_pages.as_deref().map_or((0, 0, 0), |pfns| {
                            (
                                pfns.len(),
                                pfns.first().copied().unwrap_or(0),
                                pfns.last().copied().unwrap_or(0),
                            )
                        });
                    let mut msg = format!(
                        "IDStorageQueueX::RequestFailed(this={this_addr:#x}, hr={:#x}, reason={}, detail={:#x}, opts={:#x}, zlib={}, bcpack={}, dst_phys={dst_phys}, src_phys={src_phys}, dst_size={}, src_size={}, dst_page_off={:#x}, dst_pfn_count={dst_pfn_count}, first_dst_pfn={first_dst_pfn:#x}, last_dst_pfn={last_dst_pfn:#x}",
                        res.hr,
                        res.reason,
                        res.detail,
                        opts.as_u64,
                        opts.zlib_decompress(),
                        opts.bcpack_mode(),
                        req.req.destination_size,
                        req.req.source_size,
                        req.dst_page_offset,
                    );
                    if src_phys {
                        let (src_pfn_count, first_src_pfn, last_src_pfn) =
                            req.src_pages.as_deref().map_or((0, 0, 0), |pfns| {
                                (
                                    pfns.len(),
                                    pfns.first().copied().unwrap_or(0),
                                    pfns.last().copied().unwrap_or(0),
                                )
                            });
                        let _ = write!(
                            msg,
                            ", src_page_off={:#x}, src_pfn_count={src_pfn_count}, first_src_pfn={first_src_pfn:#x}, last_src_pfn={last_src_pfn:#x}",
                            req.src_page_offset,
                        );
                    }
                    let bad_pfn_idx = match res.reason {
                        "dst_invalid_pfn" => req.dst_pages.as_deref().and_then(|pfns| {
                            let start = req.dst_page_offset / XMEM_PAGE_SIZE_DEFAULT;
                            pfns.get(start..)
                                .and_then(|slice| slice.iter().position(|&p| p == res.detail))
                                .map(|i| start + i)
                        }),
                        "src_invalid_pfn" => req.src_pages.as_deref().and_then(|pfns| {
                            let start = req.src_page_offset / XMEM_PAGE_SIZE_DEFAULT;
                            pfns.get(start..)
                                .and_then(|slice| slice.iter().position(|&p| p == res.detail))
                                .map(|i| start + i)
                        }),
                        _ => None,
                    };
                    if let Some(idx) = bad_pfn_idx {
                        let _ = write!(msg, ", bad_pfn_idx={idx}");
                    }
                    msg.push(')');
                    crate::trace::record_hle_call(msg);
                }
                record_request_failure(obj, res.hr, req.req.cancellation_tag);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AccessSpan {
    /// No guest virtual/physical memory accessed by this side of the request.
    None,
    /// Virtual byte span `[start, end)` (`start < end`).
    Virtual(usize, usize),
    /// Conservatively conflicts with any conflicting access (physical pages or address overflow).
    Conservative,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RequestAccess {
    dst: AccessSpan,
    src: AccessSpan,
}

fn virtual_span(ptr: usize, len: usize) -> AccessSpan {
    if ptr == 0 || len == 0 {
        return AccessSpan::None;
    }
    match ptr.checked_add(len) {
        Some(end) => AccessSpan::Virtual(ptr, end),
        None => AccessSpan::Conservative,
    }
}

fn spans_overlap(a: AccessSpan, b: AccessSpan) -> bool {
    match (a, b) {
        (AccessSpan::None, _) | (_, AccessSpan::None) => false,
        (AccessSpan::Conservative, _) | (_, AccessSpan::Conservative) => true,
        (AccessSpan::Virtual(a0, a1), AccessSpan::Virtual(b0, b1)) => a0 < b1 && b0 < a1,
    }
}

fn request_access(req: &SegmentRequest) -> RequestAccess {
    match req {
        SegmentRequest::Windows(r) => {
            if r.options.compression_format() != 0
                || r.options.destination_type() != DSTORAGE_REQUEST_DESTINATION_MEMORY
            {
                return RequestAccess {
                    dst: AccessSpan::None,
                    src: AccessSpan::None,
                };
            }
            // SAFETY: `destination.memory` is active when `destination_type == 0`.
            let dst = unsafe { r.destination.memory };
            let dst_len = dst.size as usize;
            let dst_span = virtual_span(dst.buffer as usize, dst_len);
            let src_span = if r.options.source_type() == DSTORAGE_REQUEST_SOURCE_MEMORY {
                // SAFETY: `source.memory` is active when `source_type == 1`.
                let src = unsafe { r.source.memory };
                virtual_span(src.source as usize, (src.size as usize).min(dst_len))
            } else {
                AccessSpan::None
            };
            RequestAccess {
                dst: dst_span,
                src: src_span,
            }
        }
        SegmentRequest::Xbox(queued) => {
            if queued.enqueue_error.is_some() {
                return RequestAccess {
                    dst: AccessSpan::None,
                    src: AccessSpan::None,
                };
            }
            let r = &queued.req;
            let opts = r.options;
            let dst_span = if opts.destination_is_physical_pages() {
                AccessSpan::Conservative
            } else {
                // SAFETY: `destination.destination` is active when `!destination_is_physical_pages()`.
                let dst_ptr = unsafe { r.destination.destination };
                virtual_span(dst_ptr as usize, r.destination_size as usize)
            };
            let src_span = if opts.source_is_physical_pages() {
                AccessSpan::Conservative
            } else if opts.source_type() == 1 {
                // SAFETY: `source.source` is active when `source_type == 1 && !source_is_physical_pages()`.
                let src_ptr = unsafe { r.source.source };
                virtual_span(src_ptr as usize, r.source_size as usize)
            } else {
                AccessSpan::None
            };
            RequestAccess {
                dst: dst_span,
                src: src_span,
            }
        }
    }
}

fn requests_conflict(prior: RequestAccess, curr: RequestAccess) -> bool {
    // Physical-page destinations (and overflowing destinations) conflict conservatively with
    // every other request so they are serialized in submission order.
    if matches!(prior.dst, AccessSpan::Conservative) || matches!(curr.dst, AccessSpan::Conservative)
    {
        return true;
    }
    spans_overlap(prior.dst, curr.dst)
        || spans_overlap(prior.dst, curr.src)
        || spans_overlap(prior.src, curr.dst)
}

/// Partition a segment of requests into conflict-free dependency waves.
///
/// Each request is assigned `wave(i) = 1 + max(wave(j))` over all prior conflicting
/// requests `j < i`, or `0` when no prior request conflicts. Requests within a single
/// wave have pairwise disjoint write spans (and no RAW/WAR hazards) and may execute
/// concurrently, while waves execute strictly in order.
fn partition_into_waves(segment: Vec<SegmentRequest>) -> Vec<Vec<(usize, SegmentRequest)>> {
    let n = segment.len();
    if n == 0 {
        return Vec::new();
    }
    let accesses: Vec<RequestAccess> = segment.iter().map(request_access).collect();
    let mut wave_of = vec![0usize; n];
    let mut max_wave = 0usize;
    for i in 0..n {
        let mut w = 0usize;
        for j in 0..i {
            if requests_conflict(accesses[j], accesses[i]) {
                w = w.max(wave_of[j] + 1);
            }
        }
        wave_of[i] = w;
        max_wave = max_wave.max(w);
    }
    let mut waves: Vec<Vec<(usize, SegmentRequest)>> = (0..=max_wave).map(|_| Vec::new()).collect();
    for (idx, req) in segment.into_iter().enumerate() {
        waves[wave_of[idx]].push((idx, req));
    }
    waves
}

thread_local! {
    /// Re-entrancy guard: set to `true` on DirectStorage worker-pool threads so nested
    /// `Submit` calls execute inline instead of deadlocking the bounded pool.
    static IN_DSTORAGE_POOL_WORKER: Cell<bool> = const { Cell::new(false) };
}

struct WaveCompletionState {
    remaining: usize,
    outcomes: Vec<(usize, SegmentOutcome)>,
    panicked: bool,
}

struct WaveCompletion {
    state: Mutex<WaveCompletionState>,
    cv: Condvar,
}

impl WaveCompletion {
    fn new(count: usize) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(WaveCompletionState {
                remaining: count,
                outcomes: Vec::with_capacity(count),
                panicked: false,
            }),
            cv: Condvar::new(),
        })
    }

    fn record_outcome(&self, idx: usize, outcome: SegmentOutcome) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.outcomes.push((idx, outcome));
        guard.remaining = guard.remaining.saturating_sub(1);
        if guard.remaining == 0 {
            self.cv.notify_all();
        }
    }

    fn record_panic(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.panicked = true;
        guard.remaining = guard.remaining.saturating_sub(1);
        if guard.remaining == 0 {
            self.cv.notify_all();
        }
    }

    fn wait_all(&self) -> Vec<(usize, SegmentOutcome)> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while guard.remaining > 0 {
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        assert!(
            !guard.panicked,
            "DirectStorage worker thread panicked while executing a request"
        );
        std::mem::take(&mut guard.outcomes)
    }
}

struct PoolJob {
    idx: usize,
    req: SegmentRequest,
    parent_ctx: Option<Arc<KernelContext>>,
    completion: Arc<WaveCompletion>,
}

struct PoolState {
    jobs: VecDeque<PoolJob>,
    spawned_workers: usize,
    idle_workers: usize,
    next_worker_id: usize,
}

struct DStorageWorkerPool {
    max_workers: usize,
    state: Mutex<PoolState>,
    cv: Condvar,
}

impl DStorageWorkerPool {
    fn new() -> Self {
        let max_workers = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(2)
            .clamp(2, MAX_SUBMIT_WORKERS);
        Self {
            max_workers,
            state: Mutex::new(PoolState {
                jobs: VecDeque::new(),
                spawned_workers: 0,
                idle_workers: 0,
                next_worker_id: 0,
            }),
            cv: Condvar::new(),
        }
    }

    fn worker_loop(&'static self) {
        struct WorkerExitGuard {
            pool: &'static DStorageWorkerPool,
        }
        impl Drop for WorkerExitGuard {
            fn drop(&mut self) {
                let mut guard = self.pool.state.lock().unwrap_or_else(|e| e.into_inner());
                guard.spawned_workers = guard.spawned_workers.saturating_sub(1);
            }
        }
        struct JobPanicGuard {
            completion: Option<Arc<WaveCompletion>>,
        }
        impl Drop for JobPanicGuard {
            fn drop(&mut self) {
                if let Some(completion) = self.completion.take() {
                    completion.record_panic();
                }
            }
        }

        IN_DSTORAGE_POOL_WORKER.with(|flag| flag.set(true));
        let _exit_guard = WorkerExitGuard { pool: self };

        loop {
            let job = {
                let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                guard.idle_workers = guard.idle_workers.saturating_add(1);
                while guard.jobs.is_empty() {
                    guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
                guard.idle_workers = guard.idle_workers.saturating_sub(1);
                guard.jobs.pop_front().expect("checked non-empty")
            };

            let mut panic_guard = JobPanicGuard {
                completion: Some(Arc::clone(&job.completion)),
            };
            let PoolJob {
                idx,
                req,
                parent_ctx,
                completion: _,
            } = job;
            let outcome = {
                let _kernel_guard = parent_ctx.as_ref().map(KernelContext::enter);
                with_thread_scratch(|scratch| execute_segment_request(req, scratch))
            };
            // Drop `parent_ctx` before signaling completion so idle pool threads never keep a
            // submitting `KernelContext` alive after `queue_submit` returns.
            drop(parent_ctx);
            if let Some(completion) = panic_guard.completion.take() {
                completion.record_outcome(idx, outcome);
            }
        }
    }

    fn execute_wave(
        &'static self,
        wave: Vec<(usize, SegmentRequest)>,
        parent_ctx: Option<&Arc<KernelContext>>,
    ) -> Vec<(usize, SegmentOutcome)> {
        if wave.len() <= 1 || IN_DSTORAGE_POOL_WORKER.with(Cell::get) {
            return with_thread_scratch(|scratch| {
                wave.into_iter()
                    .map(|(idx, req)| (idx, execute_segment_request(req, scratch)))
                    .collect()
            });
        }

        let count = wave.len();
        let completion = WaveCompletion::new(count);

        {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let busy = guard.spawned_workers.saturating_sub(guard.idle_workers);
            let desired = busy.saturating_add(count).min(self.max_workers);
            while guard.spawned_workers < desired {
                let id = guard.next_worker_id;
                let spawned = std::thread::Builder::new()
                    .name(format!("nyxia-dstorage-{id}"))
                    .spawn(move || self.worker_loop());
                if spawned.is_ok() {
                    guard.spawned_workers += 1;
                    guard.next_worker_id += 1;
                } else {
                    break;
                }
            }
            if guard.spawned_workers == 0 {
                drop(guard);
                return with_thread_scratch(|scratch| {
                    wave.into_iter()
                        .map(|(idx, req)| (idx, execute_segment_request(req, scratch)))
                        .collect()
                });
            }
            for (idx, req) in wave {
                guard.jobs.push_back(PoolJob {
                    idx,
                    req,
                    parent_ctx: parent_ctx.cloned(),
                    completion: Arc::clone(&completion),
                });
            }
            self.cv.notify_all();
        }

        completion.wait_all()
    }

    #[cfg(test)]
    fn spawned_worker_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .spawned_workers
    }

    #[cfg(test)]
    fn total_workers_spawned(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .next_worker_id
    }
}

static DSTORAGE_WORKER_POOL: OnceLock<DStorageWorkerPool> = OnceLock::new();

fn dstorage_worker_pool() -> &'static DStorageWorkerPool {
    DSTORAGE_WORKER_POOL.get_or_init(DStorageWorkerPool::new)
}

fn execute_request_segment(
    segment: Vec<SegmentRequest>,
    parent_ctx: Option<&Arc<KernelContext>>,
) -> Vec<SegmentOutcome> {
    if segment.len() <= 1 {
        return with_thread_scratch(|scratch| {
            segment
                .into_iter()
                .map(|req| execute_segment_request(req, scratch))
                .collect()
        });
    }

    let pool = dstorage_worker_pool();
    let total = segment.len();
    let waves = partition_into_waves(segment);
    let mut ordered = Vec::with_capacity(total);
    for wave in waves {
        ordered.extend(pool.execute_wave(wave, parent_ctx));
    }
    ordered.sort_unstable_by_key(|(idx, _)| *idx);
    ordered.into_iter().map(|(_, outcome)| outcome).collect()
}

nyxia_guest_fn! {
unsafe extern "win64" fn queue_submit(this: *mut c_void) {
    if this.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    if obj.closed.load(Ordering::Acquire) {
        return;
    }
    let ops = {
        let mut guard = obj.pending.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *guard)
    };
    let op_count = ops.len();
    let this_addr = this as usize;
    let parent_ctx = KernelContext::current();
    let mut ok_count = 0usize;
    let mut fail_count = 0usize;
    let mut first_hr = S_OK;
    let mut batch_hr = S_OK;
    let mut segment: Vec<SegmentRequest> = Vec::new();

    for op in ops {
        match op {
            QueuedOp::Request(req) => segment.push(SegmentRequest::Windows(req)),
            QueuedOp::RequestXbox(req) => segment.push(SegmentRequest::Xbox(req)),
            barrier => {
                if !segment.is_empty() {
                    let pending_seg = std::mem::take(&mut segment);
                    for outcome in execute_request_segment(pending_seg, parent_ctx.as_ref()) {
                        apply_segment_outcome(
                            obj,
                            this_addr,
                            &mut ok_count,
                            &mut fail_count,
                            &mut first_hr,
                            &mut batch_hr,
                            outcome,
                        );
                    }
                }
                match barrier {
                    QueuedOp::Status { array, index } => {
                        if array != 0 {
                            // SAFETY: `array` is a live `DStorageStatusArrayObject`.
                            let arr = unsafe { &*(array as *const DStorageStatusArrayObject) };
                            let mut guard = arr.entries.lock().unwrap_or_else(|e| e.into_inner());
                            if let Some(slot) = guard.get_mut(index as usize) {
                                slot.complete = true;
                                slot.hresult = batch_hr;
                                if batch_hr >= 0 {
                                    TELEMETRY_STATUS_COMPLETED_OK.fetch_add(1, Ordering::Relaxed);
                                } else {
                                    TELEMETRY_STATUS_COMPLETED_ERR.fetch_add(1, Ordering::Relaxed);
                                }
                            } else {
                                TELEMETRY_STATUS_COMPLETED_ERR.fetch_add(1, Ordering::Relaxed);
                            }
                        } else {
                            TELEMETRY_STATUS_COMPLETED_ERR.fetch_add(1, Ordering::Relaxed);
                        }
                        batch_hr = S_OK;
                    }
                    QueuedOp::Signal {
                        fence,
                        value,
                        ref_held,
                    } => {
                        // SAFETY: `fence` is held alive by the `AddRef` acquired on enqueue (when valid).
                        match unsafe { invoke_fence_signal(fence, value) } {
                            Some(hr) if hr >= 0 => {
                                TELEMETRY_SIGNAL_SIGNALED.fetch_add(1, Ordering::Relaxed);
                            }
                            _ => {
                                TELEMETRY_SIGNAL_FAILED.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        if ref_held {
                            // SAFETY: balances the `IUnknown::AddRef` invoked in `queue_enqueue_signal`.
                            unsafe { invoke_com_release(fence) };
                        }
                    }
                    QueuedOp::SetEvent(handle) => {
                        let ok = parent_ctx
                            .as_ref()
                            .is_some_and(|ctx| ctx.set_event(handle as u64).is_ok());
                        if ok {
                            TELEMETRY_EVENT_SIGNALED.fetch_add(1, Ordering::Relaxed);
                        } else {
                            TELEMETRY_EVENT_FAILED.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    QueuedOp::Request(_) | QueuedOp::RequestXbox(_) => unreachable!(),
                }
            }
        }
    }
    if !segment.is_empty() {
        for outcome in execute_request_segment(segment, parent_ctx.as_ref()) {
            apply_segment_outcome(
                obj,
                this_addr,
                &mut ok_count,
                &mut fail_count,
                &mut first_hr,
                &mut batch_hr,
                outcome,
            );
        }
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "IDStorageQueue::Submit(this={this_addr:#x}, ops={op_count}, ok={ok_count}, fail={fail_count}, first_hr={first_hr:#x})"
        ));
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn queue_cancel_requests_with_tag(this: *mut c_void, mask: u64, value: u64) {
    if this.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    let mut guard = obj.pending.lock().unwrap_or_else(|e| e.into_inner());
    guard.retain(|op| match op {
        QueuedOp::Request(req) => (req.cancellation_tag & mask) != value,
        QueuedOp::RequestXbox(req) => (req.req.cancellation_tag & mask) != value,
        QueuedOp::Status { .. } | QueuedOp::Signal { .. } | QueuedOp::SetEvent(_) => true,
    });
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn queue_close(this: *mut c_void) {
    if this.is_null() {
        return;
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!("IDStorageQueue::Close(this={:#x})", this as usize));
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    let drained = {
        let mut guard = obj.pending.lock().unwrap_or_else(|e| e.into_inner());
        obj.closed.store(true, Ordering::Release);
        std::mem::take(&mut *guard)
    };
    release_queued_ops(drained);
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn queue_retrieve_error_record(
    this: *mut c_void,
    record: *mut DStorageErrorRecord,
) {
    if this.is_null() || record.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    let mut state = obj.error_state.lock().unwrap_or_else(|e| e.into_inner());
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "IDStorageQueue::RetrieveErrorRecord(this={:#x}, failure_count={})",
            this as usize, state.record.failure_count
        ));
    }
    // SAFETY: `record` is non-null and writable.
    unsafe {
        *record = state.record;
    }
    state.record = DStorageErrorRecord::default();
    if let Some(ctx) = KernelContext::current() {
        state.error_events.retain(|&h| ctx.reset_event(h).is_ok());
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn queue_get_error_event(this: *mut c_void) -> *mut c_void {
    if this.is_null() {
        return std::ptr::null_mut();
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    let mut state = obj.error_state.lock().unwrap_or_else(|e| e.into_inner());
    let handle = if let Some(ctx) = KernelContext::current() {
        let signalled = state.record.failure_count > 0;
        let h = ctx.create_event(true, signalled);
        state.error_events.push(h);
        h as usize
    } else {
        0
    };
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "IDStorageQueueX::GetErrorEvent(this={:#x}) -> {handle:#x}",
            this as usize
        ));
    }
    handle as *mut c_void
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn queue_query(this: *mut c_void, info: *mut DStorageQueueInfo) {
    if this.is_null() || info.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    let pending_len = obj.pending.lock().unwrap_or_else(|e| e.into_inner()).len();
    let empty = obj.desc.capacity.saturating_sub(pending_len as u16);
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "IDStorageQueue::Query(this={:#x}, empty_slots={empty})",
            this as usize
        ));
    }
    let out = DStorageQueueInfo {
        desc: obj.desc,
        empty_slot_count: empty,
        request_count_until_auto_submit: obj.desc.capacity,
    };
    // SAFETY: `info` is non-null and writable for `DStorageQueueInfo` (40 bytes).
    unsafe {
        *info = out;
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn queue_query_xbox(this: *mut c_void, info: *mut DStorageQueueInfoXbox) {
    if this.is_null() || info.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    let pending_len = obj.pending.lock().unwrap_or_else(|e| e.into_inner()).len();
    let empty = obj.desc.capacity.saturating_sub(pending_len as u16);
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "IDStorageQueueX::Query(this={:#x}, empty_slots={empty})",
            this as usize
        ));
    }
    let out = DStorageQueueInfoXbox {
        desc: DStorageQueueDescXbox {
            source_type: obj.desc.source_type,
            capacity: obj.desc.capacity,
            priority: obj.desc.priority,
            name: obj.desc.name,
        },
        empty_slot_count: empty,
        request_count_until_auto_submit: obj.desc.capacity,
    };
    // SAFETY: `info` is non-null and writable for `DStorageQueueInfoXbox` (32 bytes).
    unsafe {
        *info = out;
    }
}
}

nyxia_guest_fn! {
unsafe extern "win64" fn queue_query1(this: *mut c_void, info: *mut DStorageQueueInfo1) {
    if this.is_null() || info.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    let pending_len = obj.pending.lock().unwrap_or_else(|e| e.into_inner()).len();
    let empty = obj.desc.capacity.saturating_sub(pending_len as u16);
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "IDStorageQueueX2::Query1(this={:#x}, empty_slots={empty}, options={:#x})",
            this as usize, obj.options
        ));
    }
    let out = DStorageQueueInfo1 {
        desc: DStorageQueueDesc1 {
            source_type: obj.desc.source_type,
            capacity: obj.desc.capacity,
            priority: obj.desc.priority,
            name: obj.desc.name,
            options: obj.options,
        },
        empty_slot_count: empty,
        request_count_until_auto_submit: obj.desc.capacity,
    };
    // SAFETY: `info` is non-null and writable for `DStorageQueueInfo1` (40 bytes).
    unsafe {
        *info = out;
    }
}
}

fn dstorage_queue_vtbl() -> &'static IDStorageQueueVtbl {
    static VTBL: std::sync::OnceLock<IDStorageQueueVtbl> = std::sync::OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = IDStorageQueueVtbl {
            query_interface: queue_query_interface,
            add_ref: queue_add_ref,
            release: queue_release,
            enqueue_request: queue_enqueue_request,
            enqueue_status: queue_enqueue_status,
            enqueue_signal: queue_enqueue_signal,
            enqueue_set_event: queue_enqueue_set_event,
            submit: queue_submit,
            cancel_requests_with_tag: queue_cancel_requests_with_tag,
            close: queue_close,
            retrieve_error_record: queue_retrieve_error_record,
            query: queue_query,
        };
        // SAFETY: `IDStorageQueueVtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}

fn dstorage_queue_x2_vtbl() -> &'static IDStorageQueueX2Vtbl {
    static VTBL: std::sync::OnceLock<IDStorageQueueX2Vtbl> = std::sync::OnceLock::new();
    VTBL.get_or_init(|| {
        let mut v = IDStorageQueueX2Vtbl {
            query_interface: queue_query_interface,
            add_ref: queue_add_ref,
            release: queue_release,
            enqueue_request: queue_enqueue_request_xbox,
            enqueue_status: queue_enqueue_status,
            enqueue_signal: queue_enqueue_signal,
            submit: queue_submit,
            cancel_requests_with_tag: queue_cancel_requests_with_tag,
            close: queue_close,
            get_error_event: queue_get_error_event,
            retrieve_error_record: queue_retrieve_error_record,
            query: queue_query_xbox,
            enqueue_set_event: queue_enqueue_set_event,
            query1: queue_query1,
        };
        // SAFETY: `IDStorageQueueX2Vtbl` is a `#[repr(C)]` struct of fn pointers.
        unsafe { crate::tls_bridge::wrap_vtbl_slots(&mut v) };
        v
    })
}

// ============================================================================
// DLL Exports
// ============================================================================

nyxia_guest_fn! {
/// `DStorageSetConfiguration(configuration) -> HRESULT`.
pub extern "win64" fn win64_dstorage_set_configuration(
    _configuration: *const DStorageConfiguration,
) -> i32 {
    S_OK
}
}

unsafe fn dstorage_get_factory_impl(
    fn_name: &str,
    default_flavor: FactoryFlavor,
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        if crate::trace::hle_trace_stderr_enabled() {
            let riid_str = unsafe { format_riid(riid) };
            crate::trace::record_hle_call(format!(
                "{fn_name}(riid={riid_str}, ppv=0x0) -> {E_POINTER:#x}"
            ));
        }
        return E_POINTER;
    }
    let Some(ctx) = KernelContext::current() else {
        if crate::trace::hle_trace_stderr_enabled() {
            let riid_str = unsafe { format_riid(riid) };
            crate::trace::record_hle_call(format!(
                "{fn_name}(riid={riid_str}, ppv={:#x}) -> {E_FAIL:#x}",
                ppv as usize
            ));
        }
        return E_FAIL;
    };
    let flavor = if riid.is_null() {
        default_flavor
    } else {
        // SAFETY: `riid` is non-null and points to a 16-byte COM GUID.
        let iid = unsafe { *(riid as *const [u8; 16]) };
        if matches!(
            iid,
            IID_IDSTORAGE_FACTORY_X | IID_IDSTORAGE_FACTORY_X1 | IID_IDSTORAGE_FACTORY_X2
        ) {
            FactoryFlavor::Xbox
        } else if iid == IID_IDSTORAGE_FACTORY {
            FactoryFlavor::Windows
        } else {
            default_flavor
        }
    };
    let lp_vtbl = match flavor {
        FactoryFlavor::Windows => {
            dstorage_factory_vtbl() as *const IDStorageFactoryVtbl as *const c_void
        }
        FactoryFlavor::Xbox => {
            dstorage_factory_x2_vtbl() as *const IDStorageFactoryX2Vtbl as *const c_void
        }
    };
    let factory = Box::new(DStorageFactoryObject {
        lp_vtbl,
        refcount: AtomicU32::new(1),
        flavor,
        vfs: Arc::clone(ctx.vfs()),
    });
    // SAFETY: `ppv` is non-null and writable.
    let ptr = Box::into_raw(factory) as *mut c_void;
    unsafe {
        *ppv = ptr;
    }
    if crate::trace::hle_trace_stderr_enabled() {
        let riid_str = unsafe { format_riid(riid) };
        crate::trace::record_hle_call(format!(
            "{fn_name}(riid={riid_str}, ppv={:#x}) -> S_OK ({:#x})",
            ppv as usize, ptr as usize
        ));
    }
    S_OK
}

nyxia_guest_fn! {
/// `dstorage.dll!DStorageGetFactory(riid, ppv) -> HRESULT`.
///
/// # Safety
///
/// `ppv` must be a valid writable pointer to receive the `IDStorageFactory*` interface.
pub unsafe extern "win64" fn win64_dstorage_get_factory(
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    unsafe { dstorage_get_factory_impl("DStorageGetFactory", FactoryFlavor::Windows, riid, ppv) }
}
}

nyxia_guest_fn! {
/// `xcrdapi.dll!DStorageGetFactory(riid, ppv) -> HRESULT`.
///
/// # Safety
///
/// `ppv` must be a valid writable pointer to receive the `IDStorageFactoryX*` interface.
pub unsafe extern "win64" fn win64_xcrdapi_dstorage_get_factory(
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    unsafe {
        dstorage_get_factory_impl("xcrdapi!DStorageGetFactory", FactoryFlavor::Xbox, riid, ppv)
    }
}
}

/// Register `dstorage.dll` exports.
pub fn register_dstorage_exports(registry: &mut ExportRegistry) {
    let m = "dstorage";
    registry.register_fn(
        m,
        "DStorageGetFactory",
        win64_dstorage_get_factory as *const () as usize,
    );
    registry.register_fn(
        m,
        "DStorageSetConfiguration",
        win64_dstorage_set_configuration as *const () as usize,
    );
    registry.register_fn(
        m,
        "DStorageSetConfiguration1",
        win64_dstorage_set_configuration as *const () as usize,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_mem_req(
        opts: DStorageRequestOptionsXbox,
        dst_ptr: *mut c_void,
        dst_size: u32,
        src_ptr: *const c_void,
        src_size: u32,
    ) -> QueuedRequestXbox {
        QueuedRequestXbox {
            req: DStorageRequestXbox {
                options: opts,
                destination: DStorageRequestDestinationXbox {
                    destination: dst_ptr,
                },
                destination_size: dst_size,
                source: DStorageRequestSourceXbox { source: src_ptr },
                source_size: src_size,
                intermediate_size: 0,
                cancellation_tag: 0,
                name: std::ptr::null(),
            },
            dst_pages: None,
            dst_page_offset: 0,
            src_pages: None,
            src_page_offset: 0,
            enqueue_error: None,
            bcpack_tables: None,
        }
    }

    #[test]
    fn execute_request_xbox_classifies_failures_and_preserves_hresults() {
        let src = [0x11u8; 64];
        let mut dst = [0u8; 64];
        let mut scratch = DStorageScratch::default();

        // Combined BCPack + swizzle fails closed with E_INVALIDARG.
        let mut bcpack_swizzle = dummy_mem_req(
            DStorageRequestOptionsXbox::new(1, false, 3, 2, false, false),
            dst.as_mut_ptr() as *mut c_void,
            dst.len() as u32,
            src.as_ptr() as *const c_void,
            src.len() as u32,
        );
        assert_eq!(
            execute_request_xbox(&mut bcpack_swizzle, &mut scratch),
            DStorageRequestResult::err(E_INVALIDARG, "bcpack_combined_unsupported", 3)
        );

        // Missing BCPack runtime tables fail closed with E_NOTIMPL.
        let mut bcpack_missing = dummy_mem_req(
            DStorageRequestOptionsXbox::new(1, false, 3, 0, false, false),
            dst.as_mut_ptr() as *mut c_void,
            dst.len() as u32,
            src.as_ptr() as *const c_void,
            src.len() as u32,
        );
        assert_eq!(
            execute_request_xbox(&mut bcpack_missing, &mut scratch),
            DStorageRequestResult::err(E_NOTIMPL, "bcpack_missing_tables", 3)
        );

        // Swizzle unsupported.
        let mut swizzle = dummy_mem_req(
            DStorageRequestOptionsXbox::new(1, false, 0, 7, false, false),
            dst.as_mut_ptr() as *mut c_void,
            dst.len() as u32,
            src.as_ptr() as *const c_void,
            src.len() as u32,
        );
        assert_eq!(
            execute_request_xbox(&mut swizzle, &mut scratch),
            DStorageRequestResult::err(E_NOTIMPL, "swizzle_unsupported", 7)
        );

        // Enqueue snapshot validation tags.
        assert_eq!(
            snapshot_page_array(std::ptr::null(), 0, 64).unwrap_err(),
            DStorageRequestResult::err(E_POINTER, "enqueue_null_page_array", 0)
        );
        assert_eq!(
            snapshot_page_array(
                std::ptr::dangling::<usize>(),
                0,
                MAX_DSTORAGE_REQUEST_BYTES + 1
            )
            .unwrap_err(),
            DStorageRequestResult::err(
                E_INVALIDARG,
                "enqueue_size_too_large",
                (MAX_DSTORAGE_REQUEST_BYTES + 1) as u64,
            )
        );
        assert_eq!(
            map_physical_io_error(PhysicalPageIoError::InvalidPfn(0xDEAD_BEE0), true),
            DStorageRequestResult::err(E_INVALIDARG, "dst_invalid_pfn", 0xDEAD_BEE0)
        );
        assert_eq!(
            map_physical_io_error(PhysicalPageIoError::InvalidPfn(0xCAFE_BAB0), false),
            DStorageRequestResult::err(E_INVALIDARG, "src_invalid_pfn", 0xCAFE_BAB0)
        );
        assert_eq!(
            map_physical_io_error(PhysicalPageIoError::OutOfBounds, true),
            DStorageRequestResult::err(E_INVALIDARG, "dst_out_of_bounds", 0)
        );
        assert_eq!(
            map_physical_io_error(PhysicalPageIoError::OutOfBounds, false),
            DStorageRequestResult::err(E_INVALIDARG, "src_out_of_bounds", 0)
        );
        assert_eq!(
            map_physical_io_error(PhysicalPageIoError::AllocationFailed, true),
            DStorageRequestResult::err(E_FAIL, "dst_alloc_failed", 0)
        );
        assert_eq!(
            map_physical_io_error(PhysicalPageIoError::AllocationFailed, false),
            DStorageRequestResult::err(E_FAIL, "src_alloc_failed", 0)
        );

        // Size & pointer checks.
        let mut too_large = dummy_mem_req(
            DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
            dst.as_mut_ptr() as *mut c_void,
            (MAX_DSTORAGE_REQUEST_BYTES + 1) as u32,
            src.as_ptr() as *const c_void,
            16,
        );
        assert_eq!(
            execute_request_xbox(&mut too_large, &mut scratch),
            DStorageRequestResult::err(
                E_INVALIDARG,
                "size_too_large",
                (MAX_DSTORAGE_REQUEST_BYTES + 1) as u64,
            )
        );

        let mut zero_dst = dummy_mem_req(
            DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
            dst.as_mut_ptr() as *mut c_void,
            0,
            src.as_ptr() as *const c_void,
            12,
        );
        assert_eq!(
            execute_request_xbox(&mut zero_dst, &mut scratch),
            DStorageRequestResult::err(E_INVALIDARG, "zero_dst_nonzero_src", 12)
        );

        let mut src_gt_dst = dummy_mem_req(
            DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
            dst.as_mut_ptr() as *mut c_void,
            8,
            src.as_ptr() as *const c_void,
            16,
        );
        assert_eq!(
            execute_request_xbox(&mut src_gt_dst, &mut scratch),
            DStorageRequestResult::err(E_INVALIDARG, "src_gt_dst", 16)
        );

        let mut null_dst = dummy_mem_req(
            DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
            std::ptr::null_mut(),
            16,
            src.as_ptr() as *const c_void,
            16,
        );
        assert_eq!(
            execute_request_xbox(&mut null_dst, &mut scratch),
            DStorageRequestResult::err(E_POINTER, "null_dst_ptr", 0)
        );

        let mut null_src = dummy_mem_req(
            DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
            dst.as_mut_ptr() as *mut c_void,
            16,
            std::ptr::null(),
            16,
        );
        assert_eq!(
            execute_request_xbox(&mut null_src, &mut scratch),
            DStorageRequestResult::err(E_POINTER, "null_src_ptr", 16)
        );

        // Corrupt zlib stream.
        let mut bad_zlib = dummy_mem_req(
            DStorageRequestOptionsXbox::new(1, true, 0, 0, false, false),
            dst.as_mut_ptr() as *mut c_void,
            dst.len() as u32,
            src.as_ptr() as *const c_void,
            16,
        );
        assert_eq!(
            execute_request_xbox(&mut bad_zlib, &mut scratch),
            DStorageRequestResult::err(E_FAIL, "zlib_decompress_failed", 16)
        );

        // Physical destination invalid PFN (reports exact bad PFN) and out-of-bounds.
        let mut bad_dst_pfn = QueuedRequestXbox {
            req: DStorageRequestXbox {
                options: DStorageRequestOptionsXbox::new(1, false, 0, 0, true, false),
                destination: DStorageRequestDestinationXbox {
                    pages: DStorageRequestDestinationPagesXbox {
                        destination_page_array: std::ptr::null(),
                        destination_page_offset: 0,
                    },
                },
                destination_size: 64,
                source: DStorageRequestSourceXbox {
                    source: src.as_ptr() as *const c_void,
                },
                source_size: 64,
                intermediate_size: 0,
                cancellation_tag: 0,
                name: std::ptr::null(),
            },
            dst_pages: Some(vec![0xBAD0_0010]),
            dst_page_offset: 0,
            src_pages: None,
            src_page_offset: 0,
            enqueue_error: None,
            bcpack_tables: None,
        };
        assert_eq!(
            execute_request_xbox(&mut bad_dst_pfn, &mut scratch),
            DStorageRequestResult::err(E_INVALIDARG, "dst_invalid_pfn", 0xBAD0_0010)
        );

        let mut dst_oob = QueuedRequestXbox {
            dst_pages: Some(Vec::new()),
            ..bad_dst_pfn
        };
        assert_eq!(
            execute_request_xbox(&mut dst_oob, &mut scratch),
            DStorageRequestResult::err(E_INVALIDARG, "dst_out_of_bounds", 0)
        );

        // Closed file source.
        let temp_dir =
            std::env::temp_dir().join(format!("nyxia-hle-dstorage-unit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&temp_dir);
        std::fs::create_dir_all(&temp_dir).unwrap();
        let file_path = temp_dir.join("f.bin");
        std::fs::write(&file_path, b"0123456789abcdef").unwrap();
        let vfs: Arc<dyn TitleVfs> = Arc::new(nyxia_vfs::LooseDirVfs::open(&temp_dir).unwrap());
        let handle = vfs.open("f.bin").unwrap();
        let file_obj = DStorageFileObject {
            lp_vtbl: dstorage_file_vtbl(),
            refcount: AtomicU32::new(1),
            vfs,
            handle,
            file_size: 16,
            closed: AtomicBool::new(true),
        };
        let mut closed_req = QueuedRequestXbox {
            req: DStorageRequestXbox {
                options: DStorageRequestOptionsXbox::new(0, false, 0, 0, false, false),
                destination: DStorageRequestDestinationXbox {
                    destination: dst.as_mut_ptr() as *mut c_void,
                },
                destination_size: 16,
                source: DStorageRequestSourceXbox {
                    file: DStorageRequestSourceFileXbox {
                        file: (&file_obj as *const DStorageFileObject) as *mut c_void,
                        file_offset: 0,
                    },
                },
                source_size: 16,
                intermediate_size: 0,
                cancellation_tag: 0,
                name: std::ptr::null(),
            },
            dst_pages: None,
            dst_page_offset: 0,
            src_pages: None,
            src_page_offset: 0,
            enqueue_error: None,
            bcpack_tables: None,
        };
        assert_eq!(
            execute_request_xbox(&mut closed_req, &mut scratch),
            DStorageRequestResult::err(E_INVALIDARG, "src_file_closed", 0)
        );
        file_obj.closed.store(false, Ordering::Release);
        let mut eof_req = QueuedRequestXbox {
            req: DStorageRequestXbox {
                source: DStorageRequestSourceXbox {
                    file: DStorageRequestSourceFileXbox {
                        file: (&file_obj as *const DStorageFileObject) as *mut c_void,
                        file_offset: 12,
                    },
                },
                ..closed_req.req
            },
            ..closed_req
        };
        assert_eq!(
            execute_request_xbox(&mut eof_req, &mut scratch),
            DStorageRequestResult::err(E_HANDLE_EOF, "src_eof", 16)
        );
        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn status_get_hresult_traces_failures_only_and_respects_cap() {
        struct TraceRestore(bool);
        impl Drop for TraceRestore {
            fn drop(&mut self) {
                crate::trace::clear_hle_trace();
                crate::trace::set_hle_trace_stderr(self.0);
            }
        }

        let _lock = crate::trace::lock_trace_for_test();
        let _restore = TraceRestore(crate::trace::hle_trace_stderr_enabled());
        crate::trace::clear_hle_trace();

        let arr = Box::new(DStorageStatusArrayObject {
            lp_vtbl: dstorage_status_array_vtbl(),
            refcount: AtomicU32::new(1),
            entries: Mutex::new(vec![
                StatusEntry {
                    complete: true,
                    hresult: S_OK,
                },
                StatusEntry {
                    complete: true,
                    hresult: E_NOTIMPL,
                },
            ]),
        });
        let raw = Box::into_raw(arr) as *mut c_void;
        let expected_this = format!("this={:#x}", raw as usize);
        let matching_entries = || -> Vec<String> {
            crate::trace::recent_hle_calls(crate::trace::HLE_TRACE_CAPACITY)
                .into_iter()
                .filter(|entry| {
                    entry.contains("IDStorageStatusArray::GetHResult")
                        && entry.contains(&expected_this)
                })
                .collect()
        };

        // Tracing disabled: failing GetHResult stays silent and consumes no budget.
        crate::trace::set_hle_trace_stderr(false);
        // SAFETY: `raw` is a live `DStorageStatusArrayObject`.
        assert_eq!(unsafe { status_get_hresult(raw, 1) }, E_NOTIMPL);
        assert!(matching_entries().is_empty());

        // Tracing enabled: S_OK is silent; failing entries log (this, index, hr).
        crate::trace::set_hle_trace_stderr(true);
        // SAFETY: `raw` is a live `DStorageStatusArrayObject`.
        assert_eq!(unsafe { status_get_hresult(raw, 0) }, S_OK);
        assert!(matching_entries().is_empty());

        // SAFETY: `raw` is a live `DStorageStatusArrayObject`.
        assert_eq!(unsafe { status_get_hresult(raw, 1) }, E_NOTIMPL);
        // Out-of-range index returns E_INVALIDARG (< 0) and is traced.
        assert_eq!(unsafe { status_get_hresult(raw, 9) }, E_INVALIDARG);

        let entries = matching_entries();
        assert_eq!(entries.len(), 2);
        assert!(
            entries[0].contains(&expected_this)
                && entries[0].contains("index=1")
                && entries[0].contains(&format!("{E_NOTIMPL:#x}")),
            "unexpected trace line: {:?}",
            entries[0]
        );
        assert!(
            entries[1].contains(&expected_this)
                && entries[1].contains("index=9")
                && entries[1].contains(&format!("{E_INVALIDARG:#x}")),
            "unexpected trace line: {:?}",
            entries[1]
        );

        // Cap enforcement at HLE_DSTORAGE_STATUS_ERROR_TRACE_LIMIT.
        crate::trace::clear_hle_trace();
        for _ in 0..(crate::trace::HLE_DSTORAGE_STATUS_ERROR_TRACE_LIMIT + 5) {
            // SAFETY: `raw` is a live `DStorageStatusArrayObject`.
            assert_eq!(unsafe { status_get_hresult(raw, 1) }, E_NOTIMPL);
        }
        let capped = matching_entries();
        assert_eq!(
            capped.len(),
            crate::trace::HLE_DSTORAGE_STATUS_ERROR_TRACE_LIMIT
        );

        // SAFETY: `raw` was created via `Box::into_raw` with refcount 1.
        assert_eq!(unsafe { status_release(raw) }, 0);
    }

    fn lock_and_reset_telemetry_for_test() -> std::sync::MutexGuard<'static, ()> {
        // Hold the shared trace test lock so queue HLE traces emitted by these tests never
        // interleave with tests asserting exact global HLE trace ring contents, and so global
        // DirectStorage telemetry deltas are serialized cleanly across parallel tests.
        let guard = crate::trace::lock_trace_for_test();
        TELEMETRY_STATUS_ENQUEUED.store(0, Ordering::Relaxed);
        TELEMETRY_STATUS_COMPLETED_OK.store(0, Ordering::Relaxed);
        TELEMETRY_STATUS_COMPLETED_ERR.store(0, Ordering::Relaxed);
        TELEMETRY_EVENT_ENQUEUED.store(0, Ordering::Relaxed);
        TELEMETRY_EVENT_SIGNALED.store(0, Ordering::Relaxed);
        TELEMETRY_EVENT_FAILED.store(0, Ordering::Relaxed);
        TELEMETRY_SIGNAL_ENQUEUED.store(0, Ordering::Relaxed);
        TELEMETRY_SIGNAL_SIGNALED.store(0, Ordering::Relaxed);
        TELEMETRY_SIGNAL_FAILED.store(0, Ordering::Relaxed);
        for mode in 0..DSTORAGE_BCPACK_MODE_COUNT {
            TELEMETRY_BCPACK_REQUESTS[mode].store(0, Ordering::Relaxed);
            TELEMETRY_BCPACK_DST_BYTES[mode].store(0, Ordering::Relaxed);
            TELEMETRY_BCPACK_DST_PHYS_REQUESTS[mode].store(0, Ordering::Relaxed);
            TELEMETRY_BCPACK_COMPLETED[mode].store(0, Ordering::Relaxed);
            TELEMETRY_BCPACK_FAILED[mode].store(0, Ordering::Relaxed);
            TELEMETRY_BCPACK_MISSING_TABLES[mode].store(0, Ordering::Relaxed);
        }
        set_bcpack_tables(None);
        TELEMETRY_BCPACK_DST_SATURATED.store(false, Ordering::Relaxed);
        if let Some(tracker) = TELEMETRY_BCPACK_DISTINCT_DST.get() {
            tracker.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
        guard
    }

    /// Mock Win64 COM `ID3D12Fence` vtable covering slots `0..=10` (`Signal` at `+0x50`).
    #[repr(C)]
    struct MockFenceVtbl {
        query_interface: nyxia_guest_fn_ptr!(
            unsafe extern "win64" fn(*mut c_void, *const u8, *mut *mut c_void) -> i32
        ),
        add_ref: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
        release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
        reserved_slots: [usize; 7],
        signal: Option<nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void, u64) -> i32)>,
    }

    #[cfg(target_pointer_width = "64")]
    const _: () = {
        assert!(std::mem::size_of::<MockFenceVtbl>() == 11 * 8);
        assert!(std::mem::offset_of!(MockFenceVtbl, add_ref) == 0x08);
        assert!(std::mem::offset_of!(MockFenceVtbl, release) == 0x10);
        assert!(std::mem::offset_of!(MockFenceVtbl, signal) == 0x50);
    };

    type SignalObserver = Box<dyn Fn(u64) + Send + Sync>;

    struct MockFenceLog {
        add_ref_calls: AtomicU32,
        release_calls: AtomicU32,
        dropped: AtomicBool,
        signals: Mutex<Vec<u64>>,
    }

    impl MockFenceLog {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                add_ref_calls: AtomicU32::new(0),
                release_calls: AtomicU32::new(0),
                dropped: AtomicBool::new(false),
                signals: Mutex::new(Vec::new()),
            })
        }

        fn signals(&self) -> Vec<u64> {
            self.signals
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
        }
    }

    #[repr(C)]
    struct MockFenceObject {
        lp_vtbl: *const MockFenceVtbl,
        refcount: AtomicU32,
        signal_hr: i32,
        log: Arc<MockFenceLog>,
        observer: Option<SignalObserver>,
    }

    nyxia_guest_fn! {
    unsafe extern "win64" fn mock_fence_qi(
        _this: *mut c_void,
        _riid: *const u8,
        ppv: *mut *mut c_void,
    ) -> i32 {
        if !ppv.is_null() {
            // SAFETY: caller passed writable `ppv`.
            unsafe { *ppv = std::ptr::null_mut() };
        }
        E_NOINTERFACE
    }
    }

    nyxia_guest_fn! {
    unsafe extern "win64" fn mock_fence_add_ref(this: *mut c_void) -> u32 {
        if this.is_null() {
            return 0;
        }
        // SAFETY: `this` is a live `MockFenceObject`.
        let obj = unsafe { &*(this as *const MockFenceObject) };
        obj.log.add_ref_calls.fetch_add(1, Ordering::AcqRel);
        obj.refcount.fetch_add(1, Ordering::AcqRel) + 1
    }
    }

    nyxia_guest_fn! {
    unsafe extern "win64" fn mock_fence_release(this: *mut c_void) -> u32 {
        if this.is_null() {
            return 0;
        }
        // SAFETY: `this` is a live `MockFenceObject`.
        let obj = unsafe { &*(this as *const MockFenceObject) };
        obj.log.release_calls.fetch_add(1, Ordering::AcqRel);
        let prev = obj.refcount.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            obj.log.dropped.store(true, Ordering::Release);
            // SAFETY: `this` was allocated with `Box::into_raw` and refcount reached 0.
            unsafe { drop(Box::from_raw(this as *mut MockFenceObject)) };
            0
        } else {
            prev - 1
        }
    }
    }

    nyxia_guest_fn! {
    unsafe extern "win64" fn mock_fence_signal(this: *mut c_void, value: u64) -> i32 {
        if this.is_null() {
            return E_POINTER;
        }
        // SAFETY: `this` is a live `MockFenceObject`.
        let obj = unsafe { &*(this as *const MockFenceObject) };
        obj.log
            .signals
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(value);
        if let Some(ref obs) = obj.observer {
            obs(value);
        }
        obj.signal_hr
    }
    }

    static MOCK_FENCE_VTBL: MockFenceVtbl = MockFenceVtbl {
        query_interface: mock_fence_qi,
        add_ref: mock_fence_add_ref,
        release: mock_fence_release,
        reserved_slots: [0; 7],
        signal: Some(mock_fence_signal),
    };

    static MOCK_FENCE_NULL_SIGNAL_VTBL: MockFenceVtbl = MockFenceVtbl {
        query_interface: mock_fence_qi,
        add_ref: mock_fence_add_ref,
        release: mock_fence_release,
        reserved_slots: [0; 7],
        signal: None,
    };

    fn make_mock_fence(
        vtbl: *const MockFenceVtbl,
        signal_hr: i32,
        observer: Option<SignalObserver>,
    ) -> (*mut c_void, Arc<MockFenceLog>) {
        let log = MockFenceLog::new();
        let fence = Box::new(MockFenceObject {
            lp_vtbl: vtbl,
            refcount: AtomicU32::new(1),
            signal_hr,
            log: Arc::clone(&log),
            observer,
        });
        (Box::into_raw(fence) as *mut c_void, log)
    }

    fn make_test_queue(flavor: QueueFlavor) -> *mut c_void {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: `&mut ptr` is writable.
        unsafe {
            create_queue_impl(flavor, DStorageQueueDesc::default(), 0, &mut ptr);
        }
        ptr
    }

    fn make_test_status_array(capacity: usize) -> *mut c_void {
        let arr = Box::new(DStorageStatusArrayObject {
            lp_vtbl: dstorage_status_array_vtbl(),
            refcount: AtomicU32::new(1),
            entries: Mutex::new(vec![
                StatusEntry {
                    complete: false,
                    hresult: S_OK,
                };
                capacity
            ]),
        });
        Box::into_raw(arr) as *mut c_void
    }

    fn make_test_kernel_and_file(
        tag: &str,
        contents: &[u8],
    ) -> (Arc<KernelContext>, std::path::PathBuf, *mut c_void) {
        let temp_dir =
            std::env::temp_dir().join(format!("nyxia-hle-dstorage-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&temp_dir);
        std::fs::create_dir_all(&temp_dir).unwrap();
        std::fs::write(temp_dir.join("data.bin"), contents).unwrap();
        let vfs: Arc<dyn TitleVfs> = Arc::new(nyxia_vfs::LooseDirVfs::open(&temp_dir).unwrap());
        let handle = vfs.open("data.bin").unwrap();
        let file_obj = Box::new(DStorageFileObject {
            lp_vtbl: dstorage_file_vtbl(),
            refcount: AtomicU32::new(1),
            vfs: Arc::clone(&vfs),
            handle,
            file_size: contents.len() as u64,
            closed: AtomicBool::new(false),
        });
        let mem: Arc<dyn nyxia_os::HostMemory> = Arc::from(nyxia_os::default_memory());
        let clock: Arc<dyn nyxia_os::HostClock> = Arc::from(nyxia_os::default_clock());
        let ctx = KernelContext::new(vfs, mem, clock);
        (ctx, temp_dir, Box::into_raw(file_obj) as *mut c_void)
    }

    #[test]
    fn enqueue_signal_executes_in_order_on_windows_and_xbox_queues() {
        let _tlock = lock_and_reset_telemetry_for_test();
        let file_bytes = b"DSTORAGE_SIGNAL!";
        let mem_bytes = b"SECOND_TRANSFER!";
        let (ctx, temp_dir, file_ptr) = make_test_kernel_and_file("order", file_bytes);
        let _kguard = KernelContext::enter(&ctx);

        for flavor in [QueueFlavor::Windows, QueueFlavor::Xbox] {
            let queue_ptr = make_test_queue(flavor);
            let status_ptr = make_test_status_array(2);
            let event_h = ctx.create_event(true, false);

            let mut dst1 = [0u8; 16];
            let mut dst2 = [0u8; 16];
            let dst1_addr = dst1.as_ptr() as usize;
            let dst2_addr = dst2.as_ptr() as usize;
            let status_addr = status_ptr as usize;
            let ctx_obs = Arc::clone(&ctx);
            let order_log = Arc::new(Mutex::new(Vec::<&'static str>::new()));
            let order_obs = Arc::clone(&order_log);

            let (fence_ptr, fence_log) = make_mock_fence(
                &MOCK_FENCE_VTBL,
                S_OK,
                Some(Box::new(move |val| {
                    // SAFETY: `dst1_addr` and `dst2_addr` point to live 16-byte buffers on this stack.
                    let b1 = unsafe { std::slice::from_raw_parts(dst1_addr as *const u8, 16) };
                    let b2 = unsafe { std::slice::from_raw_parts(dst2_addr as *const u8, 16) };
                    // SAFETY: `status_addr` is a live `DStorageStatusArrayObject`.
                    let st0 = unsafe { status_is_complete(status_addr as *mut c_void, 0) };
                    let st1 = unsafe { status_is_complete(status_addr as *mut c_void, 1) };
                    let ev_signaled = ctx_obs.wait_for_single_object(event_h, 0) == 0;
                    let mut log = order_obs.lock().unwrap_or_else(|e| e.into_inner());
                    match val {
                        10 => {
                            assert_eq!(
                                b1, file_bytes,
                                "first read must complete before signal(10)"
                            );
                            assert_eq!(
                                b2, &[0u8; 16],
                                "second read must not run before signal(10)"
                            );
                            assert!(st0, "status[0] must complete before signal(10)");
                            assert!(!st1, "status[1] must not complete before signal(10)");
                            assert!(!ev_signaled, "event must not be signaled before signal(10)");
                            log.push("sig10_ok");
                        }
                        20 => {
                            assert_eq!(
                                b2, mem_bytes,
                                "second read must complete before signal(20)"
                            );
                            assert!(ev_signaled, "event must be signaled before signal(20)");
                            assert!(!st1, "status[1] must not complete before signal(20)");
                            log.push("sig20_ok");
                        }
                        other => panic!("unexpected fence signal value {other}"),
                    }
                })),
            );

            // SAFETY: all pointers are live test objects.
            unsafe {
                match flavor {
                    QueueFlavor::Windows => {
                        let req1 = DStorageRequest {
                            options: DStorageRequestOptions::new(
                                DSTORAGE_REQUEST_SOURCE_FILE,
                                DSTORAGE_REQUEST_DESTINATION_MEMORY,
                                0,
                            ),
                            source: DStorageSource {
                                file: DStorageSourceFile {
                                    source: file_ptr,
                                    offset: 0,
                                    size: file_bytes.len() as u32,
                                },
                            },
                            destination: DStorageDestination {
                                memory: DStorageDestinationMemory {
                                    buffer: dst1.as_mut_ptr() as *mut c_void,
                                    size: dst1.len() as u32,
                                },
                            },
                            uncompressed_size: file_bytes.len() as u32,
                            cancellation_tag: 1,
                            name: std::ptr::null(),
                        };
                        let req2 = DStorageRequest {
                            options: DStorageRequestOptions::new(
                                DSTORAGE_REQUEST_SOURCE_MEMORY,
                                DSTORAGE_REQUEST_DESTINATION_MEMORY,
                                0,
                            ),
                            source: DStorageSource {
                                memory: DStorageSourceMemory {
                                    source: mem_bytes.as_ptr() as *const c_void,
                                    size: mem_bytes.len() as u32,
                                },
                            },
                            destination: DStorageDestination {
                                memory: DStorageDestinationMemory {
                                    buffer: dst2.as_mut_ptr() as *mut c_void,
                                    size: dst2.len() as u32,
                                },
                            },
                            uncompressed_size: mem_bytes.len() as u32,
                            cancellation_tag: 2,
                            name: std::ptr::null(),
                        };
                        let vtbl = &*(*(queue_ptr as *const *const IDStorageQueueVtbl));
                        (vtbl.enqueue_request)(queue_ptr, &req1);
                        (vtbl.enqueue_status)(queue_ptr, status_ptr, 0);
                        (vtbl.enqueue_signal)(queue_ptr, fence_ptr, 10);
                        (vtbl.enqueue_set_event)(queue_ptr, event_h as usize as *mut c_void);
                        (vtbl.enqueue_request)(queue_ptr, &req2);
                        (vtbl.enqueue_signal)(queue_ptr, fence_ptr, 20);
                        (vtbl.enqueue_status)(queue_ptr, status_ptr, 1);
                    }
                    QueueFlavor::Xbox | QueueFlavor::Xbox1 => {
                        let req1 = DStorageRequestXbox {
                            options: DStorageRequestOptionsXbox::new(0, false, 0, 0, false, false),
                            destination: DStorageRequestDestinationXbox {
                                destination: dst1.as_mut_ptr() as *mut c_void,
                            },
                            destination_size: dst1.len() as u32,
                            source: DStorageRequestSourceXbox {
                                file: DStorageRequestSourceFileXbox {
                                    file: file_ptr,
                                    file_offset: 0,
                                },
                            },
                            source_size: file_bytes.len() as u32,
                            intermediate_size: 0,
                            cancellation_tag: 1,
                            name: std::ptr::null(),
                        };
                        let req2 = DStorageRequestXbox {
                            options: DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
                            destination: DStorageRequestDestinationXbox {
                                destination: dst2.as_mut_ptr() as *mut c_void,
                            },
                            destination_size: dst2.len() as u32,
                            source: DStorageRequestSourceXbox {
                                source: mem_bytes.as_ptr() as *const c_void,
                            },
                            source_size: mem_bytes.len() as u32,
                            intermediate_size: 0,
                            cancellation_tag: 2,
                            name: std::ptr::null(),
                        };
                        let vtbl = &*(*(queue_ptr as *const *const IDStorageQueueX2Vtbl));
                        (vtbl.enqueue_request)(queue_ptr, &req1);
                        (vtbl.enqueue_status)(queue_ptr, status_ptr, 0);
                        (vtbl.enqueue_signal)(queue_ptr, fence_ptr, 10);
                        (vtbl.enqueue_set_event)(queue_ptr, event_h as usize as *mut c_void);
                        (vtbl.enqueue_request)(queue_ptr, &req2);
                        (vtbl.enqueue_signal)(queue_ptr, fence_ptr, 20);
                        (vtbl.enqueue_status)(queue_ptr, status_ptr, 1);
                    }
                }

                // Both enqueued signals incremented AddRef and have not fired yet.
                assert_eq!(fence_log.add_ref_calls.load(Ordering::Acquire), 2);
                assert_eq!(fence_log.release_calls.load(Ordering::Acquire), 0);
                assert!(fence_log.signals().is_empty());

                match flavor {
                    QueueFlavor::Windows => {
                        let vtbl = &*(*(queue_ptr as *const *const IDStorageQueueVtbl));
                        (vtbl.submit)(queue_ptr);
                    }
                    QueueFlavor::Xbox | QueueFlavor::Xbox1 => {
                        let vtbl = &*(*(queue_ptr as *const *const IDStorageQueueX2Vtbl));
                        (vtbl.submit)(queue_ptr);
                    }
                }

                assert!(status_is_complete(status_ptr, 0));
                assert!(status_is_complete(status_ptr, 1));
                assert_eq!(status_get_hresult(status_ptr, 0), S_OK);
                assert_eq!(status_get_hresult(status_ptr, 1), S_OK);
                assert_eq!(fence_log.signals(), vec![10, 20]);
                assert_eq!(
                    *order_log.lock().unwrap_or_else(|e| e.into_inner()),
                    vec!["sig10_ok", "sig20_ok"]
                );
                assert_eq!(fence_log.add_ref_calls.load(Ordering::Acquire), 2);
                assert_eq!(fence_log.release_calls.load(Ordering::Acquire), 2);
                assert!(!fence_log.dropped.load(Ordering::Acquire));

                // Release queue, status array, and caller's own fence ref.
                assert_eq!(queue_release(queue_ptr), 0);
                assert_eq!(status_release(status_ptr), 0);
                assert_eq!(mock_fence_release(fence_ptr), 0);
                assert!(fence_log.dropped.load(Ordering::Acquire));
            }
            let _ = ctx.close_handle(event_h);
        }

        // SAFETY: `file_ptr` has refcount 1.
        assert_eq!(unsafe { file_release(file_ptr) }, 0);
        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn enqueue_signal_balances_refs_across_close_drop_early_release_and_cancel() {
        let _tlock = lock_and_reset_telemetry_for_test();

        // 1. Close drains pending signals and releases COM refs without signaling.
        {
            let queue_ptr = make_test_queue(QueueFlavor::Xbox);
            let (fence_ptr, log) = make_mock_fence(&MOCK_FENCE_VTBL, S_OK, None);
            // SAFETY: live test objects.
            unsafe {
                queue_enqueue_signal(queue_ptr, fence_ptr, 100);
                queue_enqueue_signal(queue_ptr, fence_ptr, 200);
                assert_eq!(log.add_ref_calls.load(Ordering::Acquire), 2);
                assert_eq!(log.release_calls.load(Ordering::Acquire), 0);

                queue_close(queue_ptr);
                assert!(log.signals().is_empty());
                assert_eq!(log.release_calls.load(Ordering::Acquire), 2);
                assert!(!log.dropped.load(Ordering::Acquire));

                assert_eq!(queue_release(queue_ptr), 0);
                assert_eq!(log.release_calls.load(Ordering::Acquire), 2);
                assert_eq!(mock_fence_release(fence_ptr), 0);
                assert!(log.dropped.load(Ordering::Acquire));
            }
        }

        // 2. Final Release/drop of an unsubmitted, unclosed queue releases held fence refs.
        {
            let queue_ptr = make_test_queue(QueueFlavor::Windows);
            let (fence_ptr, log) = make_mock_fence(&MOCK_FENCE_VTBL, S_OK, None);
            // SAFETY: live test objects.
            unsafe {
                queue_enqueue_signal(queue_ptr, fence_ptr, 300);
                assert_eq!(log.add_ref_calls.load(Ordering::Acquire), 1);
                assert_eq!(log.release_calls.load(Ordering::Acquire), 0);

                assert_eq!(queue_release(queue_ptr), 0);
                assert!(log.signals().is_empty());
                assert_eq!(log.release_calls.load(Ordering::Acquire), 1);
                assert!(!log.dropped.load(Ordering::Acquire));

                assert_eq!(mock_fence_release(fence_ptr), 0);
                assert!(log.dropped.load(Ordering::Acquire));
            }
        }

        // 3. Caller releases its own fence ref before Submit: queue's ref keeps fence alive
        //    through Signal and frees it cleanly on the post-Signal Release.
        {
            let queue_ptr = make_test_queue(QueueFlavor::Xbox);
            let (fence_ptr, log) = make_mock_fence(&MOCK_FENCE_VTBL, S_OK, None);
            // SAFETY: live test objects.
            unsafe {
                queue_enqueue_signal(queue_ptr, fence_ptr, 42);
                assert_eq!(log.add_ref_calls.load(Ordering::Acquire), 1);
                // Caller drops its own reference: refcount 2 -> 1 (still alive).
                assert_eq!(mock_fence_release(fence_ptr), 1);
                assert!(!log.dropped.load(Ordering::Acquire));

                queue_submit(queue_ptr);
                assert_eq!(log.signals(), vec![42]);
                assert_eq!(log.release_calls.load(Ordering::Acquire), 2);
                assert!(log.dropped.load(Ordering::Acquire));

                assert_eq!(queue_release(queue_ptr), 0);
            }
        }

        // 4. CancelRequestsWithTag cancels matching requests while retaining Signal ops.
        {
            let queue_ptr = make_test_queue(QueueFlavor::Xbox);
            let (fence_ptr, log) = make_mock_fence(&MOCK_FENCE_VTBL, S_OK, None);
            let src = [0xAAu8; 8];
            let mut dst = [0u8; 8];
            let req = DStorageRequestXbox {
                options: DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
                destination: DStorageRequestDestinationXbox {
                    destination: dst.as_mut_ptr() as *mut c_void,
                },
                destination_size: 8,
                source: DStorageRequestSourceXbox {
                    source: src.as_ptr() as *const c_void,
                },
                source_size: 8,
                intermediate_size: 0,
                cancellation_tag: 0xABCD,
                name: std::ptr::null(),
            };
            // SAFETY: live test objects.
            unsafe {
                queue_enqueue_request_xbox(queue_ptr, &req);
                queue_enqueue_signal(queue_ptr, fence_ptr, 77);
                queue_cancel_requests_with_tag(queue_ptr, 0xFFFF, 0xABCD);
                queue_submit(queue_ptr);

                assert_eq!(dst, [0u8; 8], "cancelled request must not execute");
                assert_eq!(
                    log.signals(),
                    vec![77],
                    "Signal must survive CancelRequestsWithTag"
                );
                assert_eq!(log.add_ref_calls.load(Ordering::Acquire), 1);
                assert_eq!(log.release_calls.load(Ordering::Acquire), 1);
                assert_eq!(queue_release(queue_ptr), 0);
                assert_eq!(mock_fence_release(fence_ptr), 0);
                assert!(log.dropped.load(Ordering::Acquire));
            }
        }
    }

    #[test]
    fn enqueue_signal_guards_null_closed_and_failure_paths() {
        let _tlock = lock_and_reset_telemetry_for_test();
        let queue_ptr = make_test_queue(QueueFlavor::Xbox);
        let (valid_fence, valid_log) = make_mock_fence(&MOCK_FENCE_VTBL, S_OK, None);

        // Null `this` and null `fence` are ignored without touching refcounts or telemetry.
        // SAFETY: intentionally exercising null pointer guards.
        unsafe {
            queue_enqueue_signal(std::ptr::null_mut(), valid_fence, 1);
            queue_enqueue_signal(queue_ptr, std::ptr::null_mut(), 2);
        }
        assert_eq!(valid_log.add_ref_calls.load(Ordering::Acquire), 0);
        let snap = dstorage_telemetry_snapshot();
        assert_eq!(snap.signal_enqueued, 0);

        // Null vtable pointer: enqueued, Submit records `signal_failed`, no crash.
        let mut null_vtbl_obj: *const MockFenceVtbl = std::ptr::null();
        let null_vtbl_ptr = (&mut null_vtbl_obj as *mut *const MockFenceVtbl) as *mut c_void;
        // Null Signal slot (slot 10 = None) with valid AddRef/Release.
        let (null_slot_fence, null_slot_log) =
            make_mock_fence(&MOCK_FENCE_NULL_SIGNAL_VTBL, S_OK, None);
        // Failing HRESULT from Signal slot 10.
        let (fail_hr_fence, fail_hr_log) = make_mock_fence(&MOCK_FENCE_VTBL, E_FAIL, None);

        // SAFETY: all test fence objects are live for the duration of the calls.
        unsafe {
            queue_enqueue_signal(queue_ptr, null_vtbl_ptr, 10);
            queue_enqueue_signal(queue_ptr, null_slot_fence, 20);
            queue_enqueue_signal(queue_ptr, fail_hr_fence, 30);
            queue_submit(queue_ptr);
        }

        assert_eq!(null_slot_log.add_ref_calls.load(Ordering::Acquire), 1);
        assert_eq!(null_slot_log.release_calls.load(Ordering::Acquire), 1);
        assert_eq!(fail_hr_log.add_ref_calls.load(Ordering::Acquire), 1);
        assert_eq!(fail_hr_log.release_calls.load(Ordering::Acquire), 1);
        assert_eq!(fail_hr_log.signals(), vec![30]);

        let snap = dstorage_telemetry_snapshot();
        assert_eq!(snap.signal_enqueued, 3);
        assert_eq!(snap.signal_signaled, 0);
        assert_eq!(snap.signal_failed, 3);

        // Closed queue ignores EnqueueSignal without AddRef or incrementing telemetry.
        // SAFETY: live test objects.
        unsafe {
            queue_close(queue_ptr);
            queue_enqueue_signal(queue_ptr, valid_fence, 99);
            assert_eq!(valid_log.add_ref_calls.load(Ordering::Acquire), 0);
            assert_eq!(dstorage_telemetry_snapshot().signal_enqueued, 3);

            assert_eq!(queue_release(queue_ptr), 0);
            assert_eq!(mock_fence_release(valid_fence), 0);
            assert_eq!(mock_fence_release(null_slot_fence), 0);
            assert_eq!(mock_fence_release(fail_hr_fence), 0);
        }
    }

    #[test]
    fn telemetry_snapshot_tracks_status_event_signal_and_bcpack_modes() {
        let _tlock = lock_and_reset_telemetry_for_test();
        let queue_ptr = make_test_queue(QueueFlavor::Xbox);
        let status_ptr = make_test_status_array(2);
        let (ok_fence, _) = make_mock_fence(&MOCK_FENCE_VTBL, S_OK, None);
        let (fail_fence, _) = make_mock_fence(&MOCK_FENCE_VTBL, E_FAIL, None);

        // 1. Event without KernelContext fails cleanly and increments `event_failed`.
        // SAFETY: live test queue.
        unsafe {
            queue_enqueue_set_event(queue_ptr, 0x1000usize as *mut c_void);
            queue_submit(queue_ptr);
        }
        let snap1 = dstorage_telemetry_snapshot();
        assert_eq!(snap1.event_enqueued, 1);
        assert_eq!(snap1.event_signaled, 0);
        assert_eq!(snap1.event_failed, 1);

        // 2. With active KernelContext: valid event succeeds, bogus event fails;
        //    status ok, status err (from BCPack E_NOTIMPL), status out-of-range err;
        //    signal ok + signal fail; BCPack modes 1, 3, 8, 15 (virtual + physical + null).
        let (ctx, temp_dir, file_ptr) = make_test_kernel_and_file("telemetry", b"01234567");
        let _kguard = KernelContext::enter(&ctx);
        let valid_ev = ctx.create_event(true, false);

        // Allocate 3 contiguous 4 KiB pages on the heap so we have 2 guaranteed distinct pages.
        let mut virt_buf = vec![0u8; 3 * 4096];
        let base_addr = virt_buf.as_mut_ptr() as usize;
        let page0_off = (4096 - (base_addr % 4096)) % 4096;
        let page0_ptr = unsafe { virt_buf.as_mut_ptr().add(page0_off) };
        let page0_same_ptr = unsafe { page0_ptr.add(64) };
        let page1_ptr = unsafe { page0_ptr.add(4096) };
        let page0_num = (page0_ptr as usize) >> 12;

        // Distinct physical PFNs, including one numerically equal to `page0_num` to prove
        // the physical-bit tag keeps physical and virtual namespaces distinct!
        let pfn_a = [0x0020_0010usize];
        let pfn_b = [page0_num];
        let src_ok = [0x55u8; 16];
        let mut dst_ok = [0u8; 16];

        let ok_req = DStorageRequestXbox {
            options: DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
            destination: DStorageRequestDestinationXbox {
                destination: dst_ok.as_mut_ptr() as *mut c_void,
            },
            destination_size: 16,
            source: DStorageRequestSourceXbox {
                source: src_ok.as_ptr() as *const c_void,
            },
            source_size: 16,
            intermediate_size: 0,
            cancellation_tag: 0,
            name: std::ptr::null(),
        };
        let bcpack_m1_p0_a = DStorageRequestXbox {
            options: DStorageRequestOptionsXbox::new(1, false, 1, 0, false, false),
            destination: DStorageRequestDestinationXbox {
                destination: page0_ptr as *mut c_void,
            },
            destination_size: 1024,
            source: DStorageRequestSourceXbox {
                source: src_ok.as_ptr() as *const c_void,
            },
            source_size: 16,
            intermediate_size: 0,
            cancellation_tag: 0,
            name: std::ptr::null(),
        };
        let bcpack_m1_p0_b = DStorageRequestXbox {
            destination: DStorageRequestDestinationXbox {
                destination: page0_same_ptr as *mut c_void,
            },
            destination_size: 2048,
            ..bcpack_m1_p0_a
        };
        let bcpack_m1_p1 = DStorageRequestXbox {
            destination: DStorageRequestDestinationXbox {
                destination: page1_ptr as *mut c_void,
            },
            destination_size: 4096,
            ..bcpack_m1_p0_a
        };
        let bcpack_m3_phys_a1 = DStorageRequestXbox {
            options: DStorageRequestOptionsXbox::new(1, false, 3, 0, true, false),
            destination: DStorageRequestDestinationXbox {
                pages: DStorageRequestDestinationPagesXbox {
                    destination_page_array: pfn_a.as_ptr(),
                    destination_page_offset: 0,
                },
            },
            destination_size: 8192,
            ..bcpack_m1_p0_a
        };
        let bcpack_m3_phys_a2 = DStorageRequestXbox {
            destination_size: 4096,
            ..bcpack_m3_phys_a1
        };
        let bcpack_m8_phys_b = DStorageRequestXbox {
            options: DStorageRequestOptionsXbox::new(1, false, 8, 0, true, false),
            destination: DStorageRequestDestinationXbox {
                pages: DStorageRequestDestinationPagesXbox {
                    destination_page_array: pfn_b.as_ptr(),
                    destination_page_offset: 0,
                },
            },
            destination_size: 512,
            ..bcpack_m1_p0_a
        };
        // Mode 15 (max 4-bit value) with null page array: tests bounds safety & null guard.
        let bcpack_m15_null_phys = DStorageRequestXbox {
            options: DStorageRequestOptionsXbox::new(1, false, 15, 0, true, false),
            destination: DStorageRequestDestinationXbox {
                pages: DStorageRequestDestinationPagesXbox {
                    destination_page_array: std::ptr::null(),
                    destination_page_offset: 0,
                },
            },
            destination_size: 256,
            ..bcpack_m1_p0_a
        };

        // SAFETY: live test objects.
        unsafe {
            // Batch 1: OK request -> status[0] (ok), valid event (ok), ok fence (ok).
            queue_enqueue_request_xbox(queue_ptr, &ok_req);
            queue_enqueue_status(queue_ptr, status_ptr, 0);
            queue_enqueue_set_event(queue_ptr, valid_ev as usize as *mut c_void);
            queue_enqueue_signal(queue_ptr, ok_fence, 1);

            // Batch 2: BCPack requests (fail E_NOTIMPL) -> status[1] (err), status[99] (oob err),
            // invalid event (fail), fail fence (fail).
            queue_enqueue_request_xbox(queue_ptr, &bcpack_m1_p0_a);
            queue_enqueue_request_xbox(queue_ptr, &bcpack_m1_p0_b);
            queue_enqueue_request_xbox(queue_ptr, &bcpack_m1_p1);
            queue_enqueue_request_xbox(queue_ptr, &bcpack_m3_phys_a1);
            queue_enqueue_request_xbox(queue_ptr, &bcpack_m3_phys_a2);
            queue_enqueue_request_xbox(queue_ptr, &bcpack_m8_phys_b);
            queue_enqueue_request_xbox(queue_ptr, &bcpack_m15_null_phys);
            queue_enqueue_status(queue_ptr, status_ptr, 1);
            queue_enqueue_status(queue_ptr, status_ptr, 99);
            queue_enqueue_set_event(queue_ptr, 0xDEADusize as *mut c_void);
            queue_enqueue_signal(queue_ptr, fail_fence, 2);

            queue_submit(queue_ptr);

            // Closed queue ignores BCPack enqueue cleanly without mutating telemetry.
            queue_close(queue_ptr);
            queue_enqueue_request_xbox(queue_ptr, &bcpack_m1_p0_a);
        }

        let snap = dstorage_telemetry_snapshot();
        assert_eq!(snap.status_enqueued, 3);
        assert_eq!(snap.status_completed_ok, 1);
        assert_eq!(snap.status_completed_err, 2);

        assert_eq!(snap.event_enqueued, 3);
        assert_eq!(snap.event_signaled, 1);
        assert_eq!(snap.event_failed, 2);

        assert_eq!(snap.signal_enqueued, 2);
        assert_eq!(snap.signal_signaled, 1);
        assert_eq!(snap.signal_failed, 1);

        // Mode 0 (non-BCPack) stays 0; modes 1, 3, 8, 15 record exact counts/bytes/phys.
        assert_eq!(snap.bcpack_requests[0], 0);
        assert_eq!(snap.bcpack_requests[1], 3);
        assert_eq!(snap.bcpack_dst_bytes[1], 1024 + 2048 + 4096);
        assert_eq!(snap.bcpack_dst_phys_requests[1], 0);

        assert_eq!(snap.bcpack_requests[3], 2);
        assert_eq!(snap.bcpack_dst_bytes[3], 8192 + 4096);
        assert_eq!(snap.bcpack_dst_phys_requests[3], 2);

        assert_eq!(snap.bcpack_requests[8], 1);
        assert_eq!(snap.bcpack_dst_bytes[8], 512);
        assert_eq!(snap.bcpack_dst_phys_requests[8], 1);

        assert_eq!(snap.bcpack_requests[15], 1);
        assert_eq!(snap.bcpack_dst_bytes[15], 256);
        assert_eq!(snap.bcpack_dst_phys_requests[15], 1);

        // Distinct destinations: virt(page0), virt(page1), phys(pfn_a), phys(pfn_b) = 4.
        // (`bcpack_m1_p0_b` shares page0; `bcpack_m3_phys_a2` shares pfn_a; `bcpack_m15_null_phys` is null.)
        assert_eq!(snap.bcpack_distinct_dst_count, 4);
        assert!(!snap.distinct_dst_saturated);

        let summary = format_dstorage_telemetry_summary(&snap);
        assert!(summary.contains("status(enq=3, ok=1, err=2)"), "{summary}");
        assert!(summary.contains("event(enq=3, ok=1, fail=2)"), "{summary}");
        assert!(summary.contains("signal(enq=2, ok=1, fail=1)"), "{summary}");
        assert!(
            summary.contains("distinct_dst=4, saturated=false"),
            "{summary}"
        );
        assert!(
            summary.contains("m1:3/7168B/phys=0/ok=0/fail=0/no_tbl=3"),
            "{summary}"
        );
        assert!(
            summary.contains("m3:2/12288B/phys=2/ok=0/fail=0/no_tbl=2"),
            "{summary}"
        );
        assert!(
            summary.contains("m8:1/512B/phys=1/ok=0/fail=1/no_tbl=0"),
            "{summary}"
        );
        assert!(
            summary.contains("m15:1/256B/phys=1/ok=0/fail=1/no_tbl=0"),
            "{summary}"
        );
        assert_eq!(snap.bcpack_missing_tables[1], 3);
        assert_eq!(snap.bcpack_missing_tables[3], 2);
        assert_eq!(snap.bcpack_failed[8], 1);
        assert_eq!(snap.bcpack_failed[15], 1);
        // Privacy check: raw virtual addresses and PFNs must never appear in the summary.
        assert!(!summary.contains(&format!("{:x}", page0_ptr as usize)));
        assert!(!summary.contains(&format!("{:x}", pfn_a[0])));
        assert!(!summary.contains(&format!("{}", pfn_a[0])));

        // Cleanup.
        let _ = ctx.close_handle(valid_ev);
        // SAFETY: live test objects with refcount 1.
        unsafe {
            assert_eq!(queue_release(queue_ptr), 0);
            assert_eq!(status_release(status_ptr), 0);
            assert_eq!(mock_fence_release(ok_fence), 0);
            assert_eq!(mock_fence_release(fail_fence), 0);
            assert_eq!(file_release(file_ptr), 0);
        }
        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    struct BcPackTablesGuard;
    impl Drop for BcPackTablesGuard {
        fn drop(&mut self) {
            set_bcpack_tables(None);
        }
    }

    struct BcPackFixtureCase {
        mode: BcPackMode,
        src: Vec<u8>,
        expected: Vec<u8>,
    }

    fn build_synthetic_bcpack_fixture() -> (BcPackTableSet, Vec<BcPackFixtureCase>) {
        use crate::bcpack::tests_modes::{
            encode_chunk_from_lanes, synthetic_bc3_dict, synthetic_bc4_dict, synthetic_bc5_dict,
            synthetic_bc7_controls, synthetic_pair_table, synthetic_quad_table, zig_u8,
        };
        use crate::bcpack::{
            BC1_HISTORY_LEN, BC1_QUADRANT_TABLE_LEN, Bc1Tables, Bc6hState, Bc6hTables, Bc7Control,
            Bc7State, Bc7Tables, BcnState, BcnTables, bc6h, bc7, bcn,
        };

        let bc1_quads: [u8; BC1_QUADRANT_TABLE_LEN] = std::array::from_fn(|i| i as u8);
        let bc1 = Bc1Tables::new([None; BC1_HISTORY_LEN], bc1_quads).unwrap();
        let mut bc1_lanes = vec![vec![0u8; 1]; 12];
        bc1_lanes[2][0] = 2; // R0 delta = +1
        bc1_lanes[8][0] = 5; // TL quadrant = 5
        let bc1_src = encode_chunk_from_lanes(BcPackMode::Bc1, &bc1_lanes);
        let bc1_exp = vec![0x00, 0x08, 0x00, 0x00, 0x05, 0x00, 0x00, 0x00];

        let bc3 = BcnTables::new(
            BcPackMode::Bc3,
            synthetic_pair_table(),
            synthetic_quad_table(),
            synthetic_bc3_dict(),
        )
        .unwrap();
        let mut bc3_lanes = vec![vec![0u8; 2]; 12];
        bc3_lanes[2][0] = zig_u8(3, 8);
        let bc3_src = encode_chunk_from_lanes(BcPackMode::Bc3, &bc3_lanes);
        let mut bc3_exp = vec![0u8; 16];
        let mut bc3_state = BcnState::default();
        bc3_state.ep[0] = 3;
        bcn::pack_bcn(BcPackMode::Bc3, &bc3_state, &mut bc3_exp).unwrap();

        let bc4 = BcnTables::new(
            BcPackMode::Bc4,
            synthetic_pair_table(),
            [None; bcn::BCN_QUAD_TABLE_LEN],
            synthetic_bc4_dict(),
        )
        .unwrap();
        let mut bc4_lanes = vec![vec![0u8; 1]; 12];
        bc4_lanes[2][0] = zig_u8(1, 8);
        bc4_lanes[3][0] = zig_u8(-1, 8);
        let bc4_src = encode_chunk_from_lanes(BcPackMode::Bc4, &bc4_lanes);
        let mut bc4_exp = [0u8; 8];
        bcn::pack_alpha(1, 255, &[0u8; 16], &mut bc4_exp);

        let bc5 = BcnTables::new(
            BcPackMode::Bc5,
            synthetic_pair_table(),
            [None; bcn::BCN_QUAD_TABLE_LEN],
            synthetic_bc5_dict(),
        )
        .unwrap();
        let mut bc5_lanes = vec![vec![0u8; 2]; 12];
        bc5_lanes[2][0] = zig_u8(2, 8);
        bc5_lanes[2][1] = zig_u8(4, 8);
        let bc5_src = encode_chunk_from_lanes(BcPackMode::Bc5, &bc5_lanes);
        let mut bc5_exp = vec![0u8; 16];
        let mut bc5_state = BcnState::default();
        bc5_state.ep[0] = 2;
        bc5_state.ep[1] = 4;
        bcn::pack_bcn(BcPackMode::Bc5, &bc5_state, &mut bc5_exp).unwrap();

        let bc6h = Bc6hTables::empty();
        let bc6h_lanes = vec![vec![0u8; 2]; 16];
        let bc6h_src = encode_chunk_from_lanes(BcPackMode::Bc6h, &bc6h_lanes);
        let bc6h_exp = bc6h::pack_bc6h(0, 0, &Bc6hState::default())
            .unwrap()
            .to_vec();

        let bc7 = Bc7Tables::new(
            synthetic_bc7_controls(),
            [None; crate::bcpack::DICTIONARY_LEN],
        )
        .unwrap();
        let bc7_lanes = vec![vec![0u8; 2]; 16];
        let bc7_src = encode_chunk_from_lanes(BcPackMode::Bc7, &bc7_lanes);
        let mut bc7_exp = [0u8; 16];
        bc7::pack_bc7(
            Bc7Control::default(),
            &Bc7State {
                subsets: 3,
                ..Bc7State::default()
            },
            &mut bc7_exp,
        )
        .unwrap();

        let set = BcPackTableSet {
            bc1: Some(bc1),
            bc3: Some(bc3),
            bc4: Some(bc4),
            bc5: Some(bc5),
            bc6h: Some(bc6h),
            bc7: Some(bc7),
        };
        let fixtures = vec![
            BcPackFixtureCase {
                mode: BcPackMode::Bc1,
                src: bc1_src,
                expected: bc1_exp,
            },
            BcPackFixtureCase {
                mode: BcPackMode::Bc3,
                src: bc3_src,
                expected: bc3_exp,
            },
            BcPackFixtureCase {
                mode: BcPackMode::Bc4,
                src: bc4_src,
                expected: bc4_exp.to_vec(),
            },
            BcPackFixtureCase {
                mode: BcPackMode::Bc5,
                src: bc5_src,
                expected: bc5_exp,
            },
            BcPackFixtureCase {
                mode: BcPackMode::Bc6h,
                src: bc6h_src,
                expected: bc6h_exp,
            },
            BcPackFixtureCase {
                mode: BcPackMode::Bc7,
                src: bc7_src,
                expected: bc7_exp.to_vec(),
            },
        ];
        (set, fixtures)
    }

    #[test]
    fn queue_xbox_bcpack_decompresses_all_modes_virtual_and_physical() {
        let _guard = lock_and_reset_telemetry_for_test();
        let _tables_guard = BcPackTablesGuard;
        let (table_set, fixtures) = build_synthetic_bcpack_fixture();
        set_bcpack_tables(Some(Arc::new(table_set)));

        let mut num_pages = 1u64;
        let mut dst_pfn = [0u64; 1];
        // SAFETY: valid writable stack pointers for one 64 KiB physical page.
        assert_eq!(
            unsafe {
                crate::gamecore::win64_xmem_allocate_physical_pages(
                    0,
                    &mut num_pages,
                    dst_pfn.as_mut_ptr(),
                )
            },
            1
        );
        let dst_pfn_usize = [dst_pfn[0] as usize];

        let queue = Box::into_raw(Box::new(DStorageQueueObject {
            lp_vtbl: dstorage_queue_x2_vtbl() as *const IDStorageQueueX2Vtbl as *const c_void,
            refcount: AtomicU32::new(1),
            flavor: QueueFlavor::Xbox,
            desc: DStorageQueueDesc {
                source_type: DSTORAGE_REQUEST_SOURCE_MEMORY,
                ..DStorageQueueDesc::default()
            },
            options: 0,
            pending: Mutex::new(Vec::new()),
            error_state: Mutex::new(QueueErrorState::default()),
            closed: AtomicBool::new(false),
        })) as *mut c_void;
        let status = Box::into_raw(Box::new(DStorageStatusArrayObject {
            lp_vtbl: dstorage_status_array_vtbl(),
            refcount: AtomicU32::new(1),
            entries: Mutex::new(vec![
                StatusEntry {
                    complete: false,
                    hresult: S_OK,
                };
                16
            ]),
        })) as *mut c_void;

        let mut slot = 0u32;
        for BcPackFixtureCase {
            mode,
            src,
            expected,
        } in &fixtures
        {
            // Virtual destination.
            let mut dst_virt = vec![0xCCu8; expected.len()];
            let req_virt = DStorageRequestXbox {
                options: DStorageRequestOptionsXbox::new(
                    1,
                    false,
                    u32::from(mode.as_raw()),
                    0,
                    false,
                    false,
                ),
                destination: DStorageRequestDestinationXbox {
                    destination: dst_virt.as_mut_ptr() as *mut c_void,
                },
                destination_size: dst_virt.len() as u32,
                source: DStorageRequestSourceXbox {
                    source: src.as_ptr() as *const c_void,
                },
                source_size: src.len() as u32,
                intermediate_size: 0,
                cancellation_tag: 0,
                name: std::ptr::null(),
            };
            // Physical destination.
            let sentinel = vec![0xCCu8; expected.len()];
            write_physical_pages(&[dst_pfn[0]], 0, &sentinel).unwrap();
            let req_phys = DStorageRequestXbox {
                options: DStorageRequestOptionsXbox::new(
                    1,
                    false,
                    u32::from(mode.as_raw()),
                    0,
                    true,
                    false,
                ),
                destination: DStorageRequestDestinationXbox {
                    pages: DStorageRequestDestinationPagesXbox {
                        destination_page_array: dst_pfn_usize.as_ptr(),
                        destination_page_offset: 0,
                    },
                },
                destination_size: expected.len() as u32,
                source: DStorageRequestSourceXbox {
                    source: src.as_ptr() as *const c_void,
                },
                source_size: src.len() as u32,
                intermediate_size: 0,
                cancellation_tag: 0,
                name: std::ptr::null(),
            };
            // SAFETY: live queue, status array, and buffers valid across submit.
            unsafe {
                queue_enqueue_request_xbox(queue, &req_virt);
                queue_enqueue_status(queue, status, slot);
                slot += 1;
                queue_enqueue_request_xbox(queue, &req_phys);
                queue_enqueue_status(queue, status, slot);
                slot += 1;
                queue_submit(queue);
                assert_eq!(status_get_hresult(status, slot - 2), S_OK, "{mode:?} virt");
                assert_eq!(status_get_hresult(status, slot - 1), S_OK, "{mode:?} phys");
            }
            assert_eq!(&dst_virt, expected, "{mode:?} virtual output mismatch");
            let mut phys_out = vec![0u8; expected.len()];
            read_physical_pages(&[dst_pfn[0]], 0, &mut phys_out).unwrap();
            assert_eq!(&phys_out, expected, "{mode:?} physical output mismatch");
        }

        // Verify enqueue-time Arc snapshot: clearing tables after enqueue must not break an
        // already-queued BC1 request.
        let BcPackFixtureCase {
            mode: bc1_mode,
            src: bc1_src,
            expected: bc1_exp,
        } = &fixtures[0];
        let mut dst_inflight = vec![0xAAu8; bc1_exp.len()];
        let req_inflight = DStorageRequestXbox {
            options: DStorageRequestOptionsXbox::new(
                1,
                false,
                u32::from(bc1_mode.as_raw()),
                0,
                false,
                false,
            ),
            destination: DStorageRequestDestinationXbox {
                destination: dst_inflight.as_mut_ptr() as *mut c_void,
            },
            destination_size: dst_inflight.len() as u32,
            source: DStorageRequestSourceXbox {
                source: bc1_src.as_ptr() as *const c_void,
            },
            source_size: bc1_src.len() as u32,
            intermediate_size: 0,
            cancellation_tag: 0,
            name: std::ptr::null(),
        };
        // SAFETY: live objects and buffers.
        unsafe {
            queue_enqueue_request_xbox(queue, &req_inflight);
            queue_enqueue_status(queue, status, slot);
            set_bcpack_tables(None);
            queue_submit(queue);
            assert_eq!(status_get_hresult(status, slot), S_OK);
        }
        assert_eq!(&dst_inflight, bc1_exp);

        let snap = dstorage_telemetry_snapshot();
        assert_eq!(snap.bcpack_completed[BcPackMode::Bc1.as_raw() as usize], 3);
        for mode in [
            BcPackMode::Bc3,
            BcPackMode::Bc4,
            BcPackMode::Bc5,
            BcPackMode::Bc6h,
            BcPackMode::Bc7,
        ] {
            let idx = mode.as_raw() as usize;
            assert_eq!(snap.bcpack_completed[idx], 2, "{mode:?}");
            assert_eq!(snap.bcpack_failed[idx], 0, "{mode:?}");
            assert_eq!(snap.bcpack_missing_tables[idx], 0, "{mode:?}");
        }

        // SAFETY: live test objects and physical page.
        unsafe {
            assert_eq!(queue_release(queue), 0);
            assert_eq!(status_release(status), 0);
            assert_eq!(
                crate::gamecore::win64_xmem_free_physical_pages(1, dst_pfn.as_ptr()),
                1
            );
        }
    }

    #[test]
    fn queue_xbox_bcpack_fail_closed_cases_leave_destination_untouched() {
        use crate::bcpack::tests_modes::encode_chunk_from_lanes;

        let _guard = lock_and_reset_telemetry_for_test();
        let _tables_guard = BcPackTablesGuard;
        let (table_set, fixtures) = build_synthetic_bcpack_fixture();
        let BcPackFixtureCase {
            src: bc1_src,
            expected: bc1_exp,
            ..
        } = &fixtures[0];

        // Partial BC1 stream that references history slot 0 (which is None in `table_set`).
        let mut hist_lanes = vec![vec![0u8; 1]; 12];
        hist_lanes[0][0] = 2; // folded dist 1 -> history[0]
        let bc1_hist_src = encode_chunk_from_lanes(BcPackMode::Bc1, &hist_lanes);

        let mut corrupt_src = bc1_src.clone();
        corrupt_src[0] ^= 0xFF;

        let queue = Box::into_raw(Box::new(DStorageQueueObject {
            lp_vtbl: dstorage_queue_x2_vtbl() as *const IDStorageQueueX2Vtbl as *const c_void,
            refcount: AtomicU32::new(1),
            flavor: QueueFlavor::Xbox,
            desc: DStorageQueueDesc {
                source_type: DSTORAGE_REQUEST_SOURCE_MEMORY,
                ..DStorageQueueDesc::default()
            },
            options: 0,
            pending: Mutex::new(Vec::new()),
            error_state: Mutex::new(QueueErrorState::default()),
            closed: AtomicBool::new(false),
        })) as *mut c_void;
        let status = Box::into_raw(Box::new(DStorageStatusArrayObject {
            lp_vtbl: dstorage_status_array_vtbl(),
            refcount: AtomicU32::new(1),
            entries: Mutex::new(vec![
                StatusEntry {
                    complete: false,
                    hresult: S_OK,
                };
                12
            ]),
        })) as *mut c_void;

        // First submit with no tables installed: BC1 missing tables.
        let mut dst_missing = vec![0xCCu8; bc1_exp.len()];
        let req_missing = DStorageRequestXbox {
            options: DStorageRequestOptionsXbox::new(1, false, 1, 0, false, false),
            destination: DStorageRequestDestinationXbox {
                destination: dst_missing.as_mut_ptr() as *mut c_void,
            },
            destination_size: dst_missing.len() as u32,
            source: DStorageRequestSourceXbox {
                source: bc1_src.as_ptr() as *const c_void,
            },
            source_size: bc1_src.len() as u32,
            intermediate_size: 0,
            cancellation_tag: 0,
            name: std::ptr::null(),
        };
        // SAFETY: live queue, status, and buffers.
        unsafe {
            queue_enqueue_request_xbox(queue, &req_missing);
            queue_enqueue_status(queue, status, 0);
            queue_submit(queue);
            assert_eq!(status_get_hresult(status, 0), E_NOTIMPL);
        }
        assert!(dst_missing.iter().all(|&b| b == 0xCC));

        // Now install tables and submit remaining fail-closed cases.
        set_bcpack_tables(Some(Arc::new(table_set)));
        let cases: Vec<(DStorageRequestOptionsXbox, &[u8], usize, i32, &str)> = vec![
            // Partial table missing referenced history slot -> E_NOTIMPL.
            (
                DStorageRequestOptionsXbox::new(1, false, 1, 0, false, false),
                &bc1_hist_src,
                8,
                E_NOTIMPL,
                "missing_history",
            ),
            // Corrupt stream -> E_FAIL.
            (
                DStorageRequestOptionsXbox::new(1, false, 1, 0, false, false),
                &corrupt_src,
                8,
                E_FAIL,
                "corrupt",
            ),
            // Wrong output size (16 instead of 8) -> E_FAIL.
            (
                DStorageRequestOptionsXbox::new(1, false, 1, 0, false, false),
                bc1_src,
                16,
                E_FAIL,
                "wrong_size",
            ),
            // Unsupported Bc2 -> E_INVALIDARG.
            (
                DStorageRequestOptionsXbox::new(1, false, 2, 0, false, false),
                bc1_src,
                16,
                E_INVALIDARG,
                "bc2",
            ),
            // Unknown mode 8 -> E_INVALIDARG.
            (
                DStorageRequestOptionsXbox::new(1, false, 8, 0, false, false),
                bc1_src,
                16,
                E_INVALIDARG,
                "unknown_mode",
            ),
            // Combined zlib + bcpack -> E_INVALIDARG.
            (
                DStorageRequestOptionsXbox::new(1, true, 1, 0, false, false),
                bc1_src,
                8,
                E_INVALIDARG,
                "zlib_bcpack",
            ),
            // Combined swizzle + bcpack -> E_INVALIDARG.
            (
                DStorageRequestOptionsXbox::new(1, false, 1, 3, false, false),
                bc1_src,
                8,
                E_INVALIDARG,
                "swizzle_bcpack",
            ),
        ];

        for (i, (opts, src, dst_len, expected_hr, label)) in cases.iter().enumerate() {
            let mut dst = vec![0xCCu8; *dst_len];
            let req = DStorageRequestXbox {
                options: *opts,
                destination: DStorageRequestDestinationXbox {
                    destination: dst.as_mut_ptr() as *mut c_void,
                },
                destination_size: *dst_len as u32,
                source: DStorageRequestSourceXbox {
                    source: src.as_ptr() as *const c_void,
                },
                source_size: src.len() as u32,
                intermediate_size: 0,
                cancellation_tag: 0,
                name: std::ptr::null(),
            };
            let slot = (i + 1) as u32;
            // SAFETY: live queue, status, and buffers.
            unsafe {
                queue_enqueue_request_xbox(queue, &req);
                queue_enqueue_status(queue, status, slot);
                queue_submit(queue);
                assert_eq!(status_get_hresult(status, slot), *expected_hr, "{label}");
            }
            assert!(
                dst.iter().all(|&b| b == 0xCC),
                "{label} mutated destination on error"
            );
        }

        let snap = dstorage_telemetry_snapshot();
        assert_eq!(snap.bcpack_completed[1], 0);
        assert_eq!(snap.bcpack_missing_tables[1], 2); // no tables + missing history
        assert_eq!(snap.bcpack_failed[1], 4); // corrupt + wrong_size + zlib + swizzle
        assert_eq!(snap.bcpack_failed[2], 1); // Bc2
        assert_eq!(snap.bcpack_failed[8], 1); // unknown mode

        // SAFETY: live test objects.
        unsafe {
            assert_eq!(queue_release(queue), 0);
            assert_eq!(status_release(status), 0);
        }
    }

    #[test]
    fn distinct_dst_tracker_respects_cap_and_saturation() {
        let mut tracker = DistinctDstTracker::with_cap(3);
        assert!(!tracker.record(10));
        assert!(!tracker.record(20));
        assert!(!tracker.record(30));
        assert_eq!(tracker.count_and_saturated(), (3, false));

        // Repeated keys at cap must not falsely mark saturated.
        assert!(!tracker.record(10));
        assert!(!tracker.record(30));
        assert_eq!(tracker.count_and_saturated(), (3, false));

        // First distinct key beyond cap saturates and is not inserted.
        assert!(tracker.record(40));
        assert_eq!(tracker.count_and_saturated(), (3, true));

        // Subsequent keys stay saturated without growing the set.
        assert!(tracker.record(50));
        assert_eq!(tracker.count_and_saturated(), (3, true));
    }

    #[test]
    fn queue_submit_parallel_segments_preserve_outputs_barriers_and_first_failure() {
        use std::io::Write;

        let _guard = lock_and_reset_telemetry_for_test();
        let _tables_guard = BcPackTablesGuard;
        let (table_set, fixtures) = build_synthetic_bcpack_fixture();
        set_bcpack_tables(Some(Arc::new(table_set)));

        // Prepare temporary VFS file for file-source requests (uncompressed + zlib).
        static PARALLEL_DIR_SEQ: AtomicU64 = AtomicU64::new(1);
        let temp_dir = std::env::temp_dir().join(format!(
            "nyxia-dstorage-parallel-{}-{}",
            std::process::id(),
            PARALLEL_DIR_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&temp_dir);
        std::fs::create_dir_all(&temp_dir).unwrap();

        let file_plain: Vec<u8> = (0..16_384).map(|i| (i * 31 + 7) as u8).collect();
        let mut zlib_enc =
            flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        let zlib_plain: Vec<u8> = (0..32_768).map(|i| ((i / 16) ^ (i * 3)) as u8).collect();
        zlib_enc.write_all(&zlib_plain).unwrap();
        let zlib_compressed = zlib_enc.finish().unwrap();

        let mut file_blob = Vec::with_capacity(file_plain.len() + zlib_compressed.len());
        file_blob.extend_from_slice(&file_plain);
        file_blob.extend_from_slice(&zlib_compressed);
        std::fs::write(temp_dir.join("bundle.bin"), &file_blob).unwrap();

        let vfs: Arc<dyn TitleVfs> = Arc::new(nyxia_vfs::LooseDirVfs::open(&temp_dir).unwrap());
        let ctx = KernelContext::new(
            Arc::clone(&vfs),
            Arc::from(nyxia_os::default_memory()),
            Arc::from(nyxia_os::default_clock()),
        );
        let _kguard = KernelContext::enter(&ctx);

        let file_handle = vfs.open("bundle.bin").unwrap();
        let file_ptr = Box::into_raw(Box::new(DStorageFileObject {
            lp_vtbl: dstorage_file_vtbl(),
            refcount: AtomicU32::new(1),
            vfs: Arc::clone(&vfs),
            handle: file_handle,
            file_size: file_blob.len() as u64,
            closed: AtomicBool::new(false),
        })) as *mut c_void;

        // Allocate physical pages for physical-destination zlib & BCPack requests.
        let mut num_pages = 2u64;
        let mut pfns = [0u64; 2];
        assert_eq!(
            unsafe {
                crate::gamecore::win64_xmem_allocate_physical_pages(
                    0,
                    &mut num_pages,
                    pfns.as_mut_ptr(),
                )
            },
            1
        );
        let pfn0_arr = [pfns[0] as usize];
        let pfn1_arr = [pfns[1] as usize];

        let queue_ptr = Box::into_raw(Box::new(DStorageQueueObject {
            lp_vtbl: dstorage_queue_x2_vtbl() as *const IDStorageQueueX2Vtbl as *const c_void,
            refcount: AtomicU32::new(1),
            flavor: QueueFlavor::Xbox1,
            desc: DStorageQueueDesc::default(),
            options: 0,
            closed: AtomicBool::new(false),
            pending: Mutex::new(Vec::new()),
            error_state: Mutex::new(QueueErrorState::default()),
        })) as *mut c_void;
        let status_ptr = Box::into_raw(Box::new(DStorageStatusArrayObject {
            lp_vtbl: dstorage_status_array_vtbl(),
            refcount: AtomicU32::new(1),
            entries: Mutex::new(vec![
                StatusEntry {
                    complete: false,
                    hresult: S_OK,
                };
                4
            ]),
        })) as *mut c_void;

        let ev0 = ctx.create_event(true, false);
        let ev1 = ctx.create_event(true, false);
        let (fence0, fence0_log) = make_mock_fence(&MOCK_FENCE_VTBL, S_OK, None);
        let (fence1, fence1_log) = make_mock_fence(&MOCK_FENCE_VTBL, S_OK, None);

        // Segment 0: 8 mixed OK requests (file plain, mem plain, file zlib virt, mem zlib virt,
        // mem zlib phys, bcpack bc1 virt, bcpack bc3 phys, repeated smaller zlib to test scratch reuse).
        let mem_plain: Vec<u8> = (0..4096).map(|i| (i * 17 + 3) as u8).collect();
        let mut dst_file_plain = vec![0xEEu8; file_plain.len()];
        let mut dst_mem_plain = vec![0xEEu8; mem_plain.len()];
        let mut dst_file_zlib = vec![0xEEu8; zlib_plain.len()];
        let mut dst_mem_zlib = vec![0xEEu8; zlib_plain.len()];
        let mut small_enc =
            flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        let small_plain: Vec<u8> = (0..512).map(|i| (i ^ 0x5A) as u8).collect();
        small_enc.write_all(&small_plain).unwrap();
        let small_compressed = small_enc.finish().unwrap();
        let mut dst_small_zlib = vec![0xEEu8; small_plain.len()];

        let BcPackFixtureCase {
            mode: bc1_mode,
            src: bc1_src,
            expected: bc1_exp,
        } = &fixtures[0];
        let BcPackFixtureCase {
            mode: bc3_mode,
            src: bc3_src,
            expected: bc3_exp,
        } = &fixtures[1];
        let mut dst_bc1_virt = vec![0xCCu8; bc1_exp.len()];

        // Segment 1: 1 OK + 2 failing requests (distinct tags/HRESULTs) -> verifies deterministic
        // original-index `first_failure` recording even when executed in parallel.
        let mut dst_seg1_ok = vec![0xDDu8; mem_plain.len()];
        let mut dst_fail_a = vec![0xCCu8; 16];
        let mut dst_fail_b = vec![0xCCu8; 16];
        let bad_zlib = [0x78u8, 0x9Cu8, 0xFF, 0xFF, 0xFF, 0xFF];

        // Segment 2: 2 OK requests after the failing segment -> verifies `batch_hr` reset at Status[1]!
        let mut dst_seg2_a = vec![0xBBu8; mem_plain.len()];
        let mut dst_seg2_b = vec![0xBBu8; small_plain.len()];

        unsafe {
            // Segment 0
            queue_enqueue_request_xbox(
                queue_ptr,
                &DStorageRequestXbox {
                    options: DStorageRequestOptionsXbox::new(0, false, 0, 0, false, false),
                    destination: DStorageRequestDestinationXbox {
                        destination: dst_file_plain.as_mut_ptr() as *mut c_void,
                    },
                    destination_size: dst_file_plain.len() as u32,
                    source: DStorageRequestSourceXbox {
                        file: DStorageRequestSourceFileXbox {
                            file: file_ptr,
                            file_offset: 0,
                        },
                    },
                    source_size: file_plain.len() as u32,
                    intermediate_size: 0,
                    cancellation_tag: 0x100,
                    name: std::ptr::null(),
                },
            );
            queue_enqueue_request_xbox(
                queue_ptr,
                &DStorageRequestXbox {
                    options: DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
                    destination: DStorageRequestDestinationXbox {
                        destination: dst_mem_plain.as_mut_ptr() as *mut c_void,
                    },
                    destination_size: dst_mem_plain.len() as u32,
                    source: DStorageRequestSourceXbox {
                        source: mem_plain.as_ptr() as *const c_void,
                    },
                    source_size: mem_plain.len() as u32,
                    intermediate_size: 0,
                    cancellation_tag: 0x101,
                    name: std::ptr::null(),
                },
            );
            queue_enqueue_request_xbox(
                queue_ptr,
                &DStorageRequestXbox {
                    options: DStorageRequestOptionsXbox::new(0, true, 0, 0, false, false),
                    destination: DStorageRequestDestinationXbox {
                        destination: dst_file_zlib.as_mut_ptr() as *mut c_void,
                    },
                    destination_size: dst_file_zlib.len() as u32,
                    source: DStorageRequestSourceXbox {
                        file: DStorageRequestSourceFileXbox {
                            file: file_ptr,
                            file_offset: file_plain.len() as u64,
                        },
                    },
                    source_size: zlib_compressed.len() as u32,
                    intermediate_size: 0,
                    cancellation_tag: 0x102,
                    name: std::ptr::null(),
                },
            );
            queue_enqueue_request_xbox(
                queue_ptr,
                &DStorageRequestXbox {
                    options: DStorageRequestOptionsXbox::new(1, true, 0, 0, false, false),
                    destination: DStorageRequestDestinationXbox {
                        destination: dst_mem_zlib.as_mut_ptr() as *mut c_void,
                    },
                    destination_size: dst_mem_zlib.len() as u32,
                    source: DStorageRequestSourceXbox {
                        source: zlib_compressed.as_ptr() as *const c_void,
                    },
                    source_size: zlib_compressed.len() as u32,
                    intermediate_size: 0,
                    cancellation_tag: 0x103,
                    name: std::ptr::null(),
                },
            );
            queue_enqueue_request_xbox(
                queue_ptr,
                &DStorageRequestXbox {
                    options: DStorageRequestOptionsXbox::new(1, true, 0, 0, true, false),
                    destination: DStorageRequestDestinationXbox {
                        pages: DStorageRequestDestinationPagesXbox {
                            destination_page_array: pfn0_arr.as_ptr(),
                            destination_page_offset: 0,
                        },
                    },
                    destination_size: zlib_plain.len() as u32,
                    source: DStorageRequestSourceXbox {
                        source: zlib_compressed.as_ptr() as *const c_void,
                    },
                    source_size: zlib_compressed.len() as u32,
                    intermediate_size: 0,
                    cancellation_tag: 0x104,
                    name: std::ptr::null(),
                },
            );
            queue_enqueue_request_xbox(
                queue_ptr,
                &DStorageRequestXbox {
                    options: DStorageRequestOptionsXbox::new(
                        1,
                        false,
                        u32::from(bc1_mode.as_raw()),
                        0,
                        false,
                        false,
                    ),
                    destination: DStorageRequestDestinationXbox {
                        destination: dst_bc1_virt.as_mut_ptr() as *mut c_void,
                    },
                    destination_size: dst_bc1_virt.len() as u32,
                    source: DStorageRequestSourceXbox {
                        source: bc1_src.as_ptr() as *const c_void,
                    },
                    source_size: bc1_src.len() as u32,
                    intermediate_size: 0,
                    cancellation_tag: 0x105,
                    name: std::ptr::null(),
                },
            );
            queue_enqueue_request_xbox(
                queue_ptr,
                &DStorageRequestXbox {
                    options: DStorageRequestOptionsXbox::new(
                        1,
                        false,
                        u32::from(bc3_mode.as_raw()),
                        0,
                        true,
                        false,
                    ),
                    destination: DStorageRequestDestinationXbox {
                        pages: DStorageRequestDestinationPagesXbox {
                            destination_page_array: pfn1_arr.as_ptr(),
                            destination_page_offset: 0,
                        },
                    },
                    destination_size: bc3_exp.len() as u32,
                    source: DStorageRequestSourceXbox {
                        source: bc3_src.as_ptr() as *const c_void,
                    },
                    source_size: bc3_src.len() as u32,
                    intermediate_size: 0,
                    cancellation_tag: 0x106,
                    name: std::ptr::null(),
                },
            );
            queue_enqueue_request_xbox(
                queue_ptr,
                &DStorageRequestXbox {
                    options: DStorageRequestOptionsXbox::new(1, true, 0, 0, false, false),
                    destination: DStorageRequestDestinationXbox {
                        destination: dst_small_zlib.as_mut_ptr() as *mut c_void,
                    },
                    destination_size: dst_small_zlib.len() as u32,
                    source: DStorageRequestSourceXbox {
                        source: small_compressed.as_ptr() as *const c_void,
                    },
                    source_size: small_compressed.len() as u32,
                    intermediate_size: 0,
                    cancellation_tag: 0x107,
                    name: std::ptr::null(),
                },
            );
            queue_enqueue_status(queue_ptr, status_ptr, 0);
            queue_enqueue_set_event(queue_ptr, ev0 as usize as *mut c_void);
            queue_enqueue_signal(queue_ptr, fence0, 11);

            // Segment 1 (failure A is index 1 -> E_INVALIDARG / tag 0x201; failure B is index 2 -> E_FAIL / tag 0x202)
            queue_enqueue_request_xbox(
                queue_ptr,
                &DStorageRequestXbox {
                    options: DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
                    destination: DStorageRequestDestinationXbox {
                        destination: dst_seg1_ok.as_mut_ptr() as *mut c_void,
                    },
                    destination_size: dst_seg1_ok.len() as u32,
                    source: DStorageRequestSourceXbox {
                        source: mem_plain.as_ptr() as *const c_void,
                    },
                    source_size: mem_plain.len() as u32,
                    intermediate_size: 0,
                    cancellation_tag: 0x200,
                    name: std::ptr::null(),
                },
            );
            queue_enqueue_request_xbox(
                queue_ptr,
                &DStorageRequestXbox {
                    // src_len > dst_len without compression -> E_INVALIDARG
                    options: DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
                    destination: DStorageRequestDestinationXbox {
                        destination: dst_fail_a.as_mut_ptr() as *mut c_void,
                    },
                    destination_size: 16,
                    source: DStorageRequestSourceXbox {
                        source: mem_plain.as_ptr() as *const c_void,
                    },
                    source_size: 64,
                    intermediate_size: 0,
                    cancellation_tag: 0x201,
                    name: std::ptr::null(),
                },
            );
            queue_enqueue_request_xbox(
                queue_ptr,
                &DStorageRequestXbox {
                    // corrupt zlib -> E_FAIL
                    options: DStorageRequestOptionsXbox::new(1, true, 0, 0, false, false),
                    destination: DStorageRequestDestinationXbox {
                        destination: dst_fail_b.as_mut_ptr() as *mut c_void,
                    },
                    destination_size: 16,
                    source: DStorageRequestSourceXbox {
                        source: bad_zlib.as_ptr() as *const c_void,
                    },
                    source_size: bad_zlib.len() as u32,
                    intermediate_size: 0,
                    cancellation_tag: 0x202,
                    name: std::ptr::null(),
                },
            );
            queue_enqueue_status(queue_ptr, status_ptr, 1);
            queue_enqueue_set_event(queue_ptr, ev1 as usize as *mut c_void);
            queue_enqueue_signal(queue_ptr, fence1, 22);

            // Segment 2 (all OK after status[1] resets batch_hr)
            queue_enqueue_request_xbox(
                queue_ptr,
                &DStorageRequestXbox {
                    options: DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
                    destination: DStorageRequestDestinationXbox {
                        destination: dst_seg2_a.as_mut_ptr() as *mut c_void,
                    },
                    destination_size: dst_seg2_a.len() as u32,
                    source: DStorageRequestSourceXbox {
                        source: mem_plain.as_ptr() as *const c_void,
                    },
                    source_size: mem_plain.len() as u32,
                    intermediate_size: 0,
                    cancellation_tag: 0x300,
                    name: std::ptr::null(),
                },
            );
            queue_enqueue_request_xbox(
                queue_ptr,
                &DStorageRequestXbox {
                    options: DStorageRequestOptionsXbox::new(1, true, 0, 0, false, false),
                    destination: DStorageRequestDestinationXbox {
                        destination: dst_seg2_b.as_mut_ptr() as *mut c_void,
                    },
                    destination_size: dst_seg2_b.len() as u32,
                    source: DStorageRequestSourceXbox {
                        source: small_compressed.as_ptr() as *const c_void,
                    },
                    source_size: small_compressed.len() as u32,
                    intermediate_size: 0,
                    cancellation_tag: 0x301,
                    name: std::ptr::null(),
                },
            );
            queue_enqueue_status(queue_ptr, status_ptr, 2);

            queue_submit(queue_ptr);

            assert!(status_is_complete(status_ptr, 0));
            assert_eq!(status_get_hresult(status_ptr, 0), S_OK);
            assert!(status_is_complete(status_ptr, 1));
            assert_eq!(status_get_hresult(status_ptr, 1), E_INVALIDARG);
            assert!(status_is_complete(status_ptr, 2));
            assert_eq!(status_get_hresult(status_ptr, 2), S_OK);
        }

        // Verify exact bit-for-bit outputs across all segments.
        assert_eq!(dst_file_plain, file_plain);
        assert_eq!(dst_mem_plain, mem_plain);
        assert_eq!(dst_file_zlib, zlib_plain);
        assert_eq!(dst_mem_zlib, zlib_plain);
        assert_eq!(dst_small_zlib, small_plain);
        assert_eq!(&dst_bc1_virt, bc1_exp);
        assert_eq!(dst_seg1_ok, mem_plain);
        assert!(dst_fail_a.iter().all(|&b| b == 0xCC));
        assert!(dst_fail_b.iter().all(|&b| b == 0xCC));
        assert_eq!(dst_seg2_a, mem_plain);
        assert_eq!(dst_seg2_b, small_plain);

        let mut phys_zlib = vec![0u8; zlib_plain.len()];
        read_physical_pages(&[pfns[0]], 0, &mut phys_zlib).unwrap();
        assert_eq!(phys_zlib, zlib_plain);
        let mut phys_bc3 = vec![0u8; bc3_exp.len()];
        read_physical_pages(&[pfns[1]], 0, &mut phys_bc3).unwrap();
        assert_eq!(&phys_bc3, bc3_exp);

        // Verify first_failure reflects original index order (0x201 / E_INVALIDARG).
        let mut rec = DStorageErrorRecord::default();
        unsafe { queue_retrieve_error_record(queue_ptr, &mut rec) };
        assert_eq!(rec.failure_count, 2);
        assert_eq!(rec.first_failure_hresult, E_INVALIDARG);
        assert_eq!(rec.failed_request_tag, 0x201);

        // Verify barrier events and fences were signaled.
        assert_eq!(
            ctx.wait_for_single_object(ev0, 0),
            crate::kernel::WAIT_OBJECT_0
        );
        assert_eq!(
            ctx.wait_for_single_object(ev1, 0),
            crate::kernel::WAIT_OBJECT_0
        );
        assert_eq!(fence0_log.signals(), vec![11]);
        assert_eq!(fence1_log.signals(), vec![22]);

        let snap = dstorage_telemetry_snapshot();
        assert_eq!(snap.status_completed_ok, 2);
        assert_eq!(snap.status_completed_err, 1);
        assert_eq!(snap.event_signaled, 2);
        assert_eq!(snap.signal_signaled, 2);

        let _ = ctx.close_handle(ev0);
        let _ = ctx.close_handle(ev1);
        unsafe {
            assert_eq!(queue_release(queue_ptr), 0);
            assert_eq!(status_release(status_ptr), 0);
            assert_eq!(mock_fence_release(fence0), 0);
            assert_eq!(mock_fence_release(fence1), 0);
            assert_eq!(file_release(file_ptr), 0);
            assert_eq!(
                crate::gamecore::win64_xmem_free_physical_pages(2, pfns.as_ptr()),
                1
            );
        }
        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn dstorage_query_interface_validates_file_status_and_queue_flavors() {
        // Verify canonical GUID formatting of every new public IID constant.
        unsafe {
            assert_eq!(
                format_riid(IID_IDSTORAGE_FILE.as_ptr()),
                "{5DE95E7B-955A-4868-A73C-243B29F4B8DA}"
            );
            assert_eq!(
                format_riid(IID_IDSTORAGE_STATUS_ARRAY.as_ptr()),
                "{82397587-7CD5-453B-A02E-31379BD64656}"
            );
            assert_eq!(
                format_riid(IID_IDSTORAGE_QUEUE.as_ptr()),
                "{CFDBD83F-9E06-4FDA-8EA5-69042137F49B}"
            );
            assert_eq!(
                format_riid(IID_IDSTORAGE_QUEUE_X.as_ptr()),
                "{A3F6649A-8C2C-4B3A-8B6E-10186A04B9BC}"
            );
            assert_eq!(
                format_riid(IID_IDSTORAGE_QUEUE_X1.as_ptr()),
                "{3C02CB0C-C050-4195-99A1-A1CE94BA33C5}"
            );
            assert_eq!(
                format_riid(IID_IDSTORAGE_QUEUE_X2.as_ptr()),
                "{3AF5C948-6297-426C-BFFC-8F18959FB87B}"
            );
        }

        // Helper checking accept, reject, null riid, null this, null ppv, and refcount invariants.
        unsafe fn assert_qi_contract(
            obj: *mut c_void,
            qi: nyxia_guest_fn_ptr!(
                unsafe extern "win64" fn(*mut c_void, *const u8, *mut *mut c_void) -> i32
            ),
            release: nyxia_guest_fn_ptr!(unsafe extern "win64" fn(*mut c_void) -> u32),
            accepted: &[[u8; 16]],
            rejected: &[[u8; 16]],
        ) {
            for iid in accepted {
                let mut out: *mut c_void = std::ptr::null_mut();
                assert_eq!(unsafe { qi(obj, iid.as_ptr(), &mut out) }, S_OK);
                assert_eq!(out, obj);
                assert_eq!(unsafe { release(out) }, 1);
            }
            for iid in rejected {
                let mut out: *mut c_void = obj;
                assert_eq!(unsafe { qi(obj, iid.as_ptr(), &mut out) }, E_NOINTERFACE);
                assert!(out.is_null(), "*ppv must be zeroed on E_NOINTERFACE");
            }
            let mut out_null_riid: *mut c_void = obj;
            assert_eq!(
                unsafe { qi(obj, std::ptr::null(), &mut out_null_riid) },
                E_POINTER
            );
            assert!(out_null_riid.is_null(), "*ppv must be zeroed on null riid");

            assert_eq!(
                unsafe { qi(obj, IID_IUNKNOWN.as_ptr(), std::ptr::null_mut()) },
                E_POINTER
            );
            let mut out_null_this: *mut c_void = std::ptr::null_mut();
            assert_eq!(
                unsafe {
                    qi(
                        std::ptr::null_mut(),
                        IID_IUNKNOWN.as_ptr(),
                        &mut out_null_this,
                    )
                },
                E_INVALIDARG
            );
            // Final release must drop refcount 1 -> 0 (no leaked refs on rejected/null calls).
            assert_eq!(unsafe { release(obj) }, 0);
        }

        // 1. IDStorageFile
        let (_ctx, temp_dir, file_ptr) = make_test_kernel_and_file("qi-file", b"abcd");
        unsafe {
            assert_qi_contract(
                file_ptr,
                file_query_interface,
                file_release,
                &[IID_IUNKNOWN, IID_IDSTORAGE_FILE],
                &[
                    IID_IDSTORAGE_STATUS_ARRAY,
                    IID_IDSTORAGE_QUEUE,
                    IID_IDSTORAGE_FACTORY,
                    [0x55u8; 16],
                ],
            );
        }
        let _ = std::fs::remove_dir_all(&temp_dir);

        // 2. IDStorageStatusArray
        let status_ptr = make_test_status_array(4);
        unsafe {
            assert_qi_contract(
                status_ptr,
                status_query_interface,
                status_release,
                &[IID_IUNKNOWN, IID_IDSTORAGE_STATUS_ARRAY],
                &[
                    IID_IDSTORAGE_FILE,
                    IID_IDSTORAGE_QUEUE,
                    IID_IDSTORAGE_QUEUE_X,
                    [0x66u8; 16],
                ],
            );
        }

        // 3. IDStorageQueue (Windows flavor)
        let win_queue = make_test_queue(QueueFlavor::Windows);
        unsafe {
            assert_qi_contract(
                win_queue,
                queue_query_interface,
                queue_release,
                &[IID_IUNKNOWN, IID_IDSTORAGE_QUEUE],
                &[
                    IID_IDSTORAGE_QUEUE_X,
                    IID_IDSTORAGE_QUEUE_X1,
                    IID_IDSTORAGE_QUEUE_X2,
                    IID_IDSTORAGE_FILE,
                    [0x77u8; 16],
                ],
            );
        }

        // 4. IDStorageQueue (Xbox and Xbox1 flavors: both install the X2 vtable)
        for flavor in [QueueFlavor::Xbox, QueueFlavor::Xbox1] {
            let xbox_queue = make_test_queue(flavor);
            unsafe {
                assert_qi_contract(
                    xbox_queue,
                    queue_query_interface,
                    queue_release,
                    &[
                        IID_IUNKNOWN,
                        IID_IDSTORAGE_QUEUE_X,
                        IID_IDSTORAGE_QUEUE_X1,
                        IID_IDSTORAGE_QUEUE_X2,
                    ],
                    &[
                        IID_IDSTORAGE_QUEUE,
                        IID_IDSTORAGE_FILE,
                        IID_IDSTORAGE_STATUS_ARRAY,
                        [0x88u8; 16],
                    ],
                );
            }
        }
    }

    #[test]
    fn partition_into_waves_orders_overlaps_and_physical_while_keeping_disjoint_parallel() {
        let src = [0xAAu8; 64];
        let mut buf = [0u8; 128];
        let base = buf.as_mut_ptr();
        let make_xbox_mem = |dst_off: usize, dst_len: u32, src_ptr: *const u8, src_len: u32| {
            SegmentRequest::Xbox(dummy_mem_req(
                DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
                unsafe { base.add(dst_off) } as *mut c_void,
                dst_len,
                src_ptr as *const c_void,
                src_len,
            ))
        };

        // 1. Disjoint virtual destinations sharing a read-only source -> all in wave 0.
        let disjoint = vec![
            make_xbox_mem(0, 16, src.as_ptr(), 16),
            make_xbox_mem(16, 16, src.as_ptr(), 16),
            make_xbox_mem(32, 16, src.as_ptr(), 16),
        ];
        let waves = partition_into_waves(disjoint);
        assert_eq!(waves.len(), 1);
        let idxs: Vec<usize> = waves[0].iter().map(|(i, _)| *i).collect();
        assert_eq!(idxs, vec![0, 1, 2]);

        // 2. Overlapping chain [0..16], [8..24], [16..32] plus disjoint [64..80].
        //    Wave 0: {0, 3}, Wave 1: {1}, Wave 2: {2}.
        let overlapping = vec![
            make_xbox_mem(0, 16, src.as_ptr(), 16),
            make_xbox_mem(8, 16, src.as_ptr(), 16),
            make_xbox_mem(16, 16, src.as_ptr(), 16),
            make_xbox_mem(64, 16, src.as_ptr(), 16),
        ];
        let waves = partition_into_waves(overlapping);
        assert_eq!(waves.len(), 3);
        assert_eq!(
            waves[0].iter().map(|(i, _)| *i).collect::<Vec<_>>(),
            vec![0, 3]
        );
        assert_eq!(
            waves[1].iter().map(|(i, _)| *i).collect::<Vec<_>>(),
            vec![1]
        );
        assert_eq!(
            waves[2].iter().map(|(i, _)| *i).collect::<Vec<_>>(),
            vec![2]
        );

        // 3. RAW (req 0 writes [0..16], req 1 reads [0..16] -> [64..80]) and
        //    WAR (req 2 writes [0..16]) serialize into waves 0, 1, 2.
        let raw_war = vec![
            make_xbox_mem(0, 16, src.as_ptr(), 16),
            make_xbox_mem(64, 16, base as *const u8, 16),
            make_xbox_mem(0, 16, src.as_ptr(), 16),
        ];
        let waves = partition_into_waves(raw_war);
        assert_eq!(waves.len(), 3);
        assert_eq!(waves[0][0].0, 0);
        assert_eq!(waves[1][0].0, 1);
        assert_eq!(waves[2][0].0, 2);

        // 4. Physical-page destination conflicts conservatively with both prior and subsequent.
        let phys_req = SegmentRequest::Xbox(QueuedRequestXbox {
            req: DStorageRequestXbox {
                options: DStorageRequestOptionsXbox::new(1, false, 0, 0, true, false),
                destination: DStorageRequestDestinationXbox {
                    pages: DStorageRequestDestinationPagesXbox {
                        destination_page_array: std::ptr::null(),
                        destination_page_offset: 0,
                    },
                },
                destination_size: 16,
                source: DStorageRequestSourceXbox {
                    source: src.as_ptr() as *const c_void,
                },
                source_size: 16,
                intermediate_size: 0,
                cancellation_tag: 0,
                name: std::ptr::null(),
            },
            dst_pages: Some(vec![0]),
            dst_page_offset: 0,
            src_pages: None,
            src_page_offset: 0,
            enqueue_error: None,
            bcpack_tables: None,
        });
        let with_phys = vec![
            make_xbox_mem(0, 16, src.as_ptr(), 16),
            phys_req,
            make_xbox_mem(32, 16, src.as_ptr(), 16),
        ];
        let waves = partition_into_waves(with_phys);
        assert_eq!(waves.len(), 3);
        assert_eq!(waves[0][0].0, 0);
        assert_eq!(waves[1][0].0, 1);
        assert_eq!(waves[2][0].0, 2);
    }

    #[test]
    fn queue_submit_overlapping_destinations_deterministic_and_disjoint_run_parallel() {
        use std::time::Duration;

        struct ConcurrencyProbeVfs {
            inner: Arc<dyn TitleVfs>,
            state: Mutex<(usize, usize)>, // (in_flight, peak)
            cv: Condvar,
            target_parallel: usize,
        }

        impl TitleVfs for ConcurrencyProbeVfs {
            fn open(&self, path: &str) -> nyxia_vfs::VfsResult<VfsFileHandle> {
                self.inner.open(path)
            }
            fn read_at(
                &self,
                handle: &VfsFileHandle,
                offset: u64,
                buf: &mut [u8],
            ) -> nyxia_vfs::VfsResult<usize> {
                {
                    let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    st.0 += 1;
                    if st.0 > st.1 {
                        st.1 = st.0;
                    }
                    self.cv.notify_all();
                    let deadline = std::time::Instant::now() + Duration::from_secs(2);
                    while st.1 < self.target_parallel {
                        let now = std::time::Instant::now();
                        if now >= deadline {
                            break;
                        }
                        let (guard, _) = self
                            .cv
                            .wait_timeout(st, deadline - now)
                            .unwrap_or_else(|e| e.into_inner());
                        st = guard;
                    }
                }
                let res = self.inner.read_at(handle, offset, buf);
                {
                    let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
                    st.0 = st.0.saturating_sub(1);
                }
                res
            }
            fn stat(&self, path: &str) -> nyxia_vfs::VfsResult<nyxia_vfs::VfsMetadata> {
                self.inner.stat(path)
            }
            fn read_dir(&self, path: &str) -> nyxia_vfs::VfsResult<Vec<nyxia_vfs::VfsDirEntry>> {
                self.inner.read_dir(path)
            }
            fn verify(&self) -> nyxia_vfs::VfsResult<nyxia_vfs::VerifyReport> {
                self.inner.verify()
            }
        }

        // Part A: Prove 2 disjoint file-source requests in one segment run concurrently.
        static PROBE_SEQ: AtomicU64 = AtomicU64::new(1);
        let temp_dir = std::env::temp_dir().join(format!(
            "nyxia-dstorage-overlap-{}-{}",
            std::process::id(),
            PROBE_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::remove_dir_all(&temp_dir);
        std::fs::create_dir_all(&temp_dir).unwrap();
        let file_data = [0x3Cu8; 64];
        std::fs::write(temp_dir.join("probe.bin"), file_data).unwrap();
        let inner_vfs: Arc<dyn TitleVfs> =
            Arc::new(nyxia_vfs::LooseDirVfs::open(&temp_dir).unwrap());
        let probe_vfs = Arc::new(ConcurrencyProbeVfs {
            inner: inner_vfs,
            state: Mutex::new((0, 0)),
            cv: Condvar::new(),
            target_parallel: 2,
        });
        let handle = probe_vfs.open("probe.bin").unwrap();
        let file_ptr = Box::into_raw(Box::new(DStorageFileObject {
            lp_vtbl: dstorage_file_vtbl(),
            refcount: AtomicU32::new(1),
            vfs: Arc::clone(&probe_vfs) as Arc<dyn TitleVfs>,
            handle,
            file_size: file_data.len() as u64,
            closed: AtomicBool::new(false),
        })) as *mut c_void;

        let queue_parallel = make_test_queue(QueueFlavor::Xbox);
        let mut dst_a = [0u8; 32];
        let mut dst_b = [0u8; 32];
        let req_a = DStorageRequestXbox {
            options: DStorageRequestOptionsXbox::new(0, false, 0, 0, false, false),
            destination: DStorageRequestDestinationXbox {
                destination: dst_a.as_mut_ptr() as *mut c_void,
            },
            destination_size: 32,
            source: DStorageRequestSourceXbox {
                file: DStorageRequestSourceFileXbox {
                    file: file_ptr,
                    file_offset: 0,
                },
            },
            source_size: 32,
            intermediate_size: 0,
            cancellation_tag: 1,
            name: std::ptr::null(),
        };
        let req_b = DStorageRequestXbox {
            destination: DStorageRequestDestinationXbox {
                destination: dst_b.as_mut_ptr() as *mut c_void,
            },
            source: DStorageRequestSourceXbox {
                file: DStorageRequestSourceFileXbox {
                    file: file_ptr,
                    file_offset: 32,
                },
            },
            cancellation_tag: 2,
            ..req_a
        };
        unsafe {
            queue_enqueue_request_xbox(queue_parallel, &req_a);
            queue_enqueue_request_xbox(queue_parallel, &req_b);
            queue_submit(queue_parallel);
            assert_eq!(queue_release(queue_parallel), 0);
            assert_eq!(file_release(file_ptr), 0);
        }
        assert_eq!(dst_a, [0x3Cu8; 32]);
        assert_eq!(dst_b, [0x3Cu8; 32]);
        let peak = probe_vfs.state.lock().unwrap().1;
        assert!(
            peak >= 2,
            "disjoint requests in one segment must run in parallel (peak={peak})"
        );
        let _ = std::fs::remove_dir_all(&temp_dir);

        // Part B: Overlapping virtual destinations in one segment -> later request wins
        // deterministically across repeated iterations on both Windows and Xbox queues.
        let pat1 = [0x11u8; 24];
        let pat2 = [0x22u8; 24];
        let pat3 = [0x33u8; 24];
        let pat4 = [0x44u8; 16];
        let pat_disjoint = [0x99u8; 16];
        // Expected final bytes for `shared[0..40]`:
        //   req0 writes [0..24] = 0x11
        //   req1 writes [8..32] = 0x22
        //   req2 writes [16..40] = 0x33
        //   req3 writes [0..16] = 0x44  (overwrites [0..8] from req0 and [8..16] from req1)
        // Result: [0..16] = 0x44, [16..40] = 0x33.
        let mut expected = [0u8; 40];
        expected[0..16].fill(0x44);
        expected[16..40].fill(0x33);

        for flavor in [QueueFlavor::Windows, QueueFlavor::Xbox] {
            let queue = make_test_queue(flavor);
            for _ in 0..32 {
                let mut shared = [0u8; 40];
                let mut raw_copy = [0u8; 16];
                let mut disjoint_dst = [0u8; 16];
                unsafe {
                    match flavor {
                        QueueFlavor::Windows => {
                            let mk = |dst: *mut u8, src: *const u8, len: u32| DStorageRequest {
                                options: DStorageRequestOptions::new(
                                    DSTORAGE_REQUEST_SOURCE_MEMORY,
                                    DSTORAGE_REQUEST_DESTINATION_MEMORY,
                                    0,
                                ),
                                source: DStorageSource {
                                    memory: DStorageSourceMemory {
                                        source: src as *const c_void,
                                        size: len,
                                    },
                                },
                                destination: DStorageDestination {
                                    memory: DStorageDestinationMemory {
                                        buffer: dst as *mut c_void,
                                        size: len,
                                    },
                                },
                                uncompressed_size: len,
                                cancellation_tag: 0,
                                name: std::ptr::null(),
                            };
                            let r0 = mk(shared.as_mut_ptr(), pat1.as_ptr(), 24);
                            let r1 = mk(shared.as_mut_ptr().add(8), pat2.as_ptr(), 24);
                            let r2 = mk(shared.as_mut_ptr().add(16), pat3.as_ptr(), 24);
                            let r3 = mk(shared.as_mut_ptr(), pat4.as_ptr(), 16);
                            // RAW: reads shared[12..28] after r2 & r3 complete -> [0x44; 4] + [0x33; 12]
                            let r4 = mk(raw_copy.as_mut_ptr(), shared.as_ptr().add(12), 16);
                            let r5 = mk(disjoint_dst.as_mut_ptr(), pat_disjoint.as_ptr(), 16);
                            for r in [&r0, &r1, &r2, &r3, &r4, &r5] {
                                queue_enqueue_request(queue, r);
                            }
                        }
                        QueueFlavor::Xbox | QueueFlavor::Xbox1 => {
                            let mk = |dst: *mut u8, src: *const u8, len: u32| DStorageRequestXbox {
                                options: DStorageRequestOptionsXbox::new(
                                    1, false, 0, 0, false, false,
                                ),
                                destination: DStorageRequestDestinationXbox {
                                    destination: dst as *mut c_void,
                                },
                                destination_size: len,
                                source: DStorageRequestSourceXbox {
                                    source: src as *const c_void,
                                },
                                source_size: len,
                                intermediate_size: 0,
                                cancellation_tag: 0,
                                name: std::ptr::null(),
                            };
                            let r0 = mk(shared.as_mut_ptr(), pat1.as_ptr(), 24);
                            let r1 = mk(shared.as_mut_ptr().add(8), pat2.as_ptr(), 24);
                            let r2 = mk(shared.as_mut_ptr().add(16), pat3.as_ptr(), 24);
                            let r3 = mk(shared.as_mut_ptr(), pat4.as_ptr(), 16);
                            let r4 = mk(raw_copy.as_mut_ptr(), shared.as_ptr().add(12), 16);
                            let r5 = mk(disjoint_dst.as_mut_ptr(), pat_disjoint.as_ptr(), 16);
                            for r in [&r0, &r1, &r2, &r3, &r4, &r5] {
                                queue_enqueue_request_xbox(queue, r);
                            }
                        }
                    }
                    queue_submit(queue);
                }
                assert_eq!(shared, expected);
                assert_eq!(&raw_copy[0..4], &[0x44u8; 4]);
                assert_eq!(&raw_copy[4..16], &[0x33u8; 12]);
                assert_eq!(disjoint_dst, pat_disjoint);
            }
            unsafe {
                assert_eq!(queue_release(queue), 0);
            }
        }
    }

    #[test]
    fn guest_virtual_pinning_fails_cleanly_for_unmapped_readonly_and_bad_source() {
        use std::io::Write;

        let _tlock = lock_and_reset_telemetry_for_test();
        let _tables_guard = BcPackTablesGuard;
        let (table_set, fixtures) = build_synthetic_bcpack_fixture();
        set_bcpack_tables(Some(Arc::new(table_set)));

        let (ctx, temp_dir, file_ptr) = make_test_kernel_and_file("pinning", b"PINNED_GUEST_IO!");
        let _kguard = KernelContext::enter(&ctx);

        let page_size = 4096usize;
        // Guest RW destination (committed).
        let rw_dst = ctx.virtual_alloc(
            0,
            page_size,
            crate::kernel::MEM_RESERVE | crate::kernel::MEM_COMMIT,
            crate::kernel::PAGE_READWRITE,
        );
        assert_ne!(rw_dst, 0);
        // Guest RO page (seeded first, then switched to PAGE_READONLY).
        let ro_page = ctx.virtual_alloc(
            0,
            page_size,
            crate::kernel::MEM_RESERVE | crate::kernel::MEM_COMMIT,
            crate::kernel::PAGE_READWRITE,
        );
        assert_ne!(ro_page, 0);
        unsafe {
            std::slice::from_raw_parts_mut(ro_page as *mut u8, 16)
                .copy_from_slice(b"READONLY_SOURCE!");
        }
        ctx.virtual_protect(ro_page, page_size, crate::kernel::PAGE_READONLY)
            .expect("protect RO");
        // Guest reserved-only (uncommitted) page.
        let reserved_only = ctx.virtual_alloc(
            0,
            page_size,
            crate::kernel::MEM_RESERVE,
            crate::kernel::PAGE_READWRITE,
        );
        assert_ne!(reserved_only, 0);
        // Guest PAGE_NOACCESS committed page.
        let noaccess_page = ctx.virtual_alloc(
            0,
            page_size,
            crate::kernel::MEM_RESERVE | crate::kernel::MEM_COMMIT,
            crate::kernel::PAGE_NOACCESS,
        );
        assert_ne!(noaccess_page, 0);
        // Guest allocated then released (unmapped) address.
        let released_addr = ctx.virtual_alloc(
            0,
            page_size,
            crate::kernel::MEM_RESERVE | crate::kernel::MEM_COMMIT,
            crate::kernel::PAGE_READWRITE,
        );
        assert_ne!(released_addr, 0);
        assert!(ctx.virtual_free(released_addr, 0, crate::kernel::MEM_RELEASE));

        let mut z_enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        z_enc.write_all(b"ZLIB_PIN_TEST_OK").unwrap();
        let z_bytes = z_enc.finish().unwrap();

        let BcPackFixtureCase {
            mode: bc1_mode,
            src: bc1_src,
            expected: bc1_exp,
        } = &fixtures[0];

        // 1. Windows queue: valid RW dst + RO src succeeds; reserved, RO dst, released dst,
        //    and reserved/noaccess/released src all fail cleanly via status HRESULT.
        let win_q = make_test_queue(QueueFlavor::Windows);
        let win_st = make_test_status_array(8);
        let mk_win_mem = |dst: usize, src: usize, len: u32, tag: u64| DStorageRequest {
            options: DStorageRequestOptions::new(
                DSTORAGE_REQUEST_SOURCE_MEMORY,
                DSTORAGE_REQUEST_DESTINATION_MEMORY,
                0,
            ),
            source: DStorageSource {
                memory: DStorageSourceMemory {
                    source: src as *const c_void,
                    size: len,
                },
            },
            destination: DStorageDestination {
                memory: DStorageDestinationMemory {
                    buffer: dst as *mut c_void,
                    size: len,
                },
            },
            uncompressed_size: len,
            cancellation_tag: tag,
            name: std::ptr::null(),
        };
        unsafe {
            // Slot 0: valid RO guest src -> RW guest dst (S_OK).
            queue_enqueue_request(win_q, &mk_win_mem(rw_dst, ro_page, 16, 1));
            queue_enqueue_status(win_q, win_st, 0);
            // Slot 1: reserved-only uncommitted dst -> E_INVALIDARG.
            queue_enqueue_request(win_q, &mk_win_mem(reserved_only, ro_page, 16, 2));
            queue_enqueue_status(win_q, win_st, 1);
            // Slot 2: read-only dst -> E_INVALIDARG.
            queue_enqueue_request(win_q, &mk_win_mem(ro_page, rw_dst, 16, 3));
            queue_enqueue_status(win_q, win_st, 2);
            // Slot 3: released/unmapped dst -> E_INVALIDARG (no crash).
            queue_enqueue_request(win_q, &mk_win_mem(released_addr, ro_page, 16, 4));
            queue_enqueue_status(win_q, win_st, 3);
            // Slot 4: reserved-only uncommitted src -> E_INVALIDARG.
            queue_enqueue_request(win_q, &mk_win_mem(rw_dst, reserved_only, 16, 5));
            queue_enqueue_status(win_q, win_st, 4);
            // Slot 5: PAGE_NOACCESS src -> E_INVALIDARG.
            queue_enqueue_request(win_q, &mk_win_mem(rw_dst, noaccess_page, 16, 6));
            queue_enqueue_status(win_q, win_st, 5);
            // Slot 6: released/unmapped src -> E_INVALIDARG (no crash).
            queue_enqueue_request(win_q, &mk_win_mem(rw_dst, released_addr, 16, 7));
            queue_enqueue_status(win_q, win_st, 6);
            // Slot 7: file source -> RO dst -> E_INVALIDARG.
            let win_file_ro = DStorageRequest {
                options: DStorageRequestOptions::new(
                    DSTORAGE_REQUEST_SOURCE_FILE,
                    DSTORAGE_REQUEST_DESTINATION_MEMORY,
                    0,
                ),
                source: DStorageSource {
                    file: DStorageSourceFile {
                        source: file_ptr,
                        offset: 0,
                        size: 16,
                    },
                },
                destination: DStorageDestination {
                    memory: DStorageDestinationMemory {
                        buffer: ro_page as *mut c_void,
                        size: 16,
                    },
                },
                uncompressed_size: 16,
                cancellation_tag: 8,
                name: std::ptr::null(),
            };
            queue_enqueue_request(win_q, &win_file_ro);
            queue_enqueue_status(win_q, win_st, 7);

            queue_submit(win_q);

            assert_eq!(status_get_hresult(win_st, 0), S_OK);
            for slot in 1..8 {
                assert_eq!(
                    status_get_hresult(win_st, slot),
                    E_INVALIDARG,
                    "Windows slot {slot} must fail cleanly with E_INVALIDARG"
                );
            }
            assert_eq!(
                std::slice::from_raw_parts(rw_dst as *const u8, 16),
                b"READONLY_SOURCE!"
            );
            assert_eq!(
                std::slice::from_raw_parts(ro_page as *const u8, 16),
                b"READONLY_SOURCE!"
            );
            let mut rec = DStorageErrorRecord::default();
            queue_retrieve_error_record(win_q, &mut rec);
            assert_eq!(rec.failure_count, 7);
            assert_eq!(rec.first_failure_hresult, E_INVALIDARG);
            assert_eq!(rec.failed_request_tag, 2);

            assert_eq!(queue_release(win_q), 0);
            assert_eq!(status_release(win_st), 0);
        }

        // 2. Xbox queue: covers uncompressed, zlib, and BCPack virtual dst & mem src pinning.
        let xbox_q = make_test_queue(QueueFlavor::Xbox);
        let xbox_st = make_test_status_array(9);
        let mk_xbox = |opts: DStorageRequestOptionsXbox,
                       dst: usize,
                       dst_len: u32,
                       src: usize,
                       src_len: u32,
                       tag: u64| DStorageRequestXbox {
            options: opts,
            destination: DStorageRequestDestinationXbox {
                destination: dst as *mut c_void,
            },
            destination_size: dst_len,
            source: DStorageRequestSourceXbox {
                source: src as *const c_void,
            },
            source_size: src_len,
            intermediate_size: 0,
            cancellation_tag: tag,
            name: std::ptr::null(),
        };
        let opts_mem = DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false);
        let opts_zlib = DStorageRequestOptionsXbox::new(1, true, 0, 0, false, false);
        let opts_bc1 = DStorageRequestOptionsXbox::new(
            1,
            false,
            u32::from(bc1_mode.as_raw()),
            0,
            false,
            false,
        );
        unsafe {
            // Slot 0: valid zlib -> RW guest dst -> S_OK.
            queue_enqueue_request_xbox(
                xbox_q,
                &mk_xbox(
                    opts_zlib,
                    rw_dst,
                    16,
                    z_bytes.as_ptr() as usize,
                    z_bytes.len() as u32,
                    10,
                ),
            );
            queue_enqueue_status(xbox_q, xbox_st, 0);
            // Slot 1: valid BCPack BC1 -> RW guest dst + 64 -> S_OK.
            queue_enqueue_request_xbox(
                xbox_q,
                &mk_xbox(
                    opts_bc1,
                    rw_dst + 64,
                    bc1_exp.len() as u32,
                    bc1_src.as_ptr() as usize,
                    bc1_src.len() as u32,
                    11,
                ),
            );
            queue_enqueue_status(xbox_q, xbox_st, 1);
            // Slot 2: uncompressed reserved-only dst -> E_INVALIDARG.
            queue_enqueue_request_xbox(
                xbox_q,
                &mk_xbox(opts_mem, reserved_only, 16, ro_page, 16, 12),
            );
            queue_enqueue_status(xbox_q, xbox_st, 2);
            // Slot 3: uncompressed RO dst -> E_INVALIDARG.
            queue_enqueue_request_xbox(xbox_q, &mk_xbox(opts_mem, ro_page, 16, rw_dst, 16, 13));
            queue_enqueue_status(xbox_q, xbox_st, 3);
            // Slot 4: uncompressed released/unmapped dst -> E_INVALIDARG.
            queue_enqueue_request_xbox(
                xbox_q,
                &mk_xbox(opts_mem, released_addr, 16, ro_page, 16, 14),
            );
            queue_enqueue_status(xbox_q, xbox_st, 4);
            // Slot 5: uncompressed PAGE_NOACCESS src -> E_INVALIDARG.
            queue_enqueue_request_xbox(
                xbox_q,
                &mk_xbox(opts_mem, rw_dst, 16, noaccess_page, 16, 15),
            );
            queue_enqueue_status(xbox_q, xbox_st, 5);
            // Slot 6: zlib PAGE_NOACCESS src -> E_INVALIDARG.
            queue_enqueue_request_xbox(
                xbox_q,
                &mk_xbox(opts_zlib, rw_dst, 16, noaccess_page, 16, 16),
            );
            queue_enqueue_status(xbox_q, xbox_st, 6);
            // Slot 7: BCPack RO dst -> E_INVALIDARG.
            queue_enqueue_request_xbox(
                xbox_q,
                &mk_xbox(
                    opts_bc1,
                    ro_page,
                    bc1_exp.len() as u32,
                    bc1_src.as_ptr() as usize,
                    bc1_src.len() as u32,
                    17,
                ),
            );
            queue_enqueue_status(xbox_q, xbox_st, 7);
            // Slot 8: BCPack released/unmapped src -> E_INVALIDARG.
            queue_enqueue_request_xbox(
                xbox_q,
                &mk_xbox(
                    opts_bc1,
                    rw_dst + 128,
                    bc1_exp.len() as u32,
                    released_addr,
                    bc1_src.len() as u32,
                    18,
                ),
            );
            queue_enqueue_status(xbox_q, xbox_st, 8);

            queue_submit(xbox_q);

            assert_eq!(status_get_hresult(xbox_st, 0), S_OK);
            assert_eq!(status_get_hresult(xbox_st, 1), S_OK);
            for slot in 2..9 {
                assert_eq!(
                    status_get_hresult(xbox_st, slot),
                    E_INVALIDARG,
                    "Xbox slot {slot} must fail cleanly with E_INVALIDARG"
                );
            }
            assert_eq!(
                std::slice::from_raw_parts(rw_dst as *const u8, 16),
                b"ZLIB_PIN_TEST_OK"
            );
            assert_eq!(
                std::slice::from_raw_parts((rw_dst + 64) as *const u8, bc1_exp.len()),
                bc1_exp.as_slice()
            );
            assert_eq!(
                std::slice::from_raw_parts(ro_page as *const u8, 16),
                b"READONLY_SOURCE!"
            );

            assert_eq!(queue_release(xbox_q), 0);
            assert_eq!(status_release(xbox_st), 0);
            assert_eq!(file_release(file_ptr), 0);
        }

        assert!(ctx.virtual_free(rw_dst, 0, crate::kernel::MEM_RELEASE));
        assert!(ctx.virtual_free(ro_page, 0, crate::kernel::MEM_RELEASE));
        assert!(ctx.virtual_free(reserved_only, 0, crate::kernel::MEM_RELEASE));
        assert!(ctx.virtual_free(noaccess_page, 0, crate::kernel::MEM_RELEASE));
        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn worker_pool_reuses_threads_across_multi_segment_submits_and_handles_reentrancy() {
        let _tlock = lock_and_reset_telemetry_for_test();
        let (ctx, temp_dir, file_ptr) =
            make_test_kernel_and_file("pool-reuse", b"POOL_REUSE_DATA!");
        let _kguard = KernelContext::enter(&ctx);

        let queue = make_test_queue(QueueFlavor::Xbox);
        let status = make_test_status_array(4);
        let ev = ctx.create_event(true, false);
        let (fence, fence_log) = make_mock_fence(&MOCK_FENCE_VTBL, S_OK, None);

        let run_multi_segment = |round: u64| {
            let mut seg0_a = [0u8; 16];
            let mut seg0_b = [0u8; 16];
            let mut seg1_a = [0u8; 16];
            let mut seg1_b = [0u8; 16];
            let src_mem = [(round as u8).wrapping_add(1); 16];

            let mk_file = |dst: &mut [u8]| DStorageRequestXbox {
                options: DStorageRequestOptionsXbox::new(0, false, 0, 0, false, false),
                destination: DStorageRequestDestinationXbox {
                    destination: dst.as_mut_ptr() as *mut c_void,
                },
                destination_size: dst.len() as u32,
                source: DStorageRequestSourceXbox {
                    file: DStorageRequestSourceFileXbox {
                        file: file_ptr,
                        file_offset: 0,
                    },
                },
                source_size: 16,
                intermediate_size: 0,
                cancellation_tag: round * 10,
                name: std::ptr::null(),
            };
            let mk_mem = |dst: &mut [u8]| DStorageRequestXbox {
                options: DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
                destination: DStorageRequestDestinationXbox {
                    destination: dst.as_mut_ptr() as *mut c_void,
                },
                destination_size: dst.len() as u32,
                source: DStorageRequestSourceXbox {
                    source: src_mem.as_ptr() as *const c_void,
                },
                source_size: 16,
                intermediate_size: 0,
                cancellation_tag: round * 10 + 1,
                name: std::ptr::null(),
            };

            let _ = ctx.reset_event(ev);
            unsafe {
                queue_enqueue_request_xbox(queue, &mk_file(&mut seg0_a));
                queue_enqueue_request_xbox(queue, &mk_file(&mut seg0_b));
                queue_enqueue_status(queue, status, 0);
                queue_enqueue_signal(queue, fence, round * 2 + 1);
                queue_enqueue_request_xbox(queue, &mk_mem(&mut seg1_a));
                queue_enqueue_request_xbox(queue, &mk_mem(&mut seg1_b));
                queue_enqueue_set_event(queue, ev as usize as *mut c_void);
                queue_enqueue_status(queue, status, 1);
                queue_enqueue_signal(queue, fence, round * 2 + 2);
                queue_submit(queue);

                assert!(status_is_complete(status, 0));
                assert_eq!(status_get_hresult(status, 0), S_OK);
                assert!(status_is_complete(status, 1));
                assert_eq!(status_get_hresult(status, 1), S_OK);
            }
            assert_eq!(&seg0_a, b"POOL_REUSE_DATA!");
            assert_eq!(&seg0_b, b"POOL_REUSE_DATA!");
            assert_eq!(seg1_a, src_mem);
            assert_eq!(seg1_b, src_mem);
            assert_eq!(
                ctx.wait_for_single_object(ev, 0),
                crate::kernel::WAIT_OBJECT_0
            );
        };

        // Warmup round spawns the bounded pool lazily.
        run_multi_segment(0);
        let pool = dstorage_worker_pool();
        let spawned_after_warmup = pool.spawned_worker_count();
        assert!(
            (2..=MAX_SUBMIT_WORKERS).contains(&spawned_after_warmup),
            "expected 2..={MAX_SUBMIT_WORKERS} workers, got {spawned_after_warmup}"
        );

        // 20 repeated multi-segment submits reuse the existing pool threads without unbounded growth.
        for round in 1..=20 {
            run_multi_segment(round);
        }
        let spawned_after_rounds = pool.spawned_worker_count();
        let total_spawned = pool.total_workers_spawned();
        assert!(
            spawned_after_rounds <= MAX_SUBMIT_WORKERS,
            "pool exceeded MAX_SUBMIT_WORKERS: {spawned_after_rounds}"
        );
        assert!(
            total_spawned <= MAX_SUBMIT_WORKERS,
            "pool spawned {total_spawned} cumulative threads across 42 segments (expected <= {MAX_SUBMIT_WORKERS})"
        );
        assert_eq!(
            fence_log.signals(),
            (1u64..=42).collect::<Vec<_>>(),
            "all 42 barrier fence signals must fire in exact submission order"
        );

        // Verify re-entrancy guard: simulating a nested Submit on a pool worker executes inline
        // instead of deadlocking on the bounded pool.
        struct ReentrancyGuard(bool);
        impl Drop for ReentrancyGuard {
            fn drop(&mut self) {
                IN_DSTORAGE_POOL_WORKER.with(|f| f.set(self.0));
            }
        }
        let prev_flag = IN_DSTORAGE_POOL_WORKER.with(|f| f.replace(true));
        let _reentry = ReentrancyGuard(prev_flag);
        let src_inline = [0x7Bu8; 16];
        let mut dst_inline_a = [0u8; 16];
        let mut dst_inline_b = [0u8; 16];
        let outcomes = execute_request_segment(
            vec![
                SegmentRequest::Xbox(dummy_mem_req(
                    DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
                    dst_inline_a.as_mut_ptr() as *mut c_void,
                    16,
                    src_inline.as_ptr() as *const c_void,
                    16,
                )),
                SegmentRequest::Xbox(dummy_mem_req(
                    DStorageRequestOptionsXbox::new(1, false, 0, 0, false, false),
                    dst_inline_b.as_mut_ptr() as *mut c_void,
                    16,
                    src_inline.as_ptr() as *const c_void,
                    16,
                )),
            ],
            Some(&ctx),
        );
        drop(_reentry);
        assert_eq!(outcomes.len(), 2);
        assert_eq!(dst_inline_a, src_inline);
        assert_eq!(dst_inline_b, src_inline);

        let _ = ctx.close_handle(ev);
        unsafe {
            assert_eq!(queue_release(queue), 0);
            assert_eq!(status_release(status), 0);
            assert_eq!(mock_fence_release(fence), 0);
            assert_eq!(file_release(file_ptr), 0);
        }
        let _ = std::fs::remove_dir_all(&temp_dir);
    }
}
