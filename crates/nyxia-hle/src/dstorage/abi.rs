//! DirectStorage Win64 COM IIDs, constants, ABI structures, and vtable layouts.

use std::ffi::c_void;

use crate::gdk::{E_INVALIDARG, E_NOINTERFACE, E_POINTER, S_OK};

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
pub(super) const MAX_DSTORAGE_REQUEST_BYTES: usize = 512 * 1024 * 1024;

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
