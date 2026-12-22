//! Clean-room Win64 COM `DirectStorage` HLE backed by [`nyxia_vfs::TitleVfs`].
//!
//! Implemented strictly from public Microsoft DirectStorage documentation.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use nyxia_vfs::{TitleVfs, VfsFileHandle};

use crate::exports::ExportRegistry;
use crate::gamecore::{
    PhysicalPageIoError, XMEM_PAGE_SIZE_DEFAULT, read_physical_pages, validate_physical_pages,
    write_physical_pages,
};
use crate::gdk::{E_FAIL, E_INVALIDARG, E_NOINTERFACE, E_POINTER, S_OK};
use crate::kernel::{KernelContext, translate_guest_path};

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

struct QueuedRequestXbox {
    req: DStorageRequestXbox,
    dst_pages: Option<Vec<u64>>,
    dst_page_offset: usize,
    src_pages: Option<Vec<u64>>,
    src_page_offset: usize,
    enqueue_error: Option<DStorageRequestResult>,
}

enum QueuedOp {
    Request(DStorageRequest),
    RequestXbox(QueuedRequestXbox),
    Status { array: usize, index: u32 },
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
    // SAFETY: `riid` is non-null and points to a 16-byte COM GUID.
    let iid = unsafe { *(riid as *const [u8; 16]) };
    let supported = match factory.flavor {
        FactoryFlavor::Windows => matches!(iid, IID_IUNKNOWN | IID_IDSTORAGE_FACTORY),
        FactoryFlavor::Xbox => matches!(
            iid,
            IID_IUNKNOWN
                | IID_IDSTORAGE_FACTORY_X
                | IID_IDSTORAGE_FACTORY_X1
                | IID_IDSTORAGE_FACTORY_X2
        ),
    };
    let hr = if supported {
        unsafe {
            factory_add_ref(this);
            *ppv = this;
        }
        S_OK
    } else {
        // SAFETY: `ppv` is non-null and writable.
        unsafe { *ppv = std::ptr::null_mut() };
        E_NOINTERFACE
    };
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
    _riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if this.is_null() {
        return E_INVALIDARG;
    }
    unsafe {
        file_add_ref(this);
        *ppv = this;
    }
    S_OK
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
    _riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if this.is_null() {
        return E_INVALIDARG;
    }
    unsafe {
        status_add_ref(this);
        *ppv = this;
    }
    S_OK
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
    _riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if this.is_null() {
        return E_INVALIDARG;
    }
    unsafe {
        queue_add_ref(this);
        *ppv = this;
    }
    S_OK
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

    if opts.bcpack_mode() == 0 && opts.swizzle_mode() == 0 {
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
    obj.pending
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(QueuedOp::RequestXbox(QueuedRequestXbox {
            req,
            dst_pages,
            dst_page_offset,
            src_pages,
            src_page_offset,
            enqueue_error,
        }));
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
    obj.pending
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(QueuedOp::Status {
            array: status_array as usize,
            index,
        });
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
    obj.pending
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(QueuedOp::SetEvent(handle as usize));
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
    // SAFETY: `dst.buffer` is non-null and writable for `dst.size` bytes.
    let dst_slice = unsafe { std::slice::from_raw_parts_mut(dst.buffer as *mut u8, dst_len) };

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
            match file
                .vfs
                .read_at(&file.handle, src.offset, &mut dst_slice[..read_len])
            {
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
            // SAFETY: `src.source` is valid for `copy_len` bytes.
            let src_slice =
                unsafe { std::slice::from_raw_parts(src.source as *const u8, copy_len) };
            dst_slice[..copy_len].copy_from_slice(src_slice);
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

fn execute_request_xbox(queued: &mut QueuedRequestXbox) -> DStorageRequestResult {
    if let Some(err) = queued.enqueue_error {
        return err;
    }
    let opts = queued.req.options;
    if opts.bcpack_mode() != 0 {
        return DStorageRequestResult::err(
            E_NOTIMPL,
            "bcpack_unsupported",
            u64::from(opts.bcpack_mode()),
        );
    }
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
    if !opts.zlib_decompress() && src_len > dst_len {
        return DStorageRequestResult::err(E_INVALIDARG, "src_gt_dst", src_len as u64);
    }

    let dst_is_phys = opts.destination_is_physical_pages();
    let src_is_phys = opts.source_is_physical_pages();
    let dst_io_len = if opts.zlib_decompress() {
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

    let req = &queued.req;

    if !dst_is_phys {
        // SAFETY: `destination.destination` is active when `!dst_is_phys`.
        let dst_ptr = unsafe { req.destination.destination };
        if dst_ptr.is_null() {
            return DStorageRequestResult::err(E_POINTER, "null_dst_ptr", 0);
        }
        // SAFETY: `dst_ptr` is non-null and writable for `dst_len` bytes.
        let dst_slice = unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut u8, dst_len) };

        if !src_is_phys && !opts.zlib_decompress() {
            return match opts.source_type() {
                0 => {
                    // SAFETY: `source.file` is active when `source_type == 0` and `!src_is_phys`.
                    let src = unsafe { req.source.file };
                    read_file_into_xbox(src, &mut dst_slice[..src_len])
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
                        // SAFETY: `src_ptr` is non-null and readable for `src_len` bytes.
                        let src_slice =
                            unsafe { std::slice::from_raw_parts(src_ptr as *const u8, src_len) };
                        dst_slice[..src_len].copy_from_slice(src_slice);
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
            let mut compressed = vec![0u8; src_len];
            if let Err(err) = read_physical_pages(src_pfns, queued.src_page_offset, &mut compressed)
            {
                return map_physical_io_error(err, false);
            }
            return match decompress_zlib_into(&compressed, dst_slice) {
                Ok(_) => DStorageRequestResult::OK,
                Err(hr) => DStorageRequestResult::err(hr, "zlib_decompress_failed", src_len as u64),
            };
        }

        // `!dst_is_phys && !src_is_phys && opts.zlib_decompress()`
        return match opts.source_type() {
            0 => {
                // SAFETY: `source.file` is active when `source_type == 0` and `!src_is_phys`.
                let src = unsafe { req.source.file };
                let mut compressed = vec![0u8; src_len];
                let read_res = read_file_into_xbox(src, &mut compressed);
                if read_res.hr != S_OK {
                    return read_res;
                }
                match decompress_zlib_into(&compressed, dst_slice) {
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
                let src_slice = if src_len == 0 {
                    &[]
                } else {
                    // SAFETY: `src_ptr` is non-null and readable for `src_len` bytes.
                    unsafe { std::slice::from_raw_parts(src_ptr as *const u8, src_len) }
                };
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
    let src_bytes: std::borrow::Cow<'_, [u8]> = if src_is_phys {
        let Some(src_pfns) = queued.src_pages.as_deref() else {
            return DStorageRequestResult::err(E_POINTER, "null_src_page_array", 0);
        };
        let mut buf = vec![0u8; src_len];
        if let Err(err) = read_physical_pages(src_pfns, queued.src_page_offset, &mut buf) {
            return map_physical_io_error(err, false);
        }
        std::borrow::Cow::Owned(buf)
    } else {
        match opts.source_type() {
            0 => {
                // SAFETY: `source.file` is active when `source_type == 0` and `!src_is_phys`.
                let src = unsafe { req.source.file };
                let mut buf = vec![0u8; src_len];
                let read_res = read_file_into_xbox(src, &mut buf);
                if read_res.hr != S_OK {
                    return read_res;
                }
                std::borrow::Cow::Owned(buf)
            }
            1 => {
                // SAFETY: `source.source` is active when `source_type == 1` and `!src_is_phys`.
                let src_ptr = unsafe { req.source.source };
                if src_len > 0 && src_ptr.is_null() {
                    return DStorageRequestResult::err(E_POINTER, "null_src_ptr", src_len as u64);
                }
                if src_len == 0 {
                    std::borrow::Cow::Borrowed(&[])
                } else {
                    // SAFETY: `src_ptr` is non-null and readable for `src_len` bytes.
                    std::borrow::Cow::Borrowed(unsafe {
                        std::slice::from_raw_parts(src_ptr as *const u8, src_len)
                    })
                }
            }
            _ => {
                return DStorageRequestResult::err(
                    E_INVALIDARG,
                    "invalid_source_type",
                    u64::from(opts.source_type()),
                );
            }
        }
    };

    if !opts.zlib_decompress() {
        return match write_physical_pages(dst_pfns, queued.dst_page_offset, &src_bytes) {
            Ok(()) => DStorageRequestResult::OK,
            Err(err) => map_physical_io_error(err, true),
        };
    }

    let mut decompressed = vec![0u8; dst_len];
    let written = match decompress_zlib_into(&src_bytes, &mut decompressed) {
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
    let mut ok_count = 0usize;
    let mut fail_count = 0usize;
    let mut first_hr = S_OK;
    let mut batch_hr = S_OK;
    for op in ops {
        match op {
            QueuedOp::Request(req) => {
                let hr = execute_request(&req);
                if hr == S_OK {
                    ok_count += 1;
                } else {
                    fail_count += 1;
                    if first_hr == S_OK {
                        first_hr = hr;
                    }
                    if batch_hr == S_OK {
                        batch_hr = hr;
                    }
                    record_request_failure(obj, hr, req.cancellation_tag);
                }
            }
            QueuedOp::RequestXbox(mut req) => {
                let res = execute_request_xbox(&mut req);
                if res.hr == S_OK {
                    ok_count += 1;
                } else {
                    fail_count += 1;
                    if first_hr == S_OK {
                        first_hr = res.hr;
                    }
                    if batch_hr == S_OK {
                        batch_hr = res.hr;
                    }
                    let trace_cat = if res.reason == "bcpack_unsupported" {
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
                            "IDStorageQueueX::RequestFailed(this={:#x}, hr={:#x}, reason={}, detail={:#x}, opts={:#x}, zlib={}, bcpack={}, dst_phys={dst_phys}, src_phys={src_phys}, dst_size={}, src_size={}, dst_page_off={:#x}, dst_pfn_count={dst_pfn_count}, first_dst_pfn={first_dst_pfn:#x}, last_dst_pfn={last_dst_pfn:#x}",
                            this as usize,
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
            QueuedOp::Status { array, index } => {
                if array != 0 {
                    // SAFETY: `array` is a live `DStorageStatusArrayObject`.
                    let arr = unsafe { &*(array as *const DStorageStatusArrayObject) };
                    let mut guard = arr.entries.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(slot) = guard.get_mut(index as usize) {
                        slot.complete = true;
                        slot.hresult = batch_hr;
                    }
                }
                batch_hr = S_OK;
            }
            QueuedOp::SetEvent(handle) => {
                if let Some(ctx) = KernelContext::current() {
                    let _ = ctx.set_event(handle as u64);
                }
            }
        }
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "IDStorageQueue::Submit(this={:#x}, ops={op_count}, ok={ok_count}, fail={fail_count}, first_hr={first_hr:#x})",
            this as usize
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
        _ => true,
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
    obj.closed.store(true, Ordering::Release);
    obj.pending
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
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
        }
    }

    #[test]
    fn execute_request_xbox_classifies_failures_and_preserves_hresults() {
        let src = [0x11u8; 64];
        let mut dst = [0u8; 64];

        // BCPack unsupported (takes precedence over swizzle for separate trace budget).
        let mut bcpack = dummy_mem_req(
            DStorageRequestOptionsXbox::new(1, false, 3, 2, false, false),
            dst.as_mut_ptr() as *mut c_void,
            dst.len() as u32,
            src.as_ptr() as *const c_void,
            src.len() as u32,
        );
        assert_eq!(
            execute_request_xbox(&mut bcpack),
            DStorageRequestResult::err(E_NOTIMPL, "bcpack_unsupported", 3)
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
            execute_request_xbox(&mut swizzle),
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
            execute_request_xbox(&mut too_large),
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
            execute_request_xbox(&mut zero_dst),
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
            execute_request_xbox(&mut src_gt_dst),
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
            execute_request_xbox(&mut null_dst),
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
            execute_request_xbox(&mut null_src),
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
            execute_request_xbox(&mut bad_zlib),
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
        };
        assert_eq!(
            execute_request_xbox(&mut bad_dst_pfn),
            DStorageRequestResult::err(E_INVALIDARG, "dst_invalid_pfn", 0xBAD0_0010)
        );

        let mut dst_oob = QueuedRequestXbox {
            dst_pages: Some(Vec::new()),
            ..bad_dst_pfn
        };
        assert_eq!(
            execute_request_xbox(&mut dst_oob),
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
        };
        assert_eq!(
            execute_request_xbox(&mut closed_req),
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
            execute_request_xbox(&mut eof_req),
            DStorageRequestResult::err(E_HANDLE_EOF, "src_eof", 16)
        );
        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn status_get_hresult_traces_failures_only_and_respects_cap() {
        let _lock = crate::trace::lock_trace_for_test();
        let prev = crate::trace::hle_trace_stderr_enabled();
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

        // Tracing disabled: failing GetHResult stays silent and consumes no budget.
        crate::trace::set_hle_trace_stderr(false);
        // SAFETY: `raw` is a live `DStorageStatusArrayObject`.
        assert_eq!(unsafe { status_get_hresult(raw, 1) }, E_NOTIMPL);
        assert!(crate::trace::recent_hle_calls(16).is_empty());

        // Tracing enabled: S_OK is silent; failing entries log (this, index, hr).
        crate::trace::set_hle_trace_stderr(true);
        // SAFETY: `raw` is a live `DStorageStatusArrayObject`.
        assert_eq!(unsafe { status_get_hresult(raw, 0) }, S_OK);
        assert!(crate::trace::recent_hle_calls(16).is_empty());

        // SAFETY: `raw` is a live `DStorageStatusArrayObject`.
        assert_eq!(unsafe { status_get_hresult(raw, 1) }, E_NOTIMPL);
        // Out-of-range index returns E_INVALIDARG (< 0) and is traced.
        assert_eq!(unsafe { status_get_hresult(raw, 9) }, E_INVALIDARG);

        let entries = crate::trace::recent_hle_calls(16);
        assert_eq!(entries.len(), 2);
        let expected_this = format!("this={:#x}", raw as usize);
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
        let capped = crate::trace::recent_hle_calls(crate::trace::HLE_TRACE_CAPACITY);
        assert_eq!(
            capped.len(),
            crate::trace::HLE_DSTORAGE_STATUS_ERROR_TRACE_LIMIT
        );

        // SAFETY: `raw` was created via `Box::into_raw` with refcount 1.
        assert_eq!(unsafe { status_release(raw) }, 0);
        crate::trace::clear_hle_trace();
        crate::trace::set_hle_trace_stderr(prev);
    }
}
