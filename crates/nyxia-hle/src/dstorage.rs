//! Clean-room Win64 COM `DirectStorage` HLE backed by [`nyxia_vfs::TitleVfs`].
//!
//! Implemented strictly from public Microsoft DirectStorage documentation.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use nyxia_vfs::{TitleVfs, VfsFileHandle};

use crate::exports::ExportRegistry;
use crate::gdk::{E_FAIL, E_INVALIDARG, E_POINTER, S_OK};
use crate::kernel::{KernelContext, translate_guest_path};

/// `E_NOTIMPL` (`0x80004001`).
pub const E_NOTIMPL: i32 = 0x8000_4001u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_FILE_NOT_FOUND)` (`0x80070002`).
pub const E_FILE_NOT_FOUND: i32 = 0x8007_0002u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_HANDLE_EOF)` (`0x80070026`).
pub const E_HANDLE_EOF: i32 = 0x8007_0026u32 as i32;
/// `DSTORAGE_REQUEST_SOURCE_FILE` (`0`).
pub const DSTORAGE_REQUEST_SOURCE_FILE: u32 = 0;
/// `DSTORAGE_REQUEST_SOURCE_MEMORY` (`1`).
pub const DSTORAGE_REQUEST_SOURCE_MEMORY: u32 = 1;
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

/// Public `DSTORAGE_QUEUE_DESC` (`#[repr(C)]`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DStorageQueueDesc {
    /// Source type (`DSTORAGE_REQUEST_SOURCE_FILE` or `DSTORAGE_REQUEST_SOURCE_MEMORY`).
    pub source_type: u32,
    /// Maximum number of requests the queue can hold.
    pub capacity: u16,
    /// Queue priority (`DSTORAGE_PRIORITY`).
    pub priority: i8,
    /// Padding byte.
    pub _pad: u8,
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
            _pad: 0,
            name: std::ptr::null(),
            device: std::ptr::null_mut(),
        }
    }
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
    pub const fn new(source_type: u32, destination_type: u32, compression_format: u32) -> Self {
        let lo = (compression_format as u64) & 0xFF;
        let hi = ((source_type as u64) & 0x1) | (((destination_type as u64) & 0x7F) << 1);
        Self { words: [lo, hi] }
    }

    /// Extract `CompressionFormat` (`0` = None).
    #[must_use]
    pub const fn compression_format(self) -> u32 {
        (self.words[0] & 0xFF) as u32
    }

    /// Extract `SourceType` bit (`0` = File, `1` = Memory).
    #[must_use]
    pub const fn source_type(self) -> u32 {
        (self.words[1] & 0x1) as u32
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

/// Public `DSTORAGE_QUEUE_INFO` (`#[repr(C)]`).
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

/// COM vtable for `IDStorageFactory`.
#[repr(C)]
pub struct IDStorageFactoryVtbl {
    /// `IUnknown::QueryInterface`.
    pub query_interface:
        unsafe extern "win64" fn(this: *mut c_void, riid: *const u8, ppv: *mut *mut c_void) -> i32,
    /// `IUnknown::AddRef`.
    pub add_ref: unsafe extern "win64" fn(this: *mut c_void) -> u32,
    /// `IUnknown::Release`.
    pub release: unsafe extern "win64" fn(this: *mut c_void) -> u32,
    /// `IDStorageFactory::CreateQueue`.
    pub create_queue: unsafe extern "win64" fn(
        this: *mut c_void,
        desc: *const DStorageQueueDesc,
        riid: *const u8,
        ppv: *mut *mut c_void,
    ) -> i32,
    /// `IDStorageFactory::OpenFile`.
    pub open_file: unsafe extern "win64" fn(
        this: *mut c_void,
        path: *const u16,
        riid: *const u8,
        ppv: *mut *mut c_void,
    ) -> i32,
    /// `IDStorageFactory::CreateStatusArray`.
    pub create_status_array: unsafe extern "win64" fn(
        this: *mut c_void,
        capacity: u32,
        name: *const u8,
        riid: *const u8,
        ppv: *mut *mut c_void,
    ) -> i32,
    /// `IDStorageFactory::SetDebugFlags`.
    pub set_debug_flags: unsafe extern "win64" fn(this: *mut c_void, flags: u32),
    /// `IDStorageFactory::SetStagingBufferSize`.
    pub set_staging_buffer_size: unsafe extern "win64" fn(this: *mut c_void, size: u32) -> i32,
}

/// COM vtable for `IDStorageFile`.
#[repr(C)]
pub struct IDStorageFileVtbl {
    /// `IUnknown::QueryInterface`.
    pub query_interface:
        unsafe extern "win64" fn(this: *mut c_void, riid: *const u8, ppv: *mut *mut c_void) -> i32,
    /// `IUnknown::AddRef`.
    pub add_ref: unsafe extern "win64" fn(this: *mut c_void) -> u32,
    /// `IUnknown::Release`.
    pub release: unsafe extern "win64" fn(this: *mut c_void) -> u32,
    /// `IDStorageFile::Close`.
    pub close: unsafe extern "win64" fn(this: *mut c_void),
    /// `IDStorageFile::GetFileInformation`.
    pub get_file_information:
        unsafe extern "win64" fn(this: *mut c_void, info: *mut ByHandleFileInformation) -> i32,
}

/// COM vtable for `IDStorageQueue`.
#[repr(C)]
pub struct IDStorageQueueVtbl {
    /// `IUnknown::QueryInterface`.
    pub query_interface:
        unsafe extern "win64" fn(this: *mut c_void, riid: *const u8, ppv: *mut *mut c_void) -> i32,
    /// `IUnknown::AddRef`.
    pub add_ref: unsafe extern "win64" fn(this: *mut c_void) -> u32,
    /// `IUnknown::Release`.
    pub release: unsafe extern "win64" fn(this: *mut c_void) -> u32,
    /// `IDStorageQueue::EnqueueRequest`.
    pub enqueue_request:
        unsafe extern "win64" fn(this: *mut c_void, request: *const DStorageRequest),
    /// `IDStorageQueue::EnqueueStatus`.
    pub enqueue_status:
        unsafe extern "win64" fn(this: *mut c_void, status_array: *mut c_void, index: u32),
    /// `IDStorageQueue::EnqueueSignal`.
    pub enqueue_signal: unsafe extern "win64" fn(this: *mut c_void, fence: *mut c_void, value: u64),
    /// `IDStorageQueue::EnqueueSetEvent`.
    pub enqueue_set_event: unsafe extern "win64" fn(this: *mut c_void, handle: *mut c_void),
    /// `IDStorageQueue::Submit`.
    pub submit: unsafe extern "win64" fn(this: *mut c_void),
    /// `IDStorageQueue::CancelRequestsWithTag`.
    pub cancel_requests_with_tag:
        unsafe extern "win64" fn(this: *mut c_void, mask: u64, value: u64),
    /// `IDStorageQueue::Close`.
    pub close: unsafe extern "win64" fn(this: *mut c_void),
    /// `IDStorageQueue::RetrieveErrorRecord`.
    pub retrieve_error_record:
        unsafe extern "win64" fn(this: *mut c_void, record: *mut DStorageErrorRecord),
    /// `IDStorageQueue::Query`.
    pub query: unsafe extern "win64" fn(this: *mut c_void, info: *mut DStorageQueueInfo),
}

/// COM vtable for `IDStorageStatusArray`.
#[repr(C)]
pub struct IDStorageStatusArrayVtbl {
    /// `IUnknown::QueryInterface`.
    pub query_interface:
        unsafe extern "win64" fn(this: *mut c_void, riid: *const u8, ppv: *mut *mut c_void) -> i32,
    /// `IUnknown::AddRef`.
    pub add_ref: unsafe extern "win64" fn(this: *mut c_void) -> u32,
    /// `IUnknown::Release`.
    pub release: unsafe extern "win64" fn(this: *mut c_void) -> u32,
    /// `IDStorageStatusArray::IsComplete`.
    pub is_complete: unsafe extern "win64" fn(this: *mut c_void, index: u32) -> bool,
    /// `IDStorageStatusArray::GetHResult`.
    pub get_hresult: unsafe extern "win64" fn(this: *mut c_void, index: u32) -> i32,
}

#[repr(C)]
struct DStorageFactoryObject {
    lp_vtbl: *const IDStorageFactoryVtbl,
    refcount: AtomicU32,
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

#[derive(Clone, Copy)]
enum QueuedOp {
    Request(DStorageRequest),
    Status { array: usize, index: u32 },
    SetEvent(usize),
}

#[repr(C)]
struct DStorageQueueObject {
    lp_vtbl: *const IDStorageQueueVtbl,
    refcount: AtomicU32,
    desc: DStorageQueueDesc,
    closed: AtomicBool,
    pending: Mutex<Vec<QueuedOp>>,
    error_record: Mutex<DStorageErrorRecord>,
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

unsafe extern "win64" fn factory_query_interface(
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
        factory_add_ref(this);
        *ppv = this;
    }
    S_OK
}

unsafe extern "win64" fn factory_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const DStorageFactoryObject) };
    obj.refcount.fetch_add(1, Ordering::AcqRel) + 1
}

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

unsafe extern "win64" fn factory_create_queue(
    this: *mut c_void,
    desc: *const DStorageQueueDesc,
    _riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if this.is_null() || desc.is_null() || ppv.is_null() {
        return E_POINTER;
    }
    // SAFETY: `desc` is non-null and readable.
    let q_desc = unsafe { *desc };
    let queue = Box::new(DStorageQueueObject {
        lp_vtbl: dstorage_queue_vtbl(),
        refcount: AtomicU32::new(1),
        desc: q_desc,
        closed: AtomicBool::new(false),
        pending: Mutex::new(Vec::new()),
        error_record: Mutex::new(DStorageErrorRecord::default()),
    });
    // SAFETY: `ppv` is non-null and writable.
    unsafe {
        *ppv = Box::into_raw(queue) as *mut c_void;
    }
    S_OK
}

unsafe extern "win64" fn factory_open_file(
    this: *mut c_void,
    path: *const u16,
    _riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if this.is_null() || path.is_null() || ppv.is_null() {
        return E_POINTER;
    }
    // SAFETY: `this` is a valid `DStorageFactoryObject`.
    let factory = unsafe { &*(this as *const DStorageFactoryObject) };
    let Some(raw_path) = (unsafe { read_utf16_z(path) }) else {
        return E_INVALIDARG;
    };
    let Ok(norm_path) = translate_guest_path(&raw_path) else {
        return E_FILE_NOT_FOUND;
    };
    let Ok(handle) = factory.vfs.open(&norm_path) else {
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
    // SAFETY: `ppv` is non-null and writable.
    unsafe {
        *ppv = Box::into_raw(file) as *mut c_void;
    }
    S_OK
}

unsafe extern "win64" fn factory_create_status_array(
    _this: *mut c_void,
    capacity: u32,
    _name: *const u8,
    _riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    if capacity == 0 {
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
    // SAFETY: `ppv` is non-null and writable.
    unsafe {
        *ppv = Box::into_raw(arr) as *mut c_void;
    }
    S_OK
}

unsafe extern "win64" fn factory_set_debug_flags(_this: *mut c_void, _flags: u32) {}

unsafe extern "win64" fn factory_set_staging_buffer_size(_this: *mut c_void, _size: u32) -> i32 {
    S_OK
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

// ============================================================================
// IDStorageFile
// ============================================================================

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

unsafe extern "win64" fn file_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const DStorageFileObject) };
    obj.refcount.fetch_add(1, Ordering::AcqRel) + 1
}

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

unsafe extern "win64" fn file_close(this: *mut c_void) {
    if this.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const DStorageFileObject) };
    obj.closed.store(true, Ordering::Release);
}

unsafe extern "win64" fn file_get_file_information(
    this: *mut c_void,
    info: *mut ByHandleFileInformation,
) -> i32 {
    if this.is_null() || info.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const DStorageFileObject) };
    if obj.closed.load(Ordering::Acquire) {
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
    S_OK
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

unsafe extern "win64" fn status_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const DStorageStatusArrayObject) };
    obj.refcount.fetch_add(1, Ordering::AcqRel) + 1
}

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

unsafe extern "win64" fn status_is_complete(this: *mut c_void, index: u32) -> bool {
    if this.is_null() {
        return false;
    }
    let obj = unsafe { &*(this as *const DStorageStatusArrayObject) };
    let guard = obj.entries.lock().unwrap_or_else(|e| e.into_inner());
    guard.get(index as usize).is_some_and(|e| e.complete)
}

unsafe extern "win64" fn status_get_hresult(this: *mut c_void, index: u32) -> i32 {
    if this.is_null() {
        return E_POINTER;
    }
    let obj = unsafe { &*(this as *const DStorageStatusArrayObject) };
    let guard = obj.entries.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .get(index as usize)
        .map_or(E_INVALIDARG, |e| e.hresult)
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

unsafe extern "win64" fn queue_add_ref(this: *mut c_void) -> u32 {
    if this.is_null() {
        return 0;
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    obj.refcount.fetch_add(1, Ordering::AcqRel) + 1
}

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
    obj.pending
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(QueuedOp::Request(req));
}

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
    obj.pending
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(QueuedOp::Status {
            array: status_array as usize,
            index,
        });
}

unsafe extern "win64" fn queue_enqueue_signal(
    _this: *mut c_void,
    _fence: *mut c_void,
    _value: u64,
) {
}

unsafe extern "win64" fn queue_enqueue_set_event(this: *mut c_void, handle: *mut c_void) {
    if this.is_null() || handle.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    if obj.closed.load(Ordering::Acquire) {
        return;
    }
    obj.pending
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(QueuedOp::SetEvent(handle as usize));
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

    let mut batch_hr = S_OK;
    for op in ops {
        match op {
            QueuedOp::Request(req) => {
                let hr = execute_request(&req);
                if hr != S_OK {
                    if batch_hr == S_OK {
                        batch_hr = hr;
                    }
                    let mut err = obj.error_record.lock().unwrap_or_else(|e| e.into_inner());
                    if err.failure_count == 0 {
                        err.first_failure_hresult = hr;
                        err.first_failure_command_type = 0;
                        err.failed_request_tag = req.cancellation_tag;
                    }
                    err.failure_count = err.failure_count.saturating_add(1);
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
}

unsafe extern "win64" fn queue_cancel_requests_with_tag(this: *mut c_void, mask: u64, value: u64) {
    if this.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    let mut guard = obj.pending.lock().unwrap_or_else(|e| e.into_inner());
    guard.retain(|op| match op {
        QueuedOp::Request(req) => (req.cancellation_tag & mask) != value,
        _ => true,
    });
}

unsafe extern "win64" fn queue_close(this: *mut c_void) {
    if this.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    obj.closed.store(true, Ordering::Release);
    obj.pending
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clear();
}

unsafe extern "win64" fn queue_retrieve_error_record(
    this: *mut c_void,
    record: *mut DStorageErrorRecord,
) {
    if this.is_null() || record.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    let mut err = obj.error_record.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: `record` is non-null and writable.
    unsafe {
        *record = *err;
    }
    *err = DStorageErrorRecord::default();
}

unsafe extern "win64" fn queue_query(this: *mut c_void, info: *mut DStorageQueueInfo) {
    if this.is_null() || info.is_null() {
        return;
    }
    let obj = unsafe { &*(this as *const DStorageQueueObject) };
    let pending_len = obj.pending.lock().unwrap_or_else(|e| e.into_inner()).len();
    let empty = obj.desc.capacity.saturating_sub(pending_len as u16);
    let out = DStorageQueueInfo {
        desc: obj.desc,
        empty_slot_count: empty,
        request_count_until_auto_submit: obj.desc.capacity,
    };
    // SAFETY: `info` is non-null and writable.
    unsafe {
        *info = out;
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

// ============================================================================
// DLL Exports
// ============================================================================

/// `DStorageSetConfiguration(configuration) -> HRESULT`.
pub extern "win64" fn win64_dstorage_set_configuration(
    _configuration: *const DStorageConfiguration,
) -> i32 {
    S_OK
}

/// `DStorageGetFactory(riid, ppv) -> HRESULT`.
///
/// # Safety
///
/// `ppv` must be a valid writable pointer to receive the `IDStorageFactory*` interface.
pub unsafe extern "win64" fn win64_dstorage_get_factory(
    _riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        crate::trace::record_hle_call(format!("DStorageGetFactory(ppv=0x0) -> {E_POINTER:#x}"));
        return E_POINTER;
    }
    let Some(ctx) = KernelContext::current() else {
        crate::trace::record_hle_call(format!(
            "DStorageGetFactory(ppv={:#x}) -> {E_FAIL:#x}",
            ppv as usize
        ));
        return E_FAIL;
    };
    let factory = Box::new(DStorageFactoryObject {
        lp_vtbl: dstorage_factory_vtbl(),
        refcount: AtomicU32::new(1),
        vfs: Arc::clone(ctx.vfs()),
    });
    // SAFETY: `ppv` is non-null and writable.
    let ptr = Box::into_raw(factory) as *mut c_void;
    unsafe {
        *ppv = ptr;
    }
    crate::trace::record_hle_call(format!(
        "DStorageGetFactory(ppv={:#x}) -> S_OK ({:#x})",
        ppv as usize, ptr as usize
    ));
    S_OK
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
