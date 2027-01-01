//! DirectStorage request execution, guest virtual pinning, and decompression dispatch.

use std::cell::RefCell;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use crate::bcpack::{BcPackError, BcPackMode, BcPackTableSet, BcPackTables};
use crate::gamecore::{
    PhysicalPageIoError, XMEM_PAGE_SIZE_DEFAULT, read_physical_pages, write_physical_pages,
};
use crate::gdk::{E_FAIL, E_INVALIDARG, E_POINTER, S_OK};
use crate::kernel::{KernelContext, VirtualRangePin};

use super::abi::{
    DSTORAGE_REQUEST_DESTINATION_MEMORY, DSTORAGE_REQUEST_SOURCE_FILE,
    DSTORAGE_REQUEST_SOURCE_MEMORY, DStorageRequest, DStorageRequestSourceFileXbox, E_HANDLE_EOF,
    E_NOTIMPL, MAX_DSTORAGE_REQUEST_BYTES,
};
use super::notify::{notify_guest_write, notify_physical_write};
use super::queue::{DStorageFileObject, DStorageRequestResult, QueuedRequestXbox};
use super::telemetry::{DStorageDecompressKind, record_decompress_duration};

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

pub(super) fn snapshot_page_array(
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

pub(super) fn map_physical_io_error(
    err: PhysicalPageIoError,
    is_dst: bool,
) -> DStorageRequestResult {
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

pub(super) fn execute_request(req: &DStorageRequest) -> i32 {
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
            let _writing = nyxia_os::write_track::host_write(dst.buffer as usize, read_len);
            match file.vfs.read_at(&file.handle, src.offset, dst_slice) {
                Ok(n) if n == read_len => {
                    notify_guest_write(dst.buffer as u64, read_len);
                    S_OK
                }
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
            notify_guest_write(dst.buffer as u64, copy_len);
            S_OK
        }
        _ => E_INVALIDARG,
    }
}

pub(super) fn decompress_zlib_into(
    compressed: &[u8],
    dst: &mut [u8],
    scratch_zlib: &mut Option<flate2::Decompress>,
) -> Result<usize, i32> {
    struct ZlibTimerGuard(std::time::Instant);
    impl Drop for ZlibTimerGuard {
        fn drop(&mut self) {
            record_decompress_duration(DStorageDecompressKind::Zlib, self.0.elapsed());
        }
    }
    let _timer = ZlibTimerGuard(std::time::Instant::now());

    if compressed.is_empty() {
        return Err(E_FAIL);
    }

    let decomp = match scratch_zlib {
        Some(d) => {
            d.reset(true);
            d
        }
        None => scratch_zlib.insert(flate2::Decompress::new(true)),
    };

    let mut in_pos = 0usize;
    let mut out_pos = 0usize;
    loop {
        let before_in = decomp.total_in();
        let before_out = decomp.total_out();
        let status = decomp
            .decompress(
                &compressed[in_pos..],
                &mut dst[out_pos..],
                flate2::FlushDecompress::Finish,
            )
            .map_err(|_| E_FAIL)?;
        let consumed = (decomp.total_in() - before_in) as usize;
        let produced = (decomp.total_out() - before_out) as usize;
        in_pos += consumed;
        out_pos += produced;

        match status {
            flate2::Status::StreamEnd => return Ok(out_pos),
            flate2::Status::Ok | flate2::Status::BufError => {
                if out_pos == dst.len() {
                    // Output buffer is full, but `StreamEnd` was not yet reported.
                    // Probe with a 1-byte scratch buffer so zlib finishes validating the
                    // 4-byte Adler-32 trailer (if the stream actually ends at `dst.len()`)
                    // and rejects streams whose decompressed length exceeds `dst.len()`.
                    let mut extra = [0u8; 1];
                    let probe_in = decomp.total_in();
                    let probe_out = decomp.total_out();
                    let probe_status = decomp
                        .decompress(
                            &compressed[in_pos..],
                            &mut extra,
                            flate2::FlushDecompress::Finish,
                        )
                        .map_err(|_| E_FAIL)?;
                    let probe_consumed = (decomp.total_in() - probe_in) as usize;
                    let probe_produced = (decomp.total_out() - probe_out) as usize;
                    if probe_produced > 0 {
                        return Err(E_FAIL);
                    }
                    in_pos += probe_consumed;
                    match probe_status {
                        flate2::Status::StreamEnd => return Ok(out_pos),
                        flate2::Status::Ok if probe_consumed > 0 => continue,
                        flate2::Status::Ok | flate2::Status::BufError => return Err(E_FAIL),
                    }
                }
                if status == flate2::Status::BufError || (consumed == 0 && produced == 0) {
                    return Err(E_FAIL);
                }
            }
        }
    }
}

/// Unpack `compressed` into `staging` and copy the result to `dst_ptr` once it is complete.
///
/// The destination is live title memory: other threads may write to it while the request runs.
/// zlib reads its own output back, for matches and for the checksum, so unpacking in place would
/// turn such a write into wrong bytes and a failed request.
///
/// # Safety
/// `[dst_ptr, dst_ptr + dst_len)` must be committed, writable and pinned for the call.
unsafe fn unpack_zlib_to_virtual(
    compressed: &[u8],
    dst_ptr: *mut u8,
    dst_len: usize,
    staging: &mut Vec<u8>,
    zlib: &mut Option<flate2::Decompress>,
) -> DStorageRequestResult {
    if compressed.is_empty() {
        // Nothing to unpack, so no buffer for it either.
        return DStorageRequestResult::err(E_FAIL, "zlib_decompress_failed", 0);
    }
    let unpacked = ensure_scratch_len(staging, dst_len);
    match decompress_zlib_into(compressed, unpacked, zlib) {
        Ok(written) => {
            // SAFETY: `written <= dst_len`, the caller vouches for the destination, and `staging`
            // is host memory of its own.
            unsafe { std::ptr::copy_nonoverlapping(unpacked.as_ptr(), dst_ptr, written) };
            notify_guest_write(dst_ptr as u64, written);
            DStorageRequestResult::OK
        }
        Err(hr) => {
            DStorageRequestResult::err(hr, "zlib_decompress_failed", compressed.len() as u64)
        }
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
    let _writing = nyxia_os::write_track::host_write(dst.as_mut_ptr() as usize, dst.len());
    match file.vfs.read_at(&file.handle, src.file_offset, dst) {
        Ok(n) if n == dst.len() => DStorageRequestResult::OK,
        Ok(n) => DStorageRequestResult::err(E_HANDLE_EOF, "src_eof", n as u64),
        Err(_) => DStorageRequestResult::err(E_FAIL, "src_read_failed", 0),
    }
}

pub(super) fn range_touches_tracked_virtual_allocation(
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
pub(super) fn pin_virtual_buffer(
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

/// Maximum per-buffer capacity retained in thread-local DirectStorage scratch
/// after a request finishes (prevents one-off giant requests from pinning RAM).
const MAX_RETAINED_SCRATCH_BYTES: usize = 16 * 1024 * 1024;

#[derive(Default)]
pub(super) struct DStorageScratch {
    src: Vec<u8>,
    dst: Vec<u8>,
    pub(super) zlib: Option<flate2::Decompress>,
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

pub(super) fn with_thread_scratch<R>(f: impl FnOnce(&mut DStorageScratch) -> R) -> R {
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
    let bcpack_started = std::time::Instant::now();
    let bcpack_res =
        crate::bcpack::decompress_with_tables(mode, src_pinned.bytes, decompressed, tables);
    record_decompress_duration(DStorageDecompressKind::BcPack, bcpack_started.elapsed());
    match bcpack_res {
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
            Ok(()) => {
                notify_physical_write(dst_pfns, queued.dst_page_offset, decompressed.len());
                DStorageRequestResult::OK
            }
            Err(err) => map_physical_io_error(err, true),
        }
    } else {
        // SAFETY: `_dst_pin` guarantees `[dst_ptr, dst_ptr + dst_len)` is committed, writable,
        // and pinned for this write (or verified host memory in untracked tests).
        let dst_slice = unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut u8, dst_len) };
        dst_slice.copy_from_slice(decompressed);
        notify_guest_write(dst_ptr as u64, dst_len);
        DStorageRequestResult::OK
    }
}

pub(super) fn execute_request_xbox(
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
    super::page_lists::take_for_request(queued);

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
                    let res = read_file_into_xbox(src, dst_slice);
                    if res.hr == S_OK {
                        notify_guest_write(dst_ptr as u64, src_len);
                    }
                    res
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
                        notify_guest_write(dst_ptr as u64, src_len);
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
                // SAFETY: `_dst_pin` guarantees `[dst_ptr, dst_ptr + dst_len)` is committed,
                // writable, and pinned for this call (physical page storage is disjoint from
                // guest VA).
                let dst_slice =
                    unsafe { std::slice::from_raw_parts_mut(dst_ptr as *mut u8, dst_len) };
                return match read_physical_pages(
                    src_pfns,
                    queued.src_page_offset,
                    &mut dst_slice[..src_len],
                ) {
                    Ok(()) => {
                        notify_guest_write(dst_ptr as u64, src_len);
                        DStorageRequestResult::OK
                    }
                    Err(err) => map_physical_io_error(err, false),
                };
            }
            let compressed = ensure_scratch_len(&mut scratch.src, src_len);
            if let Err(err) = read_physical_pages(src_pfns, queued.src_page_offset, compressed) {
                return map_physical_io_error(err, false);
            }
            // SAFETY: `_dst_pin` keeps the destination committed, writable and pinned.
            return unsafe {
                unpack_zlib_to_virtual(
                    compressed,
                    dst_ptr as *mut u8,
                    dst_len,
                    &mut scratch.dst,
                    &mut scratch.zlib,
                )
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
                // SAFETY: `_dst_pin` keeps the destination committed, writable and pinned.
                unsafe {
                    unpack_zlib_to_virtual(
                        compressed,
                        dst_ptr as *mut u8,
                        dst_len,
                        &mut scratch.dst,
                        &mut scratch.zlib,
                    )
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
                // SAFETY: `_dst_pin` keeps the destination committed, writable and pinned.
                unsafe {
                    unpack_zlib_to_virtual(
                        src_slice,
                        dst_ptr as *mut u8,
                        dst_len,
                        &mut scratch.dst,
                        &mut scratch.zlib,
                    )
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
            Ok(()) => {
                notify_physical_write(dst_pfns, queued.dst_page_offset, src_pinned.bytes.len());
                DStorageRequestResult::OK
            }
            Err(err) => map_physical_io_error(err, true),
        };
    }

    let decompressed = ensure_scratch_len(&mut scratch.dst, dst_len);
    let written = match decompress_zlib_into(src_pinned.bytes, decompressed, &mut scratch.zlib) {
        Ok(n) => n,
        Err(hr) => return DStorageRequestResult::err(hr, "zlib_decompress_failed", src_len as u64),
    };
    match write_physical_pages(dst_pfns, queued.dst_page_offset, &decompressed[..written]) {
        Ok(()) => {
            notify_physical_write(dst_pfns, queued.dst_page_offset, written);
            DStorageRequestResult::OK
        }
        Err(err) => map_physical_io_error(err, true),
    }
}
