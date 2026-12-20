//! Clean-room Xbox hardware audio / DSP HLE (`acphal.dll`, `xapu.dll`, `chad.dll`).
//!
//! Implemented strictly from public Xbox GDK audio/APU documentation.
//! `acphal` provides a clean-room APU heap manager (`ApuCreateHeap`,
//! `ApuAlloc`, `ApuFree`, `ApuIsVirtualAddressValid`, `ApuMapVirtualAddress`,
//! `ApuMapApuAddress`) and shape context allocation
//! (`AcpHalAllocateShapeContexts`, `AcpHalReleaseShapeContexts`). `xapu`
//! provides a clean-room opaque session lifecycle (`XApuConnect`,
//! `XApuDisconnect`, `XApuEnqueueCommand`, `XApuGetResultCount`,
//! `XApuDequeueResult`). Unmodeled hardware/COM interfaces (`AcpHalCreate`,
//! `chad`) return honest `E_NOTIMPL` (`0x8000_4001`) and zero out-ptrs.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::{LazyLock, Mutex};

use crate::dstorage::E_NOTIMPL;
use crate::exports::ExportRegistry;
use crate::gdk::{E_INVALIDARG, E_POINTER, S_OK};
use crate::kernel::KernelContext;

const S_FALSE: i32 = 1;
const E_OUTOFMEMORY: i32 = 0x8007_000Eu32 as i32;
const APU_BASE_ADDR: u32 = 0x4000_0000;

/// Number of ACP shape context slots in [`AcpHalShapeContexts`].
pub const SHAPE_CONTEXT_TYPE_COUNT: usize = 6;
/// Maximum allowed context count per shape slot.
pub const MAX_SHAPE_CONTEXT_COUNT: u32 = 65_536;
/// Stride in bytes allocated per ACP shape context entry.
pub const SHAPE_CONTEXT_STRIDE_BYTES: usize = 256;
/// Alignment in bytes for each ACP shape context array.
pub const SHAPE_CONTEXT_ALIGN_BYTES: usize = 64;
/// `XApuConnectInputParameters::options` bit requesting `result_ready_event`.
pub const XAPU_CONNECT_OPTION_ENABLE_RESULT_READY_EVENT: u32 = 0x8;

/// Public Xbox GDK `AcpHalShapeContexts` layout (`acphal.dll`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct AcpHalShapeContexts {
    /// Requested context counts for each of the 6 shape types (`+0x00..+0x18`).
    pub counts: [u32; SHAPE_CONTEXT_TYPE_COUNT],
    /// Output pointers to 64-byte-aligned zeroed context arrays (`+0x18..+0x48`).
    pub contexts: [*mut c_void; SHAPE_CONTEXT_TYPE_COUNT],
}

/// Public Xbox GDK `XApuConnect` input parameter header (`xapu.dll`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XApuConnectInputParameters {
    /// Structure size in bytes (`0` is accepted as a full-header alias).
    pub size: u32,
    /// Connection option flags; bit 3 (`0x8`) enables `result_ready_event`.
    pub options: u32,
}

/// Public Xbox GDK `XApuConnect` output parameter block (`xapu.dll`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XApuConnectOutputParameters {
    /// Caller-supplied structure size in bytes.
    pub size: u32,
    /// Padding aligning the trailing event handle field.
    pub _pad: u32,
    /// Optional guest event `HANDLE` populated when requested and `size >= 16`.
    pub result_ready_event: usize,
}

struct XApuSessionState {
    _options: u32,
    result_ready_event: Option<u64>,
    commands_enqueued: u64,
}

struct XApuSessionRegistry {
    next_id: usize,
    sessions: HashMap<usize, XApuSessionState>,
}

impl XApuSessionRegistry {
    fn new() -> Self {
        Self {
            next_id: 0x1000_0001,
            sessions: HashMap::new(),
        }
    }

    fn insert(&mut self, state: XApuSessionState) -> usize {
        let mut id = self.next_id;
        while id == 0 || self.sessions.contains_key(&id) {
            id = id.wrapping_add(1);
        }
        self.next_id = id.wrapping_add(1);
        self.sessions.insert(id, state);
        id
    }
}

static SHAPE_CONTEXT_ALLOCS: LazyLock<Mutex<HashMap<usize, Layout>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static XAPU_SESSIONS: LazyLock<Mutex<XApuSessionRegistry>> =
    LazyLock::new(|| Mutex::new(XApuSessionRegistry::new()));

struct ApuAllocation {
    ptr: usize,
    size: usize,
    layout: Layout,
    apu_addr: u32,
}

struct ApuHeapState {
    initialized: bool,
    cached_size: u32,
    non_cached_size: u32,
    next_apu_offset: u32,
    allocations: HashMap<usize, ApuAllocation>,
}

impl ApuHeapState {
    fn new() -> Self {
        Self {
            initialized: false,
            cached_size: 0,
            non_cached_size: 0,
            next_apu_offset: 0,
            allocations: HashMap::new(),
        }
    }
}

static APU_HEAP: LazyLock<Mutex<ApuHeapState>> = LazyLock::new(|| Mutex::new(ApuHeapState::new()));

// ============================================================================
// acphal.dll — APU Heap Manager & ACP HAL
// ============================================================================

/// `ApuCreateHeap(cachedSizeInBytes, nonCachedSizeInBytes)`.
pub unsafe extern "win64" fn win64_apu_create_heap(
    cached_size_in_bytes: u32,
    non_cached_size_in_bytes: u32,
) -> i32 {
    if cached_size_in_bytes == 0 && non_cached_size_in_bytes == 0 {
        return E_INVALIDARG;
    }
    let mut heap = APU_HEAP.lock().unwrap_or_else(|e| e.into_inner());
    heap.initialized = true;
    heap.cached_size = heap.cached_size.saturating_add(cached_size_in_bytes);
    heap.non_cached_size = heap
        .non_cached_size
        .saturating_add(non_cached_size_in_bytes);
    S_OK
}

/// `ApuAlloc(ppVirtualAddress, pHeapAddress, sizeInBytes, alignmentInBytes, flags)`.
pub unsafe extern "win64" fn win64_apu_alloc(
    pp_virtual_address: *mut *mut c_void,
    p_heap_address: *mut u32,
    size_in_bytes: u32,
    alignment_in_bytes: u32,
    _flags: u32,
) -> i32 {
    if pp_virtual_address.is_null() {
        return E_POINTER;
    }
    // SAFETY: Non-null output pointer checked above.
    unsafe { *pp_virtual_address = ptr::null_mut() };
    if !p_heap_address.is_null() {
        unsafe { *p_heap_address = 0 };
    }
    if size_in_bytes == 0 {
        return E_INVALIDARG;
    }
    let align = if alignment_in_bytes == 0 {
        16usize
    } else if !alignment_in_bytes.is_power_of_two() {
        return E_INVALIDARG;
    } else {
        alignment_in_bytes as usize
    };
    let size = size_in_bytes as usize;
    let Ok(layout) = Layout::from_size_align(size, align) else {
        return E_INVALIDARG;
    };

    // SAFETY: `size > 0` and `layout` is valid.
    let raw = unsafe { alloc_zeroed(layout) };
    if raw.is_null() {
        return E_OUTOFMEMORY;
    }
    let ptr_addr = raw as usize;

    let mut heap = APU_HEAP.lock().unwrap_or_else(|e| e.into_inner());
    let apu_align = (align as u32).max(16);
    let aligned_off = (heap.next_apu_offset.saturating_add(apu_align - 1)) & !(apu_align - 1);
    let apu_addr = APU_BASE_ADDR.saturating_add(aligned_off);
    heap.next_apu_offset = aligned_off.saturating_add(size_in_bytes);
    heap.allocations.insert(
        ptr_addr,
        ApuAllocation {
            ptr: ptr_addr,
            size,
            layout,
            apu_addr,
        },
    );

    unsafe { *pp_virtual_address = raw as *mut c_void };
    if !p_heap_address.is_null() {
        unsafe { *p_heap_address = apu_addr };
    }
    S_OK
}

/// `ApuFree(pVirtualAddress)`.
pub unsafe extern "win64" fn win64_apu_free(p_virtual_address: *mut c_void) -> i32 {
    if p_virtual_address.is_null() {
        return S_OK;
    }
    let key = p_virtual_address as usize;
    let alloc = {
        let mut heap = APU_HEAP.lock().unwrap_or_else(|e| e.into_inner());
        heap.allocations.remove(&key)
    };
    let Some(alloc) = alloc else {
        return E_INVALIDARG;
    };
    // SAFETY: `alloc.ptr` was allocated with `alloc_zeroed(alloc.layout)`.
    unsafe { dealloc(alloc.ptr as *mut u8, alloc.layout) };
    S_OK
}

/// `ApuIsVirtualAddressValid(pVirtualAddress, sizeInBytes)` — returns `BOOL` (`1` or `0`).
pub unsafe extern "win64" fn win64_apu_is_virtual_address_valid(
    p_virtual_address: *const c_void,
    size_in_bytes: u32,
) -> i32 {
    if p_virtual_address.is_null() || size_in_bytes == 0 {
        return 0;
    }
    let addr = p_virtual_address as usize;
    let Some(end) = addr.checked_add(size_in_bytes as usize) else {
        return 0;
    };
    let heap = APU_HEAP.lock().unwrap_or_else(|e| e.into_inner());
    let valid = heap
        .allocations
        .values()
        .any(|a| addr >= a.ptr && end <= a.ptr.saturating_add(a.size));
    i32::from(valid)
}

/// `ApuMapVirtualAddress(pVirtualAddress)` — returns 32-bit APU address or `0`.
pub unsafe extern "win64" fn win64_apu_map_virtual_address(
    p_virtual_address: *const c_void,
) -> u32 {
    if p_virtual_address.is_null() {
        return 0;
    }
    let addr = p_virtual_address as usize;
    let heap = APU_HEAP.lock().unwrap_or_else(|e| e.into_inner());
    for a in heap.allocations.values() {
        if addr >= a.ptr && addr < a.ptr.saturating_add(a.size) {
            return a.apu_addr.saturating_add((addr - a.ptr) as u32);
        }
    }
    0
}

/// `ApuMapApuAddress(apuAddress)` — returns virtual address or null.
pub unsafe extern "win64" fn win64_apu_map_apu_address(apu_address: u32) -> *mut c_void {
    if apu_address == 0 {
        return ptr::null_mut();
    }
    let heap = APU_HEAP.lock().unwrap_or_else(|e| e.into_inner());
    for a in heap.allocations.values() {
        let end = a.apu_addr.saturating_add(a.size as u32);
        if apu_address >= a.apu_addr && apu_address < end {
            let offset = (apu_address - a.apu_addr) as usize;
            return (a.ptr + offset) as *mut c_void;
        }
    }
    ptr::null_mut()
}

/// `AcpHalCreate(ppAcpHal)` — honest `E_NOTIMPL`.
pub unsafe extern "win64" fn win64_acp_hal_create(pp_acp_hal: *mut *mut c_void) -> i32 {
    if !pp_acp_hal.is_null() {
        unsafe { *pp_acp_hal = ptr::null_mut() };
    }
    crate::trace::record_hle_call(format!(
        "AcpHalCreate(ppAcpHal={:#x}) -> {E_NOTIMPL:#x}",
        pp_acp_hal as usize
    ));
    E_NOTIMPL
}

/// `AcpHalAllocateShapeContexts(pShapeContexts)`.
///
/// Allocates 64-byte-aligned zeroed shape context buffers for each non-zero
/// count in `p_shape_contexts->counts`, using [`SHAPE_CONTEXT_STRIDE_BYTES`]
/// bytes per context. On failure, any allocations created by this call are
/// rolled back before returning.
pub unsafe extern "win64" fn win64_acp_hal_allocate_shape_contexts(
    p_shape_contexts: *mut AcpHalShapeContexts,
) -> i32 {
    if p_shape_contexts.is_null() {
        crate::trace::record_hle_call(format!(
            "AcpHalAllocateShapeContexts(pShapeContexts=0x0) -> {E_POINTER:#x}"
        ));
        return E_POINTER;
    }

    // SAFETY: Non-null caller-supplied `AcpHalShapeContexts` pointer checked above.
    let counts = unsafe { ptr::addr_of!((*p_shape_contexts).counts).read() };
    for &count in &counts {
        if count > MAX_SHAPE_CONTEXT_COUNT {
            crate::trace::record_hle_call(format!(
                "AcpHalAllocateShapeContexts(counts={counts:?}) -> {E_INVALIDARG:#x}"
            ));
            return E_INVALIDARG;
        }
    }

    let mut new_ptrs = [ptr::null_mut(); SHAPE_CONTEXT_TYPE_COUNT];
    let mut new_entries: Vec<(usize, Layout)> = Vec::new();

    let rollback = |entries: Vec<(usize, Layout)>| {
        for (addr, layout) in entries {
            // SAFETY: Every entry was allocated with `alloc_zeroed(layout)` in this call.
            unsafe { dealloc(addr as *mut u8, layout) };
        }
    };

    for (i, &count) in counts.iter().enumerate() {
        if count == 0 {
            continue;
        }
        let Some(byte_len) = (count as usize).checked_mul(SHAPE_CONTEXT_STRIDE_BYTES) else {
            rollback(new_entries);
            crate::trace::record_hle_call(format!(
                "AcpHalAllocateShapeContexts(counts={counts:?}) -> {E_INVALIDARG:#x}"
            ));
            return E_INVALIDARG;
        };
        let Ok(layout) = Layout::from_size_align(byte_len, SHAPE_CONTEXT_ALIGN_BYTES) else {
            rollback(new_entries);
            crate::trace::record_hle_call(format!(
                "AcpHalAllocateShapeContexts(counts={counts:?}) -> {E_INVALIDARG:#x}"
            ));
            return E_INVALIDARG;
        };
        // SAFETY: `byte_len > 0` and `layout` is valid.
        let raw = unsafe { alloc_zeroed(layout) };
        if raw.is_null() {
            rollback(new_entries);
            crate::trace::record_hle_call(format!(
                "AcpHalAllocateShapeContexts(counts={counts:?}) -> {E_OUTOFMEMORY:#x}"
            ));
            return E_OUTOFMEMORY;
        }
        new_ptrs[i] = raw as *mut c_void;
        new_entries.push((raw as usize, layout));
    }

    {
        let mut allocs = SHAPE_CONTEXT_ALLOCS
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        for (addr, layout) in new_entries {
            allocs.insert(addr, layout);
        }
    }

    // SAFETY: Non-null caller-supplied `AcpHalShapeContexts` pointer checked above.
    unsafe { ptr::addr_of_mut!((*p_shape_contexts).contexts).write(new_ptrs) };
    crate::trace::record_hle_call(format!(
        "AcpHalAllocateShapeContexts(counts={counts:?}) -> {S_OK:#x}"
    ));
    S_OK
}

/// `AcpHalReleaseShapeContexts(pShapeContexts)`.
///
/// Frees all tracked context buffers referenced by `p_shape_contexts->contexts`
/// using their exact allocation layouts and nulls every pointer slot.
pub unsafe extern "win64" fn win64_acp_hal_release_shape_contexts(
    p_shape_contexts: *mut AcpHalShapeContexts,
) -> i32 {
    if p_shape_contexts.is_null() {
        crate::trace::record_hle_call(format!(
            "AcpHalReleaseShapeContexts(pShapeContexts=0x0) -> {E_POINTER:#x}"
        ));
        return E_POINTER;
    }

    // SAFETY: Non-null caller-supplied `AcpHalShapeContexts` pointer checked above.
    let contexts = unsafe { ptr::addr_of!((*p_shape_contexts).contexts).read() };
    let mut released = 0usize;
    let to_free: Vec<(usize, Layout)> = {
        let mut allocs = SHAPE_CONTEXT_ALLOCS
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut freed = Vec::new();
        for p in contexts {
            if !p.is_null()
                && let Some(layout) = allocs.remove(&(p as usize))
            {
                freed.push((p as usize, layout));
            }
        }
        freed
    };

    for (addr, layout) in to_free {
        // SAFETY: `addr` was allocated with `alloc_zeroed(layout)` and removed from the registry.
        unsafe { dealloc(addr as *mut u8, layout) };
        released += 1;
    }

    // SAFETY: Non-null caller-supplied `AcpHalShapeContexts` pointer checked above.
    unsafe {
        ptr::addr_of_mut!((*p_shape_contexts).contexts)
            .write([ptr::null_mut(); SHAPE_CONTEXT_TYPE_COUNT])
    };
    crate::trace::record_hle_call(format!(
        "AcpHalReleaseShapeContexts(released={released}) -> {S_OK:#x}"
    ));
    S_OK
}

// ============================================================================
// xapu.dll — XAPU Command Queue HLE (clean-room session lifecycle)
// ============================================================================

/// `XApuConnect(pInput, pOutput, pHandle)`.
///
/// Creates a tracked opaque session handle. When `EnableResultReadyEvent`
/// (`options & 0x8`) is set and `p_output->size >= 16`, an auto-reset unsignaled
/// guest event handle is created via [`KernelContext::current`] if active (else
/// `0`).
pub unsafe extern "win64" fn win64_xapu_connect(
    p_input: *const XApuConnectInputParameters,
    p_output: *mut XApuConnectOutputParameters,
    p_handle: *mut *mut c_void,
) -> i32 {
    if p_handle.is_null() {
        crate::trace::record_hle_call(format!("XApuConnect(pHandle=0x0) -> {E_POINTER:#x}"));
        return E_POINTER;
    }
    // SAFETY: Non-null output pointer checked above.
    unsafe { *p_handle = ptr::null_mut() };

    let options = if !p_input.is_null() {
        // SAFETY: Caller supplies a readable header prefix starting with `size`.
        let size = unsafe { ptr::addr_of!((*p_input).size).read() };
        if size == 0 || (size as usize) >= std::mem::size_of::<XApuConnectInputParameters>() {
            // SAFETY: `size` covers the full `XApuConnectInputParameters` struct (or `0` alias).
            unsafe { ptr::addr_of!((*p_input).options).read() }
        } else {
            0
        }
    } else {
        0
    };

    let enable_event = (options & XAPU_CONNECT_OPTION_ENABLE_RESULT_READY_EVENT) != 0;
    let mut created_event: Option<u64> = None;

    if !p_output.is_null() {
        // SAFETY: Caller supplies a readable/writable output header prefix starting with `size`.
        let out_size = unsafe { ptr::addr_of!((*p_output).size).read() };
        if (out_size as usize) >= std::mem::size_of::<XApuConnectOutputParameters>() {
            let event_handle = if enable_event {
                if let Some(ctx) = KernelContext::current() {
                    let h = ctx.create_event(false, false);
                    created_event = Some(h);
                    h as usize
                } else {
                    0
                }
            } else {
                0
            };
            // SAFETY: `out_size` covers the full `XApuConnectOutputParameters` struct.
            unsafe { ptr::addr_of_mut!((*p_output).result_ready_event).write(event_handle) };
        }
    }

    let handle_id = {
        let mut reg = XAPU_SESSIONS.lock().unwrap_or_else(|e| e.into_inner());
        reg.insert(XApuSessionState {
            _options: options,
            result_ready_event: created_event,
            commands_enqueued: 0,
        })
    };

    // SAFETY: Non-null output pointer checked above.
    unsafe { *p_handle = handle_id as *mut c_void };
    crate::trace::record_hle_call(format!(
        "XApuConnect(options={options:#x}, handle={handle_id:#x}) -> {S_OK:#x}"
    ));
    S_OK
}

/// `XApuDisconnect(handle)`.
///
/// Validates and removes a tracked session handle, closing any event handle
/// created for it if a [`KernelContext`] is currently active.
pub unsafe extern "win64" fn win64_xapu_disconnect(handle: *mut c_void) -> i32 {
    if handle.is_null() {
        crate::trace::record_hle_call(format!("XApuDisconnect(handle=0x0) -> {E_INVALIDARG:#x}"));
        return E_INVALIDARG;
    }
    let id = handle as usize;
    let session = {
        let mut reg = XAPU_SESSIONS.lock().unwrap_or_else(|e| e.into_inner());
        reg.sessions.remove(&id)
    };
    let Some(session) = session else {
        crate::trace::record_hle_call(format!(
            "XApuDisconnect(handle={id:#x}) -> {E_INVALIDARG:#x}"
        ));
        return E_INVALIDARG;
    };
    if let Some(ev) = session.result_ready_event
        && let Some(ctx) = KernelContext::current()
    {
        let _ = ctx.close_handle(ev);
    }
    crate::trace::record_hle_call(format!("XApuDisconnect(handle={id:#x}) -> {S_OK:#x}"));
    S_OK
}

/// `XApuEnqueueCommand(handle, pCommand, sizeInBytes)`.
///
/// Validates the active session handle and non-null command buffer when
/// `size_in_bytes > 0`, accepting commands as a clean-room no-op queue.
pub unsafe extern "win64" fn win64_xapu_enqueue_command(
    handle: *mut c_void,
    p_command: *const c_void,
    size_in_bytes: u32,
) -> i32 {
    if handle.is_null() {
        return E_INVALIDARG;
    }
    let mut reg = XAPU_SESSIONS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(session) = reg.sessions.get_mut(&(handle as usize)) else {
        return E_INVALIDARG;
    };
    if size_in_bytes > 0 && p_command.is_null() {
        return E_POINTER;
    }
    session.commands_enqueued = session.commands_enqueued.saturating_add(1);
    S_OK
}

/// `XApuDequeueResult(handle, pResult, sizeInBytes)`.
///
/// Validates the active session handle, zeroes `p_result[..size_in_bytes]` when
/// non-null, and returns `S_FALSE` (`1`, a non-negative `SUCCEEDED` value) to
/// indicate that no result is pending without causing callers checking
/// `FAILED(hr)` to abort.
pub unsafe extern "win64" fn win64_xapu_dequeue_result(
    handle: *mut c_void,
    p_result: *mut c_void,
    size_in_bytes: u32,
) -> i32 {
    if handle.is_null() {
        return E_INVALIDARG;
    }
    let valid = {
        let reg = XAPU_SESSIONS.lock().unwrap_or_else(|e| e.into_inner());
        reg.sessions.contains_key(&(handle as usize))
    };
    if !valid {
        return E_INVALIDARG;
    }
    if size_in_bytes > 0 {
        if p_result.is_null() {
            return E_POINTER;
        }
        // SAFETY: Non-null caller-supplied buffer of at least `size_in_bytes` bytes.
        unsafe { ptr::write_bytes(p_result as *mut u8, 0, size_in_bytes as usize) };
    }
    S_FALSE
}

/// `XApuGetResultCount(handle, pCount)`.
///
/// Validates the active session handle and writes `0` to `*p_count`.
pub unsafe extern "win64" fn win64_xapu_get_result_count(
    handle: *mut c_void,
    p_count: *mut u32,
) -> i32 {
    if !p_count.is_null() {
        // SAFETY: Non-null output pointer checked above.
        unsafe { *p_count = 0 };
    }
    if handle.is_null() {
        return E_INVALIDARG;
    }
    let valid = {
        let reg = XAPU_SESSIONS.lock().unwrap_or_else(|e| e.into_inner());
        reg.sessions.contains_key(&(handle as usize))
    };
    if !valid {
        return E_INVALIDARG;
    }
    if p_count.is_null() {
        return E_POINTER;
    }
    S_OK
}

// ============================================================================
// chad.dll — Xbox DSP HLE (honest E_NOTIMPL)
// ============================================================================

/// `XDspConnectWithMaximumStreamLimit(maxStreamLimit, ppDsp)` — honest `E_NOTIMPL`.
pub unsafe extern "win64" fn win64_xdsp_connect_with_max_stream_limit(
    _max_stream_limit: u32,
    pp_dsp: *mut *mut c_void,
) -> i32 {
    if !pp_dsp.is_null() {
        unsafe { *pp_dsp = ptr::null_mut() };
    }
    E_NOTIMPL
}

/// `XDspDisconnect(pDsp)` — honest `E_NOTIMPL`.
pub unsafe extern "win64" fn win64_xdsp_disconnect(_p_dsp: *mut c_void) -> i32 {
    E_NOTIMPL
}

/// `XDspActivate(pDsp)` — honest `E_NOTIMPL`.
pub unsafe extern "win64" fn win64_xdsp_activate(_p_dsp: *mut c_void) -> i32 {
    E_NOTIMPL
}

/// `XDspDeactivate(pDsp)` — honest `E_NOTIMPL`.
pub unsafe extern "win64" fn win64_xdsp_deactivate(_p_dsp: *mut c_void) -> i32 {
    E_NOTIMPL
}

/// `XDspSubmitCommand(pDsp, pCommand, sizeInBytes)` — honest `E_NOTIMPL`.
pub unsafe extern "win64" fn win64_xdsp_submit_command(
    _p_dsp: *mut c_void,
    _p_command: *const c_void,
    _size_in_bytes: u32,
) -> i32 {
    E_NOTIMPL
}

/// Register all `acphal.dll`, `xapu.dll`, and `chad.dll` exports.
pub fn register_audio_dsp_exports(registry: &mut ExportRegistry) {
    let acphal_fns: [(&str, usize); 9] = [
        ("ApuCreateHeap", win64_apu_create_heap as *const () as usize),
        ("ApuAlloc", win64_apu_alloc as *const () as usize),
        ("ApuFree", win64_apu_free as *const () as usize),
        (
            "ApuIsVirtualAddressValid",
            win64_apu_is_virtual_address_valid as *const () as usize,
        ),
        (
            "ApuMapVirtualAddress",
            win64_apu_map_virtual_address as *const () as usize,
        ),
        (
            "ApuMapApuAddress",
            win64_apu_map_apu_address as *const () as usize,
        ),
        ("AcpHalCreate", win64_acp_hal_create as *const () as usize),
        (
            "AcpHalAllocateShapeContexts",
            win64_acp_hal_allocate_shape_contexts as *const () as usize,
        ),
        (
            "AcpHalReleaseShapeContexts",
            win64_acp_hal_release_shape_contexts as *const () as usize,
        ),
    ];
    for (name, addr) in acphal_fns {
        registry.register_fn("acphal", name, addr);
    }

    let xapu_fns: [(&str, usize); 5] = [
        ("XApuConnect", win64_xapu_connect as *const () as usize),
        (
            "XApuDisconnect",
            win64_xapu_disconnect as *const () as usize,
        ),
        (
            "XApuEnqueueCommand",
            win64_xapu_enqueue_command as *const () as usize,
        ),
        (
            "XApuDequeueResult",
            win64_xapu_dequeue_result as *const () as usize,
        ),
        (
            "XApuGetResultCount",
            win64_xapu_get_result_count as *const () as usize,
        ),
    ];
    for (name, addr) in xapu_fns {
        registry.register_fn("xapu", name, addr);
    }

    let chad_fns: [(&str, usize); 5] = [
        (
            "XDspConnectWithMaximumStreamLimit",
            win64_xdsp_connect_with_max_stream_limit as *const () as usize,
        ),
        (
            "XDspDisconnect",
            win64_xdsp_disconnect as *const () as usize,
        ),
        ("XDspActivate", win64_xdsp_activate as *const () as usize),
        (
            "XDspDeactivate",
            win64_xdsp_deactivate as *const () as usize,
        ),
        (
            "XDspSubmitCommand",
            win64_xdsp_submit_command as *const () as usize,
        ),
    ];
    for (name, addr) in chad_fns {
        registry.register_fn("chad", name, addr);
    }
}
