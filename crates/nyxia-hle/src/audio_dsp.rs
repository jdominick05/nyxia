//! Clean-room Xbox hardware audio / DSP HLE (`acphal.dll`, `xapu.dll`, `chad.dll`).
//!
//! Implemented strictly from public Xbox GDK audio/APU documentation.
//! `acphal` provides a real clean-room APU heap manager (`ApuCreateHeap`,
//! `ApuAlloc`, `ApuFree`, `ApuIsVirtualAddressValid`, `ApuMapVirtualAddress`,
//! `ApuMapApuAddress`), while unmodeled hardware/COM interfaces (`AcpHalCreate`,
//! `xapu`, `chad`) return honest `E_NOTIMPL` (`0x8000_4001`) and zero out-ptrs.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::{LazyLock, Mutex};

use crate::dstorage::E_NOTIMPL;
use crate::exports::ExportRegistry;
use crate::gdk::{E_INVALIDARG, E_POINTER, S_OK};

const E_OUTOFMEMORY: i32 = 0x8007_000Eu32 as i32;
const APU_BASE_ADDR: u32 = 0x4000_0000;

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

/// `AcpHalAllocateShapeContexts(...)` — honest `E_NOTIMPL`.
pub unsafe extern "win64" fn win64_acp_hal_allocate_shape_contexts(
    _p_acp_hal: *mut c_void,
    _p_context_counts: *const c_void,
) -> i32 {
    E_NOTIMPL
}

/// `AcpHalReleaseShapeContexts(...)` — honest `E_NOTIMPL`.
pub unsafe extern "win64" fn win64_acp_hal_release_shape_contexts(_p_acp_hal: *mut c_void) -> i32 {
    E_NOTIMPL
}

// ============================================================================
// xapu.dll — XAPU Command Queue HLE (honest E_NOTIMPL)
// ============================================================================

/// `XApuConnect(flags, ppSession)` — honest `E_NOTIMPL`.
pub unsafe extern "win64" fn win64_xapu_connect(_flags: u32, pp_session: *mut *mut c_void) -> i32 {
    if !pp_session.is_null() {
        unsafe { *pp_session = ptr::null_mut() };
    }
    E_NOTIMPL
}

/// `XApuDisconnect(pSession)` — honest `E_NOTIMPL`.
pub unsafe extern "win64" fn win64_xapu_disconnect(_p_session: *mut c_void) -> i32 {
    E_NOTIMPL
}

/// `XApuEnqueueCommand(pSession, pCommand, sizeInBytes)` — honest `E_NOTIMPL`.
pub unsafe extern "win64" fn win64_xapu_enqueue_command(
    _p_session: *mut c_void,
    _p_command: *const c_void,
    _size_in_bytes: u32,
) -> i32 {
    E_NOTIMPL
}

/// `XApuDequeueResult(pSession, pResult, sizeInBytes)` — honest `E_NOTIMPL`.
pub unsafe extern "win64" fn win64_xapu_dequeue_result(
    _p_session: *mut c_void,
    _p_result: *mut c_void,
    _size_in_bytes: u32,
) -> i32 {
    E_NOTIMPL
}

/// `XApuGetResultCount(pSession, pCount)` — honest `E_NOTIMPL`.
pub unsafe extern "win64" fn win64_xapu_get_result_count(
    _p_session: *mut c_void,
    p_count: *mut u32,
) -> i32 {
    if !p_count.is_null() {
        unsafe { *p_count = 0 };
    }
    E_NOTIMPL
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
