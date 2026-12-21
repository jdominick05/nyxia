//! Clean-room `xmem.dll` physical / virtual memory HLE and title hook routing.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::{Arc, LazyLock, Mutex};

use nyxia_os::{ALLOCATION_GRANULARITY, HostMemory, MemoryProtection, VirtualRegion};

use crate::kernel::{
    ERROR_INVALID_PARAMETER, ERROR_SUCCESS, KernelContext, MEM_COMMIT, MEM_DECOMMIT,
    MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, PAGE_EXECUTE, PAGE_EXECUTE_READ,
    PAGE_EXECUTE_READWRITE, PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, set_last_error,
};

pub(super) const XMEM_PAGE_SIZE_DEFAULT: usize = 65_536; // 64 KiB
const XMEM_ALIGNMENT: usize = 64;
const XMEM_PAGE_CLASS_MASK: u64 = 0xC000;
const XMEM_PAGE_CLASS_64K: u64 = 0x4000;
const XMEM_PAGE_CLASS_2M: u64 = 0x8000;
const XMEM_CLASS_2M_ALIGNMENT: usize = 2 * 1024 * 1024;
const XMEM_HOOK_TABLE_SYMBOL: &str = "__XMemAllocationHooks__";
const XMEM_MAX_PAGES_PER_CALL: u64 = 262_144; // 16 GiB physical / 64 KiB page

// ============================================================================
// `xmem.dll` — GameCore Physical / Virtual Memory HLE
// ============================================================================

/// Clean-room `XMEM_WORKING_SET_STATISTICS` (`#[repr(C)]`, 0x78 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XMemWorkingSetStatistics {
    /// Total physical memory available to the title (bytes).
    pub total_physical_bytes: u64,
    /// Currently allocated physical pages (bytes).
    pub allocated_physical_bytes: u64,
    /// Currently allocated virtual/heap memory via XMem (bytes).
    pub allocated_virtual_bytes: u64,
    /// Peak allocated bytes.
    pub peak_allocated_bytes: u64,
    /// Number of active physical pages.
    pub active_physical_pages: u64,
    /// Number of active mappings.
    pub active_mappings: u64,
    /// Reserved words at offsets `0x30..0x48` (always zero).
    pub reserved_30: [u64; 3],
    /// Reserved word at offset `0x48` (always zero).
    pub reserved_48: u32,
    /// Reserved word at offset `0x4C` (always zero).
    pub reserved_4c: u32,
    /// Reserved words at offsets `0x50..0x78` (always zero).
    pub reserved_50: [u64; 5],
}

/// Backing storage for a tracked default `XMemAlloc` allocation.
enum XMemBacking {
    Heap {
        size: usize,
        alignment: usize,
    },
    Virtual {
        region: VirtualRegion,
        memory: Arc<dyn HostMemory>,
    },
}

struct XMemAllocationRecord {
    requested_size: usize,
    backing: XMemBacking,
}

#[derive(Default)]
pub(super) struct XMemState {
    allocs: HashMap<usize, XMemAllocationRecord>,
    physical_pages: HashMap<u64, usize>,
    /// Non-empty disjoint mapped intervals (`base -> len`).
    pub(super) mappings: BTreeMap<usize, usize>,
    next_page_id: u64,
    allocated_virtual_bytes: u64,
    allocated_physical_bytes: u64,
    peak_allocated_bytes: u64,
}

impl XMemState {
    fn update_peak(&mut self) {
        let total = self
            .allocated_virtual_bytes
            .saturating_add(self.allocated_physical_bytes);
        if total > self.peak_allocated_bytes {
            self.peak_allocated_bytes = total;
        }
    }
}

pub(super) static XMEM_STATE: LazyLock<Mutex<XMemState>> = LazyLock::new(|| {
    Mutex::new(XMemState {
        next_page_id: 1,
        ..XMemState::default()
    })
});

fn xmem_trace(render: impl FnOnce() -> String) {
    if crate::trace::should_trace_capped(crate::trace::HleTraceCategory::Xmem) {
        crate::trace::record_hle_call(render());
    }
}

pub(super) enum XMemMappingOp {
    Map { start: usize, len: usize },
    Unmap { start: usize, end: usize },
}

/// Remove every interval overlapping `[start, end)` from a disjoint `base -> len` map in
/// `O(log N + K)` time, preserving any prefix or suffix outside `[start, end)`.
pub(super) fn xmem_remove_mappings_in_range(
    mappings: &mut BTreeMap<usize, usize>,
    start: usize,
    end: usize,
) {
    if start >= end {
        return;
    }
    if let Some((&base, len)) = mappings.range_mut(..start).next_back() {
        let map_end = base.saturating_add(*len);
        if map_end > start {
            *len = start - base;
            if map_end > end {
                mappings.insert(end, map_end - end);
                return;
            }
        }
    }
    let overlapping: Vec<usize> = mappings.range(start..end).map(|(&base, _)| base).collect();
    let mut tail: Option<(usize, usize)> = None;
    for base in overlapping {
        if let Some(len) = mappings.remove(&base) {
            let map_end = base.saturating_add(len);
            if map_end > end {
                tail = Some((end, map_end - end));
            }
        }
    }
    if let Some((tail_start, tail_len)) = tail {
        mappings.insert(tail_start, tail_len);
    }
}

pub(super) fn xmem_apply_mapping_ops(ops: &[XMemMappingOp]) {
    if ops.is_empty() {
        return;
    }
    let mut guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
    for op in ops {
        match *op {
            XMemMappingOp::Unmap { start, end } => {
                xmem_remove_mappings_in_range(&mut guard.mappings, start, end);
            }
            XMemMappingOp::Map { start, len } => {
                let end = start.saturating_add(len);
                xmem_remove_mappings_in_range(&mut guard.mappings, start, end);
                if len > 0 {
                    guard.mappings.insert(start, len);
                }
            }
        }
    }
}

/// Outcome of requesting a guest allocation through the title `XMemAlloc` hook pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XMemTitleHookAllocOutcome {
    /// No complete title hook pair is currently resolved (or depth routing skipped it).
    Absent,
    /// The allocation succeeded at the non-zero guest pointer.
    Allocated(usize),
    /// The hook ran and returned null, or the default allocator failed.
    Failed,
}

type XMemAllocHook =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(size: usize, attributes: u64) -> *mut c_void);
type XMemFreeHook =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(address: *mut c_void, attributes: u64));

thread_local! {
    static XMEM_HOOK_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

struct XMemHookDepthGuard;

impl XMemHookDepthGuard {
    fn try_enter() -> Option<Self> {
        XMEM_HOOK_DEPTH
            .try_with(|depth| {
                let current = depth.get();
                if current != 0 {
                    return None;
                }
                depth.set(current.saturating_add(1));
                Some(Self)
            })
            .ok()
            .flatten()
    }
}

impl Drop for XMemHookDepthGuard {
    fn drop(&mut self) {
        let _ = XMEM_HOOK_DEPTH.try_with(|depth| {
            depth.set(depth.get().saturating_sub(1));
        });
    }
}

fn xmem_resolve_hooks(kernel: &KernelContext) -> Option<(usize, usize)> {
    let (alloc, free) = kernel
        .modules()
        .guest_export_table_pair(XMEM_HOOK_TABLE_SYMBOL)?;
    if alloc == 0 || free == 0 {
        return None;
    }
    let alloc = usize::try_from(alloc).ok()?;
    let free = usize::try_from(free).ok()?;
    Some((alloc, free))
}

fn xmem_trace_alloc(size: usize, attributes: u64, route: &str, result: &str) {
    xmem_trace(|| {
        format!("XMemAlloc(size={size}, attrs={attributes:#x}, route={route}) -> {result}")
    });
}

fn xmem_trace_free(attributes: u64, route: &str, result: &str) {
    xmem_trace(|| format!("XMemFree(attrs={attributes:#x}, route={route}) -> {result}"));
}

fn xmem_default_alignment(size: usize, attributes: u64) -> usize {
    match attributes & XMEM_PAGE_CLASS_MASK {
        XMEM_PAGE_CLASS_2M => XMEM_CLASS_2M_ALIGNMENT,
        XMEM_PAGE_CLASS_64K => XMEM_PAGE_SIZE_DEFAULT,
        _ if size >= XMEM_PAGE_SIZE_DEFAULT => XMEM_PAGE_SIZE_DEFAULT,
        _ => XMEM_ALIGNMENT,
    }
}

fn xmem_align_up(value: usize, align: usize) -> Option<usize> {
    debug_assert!(align.is_power_of_two());
    value.checked_add(align - 1).map(|v| v & !(align - 1))
}

/// # Safety
/// `address` must have been returned by [`xmem_alloc_default`] together with `backing`
/// and must not have been released before.
unsafe fn xmem_release_backing(address: usize, backing: XMemBacking) {
    match backing {
        XMemBacking::Heap { size, alignment } => {
            if let Ok(layout) = Layout::from_size_align(size, alignment) {
                // SAFETY: `address` was allocated by `alloc_zeroed` with this exact layout.
                unsafe { dealloc(address as *mut u8, layout) };
            }
        }
        XMemBacking::Virtual { region, memory } => {
            let _ = memory.free(region);
        }
    }
}

fn xmem_alloc_default(size: usize, attributes: u64, kernel: Option<&KernelContext>) -> *mut c_void {
    let requested = size.max(1);
    let alignment = xmem_default_alignment(requested, attributes);
    let use_virtual = kernel.is_some()
        && (alignment >= XMEM_PAGE_SIZE_DEFAULT || requested >= XMEM_PAGE_SIZE_DEFAULT);
    let (ptr, backing) = if use_virtual {
        let Some(kernel) = kernel else {
            return std::ptr::null_mut();
        };
        let memory = kernel.host_memory();
        let Some(reserve_size) = xmem_align_up(requested, ALLOCATION_GRANULARITY) else {
            return std::ptr::null_mut();
        };
        if !reserve_size.is_multiple_of(ALLOCATION_GRANULARITY) {
            return std::ptr::null_mut();
        }
        let Ok(region) = memory.reserve(reserve_size, alignment) else {
            return std::ptr::null_mut();
        };
        if memory
            .commit(&region, 0, region.size(), MemoryProtection::ReadWrite)
            .is_err()
        {
            let _ = memory.free(region);
            return std::ptr::null_mut();
        }
        let base = region.base();
        if base == 0 {
            let _ = memory.free(region);
            return std::ptr::null_mut();
        }
        (base as *mut c_void, XMemBacking::Virtual { region, memory })
    } else {
        let Ok(layout) = Layout::from_size_align(requested, alignment) else {
            return std::ptr::null_mut();
        };
        // SAFETY: `requested >= 1` and `alignment` is a non-zero power of two.
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return std::ptr::null_mut();
        }
        (
            ptr as *mut c_void,
            XMemBacking::Heap {
                size: requested,
                alignment,
            },
        )
    };

    let mut guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
    if guard.allocs.contains_key(&(ptr as usize)) {
        drop(guard);
        // SAFETY: `ptr`/`backing` were just created above and never inserted.
        unsafe { xmem_release_backing(ptr as usize, backing) };
        return std::ptr::null_mut();
    }
    guard.allocs.insert(
        ptr as usize,
        XMemAllocationRecord {
            requested_size: requested,
            backing,
        },
    );
    guard.allocated_virtual_bytes = guard
        .allocated_virtual_bytes
        .saturating_add(requested as u64);
    guard.update_peak();
    ptr
}

/// Returns whether `address` removed a tracked default allocation and released its backing.
fn xmem_free_default(address: *mut c_void, _attributes: u64) -> bool {
    if address.is_null() {
        return false;
    }
    let record = {
        let mut guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(record) = guard.allocs.remove(&(address as usize)) else {
            return false;
        };
        guard.allocated_virtual_bytes = guard
            .allocated_virtual_bytes
            .saturating_sub(record.requested_size as u64);
        record
    };
    // SAFETY: the removed record proves `address` was allocated with this backing.
    unsafe { xmem_release_backing(address as usize, record.backing) };
    true
}

/// Allocate guest memory through the current title's `XMemAlloc` hook pair when resolved
/// and the calling thread is not already inside a hook; otherwise use the default allocator.
pub fn xmem_alloc_guest(kernel: &KernelContext, size: usize, attributes: u64) -> *mut c_void {
    if let Some((alloc_raw, _)) = xmem_resolve_hooks(kernel)
        && crate::error::may_invoke_guest_callback(alloc_raw)
    {
        if let Some(depth_guard) = XMemHookDepthGuard::try_enter() {
            let ptr = {
                let _exec = crate::tls_bridge::GuestTlsExecScope::enter();
                // SAFETY: the resolved table entry is non-zero and follows the public
                // `XMemAlloc(size, attributes) -> void*` Win64 hook contract.
                unsafe { std::mem::transmute::<usize, XMemAllocHook>(alloc_raw)(size, attributes) }
            };
            drop(depth_guard);
            xmem_trace_alloc(
                size,
                attributes,
                "hook",
                if ptr.is_null() { "null" } else { "ok" },
            );
            return ptr;
        }
        let ptr = xmem_alloc_default(size, attributes, Some(kernel));
        xmem_trace_alloc(
            size,
            attributes,
            "nested",
            if ptr.is_null() { "null" } else { "ok" },
        );
        return ptr;
    }
    let ptr = xmem_alloc_default(size, attributes, Some(kernel));
    xmem_trace_alloc(
        size,
        attributes,
        "absent",
        if ptr.is_null() { "null" } else { "ok" },
    );
    ptr
}

/// Free guest memory through the current title's `XMemFree` hook pair when resolved and
/// the calling thread is not already inside a hook; otherwise use the default free path.
pub fn xmem_free_guest(kernel: &KernelContext, address: *mut c_void, attributes: u64) {
    if address.is_null() {
        xmem_trace_free(attributes, "null", "ignored");
        return;
    }
    if let Some((_, free_raw)) = xmem_resolve_hooks(kernel)
        && crate::error::may_invoke_guest_callback(free_raw)
    {
        if let Some(depth_guard) = XMemHookDepthGuard::try_enter() {
            {
                let _exec = crate::tls_bridge::GuestTlsExecScope::enter();
                // SAFETY: the resolved table entry is non-zero and follows the public
                // `XMemFree(address, attributes)` Win64 hook contract.
                unsafe {
                    std::mem::transmute::<usize, XMemFreeHook>(free_raw)(address, attributes)
                };
            }
            drop(depth_guard);
            xmem_trace_free(attributes, "hook", "ok");
            return;
        }
        let freed = xmem_free_default(address, attributes);
        xmem_trace_free(attributes, "nested", if freed { "ok" } else { "ignored" });
        return;
    }
    let freed = xmem_free_default(address, attributes);
    xmem_trace_free(attributes, "absent", if freed { "ok" } else { "ignored" });
}

/// Request a guest allocation through the title's `XMemAlloc` hook pair for a committed
/// D3D12 resource.
///
/// Returns [`XMemTitleHookAllocOutcome::Absent`] without allocating when no complete hook
/// pair is resolved. At nonzero hook depth (reentrant call from inside a hook) this routes
/// to the default allocator and reports `Allocated`/`Failed` without invoking title code.
pub fn xmem_alloc_through_title_hooks(
    kernel: &KernelContext,
    size: usize,
    attributes: u64,
) -> XMemTitleHookAllocOutcome {
    let Some((alloc_raw, _)) = xmem_resolve_hooks(kernel) else {
        // No complete hook pair: the committed-resource path skips guest allocation and
        // continues with the existing host-only backing rather than reporting a failure.
        xmem_trace_alloc(size, attributes, "absent", "skipped");
        return XMemTitleHookAllocOutcome::Absent;
    };
    if !crate::error::may_invoke_guest_callback(alloc_raw) {
        xmem_trace_alloc(size, attributes, "absent", "skipped");
        return XMemTitleHookAllocOutcome::Absent;
    }
    let ptr = if let Some(depth_guard) = XMemHookDepthGuard::try_enter() {
        let ptr = {
            let _exec = crate::tls_bridge::GuestTlsExecScope::enter();
            // SAFETY: the resolved table entry is non-zero and follows the public
            // `XMemAlloc(size, attributes) -> void*` Win64 hook contract.
            unsafe { std::mem::transmute::<usize, XMemAllocHook>(alloc_raw)(size, attributes) }
        };
        drop(depth_guard);
        xmem_trace_alloc(
            size,
            attributes,
            "hook",
            if ptr.is_null() { "null" } else { "ok" },
        );
        ptr
    } else {
        let ptr = xmem_alloc_default(size, attributes, Some(kernel));
        xmem_trace_alloc(
            size,
            attributes,
            "nested",
            if ptr.is_null() { "null" } else { "ok" },
        );
        ptr
    };
    if ptr.is_null() {
        XMemTitleHookAllocOutcome::Failed
    } else {
        XMemTitleHookAllocOutcome::Allocated(ptr as usize)
    }
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_xmem_alloc(size: usize, attributes: u64) -> *mut c_void {
    match KernelContext::current() {
        Some(kernel) => xmem_alloc_guest(&kernel, size, attributes),
        None => {
            let ptr = xmem_alloc_default(size, attributes, None);
            xmem_trace_alloc(
                size,
                attributes,
                "no_context",
                if ptr.is_null() { "null" } else { "ok" },
            );
            ptr
        }
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_xmem_alloc_default(size: usize, attributes: u64) -> *mut c_void {
    let kernel = KernelContext::current();
    let ptr = xmem_alloc_default(size, attributes, kernel.as_deref());
    xmem_trace_alloc(
        size,
        attributes,
        "default",
        if ptr.is_null() { "null" } else { "ok" },
    );
    ptr
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_xmem_free(address: *mut c_void, attributes: u64) {
    if let Some(kernel) = KernelContext::current() {
        xmem_free_guest(&kernel, address, attributes);
        return;
    }
    if address.is_null() {
        xmem_trace_free(attributes, "no_context", "ignored");
        return;
    }
    let freed = xmem_free_default(address, attributes);
    xmem_trace_free(
        attributes,
        "no_context",
        if freed { "ok" } else { "ignored" },
    );
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_xmem_free_default(address: *mut c_void, attributes: u64) {
    if address.is_null() {
        xmem_trace_free(attributes, "default", "ignored");
        return;
    }
    let freed = xmem_free_default(address, attributes);
    xmem_trace_free(attributes, "default", if freed { "ok" } else { "ignored" });
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_xmem_allocate_physical_pages(
    flags: u32,
    num_pages: *mut u64,
    page_numbers: *mut u64,
) -> i32 {
    let num_pages_ptr = num_pages as usize;
    let page_numbers_ptr = page_numbers as usize;
    if num_pages.is_null() || page_numbers.is_null() {
        let reason = if num_pages.is_null() {
            "null_num_pages"
        } else {
            "null_page_numbers"
        };
        xmem_trace(|| {
            format!(
                "XMemAllocatePhysicalPages(flags={flags:#x}, num_pages_ptr={num_pages_ptr:#x}, page_numbers={page_numbers_ptr:#x}) -> 0 ({reason})"
            )
        });
        return 0;
    }
    // SAFETY: `num_pages` is non-null and guest guarantees a readable `u64` count.
    let count = unsafe { *num_pages };
    let Some(total_bytes) = count.checked_mul(XMEM_PAGE_SIZE_DEFAULT as u64) else {
        xmem_trace(|| {
            format!(
                "XMemAllocatePhysicalPages(flags={flags:#x}, num_pages_ptr={num_pages_ptr:#x}, page_numbers={page_numbers_ptr:#x}, count={count}) -> 0 (size_overflow)"
            )
        });
        return 0;
    };
    if count == 0 || count > XMEM_MAX_PAGES_PER_CALL {
        xmem_trace(|| {
            format!(
                "XMemAllocatePhysicalPages(flags={flags:#x}, num_pages_ptr={num_pages_ptr:#x}, page_numbers={page_numbers_ptr:#x}, count={count}) -> 0 (invalid_count)"
            )
        });
        return 0;
    }
    let page_size = XMEM_PAGE_SIZE_DEFAULT;
    let ids: Vec<u64> = {
        let mut guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(end_id) = guard.next_page_id.checked_add(count) else {
            drop(guard);
            xmem_trace(|| {
                format!(
                    "XMemAllocatePhysicalPages(flags={flags:#x}, num_pages_ptr={num_pages_ptr:#x}, page_numbers={page_numbers_ptr:#x}, count={count}) -> 0 (page_id_overflow)"
                )
            });
            return 0;
        };
        let start_id = guard.next_page_id;
        guard.next_page_id = end_id;
        let ids: Vec<u64> = (0..count).map(|offset| start_id + offset).collect();
        for &id in &ids {
            guard.physical_pages.insert(id, page_size);
        }
        guard.allocated_physical_bytes = guard.allocated_physical_bytes.saturating_add(total_bytes);
        guard.update_peak();
        ids
    };
    for (index, id) in ids.iter().enumerate() {
        // SAFETY: caller guarantees `page_numbers` holds `count` writable `u64` elements.
        unsafe { *page_numbers.add(index) = *id };
    }
    // SAFETY: `num_pages` is non-null and writable per the in/out count guest contract.
    unsafe { *num_pages = count };
    xmem_trace(|| {
        format!(
            "XMemAllocatePhysicalPages(flags={flags:#x}, num_pages_ptr={num_pages_ptr:#x}, page_numbers={page_numbers_ptr:#x}, count={count}) -> 1"
        )
    });
    1
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_xmem_free_physical_pages(
    num_pages: usize,
    page_numbers: *const u64,
) -> i32 {
    let page_numbers_ptr = page_numbers as usize;
    if num_pages == 0 {
        xmem_trace(|| {
            format!(
                "XMemFreePhysicalPages(num_pages={num_pages}, page_numbers={page_numbers_ptr:#x}) -> 1"
            )
        });
        return 1;
    }
    if page_numbers.is_null() || num_pages > XMEM_MAX_PAGES_PER_CALL as usize {
        xmem_trace(|| {
            format!(
                "XMemFreePhysicalPages(num_pages={num_pages}, page_numbers={page_numbers_ptr:#x}) -> 0"
            )
        });
        return 0;
    }
    let ids: Vec<u64> = (0..num_pages)
        // SAFETY: caller guarantees `page_numbers` has `num_pages` readable `u64` elements.
        .map(|index| unsafe { *page_numbers.add(index) })
        .collect();
    let mut freed_count = 0usize;
    {
        let mut guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let mut freed_bytes = 0u64;
        for id in ids {
            if let Some(page_size) = guard.physical_pages.remove(&id) {
                freed_count += 1;
                freed_bytes = freed_bytes.saturating_add(page_size as u64);
            }
        }
        guard.allocated_physical_bytes = guard.allocated_physical_bytes.saturating_sub(freed_bytes);
    }
    let ok = i32::from(freed_count == num_pages);
    xmem_trace(|| {
        format!(
            "XMemFreePhysicalPages(num_pages={num_pages}, page_numbers={page_numbers_ptr:#x}) -> {ok}"
        )
    });
    ok
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_xmem_map_physical_pages(
    virtual_address: *mut c_void,
    num_pages: usize,
    page_numbers: *const u64,
) -> *mut c_void {
    let va = virtual_address as usize;
    let page_numbers_ptr = page_numbers as usize;
    let trace_result = |mapped: usize| {
        xmem_trace(|| {
            format!(
                "XMemMapPhysicalPages(va={va:#x}, num_pages={num_pages}, page_numbers={page_numbers_ptr:#x}) -> {mapped:#x}"
            )
        });
    };
    if virtual_address.is_null() || num_pages == 0 || num_pages > XMEM_MAX_PAGES_PER_CALL as usize {
        trace_result(0);
        return std::ptr::null_mut();
    }
    let Some(total_size) = num_pages.checked_mul(XMEM_PAGE_SIZE_DEFAULT) else {
        trace_result(0);
        return std::ptr::null_mut();
    };
    let Some(end) = va.checked_add(total_size) else {
        trace_result(0);
        return std::ptr::null_mut();
    };
    let Some(ctx) = KernelContext::current() else {
        trace_result(0);
        return std::ptr::null_mut();
    };
    if page_numbers.is_null() {
        // Public contract: a NULL PageArray unmaps/decommits the range while
        // preserving the underlying reservation.
        if !ctx.virtual_free(va, total_size, MEM_DECOMMIT) {
            trace_result(0);
            return std::ptr::null_mut();
        }
        xmem_apply_mapping_ops(&[XMemMappingOp::Unmap { start: va, end }]);
        trace_result(va);
        return va as *mut c_void;
    }
    // Non-NULL PageArray: unmap existing pages first, then commit the range.
    if !ctx.virtual_free(va, total_size, MEM_DECOMMIT) {
        trace_result(0);
        return std::ptr::null_mut();
    }
    let mapped = ctx.virtual_alloc(va, total_size, MEM_COMMIT, PAGE_READWRITE);
    if mapped == 0 {
        xmem_apply_mapping_ops(&[XMemMappingOp::Unmap { start: va, end }]);
        trace_result(0);
        return std::ptr::null_mut();
    }
    xmem_apply_mapping_ops(&[XMemMappingOp::Map {
        start: mapped,
        len: total_size,
    }]);
    trace_result(mapped);
    mapped as *mut c_void
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_xmem_map_physical_pages_scatter(
    virtual_addresses: *const *mut c_void,
    num_pages: usize,
    page_numbers: *const u64,
) -> i32 {
    let vas_ptr = virtual_addresses as usize;
    let page_numbers_ptr = page_numbers as usize;
    let trace_result = |ok: i32| {
        xmem_trace(|| {
            format!(
                "XMemMapPhysicalPagesScatter(vas={vas_ptr:#x}, num_pages={num_pages}, page_numbers={page_numbers_ptr:#x}) -> {ok}"
            )
        });
    };
    if virtual_addresses.is_null() || num_pages == 0 || num_pages > XMEM_MAX_PAGES_PER_CALL as usize
    {
        trace_result(0);
        return 0;
    }
    let Some(ctx) = KernelContext::current() else {
        trace_result(0);
        return 0;
    };
    let vas: Vec<usize> = (0..num_pages)
        // SAFETY: caller guarantees `virtual_addresses` has `num_pages` readable elements.
        .map(|index| unsafe { *virtual_addresses.add(index) } as usize)
        .collect();
    let pfns: Option<Vec<u64>> = if page_numbers.is_null() {
        None
    } else {
        Some(
            (0..num_pages)
                // SAFETY: non-null `page_numbers` has `num_pages` readable elements.
                .map(|index| unsafe { *page_numbers.add(index) })
                .collect(),
        )
    };
    let mut ops: Vec<XMemMappingOp> = Vec::with_capacity(num_pages);
    let mut failed = false;
    for (index, va) in vas.into_iter().enumerate() {
        if va == 0 {
            failed = true;
            break;
        }
        let Some(end) = va.checked_add(XMEM_PAGE_SIZE_DEFAULT) else {
            failed = true;
            break;
        };
        let unmap_only = match &pfns {
            None => true,
            Some(entries) => entries[index] == 0,
        };
        if unmap_only {
            if !ctx.virtual_free(va, XMEM_PAGE_SIZE_DEFAULT, MEM_DECOMMIT) {
                failed = true;
                break;
            }
            ops.push(XMemMappingOp::Unmap { start: va, end });
        } else {
            // Non-zero PFN: unmap any existing page first, then commit the new mapping.
            if !ctx.virtual_free(va, XMEM_PAGE_SIZE_DEFAULT, MEM_DECOMMIT) {
                failed = true;
                break;
            }
            let mapped = ctx.virtual_alloc(va, XMEM_PAGE_SIZE_DEFAULT, MEM_COMMIT, PAGE_READWRITE);
            if mapped == 0 {
                ops.push(XMemMappingOp::Unmap { start: va, end });
                failed = true;
                break;
            }
            ops.push(XMemMappingOp::Map {
                start: mapped,
                len: XMEM_PAGE_SIZE_DEFAULT,
            });
        }
    }
    // Apply operations recorded for every entry that succeeded before any failure so
    // tracked mappings stay consistent with the committed/decommitted kernel state.
    xmem_apply_mapping_ops(&ops);
    if failed {
        trace_result(0);
        0
    } else {
        trace_result(1);
        1
    }
}
}

fn normalize_xmem_protect(alloc_bits: u32, fl_protect: u32) -> u32 {
    if (alloc_bits & MEM_COMMIT) == 0 {
        return PAGE_NOACCESS;
    }
    let lower = fl_protect & 0xFF;
    if (lower & (0x40 | 0x80)) != 0 {
        PAGE_EXECUTE_READWRITE
    } else if (lower & 0x20) != 0 && (lower & 0x01) == 0 {
        PAGE_EXECUTE_READ
    } else if (lower & 0x10) != 0 {
        PAGE_EXECUTE
    } else if (lower & (0x04 | 0x08)) != 0 {
        PAGE_READWRITE
    } else if (lower & 0x02) != 0 {
        PAGE_READONLY
    } else if lower == PAGE_NOACCESS {
        PAGE_NOACCESS
    } else {
        PAGE_READWRITE
    }
}

fn trace_xmem_virtual_alloc(
    preferred: usize,
    dw_size: usize,
    fl_allocation_type: u32,
    xmem_flags: u64,
    fl_protect: u32,
    result: usize,
) {
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "XMemVirtualAlloc(addr={preferred:#x}, size={dw_size:#x}, type={fl_allocation_type:#x}, flags={xmem_flags:#x}, prot={fl_protect:#x}) -> {result:#x}"
        ));
    }
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_xmem_virtual_alloc(
    lp_address: *mut c_void,
    dw_size: usize,
    fl_allocation_type: u32,
    xmem_flags: u64,
    fl_protect: u32,
) -> *mut c_void {
    // Xbox console-specific VirtualAlloc flags; host backing uses standard Win32 reserve/commit bits.
    const MEM_GRAPHICS: u32 = 0x1000_0000;
    const MEM_LARGE_PAGES: u32 = 0x2000_0000;
    const MEM_TITLE: u32 = 0x4000_0000;
    const MEM_4MB_PAGES: u32 = 0x8000_0000;

    let preferred = if lp_address.is_null() {
        0
    } else {
        lp_address as usize
    };
    if dw_size == 0 {
        set_last_error(ERROR_INVALID_PARAMETER);
        trace_xmem_virtual_alloc(
            preferred,
            dw_size,
            fl_allocation_type,
            xmem_flags,
            fl_protect,
            0,
        );
        return std::ptr::null_mut();
    }

    if (fl_allocation_type & MEM_REPLACE_PLACEHOLDER) != 0 {
        let Some(ctx) = KernelContext::current() else {
            set_last_error(ERROR_INVALID_PARAMETER);
            trace_xmem_virtual_alloc(
                preferred,
                dw_size,
                fl_allocation_type,
                xmem_flags,
                fl_protect,
                0,
            );
            return std::ptr::null_mut();
        };
        if lp_address.is_null() {
            set_last_error(ERROR_INVALID_PARAMETER);
            trace_xmem_virtual_alloc(
                preferred,
                dw_size,
                fl_allocation_type,
                xmem_flags,
                fl_protect,
                0,
            );
            return std::ptr::null_mut();
        }
        let prot = normalize_xmem_protect(fl_allocation_type, fl_protect);
        let ptr = ctx.virtual_replace_placeholder(
            preferred,
            dw_size,
            fl_allocation_type,
            prot,
            xmem_flags,
        );
        trace_xmem_virtual_alloc(
            preferred,
            dw_size,
            fl_allocation_type,
            xmem_flags,
            fl_protect,
            ptr,
        );
        return ptr as *mut c_void;
    }

    if (fl_allocation_type & MEM_RESERVE_PLACEHOLDER) != 0 {
        if (fl_allocation_type & MEM_RESERVE) == 0 || (fl_allocation_type & MEM_COMMIT) != 0 {
            set_last_error(ERROR_INVALID_PARAMETER);
            trace_xmem_virtual_alloc(
                preferred,
                dw_size,
                fl_allocation_type,
                xmem_flags,
                fl_protect,
                0,
            );
            return std::ptr::null_mut();
        }
        let Some(ctx) = KernelContext::current() else {
            set_last_error(ERROR_INVALID_PARAMETER);
            trace_xmem_virtual_alloc(
                preferred,
                dw_size,
                fl_allocation_type,
                xmem_flags,
                fl_protect,
                0,
            );
            return std::ptr::null_mut();
        };
        let ptr = ctx.virtual_alloc_placeholder(preferred, dw_size, xmem_flags);
        trace_xmem_virtual_alloc(
            preferred,
            dw_size,
            fl_allocation_type,
            xmem_flags,
            fl_protect,
            ptr,
        );
        return ptr as *mut c_void;
    }

    let _console_flags =
        fl_allocation_type & (MEM_GRAPHICS | MEM_LARGE_PAGES | MEM_TITLE | MEM_4MB_PAGES);
    let raw_alloc_bits = fl_allocation_type & (MEM_RESERVE | MEM_COMMIT);
    let alloc_bits = if raw_alloc_bits == 0 {
        MEM_RESERVE | MEM_COMMIT
    } else {
        raw_alloc_bits
    };
    let prot = normalize_xmem_protect(alloc_bits, fl_protect);

    if let Some(ctx) = KernelContext::current() {
        let ptr = ctx.virtual_alloc(preferred, dw_size, alloc_bits, prot);
        if ptr != 0 {
            trace_xmem_virtual_alloc(
                preferred,
                dw_size,
                fl_allocation_type,
                xmem_flags,
                fl_protect,
                ptr,
            );
            return ptr as *mut c_void;
        }
        if (alloc_bits & MEM_COMMIT) == 0 {
            trace_xmem_virtual_alloc(
                preferred,
                dw_size,
                fl_allocation_type,
                xmem_flags,
                fl_protect,
                0,
            );
            return std::ptr::null_mut();
        }
    }
    // Fallback to tracked XMem allocation without `XMemAlloc` trace double-logging.
    let ptr = xmem_alloc_default(dw_size, 0, None);
    trace_xmem_virtual_alloc(
        preferred,
        dw_size,
        fl_allocation_type,
        xmem_flags,
        fl_protect,
        ptr as usize,
    );
    ptr
}
}

/// Win64 `MEMORY_BASIC_INFORMATION` (`#[repr(C)]`, 48 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct XMemBasicInformation {
    base_address: usize,
    allocation_base: usize,
    allocation_protect: u32,
    partition_id: u16,
    _pad: u16,
    region_size: usize,
    state: u32,
    protect: u32,
    memory_type: u32,
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_xmem_virtual_query(
    lp_address: *const c_void,
    lp_buffer: *mut XMemBasicInformation,
    dw_length: usize,
) -> usize {
    const MEM_PRIVATE: u32 = 0x0002_0000;
    let needed = std::mem::size_of::<XMemBasicInformation>();
    if lp_buffer.is_null() || dw_length < needed {
        set_last_error(ERROR_INVALID_PARAMETER);
        return 0;
    }
    let addr = lp_address as usize;
    let xmem_hit = {
        let guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .allocs
            .iter()
            .find(|&(&b, rec)| addr >= b && addr < b.saturating_add(rec.requested_size))
            .map(|(&b, rec)| (b, b, rec.requested_size, MEM_COMMIT, PAGE_READWRITE))
    };
    let (base, alloc_base, size, state, protect) = if let Some(hit) = xmem_hit {
        hit
    } else if let Some((region_base, allocation_base, region_size, is_committed, win32_protect)) =
        KernelContext::current().and_then(|ctx| ctx.query_virtual_region(addr))
    {
        (
            region_base,
            allocation_base,
            region_size,
            if is_committed {
                MEM_COMMIT
            } else {
                MEM_RESERVE
            },
            if is_committed { win32_protect } else { 0 },
        )
    } else {
        let fallback_base = addr & !0xFFF;
        (
            fallback_base,
            fallback_base,
            XMEM_PAGE_SIZE_DEFAULT,
            MEM_COMMIT,
            PAGE_READWRITE,
        )
    };
    // SAFETY: Caller guarantees `lp_buffer` has `dw_length >= needed` writable bytes.
    unsafe {
        *lp_buffer = XMemBasicInformation {
            base_address: base,
            allocation_base: alloc_base,
            allocation_protect: PAGE_READWRITE,
            partition_id: 0,
            _pad: 0,
            region_size: size,
            state,
            protect,
            memory_type: MEM_PRIVATE,
        };
    }
    if crate::trace::hle_trace_stderr_enabled() {
        crate::trace::record_hle_call(format!(
            "XMemVirtualQuery(addr={addr:#x}, len={dw_length:#x}) -> base={base:#x}, size={size:#x}, state={state:#x}"
        ));
    }
    set_last_error(ERROR_SUCCESS);
    needed
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_xmem_transfer_memory(flags: u32, size: usize) -> i32 {
    xmem_trace(|| format!("XMemTransferMemory(flags={flags:#x}, size={size}) -> 1"));
    1
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_xmem_get_working_set_statistics(
    flags: u32,
    stats: *mut XMemWorkingSetStatistics,
) -> i32 {
    let stats_ptr = stats as usize;
    if stats.is_null() {
        xmem_trace(|| {
            format!("XMemGetWorkingSetStatistics(flags={flags:#x}, stats={stats_ptr:#x}) -> 0")
        });
        return 0;
    }
    let snapshot = {
        let guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
        (
            guard.allocated_physical_bytes,
            guard.allocated_virtual_bytes,
            guard.peak_allocated_bytes,
            guard.physical_pages.len() as u64,
            guard.mappings.len() as u64,
        )
    };
    // SAFETY: `stats` is non-null and guest guarantees a writable 0x78-byte buffer.
    unsafe {
        *stats = XMemWorkingSetStatistics {
            total_physical_bytes: 16u64 * 1024 * 1024 * 1024,
            allocated_physical_bytes: snapshot.0,
            allocated_virtual_bytes: snapshot.1,
            peak_allocated_bytes: snapshot.2,
            active_physical_pages: snapshot.3,
            active_mappings: snapshot.4,
            reserved_30: [0; 3],
            reserved_48: 0,
            reserved_4c: 0,
            reserved_50: [0; 5],
        };
    }
    xmem_trace(|| {
        format!("XMemGetWorkingSetStatistics(flags={flags:#x}, stats={stats_ptr:#x}) -> 1")
    });
    1
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_xmem_is_tools_mem_available() -> i32 {
    xmem_trace(|| "XMemIsToolsMemAvailable() -> 1".to_string());
    1
}
}
