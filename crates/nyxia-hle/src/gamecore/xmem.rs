//! Clean-room `xmem.dll` physical / virtual memory HLE and title hook routing.

use crate::tls_bridge::call_guest;
use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::io::Write as _;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

use nyxia_os::{ALLOCATION_GRANULARITY, PhysicalMapping, PhysicalSection};

use crate::kernel::{
    Check, ERROR_INVALID_PARAMETER, ERROR_SUCCESS, KernelContext, MEM_COMMIT, MEM_DECOMMIT,
    MEM_PHYSICAL, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER,
    PAGE_EXECUTE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS, PAGE_READONLY,
    PAGE_READWRITE, PhysicalChange, set_last_error,
};
use crate::kernel::{GuestCharge, VirtualAllocationOrigin, detached_ledger};

pub(crate) const XMEM_PAGE_SIZE_DEFAULT: usize = 65_536; // 64 KiB
/// 4 KiB-frame PFN stride for one 64 KiB XMem physical page (`16` / `0x10`).
const XMEM_PFN_STRIDE_64K: u64 = (XMEM_PAGE_SIZE_DEFAULT / 4096) as u64;
/// Maximum number of 64 KiB pages grouped into a single OS physical backing section (64 MiB).
const PHYS_CHUNK_PAGES: usize = 1024;
const XMEM_ALIGNMENT: usize = 64;
const XMEM_PAGE_CLASS_MASK: u64 = 0xC000;
const XMEM_PAGE_CLASS_64K: u64 = 0x4000;
const XMEM_PAGE_CLASS_2M: u64 = 0x8000;
const XMEM_CLASS_2M_ALIGNMENT: usize = 2 * 1024 * 1024;
const XMEM_HOOK_TABLE_SYMBOL: &str = "__XMemAllocationHooks__";
const XMEM_MAX_PAGES_PER_CALL: u64 = 262_144; // 16 GiB physical / 64 KiB page
const XMEM_DIAG_WARN_CAP: u32 = 32;

// Xbox console-specific VirtualAlloc flags; host backing uses standard Win32 reserve/commit bits.
const XMEM_VA_MEM_GRAPHICS: u32 = 0x1000_0000;
const XMEM_VA_MEM_LARGE_PAGES: u32 = 0x2000_0000;
const XMEM_VA_MEM_TITLE: u32 = 0x4000_0000;
const XMEM_VA_MEM_4MB_PAGES: u32 = 0x8000_0000;

/// Snapshot of `XMemVirtualAlloc` flag telemetry counters.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XMemVirtualAllocStatsSnapshot {
    pub total_calls: u64,
    pub total_bytes: u64,
    pub mem_graphics_calls: u64,
    pub mem_graphics_bytes: u64,
    pub mem_physical_calls: u64,
    pub mem_physical_bytes: u64,
    pub reserve_only_calls: u64,
    pub reserve_only_bytes: u64,
    pub commit_calls: u64,
    pub commit_bytes: u64,
    pub preferred_nonzero_calls: u64,
    pub preferred_nonzero_bytes: u64,
    pub mem_large_pages_calls: u64,
    pub mem_large_pages_bytes: u64,
    pub mem_4mb_pages_calls: u64,
    pub mem_4mb_pages_bytes: u64,
    pub mem_title_calls: u64,
    pub mem_title_bytes: u64,
    pub commit_plain_calls: u64,
    pub commit_plain_bytes: u64,
    /// Calls eligible under the active [`crate::kernel::RebarEligibilityMode`] before allocator
    /// installation, minimum-slab, budget, VA-ceiling, or headroom filtering.
    pub rebar_eligible_calls: u64,
    /// Bytes requested across [`Self::rebar_eligible_calls`].
    pub rebar_eligible_bytes: u64,
}

impl XMemVirtualAllocStatsSnapshot {
    /// Component-wise saturating difference (`self - before`) for per-session deltas.
    #[must_use]
    pub const fn saturating_sub(self, before: Self) -> Self {
        Self {
            total_calls: self.total_calls.saturating_sub(before.total_calls),
            total_bytes: self.total_bytes.saturating_sub(before.total_bytes),
            mem_graphics_calls: self
                .mem_graphics_calls
                .saturating_sub(before.mem_graphics_calls),
            mem_graphics_bytes: self
                .mem_graphics_bytes
                .saturating_sub(before.mem_graphics_bytes),
            mem_physical_calls: self
                .mem_physical_calls
                .saturating_sub(before.mem_physical_calls),
            mem_physical_bytes: self
                .mem_physical_bytes
                .saturating_sub(before.mem_physical_bytes),
            reserve_only_calls: self
                .reserve_only_calls
                .saturating_sub(before.reserve_only_calls),
            reserve_only_bytes: self
                .reserve_only_bytes
                .saturating_sub(before.reserve_only_bytes),
            commit_calls: self.commit_calls.saturating_sub(before.commit_calls),
            commit_bytes: self.commit_bytes.saturating_sub(before.commit_bytes),
            preferred_nonzero_calls: self
                .preferred_nonzero_calls
                .saturating_sub(before.preferred_nonzero_calls),
            preferred_nonzero_bytes: self
                .preferred_nonzero_bytes
                .saturating_sub(before.preferred_nonzero_bytes),
            mem_large_pages_calls: self
                .mem_large_pages_calls
                .saturating_sub(before.mem_large_pages_calls),
            mem_large_pages_bytes: self
                .mem_large_pages_bytes
                .saturating_sub(before.mem_large_pages_bytes),
            mem_4mb_pages_calls: self
                .mem_4mb_pages_calls
                .saturating_sub(before.mem_4mb_pages_calls),
            mem_4mb_pages_bytes: self
                .mem_4mb_pages_bytes
                .saturating_sub(before.mem_4mb_pages_bytes),
            mem_title_calls: self.mem_title_calls.saturating_sub(before.mem_title_calls),
            mem_title_bytes: self.mem_title_bytes.saturating_sub(before.mem_title_bytes),
            commit_plain_calls: self
                .commit_plain_calls
                .saturating_sub(before.commit_plain_calls),
            commit_plain_bytes: self
                .commit_plain_bytes
                .saturating_sub(before.commit_plain_bytes),
            rebar_eligible_calls: self
                .rebar_eligible_calls
                .saturating_sub(before.rebar_eligible_calls),
            rebar_eligible_bytes: self
                .rebar_eligible_bytes
                .saturating_sub(before.rebar_eligible_bytes),
        }
    }
}

struct XMemVirtualAllocCounters {
    total_calls: AtomicU64,
    total_bytes: AtomicU64,
    mem_graphics_calls: AtomicU64,
    mem_graphics_bytes: AtomicU64,
    mem_physical_calls: AtomicU64,
    mem_physical_bytes: AtomicU64,
    reserve_only_calls: AtomicU64,
    reserve_only_bytes: AtomicU64,
    commit_calls: AtomicU64,
    commit_bytes: AtomicU64,
    preferred_nonzero_calls: AtomicU64,
    preferred_nonzero_bytes: AtomicU64,
    mem_large_pages_calls: AtomicU64,
    mem_large_pages_bytes: AtomicU64,
    mem_4mb_pages_calls: AtomicU64,
    mem_4mb_pages_bytes: AtomicU64,
    mem_title_calls: AtomicU64,
    mem_title_bytes: AtomicU64,
    commit_plain_calls: AtomicU64,
    commit_plain_bytes: AtomicU64,
    rebar_eligible_calls: AtomicU64,
    rebar_eligible_bytes: AtomicU64,
}

impl XMemVirtualAllocCounters {
    const fn new() -> Self {
        Self {
            total_calls: AtomicU64::new(0),
            total_bytes: AtomicU64::new(0),
            mem_graphics_calls: AtomicU64::new(0),
            mem_graphics_bytes: AtomicU64::new(0),
            mem_physical_calls: AtomicU64::new(0),
            mem_physical_bytes: AtomicU64::new(0),
            reserve_only_calls: AtomicU64::new(0),
            reserve_only_bytes: AtomicU64::new(0),
            commit_calls: AtomicU64::new(0),
            commit_bytes: AtomicU64::new(0),
            preferred_nonzero_calls: AtomicU64::new(0),
            preferred_nonzero_bytes: AtomicU64::new(0),
            mem_large_pages_calls: AtomicU64::new(0),
            mem_large_pages_bytes: AtomicU64::new(0),
            mem_4mb_pages_calls: AtomicU64::new(0),
            mem_4mb_pages_bytes: AtomicU64::new(0),
            mem_title_calls: AtomicU64::new(0),
            mem_title_bytes: AtomicU64::new(0),
            commit_plain_calls: AtomicU64::new(0),
            commit_plain_bytes: AtomicU64::new(0),
            rebar_eligible_calls: AtomicU64::new(0),
            rebar_eligible_bytes: AtomicU64::new(0),
        }
    }

    #[inline]
    fn add_pair(calls: &AtomicU64, bytes: &AtomicU64, size: u64) {
        calls.fetch_add(1, Ordering::Relaxed);
        bytes.fetch_add(size, Ordering::Relaxed);
    }

    fn record(
        &self,
        dw_size: usize,
        fl_allocation_type: u32,
        preferred: usize,
        alloc_bits: u32,
        rebar_eligible: bool,
    ) {
        let size = dw_size as u64;
        let is_graphics = (fl_allocation_type & XMEM_VA_MEM_GRAPHICS) != 0;
        let is_physical = (fl_allocation_type & MEM_PHYSICAL) != 0;
        let is_commit = (alloc_bits & MEM_COMMIT) != 0;
        let is_reserve_only = (alloc_bits & MEM_RESERVE) != 0 && !is_commit;

        Self::add_pair(&self.total_calls, &self.total_bytes, size);
        if is_graphics {
            Self::add_pair(&self.mem_graphics_calls, &self.mem_graphics_bytes, size);
        }
        if is_physical {
            Self::add_pair(&self.mem_physical_calls, &self.mem_physical_bytes, size);
        }
        if is_reserve_only {
            Self::add_pair(&self.reserve_only_calls, &self.reserve_only_bytes, size);
        }
        if is_commit {
            Self::add_pair(&self.commit_calls, &self.commit_bytes, size);
        }
        if preferred != 0 {
            Self::add_pair(
                &self.preferred_nonzero_calls,
                &self.preferred_nonzero_bytes,
                size,
            );
        }
        if (fl_allocation_type & XMEM_VA_MEM_LARGE_PAGES) != 0 {
            Self::add_pair(
                &self.mem_large_pages_calls,
                &self.mem_large_pages_bytes,
                size,
            );
        }
        if (fl_allocation_type & XMEM_VA_MEM_4MB_PAGES) != 0 {
            Self::add_pair(&self.mem_4mb_pages_calls, &self.mem_4mb_pages_bytes, size);
        }
        if (fl_allocation_type & XMEM_VA_MEM_TITLE) != 0 {
            Self::add_pair(&self.mem_title_calls, &self.mem_title_bytes, size);
        }
        if !is_graphics && !is_physical && is_commit && preferred == 0 {
            Self::add_pair(&self.commit_plain_calls, &self.commit_plain_bytes, size);
        }
        if rebar_eligible {
            Self::add_pair(&self.rebar_eligible_calls, &self.rebar_eligible_bytes, size);
        }
    }

    fn snapshot(&self) -> XMemVirtualAllocStatsSnapshot {
        XMemVirtualAllocStatsSnapshot {
            total_calls: self.total_calls.load(Ordering::Relaxed),
            total_bytes: self.total_bytes.load(Ordering::Relaxed),
            mem_graphics_calls: self.mem_graphics_calls.load(Ordering::Relaxed),
            mem_graphics_bytes: self.mem_graphics_bytes.load(Ordering::Relaxed),
            mem_physical_calls: self.mem_physical_calls.load(Ordering::Relaxed),
            mem_physical_bytes: self.mem_physical_bytes.load(Ordering::Relaxed),
            reserve_only_calls: self.reserve_only_calls.load(Ordering::Relaxed),
            reserve_only_bytes: self.reserve_only_bytes.load(Ordering::Relaxed),
            commit_calls: self.commit_calls.load(Ordering::Relaxed),
            commit_bytes: self.commit_bytes.load(Ordering::Relaxed),
            preferred_nonzero_calls: self.preferred_nonzero_calls.load(Ordering::Relaxed),
            preferred_nonzero_bytes: self.preferred_nonzero_bytes.load(Ordering::Relaxed),
            mem_large_pages_calls: self.mem_large_pages_calls.load(Ordering::Relaxed),
            mem_large_pages_bytes: self.mem_large_pages_bytes.load(Ordering::Relaxed),
            mem_4mb_pages_calls: self.mem_4mb_pages_calls.load(Ordering::Relaxed),
            mem_4mb_pages_bytes: self.mem_4mb_pages_bytes.load(Ordering::Relaxed),
            mem_title_calls: self.mem_title_calls.load(Ordering::Relaxed),
            mem_title_bytes: self.mem_title_bytes.load(Ordering::Relaxed),
            commit_plain_calls: self.commit_plain_calls.load(Ordering::Relaxed),
            commit_plain_bytes: self.commit_plain_bytes.load(Ordering::Relaxed),
            rebar_eligible_calls: self.rebar_eligible_calls.load(Ordering::Relaxed),
            rebar_eligible_bytes: self.rebar_eligible_bytes.load(Ordering::Relaxed),
        }
    }
}

static XMEM_VIRTUAL_ALLOC_STATS: XMemVirtualAllocCounters = XMemVirtualAllocCounters::new();

/// Snapshot process-wide `XMemVirtualAlloc` flag telemetry counters (lock-free, `Relaxed`).
#[must_use]
pub fn xmem_virtual_alloc_stats() -> XMemVirtualAllocStatsSnapshot {
    XMEM_VIRTUAL_ALLOC_STATS.snapshot()
}

static XMEM_DIAG_WARN_COUNT: AtomicU32 = AtomicU32::new(0);

fn try_claim_xmem_diag_warn_slot(counter: &AtomicU32, cap: u32) -> bool {
    counter
        .try_update(Ordering::AcqRel, Ordering::Acquire, |count| {
            (count < cap).then_some(count + 1)
        })
        .is_ok()
}

fn emit_xmem_diag_warn(render: impl FnOnce(u64) -> String) {
    if !try_claim_xmem_diag_warn_slot(&XMEM_DIAG_WARN_COUNT, XMEM_DIAG_WARN_CAP) {
        return;
    }
    let t_ms = crate::trace::diag_elapsed_ms();
    let line = render(t_ms);
    let _ = writeln!(std::io::stderr().lock(), "{line}");
}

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
    /// Non-owning record for a virtual region owned and tracked by
    /// `KernelContext::virtual_memory`. Release goes through
    /// `KernelContext::virtual_free(base, 0, MEM_RELEASE)`.
    Virtual,
}

/// Provenance of a read-only XMem logical extent covering a guest virtual address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GuestLogicalExtentSource {
    /// Exact `XMemAlloc` / `XMemAllocDefault` logical allocation (`requested_size`).
    XMemAlloc,
    /// Disjoint physical-page mapping interval (`XMemState::mappings`, `base -> len`).
    XMemMapping,
}

/// Read-only logical extent covering a guest virtual address inside `XMemState`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestLogicalExtent {
    /// Source table (`XMemAlloc` takes precedence over `XMemMapping`).
    pub source: GuestLogicalExtentSource,
    /// Remaining logical bytes from the queried address to the end of the covering extent.
    pub remaining_bytes: u64,
}

struct XMemAllocationRecord {
    requested_size: usize,
    backing: XMemBacking,
    /// Counts this block in the guest memory ledger until the record is removed.
    _charge: GuestCharge,
}

/// Error returned by direct physical-page scatter/gather I/O helpers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PhysicalPageIoError {
    /// A referenced PFN was zero, never allocated, or already freed.
    InvalidPfn(u64),
    /// The PFN array was too short for `byte_offset + len` (or arithmetic overflowed).
    OutOfBounds,
    /// The host OS failed to allocate physical backing memory.
    AllocationFailed,
}

/// Lazily-allocated anonymous shared memory section backing up to [`PHYS_CHUNK_PAGES`] pages.
struct LazyPhysicalSection {
    page_count: usize,
    section: Mutex<Option<Arc<PhysicalSection>>>,
}

impl LazyPhysicalSection {
    fn new(page_count: usize) -> Self {
        Self {
            page_count,
            section: Mutex::new(None),
        }
    }

    fn existing(&self) -> Option<Arc<PhysicalSection>> {
        self.section
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(Arc::clone)
    }

    fn get_or_alloc(&self) -> Result<Arc<PhysicalSection>, PhysicalPageIoError> {
        let mut guard = self.section.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(sec) = guard.as_ref() {
            return Ok(Arc::clone(sec));
        }
        let bytes = self
            .page_count
            .checked_mul(XMEM_PAGE_SIZE_DEFAULT)
            .ok_or(PhysicalPageIoError::AllocationFailed)?;
        let sec = Arc::new(
            PhysicalSection::allocate(bytes).map_err(|_| PhysicalPageIoError::AllocationFailed)?,
        );
        *guard = Some(Arc::clone(&sec));
        Ok(sec)
    }
}

struct PhysicalChunkEntry {
    start_pfn: u64,
    page_count: usize,
    /// 1 bit per page: set while the PFN is allocated and live.
    live_bitmap: Vec<u64>,
    live_count: usize,
    backing: Arc<LazyPhysicalSection>,
}

impl PhysicalChunkEntry {
    fn new(start_pfn: u64, page_count: usize) -> Self {
        let words = page_count.div_ceil(64);
        let mut live_bitmap = vec![u64::MAX; words];
        let rem = page_count % 64;
        if rem != 0
            && let Some(last) = live_bitmap.last_mut()
        {
            *last = (1u64 << rem) - 1;
        }
        Self {
            start_pfn,
            page_count,
            live_bitmap,
            live_count: page_count,
            backing: Arc::new(LazyPhysicalSection::new(page_count)),
        }
    }

    fn contains_live(&self, pfn: u64) -> Option<usize> {
        let rel = pfn.checked_sub(self.start_pfn)?;
        if rel % XMEM_PFN_STRIDE_64K != 0 {
            return None;
        }
        let idx = usize::try_from(rel / XMEM_PFN_STRIDE_64K).ok()?;
        if idx >= self.page_count {
            return None;
        }
        let word = self.live_bitmap.get(idx / 64)?;
        ((word & (1u64 << (idx % 64))) != 0).then_some(idx)
    }

    fn free_pfn(&mut self, pfn: u64) -> bool {
        let Some(idx) = self.contains_live(pfn) else {
            return false;
        };
        self.live_bitmap[idx / 64] &= !(1u64 << (idx % 64));
        self.live_count = self.live_count.saturating_sub(1);
        true
    }
}

#[derive(Default)]
pub(super) struct XMemState {
    allocs: HashMap<usize, XMemAllocationRecord>,
    /// Disjoint physical-page chunks keyed by `start_pfn`.
    physical_chunks: BTreeMap<u64, PhysicalChunkEntry>,
    active_physical_pages: u64,
    /// Non-empty disjoint mapped intervals (`base -> len`).
    pub(super) mappings: BTreeMap<usize, usize>,
    /// Reverse index from 64 KiB-aligned guest VA to its currently mapped PFN.
    va_to_pfn: HashMap<usize, u64>,
    /// Reverse index from live PFN to every 64 KiB-aligned guest VA currently mapped to it.
    pfn_to_vas: HashMap<u64, Vec<usize>>,
    next_page_id: u64,
    allocated_virtual_bytes: u64,
    allocated_physical_bytes: u64,
    peak_allocated_bytes: u64,
}

impl XMemState {
    /// Resolve the read-only logical extent covering `addr`, checking exact `XMemAlloc`
    /// `requested_size` entries before disjoint `XMemState::mappings` (`base -> len`) intervals.
    pub(super) fn query_logical_extent(&self, addr: usize) -> Option<GuestLogicalExtent> {
        if addr == 0 {
            return None;
        }
        if let Some(remaining_bytes) = self.allocs.iter().find_map(|(&base, rec)| {
            if rec.requested_size == 0 {
                return None;
            }
            let end = base.checked_add(rec.requested_size)?;
            (addr >= base && addr < end).then(|| (end - addr) as u64)
        }) {
            return Some(GuestLogicalExtent {
                source: GuestLogicalExtentSource::XMemAlloc,
                remaining_bytes,
            });
        }
        let (&base, &len) = self.mappings.range(..=addr).next_back()?;
        if len == 0 {
            return None;
        }
        let end = base.checked_add(len)?;
        (addr < end).then(|| GuestLogicalExtent {
            source: GuestLogicalExtentSource::XMemMapping,
            remaining_bytes: (end - addr) as u64,
        })
    }

    fn update_peak(&mut self) {
        let total = self
            .allocated_virtual_bytes
            .saturating_add(self.allocated_physical_bytes);
        if total > self.peak_allocated_bytes {
            self.peak_allocated_bytes = total;
        }
    }

    fn lookup_pfn(&self, pfn: u64) -> Option<(Arc<LazyPhysicalSection>, usize)> {
        if pfn == 0 {
            return None;
        }
        let (_, chunk) = self.physical_chunks.range(..=pfn).next_back()?;
        let page_idx = chunk.contains_live(pfn)?;
        Some((Arc::clone(&chunk.backing), page_idx))
    }

    fn unmap_va_pfn_range(&mut self, start: usize, end: usize) {
        if start >= end || self.va_to_pfn.is_empty() {
            return;
        }
        let aligned_start = start & !(XMEM_PAGE_SIZE_DEFAULT - 1);
        let aligned_end = end
            .saturating_add(XMEM_PAGE_SIZE_DEFAULT - 1)
            .checked_div(XMEM_PAGE_SIZE_DEFAULT)
            .map_or(usize::MAX, |pages| {
                pages.saturating_mul(XMEM_PAGE_SIZE_DEFAULT)
            });
        if aligned_end.saturating_sub(aligned_start) / XMEM_PAGE_SIZE_DEFAULT <= 64 {
            let mut page = aligned_start;
            while page < aligned_end {
                if let Some(pfn) = self.va_to_pfn.remove(&page)
                    && let Some(vas) = self.pfn_to_vas.get_mut(&pfn)
                {
                    vas.retain(|&v| v != page);
                    if vas.is_empty() {
                        self.pfn_to_vas.remove(&pfn);
                    }
                }
                let Some(next) = page.checked_add(XMEM_PAGE_SIZE_DEFAULT) else {
                    break;
                };
                page = next;
            }
        } else {
            let removed: Vec<(usize, u64)> = self
                .va_to_pfn
                .iter()
                .filter_map(|(&va, &pfn)| {
                    (va >= aligned_start && va < aligned_end).then_some((va, pfn))
                })
                .collect();
            for (va, pfn) in removed {
                self.va_to_pfn.remove(&va);
                if let Some(vas) = self.pfn_to_vas.get_mut(&pfn) {
                    vas.retain(|&v| v != va);
                    if vas.is_empty() {
                        self.pfn_to_vas.remove(&pfn);
                    }
                }
            }
        }
    }

    fn bind_va_pfn(&mut self, page_va: usize, pfn: u64) {
        if let Some(old_pfn) = self.va_to_pfn.insert(page_va, pfn) {
            if old_pfn == pfn {
                return;
            }
            if let Some(vas) = self.pfn_to_vas.get_mut(&old_pfn) {
                vas.retain(|&v| v != page_va);
                if vas.is_empty() {
                    self.pfn_to_vas.remove(&old_pfn);
                }
            }
        }
        let vas = self.pfn_to_vas.entry(pfn).or_default();
        if !vas.contains(&page_va) {
            vas.push(page_va);
        }
    }

    fn free_pfn(&mut self, pfn: u64) -> bool {
        if pfn == 0 {
            return false;
        }
        let Some((&start_pfn, chunk)) = self.physical_chunks.range_mut(..=pfn).next_back() else {
            return false;
        };
        if !chunk.free_pfn(pfn) {
            return false;
        }
        if chunk.live_count == 0 {
            self.physical_chunks.remove(&start_pfn);
        }
        if let Some(vas) = self.pfn_to_vas.remove(&pfn) {
            for va in vas {
                if self.va_to_pfn.get(&va).copied() == Some(pfn) {
                    self.va_to_pfn.remove(&va);
                }
            }
        }
        self.active_physical_pages = self.active_physical_pages.saturating_sub(1);
        self.allocated_physical_bytes = self
            .allocated_physical_bytes
            .saturating_sub(XMEM_PAGE_SIZE_DEFAULT as u64);
        true
    }
}

/// Validate that all 64 KiB physical pages touched by `[byte_offset .. byte_offset + byte_len)`
/// are currently live and valid PFNs without allocating backing OS sections.
pub(crate) fn validate_physical_pages(
    pfns: &[u64],
    byte_offset: usize,
    byte_len: usize,
) -> Result<(), PhysicalPageIoError> {
    if byte_len == 0 {
        return Ok(());
    }
    let end_off = byte_offset
        .checked_add(byte_len)
        .ok_or(PhysicalPageIoError::OutOfBounds)?;
    let start_page = byte_offset / XMEM_PAGE_SIZE_DEFAULT;
    let end_page = end_off.div_ceil(XMEM_PAGE_SIZE_DEFAULT);
    if end_page > pfns.len() {
        return Err(PhysicalPageIoError::OutOfBounds);
    }
    let guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
    for &pfn in &pfns[start_page..end_page] {
        if guard.lookup_pfn(pfn).is_none() {
            return Err(PhysicalPageIoError::InvalidPfn(pfn));
        }
    }
    Ok(())
}

/// Resolve all currently mapped guest virtual address ranges covered by a physical-page write
/// of `byte_len` bytes starting at `byte_offset` across `pfns`.
///
/// Adjacent or overlapping resolved ranges are sorted and coalesced before returning. The
/// `XMEM_STATE` mutex is released before returning so callers never invoke callbacks under the lock.
pub(crate) fn mapped_ranges_for_physical_write(
    pfns: &[u64],
    byte_offset: usize,
    byte_len: usize,
) -> Vec<(u64, usize)> {
    if byte_len == 0 {
        return Vec::new();
    }
    let Some(end_off) = byte_offset.checked_add(byte_len) else {
        return Vec::new();
    };
    let start_page = byte_offset / XMEM_PAGE_SIZE_DEFAULT;
    let end_page = end_off.div_ceil(XMEM_PAGE_SIZE_DEFAULT);
    if start_page >= end_page || end_page > pfns.len() {
        return Vec::new();
    }
    let mut out = Vec::new();
    {
        let guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
        if guard.pfn_to_vas.is_empty() {
            return Vec::new();
        }
        let mut remaining = byte_len;
        let mut cur_page_off = byte_offset % XMEM_PAGE_SIZE_DEFAULT;
        for &pfn in &pfns[start_page..end_page] {
            let take = (XMEM_PAGE_SIZE_DEFAULT - cur_page_off).min(remaining);
            if let Some(vas) = guard.pfn_to_vas.get(&pfn) {
                for &base_va in vas {
                    if let Some(va) = (base_va as u64).checked_add(cur_page_off as u64)
                        && va != 0
                        && take > 0
                    {
                        out.push((va, take));
                    }
                }
            }
            remaining -= take;
            cur_page_off = 0;
        }
    }
    if out.len() <= 1 {
        return out;
    }
    out.sort_unstable_by_key(|&(va, len)| (va, len));
    let mut write = 0usize;
    for read in 1..out.len() {
        let (next_va, next_len) = out[read];
        let (cur_va, cur_len) = out[write];
        let cur_end = cur_va.saturating_add(cur_len as u64);
        let next_end = next_va.saturating_add(next_len as u64);
        if next_va <= cur_end {
            out[write].1 =
                usize::try_from(cur_end.max(next_end).saturating_sub(cur_va)).unwrap_or(cur_len);
        } else {
            write += 1;
            out[write] = (next_va, next_len);
        }
    }
    out.truncate(write + 1);
    out
}

/// Write `src` across the 64 KiB physical pages listed in `pfns`, starting at `byte_offset`.
///
/// Validates all touched PFNs and ensures backing sections are allocated before copying
/// any bytes, so errors leave destination pages unmodified.
pub(crate) fn write_physical_pages(
    pfns: &[u64],
    byte_offset: usize,
    src: &[u8],
) -> Result<(), PhysicalPageIoError> {
    if src.is_empty() {
        return Ok(());
    }
    let end_off = byte_offset
        .checked_add(src.len())
        .ok_or(PhysicalPageIoError::OutOfBounds)?;
    let start_page = byte_offset / XMEM_PAGE_SIZE_DEFAULT;
    let end_page = end_off.div_ceil(XMEM_PAGE_SIZE_DEFAULT);
    if end_page > pfns.len() {
        return Err(PhysicalPageIoError::OutOfBounds);
    }

    // Level 1 lock only: snapshot live chunk handles without touching OS allocations.
    let resolved: Vec<(Arc<LazyPhysicalSection>, usize)> = {
        let guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::with_capacity(end_page - start_page);
        for &pfn in &pfns[start_page..end_page] {
            let entry = guard
                .lookup_pfn(pfn)
                .ok_or(PhysicalPageIoError::InvalidPfn(pfn))?;
            out.push(entry);
        }
        out
    };

    // Level 2 lock: ensure all backing sections exist before mutating any page.
    let mut sections: Vec<(Arc<PhysicalSection>, usize)> = Vec::with_capacity(resolved.len());
    for (lazy, page_idx) in resolved {
        let sec = lazy.get_or_alloc()?;
        sections.push((sec, page_idx));
    }

    let mut src_pos = 0usize;
    let mut cur_page_off = byte_offset % XMEM_PAGE_SIZE_DEFAULT;
    for (sec, page_idx) in sections {
        let avail = XMEM_PAGE_SIZE_DEFAULT - cur_page_off;
        let take = avail.min(src.len() - src_pos);
        let sec_off = page_idx
            .checked_mul(XMEM_PAGE_SIZE_DEFAULT)
            .and_then(|base| base.checked_add(cur_page_off))
            .ok_or(PhysicalPageIoError::OutOfBounds)?;
        sec.write_at(sec_off, &src[src_pos..src_pos + take])
            .map_err(|_| PhysicalPageIoError::OutOfBounds)?;
        src_pos += take;
        cur_page_off = 0;
    }
    Ok(())
}

/// Read `dst.len()` bytes across the 64 KiB physical pages listed in `pfns`, starting at `byte_offset`.
///
/// Pages whose backing chunk has never been mapped or written read as zeros without
/// allocating OS memory.
pub(crate) fn read_physical_pages(
    pfns: &[u64],
    byte_offset: usize,
    dst: &mut [u8],
) -> Result<(), PhysicalPageIoError> {
    if dst.is_empty() {
        return Ok(());
    }
    let end_off = byte_offset
        .checked_add(dst.len())
        .ok_or(PhysicalPageIoError::OutOfBounds)?;
    let start_page = byte_offset / XMEM_PAGE_SIZE_DEFAULT;
    let end_page = end_off.div_ceil(XMEM_PAGE_SIZE_DEFAULT);
    if end_page > pfns.len() {
        return Err(PhysicalPageIoError::OutOfBounds);
    }

    // Level 1 lock only: snapshot live chunk handles.
    let resolved: Vec<(Arc<LazyPhysicalSection>, usize)> = {
        let guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::with_capacity(end_page - start_page);
        for &pfn in &pfns[start_page..end_page] {
            let entry = guard
                .lookup_pfn(pfn)
                .ok_or(PhysicalPageIoError::InvalidPfn(pfn))?;
            out.push(entry);
        }
        out
    };

    let mut dst_pos = 0usize;
    let mut cur_page_off = byte_offset % XMEM_PAGE_SIZE_DEFAULT;
    for (lazy, page_idx) in resolved {
        let avail = XMEM_PAGE_SIZE_DEFAULT - cur_page_off;
        let take = avail.min(dst.len() - dst_pos);
        if let Some(sec) = lazy.existing() {
            let sec_off = page_idx
                .checked_mul(XMEM_PAGE_SIZE_DEFAULT)
                .and_then(|base| base.checked_add(cur_page_off))
                .ok_or(PhysicalPageIoError::OutOfBounds)?;
            sec.read_at(sec_off, &mut dst[dst_pos..dst_pos + take])
                .map_err(|_| PhysicalPageIoError::OutOfBounds)?;
        } else {
            dst[dst_pos..dst_pos + take].fill(0);
        }
        dst_pos += take;
        cur_page_off = 0;
    }
    Ok(())
}

/// Resolve a slice of non-zero PFNs into allocated `PhysicalSection` handles.
/// Returns `None` if any PFN is invalid/freed or OS section allocation fails.
fn resolve_physical_pfns(pfns: &[u64]) -> Option<Vec<(Arc<PhysicalSection>, usize)>> {
    let lazy_refs: Vec<(Arc<LazyPhysicalSection>, usize)> = {
        let guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let mut out = Vec::with_capacity(pfns.len());
        for &pfn in pfns {
            out.push(guard.lookup_pfn(pfn)?);
        }
        out
    };
    let mut out = Vec::with_capacity(lazy_refs.len());
    for (lazy, page_idx) in lazy_refs {
        let sec = lazy.get_or_alloc().ok()?;
        out.push((sec, page_idx));
    }
    Some(out)
}

/// Coalesce consecutive pages from the same `PhysicalSection` into [`PhysicalMapping`] runs.
fn coalesce_physical_runs(resolved: Vec<(Arc<PhysicalSection>, usize)>) -> Vec<PhysicalMapping> {
    let mut runs: Vec<PhysicalMapping> = Vec::new();
    for (idx, (section, page_idx)) in resolved.into_iter().enumerate() {
        let va_offset = idx * XMEM_PAGE_SIZE_DEFAULT;
        let sec_offset = (page_idx as u64) * (XMEM_PAGE_SIZE_DEFAULT as u64);
        if let Some(last) = runs.last_mut()
            && Arc::ptr_eq(&last.section, &section)
            && last.va_offset + last.len == va_offset
            && last.section_offset + last.len as u64 == sec_offset
        {
            last.len += XMEM_PAGE_SIZE_DEFAULT;
            continue;
        }
        runs.push(PhysicalMapping {
            va_offset,
            len: XMEM_PAGE_SIZE_DEFAULT,
            section,
            section_offset: sec_offset,
        });
    }
    runs
}

pub(super) static XMEM_STATE: LazyLock<Mutex<XMemState>> = LazyLock::new(|| {
    Mutex::new(XMemState {
        next_page_id: XMEM_PFN_STRIDE_64K,
        ..XMemState::default()
    })
});

fn xmem_trace(render: impl FnOnce() -> String) {
    if crate::trace::should_trace_capped(crate::trace::HleTraceCategory::Xmem) {
        crate::trace::record_hle_call(render());
    }
}

#[cfg(test)]
pub(crate) enum XMemMappingOp {
    Map { start: usize, len: usize },
    Unmap { start: usize, end: usize },
}
#[cfg(not(test))]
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

#[cfg(test)]
pub(crate) fn xmem_apply_mapping_ops(ops: &[XMemMappingOp]) {
    xmem_apply_mapping_ops_with_pfns(ops, &[]);
}

#[cfg(not(test))]
pub(super) fn xmem_apply_mapping_ops(ops: &[XMemMappingOp]) {
    xmem_apply_mapping_ops_with_pfns(ops, &[]);
}

#[cfg(test)]
pub(crate) fn xmem_apply_mapping_ops_with_pfns(
    ops: &[XMemMappingOp],
    pfn_bindings: &[(usize, u64)],
) {
    xmem_apply_mapping_ops_with_pfns_inner(ops, pfn_bindings);
}

/// Remove reverse PFN-to-VA mappings overlapping `[start, end)`.
///
/// Idempotent with respect to explicit `XMemMapPhysicalPages` unmaps.
pub(crate) fn xmem_prune_va_pfn_range(start: usize, end: usize) {
    if start >= end {
        return;
    }
    let mut guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
    guard.unmap_va_pfn_range(start, end);
}

#[cfg(not(test))]
pub(super) fn xmem_apply_mapping_ops_with_pfns(
    ops: &[XMemMappingOp],
    pfn_bindings: &[(usize, u64)],
) {
    xmem_apply_mapping_ops_with_pfns_inner(ops, pfn_bindings);
}

fn xmem_apply_mapping_ops_with_pfns_inner(ops: &[XMemMappingOp], pfn_bindings: &[(usize, u64)]) {
    if ops.is_empty() && pfn_bindings.is_empty() {
        return;
    }
    let mut guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
    for op in ops {
        match *op {
            XMemMappingOp::Unmap { start, end } => {
                xmem_remove_mappings_in_range(&mut guard.mappings, start, end);
                guard.unmap_va_pfn_range(start, end);
            }
            XMemMappingOp::Map { start, len } => {
                let end = start.saturating_add(len);
                xmem_remove_mappings_in_range(&mut guard.mappings, start, end);
                guard.unmap_va_pfn_range(start, end);
                if len > 0 {
                    guard.mappings.insert(start, len);
                }
            }
        }
    }
    for &(page_va, pfn) in pfn_bindings {
        if page_va != 0 && pfn != 0 {
            guard.bind_va_pfn(page_va, pfn);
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
///
/// [`XMemBacking::Virtual`] is non-owning (owned by `KernelContext::virtual_memory`) and must be
/// released via `KernelContext::virtual_free`, never via `HostMemory::free` here.
unsafe fn xmem_release_backing(address: usize, backing: XMemBacking) {
    match backing {
        XMemBacking::Heap { size, alignment } => {
            if let Ok(layout) = Layout::from_size_align(size, alignment) {
                // SAFETY: `address` was allocated by `alloc_zeroed` with this exact layout.
                unsafe { dealloc(address as *mut u8, layout) };
            }
        }
        XMemBacking::Virtual => {}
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
        let Some(reserve_size) = xmem_align_up(requested, ALLOCATION_GRANULARITY) else {
            return std::ptr::null_mut();
        };
        if !reserve_size.is_multiple_of(ALLOCATION_GRANULARITY) {
            return std::ptr::null_mut();
        }
        let base = kernel.virtual_alloc_with_origin_and_align(
            0,
            reserve_size,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
            VirtualAllocationOrigin::XMemAllocDefault,
            alignment,
        );
        if base == 0 {
            return std::ptr::null_mut();
        }
        (base as *mut c_void, XMemBacking::Virtual)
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

    let charge = match &backing {
        XMemBacking::Heap { size, .. } => {
            let ledger = kernel.map_or_else(
                || Arc::clone(detached_ledger()),
                KernelContext::guest_memory_ledger,
            );
            GuestCharge::new(
                ledger,
                VirtualAllocationOrigin::XMemAllocDefault,
                false,
                *size,
                0,
            )
        }
        // Tracked virtual allocations are charged directly by `KernelContext::virtual_memory`.
        XMemBacking::Virtual => GuestCharge::default(),
    };
    let mut guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
    let key = ptr as usize;
    if let Some(existing) = guard.allocs.get(&key) {
        if matches!(backing, XMemBacking::Virtual)
            && matches!(existing.backing, XMemBacking::Virtual)
        {
            // OS virtual memory guarantees two live reservations cannot share `key`; any prior
            // `Virtual` entry here was freed externally via `VirtualFree` and is stale.
            if let Some(stale) = guard.allocs.remove(&key) {
                guard.allocated_virtual_bytes = guard
                    .allocated_virtual_bytes
                    .saturating_sub(stale.requested_size as u64);
            }
        } else {
            drop(guard);
            match backing {
                XMemBacking::Virtual => {
                    if let Some(kernel) = kernel
                        && !kernel.virtual_free(key, 0, MEM_RELEASE)
                    {
                        emit_xmem_diag_warn(|t_ms| {
                            format!(
                                "[nyxia-xmem] warn t_ms={t_ms} op=XMemAllocDefault reason=collision_release_failed"
                            )
                        });
                    }
                }
                heap => {
                    // SAFETY: `ptr`/`heap` were just created above and never inserted.
                    unsafe { xmem_release_backing(key, heap) };
                }
            }
            return std::ptr::null_mut();
        }
    }
    guard.allocs.insert(
        key,
        XMemAllocationRecord {
            requested_size: requested,
            backing,
            _charge: charge,
        },
    );
    guard.allocated_virtual_bytes = guard
        .allocated_virtual_bytes
        .saturating_add(requested as u64);
    guard.update_peak();
    ptr
}

/// Returns whether `address` removed a tracked default allocation and released its backing.
fn xmem_free_default(
    address: *mut c_void,
    _attributes: u64,
    kernel: Option<&KernelContext>,
) -> bool {
    if address.is_null() {
        return false;
    }
    let key = address as usize;
    let record = {
        let mut guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(record) = guard.allocs.remove(&key) else {
            return false;
        };
        guard.allocated_virtual_bytes = guard
            .allocated_virtual_bytes
            .saturating_sub(record.requested_size as u64);
        record
    };
    match record.backing {
        XMemBacking::Virtual => {
            let still_tracked = match kernel {
                Some(ctx) => {
                    if ctx.virtual_free(key, 0, MEM_RELEASE) {
                        return true;
                    }
                    // Do not restore a stale entry if the reservation was already freed externally.
                    ctx.query_virtual_allocation(key).is_some()
                }
                None => true,
            };
            if still_tracked {
                // Fail closed: restore the tracking record if `virtual_free` failed on a live
                // allocation (e.g. non-evictable pin) or no `KernelContext` is active.
                let mut guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
                if !guard.allocs.contains_key(&key) {
                    guard.allocated_virtual_bytes = guard
                        .allocated_virtual_bytes
                        .saturating_add(record.requested_size as u64);
                    guard.update_peak();
                    guard.allocs.insert(key, record);
                }
            }
            false
        }
        heap => {
            // SAFETY: the removed record proves `address` was allocated with this heap layout.
            unsafe { xmem_release_backing(key, heap) };
            true
        }
    }
}

/// Allocate guest memory through the current title's `XMemAlloc` hook pair when resolved
/// and the calling thread is not already inside a hook; otherwise use the default allocator.
pub fn xmem_alloc_guest(kernel: &KernelContext, size: usize, attributes: u64) -> *mut c_void {
    if let Some((alloc_raw, _)) = xmem_resolve_hooks(kernel)
        && crate::error::may_invoke_guest_callback(alloc_raw)
    {
        if let Some(depth_guard) = XMemHookDepthGuard::try_enter() {
            // SAFETY: the resolved table entry is non-zero and follows the public
            // `XMemAlloc(size, attributes) -> void*` Win64 hook contract.
            let hook = unsafe { std::mem::transmute::<usize, XMemAllocHook>(alloc_raw) };
            // SAFETY: as above.
            let ptr = call_guest(|| unsafe { hook(size, attributes) });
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
            // SAFETY: the resolved table entry is non-zero and follows the public
            // `XMemFree(address, attributes)` Win64 hook contract.
            let hook = unsafe { std::mem::transmute::<usize, XMemFreeHook>(free_raw) };
            // SAFETY: as above.
            call_guest(|| unsafe { hook(address, attributes) });
            drop(depth_guard);
            xmem_trace_free(attributes, "hook", "ok");
            return;
        }
        let freed = xmem_free_default(address, attributes, Some(kernel));
        xmem_trace_free(attributes, "nested", if freed { "ok" } else { "ignored" });
        return;
    }
    let freed = xmem_free_default(address, attributes, Some(kernel));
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
        // SAFETY: the resolved table entry is non-zero and follows the public
        // `XMemAlloc(size, attributes) -> void*` Win64 hook contract.
        let hook = unsafe { std::mem::transmute::<usize, XMemAllocHook>(alloc_raw) };
        // SAFETY: as above.
        let ptr = call_guest(|| unsafe { hook(size, attributes) });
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
    let freed = xmem_free_default(address, attributes, None);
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
    let kernel = KernelContext::current();
    let freed = xmem_free_default(address, attributes, kernel.as_deref());
    xmem_trace_free(attributes, "default", if freed { "ok" } else { "ignored" });
}
}

nyxia_guest_fn! {
pub(crate) unsafe extern "win64" fn win64_xmem_allocate_physical_pages(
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
    let ids: Vec<u64> = {
        let mut guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
        let Some(pfn_span) = count.checked_mul(XMEM_PFN_STRIDE_64K) else {
            drop(guard);
            xmem_trace(|| {
                format!(
                    "XMemAllocatePhysicalPages(flags={flags:#x}, num_pages_ptr={num_pages_ptr:#x}, page_numbers={page_numbers_ptr:#x}, count={count}) -> 0 (page_id_overflow)"
                )
            });
            return 0;
        };
        let Some(end_id) = guard.next_page_id.checked_add(pfn_span) else {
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
        let mut cursor = start_id;
        let mut remaining = count as usize;
        while remaining > 0 {
            let chunk_pages = remaining.min(PHYS_CHUNK_PAGES);
            guard
                .physical_chunks
                .insert(cursor, PhysicalChunkEntry::new(cursor, chunk_pages));
            cursor += (chunk_pages as u64) * XMEM_PFN_STRIDE_64K;
            remaining -= chunk_pages;
        }
        guard.active_physical_pages = guard.active_physical_pages.saturating_add(count);
        guard.allocated_physical_bytes = guard.allocated_physical_bytes.saturating_add(total_bytes);
        guard.update_peak();
        (0..count)
            .map(|offset| start_id + offset * XMEM_PFN_STRIDE_64K)
            .collect()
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
pub(crate) unsafe extern "win64" fn win64_xmem_free_physical_pages(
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
        for id in ids {
            if guard.free_pfn(id) {
                freed_count += 1;
            }
        }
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
pub(crate) unsafe extern "win64" fn win64_xmem_map_physical_pages(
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
        let unmap = PhysicalChange {
            addr: va,
            len: total_size,
            runs: Vec::new(),
        };
        match ctx.change_physical("XMemMapPhysicalPages", &[unmap]) {
            Ok(()) => {
                xmem_apply_mapping_ops(&[XMemMappingOp::Unmap { start: va, end }]);
                trace_result(va);
                return va as *mut c_void;
            }
            Err(refused) if refused.check == Check::NotPhysical && refused.addr == va => {
                if !ctx.virtual_free(va, total_size, MEM_DECOMMIT) {
                    emit_xmem_diag_warn(|t_ms| {
                        format!(
                            "[nyxia-xmem] warn t_ms={t_ms} op=XMemMapPhysicalPages reason=unmap_decommit_failed va=0x{va:x} pages={num_pages} size=0x{total_size:x}"
                        )
                    });
                    trace_result(0);
                    return std::ptr::null_mut();
                }
                xmem_apply_mapping_ops(&[XMemMappingOp::Unmap { start: va, end }]);
                trace_result(va);
                return va as *mut c_void;
            }
            Err(refused) => {
                emit_xmem_diag_warn(|t_ms| {
                    format!(
                        "[nyxia-xmem] warn t_ms={t_ms} op=XMemMapPhysicalPages reason=unmap_physical_failed va=0x{va:x} pages={num_pages} size=0x{total_size:x} {}",
                        refused.report()
                    )
                });
                trace_result(0);
                return std::ptr::null_mut();
            }
        }
    }
    // A range that runs over two physical reservations is split where they meet.
    let kind = ctx.is_physical_range(va, total_size).or_else(|| {
        (ctx.is_physical_range(va, ALLOCATION_GRANULARITY) == Some(true)).then_some(true)
    });
    let Some(is_physical) = kind else {
        emit_xmem_diag_warn(|t_ms| {
            format!(
                "[nyxia-xmem] warn t_ms={t_ms} op=XMemMapPhysicalPages reason=unknown_va_range va=0x{va:x} pages={num_pages} size=0x{total_size:x}"
            )
        });
        trace_result(0);
        return std::ptr::null_mut();
    };
    if is_physical {
        if !va.is_multiple_of(ALLOCATION_GRANULARITY) {
            emit_xmem_diag_warn(|t_ms| {
                format!(
                    "[nyxia-xmem] warn t_ms={t_ms} op=XMemMapPhysicalPages reason=misaligned_physical_va va=0x{va:x} pages={num_pages} size=0x{total_size:x}"
                )
            });
            set_last_error(ERROR_INVALID_PARAMETER);
            trace_result(0);
            return std::ptr::null_mut();
        }
        let pfns: Vec<u64> = (0..num_pages)
            // SAFETY: caller guarantees `page_numbers` has `num_pages` readable `u64` elements.
            .map(|index| unsafe { *page_numbers.add(index) })
            .collect();
        let Some(resolved) = resolve_physical_pfns(&pfns) else {
            emit_xmem_diag_warn(|t_ms| {
                format!(
                    "[nyxia-xmem] warn t_ms={t_ms} op=XMemMapPhysicalPages reason=resolve_pfns_failed va=0x{va:x} pages={num_pages} size=0x{total_size:x}"
                )
            });
            set_last_error(ERROR_INVALID_PARAMETER);
            trace_result(0);
            return std::ptr::null_mut();
        };
        let map = PhysicalChange {
            addr: va,
            len: total_size,
            runs: coalesce_physical_runs(resolved),
        };
        match ctx.change_physical("XMemMapPhysicalPages", std::slice::from_ref(&map)) {
            Ok(()) => {
                let mut ops = Vec::with_capacity(map.runs.len() + 1);
                ops.push(XMemMappingOp::Unmap { start: va, end });
                for run in &map.runs {
                    ops.push(XMemMappingOp::Map {
                        start: va + run.va_offset,
                        len: run.len,
                    });
                }
                xmem_apply_mapping_ops_with_pfns(
                    &ops,
                    &pfns
                        .iter()
                        .enumerate()
                        .map(|(i, &pfn)| (va + i * XMEM_PAGE_SIZE_DEFAULT, pfn))
                        .collect::<Vec<_>>(),
                );
                trace_result(va);
                return va as *mut c_void;
            }
            Err(refused) => {
                emit_xmem_diag_warn(|t_ms| {
                    format!(
                        "[nyxia-xmem] warn t_ms={t_ms} op=XMemMapPhysicalPages reason=map_physical_runs_failed va=0x{va:x} pages={num_pages} size=0x{total_size:x} {}",
                        refused.report()
                    )
                });
                trace_result(0);
                return std::ptr::null_mut();
            }
        }
    }
    // Non-physical reservation fallback: unmap existing pages first, then commit the range.
    if !ctx.virtual_free(va, total_size, MEM_DECOMMIT) {
        emit_xmem_diag_warn(|t_ms| {
            format!(
                "[nyxia-xmem] warn t_ms={t_ms} op=XMemMapPhysicalPages reason=fallback_decommit_failed va=0x{va:x} pages={num_pages} size=0x{total_size:x}"
            )
        });
        trace_result(0);
        return std::ptr::null_mut();
    }
    let mapped = ctx.virtual_alloc(va, total_size, MEM_COMMIT, PAGE_READWRITE);
    if mapped == 0 {
        emit_xmem_diag_warn(|t_ms| {
            format!(
                "[nyxia-xmem] warn t_ms={t_ms} op=XMemMapPhysicalPages reason=fallback_commit_failed va=0x{va:x} pages={num_pages} size=0x{total_size:x}"
            )
        });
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
    // Pre-resolve every entry, so that an unknown address, an invalid page number or a misaligned
    // address fails the call before anything is changed.
    let mut resolved_sections: Vec<Option<(Arc<PhysicalSection>, usize)>> = vec![None; num_pages];
    let mut target_kinds: Vec<Option<bool>> = Vec::with_capacity(num_pages);
    let mut failed = false;
    let mut fail_diag: Option<(&'static str, usize, usize)> = None;
    for (index, &va) in vas.iter().enumerate() {
        let kind = if va == 0 || va.checked_add(XMEM_PAGE_SIZE_DEFAULT).is_none() {
            None
        } else {
            ctx.is_physical_range(va, XMEM_PAGE_SIZE_DEFAULT)
        };
        if kind.is_none() {
            fail_diag = Some(("unknown_va_range", index, va));
            failed = true;
            break;
        }
        target_kinds.push(kind);
        if kind != Some(true) {
            continue;
        }
        if !va.is_multiple_of(ALLOCATION_GRANULARITY) {
            fail_diag = Some(("misaligned_physical_va", index, va));
            failed = true;
            break;
        }
        if let Some(entries) = &pfns
            && entries[index] != 0
        {
            let pfn = entries[index];
            let lazy = {
                let guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
                guard.lookup_pfn(pfn)
            };
            let Some((lazy_sec, page_idx)) = lazy else {
                fail_diag = Some(("invalid_pfn", index, va));
                failed = true;
                break;
            };
            let Ok(sec) = lazy_sec.get_or_alloc() else {
                fail_diag = Some(("section_alloc_failed", index, va));
                failed = true;
                break;
            };
            resolved_sections[index] = Some((sec, page_idx));
        }
    }
    if failed {
        if let Some((reason, index, va)) = fail_diag {
            emit_xmem_diag_warn(|t_ms| {
                format!(
                    "[nyxia-xmem] warn t_ms={t_ms} op=XMemMapPhysicalPagesScatter reason={reason} page_idx={index} pages={num_pages} va=0x{va:x}"
                )
            });
        }
        set_last_error(ERROR_INVALID_PARAMETER);
        trace_result(0);
        return 0;
    }

    // The pages of physical reservations are changed in one step, all or none. The other pages,
    // which the console has no such call for, follow in order.
    let mut changes: Vec<PhysicalChange> = Vec::new();
    let mut ops: Vec<XMemMappingOp> = Vec::with_capacity(num_pages);
    let mut others: Vec<usize> = Vec::new();
    let mut i = 0usize;
    while i < num_pages {
        let va = vas[i];
        if target_kinds[i] != Some(true) {
            others.push(i);
            i += 1;
            continue;
        }
        let pfn = pfns.as_ref().map_or(0, |entries| entries[i]);
        let mut run_len = XMEM_PAGE_SIZE_DEFAULT;
        let mut j = i + 1;
        if pfn == 0 {
            while j < num_pages
                && target_kinds[j] == Some(true)
                && pfns.as_ref().map_or(0, |entries| entries[j]) == 0
                && vas[j] == va.saturating_add(run_len)
            {
                run_len += XMEM_PAGE_SIZE_DEFAULT;
                j += 1;
            }
            changes.push(PhysicalChange {
                addr: va,
                len: run_len,
                runs: Vec::new(),
            });
            ops.push(XMemMappingOp::Unmap {
                start: va,
                end: va + run_len,
            });
            i = j;
            continue;
        }
        let Some((sec, page_idx)) = resolved_sections[i].take() else {
            fail_diag = Some(("missing_resolved_section", i, va));
            failed = true;
            break;
        };
        let sec_offset = (page_idx as u64) * (XMEM_PAGE_SIZE_DEFAULT as u64);
        while j < num_pages && target_kinds[j] == Some(true) {
            if vas[j] != va.saturating_add(run_len) {
                break;
            }
            let Some((next_sec, next_idx)) = resolved_sections[j].as_ref() else {
                break;
            };
            let next_off = (*next_idx as u64) * (XMEM_PAGE_SIZE_DEFAULT as u64);
            if Arc::ptr_eq(&sec, next_sec) && next_off == sec_offset + run_len as u64 {
                run_len += XMEM_PAGE_SIZE_DEFAULT;
                resolved_sections[j] = None;
                j += 1;
            } else {
                break;
            }
        }
        changes.push(PhysicalChange {
            addr: va,
            len: run_len,
            runs: vec![PhysicalMapping {
                va_offset: 0,
                len: run_len,
                section: sec,
                section_offset: sec_offset,
            }],
        });
        ops.push(XMemMappingOp::Map {
            start: va,
            len: run_len,
        });
        i = j;
    }
    if !failed
        && !changes.is_empty()
        && let Err(refused) = ctx.change_physical("XMemMapPhysicalPagesScatter", &changes)
    {
        let index = vas
            .iter()
            .position(|&va| va <= refused.addr && refused.addr - va < XMEM_PAGE_SIZE_DEFAULT)
            .unwrap_or(0);
        let unmaps = pfns.as_ref().map_or(0, |entries| entries[index]) == 0;
        let reason = if unmaps {
            "unmap_physical_failed"
        } else {
            "map_physical_runs_failed"
        };
        emit_xmem_diag_warn(|t_ms| {
            format!(
                "[nyxia-xmem] warn t_ms={t_ms} op=XMemMapPhysicalPagesScatter reason={reason} page_idx={index} pages={num_pages} va=0x{:x} {}",
                vas[index],
                refused.report()
            )
        });
        trace_result(0);
        return 0;
    }
    let physical_changes_applied = !failed && !changes.is_empty();
    if failed {
        ops.clear();
        others.clear();
    }

    for i in others {
        let va = vas[i];
        let pfn = pfns.as_ref().map_or(0, |entries| entries[i]);
        let Some(end) = va.checked_add(XMEM_PAGE_SIZE_DEFAULT) else {
            fail_diag = Some(("va_overflow", i, va));
            failed = true;
            break;
        };
        if pfn == 0 {
            if !ctx.virtual_free(va, XMEM_PAGE_SIZE_DEFAULT, MEM_DECOMMIT) {
                fail_diag = Some(("unmap_decommit_failed", i, va));
                failed = true;
                break;
            }
            ops.push(XMemMappingOp::Unmap { start: va, end });
        } else {
            // Non-physical reservation fallback: unmap existing page first, then commit.
            if !ctx.virtual_free(va, XMEM_PAGE_SIZE_DEFAULT, MEM_DECOMMIT) {
                fail_diag = Some(("fallback_decommit_failed", i, va));
                failed = true;
                break;
            }
            let mapped = ctx.virtual_alloc(va, XMEM_PAGE_SIZE_DEFAULT, MEM_COMMIT, PAGE_READWRITE);
            if mapped == 0 {
                fail_diag = Some(("fallback_commit_failed", i, va));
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
    // Record what was carried out, also when a page outside physical reservations failed after
    // other pages, so that the tracked mappings stay consistent with the kernel's state.
    let pfn_bindings: Vec<(usize, u64)> = if physical_changes_applied {
        if let Some(pfns) = pfns.as_ref() {
            vas.iter()
                .enumerate()
                .filter_map(|(idx, &va)| {
                    (target_kinds.get(idx) == Some(&Some(true)) && pfns[idx] != 0)
                        .then_some((va, pfns[idx]))
                })
                .collect()
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };
    xmem_apply_mapping_ops_with_pfns(&ops, &pfn_bindings);
    if failed {
        if let Some((reason, index, va)) = fail_diag {
            emit_xmem_diag_warn(|t_ms| {
                format!(
                    "[nyxia-xmem] warn t_ms={t_ms} op=XMemMapPhysicalPagesScatter reason={reason} page_idx={index} pages={num_pages} va=0x{va:x}"
                )
            });
        }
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
        XMEM_VIRTUAL_ALLOC_STATS.record(
            dw_size,
            fl_allocation_type,
            preferred,
            fl_allocation_type & (MEM_RESERVE | MEM_COMMIT),
            false,
        );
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
        XMEM_VIRTUAL_ALLOC_STATS.record(
            dw_size,
            fl_allocation_type,
            preferred,
            fl_allocation_type & (MEM_RESERVE | MEM_COMMIT),
            false,
        );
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

    if (fl_allocation_type & MEM_PHYSICAL) != 0
        && (fl_allocation_type & MEM_RESERVE) != 0
        && (fl_allocation_type & MEM_COMMIT) == 0
        && let Some(ctx) = KernelContext::current()
    {
        XMEM_VIRTUAL_ALLOC_STATS.record(
            dw_size,
            fl_allocation_type,
            preferred,
            fl_allocation_type & (MEM_RESERVE | MEM_COMMIT),
            false,
        );
        let ptr = ctx.virtual_alloc_physical(preferred, dw_size, xmem_flags);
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

    let is_graphics = (fl_allocation_type & XMEM_VA_MEM_GRAPHICS) != 0;
    let is_physical = (fl_allocation_type & MEM_PHYSICAL) != 0;
    let has_console_hint =
        (fl_allocation_type & (XMEM_VA_MEM_LARGE_PAGES | XMEM_VA_MEM_TITLE | XMEM_VA_MEM_4MB_PAGES))
            != 0;
    let raw_alloc_bits = fl_allocation_type & (MEM_RESERVE | MEM_COMMIT);
    let alloc_bits = if raw_alloc_bits == 0 {
        MEM_RESERVE | MEM_COMMIT
    } else {
        raw_alloc_bits
    };
    let prot = normalize_xmem_protect(alloc_bits, fl_protect);

    let mut had_kernel_ctx = false;
    if let Some(ctx) = KernelContext::current() {
        had_kernel_ctx = true;
        // Never route MEM_PHYSICAL (even with MEM_COMMIT) or reserve-only allocations
        // to ExternalGpuHeap, whose slabs are eagerly backed and reported as committed.
        let rebar_eligible = ctx.rebar_eligibility_mode().is_eligible(
            is_graphics,
            is_physical,
            alloc_bits,
            has_console_hint,
            preferred,
        );
        XMEM_VIRTUAL_ALLOC_STATS.record(
            dw_size,
            fl_allocation_type,
            preferred,
            alloc_bits,
            rebar_eligible,
        );
        if rebar_eligible
            && let Some(ptr) = ctx.virtual_alloc_graphics(preferred, dw_size, alloc_bits, prot)
        {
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
        let ptr = ctx.virtual_alloc_with_origin(
            preferred,
            dw_size,
            alloc_bits,
            prot,
            crate::kernel::VirtualAllocationOrigin::XMemVirtualAlloc,
        );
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
    } else {
        XMEM_VIRTUAL_ALLOC_STATS.record(
            dw_size,
            fl_allocation_type,
            preferred,
            alloc_bits,
            false,
        );
    }
    // Fallback to tracked XMem allocation without `XMemAlloc` trace double-logging.
    let ptr = xmem_alloc_default(dw_size, 0, None);
    let result = ptr as usize;
    if had_kernel_ctx {
        let addr_changed = preferred != 0 && result != preferred;
        emit_xmem_diag_warn(|t_ms| {
            format!(
                "[nyxia-xmem] warn t_ms={t_ms} op=XMemVirtualAlloc reason=commit_fallback_default preferred=0x{preferred:x} size=0x{dw_size:x} alloc_type=0x{fl_allocation_type:x} prot=0x{fl_protect:x} result=0x{result:x} addr_changed={addr_changed}"
            )
        });
    }
    trace_xmem_virtual_alloc(
        preferred,
        dw_size,
        fl_allocation_type,
        xmem_flags,
        fl_protect,
        result,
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
    crate::console_model::asked(crate::console_model::Source::WorkingSet);
    let snapshot = {
        let guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
        (
            guard.allocated_physical_bytes,
            guard.allocated_virtual_bytes,
            guard.peak_allocated_bytes,
            guard.active_physical_pages,
            guard.mappings.len() as u64,
        )
    };
    // SAFETY: `stats` is non-null and guest guarantees a writable 0x78-byte buffer.
    unsafe {
        *stats = XMemWorkingSetStatistics {
            total_physical_bytes: crate::console_model::memory_answer().total,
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

/// Query the read-only logical XMem extent (`XMemAlloc` `requested_size` or `XMemMapping`
/// interval) covering `addr`, if any.
#[must_use]
pub fn query_xmem_logical_extent(addr: usize) -> Option<GuestLogicalExtent> {
    if addr == 0 {
        return None;
    }
    let guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
    guard.query_logical_extent(addr)
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn win64_xmem_is_tools_mem_available() -> i32 {
    xmem_trace(|| "XMemIsToolsMemAvailable() -> 1".to_string());
    1
}
}

#[cfg(test)]
mod logical_extent_tests {
    use super::*;

    #[test]
    fn xmem_logical_extent_alloc_precedence_and_bounds() {
        let mut state = XMemState::default();
        let alloc_base = 0x1000_0000usize;
        let alloc_req = 300usize; // smaller than typical 64 KiB backing granularity
        state.allocs.insert(
            alloc_base,
            XMemAllocationRecord {
                _charge: GuestCharge::default(),
                requested_size: alloc_req,
                backing: XMemBacking::Heap {
                    size: 4096,
                    alignment: XMEM_ALIGNMENT,
                },
            },
        );
        // Overlapping mapping interval at the same base must lose to exact `XMemAlloc`.
        state.mappings.insert(alloc_base, 0x2_0000);
        // Separate disjoint mapping interval.
        let map_base = 0x2000_0000usize;
        let map_len = 0x1_0000usize;
        state.mappings.insert(map_base, map_len);
        // Zero-length entry and overflowing interval must not match.
        state.allocs.insert(
            0x3000_0000,
            XMemAllocationRecord {
                _charge: GuestCharge::default(),
                requested_size: 0,
                backing: XMemBacking::Heap {
                    size: 64,
                    alignment: XMEM_ALIGNMENT,
                },
            },
        );
        state.mappings.insert(usize::MAX - 0x10, 0x100);

        assert_eq!(state.query_logical_extent(0), None);
        assert_eq!(state.query_logical_extent(alloc_base - 1), None);
        assert_eq!(
            state.query_logical_extent(alloc_base),
            Some(GuestLogicalExtent {
                source: GuestLogicalExtentSource::XMemAlloc,
                remaining_bytes: 300,
            })
        );
        assert_eq!(
            state.query_logical_extent(alloc_base + 120),
            Some(GuestLogicalExtent {
                source: GuestLogicalExtentSource::XMemAlloc,
                remaining_bytes: 180,
            })
        );
        // Past `requested_size` falls through to the underlying mapping, not padding.
        assert_eq!(
            state.query_logical_extent(alloc_base + alloc_req),
            Some(GuestLogicalExtent {
                source: GuestLogicalExtentSource::XMemMapping,
                remaining_bytes: (0x2_0000 - alloc_req) as u64,
            })
        );
        // Standalone `XMemMapping` interval boundaries.
        assert_eq!(
            state.query_logical_extent(map_base + 0x400),
            Some(GuestLogicalExtent {
                source: GuestLogicalExtentSource::XMemMapping,
                remaining_bytes: (map_len - 0x400) as u64,
            })
        );
        assert_eq!(state.query_logical_extent(map_base + map_len), None);
        assert_eq!(state.query_logical_extent(0x3000_0000), None);
        assert_eq!(state.query_logical_extent(usize::MAX - 8), None);
    }

    #[test]
    fn xmem_logical_extent_excludes_padding_when_unmapped() {
        let mut state = XMemState::default();
        let alloc_base = 0x4000_0000usize;
        state.allocs.insert(
            alloc_base,
            XMemAllocationRecord {
                _charge: GuestCharge::default(),
                requested_size: 128,
                backing: XMemBacking::Heap {
                    size: 4096,
                    alignment: XMEM_ALIGNMENT,
                },
            },
        );
        assert_eq!(
            state.query_logical_extent(alloc_base + 127),
            Some(GuestLogicalExtent {
                source: GuestLogicalExtentSource::XMemAlloc,
                remaining_bytes: 1,
            })
        );
        // Alignment tail beyond `requested_size` returns None when no mapping covers it.
        assert_eq!(state.query_logical_extent(alloc_base + 128), None);
        assert_eq!(state.query_logical_extent(alloc_base + 512), None);
    }

    #[test]
    fn xmem_diag_warn_rate_limiter_caps_strictly_at_limit() {
        let counter = AtomicU32::new(0);
        for i in 0..XMEM_DIAG_WARN_CAP {
            assert!(
                try_claim_xmem_diag_warn_slot(&counter, XMEM_DIAG_WARN_CAP),
                "warning slot {i} within cap must succeed"
            );
        }
        assert!(
            !try_claim_xmem_diag_warn_slot(&counter, XMEM_DIAG_WARN_CAP),
            "warning past cap must be suppressed"
        );
        assert_eq!(counter.load(Ordering::Acquire), XMEM_DIAG_WARN_CAP);
    }

    fn test_kernel() -> Arc<KernelContext> {
        let dir = std::env::temp_dir().join(format!(
            "nyxia-xmem-track-{}-{}",
            std::process::id(),
            crate::kernel::KernelContext::current().map_or(0, |k| Arc::as_ptr(&k) as usize)
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let vfs = Arc::new(nyxia_vfs::LooseDirVfs::open(&dir).unwrap());
        let ctx = KernelContext::new(
            vfs,
            Arc::from(nyxia_os::default_memory()),
            Arc::from(nyxia_os::default_clock()),
        );
        let _ = std::fs::remove_dir_all(&dir);
        ctx
    }

    #[test]
    fn xmem_alloc_default_virtual_tracks_origin_preserves_2m_alignment_and_zero_init() {
        let ctx = test_kernel();

        // 64 KiB+ default allocation is tracked in `KernelContext` with `XMemAllocDefault`.
        let req_64k = XMEM_PAGE_SIZE_DEFAULT + 123;
        let ptr_64k = xmem_alloc_default(req_64k, 0, Some(&ctx));
        assert!(!ptr_64k.is_null());
        let addr_64k = ptr_64k as usize;
        assert_eq!(addr_64k % XMEM_PAGE_SIZE_DEFAULT, 0);
        let info_64k = ctx
            .query_virtual_allocation(addr_64k)
            .expect("64 KiB+ xmem_alloc_default must be queryable");
        assert_eq!(info_64k.allocation_base, addr_64k);
        assert_eq!(info_64k.allocation_size, 2 * XMEM_PAGE_SIZE_DEFAULT);
        assert!(info_64k.committed);
        assert!(!info_64k.is_physical);
        assert_eq!(info_64k.origin, VirtualAllocationOrigin::XMemAllocDefault);
        // SAFETY: `ptr_64k` was just allocated as committed zeroed memory of size `req_64k`.
        unsafe {
            assert!(
                std::slice::from_raw_parts(ptr_64k as *const u8, req_64k)
                    .iter()
                    .all(|&b| b == 0)
            );
        }

        // 2 MiB page-class request preserves exact 2 MiB alignment.
        let ptr_2m = xmem_alloc_default(XMEM_PAGE_SIZE_DEFAULT, XMEM_PAGE_CLASS_2M, Some(&ctx));
        assert!(!ptr_2m.is_null());
        let addr_2m = ptr_2m as usize;
        assert_eq!(addr_2m % XMEM_CLASS_2M_ALIGNMENT, 0);
        let info_2m = ctx
            .query_virtual_allocation(addr_2m)
            .expect("2 MiB-aligned xmem_alloc_default must be queryable");
        assert_eq!(info_2m.allocation_base, addr_2m);
        assert_eq!(info_2m.origin, VirtualAllocationOrigin::XMemAllocDefault);

        // Frees go through `virtual_free`, and double-free is a no-op.
        assert!(xmem_free_default(ptr_64k, 0, Some(&ctx)));
        assert!(ctx.query_virtual_allocation(addr_64k).is_none());
        assert!(!xmem_free_default(ptr_64k, 0, Some(&ctx)));

        assert!(xmem_free_default(ptr_2m, XMEM_PAGE_CLASS_2M, Some(&ctx)));
        assert!(ctx.query_virtual_allocation(addr_2m).is_none());
        assert!(!xmem_free_default(ptr_2m, XMEM_PAGE_CLASS_2M, Some(&ctx)));
    }

    #[test]
    fn xmem_alloc_default_evicts_import_pin_on_free_and_restores_state_on_failure() {
        let ctx = test_kernel();
        let ptr = xmem_alloc_default(XMEM_PAGE_SIZE_DEFAULT, 0, Some(&ctx));
        assert!(!ptr.is_null());
        let base = ptr as usize;

        // 1. Evictable import pin is released via `PinReleaseScope::All`.
        let import_pin = Arc::new(Mutex::new(Some(
            ctx.pin_virtual_range_for_import(base, XMEM_PAGE_SIZE_DEFAULT)
                .expect("import pin"),
        )));
        let seen_all = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let pin_c = Arc::clone(&import_pin);
        let seen_c = Arc::clone(&seen_all);
        let releaser: crate::kernel::GuestPinReleaser = Arc::new(move |ranges, scope| {
            if scope == crate::kernel::PinReleaseScope::All
                && ranges
                    .iter()
                    .any(|&(s, e)| s <= base as u64 && (base as u64) < e)
                && pin_c.lock().unwrap().take().is_some()
            {
                seen_c.store(true, Ordering::Release);
                return vec![(base as u64, XMEM_PAGE_SIZE_DEFAULT as u64)];
            }
            Vec::new()
        });
        ctx.add_guest_pin_releaser(Arc::downgrade(&releaser));

        assert!(xmem_free_default(ptr, 0, Some(&ctx)));
        assert!(seen_all.load(Ordering::Acquire));
        assert!(ctx.query_virtual_allocation(base).is_none());
        assert!(!xmem_free_default(ptr, 0, Some(&ctx)));

        // 2. Non-evictable pin fails closed and restores `XMEM_STATE` metadata.
        let ptr2 = xmem_alloc_default(XMEM_PAGE_SIZE_DEFAULT, 0, Some(&ctx));
        assert!(!ptr2.is_null());
        let base2 = ptr2 as usize;
        let non_evict = ctx
            .pin_virtual_range(base2, XMEM_PAGE_SIZE_DEFAULT)
            .expect("non-evictable pin");
        assert!(!xmem_free_default(ptr2, 0, Some(&ctx)));
        {
            let guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
            assert!(
                guard.allocs.contains_key(&base2),
                "XMEM_STATE record must be restored when virtual_free fails"
            );
        }
        assert!(ctx.query_virtual_allocation(base2).is_some());

        // Freeing without context on a `KernelVirtual` record also fails closed and restores.
        assert!(!xmem_free_default(ptr2, 0, None));
        {
            let guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
            assert!(guard.allocs.contains_key(&base2));
        }

        // Dropping the pin allows the retry free to succeed cleanly.
        drop(non_evict);
        assert!(xmem_free_default(ptr2, 0, Some(&ctx)));
        assert!(ctx.query_virtual_allocation(base2).is_none());
        assert!(!xmem_free_default(ptr2, 0, Some(&ctx)));

        // External `virtual_free` followed by `xmem_free_default` drops the stale record cleanly
        // instead of restoring it and poisoning the VA.
        let ptr3 = xmem_alloc_default(XMEM_PAGE_SIZE_DEFAULT, 0, Some(&ctx));
        assert!(!ptr3.is_null());
        let base3 = ptr3 as usize;
        assert!(ctx.virtual_free(base3, 0, MEM_RELEASE));
        assert!(!xmem_free_default(ptr3, 0, Some(&ctx)));
        {
            let guard = XMEM_STATE.lock().unwrap_or_else(|e| e.into_inner());
            assert!(!guard.allocs.contains_key(&base3));
        }
    }

    #[test]
    fn xmem_alloc_default_without_kernel_stays_heap_backed() {
        let len = 2 * XMEM_PAGE_SIZE_DEFAULT;
        let ptr = xmem_alloc_default(len, 0, None);
        assert!(!ptr.is_null());
        // SAFETY: heap-backed allocation of `len` zeroed bytes.
        unsafe {
            assert!(
                std::slice::from_raw_parts(ptr as *const u8, len)
                    .iter()
                    .all(|&b| b == 0)
            );
        }
        assert!(xmem_free_default(ptr, 0, None));
        assert!(!xmem_free_default(ptr, 0, None));
    }

    #[test]
    fn xmem_virtual_alloc_counters_track_every_flag_bucket_exactly() {
        let counters = XMemVirtualAllocCounters::new();
        // Graphics + commit, preferred=0, rebar-eligible.
        counters.record(
            100,
            XMEM_VA_MEM_GRAPHICS | MEM_RESERVE | MEM_COMMIT,
            0,
            MEM_RESERVE | MEM_COMMIT,
            true,
        );
        // Physical reserve-only.
        counters.record(200, MEM_PHYSICAL | MEM_RESERVE, 0, MEM_RESERVE, false);
        // Plain commit with preferred != 0 (excluded from commit_plain).
        counters.record(300, MEM_COMMIT, 0x1000, MEM_COMMIT, false);
        // Plain commit with large pages + title hints, preferred=0.
        counters.record(
            400,
            XMEM_VA_MEM_LARGE_PAGES | XMEM_VA_MEM_TITLE | MEM_RESERVE | MEM_COMMIT,
            0,
            MEM_RESERVE | MEM_COMMIT,
            false,
        );
        // 4MB pages reserve-only.
        counters.record(
            500,
            XMEM_VA_MEM_4MB_PAGES | MEM_RESERVE,
            0,
            MEM_RESERVE,
            false,
        );

        let snap = counters.snapshot();
        assert_eq!((snap.total_calls, snap.total_bytes), (5, 1500));
        assert_eq!((snap.mem_graphics_calls, snap.mem_graphics_bytes), (1, 100));
        assert_eq!((snap.mem_physical_calls, snap.mem_physical_bytes), (1, 200));
        assert_eq!((snap.reserve_only_calls, snap.reserve_only_bytes), (2, 700));
        assert_eq!((snap.commit_calls, snap.commit_bytes), (3, 800));
        assert_eq!(
            (snap.preferred_nonzero_calls, snap.preferred_nonzero_bytes),
            (1, 300)
        );
        assert_eq!(
            (snap.mem_large_pages_calls, snap.mem_large_pages_bytes),
            (1, 400)
        );
        assert_eq!(
            (snap.mem_4mb_pages_calls, snap.mem_4mb_pages_bytes),
            (1, 500)
        );
        assert_eq!((snap.mem_title_calls, snap.mem_title_bytes), (1, 400));
        assert_eq!((snap.commit_plain_calls, snap.commit_plain_bytes), (1, 400));
        assert_eq!(
            (snap.rebar_eligible_calls, snap.rebar_eligible_bytes),
            (1, 100)
        );
    }
}
