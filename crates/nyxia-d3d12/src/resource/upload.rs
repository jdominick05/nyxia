//! Upload tracking, shadow buffers, dirty-range flushing, guest-VA sync, and host-import guards.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::OsStr;
use std::ops::Range;
#[cfg(test)]
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::Instant;

use gantry_host_api::resource::MemoryClass;
use gantry_host_api::{GpuError, GpuResult, HostGpu};

use super::upload_buckets::{
    Bucket, DeferredDrop, SlotHandle, TrackerBinding, TrackerWakeState, UploadBucketCounts,
    UploadBuckets, UploadWalkStats, classify_inline, classify_placed,
};
use super::upload_pool::UploadPreparePool;
use super::upload_watch::{WatchList, presented_frames};
use super::va_index::{VaRangeIndex, coalesce_write_ranges};
use super::xbox_texture::{
    BATCH_STAGING_CHUNK_BYTES, PreparedTextureUpload, TextureUploadBatch, XboxTextureGuestBacking,
    XboxTextureStagingReaper, report_upload_failure,
};
use super::{DeferredBufferReaper, DeferredTextureReaper, DeviceTimeline, ResourceInner};
use crate::exports::{
    DirtyPageTracker, GuestMemoryPin, GuestMemoryPinner, GuestResourceAllocator,
    VirtualAllocationQueryCallback, WatchedBufferMemory,
};
use crate::types::{D3D12_RANGE, is_linear_texture_layout};

/// Minimum shadow-buffer size (16 KiB) eligible for OS dirty-page write watching.
pub const DIRTY_PAGE_WATCH_MIN_BYTES: usize = 16 * 1024;

/// Maximum number of hot unmapped tiled textures with pending unpopulated subresources scanned
/// per [`UploadTracker::flush_all_mapped`] submission, applied together with
/// [`DEFAULT_PENDING_TILED_BUDGET_BYTES`].
pub const MAX_PENDING_TILED_SCANS_PER_SUBMIT: usize = 256;

/// Maximum number of cold unmapped tiled textures with pending unpopulated subresources scanned
/// per [`UploadTracker::flush_all_mapped`] submission once their clean streak reaches
/// [`LINEAR_COLD_STREAK_THRESHOLD`], applied together with [`DEFAULT_PENDING_TILED_BUDGET_BYTES`].
pub const MAX_COLD_PENDING_TILED_SCANS_PER_SUBMIT: usize = 16;

/// Consecutive clean dirty-subresource compares required before an unmapped non-writable Xbox
/// UMA texture (linear or tiled) or pending tiled texture demotes from the hot every-submit
/// scan path into a bounded cold round-robin queue.
pub const LINEAR_COLD_STREAK_THRESHOLD: u32 = 4;

/// Consecutive clean dirty-subresource compares required before a dynamically updated Xbox UMA
/// texture (`ever_mapped == true` or uploaded more than once after creation) demotes from the
/// hot every-submit scan path into the bounded cold round-robin queue.
///
/// Keeps triple- and quad-buffered streaming video rings hot across inter-frame gaps while still
/// demoting idle textures after roughly two seconds once playback stops.
pub const DYNAMIC_XBOX_TEXTURE_COLD_STREAK_THRESHOLD: u32 = 128;

/// Maximum number of cold unmapped non-writable Xbox UMA textures (linear and tiled, including
/// `ever_mapped` and multi-upload textures once idle) scanned per
/// [`UploadTracker::flush_all_mapped`] submission across placed and inline textures combined.
pub const MAX_COLD_LINEAR_SCANS_PER_SUBMIT: usize = 16;

/// Minimum `GuestVaSync` buffer size (64 KiB) eligible for cold round-robin demotion.
///
/// Smaller UMA upload buffers stay hot on every submit for low-latency constant/dynamic updates.
pub const GUEST_VA_SYNC_COLD_MIN_BYTES: usize = 64 * 1024;

/// Consecutive clean compares required before an unmapped large `GuestVaSync` buffer demotes
/// from the hot every-submit scan path into the bounded cold round-robin queue.
pub const GUEST_VA_SYNC_COLD_STREAK_THRESHOLD: u32 = 8;

/// Maximum number of cold unmapped large `GuestVaSync` buffers scanned per
/// [`UploadTracker::flush_all_mapped`] submission.
pub const MAX_COLD_GUEST_VA_SYNC_SCANS_PER_SUBMIT: usize = 16;

/// Default per-submit guest byte budget for background `pending_tiled_*` discovery (`8 MiB`).
///
/// Explicitly mapped or draw-referenced textures bypass this budget completely.
pub const DEFAULT_PENDING_TILED_BUDGET_BYTES: u64 = 8 * 1024 * 1024;

/// Minimum number of Xbox texture candidates in a single [`UploadTracker::flush_all_mapped`]
/// pass before fanning out pure-CPU preparation across bounded worker threads.
pub const PARALLEL_TEXTURE_PREPARE_MIN_COUNT: usize = 2;

/// Minimum aggregate guest texture scan bytes across candidates in a single
/// [`UploadTracker::flush_all_mapped`] pass before fanning out pure-CPU preparation across
/// bounded worker threads (`256 KiB`).
pub const PARALLEL_TEXTURE_PREPARE_MIN_BYTES: u64 = 256 * 1024;

/// Minimum number of hot upload buffers in a single [`UploadTracker::flush_all_mapped`] pass
/// before fanning out pure-CPU diff/snapshot work across bounded worker threads.
pub const PARALLEL_BUFFER_PREPARE_MIN_COUNT: usize = 4;

/// Minimum aggregate hot upload buffer bytes in a single [`UploadTracker::flush_all_mapped`] pass
/// before fanning out pure-CPU diff/snapshot work across bounded worker threads (`256 KiB`).
pub const PARALLEL_BUFFER_PREPARE_MIN_BYTES: u64 = 256 * 1024;

/// Compute the bounded worker count for pure-CPU hot upload buffer preparation given the buffer
/// count, aggregate estimated scan bytes, and host parallelism.
#[inline]
pub(crate) fn parallel_buffer_prepare_workers(
    buffer_count: usize,
    total_scan_bytes: u64,
    available_parallelism: usize,
) -> usize {
    if buffer_count < PARALLEL_BUFFER_PREPARE_MIN_COUNT
        || total_scan_bytes < PARALLEL_BUFFER_PREPARE_MIN_BYTES
    {
        return 1;
    }
    available_parallelism
        .min(PARALLEL_TEXTURE_PREPARE_MAX_WORKERS)
        .min(buffer_count)
        .max(1)
}

/// Upper bound on worker threads used for parallel Xbox texture preparation.
pub const PARALLEL_TEXTURE_PREPARE_MAX_WORKERS: usize = 8;

/// Compute the bounded worker count for pure-CPU Xbox texture preparation given the candidate
/// count, aggregate estimated scan bytes, and host parallelism.
#[inline]
pub(crate) fn parallel_texture_prepare_workers(
    candidate_count: usize,
    total_scan_bytes: u64,
    available_parallelism: usize,
) -> usize {
    if candidate_count < PARALLEL_TEXTURE_PREPARE_MIN_COUNT
        || total_scan_bytes < PARALLEL_TEXTURE_PREPARE_MIN_BYTES
    {
        return 1;
    }
    available_parallelism
        .min(PARALLEL_TEXTURE_PREPARE_MAX_WORKERS)
        .min(candidate_count)
        .max(1)
}

/// Parse the `NYXIA_UPLOAD_PENDING_BUDGET_BYTES` env value (defaulting to
/// [`DEFAULT_PENDING_TILED_BUDGET_BYTES`] when unset, empty, zero, or invalid).
#[must_use]
pub fn parse_upload_pending_budget_bytes(value: Option<&OsStr>) -> u64 {
    let Some(raw) = value.and_then(|v| v.to_str()) else {
        return DEFAULT_PENDING_TILED_BUDGET_BYTES;
    };
    raw.trim()
        .parse::<u64>()
        .ok()
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_PENDING_TILED_BUDGET_BYTES)
}

/// Process-wide cached background pending-tiled discovery byte budget read from
/// `NYXIA_UPLOAD_PENDING_BUDGET_BYTES`.
#[must_use]
pub fn upload_pending_budget_bytes() -> u64 {
    static BUDGET: OnceLock<u64> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        parse_upload_pending_budget_bytes(
            std::env::var_os("NYXIA_UPLOAD_PENDING_BUDGET_BYTES").as_deref(),
        )
    })
}

/// Parse the `NYXIA_UPLOAD_FORCE_FULL_FLUSH` kill-switch value (`"1"` enables full-range flushes).
#[must_use]
pub fn parse_force_full_flush_env(value: Option<&OsStr>) -> bool {
    value == Some(OsStr::new("1"))
}

/// Returns `true` when `NYXIA_UPLOAD_FORCE_FULL_FLUSH=1` forces conservative full-range upload
/// flushes for A/B bisection.
#[must_use]
pub fn upload_force_full_flush() -> bool {
    static FORCE_FULL: OnceLock<bool> = OnceLock::new();
    *FORCE_FULL.get_or_init(|| {
        parse_force_full_flush_env(std::env::var_os("NYXIA_UPLOAD_FORCE_FULL_FLUSH").as_deref())
    })
}

/// Normalize an optional `D3D12_RANGE` written range against `size`.
///
/// - `None` (null pointer) conservatively yields `Some(0..size)` (or `None` when `size == 0`).
/// - `end <= begin` (including `{0, 0}`) or `begin >= size` yields `None` (0 bytes written).
/// - Otherwise returns `Some(begin..end.min(size))`.
pub(crate) fn normalize_written_range(
    range: Option<D3D12_RANGE>,
    size: usize,
) -> Option<Range<usize>> {
    if size == 0 {
        return None;
    }
    let Some(r) = range else {
        return Some(0..size);
    };
    if r.end <= r.begin || r.begin >= size {
        return None;
    }
    let end = r.end.min(size);
    (end > r.begin).then_some(r.begin..end)
}

pub(super) fn union_range(
    a: Option<Range<usize>>,
    b: Option<Range<usize>>,
) -> Option<Range<usize>> {
    match (a, b) {
        (None, x) | (x, None) => x,
        (Some(ra), Some(rb)) => Some(ra.start.min(rb.start)..ra.end.max(rb.end)),
    }
}

/// Sort and merge overlapping or contiguous dirty byte-offset spans.
pub(super) fn merge_spans(spans: &mut Vec<Range<usize>>) {
    if spans.len() <= 1 {
        return;
    }
    spans.sort_unstable_by_key(|r| (r.start, r.end));
    let mut write = 0usize;
    for read in 1..spans.len() {
        let next = spans[read].clone();
        if next.start <= spans[write].end {
            spans[write].end = spans[write].end.max(next.end);
        } else {
            write += 1;
            spans[write] = next;
        }
    }
    spans.truncate(write + 1);
}

/// Convert OS dirty page base virtual addresses into sorted, coalesced byte-offset spans clamped
/// to `[0..logical_size)`.
///
/// Returns `None` if `page_size` is invalid or any reported address falls outside
/// `[base_addr..base_addr + region_capacity)`, signalling the caller to fall back to a full flush.
pub(crate) fn coalesce_dirty_pages(
    dirty_addrs: &mut [usize],
    base_addr: usize,
    region_capacity: usize,
    page_size: usize,
    logical_size: usize,
) -> Option<Vec<Range<usize>>> {
    if logical_size == 0 {
        return Some(Vec::new());
    }
    if page_size == 0 || !page_size.is_power_of_two() {
        return None;
    }
    if dirty_addrs.is_empty() {
        return Some(Vec::new());
    }
    let region_end = base_addr.checked_add(region_capacity)?;
    dirty_addrs.sort_unstable();
    let mut spans: Vec<Range<usize>> = Vec::new();
    for &addr in dirty_addrs.iter() {
        if addr < base_addr || addr >= region_end {
            return None;
        }
        let offset = (addr - base_addr) & !(page_size - 1);
        if offset >= logical_size {
            continue;
        }
        let end = offset.saturating_add(page_size).min(logical_size);
        if let Some(last) = spans.last_mut()
            && offset <= last.end
        {
            last.end = last.end.max(end);
            continue;
        }
        spans.push(offset..end);
    }
    Some(spans)
}

pub(super) enum ShadowBacking {
    Heap(Box<[u8]>),
    Watched {
        memory: Box<dyn WatchedBufferMemory>,
        logical_size: usize,
    },
}

impl ShadowBacking {
    pub(super) fn len(&self) -> usize {
        match self {
            ShadowBacking::Heap(data) => data.len(),
            ShadowBacking::Watched { logical_size, .. } => *logical_size,
        }
    }

    pub(super) fn as_slice(&self) -> &[u8] {
        match self {
            ShadowBacking::Heap(data) => data,
            ShadowBacking::Watched {
                memory,
                logical_size,
            } => {
                if *logical_size == 0 {
                    return &[];
                }
                // SAFETY: `WatchedBufferMemory` guarantees `[base_addr..base_addr + capacity)`
                // is committed, readable, and `capacity >= logical_size` until dropped.
                unsafe {
                    std::slice::from_raw_parts(memory.base_addr() as *const u8, *logical_size)
                }
            }
        }
    }

    pub(super) fn as_mut_ptr(&mut self) -> *mut u8 {
        match self {
            ShadowBacking::Heap(data) => data.as_mut_ptr(),
            ShadowBacking::Watched { memory, .. } => memory.base_addr() as *mut u8,
        }
    }
}

pub(super) struct ShadowBuffer {
    pub(super) backing: ShadowBacking,
    pub(super) map_count: u32,
    pub(super) pending_dirty: Option<Range<usize>>,
}

/// Per-resource outcome returned by [`ResourceInner::flush_upload_detailed`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct UploadFlushOutcome {
    pub(crate) buffers: u64,
    pub(crate) shadow_bytes: u64,
    pub(crate) guest_va_sync_bytes: u64,
    pub(crate) skipped_clean: u64,
}

impl UploadFlushOutcome {
    pub(super) const fn skipped_clean() -> Self {
        Self {
            buffers: 0,
            shadow_bytes: 0,
            guest_va_sync_bytes: 0,
            skipped_clean: 1,
        }
    }

    /// Bytes flushed for this single resource (zero when clean or skipped).
    #[must_use]
    pub(crate) const fn largest_single_buffer_bytes(self) -> u64 {
        if self.buffers == 0 {
            0
        } else {
            self.shadow_bytes.saturating_add(self.guest_va_sync_bytes)
        }
    }
}

/// Chunk-aligned virtual address ranges excluded from host buffer imports (e.g. live placed
/// shader-visible descriptor heaps whose pages must be watchable by `write_track`).
#[derive(Default)]
struct ExcludedRanges {
    next_id: u64,
    entries: Vec<(u64, usize, usize)>,
}

/// Metadata stored per live host-imported reservation for non-overlap enforcement and
/// periodic memory-ledger breakdown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ImportRangeMeta {
    end: usize,
    is_guest_import: bool,
    used_as: nyxia_os::write_track::DeviceUse,
}

/// Weak handle into [`ActiveHostImportRegistry`]'s live range table used by the periodic
/// memory ledger without keeping the registry alive.
#[derive(Clone, Default)]
pub(crate) struct WeakHostImportRegistry {
    ranges: Weak<Mutex<BTreeMap<usize, ImportRangeMeta>>>,
}

impl WeakHostImportRegistry {
    pub(crate) fn is_alive(&self) -> bool {
        self.ranges.strong_count() > 0
    }

    pub(crate) fn collect_guest_imports(
        &self,
        out: &mut Vec<(usize, u64, nyxia_os::write_track::DeviceUse)>,
    ) {
        let Some(ranges) = self.ranges.upgrade() else {
            return;
        };
        let guard = ranges.lock().unwrap_or_else(|p| p.into_inner());
        for (&base, meta) in guard.iter() {
            if meta.is_guest_import {
                out.push((base, meta.end.saturating_sub(base) as u64, meta.used_as));
            }
        }
    }

    pub(crate) fn try_collect_guest_imports(
        &self,
        out: &mut Vec<(usize, u64, nyxia_os::write_track::DeviceUse)>,
    ) -> bool {
        let Some(ranges) = self.ranges.upgrade() else {
            return true;
        };
        let guard = match ranges.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(p)) => p.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return false,
        };
        for (&base, meta) in guard.iter() {
            if meta.is_guest_import {
                out.push((base, meta.end.saturating_sub(base) as u64, meta.used_as));
            }
        }
        true
    }
}

/// Device-wide registry tracking live host-imported virtual address ranges `[base, end)`.
///
/// Enforces Gantry's `import_host_buffer` non-overlap precondition across committed buffer
/// imports, Xbox placed page-rounded buffer imports, and `UmaAutoImporter` windows.
#[derive(Clone, Default)]
pub struct ActiveHostImportRegistry {
    ranges: Arc<Mutex<BTreeMap<usize, ImportRangeMeta>>>,
    /// Chunk-aligned ranges barred from new host imports without holding `device_hold` or
    /// inflating `covered_bytes`/`end_at_or_below`/`next_start_above`.
    ///
    /// Lock order: `excluded` -> `ranges`.
    excluded: Arc<Mutex<ExcludedRanges>>,
    /// Bytes of live reservations marked as importing guest memory (diagnostics only).
    guest_bytes: Arc<AtomicU64>,
}

impl ActiveHostImportRegistry {
    /// Align `[base, base + size)` outward to `nyxia_os::ALLOCATION_GRANULARITY` chunk boundaries
    /// for no-import exclusion and pre-exclusion auto-slab eviction.
    #[must_use]
    pub(crate) fn excluded_chunk_range(base: usize, size: usize) -> Option<(usize, usize)> {
        if base == 0 || size == 0 {
            return None;
        }
        let end = base.checked_add(size)?;
        let chunk = nyxia_os::ALLOCATION_GRANULARITY;
        let start = base & !(chunk - 1);
        let aligned_end = end.checked_next_multiple_of(chunk)?;
        if start == 0 || start >= aligned_end {
            return None;
        }
        Some((start, aligned_end))
    }

    fn push_excluded_entry(
        &self,
        excluded: &mut ExcludedRanges,
        start: usize,
        end: usize,
    ) -> NoImportRangeGuard {
        excluded.next_id = excluded.next_id.wrapping_add(1);
        let id = excluded.next_id;
        excluded.entries.push((id, start, end));
        NoImportRangeGuard {
            excluded: Arc::clone(&self.excluded),
            id,
            start,
            end,
        }
    }

    /// Exclude the allocation-granularity-aligned chunk range covering `[base, base + size)`
    /// from future host buffer imports without taking a `device_hold`.
    #[must_use]
    pub fn exclude_range(&self, base: usize, size: usize) -> Option<NoImportRangeGuard> {
        let (start, aligned_end) = Self::excluded_chunk_range(base, size)?;
        let mut excluded = self.excluded.lock().unwrap_or_else(|p| p.into_inner());
        Some(self.push_excluded_entry(&mut excluded, start, aligned_end))
    }

    /// Exclude every allocation-granularity-aligned chunk subrange inside `[base, base + size)`
    /// (aligned outward to chunk boundaries) that does not overlap any currently live imported
    /// host buffer range, without taking a `device_hold`.
    ///
    /// Computes the free gaps and inserts their exclusion entries atomically under the
    /// `excluded -> ranges` lock order so no new import can race between snapshot and exclusion.
    /// Any chunk intersected by a live import (including mid-chunk boundaries) is left unexcluded
    /// so pre-existing live host imports are never barred or invalidated.
    #[must_use]
    pub fn exclude_non_overlapping_ranges(
        &self,
        base: usize,
        size: usize,
    ) -> Vec<NoImportRangeGuard> {
        let Some((req_start, req_end)) = Self::excluded_chunk_range(base, size) else {
            return Vec::new();
        };
        let chunk = nyxia_os::ALLOCATION_GRANULARITY;
        let mut excluded = self.excluded.lock().unwrap_or_else(|p| p.into_inner());
        let ranges = self.ranges.lock().unwrap_or_else(|p| p.into_inner());
        let mut cursor = req_start;
        let mut gaps: Vec<(usize, usize)> = Vec::new();
        if let Some((_, meta)) = ranges.range(..=req_start).next_back()
            && meta.end > cursor
        {
            let Some(next) = meta.end.checked_next_multiple_of(chunk) else {
                return Vec::new();
            };
            if next >= req_end {
                return Vec::new();
            }
            cursor = next;
        }
        for (&r_s, meta) in ranges.range((
            std::ops::Bound::Excluded(req_start),
            std::ops::Bound::Excluded(req_end),
        )) {
            let r_e = meta.end;
            if r_e <= cursor {
                continue;
            }
            let gap_end = (r_s & !(chunk - 1)).min(req_end);
            if cursor < gap_end {
                gaps.push((cursor, gap_end));
            }
            let Some(next) = r_e.checked_next_multiple_of(chunk) else {
                cursor = req_end;
                break;
            };
            cursor = cursor.max(next);
            if cursor >= req_end {
                break;
            }
        }
        if cursor < req_end {
            gaps.push((cursor, req_end));
        }
        drop(ranges);
        gaps.into_iter()
            .map(|(start, end)| self.push_excluded_entry(&mut excluded, start, end))
            .collect()
    }

    /// Return `true` if `[base, base + size)` overlaps any active excluded range.
    #[must_use]
    pub fn overlaps_excluded(&self, base: usize, size: usize) -> bool {
        if base == 0 || size == 0 {
            return false;
        }
        let Some(end) = base.checked_add(size) else {
            return true;
        };
        let excluded = self.excluded.lock().unwrap_or_else(|p| p.into_inner());
        excluded
            .entries
            .iter()
            .any(|&(_, s, e)| s < end && base < e)
    }

    /// Atomically reserve `[base .. base + size)` if it is non-empty, does not overflow, and
    /// does not overlap any currently live imported host buffer range or excluded chunk range.
    #[must_use]
    pub fn try_reserve(&self, base: usize, size: usize) -> Option<HostImportRangeGuard> {
        if base == 0 || size == 0 {
            return None;
        }
        let end = base.checked_add(size)?;
        let excluded = self.excluded.lock().unwrap_or_else(|p| p.into_inner());
        if excluded
            .entries
            .iter()
            .any(|&(_, s, e)| s < end && base < e)
        {
            return None;
        }
        let mut ranges = self.ranges.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((_, prev)) = ranges.range(..end).next_back()
            && prev.end > base
        {
            return None;
        }
        ranges.insert(
            base,
            ImportRangeMeta {
                end,
                is_guest_import: false,
                used_as: nyxia_os::write_track::DeviceUse::Other,
            },
        );
        drop(ranges);
        drop(excluded);
        Some(HostImportRangeGuard {
            ranges: Arc::clone(&self.ranges),
            base,
            guest_bytes: Arc::clone(&self.guest_bytes),
            marked_guest_bytes: 0,
            _device: nyxia_os::write_track::device_hold(base, size),
        })
    }

    /// Atomically reserve the maximal `align`-rounded free interval `[clamped_start, clamped_end)`
    /// inside `[desired_start, desired_end)` that fully covers `[va, va + min_len)` without
    /// overlapping any currently live imported host buffer range or excluded chunk range.
    #[must_use]
    pub fn try_reserve_clamped(
        &self,
        va: usize,
        min_len: usize,
        desired_start: usize,
        desired_end: usize,
        align: usize,
    ) -> Option<(usize, usize, HostImportRangeGuard)> {
        if va == 0 || min_len == 0 || align == 0 || !align.is_power_of_two() {
            return None;
        }
        let va_end = va.checked_add(min_len)?;
        if desired_start == 0
            || desired_start > va
            || va_end > desired_end
            || !desired_start.is_multiple_of(align)
            || !desired_end.is_multiple_of(align)
        {
            return None;
        }
        let excluded = self.excluded.lock().unwrap_or_else(|p| p.into_inner());
        let mut ranges = self.ranges.lock().unwrap_or_else(|p| p.into_inner());
        let mut start = if let Some((_, prev)) = ranges.range(..=va).next_back() {
            let prev_end = prev.end;
            if prev_end > va {
                return None;
            }
            desired_start.max(prev_end.checked_next_multiple_of(align)?)
        } else {
            desired_start
        };
        let mut end = if let Some((&next_start, _)) = ranges
            .range((std::ops::Bound::Excluded(va), std::ops::Bound::Unbounded))
            .next()
        {
            if next_start < va_end {
                return None;
            }
            desired_end.min(next_start & !(align - 1))
        } else {
            desired_end
        };
        for &(_, s, e) in &excluded.entries {
            if s < va_end && va < e {
                return None;
            }
            if e <= va {
                start = start.max(e.checked_next_multiple_of(align)?);
            } else {
                end = end.min(s & !(align - 1));
            }
        }
        if start > va
            || va_end > end
            || start >= end
            || !start.is_multiple_of(align)
            || !end.is_multiple_of(align)
        {
            return None;
        }
        ranges.insert(
            start,
            ImportRangeMeta {
                end,
                is_guest_import: false,
                used_as: nyxia_os::write_track::DeviceUse::Other,
            },
        );
        drop(ranges);
        drop(excluded);
        Some((
            start,
            end,
            HostImportRangeGuard {
                ranges: Arc::clone(&self.ranges),
                base: start,
                guest_bytes: Arc::clone(&self.guest_bytes),
                marked_guest_bytes: 0,
                _device: nyxia_os::write_track::device_hold(start, end - start),
            },
        ))
    }

    /// Where the live import that starts at or below `address` ends: past `address` if it covers
    /// it.
    pub(crate) fn end_at_or_below(&self, address: u64) -> Option<u64> {
        let address = usize::try_from(address).ok()?;
        let ranges = self.ranges.lock().unwrap_or_else(|p| p.into_inner());
        ranges
            .range(..=address)
            .next_back()
            .map(|(_, meta)| meta.end as u64)
    }

    /// Where the next live import above `address` starts.
    pub(crate) fn next_start_above(&self, address: u64) -> Option<u64> {
        let address = usize::try_from(address).ok()?;
        let ranges = self.ranges.lock().unwrap_or_else(|p| p.into_inner());
        ranges
            .range((
                std::ops::Bound::Excluded(address),
                std::ops::Bound::Unbounded,
            ))
            .next()
            .map(|(&start, _)| start as u64)
    }

    /// Bytes of `[start, end)` that live imports hold.
    pub(crate) fn covered_bytes(&self, start: u64, end: u64) -> u64 {
        let ranges = self.ranges.lock().unwrap_or_else(|p| p.into_inner());
        ranges
            .iter()
            .map(|(&from, meta)| {
                (meta.end as u64)
                    .min(end)
                    .saturating_sub((from as u64).max(start))
            })
            .sum()
    }

    /// Weak handle to the live imported guest byte counter for the memory ledger.
    pub(crate) fn guest_import_counter(&self) -> Weak<AtomicU64> {
        Arc::downgrade(&self.guest_bytes)
    }

    /// Weak handle to the live import range map for periodic memory-ledger breakdowns.
    pub(crate) fn weak_imports(&self) -> WeakHostImportRegistry {
        WeakHostImportRegistry {
            ranges: Arc::downgrade(&self.ranges),
        }
    }
}

/// RAII guard releasing an [`ActiveHostImportRegistry`] no-import exclusion when dropped.
pub struct NoImportRangeGuard {
    excluded: Arc<Mutex<ExcludedRanges>>,
    id: u64,
    start: usize,
    end: usize,
}

impl NoImportRangeGuard {
    /// Chunk-aligned excluded interval `[start, end)`.
    #[must_use]
    pub const fn range(&self) -> (usize, usize) {
        (self.start, self.end)
    }
}

impl Drop for NoImportRangeGuard {
    fn drop(&mut self) {
        let mut excluded = self.excluded.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(pos) = excluded
            .entries
            .iter()
            .position(|&(id, _, _)| id == self.id)
        {
            excluded.entries.swap_remove(pos);
        }
    }
}

/// RAII guard releasing an [`ActiveHostImportRegistry`] reservation when dropped.
///
/// Must be dropped only after `host.destroy_buffer()` completes (or leaked via
/// `std::mem::forget` if `wait_idle()` fails so the still-live GPU import stays reserved).
/// While it lives, write tracking reads the memory every time: every import of guest memory has
/// one from before the host is handed it, as the card's writes raise no fault.
pub struct HostImportRangeGuard {
    ranges: Arc<Mutex<BTreeMap<usize, ImportRangeMeta>>>,
    base: usize,
    guest_bytes: Arc<AtomicU64>,
    marked_guest_bytes: u64,
    _device: nyxia_os::write_track::DeviceHold,
}

impl HostImportRangeGuard {
    /// Name what the device holds this import as, for the write-tracking cover line.
    pub(crate) fn used_as(&self, used_as: nyxia_os::write_track::DeviceUse) {
        self._device.used_as(used_as);
        let mut ranges = self.ranges.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(meta) = ranges.get_mut(&self.base) {
            meta.used_as = used_as;
        }
    }

    /// Count this reservation as imported guest memory until the guard is released. Reservations
    /// that import emulator-owned memory are left unmarked.
    pub(crate) fn mark_guest_import(&mut self) {
        if self.marked_guest_bytes != 0 {
            return;
        }
        let end = {
            let mut ranges = self.ranges.lock().unwrap_or_else(|p| p.into_inner());
            ranges.get_mut(&self.base).map(|meta| {
                meta.is_guest_import = true;
                meta.end
            })
        };
        let Some(end) = end else {
            return;
        };
        self.marked_guest_bytes = end.saturating_sub(self.base) as u64;
        self.guest_bytes
            .fetch_add(self.marked_guest_bytes, Ordering::Relaxed);
    }
}

impl Drop for HostImportRangeGuard {
    fn drop(&mut self) {
        self.guest_bytes
            .fetch_sub(self.marked_guest_bytes, Ordering::Relaxed);
        let mut ranges = self.ranges.lock().unwrap_or_else(|p| p.into_inner());
        ranges.remove(&self.base);
    }
}

/// Owned guest allocation paired with the allocator that produced it.
///
/// Constructed only for a non-zero successful [`GuestResourceAllocator::allocate`] result
/// and freed exactly once when its owning [`ResourceInner`] drops.
pub(crate) struct GuestAllocation {
    allocator: Arc<dyn GuestResourceAllocator>,
    pub(crate) address: usize,
    attributes: u64,
    pub(super) imported: bool,
    import_range: Option<HostImportRangeGuard>,
}

impl GuestAllocation {
    pub(crate) fn new(
        allocator: Arc<dyn GuestResourceAllocator>,
        address: usize,
        attributes: u64,
        imported: bool,
    ) -> Self {
        Self {
            allocator,
            address,
            attributes,
            imported,
            import_range: None,
        }
    }

    pub(crate) fn new_imported(
        allocator: Arc<dyn GuestResourceAllocator>,
        address: usize,
        attributes: u64,
        import_range: HostImportRangeGuard,
    ) -> Self {
        Self {
            allocator,
            address,
            attributes,
            imported: true,
            import_range: Some(import_range),
        }
    }

    pub(super) fn free(mut self) {
        // Release the active-import range reservation after `destroy_buffer()` has already run
        // and before handing the address back to the guest allocator.
        drop(self.import_range.take());
        self.allocator.free(self.address, self.attributes);
    }
}

/// Public WinNT `PAGE_NOACCESS` base protection.
const PAGE_NOACCESS: u32 = 0x01;
/// Public WinNT `PAGE_READWRITE` base protection.
const PAGE_READWRITE: u32 = 0x04;
/// Public WinNT `PAGE_WRITECOPY` base protection.
const PAGE_WRITECOPY: u32 = 0x08;
/// Public WinNT `PAGE_EXECUTE` base protection (not CPU-readable).
const PAGE_EXECUTE: u32 = 0x10;
/// Public WinNT `PAGE_EXECUTE_READWRITE` base protection.
const PAGE_EXECUTE_READWRITE: u32 = 0x40;
/// Public WinNT `PAGE_EXECUTE_WRITECOPY` base protection.
const PAGE_EXECUTE_WRITECOPY: u32 = 0x80;
/// Public WinNT `PAGE_GUARD` modifier.
const PAGE_GUARD: u32 = 0x100;
/// Mask extracting the base WinNT page protection value.
const PAGE_PROTECTION_MASK: u32 = 0xFF;

/// Return `true` when `protection` denotes a CPU-readable, non-guarded Win32 page protection.
pub(crate) fn is_readable_page_protection(protection: u32) -> bool {
    let base = protection & PAGE_PROTECTION_MASK;
    base != 0 && base != PAGE_NOACCESS && base != PAGE_EXECUTE && (protection & PAGE_GUARD) == 0
}

/// Return `true` when `protection` denotes a CPU-writable, non-guarded Win32 page protection.
pub(crate) fn is_writable_page_protection(protection: u32) -> bool {
    let base = protection & PAGE_PROTECTION_MASK;
    (protection & PAGE_GUARD) == 0
        && matches!(
            base,
            PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
        )
}

fn is_committed_guest_range_with(
    query: &VirtualAllocationQueryCallback,
    addr: u64,
    size: u64,
    protect_ok: impl Fn(u32) -> bool,
) -> bool {
    if addr == 0 || size == 0 {
        return false;
    }
    let Some(end) = addr.checked_add(size) else {
        return false;
    };
    if usize::try_from(addr).is_err()
        || usize::try_from(size).is_err()
        || usize::try_from(end).is_err()
    {
        return false;
    }
    let mut cursor = addr;
    while cursor < end {
        let Ok(cursor_usize) = usize::try_from(cursor) else {
            return false;
        };
        let Some(info) = query(cursor_usize) else {
            return false;
        };
        if !info.committed || !protect_ok(info.protection) || info.region_size == 0 {
            return false;
        }
        let region_base = info.region_base as u64;
        let Some(region_end) = region_base.checked_add(info.region_size as u64) else {
            return false;
        };
        if cursor < region_base || region_end <= cursor {
            return false;
        }
        cursor = region_end;
    }
    true
}

/// Verify that `[addr .. addr + size)` is completely covered by committed, CPU-readable guest
/// virtual regions reported by `query`.
///
/// Rejects zero addresses, zero sizes, arithmetic overflow, addresses/sizes that do not fit in
/// `usize`, zero-sized or non-progressing regions, uncommitted regions, and non-readable or
/// guarded Win32 page protections.
pub(crate) fn is_committed_readable_guest_range(
    query: &VirtualAllocationQueryCallback,
    addr: u64,
    size: u64,
) -> bool {
    is_committed_guest_range_with(query, addr, size, is_readable_page_protection)
}

/// Return the byte length of the contiguous committed, CPU-readable prefix starting at `addr`,
/// clamped to at most `max_size` bytes.
///
/// Enforces the same safety invariants as [`is_committed_readable_guest_range`] (non-zero address,
/// overflow checks, `isize::MAX` bound, non-progressing region guard, and readable page
/// protections) while letting tiled textures safely read populated data when a guest allocation
/// stops short of trailing tile alignment padding.
pub(crate) fn committed_readable_prefix_len(
    query: &VirtualAllocationQueryCallback,
    addr: u64,
    max_size: u64,
) -> usize {
    if addr == 0 || max_size == 0 {
        return 0;
    }
    let Some(end) = addr.checked_add(max_size) else {
        return 0;
    };
    let mut cursor = addr;
    while cursor < end {
        let Ok(cursor_usize) = usize::try_from(cursor) else {
            break;
        };
        let Some(info) = query(cursor_usize) else {
            break;
        };
        if !info.committed || !is_readable_page_protection(info.protection) || info.region_size == 0
        {
            break;
        }
        let region_base = info.region_base as u64;
        let Some(region_end) = region_base.checked_add(info.region_size as u64) else {
            break;
        };
        if cursor < region_base || region_end <= cursor {
            break;
        }
        cursor = region_end;
    }
    let len = cursor.min(end).saturating_sub(addr);
    let max_isize = isize::MAX as u64;
    len.min(max_isize) as usize
}

/// Upper bound on virtual-region steps walked by [`committed_readable_runs`] and
/// [`collect_committed_readable_runs_in`] so pathological alternating allocations cannot spin.
pub(super) const MAX_COMMITTED_RUN_STEPS: usize = 65_536;

/// Committed, CPU-readable byte runs within `[addr .. addr + max_size)`.
///
/// Uses [`Self::Contiguous`] with zero heap allocation whenever the range is unreadable (`0`),
/// fully committed, or has a single committed prefix with no committed readable pages after the
/// first hole.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum CommittedReadableRuns {
    Contiguous(usize),
    /// Sorted, non-empty, disjoint, non-adjacent byte-offset ranges relative to `addr`.
    Sparse(Vec<Range<usize>>),
}

/// Return `true` if any byte in `[addr .. addr + max_size)` is committed and CPU-readable,
/// walking past uncommitted or non-readable holes without allocating.
pub(crate) fn has_any_committed_readable_guest_byte(
    query: &VirtualAllocationQueryCallback,
    addr: u64,
    max_size: u64,
) -> bool {
    if addr == 0 || max_size == 0 {
        return false;
    }
    let Some(raw_end) = addr.checked_add(max_size) else {
        return false;
    };
    let end = raw_end.min(addr.saturating_add(isize::MAX as u64));
    let mut cursor = addr;
    for _ in 0..MAX_COMMITTED_RUN_STEPS {
        if cursor >= end {
            break;
        }
        let Ok(cursor_usize) = usize::try_from(cursor) else {
            break;
        };
        let Some(info) = query(cursor_usize) else {
            break;
        };
        if info.region_size == 0 {
            break;
        }
        let region_base = info.region_base as u64;
        let Some(region_end) = region_base.checked_add(info.region_size as u64) else {
            break;
        };
        if cursor < region_base || region_end <= cursor {
            break;
        }
        if info.committed && is_readable_page_protection(info.protection) && region_end > cursor {
            return true;
        }
        cursor = region_end;
    }
    false
}

/// Collect all committed, CPU-readable runs inside `[base_addr + subrange.start .. base_addr +
/// subrange.end)` as sorted, coalesced ranges relative to `base_addr`, appending to `out`.
pub(crate) fn collect_committed_readable_runs_in(
    query: &VirtualAllocationQueryCallback,
    base_addr: u64,
    subrange: &Range<usize>,
    out: &mut Vec<Range<usize>>,
) {
    if base_addr == 0 || subrange.is_empty() {
        return;
    }
    let Some(start) = base_addr.checked_add(subrange.start as u64) else {
        return;
    };
    let Some(raw_end) = base_addr.checked_add(subrange.end as u64) else {
        return;
    };
    let end = raw_end.min(base_addr.saturating_add(isize::MAX as u64));
    let mut cursor = start;
    for _ in 0..MAX_COMMITTED_RUN_STEPS {
        if cursor >= end {
            break;
        }
        let Ok(cursor_usize) = usize::try_from(cursor) else {
            break;
        };
        let Some(info) = query(cursor_usize) else {
            break;
        };
        if info.region_size == 0 {
            break;
        }
        let region_base = info.region_base as u64;
        let Some(region_end) = region_base.checked_add(info.region_size as u64) else {
            break;
        };
        if cursor < region_base || region_end <= cursor {
            break;
        }
        if info.committed && is_readable_page_protection(info.protection) {
            let rel_start = (cursor - base_addr) as usize;
            let rel_end = (region_end.min(end) - base_addr) as usize;
            if rel_start < rel_end {
                if let Some(last) = out.last_mut()
                    && last.end == rel_start
                {
                    last.end = rel_end;
                } else {
                    out.push(rel_start..rel_end);
                }
            }
        }
        cursor = region_end;
    }
}

/// Collect all committed, CPU-readable byte runs within `[addr .. addr + max_size)`.
///
/// Enforces the same overflow, `isize::MAX`, zero-region, non-progressing region, and
/// readable-protection guards as [`committed_readable_prefix_len`], while continuing past
/// uncommitted or non-readable holes so tiled UMA textures can read committed pages and lower
/// mips that follow a gap.
///
/// Performs zero heap allocations when the range is fully committed, completely unreadable, or
/// consists of a single prefix with no committed readable pages past the first hole.
pub(crate) fn committed_readable_runs(
    query: &VirtualAllocationQueryCallback,
    addr: u64,
    max_size: u64,
) -> CommittedReadableRuns {
    if addr == 0 || max_size == 0 {
        return CommittedReadableRuns::Contiguous(0);
    }
    let Some(raw_end) = addr.checked_add(max_size) else {
        return CommittedReadableRuns::Contiguous(0);
    };
    let end = raw_end.min(addr.saturating_add(isize::MAX as u64));
    let mut cursor = addr;
    let mut prefix_len = 0usize;
    let mut saw_hole = false;
    let mut sparse: Option<Vec<Range<usize>>> = None;

    for _ in 0..MAX_COMMITTED_RUN_STEPS {
        if cursor >= end {
            break;
        }
        let Ok(cursor_usize) = usize::try_from(cursor) else {
            break;
        };
        let Some(info) = query(cursor_usize) else {
            break;
        };
        if info.region_size == 0 {
            break;
        }
        let region_base = info.region_base as u64;
        let Some(region_end) = region_base.checked_add(info.region_size as u64) else {
            break;
        };
        if cursor < region_base || region_end <= cursor {
            break;
        }
        if info.committed && is_readable_page_protection(info.protection) {
            let rel_start = (cursor - addr) as usize;
            let rel_end = (region_end.min(end) - addr) as usize;
            if rel_start < rel_end {
                if !saw_hole {
                    prefix_len = rel_end;
                } else {
                    let runs = sparse.get_or_insert_with(|| {
                        let mut v = Vec::new();
                        if prefix_len > 0 {
                            v.push(0..prefix_len);
                        }
                        v
                    });
                    if let Some(last) = runs.last_mut()
                        && last.end == rel_start
                    {
                        last.end = rel_end;
                    } else {
                        runs.push(rel_start..rel_end);
                    }
                }
            }
        } else {
            saw_hole = true;
        }
        cursor = region_end;
    }

    match sparse {
        Some(runs) => CommittedReadableRuns::Sparse(runs),
        None => CommittedReadableRuns::Contiguous(prefix_len),
    }
}

/// Verify that `[addr .. addr + size)` is completely covered by committed, CPU-writable guest
/// virtual regions reported by `query`.
pub(crate) fn is_committed_writable_guest_range(
    query: &VirtualAllocationQueryCallback,
    addr: u64,
    size: u64,
) -> bool {
    is_committed_guest_range_with(query, addr, size, is_writable_page_protection)
}

/// Return `true` if any tracked guest virtual allocation overlapping `[addr .. addr + size)` is
/// backed by a `MEM_PHYSICAL` reservation (`info.is_physical == true`).
///
/// Walks the tracked allocation runs covering `[addr .. addr + size)` without requiring every
/// intermediate page to be committed or readable, so a range crossing from an ordinary allocation
/// into a (committed or uncommitted) `MEM_PHYSICAL` reservation still returns `true`.
pub(crate) fn range_touches_physical_allocation(
    query: &VirtualAllocationQueryCallback,
    addr: u64,
    size: u64,
) -> bool {
    if addr == 0 || size == 0 {
        return false;
    }
    let Some(end) = addr.checked_add(size) else {
        return false;
    };
    let mut cursor = addr;
    while cursor < end {
        let Ok(cursor_usize) = usize::try_from(cursor) else {
            return false;
        };
        let Some(info) = query(cursor_usize) else {
            return false;
        };
        if info.is_physical {
            return true;
        }
        let region_base = info.region_base as u64;
        let next = match region_base.checked_add(info.region_size as u64) {
            Some(region_end)
                if info.region_size != 0 && cursor >= region_base && region_end > cursor =>
            {
                region_end
            }
            _ => {
                let alloc_base = info.allocation_base as u64;
                match alloc_base.checked_add(info.allocation_size as u64) {
                    Some(alloc_end)
                        if info.allocation_size != 0
                            && cursor >= alloc_base
                            && alloc_end > cursor =>
                    {
                        alloc_end
                    }
                    _ => return false,
                }
            }
        };
        cursor = next;
    }
    false
}

/// Non-owning guest UMA virtual-memory range synchronized into a host `Upload` buffer on submit.
pub(crate) struct GuestVaSync {
    pub(super) addr: usize,
    pub(super) size: usize,
    pub(super) query: VirtualAllocationQueryCallback,
    pub(super) last_flushed: Mutex<Option<Vec<u8>>>,
    /// Monotonic generation bumped whenever `last_flushed` is updated or replaced so parallel
    /// pure-CPU buffer preparation detects concurrent `Unmap` / direct flushes before committing.
    generation: AtomicU64,
    clean_submit_streak: AtomicU32,
    /// Optional lifetime pin keeping `[addr .. addr + size)` committed and readable until after
    /// `ResourceInner::drop` destroys the host buffer (or leaked on `wait_idle()` failure).
    _pin: Option<Box<dyn GuestMemoryPin>>,
    /// Optional pinner used for short-lived per-flush pins when `_pin` is `None` (e.g.
    /// `MEM_PHYSICAL` ranges that must remain remappable via `UpdatePageMappingsX`).
    pub(super) transient_pinner: Option<Arc<dyn GuestMemoryPinner>>,
}

impl GuestVaSync {
    /// Create a new guest-VA sync source covering `[addr .. addr + size)`.
    #[cfg(test)]
    pub(crate) fn new(addr: usize, size: usize, query: VirtualAllocationQueryCallback) -> Self {
        Self::with_transient_pinner(addr, size, query, None)
    }

    /// Create a new guest-VA sync source covering `[addr .. addr + size)` with an optional
    /// transient per-flush pinner and no permanent pin.
    pub(crate) fn with_transient_pinner(
        addr: usize,
        size: usize,
        query: VirtualAllocationQueryCallback,
        transient_pinner: Option<Arc<dyn GuestMemoryPinner>>,
    ) -> Self {
        Self {
            addr,
            size,
            query,
            last_flushed: Mutex::new(None),
            generation: AtomicU64::new(0),
            clean_submit_streak: AtomicU32::new(0),
            _pin: None,
            transient_pinner,
        }
    }

    /// Create a new guest-VA sync source pre-seeded with the exact bytes already uploaded to the
    /// host buffer at creation time.
    ///
    /// Falls back to an unseeded snapshot (`None`) when `initial.len() != size`.
    #[cfg(test)]
    pub(crate) fn with_initial(
        addr: usize,
        size: usize,
        query: VirtualAllocationQueryCallback,
        initial: Vec<u8>,
    ) -> Self {
        Self::with_initial_and_transient_pinner(addr, size, query, initial, None)
    }

    /// Create a new guest-VA sync source pre-seeded with `initial` bytes and an optional transient
    /// per-flush pinner (holding no permanent lifetime pin).
    ///
    /// Falls back to an unseeded snapshot (`None`) when `initial.len() != size`.
    pub(crate) fn with_initial_and_transient_pinner(
        addr: usize,
        size: usize,
        query: VirtualAllocationQueryCallback,
        initial: Vec<u8>,
        transient_pinner: Option<Arc<dyn GuestMemoryPinner>>,
    ) -> Self {
        let last_flushed = (initial.len() == size).then_some(initial);
        if let Some(buf) = last_flushed.as_ref() {
            crate::trace::resource_memory_profile()
                .record_buffer_cpu_shadow_alloc(buf.len() as u64);
        }
        Self {
            addr,
            size,
            query,
            last_flushed: Mutex::new(last_flushed),
            generation: AtomicU64::new(0),
            clean_submit_streak: AtomicU32::new(0),
            _pin: None,
            transient_pinner,
        }
    }

    /// Create a new guest-VA sync source pre-seeded with `initial` bytes and owning a lifetime
    /// [`GuestMemoryPin`] that remains active until after `ResourceInner::drop` destroys the host
    /// buffer.
    pub(crate) fn with_initial_and_pin(
        addr: usize,
        size: usize,
        query: VirtualAllocationQueryCallback,
        initial: Vec<u8>,
        pin: Box<dyn GuestMemoryPin>,
    ) -> Self {
        let last_flushed = (initial.len() == size).then_some(initial);
        if let Some(buf) = last_flushed.as_ref() {
            crate::trace::resource_memory_profile()
                .record_buffer_cpu_shadow_alloc(buf.len() as u64);
        }
        Self {
            addr,
            size,
            query,
            last_flushed: Mutex::new(last_flushed),
            generation: AtomicU64::new(0),
            clean_submit_streak: AtomicU32::new(0),
            _pin: Some(pin),
            transient_pinner: None,
        }
    }

    /// Return `true` when this sync source owns a permanent lifetime pin.
    #[inline]
    pub(crate) fn has_lifetime_pin(&self) -> bool {
        self._pin.is_some()
    }

    /// Return the number of consecutive clean compares since the last upload or `Map`/`Unmap`.
    #[inline]
    pub(crate) fn clean_submit_streak(&self) -> u32 {
        self.clean_submit_streak.load(Ordering::Acquire)
    }

    /// Record a completed clean compare (saturating at `u32::MAX`) and return the new streak.
    #[inline]
    pub(crate) fn record_clean_scan(&self) -> u32 {
        match self
            .clean_submit_streak
            .try_update(Ordering::AcqRel, Ordering::Acquire, |streak| {
                streak.checked_add(1)
            }) {
            Ok(prev) => prev.saturating_add(1),
            Err(cur) => cur,
        }
    }

    /// Return the monotonic snapshot generation for optimistic parallel diff commits.
    #[inline]
    pub(crate) fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// Advance the monotonic snapshot generation after mutating `last_flushed`.
    #[inline]
    pub(crate) fn bump_generation(&self) {
        self.generation.fetch_add(1, Ordering::Release);
    }

    /// Reset the clean-scan streak so the buffer returns to the hot every-submit scan path,
    /// returning the previous streak.
    #[inline]
    pub(crate) fn record_dirty_upload(&self) -> u32 {
        self.clean_submit_streak.swap(0, Ordering::AcqRel)
    }
}

impl Drop for GuestVaSync {
    fn drop(&mut self) {
        if let Some(buf) = self
            .last_flushed
            .get_mut()
            .unwrap_or_else(|p| p.into_inner())
            .take()
        {
            crate::trace::resource_memory_profile().record_buffer_cpu_shadow_free(buf.len() as u64);
        }
    }
}

/// A batch of first uploads goes to the queue when the list holds this many textures, or
/// [`BATCH_STAGING_CHUNK_BYTES`] of guest content, whichever comes first.
pub(crate) const FIRST_UPLOAD_BATCH_TEXTURES: usize = 64;

enum FirstUploadKind {
    /// New inline texture (not yet registered on `UploadTracker`).
    Inline {
        /// Not a render target, depth target or UAV: scanned again while it can still fill.
        non_writable: bool,
        linear: bool,
    },
    /// New placed Xbox UMA texture (already registered on `UploadTracker` via `ResourceInner`).
    Placed {
        /// Not a render target, depth target or UAV: record zero/unreadable subresources as
        /// pending.
        track_pending: bool,
    },
    /// Deferred `Resource::Unmap` subresource upload for a placed/committed Xbox UMA texture.
    Unmap {
        /// Sorted, deduplicated subresource indices to upload from latest guest bytes.
        targets: Vec<usize>,
        /// Weak owning resource so `current_texture_state()` syncs after commit without keeping
        /// dropped resources alive.
        owner: Weak<ResourceInner>,
        /// `true` when a `Late` entry for this backing was merged into this `Unmap` before flush
        /// and `targets` does not cover every subresource, so any non-targeted dirty subresource
        /// is rechecked on the next submission.
        also_late: bool,
    },
    /// Listed at a descriptor reference or watch turn, after the texture was first queued.
    Late,
}

enum FirstUploadJob {
    First {
        track_pending: bool,
    },
    Unmap {
        targets: Vec<usize>,
        owner: Weak<ResourceInner>,
    },
    Late,
}

/// Weak handle letting `Resource::Unmap` enqueue deferred Xbox UMA texture uploads onto its
/// owning [`UploadTracker`]'s batched `first_uploads` queue without keeping either the tracker or
/// the resource alive.
pub(super) struct UnmapUploadSink {
    first_uploads: Weak<Mutex<FirstUploads>>,
    owner: Weak<ResourceInner>,
}

impl UnmapUploadSink {
    pub(super) fn queue_unmap(
        &self,
        backing: &Arc<XboxTextureGuestBacking>,
        targets: Vec<usize>,
    ) -> Result<(), Vec<usize>> {
        let Some(first_uploads) = self.first_uploads.upgrade() else {
            return Err(targets);
        };
        let mut list = first_uploads.lock().unwrap_or_else(|p| p.into_inner());
        queue_unmap_into_list(&mut list, backing, self.owner.clone(), targets);
        Ok(())
    }
}

fn queue_unmap_into_list(
    list: &mut FirstUploads,
    backing: &Arc<XboxTextureGuestBacking>,
    owner: Weak<ResourceInner>,
    mut targets: Vec<usize>,
) {
    if targets.is_empty() {
        return;
    }
    let total_subs = backing.layout.subresources.len();
    targets.sort_unstable();
    targets.dedup();
    if let Some(existing) = list
        .entries
        .iter_mut()
        .find(|entry| Arc::ptr_eq(&entry.backing, backing))
    {
        match &mut existing.kind {
            FirstUploadKind::Unmap {
                targets: existing_targets,
                also_late,
                ..
            } => {
                existing_targets.extend(targets);
                existing_targets.sort_unstable();
                existing_targets.dedup();
                if existing_targets.len() >= total_subs {
                    *also_late = false;
                }
            }
            FirstUploadKind::Inline { .. } | FirstUploadKind::Placed { .. } => {
                // `prepare_first_upload` runs at flush time and reads latest guest bytes across
                // all subresources (and captures raw baselines when `ever_mapped == true`).
            }
            FirstUploadKind::Late => {
                let covers_all = targets.len() >= total_subs;
                existing.kind = FirstUploadKind::Unmap {
                    targets,
                    owner,
                    also_late: !covers_all,
                };
            }
        }
        return;
    }
    backing.mark_first_upload_queued();
    list.bytes = list.bytes.saturating_add(backing.estimated_prepare_bytes());
    list.entries.push(FirstUpload {
        backing: Arc::clone(backing),
        kind: FirstUploadKind::Unmap {
            targets,
            owner,
            also_late: false,
        },
    });
}

struct FirstUpload {
    backing: Arc<XboxTextureGuestBacking>,
    kind: FirstUploadKind,
}

impl FirstUpload {
    #[inline]
    fn is_late(&self) -> bool {
        matches!(self.kind, FirstUploadKind::Late)
    }
}

#[derive(Default)]
struct FirstUploads {
    entries: Vec<FirstUpload>,
    bytes: u64,
}

/// Textures whose first upload failed, by address. Each is held, so that no other texture can
/// come to be at that address while the list is in use.
pub(super) type KeptBack = HashMap<*const XboxTextureGuestBacking, Arc<XboxTextureGuestBacking>>;

pub(super) enum DeferredXboxEntry {
    Placed(Arc<ResourceInner>),
    Inline(Arc<XboxTextureGuestBacking>, Arc<dyn HostGpu>),
}

impl DeferredXboxEntry {
    pub(super) fn pending_scan_bytes(&self) -> u64 {
        match self {
            DeferredXboxEntry::Placed(res) => res
                .xbox_texture_backing
                .as_ref()
                .map_or(0, |b| b.pending_scan_bytes()),
            DeferredXboxEntry::Inline(backing, _) => backing.pending_scan_bytes(),
        }
    }
}

enum PreparedCandidateOutcome {
    Prepared(PreparedTextureUpload),
    SkippedClean,
    NoOp,
    /// The job itself failed, so there is no texture to count it on.
    Lost(GpuError),
}

fn prepare_candidate(entry: &DeferredXboxEntry) -> PreparedCandidateOutcome {
    match entry {
        DeferredXboxEntry::Placed(res) => match res.prepare_xbox_texture_upload() {
            Ok(Some(prepared)) => PreparedCandidateOutcome::Prepared(prepared),
            Ok(None) => {
                if res.xbox_texture_backing.as_ref().is_some_and(|b| {
                    if b.is_destroyed() {
                        return false;
                    }
                    let mapped = b.map_count.load(Ordering::Acquire) > 0;
                    let ever_mapped = b.ever_mapped.load(Ordering::Acquire);
                    let tiled = b.layout.is_tiled();
                    let eligible = if res.force_full_flush.load(Ordering::Relaxed) {
                        mapped
                            || ever_mapped
                            || is_linear_texture_layout(res.desc.layout)
                            || (tiled && b.has_pending_unpopulated())
                    } else if tiled {
                        mapped || ever_mapped || b.has_pending_unpopulated()
                    } else {
                        mapped || ever_mapped || is_linear_texture_layout(res.desc.layout)
                    };
                    eligible && (mapped || res.is_non_writable_xbox_texture())
                }) {
                    PreparedCandidateOutcome::SkippedClean
                } else {
                    PreparedCandidateOutcome::NoOp
                }
            }
            Err(err) => {
                if let Some(backing) = res.xbox_texture_backing.as_ref() {
                    backing.count_upload_failure(&err);
                }
                PreparedCandidateOutcome::NoOp
            }
        },
        DeferredXboxEntry::Inline(backing, host) => {
            if backing.is_destroyed() {
                return PreparedCandidateOutcome::NoOp;
            }
            match backing.prepare_pending_upload(host, true, None) {
                Ok(Some(prepared)) => PreparedCandidateOutcome::Prepared(prepared),
                Ok(None) => PreparedCandidateOutcome::SkippedClean,
                Err(err) => {
                    backing.count_upload_failure(&err);
                    PreparedCandidateOutcome::NoOp
                }
            }
        }
    }
}

/// Result of atomically validating and pinning eligible unpinned `GuestVaSync` upload buffers
/// sharing the first transient pinner discovered in a buffer slice.
struct BufferBatchPin {
    /// Held strictly across CPU-only preparation and explicitly dropped before any `HostGpu` call.
    _guard: Box<dyn GuestMemoryPin>,
    /// Per-buffer coverage indexed identically to the input slice:
    /// - `None`: not covered by this batch pin (use normal per-buffer path).
    /// - `Some(false)`: covered and verified invalid/unreadable (return `NoOp`).
    /// - `Some(true)`: covered, verified committed+readable, and pinned by `_guard`.
    states: Vec<Option<bool>>,
}

impl BufferBatchPin {
    fn acquire(buffers: &[(SlotHandle, Arc<ResourceInner>)]) -> Option<Self> {
        let mut pinner: Option<&Arc<dyn GuestMemoryPinner>> = None;
        let mut covered_indices: Vec<usize> = Vec::new();
        let mut ranges: Vec<(usize, usize)> = Vec::new();

        for (i, (_, res)) in buffers.iter().enumerate() {
            if !matches!(res.handle, super::ResourceHandle::Buffer(_))
                || res.memory_class != MemoryClass::Upload
                || res.is_imported()
            {
                continue;
            }
            let Some(sync) = res.guest_va_sync.as_ref() else {
                continue;
            };
            if sync.size == 0 || sync.has_lifetime_pin() {
                continue;
            }
            let Some(buf_pinner) = sync.transient_pinner.as_ref() else {
                continue;
            };
            match pinner {
                None => pinner = Some(buf_pinner),
                Some(first) if Arc::ptr_eq(first, buf_pinner) => {}
                Some(_) => continue,
            }
            covered_indices.push(i);
            ranges.push((sync.addr, sync.size));
        }

        let pinner = pinner?;
        if ranges.is_empty() {
            return None;
        }
        let (guard, valid) = pinner.pin_readable_batch(&ranges)?;
        if valid.len() != ranges.len() {
            drop(guard);
            return None;
        }
        let mut states = vec![None; buffers.len()];
        for (idx, is_valid) in covered_indices.into_iter().zip(valid) {
            states[idx] = Some(is_valid);
        }
        Some(Self {
            _guard: guard,
            states,
        })
    }
}

/// Callback hook letting [`UploadTracker::reap_deferred`] non-blockingly drain completed
/// timeline-retired inline Xbox textures without introducing a `resource` -> `device` cycle.
pub(crate) trait DeferredInlineTextureReaper: Send + Sync {
    fn reap_completed(&self, host: &dyn HostGpu) -> usize;
    /// Evict textures that no descriptor refers to, if a pass is due.
    fn evict_idle(self: Arc<Self>, host: &Arc<dyn HostGpu>, upload_tracker: &Arc<UploadTracker>);
}

/// Snapshot of cumulative DirectStorage guest-write notification counters on [`UploadTracker`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DStorageNotifyStats {
    pub ranges: u64,
    pub inline_hits: u64,
    pub placed_hits: u64,
    pub buffer_hits: u64,
    pub skipped_writable: u64,
}

/// Without a new presented frame for this long (e.g. a loading screen after frame 1), cold scan
/// budgets refresh per submit so late CPU writes are never starved (matches `upload_watch.rs`).
const COLD_SCAN_NO_FRAME: std::time::Duration = std::time::Duration::from_secs(2);

/// Per-presented-frame scan budgets for cold buckets (`ColdBuffers`, `PendingCold`,
/// `ColdTextures`).
///
/// Keyed on `presented_frames()` (matching `upload_watch::Turns`'s `FRAME_BYTES` pattern):
/// - Before the first `Present()` (`frame == 0`), budgets refresh on every submit so boot and
///   pre-present uploads never starve.
/// - Once presenting (`frame > 0`), budgets reset whenever `presented_frames()` advances (or
///   after [`COLD_SCAN_NO_FRAME`] without a new frame so stalled loading screens still progress).
///
/// Lock order: strict leaf lock acquired only while holding `UploadTracker::buckets`.
#[derive(Debug, Default)]
struct ColdScanBudget {
    last_frame: Option<u64>,
    frame_began: Option<Instant>,
    cold_buffers_remaining: usize,
    cold_textures_remaining: usize,
    pending_cold_count_remaining: usize,
    pending_cold_bytes_remaining: u64,
    pending_cold_oversized_admitted: bool,
}

impl ColdScanBudget {
    fn sync_frame(&mut self, frame: u64, now: Instant, pending_budget_bytes: u64) {
        let no_frame_elapsed = self
            .frame_began
            .is_some_and(|began| now.saturating_duration_since(began) >= COLD_SCAN_NO_FRAME);
        if frame == 0 || self.last_frame != Some(frame) || no_frame_elapsed {
            self.last_frame = Some(frame);
            self.frame_began = (frame > 0).then_some(now);
            self.cold_buffers_remaining = MAX_COLD_GUEST_VA_SYNC_SCANS_PER_SUBMIT;
            self.cold_textures_remaining = MAX_COLD_LINEAR_SCANS_PER_SUBMIT;
            self.pending_cold_count_remaining = MAX_COLD_PENDING_TILED_SCANS_PER_SUBMIT;
            self.pending_cold_bytes_remaining = pending_budget_bytes;
            self.pending_cold_oversized_admitted = false;
        }
    }
}

/// Device-wide tracker of live Upload resources for persistent-map flushing on submit.
pub struct UploadTracker {
    buckets: Mutex<UploadBuckets>,
    cold_budget: Mutex<ColdScanBudget>,
    wake: Arc<TrackerWakeState>,
    /// Data-only records of the live resource textures (memory ledger).
    pub(crate) resource_textures: Arc<crate::mem_ledger::ResourceTextureLedger>,
    staging_reaper: Arc<XboxTextureStagingReaper>,
    /// Advances at every submission; a texture is compared once per value on a new reference.
    submission_window: AtomicU64,
    /// Textures referenced again within one window, compared at the next submission, and those
    /// whose upload a shortage refused, listed again then.
    rechecks: Mutex<Vec<Weak<XboxTextureGuestBacking>>>,
    /// Held while the queued comparisons upload, so that no submission passes them, and while a
    /// reference decides between comparing now and queueing.
    recheck_order: Mutex<()>,
    /// The textures compared with what was sent of them, turn by turn.
    watched: WatchList,
    /// Size-classed interval index over live tracked textures and `GuestVaSync` buffers for
    /// O(log N + K) DirectStorage write-completion invalidation.
    va_index: Mutex<VaRangeIndex>,
    /// Fast flag set when DirectStorage pushed one or more `(guest_va, len)` completions.
    guest_write_dirty: AtomicBool,
    /// Coalesced-on-drain queue of `(guest_va, byte_len)` spans written by DirectStorage workers.
    ///
    /// Leaf mutex: never acquired while holding `buckets` or `va_index`, so DirectStorage workers
    /// never block on GPU submission or recording locks.
    pending_guest_writes: Mutex<Vec<(u64, usize)>>,
    dstorage_notify_ranges: AtomicU64,
    dstorage_notify_inline_hits: AtomicU64,
    dstorage_notify_placed_hits: AtomicU64,
    dstorage_notify_buffer_hits: AtomicU64,
    dstorage_notify_skipped_writable: AtomicU64,
    /// New inline/placed textures and deferred `Unmap` uploads whose content the next batch reads
    /// and uploads.
    first_uploads: Arc<Mutex<FirstUploads>>,
    /// Stops the next queueing between the mark and the list until the test lets it go.
    #[cfg(test)]
    pub(crate) first_upload_gap: Mutex<Option<Arc<nyxia_os::test_wait::BoundedBarrier>>>,
    /// Stops `flush_all_mapped` between scanning and post-scan bucket re-evaluation in tests.
    #[cfg(test)]
    pub(crate) post_scan_gap: Mutex<Option<Arc<nyxia_os::test_wait::BoundedBarrier>>>,
    host: Weak<dyn HostGpu>,
    device_timeline: Option<Arc<DeviceTimeline>>,
    deferred_buffer_reaper: Arc<DeferredBufferReaper>,
    deferred_texture_reaper: OnceLock<Weak<DeferredTextureReaper>>,
    inline_texture_reaper: OnceLock<Weak<dyn DeferredInlineTextureReaper>>,
    shadow_arena: OnceLock<Weak<crate::cmdlist::ShadowArenaOwner>>,
    pending_budget_bytes: AtomicU64,
    batch_chunk_bytes: AtomicU64,
    dirty_page_tracker: Option<Arc<dyn DirtyPageTracker>>,
    force_full_flush: Arc<AtomicBool>,
    prepare_pool: UploadPreparePool,
    /// Its one worker flushes beside the thread that submits.
    flush_pool: UploadPreparePool,
    #[cfg(test)]
    parallel_prepare_worker_override: AtomicUsize,
    #[cfg(test)]
    use_test_frame: AtomicBool,
    #[cfg(test)]
    test_frame: AtomicU64,
    #[cfg(test)]
    last_subphase_us: Mutex<(u64, u64, u64, u64)>,
}

impl Default for UploadTracker {
    fn default() -> Self {
        Self::with_dirty_page_tracker(None)
    }
}

impl UploadTracker {
    /// Construct an [`UploadTracker`] with an optional OS dirty-page tracker factory.
    #[must_use]
    pub fn with_dirty_page_tracker(dirty_page_tracker: Option<Arc<dyn DirtyPageTracker>>) -> Self {
        Self {
            buckets: Mutex::new(UploadBuckets::default()),
            cold_budget: Mutex::new(ColdScanBudget::default()),
            wake: Arc::new(TrackerWakeState::default()),
            staging_reaper: Arc::new(XboxTextureStagingReaper::new_shared(None)),
            submission_window: AtomicU64::new(0),
            rechecks: Mutex::default(),
            recheck_order: Mutex::default(),
            watched: WatchList::default(),
            va_index: Mutex::default(),
            guest_write_dirty: AtomicBool::new(false),
            pending_guest_writes: Mutex::default(),
            dstorage_notify_ranges: AtomicU64::new(0),
            dstorage_notify_inline_hits: AtomicU64::new(0),
            dstorage_notify_placed_hits: AtomicU64::new(0),
            dstorage_notify_buffer_hits: AtomicU64::new(0),
            dstorage_notify_skipped_writable: AtomicU64::new(0),
            first_uploads: Arc::default(),
            #[cfg(test)]
            first_upload_gap: Mutex::default(),
            #[cfg(test)]
            post_scan_gap: Mutex::default(),
            resource_textures: Arc::default(),
            host: Weak::<gantry_host_api::mock::MockHost>::new(),
            device_timeline: None,
            deferred_buffer_reaper: Arc::new(DeferredBufferReaper::new_detached()),
            deferred_texture_reaper: OnceLock::new(),
            inline_texture_reaper: OnceLock::new(),
            shadow_arena: OnceLock::new(),
            pending_budget_bytes: AtomicU64::new(upload_pending_budget_bytes()),
            batch_chunk_bytes: AtomicU64::new(BATCH_STAGING_CHUNK_BYTES),
            dirty_page_tracker,
            force_full_flush: Arc::new(AtomicBool::new(upload_force_full_flush())),
            prepare_pool: UploadPreparePool::new(PARALLEL_TEXTURE_PREPARE_MAX_WORKERS),
            flush_pool: UploadPreparePool::new(2),
            #[cfg(test)]
            parallel_prepare_worker_override: AtomicUsize::new(0),
            #[cfg(test)]
            use_test_frame: AtomicBool::new(false),
            #[cfg(test)]
            test_frame: AtomicU64::new(0),
            #[cfg(test)]
            last_subphase_us: Mutex::new((0, 0, 0, 0)),
        }
    }

    /// Construct an [`UploadTracker`] bound to a device [`HostGpu`] for its shared Xbox texture
    /// staging reaper and an optional OS dirty-page tracker factory.
    #[cfg(test)]
    pub(crate) fn with_host_and_dirty_page_tracker(
        host: &Arc<dyn HostGpu>,
        dirty_page_tracker: Option<Arc<dyn DirtyPageTracker>>,
    ) -> Self {
        let timeline = Arc::new(DeviceTimeline::new());
        let buffer_reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
        Self::with_device_reapers(host, dirty_page_tracker, timeline, buffer_reaper)
    }

    /// Construct an [`UploadTracker`] wired to the owning device's [`DeviceTimeline`] and
    /// [`DeferredBufferReaper`].
    pub(crate) fn with_device_reapers(
        host: &Arc<dyn HostGpu>,
        dirty_page_tracker: Option<Arc<dyn DirtyPageTracker>>,
        device_timeline: Arc<DeviceTimeline>,
        deferred_buffer_reaper: Arc<DeferredBufferReaper>,
    ) -> Self {
        Self {
            buckets: Mutex::new(UploadBuckets::default()),
            cold_budget: Mutex::new(ColdScanBudget::default()),
            wake: Arc::new(TrackerWakeState::default()),
            staging_reaper: Arc::new(XboxTextureStagingReaper::new_shared(Some(Arc::downgrade(
                host,
            )))),
            submission_window: AtomicU64::new(0),
            rechecks: Mutex::default(),
            recheck_order: Mutex::default(),
            watched: WatchList::default(),
            va_index: Mutex::default(),
            guest_write_dirty: AtomicBool::new(false),
            pending_guest_writes: Mutex::default(),
            dstorage_notify_ranges: AtomicU64::new(0),
            dstorage_notify_inline_hits: AtomicU64::new(0),
            dstorage_notify_placed_hits: AtomicU64::new(0),
            dstorage_notify_buffer_hits: AtomicU64::new(0),
            dstorage_notify_skipped_writable: AtomicU64::new(0),
            first_uploads: Arc::default(),
            #[cfg(test)]
            first_upload_gap: Mutex::default(),
            #[cfg(test)]
            post_scan_gap: Mutex::default(),
            resource_textures: Arc::default(),
            host: Arc::downgrade(host),
            device_timeline: Some(device_timeline),
            deferred_buffer_reaper,
            deferred_texture_reaper: OnceLock::new(),
            inline_texture_reaper: OnceLock::new(),
            shadow_arena: OnceLock::new(),
            pending_budget_bytes: AtomicU64::new(upload_pending_budget_bytes()),
            batch_chunk_bytes: AtomicU64::new(BATCH_STAGING_CHUNK_BYTES),
            dirty_page_tracker,
            force_full_flush: Arc::new(AtomicBool::new(upload_force_full_flush())),
            prepare_pool: UploadPreparePool::new(PARALLEL_TEXTURE_PREPARE_MAX_WORKERS),
            flush_pool: UploadPreparePool::new(2),
            #[cfg(test)]
            parallel_prepare_worker_override: AtomicUsize::new(0),
            #[cfg(test)]
            use_test_frame: AtomicBool::new(false),
            #[cfg(test)]
            test_frame: AtomicU64::new(0),
            #[cfg(test)]
            last_subphase_us: Mutex::new((0, 0, 0, 0)),
        }
    }

    /// Link the device's [`DeferredTextureReaper`] weakly so submit boundaries reap
    /// completed textures non-blockingly.
    pub(crate) fn attach_deferred_texture_reaper(&self, reaper: &Arc<DeferredTextureReaper>) {
        let _ = self.deferred_texture_reaper.set(Arc::downgrade(reaper));
    }

    /// Link the device's inline Xbox texture reaper weakly so submit boundaries reap
    /// completed evicted inline textures non-blockingly (`#1083`).
    pub(crate) fn attach_inline_texture_reaper(
        &self,
        reaper: &Arc<dyn DeferredInlineTextureReaper>,
    ) {
        let _ = self.inline_texture_reaper.set(Arc::downgrade(reaper));
    }

    /// Link the device's [`crate::cmdlist::ShadowArenaOwner`] weakly so explicit CPU writes
    /// (`Unmap`, `GuestVaSync` / `ShadowBacking` flushes, `write_readback_bytes`) invalidate
    /// overlapping `Shadow` ranges back to `Guest` (`#1066`).
    pub(crate) fn attach_shadow_arena(&self, owner: &Arc<crate::cmdlist::ShadowArenaOwner>) {
        let _ = self.shadow_arena.set(Arc::downgrade(owner));
    }

    /// Return the owning device's weak [`crate::cmdlist::ShadowArenaOwner`] handle, if attached.
    #[inline]
    pub(crate) fn shadow_arena(&self) -> Option<Weak<crate::cmdlist::ShadowArenaOwner>> {
        self.shadow_arena.get().cloned()
    }

    /// Return `true` when this tracker is attached to a device timeline.
    #[inline]
    pub(crate) fn has_device_timeline(&self) -> bool {
        self.device_timeline.is_some()
    }

    /// Return the owning device's [`DeviceTimeline`], if bound.
    #[inline]
    pub(crate) fn device_timeline(&self) -> Option<&Arc<DeviceTimeline>> {
        self.device_timeline.as_ref()
    }

    /// Return the owning device's [`DeferredBufferReaper`] (or a detached reaper for standalone
    /// trackers).
    #[inline]
    pub(crate) fn deferred_buffer_reaper(&self) -> Arc<DeferredBufferReaper> {
        Arc::clone(&self.deferred_buffer_reaper)
    }

    #[inline]
    pub(crate) fn deferred_buffer_reaper_ref(&self) -> &DeferredBufferReaper {
        &self.deferred_buffer_reaper
    }

    /// Non-blockingly reap any retired owned buffers or textures whose timeline submission
    /// tickets have completed.
    pub(crate) fn reap_deferred(&self, host: &dyn HostGpu) {
        let _ = self.deferred_buffer_reaper.reap_completed(host);
        if let Some(reaper) = self.deferred_texture_reaper.get().and_then(Weak::upgrade) {
            let _ = reaper.reap_completed(host);
        }
        if let Some(reaper) = self.inline_texture_reaper.get().and_then(Weak::upgrade) {
            let _ = reaper.reap_completed(host);
        }
    }

    /// Give the inline texture cache the chance to evict unreferenced textures.
    pub(crate) fn evict_idle_inline_textures(self: &Arc<Self>, host: &Arc<dyn HostGpu>) {
        if let Some(reaper) = self.inline_texture_reaper.get().and_then(Weak::upgrade) {
            reaper.evict_idle(host, self);
        }
    }

    /// Return the shared device-wide Xbox texture staging reaper.
    #[inline]
    pub(crate) fn staging_reaper(&self) -> &Arc<XboxTextureStagingReaper> {
        &self.staging_reaper
    }

    /// Return per-submission walk counters from the most recent [`Self::flush_all_mapped`].
    #[must_use]
    pub fn last_walk_stats(&self) -> UploadWalkStats {
        self.buckets
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .last_walk_stats()
    }

    /// Return cumulative walk counters summed across all [`Self::flush_all_mapped`] calls.
    #[must_use]
    pub fn total_walk_stats(&self) -> UploadWalkStats {
        self.buckets
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .total_walk_stats()
    }

    /// Return current live entry counts across all persistent buckets.
    #[must_use]
    pub fn bucket_counts(&self) -> UploadBucketCounts {
        self.buckets
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .counts()
    }

    /// Return cumulative DirectStorage guest-write notification counters for this tracker.
    #[must_use]
    pub fn dstorage_notify_stats(&self) -> DStorageNotifyStats {
        DStorageNotifyStats {
            ranges: self.dstorage_notify_ranges.load(Ordering::Relaxed),
            inline_hits: self.dstorage_notify_inline_hits.load(Ordering::Relaxed),
            placed_hits: self.dstorage_notify_placed_hits.load(Ordering::Relaxed),
            buffer_hits: self.dstorage_notify_buffer_hits.load(Ordering::Relaxed),
            skipped_writable: self
                .dstorage_notify_skipped_writable
                .load(Ordering::Relaxed),
        }
    }

    #[cfg(test)]
    pub(crate) fn va_index_len(&self) -> usize {
        self.va_index
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .len()
    }

    #[cfg(test)]
    pub(crate) fn tracked_upload_count(&self) -> usize {
        self.buckets
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .placed_count()
    }

    #[cfg(test)]
    pub(crate) fn tracked_active_upload_count(&self) -> usize {
        self.buckets
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .placed_active_count()
    }

    #[cfg(test)]
    pub(crate) fn tracked_dormant_upload_count(&self) -> usize {
        self.buckets
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .dormant_count()
    }

    #[cfg(test)]
    pub(crate) fn set_pending_budget_bytes(&self, bytes: u64) {
        self.pending_budget_bytes
            .store(bytes.max(1), Ordering::Relaxed);
    }

    #[allow(dead_code)]
    #[cfg(test)]
    pub(crate) fn set_batch_chunk_bytes(&self, bytes: u64) {
        self.batch_chunk_bytes
            .store(bytes.max(1), Ordering::Relaxed);
    }

    /// Override the worker count used for parallel texture preparation in tests (`0` = auto,
    /// `1` = sequential, `N > 1` = up to `N` workers once count/byte thresholds are met).
    #[cfg(test)]
    pub(crate) fn set_parallel_prepare_worker_override(&self, workers: usize) {
        self.parallel_prepare_worker_override
            .store(workers, Ordering::Relaxed);
    }

    #[inline]
    fn current_frame(&self) -> u64 {
        #[cfg(test)]
        if self.use_test_frame.load(Ordering::Acquire) {
            return self.test_frame.load(Ordering::Acquire);
        }
        presented_frames()
    }

    #[cfg(test)]
    pub(crate) fn set_test_frame(&self, frame: u64) {
        self.test_frame.store(frame, Ordering::Release);
        self.use_test_frame.store(true, Ordering::Release);
    }

    #[cfg(test)]
    pub(crate) fn advance_test_frame(&self) -> u64 {
        if !self.use_test_frame.load(Ordering::Acquire) {
            self.test_frame.store(0, Ordering::Release);
            self.use_test_frame.store(true, Ordering::Release);
        }
        self.test_frame.fetch_add(1, Ordering::AcqRel) + 1
    }

    #[inline]
    fn available_prepare_parallelism(&self) -> usize {
        #[cfg(test)]
        {
            let override_workers = self
                .parallel_prepare_worker_override
                .load(Ordering::Relaxed);
            if override_workers > 0 {
                return override_workers;
            }
        }
        std::thread::available_parallelism().map_or(1, |n| n.get())
    }

    #[cfg(test)]
    pub(crate) fn last_subphase_us(&self) -> (u64, u64, u64, u64) {
        *self
            .last_subphase_us
            .lock()
            .unwrap_or_else(|p| p.into_inner())
    }

    #[cfg(test)]
    pub(crate) fn prepare_pool_worker_count(&self) -> usize {
        self.prepare_pool.spawned_workers()
    }

    #[cfg(test)]
    pub(crate) fn tracked_inline_count(&self) -> usize {
        self.buckets
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .inline_count()
    }

    #[cfg(test)]
    pub(crate) fn inline_host_override_count(&self) -> usize {
        self.buckets
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .inline_host_override_count()
    }

    pub(crate) fn dirty_page_tracker(&self) -> Option<Arc<dyn DirtyPageTracker>> {
        self.dirty_page_tracker.clone()
    }

    pub(crate) fn force_full_flush_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.force_full_flush)
    }

    /// Override the full-range flush kill-switch for this tracker (used in tests and benchmarks).
    pub fn set_force_full_flush(&self, force: bool) {
        self.force_full_flush.store(force, Ordering::Relaxed);
    }

    /// Record that DirectStorage committed `byte_len` bytes into guest virtual memory starting
    /// at `guest_va`.
    ///
    /// Safe to call from DirectStorage worker threads: only acquires the leaf
    /// `pending_guest_writes` mutex and never locks `buckets`, `va_index`, or `ShadowArenaOwner`.
    pub fn notify_guest_write(&self, guest_va: u64, byte_len: usize) {
        if guest_va == 0 || byte_len == 0 || guest_va.checked_add(byte_len as u64).is_none() {
            return;
        }
        const COALESCE_CAP: usize = 1024;
        {
            let mut pending = self
                .pending_guest_writes
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            pending.push((guest_va, byte_len));
            if pending.len() >= COALESCE_CAP {
                coalesce_write_ranges(&mut pending);
            }
        }
        self.guest_write_dirty.store(true, Ordering::Release);
    }

    /// Drain queued DirectStorage write completions, invalidate overlapping `ShadowArena` ranges,
    /// reset cold streaks on overlapping `GuestVaSync` buffers, and prioritize overlapping
    /// textures for immediate re-verification on this submission.
    fn drain_guest_write_notifications(
        &self,
        tracker_host: Option<&Arc<dyn HostGpu>>,
    ) -> (
        Vec<Arc<ResourceInner>>,
        Vec<Arc<XboxTextureGuestBacking>>,
        HashSet<*const XboxTextureGuestBacking>,
    ) {
        if !self.guest_write_dirty.load(Ordering::Acquire) {
            return (Vec::new(), Vec::new(), HashSet::new());
        }
        let mut ranges = {
            let mut pending = self
                .pending_guest_writes
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            self.guest_write_dirty.store(false, Ordering::Release);
            std::mem::take(&mut *pending)
        };
        coalesce_write_ranges(&mut ranges);
        if ranges.is_empty() {
            return (Vec::new(), Vec::new(), HashSet::new());
        }
        if let Some(sa) = self.shadow_arena.get().and_then(Weak::upgrade) {
            for &(va, len) in &ranges {
                let _ = sa.invalidate_cpu_va_range(va, len as u64);
            }
        }
        let overlapping = self
            .va_index
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .collect_overlapping_all(&ranges);
        self.dstorage_notify_ranges
            .fetch_add(ranges.len() as u64, Ordering::Relaxed);
        self.dstorage_notify_inline_hits
            .fetch_add(overlapping.inline_textures.len() as u64, Ordering::Relaxed);
        self.dstorage_notify_placed_hits
            .fetch_add(overlapping.placed_textures.len() as u64, Ordering::Relaxed);
        self.dstorage_notify_buffer_hits
            .fetch_add(overlapping.buffers.len() as u64, Ordering::Relaxed);
        for buf in overlapping.buffers {
            if let Some(sync) = buf.guest_va_sync.as_ref() {
                sync.record_dirty_upload();
                buf.notify_tracker_reclassify();
            }
        }
        let mut priority_placed = Vec::new();
        let mut priority_inline_no_host = Vec::new();
        let mut prioritized_ptrs = HashSet::new();
        for backing in overlapping.inline_textures {
            if backing.is_destroyed() {
                continue;
            }
            if backing.gpu_writable() {
                self.dstorage_notify_skipped_writable
                    .fetch_add(1, Ordering::Relaxed);
                continue;
            }
            backing.mark_dstorage_dirty();
            backing.notify_tracker_reclassify();
            if backing.is_referred() {
                if tracker_host.is_some() {
                    if backing.first_upload_running() {
                        // `dstorage_dirty` is already set with Release; queue a retry without
                        // clobbering `FIRST_UPLOAD_RUNNING` or pushing a duplicate first upload.
                        self.retry_at_next_submit(&backing);
                    } else if !backing.first_upload_queued() {
                        let _ = self.list_upload(Self::late_upload(&backing));
                    }
                } else {
                    priority_inline_no_host.push(Arc::clone(&backing));
                }
                backing.note_send();
                prioritized_ptrs.insert(Arc::as_ptr(&backing));
            }
        }
        for res in overlapping.placed_textures {
            if let Some(backing) = res.xbox_texture_backing.as_ref() {
                if backing.is_destroyed() {
                    continue;
                }
                if !res.is_non_writable_xbox_texture()
                    && backing.map_count.load(Ordering::Acquire) == 0
                {
                    self.dstorage_notify_skipped_writable
                        .fetch_add(1, Ordering::Relaxed);
                    continue;
                }
                backing.mark_dstorage_dirty();
                backing.notify_tracker_reclassify();
                if backing.is_referred() {
                    backing.note_send();
                    prioritized_ptrs.insert(Arc::as_ptr(backing));
                    priority_placed.push(res);
                }
            }
        }
        (priority_placed, priority_inline_no_host, prioritized_ptrs)
    }

    /// Register a non-imported Upload resource or an Xbox UMA placed texture with guest backing
    /// directly into its initial persistent bucket.
    ///
    /// Coherent host-imported Upload buffers are never registered and never visited per submit;
    /// unmapped shadow Upload buffers and static non-pending placed textures enter the dormant
    /// bucket until woken by an event (`Map`, new pending content, or destroy).
    pub fn register(&self, res: &Arc<ResourceInner>) {
        if let Some(backing) = res.xbox_texture_backing.as_ref() {
            if !res.is_non_writable_xbox_texture() {
                backing.mark_gpu_writable();
            }
            if self.host.upgrade().is_some() {
                backing.attach_unmap_sink(UnmapUploadSink {
                    first_uploads: Arc::downgrade(&self.first_uploads),
                    owner: Arc::downgrade(res),
                });
            }
            self.watch(backing);
        }
        if let Some(sync) = res.guest_va_sync.as_ref()
            && res.memory_class == MemoryClass::Upload
            && !res.is_imported()
        {
            self.va_index
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .insert_buffer(res, sync.addr, sync.size);
        } else if let Some(backing) = res.xbox_texture_backing.as_ref()
            && !backing.is_destroyed()
            && (res.is_non_writable_xbox_texture() || backing.map_count.load(Ordering::Acquire) > 0)
        {
            self.va_index
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .insert_placed_texture(res);
        }
        let Some(initial_bucket) = classify_placed(res) else {
            return;
        };
        if res
            .tracker_binding()
            .is_some_and(|binding| binding.belongs_to(&self.wake))
        {
            return;
        }
        let mut deferred_drops = Vec::new();
        let handle = {
            let mut buckets = self.buckets.lock().unwrap_or_else(|p| p.into_inner());
            if self.wake.is_dirty() {
                let tracker_host = self.host.upgrade();
                let _ =
                    buckets.drain_events(&self.wake, tracker_host.as_ref(), &mut deferred_drops);
                if let Some(h) = tracker_host {
                    deferred_drops.push(DeferredDrop::Host(h));
                }
            }
            buckets.insert_placed(res, initial_bucket)
        };
        drop(deferred_drops);
        let binding = Arc::new(TrackerBinding::new(Arc::clone(&self.wake), handle));
        res.attach_tracker_binding(&binding);
        if let Some(backing) = res.xbox_texture_backing.as_ref() {
            backing.attach_tracker_binding(&binding);
        }
        if classify_placed(res) != Some(initial_bucket) {
            binding.notify_reclassify();
        }
    }

    /// Register a non-UAV inline Xbox UMA texture backing directly into its initial persistent
    /// bucket without extending the lifetime of either the backing or the host.
    ///
    /// Drops the per-entry `Weak<dyn HostGpu>` whenever `host` matches `UploadTracker::host`
    /// (all device-owned trackers), retaining a per-slot override only when the tracker has no
    /// bound host (e.g. standalone `UploadTracker::default()` in unit tests) or a caller
    /// registers an inline texture on a different `HostGpu`.
    pub(crate) fn register_inline_xbox_texture(
        &self,
        host: &Arc<dyn HostGpu>,
        backing: &Arc<XboxTextureGuestBacking>,
    ) {
        self.watch(backing);
        if !backing.is_destroyed() && !backing.gpu_writable() {
            self.va_index
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .insert_inline_texture(backing);
        }
        let Some(initial_bucket) = classify_inline(backing) else {
            return;
        };
        if backing
            .tracker_binding()
            .is_some_and(|binding| binding.belongs_to(&self.wake))
        {
            return;
        }
        let tracker_host = self.host.upgrade();
        let same_host = tracker_host
            .as_ref()
            .is_some_and(|tracker_host| Arc::ptr_eq(tracker_host, host));
        let host_override = (!same_host).then(|| Arc::downgrade(host));
        let mut deferred_drops = Vec::new();
        let handle = {
            let mut buckets = self.buckets.lock().unwrap_or_else(|p| p.into_inner());
            if self.wake.is_dirty() {
                let _ =
                    buckets.drain_events(&self.wake, tracker_host.as_ref(), &mut deferred_drops);
            }
            buckets.insert_inline(backing, host_override, initial_bucket)
        };
        drop(deferred_drops);
        drop(tracker_host);
        let binding = Arc::new(TrackerBinding::new(Arc::clone(&self.wake), handle));
        backing.attach_tracker_binding(&binding);
        if classify_inline(backing) != Some(initial_bucket) {
            binding.notify_reclassify();
        }
    }

    /// Put a new inline texture on the first-upload list. Its content is read and uploaded with
    /// the other new textures, before the next submission of the title or when the list is full,
    /// and it then joins the per-submission scan if it can still change.
    pub(crate) fn queue_first_upload(
        &self,
        host: &Arc<dyn HostGpu>,
        backing: &Arc<XboxTextureGuestBacking>,
        non_writable: bool,
        linear: bool,
    ) {
        backing.note_creation_readability();
        if !non_writable {
            backing.mark_gpu_writable();
        }
        if linear {
            let (width, height) = backing.trace_dims();
            crate::trace::note_linear_inline_texture(backing.guest_dxgi_format, width, height);
        }
        let full = self.list_upload(FirstUpload {
            backing: Arc::clone(backing),
            kind: FirstUploadKind::Inline {
                non_writable,
                linear,
            },
        });
        if full {
            self.flush_first_uploads(host);
        }
    }

    /// Put a new placed Xbox UMA texture on the first-upload list. Unlike
    /// [`Self::queue_first_upload`], the texture is already registered on `UploadTracker` via its
    /// owning `ResourceInner`, so flushing prepares and submits it in the shared upload batch
    /// without double-registering it as an inline texture or inserting it into the inline
    /// `va_index` slots.
    pub(crate) fn queue_placed_first_upload(
        &self,
        host: &Arc<dyn HostGpu>,
        backing: &Arc<XboxTextureGuestBacking>,
        track_pending: bool,
    ) {
        backing.note_creation_readability();
        if !track_pending {
            backing.mark_gpu_writable();
        }
        let full = self.list_upload(FirstUpload {
            backing: Arc::clone(backing),
            kind: FirstUploadKind::Placed { track_pending },
        });
        if full {
            self.flush_first_uploads(host);
        }
    }

    /// Put `upload` on the list. `true` when the list is full and should be flushed.
    fn list_upload(&self, upload: FirstUpload) -> bool {
        // Marked and listed under one lock: a thread that sees the mark and then takes the list
        // finds the texture on it, or waits for whoever took it.
        let mut list = self.first_uploads.lock().unwrap_or_else(|p| p.into_inner());
        upload.backing.mark_first_upload_queued();
        #[cfg(test)]
        self.pause_between_mark_and_list();
        list.bytes = list
            .bytes
            .saturating_add(upload.backing.estimated_prepare_bytes());
        list.entries.push(upload);
        list.entries.len() >= FIRST_UPLOAD_BATCH_TEXTURES || list.bytes >= BATCH_STAGING_CHUNK_BYTES
    }

    /// Have `backing` compared again in turn from now on, if it is one that waits for levels.
    fn watch(&self, backing: &Arc<XboxTextureGuestBacking>) {
        backing.start_watch(&self.watched);
    }

    /// Move every watched texture to the long queue, as if its last send were long ago.
    #[cfg(test)]
    pub(crate) fn expire_turns(&self) {
        self.watched.expire_all();
    }

    /// How many textures wait in the short queue and in the long one.
    #[cfg(test)]
    pub(crate) fn turn_queues(&self) -> (usize, usize) {
        self.watched.lengths()
    }

    #[inline]
    fn current_watch_now(&self) -> Instant {
        let now = Instant::now();
        #[cfg(test)]
        if self.use_test_frame.load(Ordering::Acquire) {
            let frame = self.test_frame.load(Ordering::Acquire);
            return now + std::time::Duration::from_millis(frame.saturating_mul(16));
        }
        now
    }

    /// List the watched textures whose turn finds something new.
    fn take_turns(&self) {
        let _cost = crate::frame_cost::scope(crate::frame_cost::Category::TexturePinScan);
        let mut changed = Vec::new();
        self.watched
            .pass(self.current_watch_now(), self.current_frame(), |weak| {
                let backing = weak.upgrade()?;
                if backing.first_upload_queued() || backing.first_upload_running() {
                    return Some((0, false));
                }
                let (bytes, found) = backing.compare_with_sent()?;
                if found {
                    changed.push(backing);
                }
                Some((bytes, found))
            });
        for backing in changed {
            XboxTextureGuestBacking::count_turn_send();
            // The caller flushes the list next.
            let _ = self.list_upload(Self::late_upload(&backing));
        }
    }

    fn late_upload(backing: &Arc<XboxTextureGuestBacking>) -> FirstUpload {
        FirstUpload {
            backing: Arc::clone(backing),
            kind: FirstUploadKind::Late,
        }
    }

    #[cfg(test)]
    fn pause_between_mark_and_list(&self) {
        let gap = self
            .first_upload_gap
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        if let Some(gap) = gap
            && gap
                .wait_timeout(nyxia_os::test_wait::DEFAULT_TIMEOUT)
                .is_ok()
        {
            let _ = gap.wait_timeout(nyxia_os::test_wait::DEFAULT_TIMEOUT);
        }
    }

    /// Read, detile and submit everything on the first-upload list. Returns once it is all on the
    /// host queue, including what another thread took off the list just before. A texture that a
    /// shortage of memory or time kept back is listed again at the next submission, unless the GPU
    /// can write it: see [`XboxTextureGuestBacking::give_up_first_upload`]. Any other failed
    /// upload is dropped, as a failed one at a descriptor is.
    pub(crate) fn flush_first_uploads(&self, host: &Arc<dyn HostGpu>) {
        // A lost device is seen again by the submission that follows.
        let _ = self.send_first_uploads(host);
    }

    /// [`Self::flush_first_uploads`] for a submission: whether the device was lost, and the
    /// textures that failed, which this submission is not to try again.
    pub(super) fn send_first_uploads(
        &self,
        host: &Arc<dyn HostGpu>,
    ) -> (Option<GpuError>, KeptBack) {
        let _order = self.staging_reaper.first_upload_order();
        let mut list =
            std::mem::take(&mut *self.first_uploads.lock().unwrap_or_else(|p| p.into_inner()));
        // A texture can be listed twice, by two references or by a reference that found it in the
        // cache before it was queued. It is read once.
        let mut listed: HashSet<_> = list
            .entries
            .iter()
            .filter(|entry| !entry.is_late())
            .map(|entry| Arc::as_ptr(&entry.backing))
            .collect();
        list.entries
            .retain(|entry| !entry.is_late() || listed.insert(Arc::as_ptr(&entry.backing)));
        if list.entries.is_empty() {
            return (None, KeptBack::new());
        }
        let workers = parallel_texture_prepare_workers(
            list.entries.len(),
            list.bytes,
            std::thread::available_parallelism().map_or(1, |n| n.get()),
        );
        let jobs: Vec<_> = list
            .entries
            .iter_mut()
            .map(|entry| {
                let job = match &mut entry.kind {
                    FirstUploadKind::Inline { non_writable, .. } => FirstUploadJob::First {
                        track_pending: *non_writable,
                    },
                    FirstUploadKind::Placed { track_pending } => FirstUploadJob::First {
                        track_pending: *track_pending,
                    },
                    FirstUploadKind::Unmap { targets, owner, .. } => FirstUploadJob::Unmap {
                        targets: std::mem::take(targets),
                        owner: owner.clone(),
                    },
                    FirstUploadKind::Late => FirstUploadJob::Late,
                };
                (Arc::clone(&entry.backing), Arc::clone(host), job)
            })
            .collect();
        let prepared = self.prepare_pool.execute_batch(
            jobs,
            workers,
            crate::frame_cost::Category::TexturePrepare,
            |(backing, host, job)| match job {
                FirstUploadJob::First { track_pending } => {
                    backing.prepare_first_upload(host, *track_pending)
                }
                FirstUploadJob::Unmap { targets, owner } => {
                    let Some(owner_res) = owner.upgrade() else {
                        return Ok(None);
                    };
                    backing.prepare_unmap_upload(host, targets, Some(owner_res))
                }
                FirstUploadJob::Late => backing.prepare_late_upload(host),
            },
            |_| Err(GpuError::InvalidArgument("upload prepare job panicked")),
        );
        // A chunk fails as a whole only for a lost device; counted once, on the first texture.
        let first = Arc::clone(&list.entries[0].backing);
        let mut lost = None;
        let mut count_chunk = |chunk: GpuResult<(u64, u64, u64)>| {
            if let Err(error) = chunk {
                first.count_upload_failure(&error);
                lost = Some(error);
            }
        };
        let mut batch = TextureUploadBatch::new(self.batch_chunk_bytes.load(Ordering::Relaxed));
        let mut kept_back = KeptBack::new();
        let mut keep_back = |backing: Arc<XboxTextureGuestBacking>| {
            kept_back.insert(Arc::as_ptr(&backing), backing);
        };
        for (entry, upload) in list.entries.iter().zip(prepared) {
            match upload {
                Ok(Some(upload)) => batch.push(upload, &mut count_chunk),
                Ok(None) => {}
                Err(error) => {
                    entry.backing.count_upload_failure(&error);
                    keep_back(Arc::clone(&entry.backing));
                }
            }
        }
        batch.flush(&mut count_chunk);
        batch.take_failed().into_iter().for_each(keep_back);
        let refused = batch.take_refused();
        // Before the marks below come off: this reads guest memory as a first upload does.
        for backing in refused.iter().filter(|backing| backing.gpu_writable()) {
            backing.give_up_first_upload(host);
        }
        for entry in list.entries {
            let backing = &entry.backing;
            backing.first_upload_done();
            if !backing.is_destroyed() && !backing.ever_mapped.load(Ordering::Acquire) {
                self.watch(backing);
            }
            match entry.kind {
                FirstUploadKind::Inline {
                    non_writable,
                    linear,
                } => {
                    if !backing.is_destroyed() && !backing.gpu_writable() {
                        self.va_index
                            .lock()
                            .unwrap_or_else(|p| p.into_inner())
                            .insert_inline_texture(backing);
                    }
                    if non_writable
                        && !backing.is_destroyed()
                        && (linear
                            || (backing.layout.is_tiled() && backing.has_pending_unpopulated()))
                    {
                        self.register_inline_xbox_texture(host, backing);
                    }
                }
                FirstUploadKind::Placed { .. } => {
                    // Already registered on `UploadTracker` and `va_index` via `ResourceInner`.
                    // `prepare_first_upload` notifies reclassification if pending subresources
                    // were discovered.
                }
                FirstUploadKind::Unmap { also_late, .. } => {
                    // Already registered on `UploadTracker` and `va_index` via `ResourceInner`.
                    // `owner_resource` in `PreparedTextureUpload` syncs `current_texture_state()`
                    // after commit. If a `Late` entry was merged into this subset `Unmap`, recheck
                    // on the next submission so no non-targeted dirty subresource is missed.
                    if also_late && !backing.is_destroyed() && !backing.gpu_writable() {
                        self.retry_at_next_submit(backing);
                    }
                }
                FirstUploadKind::Late => {
                    if backing.may_wait() && backing.has_pending_unpopulated() {
                        self.register_inline_xbox_texture(host, backing);
                    }
                }
            }
        }
        // Only now: the lines above took each off the list's books.
        for backing in refused.iter().filter(|backing| !backing.gpu_writable()) {
            self.retry_at_next_submit(backing);
        }
        (lost, kept_back)
    }

    /// Have the next submission list `backing` again. Not this list: it can be full already, and
    /// every texture queued after that would try the refused one again.
    fn retry_at_next_submit(&self, backing: &Arc<XboxTextureGuestBacking>) {
        if backing.queue_retry() {
            self.rechecks
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(Arc::downgrade(backing));
        }
    }

    /// A descriptor refers to `backing` again. What the title wrote since goes on the
    /// first-upload list, so that it shares a submission with the other textures on it; the list
    /// is sent before the title's next submission on any queue, and reads guest memory then. A
    /// texture is compared once per submission window (unless DirectStorage just marked it dirty);
    /// a further reference in the same window is compared once more at the next submission, so that
    /// a write between the two is still seen by it. Returns the guest bytes of a texture listed now.
    pub(crate) fn upload_on_reference(
        &self,
        host: &Arc<dyn HostGpu>,
        backing: &Arc<XboxTextureGuestBacking>,
    ) -> u64 {
        if backing.first_upload_queued() {
            return 0;
        }
        if backing.first_upload_running() {
            // Another thread is submitting it; what comes after must follow that submission.
            drop(self.staging_reaper.first_upload_order());
        }
        // A DirectStorage write since the previous reference must not be deferred to a recheck.
        if !backing.is_dstorage_dirty() {
            let _order = self.recheck_order.lock().unwrap_or_else(|p| p.into_inner());
            if !backing.first_reference_in(self.submission_window.load(Ordering::Acquire)) {
                if backing.queue_recheck() {
                    self.rechecks
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .push(Arc::downgrade(backing));
                }
                return 0;
            }
        }
        // An unchanged texture is not listed: it would take up room, and there is nothing to send.
        let awaits_content = backing.awaits_content();
        if !awaits_content && !backing.has_changes_to_upload() {
            return 0;
        }
        let bytes = if awaits_content {
            0
        } else {
            backing.estimated_prepare_bytes()
        };
        if self.list_upload(Self::late_upload(backing)) {
            self.flush_first_uploads(host);
        }
        bytes
    }

    #[cfg(test)]
    fn pause_before_post_scan(&self) {
        let gap = self
            .post_scan_gap
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        if let Some(gap) = gap
            && gap
                .wait_timeout(nyxia_os::test_wait::DEFAULT_TIMEOUT)
                .is_ok()
        {
            let _ = gap.wait_timeout(nyxia_os::test_wait::DEFAULT_TIMEOUT);
        }
    }

    /// List the textures that [`Self::upload_on_reference`] put off, to be compared with the rest
    /// of the list.
    fn run_rechecks(&self) {
        let _order = self.recheck_order.lock().unwrap_or_else(|p| p.into_inner());
        self.submission_window.fetch_add(1, Ordering::AcqRel);
        let queued = std::mem::take(&mut *self.rechecks.lock().unwrap_or_else(|p| p.into_inner()));
        let mut deferred_running = Vec::new();
        for backing in queued.iter().filter_map(Weak::upgrade) {
            if backing.first_upload_running() {
                // Keep `recheck_queued` armed and revisit on the next submission once the active
                // upload finishes, avoiding duplicate entries while `FIRST_UPLOAD_RUNNING` is set.
                deferred_running.push(Arc::downgrade(&backing));
                continue;
            }
            backing.recheck_taken();
            if !backing.first_upload_queued() {
                // The caller flushes the list next.
                let _ = self.list_upload(Self::late_upload(&backing));
            }
        }
        if !deferred_running.is_empty() {
            self.rechecks
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .extend(deferred_running);
        }
    }

    /// Remove any tracked inline Xbox UMA texture entry referencing `backing` (e.g. on LRU
    /// eviction) in O(1) via its slot binding. Never invokes `HostGpu` methods and never drops
    /// strong references under the buckets lock.
    pub(crate) fn unregister_inline_xbox_texture(
        &self,
        backing: &Arc<XboxTextureGuestBacking>,
    ) -> usize {
        self.va_index
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove_inline_texture(backing);
        let mut deferred_drops = Vec::new();
        let removed = {
            let mut buckets = self.buckets.lock().unwrap_or_else(|p| p.into_inner());
            buckets.unregister_inline(&self.wake, backing, &mut deferred_drops)
        };
        drop(deferred_drops);
        removed
    }

    /// [`Self::unregister_inline_xbox_texture`] for many at once in O(backings).
    pub(crate) fn unregister_inline_xbox_textures(
        &self,
        backings: &[&Arc<XboxTextureGuestBacking>],
    ) {
        if !backings.is_empty() {
            let mut idx = self.va_index.lock().unwrap_or_else(|p| p.into_inner());
            for backing in backings {
                idx.remove_inline_texture(backing);
            }
        }
        let mut deferred_drops = Vec::new();
        {
            let mut buckets = self.buckets.lock().unwrap_or_else(|p| p.into_inner());
            buckets.unregister_inline_batch(&self.wake, backings, &mut deferred_drops);
        }
        drop(deferred_drops);
    }

    /// Flush all currently-mapped Upload resources and live linear Xbox UMA textures to `HostGpu`.
    ///
    /// `Err` is for a buffer that could not be written and for a lost device. A texture that
    /// cannot be uploaded is counted and left as it was, and fails nothing else.
    ///
    /// Snapshots only hot entries and the bounded cold/pending scan budgets before dropping the
    /// buckets mutex so host calls never run under a lock, work per submission depends only on
    /// hot entries and scan budgets (not total live textures), and a flush `Err` never discards
    /// remaining live entries.
    pub fn flush_all_mapped(&self) -> GpuResult<()> {
        self.flush_all_mapped_with_skipped_clean().0
    }

    /// [`Self::flush_all_mapped`] on another thread while this one runs `here`. Returns when both
    /// are done.
    pub(crate) fn flush_all_mapped_beside<T>(
        self: &Arc<Self>,
        here: impl FnOnce() -> T,
    ) -> (GpuResult<()>, T) {
        let tracker = Arc::clone(self);
        let flush = move || {
            let _cost = crate::frame_cost::scope(crate::frame_cost::Category::Upload);
            tracker.flush_all_mapped()
        };
        self.flush_pool
            .beside(crate::frame_cost::Category::Upload, flush, here)
    }

    #[cfg(test)]
    pub(crate) fn flush_all_mapped_skipped_clean(&self) -> GpuResult<u64> {
        let (res, skipped_clean) = self.flush_all_mapped_with_skipped_clean();
        res.map(|()| skipped_clean)
    }

    fn flush_all_mapped_with_skipped_clean(&self) -> (GpuResult<()>, u64) {
        let started = Instant::now();
        let tracker_host = self.host.upgrade();
        // Reap completed staging buffers from prior one-shot static uploads even when no new
        // textures upload during this submission.
        self.staging_reaper.reap_completed();
        // Drain any DirectStorage guest-write notifications before rechecks/turns/bucket scans so
        // overlapping textures re-verify immediately and overlapping cold buffers promote to hot.
        let (priority_placed, priority_inline_no_host, prioritized_ptrs) =
            self.drain_guest_write_notifications(tracker_host.as_ref());
        // First the comparisons put off, which may add to the list.
        self.run_rechecks();
        let mut failed = KeptBack::new();
        if let Some(host) = tracker_host.as_ref() {
            // Only with a host to flush the list they add to.
            self.take_turns();
            let (lost, kept_back) = self.send_first_uploads(host);
            if let Some(error) = lost {
                return (Err(error), 0);
            }
            failed = kept_back;
        }

        let force_full = self.force_full_flush.load(Ordering::Relaxed);
        let current_frame = self.current_frame();
        let pending_budget = self.pending_budget_bytes.load(Ordering::Relaxed);
        let mut remaining_pending_budget = pending_budget;
        let mut oversized_admitted = false;

        let mut walk_stats = UploadWalkStats::default();
        let mut hot_buffers: Vec<(SlotHandle, Arc<ResourceInner>)> = Vec::new();
        let mut cold_buffers: Vec<(SlotHandle, Arc<ResourceInner>)> = Vec::new();
        let mut texture_candidates: Vec<DeferredXboxEntry> =
            Vec::with_capacity(priority_placed.len() + priority_inline_no_host.len());
        for res in priority_placed {
            texture_candidates.push(DeferredXboxEntry::Placed(res));
        }
        let mut texture_handles: Vec<SlotHandle> = Vec::new();
        let mut deferred_drops: Vec<DeferredDrop> = Vec::new();
        let has_priority_inline_no_host = !priority_inline_no_host.is_empty();
        let mut priority_len = texture_candidates.len();

        let nothing_scanned = {
            let mut buckets = self.buckets.lock().unwrap_or_else(|p| p.into_inner());
            let (events_drained, events_pruned) =
                buckets.drain_events(&self.wake, tracker_host.as_ref(), &mut deferred_drops);
            walk_stats.events_drained = events_drained;
            walk_stats.dead_pruned = walk_stats.dead_pruned.saturating_add(events_pruned);
            if has_priority_inline_no_host {
                for backing in priority_inline_no_host {
                    if let Some(host) = buckets.inline_host_for(&backing) {
                        texture_candidates.push(DeferredXboxEntry::Inline(backing, host));
                    } else {
                        deferred_drops.push(DeferredDrop::Backing(backing));
                    }
                }
                priority_len = texture_candidates.len();
            }

            walk_stats.hot_buffers_visited = buckets.collect_all_buffers(
                Bucket::HotBuffers,
                &mut hot_buffers,
                &mut walk_stats.dead_pruned,
            );
            let mut cold_budget = (!force_full).then(|| {
                let mut guard = self.cold_budget.lock().unwrap_or_else(|p| p.into_inner());
                guard.sync_frame(current_frame, started, pending_budget);
                guard
            });
            if force_full {
                walk_stats.cold_buffers_visited = buckets.collect_all_buffers(
                    Bucket::ColdBuffers,
                    &mut hot_buffers,
                    &mut walk_stats.dead_pruned,
                );
            } else {
                let cb = cold_budget.as_mut().expect("non-force_full budget");
                walk_stats.cold_buffers_visited = buckets.collect_cold_buffers(
                    Bucket::ColdBuffers,
                    cb.cold_buffers_remaining,
                    &mut cold_buffers,
                    &mut walk_stats.dead_pruned,
                );
                cb.cold_buffers_remaining = cb
                    .cold_buffers_remaining
                    .saturating_sub(walk_stats.cold_buffers_visited);
            }

            walk_stats.hot_textures_visited = buckets.collect_all_textures(
                Bucket::HotTextures,
                tracker_host.as_ref(),
                &mut texture_candidates,
                &mut texture_handles,
                &mut deferred_drops,
                &mut walk_stats.dead_pruned,
            );
            if force_full {
                walk_stats.pending_hot_visited = buckets.collect_all_textures(
                    Bucket::PendingHot,
                    tracker_host.as_ref(),
                    &mut texture_candidates,
                    &mut texture_handles,
                    &mut deferred_drops,
                    &mut walk_stats.dead_pruned,
                );
                walk_stats.pending_cold_visited = buckets.collect_all_textures(
                    Bucket::PendingCold,
                    tracker_host.as_ref(),
                    &mut texture_candidates,
                    &mut texture_handles,
                    &mut deferred_drops,
                    &mut walk_stats.dead_pruned,
                );
                walk_stats.cold_textures_visited = buckets.collect_all_textures(
                    Bucket::ColdTextures,
                    tracker_host.as_ref(),
                    &mut texture_candidates,
                    &mut texture_handles,
                    &mut deferred_drops,
                    &mut walk_stats.dead_pruned,
                );
            } else {
                walk_stats.pending_hot_visited = buckets.collect_pending_textures(
                    Bucket::PendingHot,
                    MAX_PENDING_TILED_SCANS_PER_SUBMIT,
                    pending_budget,
                    &mut remaining_pending_budget,
                    &mut oversized_admitted,
                    tracker_host.as_ref(),
                    &mut texture_candidates,
                    &mut texture_handles,
                    &mut deferred_drops,
                    &mut walk_stats.dead_pruned,
                );
                let cb = cold_budget.as_mut().expect("non-force_full budget");
                let mut cold_pending_bytes =
                    remaining_pending_budget.min(cb.pending_cold_bytes_remaining);
                let cold_bytes_before = cold_pending_bytes;
                let mut cold_oversized = oversized_admitted || cb.pending_cold_oversized_admitted;
                walk_stats.pending_cold_visited = buckets.collect_pending_textures(
                    Bucket::PendingCold,
                    cb.pending_cold_count_remaining,
                    pending_budget,
                    &mut cold_pending_bytes,
                    &mut cold_oversized,
                    tracker_host.as_ref(),
                    &mut texture_candidates,
                    &mut texture_handles,
                    &mut deferred_drops,
                    &mut walk_stats.dead_pruned,
                );
                let cold_spent = cold_bytes_before.saturating_sub(cold_pending_bytes);
                cb.pending_cold_count_remaining = cb
                    .pending_cold_count_remaining
                    .saturating_sub(walk_stats.pending_cold_visited);
                cb.pending_cold_bytes_remaining =
                    cb.pending_cold_bytes_remaining.saturating_sub(cold_spent);
                cb.pending_cold_oversized_admitted |= cold_oversized && !oversized_admitted;

                walk_stats.cold_textures_visited = buckets.collect_cold_textures(
                    Bucket::ColdTextures,
                    cb.cold_textures_remaining,
                    tracker_host.as_ref(),
                    &mut texture_candidates,
                    &mut texture_handles,
                    &mut deferred_drops,
                    &mut walk_stats.dead_pruned,
                );
                cb.cold_textures_remaining = cb
                    .cold_textures_remaining
                    .saturating_sub(walk_stats.cold_textures_visited);
            }
            drop(cold_budget);
            let empty = hot_buffers.is_empty()
                && cold_buffers.is_empty()
                && texture_handles.is_empty()
                && texture_candidates.is_empty();
            if empty {
                buckets.record_walk_stats(walk_stats);
            }
            empty
        };
        drop(deferred_drops);
        if nothing_scanned {
            if walk_stats.dead_pruned > 0 {
                self.va_index
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .prune_dead_and_recompute_max_len();
            }
            return (Ok(()), 0);
        }

        #[derive(Default)]
        struct FlushAccum {
            buffers: u64,
            shadow_bytes: u64,
            guest_va_sync_bytes: u64,
            skipped_clean: u64,
            largest_single_buffer_bytes: u64,
            first_err: Option<GpuError>,
        }
        impl FlushAccum {
            fn record_outcome(&mut self, res: GpuResult<UploadFlushOutcome>) {
                match res {
                    Ok(outcome) => {
                        self.buffers = self.buffers.saturating_add(outcome.buffers);
                        self.shadow_bytes = self.shadow_bytes.saturating_add(outcome.shadow_bytes);
                        self.guest_va_sync_bytes = self
                            .guest_va_sync_bytes
                            .saturating_add(outcome.guest_va_sync_bytes);
                        self.skipped_clean =
                            self.skipped_clean.saturating_add(outcome.skipped_clean);
                        self.largest_single_buffer_bytes = self
                            .largest_single_buffer_bytes
                            .max(outcome.largest_single_buffer_bytes());
                    }
                    Err(err) => {
                        if self.first_err.is_none() {
                            self.first_err = Some(err);
                        }
                    }
                }
            }
            fn record_chunk(&mut self, res: GpuResult<(u64, u64, u64)>) {
                match res {
                    Ok((count, total_bytes, largest)) => {
                        self.buffers = self.buffers.saturating_add(count);
                        self.guest_va_sync_bytes =
                            self.guest_va_sync_bytes.saturating_add(total_bytes);
                        self.largest_single_buffer_bytes =
                            self.largest_single_buffer_bytes.max(largest);
                    }
                    Err(err) => {
                        if self.first_err.is_none() {
                            self.first_err = Some(err);
                        }
                    }
                }
            }
        }
        let mut accum = FlushAccum::default();
        let mut clean_scan_us = 0u64;
        let mut texture_prepare_us = 0u64;
        let mut texture_staging_submit_us = 0u64;
        let mut buffer_sync_us = 0u64;

        let apply_prepared_batch = |buffers: &[(SlotHandle, Arc<ResourceInner>)],
                                    prepared: Vec<super::PreparedBufferUpload>,
                                    prep_us: u64,
                                    accum: &mut FlushAccum,
                                    clean_scan_us: &mut u64,
                                    buffer_sync_us: &mut u64| {
            let any_dirty = prepared
                .iter()
                .any(|p| matches!(p, super::PreparedBufferUpload::GuestVaSync { .. }));
            let any_clean = prepared
                .iter()
                .any(|p| matches!(p, super::PreparedBufferUpload::SkippedClean));
            if any_dirty {
                *buffer_sync_us = buffer_sync_us.saturating_add(prep_us);
            } else if any_clean {
                *clean_scan_us = clean_scan_us.saturating_add(prep_us);
            }
            for ((_, res), item) in buffers.iter().zip(prepared) {
                let apply_started = Instant::now();
                let is_deferred_seq =
                    matches!(item, super::PreparedBufferUpload::FallbackSequential);
                let outcome = res.apply_prepared_buffer_upload(item);
                let apply_us =
                    u64::try_from(apply_started.elapsed().as_micros()).unwrap_or(u64::MAX);
                match &outcome {
                    Ok(o) if o.buffers == 0 && o.skipped_clean > 0 && is_deferred_seq => {
                        *clean_scan_us = clean_scan_us.saturating_add(apply_us);
                    }
                    Ok(o) if o.buffers > 0 => {
                        *buffer_sync_us = buffer_sync_us.saturating_add(apply_us);
                    }
                    Err(_) => {
                        *buffer_sync_us = buffer_sync_us.saturating_add(apply_us);
                    }
                    _ => {}
                }
                accum.record_outcome(outcome);
            }
        };

        let flush_buffers_sequential =
            |buffers: &[(SlotHandle, Arc<ResourceInner>)],
             accum: &mut FlushAccum,
             clean_scan_us: &mut u64,
             buffer_sync_us: &mut u64| {
                for (_, res) in buffers {
                    let buf_started = Instant::now();
                    let outcome = res.flush_upload_detailed_for_tracker();
                    let buf_us =
                        u64::try_from(buf_started.elapsed().as_micros()).unwrap_or(u64::MAX);
                    match &outcome {
                        Ok(o) if o.buffers == 0 && o.skipped_clean > 0 => {
                            *clean_scan_us = clean_scan_us.saturating_add(buf_us);
                        }
                        Ok(o) if o.buffers > 0 => {
                            *buffer_sync_us = buffer_sync_us.saturating_add(buf_us);
                        }
                        Err(_) => {
                            *buffer_sync_us = buffer_sync_us.saturating_add(buf_us);
                        }
                        _ => {}
                    }
                    accum.record_outcome(outcome);
                }
            };

        // Flush non-texture Upload/GuestVaSync buffers. When hot-buffer count and aggregate bytes
        // cross the parallel threshold, fan out pure-CPU guest-RAM diff/snapshot work across
        // `self.prepare_pool` (zero host calls on workers) and apply host writes sequentially on
        // the submitting thread in original order. Batch-pin eligible transient-pinner buffers
        // strictly across CPU preparation and explicitly drop the batch guard BEFORE any host call.
        if !hot_buffers.is_empty() {
            let total_buf_bytes: u64 = hot_buffers.iter().fold(0u64, |acc, (_, res)| {
                let bytes = res
                    .guest_va_sync
                    .as_ref()
                    .map_or(res.desc.width, |sync| sync.size as u64);
                acc.saturating_add(bytes)
            });
            let buf_workers = parallel_buffer_prepare_workers(
                hot_buffers.len(),
                total_buf_bytes,
                self.available_prepare_parallelism(),
            );
            let batch_pin = BufferBatchPin::acquire(&hot_buffers);
            if buf_workers > 1 {
                let jobs: Vec<(Arc<ResourceInner>, Option<bool>)> = hot_buffers
                    .iter()
                    .enumerate()
                    .map(|(i, (_, res))| {
                        let batch_state = batch_pin.as_ref().and_then(|bp| bp.states[i]);
                        (Arc::clone(res), batch_state)
                    })
                    .collect();
                let prep_started = Instant::now();
                let prepared = self.prepare_pool.execute_batch(
                    jobs,
                    buf_workers,
                    crate::frame_cost::Category::Upload,
                    |(res, batch_state)| match batch_state {
                        Some(false) => super::PreparedBufferUpload::NoOp,
                        Some(true) => res.prepare_buffer_upload_for_tracker_prepinned(),
                        None => res.prepare_buffer_upload_for_tracker(),
                    },
                    |_| super::PreparedBufferUpload::FallbackSequential,
                );
                let prep_us = u64::try_from(prep_started.elapsed().as_micros()).unwrap_or(u64::MAX);
                drop(batch_pin);
                apply_prepared_batch(
                    &hot_buffers,
                    prepared,
                    prep_us,
                    &mut accum,
                    &mut clean_scan_us,
                    &mut buffer_sync_us,
                );
            } else if let Some(batch_pin) = batch_pin {
                let prep_started = Instant::now();
                let prepared: Vec<super::PreparedBufferUpload> = hot_buffers
                    .iter()
                    .enumerate()
                    .map(|(i, (_, res))| match batch_pin.states[i] {
                        Some(false) => super::PreparedBufferUpload::NoOp,
                        Some(true) => res.prepare_buffer_upload_for_tracker_prepinned(),
                        None => res.prepare_buffer_upload_for_tracker(),
                    })
                    .collect();
                let prep_us = u64::try_from(prep_started.elapsed().as_micros()).unwrap_or(u64::MAX);
                drop(batch_pin);
                apply_prepared_batch(
                    &hot_buffers,
                    prepared,
                    prep_us,
                    &mut accum,
                    &mut clean_scan_us,
                    &mut buffer_sync_us,
                );
            } else {
                flush_buffers_sequential(
                    &hot_buffers,
                    &mut accum,
                    &mut clean_scan_us,
                    &mut buffer_sync_us,
                );
            }
        }

        // Once per submission: what the list just failed to send is not tried again here, and
        // entries already prioritized/sent for DirectStorage notifications are not scanned twice.
        if !failed.is_empty() || !prioritized_ptrs.is_empty() {
            let mut idx = 0usize;
            texture_candidates.retain(|entry| {
                let current_idx = idx;
                idx += 1;
                let backing = match entry {
                    DeferredXboxEntry::Inline(backing, _) => Some(backing),
                    DeferredXboxEntry::Placed(res) => res.xbox_texture_backing.as_ref(),
                };
                if let Some(backing) = backing {
                    let ptr = Arc::as_ptr(backing);
                    if failed.contains_key(&ptr) {
                        return false;
                    }
                    if current_idx >= priority_len && prioritized_ptrs.contains(&ptr) {
                        return false;
                    }
                }
                true
            });
        }

        // Pure-CPU Xbox texture preparation across the persistent bounded worker pool when work
        // exceeds the count/byte threshold. Workers perform ZERO host calls; staging, submission,
        // and commit stay strictly on the submit thread in original snapshot order.
        if !texture_candidates.is_empty() {
            let total_scan_bytes: u64 = texture_candidates.iter().fold(0u64, |acc, entry| {
                let bytes = match entry {
                    DeferredXboxEntry::Placed(res) => res
                        .xbox_texture_backing
                        .as_ref()
                        .map_or(0, |b| b.estimated_prepare_bytes()),
                    DeferredXboxEntry::Inline(backing, _) => backing.estimated_prepare_bytes(),
                };
                acc.saturating_add(bytes)
            });
            let available_parallelism = self.available_prepare_parallelism();
            let worker_count = parallel_texture_prepare_workers(
                texture_candidates.len(),
                total_scan_bytes,
                available_parallelism,
            );

            let prep_started = Instant::now();
            let outcomes = self.prepare_pool.execute_batch(
                texture_candidates,
                worker_count,
                crate::frame_cost::Category::TexturePrepare,
                prepare_candidate,
                |_| {
                    PreparedCandidateOutcome::Lost(GpuError::InvalidArgument(
                        "upload prepare job panicked",
                    ))
                },
            );
            let prep_us = u64::try_from(prep_started.elapsed().as_micros()).unwrap_or(u64::MAX);
            texture_prepare_us = texture_prepare_us.saturating_add(prep_us);
            let any_prepared = outcomes
                .iter()
                .any(|o| matches!(o, PreparedCandidateOutcome::Prepared(_)));

            let submit_started = Instant::now();
            let mut batch = TextureUploadBatch::new(self.batch_chunk_bytes.load(Ordering::Relaxed));
            for outcome in outcomes {
                match outcome {
                    PreparedCandidateOutcome::Prepared(prepared) => {
                        batch.push(prepared, |r| accum.record_chunk(r));
                    }
                    PreparedCandidateOutcome::SkippedClean => {
                        accum.skipped_clean = accum.skipped_clean.saturating_add(1);
                    }
                    PreparedCandidateOutcome::NoOp => {}
                    PreparedCandidateOutcome::Lost(err) => report_upload_failure(&err),
                }
            }
            batch.flush(|r| accum.record_chunk(r));
            if any_prepared {
                texture_staging_submit_us = texture_staging_submit_us.saturating_add(
                    u64::try_from(submit_started.elapsed().as_micros()).unwrap_or(u64::MAX),
                );
            }
        }

        if !cold_buffers.is_empty() {
            if let Some(batch_pin) = BufferBatchPin::acquire(&cold_buffers) {
                let prep_started = Instant::now();
                let prepared: Vec<super::PreparedBufferUpload> = cold_buffers
                    .iter()
                    .enumerate()
                    .map(|(i, (_, res))| match batch_pin.states[i] {
                        Some(false) => super::PreparedBufferUpload::NoOp,
                        Some(true) => res.prepare_buffer_upload_for_tracker_prepinned(),
                        None => res.prepare_buffer_upload_for_tracker(),
                    })
                    .collect();
                let prep_us = u64::try_from(prep_started.elapsed().as_micros()).unwrap_or(u64::MAX);
                drop(batch_pin);
                apply_prepared_batch(
                    &cold_buffers,
                    prepared,
                    prep_us,
                    &mut accum,
                    &mut clean_scan_us,
                    &mut buffer_sync_us,
                );
            } else {
                flush_buffers_sequential(
                    &cold_buffers,
                    &mut accum,
                    &mut clean_scan_us,
                    &mut buffer_sync_us,
                );
            }
        }

        #[cfg(test)]
        self.pause_before_post_scan();

        // Re-evaluate only the entries visited in this submission against their live authoritative
        // state so clean-streak demotions, dirty-scan promotions, and completed pending textures
        // transition in O(visited) without losing concurrent wake-ups.
        let mut post_drops: Vec<DeferredDrop> = Vec::new();
        {
            let mut buckets = self.buckets.lock().unwrap_or_else(|p| p.into_inner());
            for &(handle, ref res) in hot_buffers.iter().chain(cold_buffers.iter()) {
                buckets.reclassify_scanned_buffer(handle, res, &mut walk_stats.dead_pruned);
            }
            for handle in texture_handles {
                buckets.reclassify_slot(
                    handle,
                    tracker_host.as_ref(),
                    false,
                    &mut post_drops,
                    &mut walk_stats.dead_pruned,
                );
            }
            buckets.record_walk_stats(walk_stats);
        }
        drop(post_drops);
        drop(hot_buffers);
        drop(cold_buffers);
        if walk_stats.dead_pruned > 0 {
            self.va_index
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .prune_dead_and_recompute_max_len();
        }

        let FlushAccum {
            buffers,
            shadow_bytes,
            guest_va_sync_bytes,
            skipped_clean,
            largest_single_buffer_bytes,
            first_err,
        } = accum;
        if buffers > 0 || skipped_clean > 0 {
            let elapsed_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
            let total_bytes = shadow_bytes.saturating_add(guest_va_sync_bytes);
            let flush_stats = crate::trace::upload_flush_stats();
            flush_stats.record_submit_batch(
                buffers,
                shadow_bytes,
                guest_va_sync_bytes,
                elapsed_us,
                skipped_clean,
                largest_single_buffer_bytes,
            );
            crate::frame_cost::add_upload_time(
                clean_scan_us,
                texture_prepare_us,
                texture_staging_submit_us,
            );
            #[cfg(test)]
            {
                *self
                    .last_subphase_us
                    .lock()
                    .unwrap_or_else(|p| p.into_inner()) = (
                    clean_scan_us,
                    texture_prepare_us,
                    texture_staging_submit_us,
                    buffer_sync_us,
                );
            }
            flush_stats.record_subphase_us(
                clean_scan_us,
                texture_prepare_us,
                texture_staging_submit_us,
                buffer_sync_us,
            );
            crate::trace::trace_upload_flush(
                "submit",
                buffers,
                total_bytes,
                shadow_bytes,
                guest_va_sync_bytes,
                skipped_clean,
                elapsed_us,
            );
            crate::trace::trace_slow_upload_flush(
                buffers,
                total_bytes,
                largest_single_buffer_bytes,
                elapsed_us,
            );
        }
        let result = match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        };
        (result, skipped_clean)
    }
}
