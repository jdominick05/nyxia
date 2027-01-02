//! Live host buffer handle resolution and post-eviction re-acquisition for placed buffers backed
//! by evictable UMA slab or external host imports.
//!
//! # Fast Path & Memory Ordering
//! - Non-evictable buffers (`ResourceInner::dynamic_import` is `None`) perform zero atomic loads.
//! - Evictable or UMA-slab-aliased placed buffers perform a single `Ordering::SeqCst` load on
//!   `initial_evicted` while the initial import has never been evicted (compiling to a plain
//!   `mov` on x86-64 and `ldar` on ARM64, with no lock, allocation, or refcount traffic).
//! - Eviction (`UmaAutoImporter::evict_overlapping_slabs_detailed` and `ResourceInner::drop`)
//!   stores `evicted.store(true, Ordering::SeqCst)` and executes `atomic::fence(Ordering::SeqCst)`
//!   before reading `DeviceTimeline::current_epoch` / `is_epoch_active_pinned` or calling
//!   `wait_idle` / `destroy_buffer`.
//! - Command-list recording pins its recording epoch once (`Recording::ensure_recording_epoch`,
//!   which executes `atomic::fence(Ordering::SeqCst)` after registering the active epoch) before
//!   checking `evicted.load(Ordering::SeqCst)`. Under C++20/Rust `SeqCst` total ordering, either
//!   eviction observes the active epoch and defers `destroy_buffer` to `DeferredBufferReaper`, or
//!   recording observes `evicted == true` and re-acquires or refuses before calling `HostGpu`.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use gantry_host_api::BufferId;

use super::{DeviceTimeline, ResourceHandle, ResourceInner};
use crate::cmdlist::{BufferAddressRegistry, UmaAutoImporter};

/// Pins a device recording epoch for the duration of an out-of-command-list `HostGpu` query on a
/// dynamically-imported placed buffer (such as `CreateShaderResourceView` or
/// `CreateUnorderedAccessView`), paired with a `SeqCst` fence so concurrent import eviction defers
/// `destroy_buffer` until this guard drops.
pub(crate) struct ScopedTimelineEpoch<'a> {
    timeline: &'a DeviceTimeline,
    epoch: u64,
}

impl<'a> ScopedTimelineEpoch<'a> {
    pub(crate) fn pin(timeline: &'a DeviceTimeline) -> Self {
        let epoch = timeline.pin_recording_epoch();
        std::sync::atomic::fence(Ordering::SeqCst);
        Self { timeline, epoch }
    }
}

impl Drop for ScopedTimelineEpoch<'_> {
    fn drop(&mut self) {
        self.timeline.release_recording_epoch(self.epoch);
    }
}

/// Owned RAII guard pinning a `DeviceTimeline` recording epoch across out-of-command-list `HostGpu`
/// accesses on a dynamically-imported placed buffer (such as completion-worker query resolves or
/// deferred readback repacks).
pub(crate) struct OwnedTimelineEpoch {
    timeline: Arc<DeviceTimeline>,
    epoch: u64,
}

impl OwnedTimelineEpoch {
    fn pin(timeline: Arc<DeviceTimeline>) -> Self {
        let epoch = timeline.pin_recording_epoch();
        std::sync::atomic::fence(Ordering::SeqCst);
        Self { timeline, epoch }
    }
}

impl Drop for OwnedTimelineEpoch {
    fn drop(&mut self) {
        self.timeline.release_recording_epoch(self.epoch);
    }
}

/// Resolved live host buffer handle and base byte offset inside that host buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResolvedBufferHandle {
    pub(crate) buf_id: BufferId,
    pub(crate) host_offset: u64,
}

/// Resolved live host buffer handle, base byte offset, and CPU virtual address for `Map`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResolvedImportedBuffer {
    pub(crate) buf_id: BufferId,
    pub(crate) host_offset: u64,
    pub(crate) map_addr: usize,
}

/// Result of resolving a resource's live host buffer handle through the common entry point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BufferHandleResolution {
    /// This resource is a texture, not a buffer.
    NotBuffer,
    /// A live host buffer handle and base byte offset.
    Ready(ResolvedBufferHandle),
    /// The underlying import was evicted and re-acquisition failed (already counted and logged
    /// once).
    Refused(ImportedBackingRefusal),
}

/// Resolved live host buffer handle for a specific byte subrange `[offset .. offset + len)` of a
/// buffer resource.
///
/// Unlike [`ResolvedBufferHandle`] (whose `host_offset` points to byte `0` of the resource),
/// `host_offset` here already includes the caller's resource-relative `offset` — callers must not
/// add `offset` again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResolvedBufferSubrange {
    pub(crate) buf_id: BufferId,
    pub(crate) host_offset: u64,
}

/// Result of resolving a buffer subrange's live host handle through the common entry point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BufferSubrangeResolution {
    /// This resource is a texture, not a buffer.
    NotBuffer,
    /// A live host buffer handle whose `host_offset` already points to byte `offset`.
    Ready(ResolvedBufferSubrange),
    /// The underlying import was evicted and re-acquisition failed (already counted and logged
    /// once).
    Refused(ImportedBackingRefusal),
}

/// Privacy-safe reason why re-acquiring a host import after eviction failed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImportedBackingRefusal {
    /// Guest pages at the placed buffer's address are currently unmapped or uncommitted.
    UnmappedOrUncommitted,
    /// Guest pages at the placed buffer's address are committed but not CPU-readable.
    Unreadable,
    /// Guest range crosses non-contiguous or unmapped `UpdatePageMappingsX` aliases.
    NonContiguousAlias,
    /// Another active host import overlaps the range.
    ImportOverlap,
    /// Guest memory pinning failed or no pinner is attached.
    PinFailed,
    /// Host `import_host_buffer` failed or is unsupported.
    HostImportFailed,
    /// Range, alignment, window limit, or missing importer/query prevented re-acquisition.
    InvalidRangeOrConfig,
}

impl ImportedBackingRefusal {
    const COUNT: usize = 7;

    /// Privacy-safe static reason token.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UnmappedOrUncommitted => "unmapped_or_uncommitted",
            Self::Unreadable => "unreadable",
            Self::NonContiguousAlias => "non_contiguous_alias",
            Self::ImportOverlap => "import_overlap",
            Self::PinFailed => "pin_failed",
            Self::HostImportFailed => "host_import_failed",
            Self::InvalidRangeOrConfig => "invalid_range_or_config",
        }
    }

    #[inline]
    const fn index(self) -> usize {
        match self {
            Self::UnmappedOrUncommitted => 0,
            Self::Unreadable => 1,
            Self::NonContiguousAlias => 2,
            Self::ImportOverlap => 3,
            Self::PinFailed => 4,
            Self::HostImportFailed => 5,
            Self::InvalidRangeOrConfig => 6,
        }
    }

    #[inline]
    const fn from_importer_err(reason: &'static str) -> Self {
        match reason.as_bytes() {
            b"unmapped" | b"uncommitted" | b"unmapped_va" => Self::UnmappedOrUncommitted,
            b"unreadable" => Self::Unreadable,
            b"non_contiguous_alias" | b"physical_range" | b"alias_changed" => {
                Self::NonContiguousAlias
            }
            b"import_overlap" => Self::ImportOverlap,
            b"pin_failed" | b"no_pinner" => Self::PinFailed,
            b"import_failed" | b"import_unsupported" => Self::HostImportFailed,
            _ => Self::InvalidRangeOrConfig,
        }
    }
}

/// Process-wide snapshot of placed-buffer uses refused after import eviction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EvictedBufferRefusalSnapshot {
    /// Refusals due to unmapped or uncommitted guest pages.
    pub unmapped_or_uncommitted: u64,
    /// Refusals due to non-readable guest pages.
    pub unreadable: u64,
    /// Refusals due to non-contiguous or unmapped page aliases.
    pub non_contiguous_alias: u64,
    /// Refusals due to an overlapping live host import.
    pub import_overlap: u64,
    /// Refusals due to guest memory pinning failure.
    pub pin_failed: u64,
    /// Refusals due to host import failure or lack of support.
    pub host_import_failed: u64,
    /// Refusals due to invalid range, alignment, window size, or missing importer.
    pub invalid_range_or_config: u64,
}

impl EvictedBufferRefusalSnapshot {
    /// Sum of all refusal reasons.
    #[must_use]
    pub const fn total(self) -> u64 {
        self.unmapped_or_uncommitted
            + self.unreadable
            + self.non_contiguous_alias
            + self.import_overlap
            + self.pin_failed
            + self.host_import_failed
            + self.invalid_range_or_config
    }
}

static REFUSAL_COUNTS: [AtomicU64; ImportedBackingRefusal::COUNT] =
    [const { AtomicU64::new(0) }; ImportedBackingRefusal::COUNT];
static REFUSAL_LOGGED: [AtomicBool; ImportedBackingRefusal::COUNT] =
    [const { AtomicBool::new(false) }; ImportedBackingRefusal::COUNT];

fn record_evicted_refusal(op: &'static str, refusal: ImportedBackingRefusal) {
    let idx = refusal.index();
    REFUSAL_COUNTS[idx].fetch_add(1, Ordering::Relaxed);
    if !REFUSAL_LOGGED[idx].swap(true, Ordering::Relaxed) {
        eprintln!(
            "[nyxia-d3d12] placed buffer use refused after import eviction: op={op} reason={}",
            refusal.as_str()
        );
    }
}

/// Snapshot cumulative placed-buffer uses refused after import eviction.
#[must_use]
pub fn snapshot_evicted_buffer_refusals() -> EvictedBufferRefusalSnapshot {
    EvictedBufferRefusalSnapshot {
        unmapped_or_uncommitted: REFUSAL_COUNTS[0].load(Ordering::Relaxed),
        unreadable: REFUSAL_COUNTS[1].load(Ordering::Relaxed),
        non_contiguous_alias: REFUSAL_COUNTS[2].load(Ordering::Relaxed),
        import_overlap: REFUSAL_COUNTS[3].load(Ordering::Relaxed),
        pin_failed: REFUSAL_COUNTS[4].load(Ordering::Relaxed),
        host_import_failed: REFUSAL_COUNTS[5].load(Ordering::Relaxed),
        invalid_range_or_config: REFUSAL_COUNTS[6].load(Ordering::Relaxed),
    }
}

struct ReacquiredBacking {
    buf_id: BufferId,
    host_offset: u64,
    map_addr: usize,
    evicted: Option<Arc<AtomicBool>>,
}

/// Per-resource eviction tracker and lazy re-acquisition state for placed buffers backed by
/// evictable `MEM_PHYSICAL` imports (both UMA-slab aliases and evictable direct imports).
pub(crate) struct DynamicImportedBacking {
    initial_evicted: Arc<AtomicBool>,
    importer: Option<Arc<UmaAutoImporter>>,
    reacquired: RwLock<Option<ReacquiredBacking>>,
    refusals: AtomicU64,
}

impl DynamicImportedBacking {
    pub(crate) fn new(
        initial_evicted: Arc<AtomicBool>,
        importer: Option<Arc<UmaAutoImporter>>,
    ) -> Self {
        Self {
            initial_evicted,
            importer,
            reacquired: RwLock::new(None),
            refusals: AtomicU64::new(0),
        }
    }

    /// Where the importer lists the addresses of its buffers.
    pub(super) fn buffer_addrs(&self) -> Option<&Arc<BufferAddressRegistry>> {
        self.importer.as_deref().map(UmaAutoImporter::buffer_addrs)
    }

    #[inline]
    fn try_reacquired_live_full(&self) -> Option<ResolvedImportedBuffer> {
        let guard = self.reacquired.read().unwrap_or_else(|p| p.into_inner());
        let cur = guard.as_ref()?;
        if cur
            .evicted
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::SeqCst))
        {
            return None;
        }
        Some(ResolvedImportedBuffer {
            buf_id: cur.buf_id,
            host_offset: cur.host_offset,
            map_addr: cur.map_addr,
        })
    }

    fn reacquire_full(
        &self,
        guest_va: u64,
        logical_size: u64,
        op: &'static str,
    ) -> Result<ResolvedImportedBuffer, ImportedBackingRefusal> {
        self.reacquire_full_inner(guest_va, logical_size, op, true)
    }

    fn reacquire_full_inner(
        &self,
        guest_va: u64,
        logical_size: u64,
        op: &'static str,
        record_refusal: bool,
    ) -> Result<ResolvedImportedBuffer, ImportedBackingRefusal> {
        if let Some(live) = self.try_reacquired_live_full() {
            return Ok(live);
        }
        let Some(importer) = self.importer.as_ref() else {
            let mut guard = self.reacquired.write().unwrap_or_else(|p| p.into_inner());
            *guard = None;
            drop(guard);
            let refusal = ImportedBackingRefusal::InvalidRangeOrConfig;
            if record_refusal {
                self.refusals.fetch_add(1, Ordering::Relaxed);
                record_evicted_refusal(op, refusal);
            }
            return Err(refusal);
        };
        for _ in 0..3 {
            match importer.resolve_or_import_slab_lease(guest_va, logical_size) {
                Ok(lease) => {
                    let mut guard = self.reacquired.write().unwrap_or_else(|p| p.into_inner());
                    let lease_evicted = lease
                        .evicted
                        .as_ref()
                        .is_some_and(|flag| flag.load(Ordering::SeqCst));
                    if lease_evicted {
                        if let Some(cur) = guard.as_ref()
                            && !cur
                                .evicted
                                .as_ref()
                                .is_some_and(|flag| flag.load(Ordering::SeqCst))
                        {
                            return Ok(ResolvedImportedBuffer {
                                buf_id: cur.buf_id,
                                host_offset: cur.host_offset,
                                map_addr: cur.map_addr,
                            });
                        }
                        // The slab we just resolved was evicted before we installed it; retry
                        // so we never install or return an evicted handle or unmapped VA.
                        continue;
                    }
                    let resolved = ResolvedImportedBuffer {
                        buf_id: lease.buf_id,
                        host_offset: lease.host_offset,
                        map_addr: lease.map_addr,
                    };
                    *guard = Some(ReacquiredBacking {
                        buf_id: lease.buf_id,
                        host_offset: lease.host_offset,
                        map_addr: lease.map_addr,
                        evicted: lease.evicted,
                    });
                    return Ok(resolved);
                }
                Err(reason) => {
                    let mut guard = self.reacquired.write().unwrap_or_else(|p| p.into_inner());
                    if let Some(cur) = guard.as_ref()
                        && !cur
                            .evicted
                            .as_ref()
                            .is_some_and(|flag| flag.load(Ordering::SeqCst))
                    {
                        return Ok(ResolvedImportedBuffer {
                            buf_id: cur.buf_id,
                            host_offset: cur.host_offset,
                            map_addr: cur.map_addr,
                        });
                    }
                    *guard = None;
                    drop(guard);
                    let refusal = ImportedBackingRefusal::from_importer_err(reason);
                    if record_refusal {
                        self.refusals.fetch_add(1, Ordering::Relaxed);
                        record_evicted_refusal(op, refusal);
                    }
                    return Err(refusal);
                }
            }
        }
        let mut guard = self.reacquired.write().unwrap_or_else(|p| p.into_inner());
        if let Some(cur) = guard.as_ref()
            && !cur
                .evicted
                .as_ref()
                .is_some_and(|flag| flag.load(Ordering::SeqCst))
        {
            return Ok(ResolvedImportedBuffer {
                buf_id: cur.buf_id,
                host_offset: cur.host_offset,
                map_addr: cur.map_addr,
            });
        }
        *guard = None;
        drop(guard);
        let refusal = ImportedBackingRefusal::UnmappedOrUncommitted;
        if record_refusal {
            self.refusals.fetch_add(1, Ordering::Relaxed);
            record_evicted_refusal(op, refusal);
        }
        Err(refusal)
    }

    fn reacquire_subrange(
        &self,
        guest_va: u64,
        logical_size: u64,
        offset: u64,
        len: u64,
        op: &'static str,
    ) -> Result<ResolvedImportedBuffer, ImportedBackingRefusal> {
        let offset_live = |live: ResolvedImportedBuffer| {
            let host_offset = live.host_offset.checked_add(offset)?;
            let map_addr = usize::try_from(offset)
                .ok()
                .and_then(|o| live.map_addr.checked_add(o))?;
            Some(ResolvedImportedBuffer {
                buf_id: live.buf_id,
                host_offset,
                map_addr,
            })
        };
        if let Some(live) = self.try_reacquired_live_full() {
            return offset_live(live).ok_or_else(|| {
                let refusal = ImportedBackingRefusal::InvalidRangeOrConfig;
                self.refusals.fetch_add(1, Ordering::Relaxed);
                record_evicted_refusal(op, refusal);
                refusal
            });
        }
        // Prefer caching a full-range reacquisition whenever the entire logical buffer is live and
        // unexcluded (so remapped placed buffers retain full-range fast-path caching across
        // subsequent accesses). Skip the futile full-range attempt when an active exclusion already
        // overlaps `[guest_va .. guest_va + logical_size)`, and fall back to a partial subrange
        // lease without overwriting `self.reacquired`.
        let overlaps_excluded = self
            .importer
            .as_ref()
            .is_some_and(|imp| imp.overlaps_excluded(guest_va, logical_size));
        if !overlaps_excluded
            && let Ok(full) = self.reacquire_full_inner(guest_va, logical_size, op, false)
        {
            return offset_live(full).ok_or_else(|| {
                let refusal = ImportedBackingRefusal::InvalidRangeOrConfig;
                self.refusals.fetch_add(1, Ordering::Relaxed);
                record_evicted_refusal(op, refusal);
                refusal
            });
        }
        let Some(sub_va) = guest_va.checked_add(offset) else {
            let refusal = ImportedBackingRefusal::InvalidRangeOrConfig;
            self.refusals.fetch_add(1, Ordering::Relaxed);
            record_evicted_refusal(op, refusal);
            return Err(refusal);
        };
        let sub_len = len.max(1);
        let Some(importer) = self.importer.as_ref() else {
            let mut guard = self.reacquired.write().unwrap_or_else(|p| p.into_inner());
            *guard = None;
            drop(guard);
            let refusal = ImportedBackingRefusal::InvalidRangeOrConfig;
            self.refusals.fetch_add(1, Ordering::Relaxed);
            record_evicted_refusal(op, refusal);
            return Err(refusal);
        };
        for _ in 0..3 {
            match importer.resolve_or_import_slab_lease(sub_va, sub_len) {
                Ok(lease) => {
                    let lease_evicted = lease
                        .evicted
                        .as_ref()
                        .is_some_and(|flag| flag.load(Ordering::SeqCst));
                    if lease_evicted {
                        if let Some(live) = self.try_reacquired_live_full()
                            && let Some(shifted) = offset_live(live)
                        {
                            return Ok(shifted);
                        }
                        continue;
                    }
                    // Do not overwrite `self.reacquired` with a partial subrange lease that may not
                    // cover `[guest_va .. guest_va + logical_size)`.
                    return Ok(ResolvedImportedBuffer {
                        buf_id: lease.buf_id,
                        host_offset: lease.host_offset,
                        map_addr: lease.map_addr,
                    });
                }
                Err(reason) => {
                    if let Some(live) = self.try_reacquired_live_full()
                        && let Some(shifted) = offset_live(live)
                    {
                        return Ok(shifted);
                    }
                    let refusal = ImportedBackingRefusal::from_importer_err(reason);
                    self.refusals.fetch_add(1, Ordering::Relaxed);
                    record_evicted_refusal(op, refusal);
                    return Err(refusal);
                }
            }
        }
        let refusal = ImportedBackingRefusal::UnmappedOrUncommitted;
        self.refusals.fetch_add(1, Ordering::Relaxed);
        record_evicted_refusal(op, refusal);
        Err(refusal)
    }
}

impl ResourceInner {
    /// Return `true` when this resource is a buffer (`ResourceHandle::Buffer`).
    #[inline]
    pub(crate) fn is_buffer(&self) -> bool {
        matches!(self.handle, ResourceHandle::Buffer(_))
    }

    /// Return `true` when this resource is backed by an evictable host import.
    #[inline]
    pub(crate) fn has_dynamic_import(&self) -> bool {
        self.dynamic_import.is_some()
    }

    /// Pin the owning importer's `DeviceTimeline` epoch (if any) across an out-of-command-list
    /// `HostGpu` access so concurrent import eviction defers `destroy_buffer` until the guard
    /// drops. Zero overhead for non-dynamic resources.
    pub(crate) fn pin_dynamic_timeline_epoch(&self) -> Option<OwnedTimelineEpoch> {
        let timeline = self
            .dynamic_import
            .as_ref()?
            .importer
            .as_ref()?
            .device_timeline()?;
        Some(OwnedTimelineEpoch::pin(Arc::clone(timeline)))
    }

    /// Fast-path check for a live host buffer handle without importing.
    ///
    /// - Returns `None` for textures.
    /// - Returns `Some(Ok(handle))` when the current host buffer handle is live (zero atomic loads
    ///   for non-evictable buffers; one `SeqCst` load when never evicted).
    /// - Returns `Some(Err(()))` when the current import was evicted and requires slow-path
    ///   re-acquisition outside any command-list `Recording` lock.
    #[inline]
    pub(crate) fn try_buffer_handle_fast(&self) -> Option<Result<ResolvedBufferHandle, ()>> {
        let ResourceHandle::Buffer(initial_buf_id) = self.handle else {
            return None;
        };
        let Some(dynamic) = self.dynamic_import.as_ref() else {
            return Some(Ok(ResolvedBufferHandle {
                buf_id: initial_buf_id,
                host_offset: self.host_buffer_offset,
            }));
        };
        if !dynamic.initial_evicted.load(Ordering::SeqCst) {
            return Some(Ok(ResolvedBufferHandle {
                buf_id: initial_buf_id,
                host_offset: self.host_buffer_offset,
            }));
        }
        Some(
            dynamic
                .try_reacquired_live_full()
                .map(|full| ResolvedBufferHandle {
                    buf_id: full.buf_id,
                    host_offset: full.host_offset,
                })
                .ok_or(()),
        )
    }

    /// Return the currently live host buffer handle if one exists, without triggering any new
    /// host import or recording a refusal.
    #[inline]
    pub(crate) fn current_live_buffer_no_import(&self) -> Option<ResolvedBufferHandle> {
        match self.try_buffer_handle_fast() {
            Some(Ok(handle)) => Some(handle),
            _ => None,
        }
    }

    /// Common entry point returning a live host buffer handle for any buffer resource.
    ///
    /// When the initial import was never evicted, performs one `SeqCst` atomic load and returns
    /// immediately. After eviction, re-acquires the memory currently mapped at `self.gpu_address`
    /// through the owning `UmaAutoImporter`, or refuses with the reason counted and logged once.
    pub(crate) fn resolve_buffer_handle(&self, op: &'static str) -> BufferHandleResolution {
        match self.try_buffer_handle_fast() {
            None => BufferHandleResolution::NotBuffer,
            Some(Ok(handle)) => BufferHandleResolution::Ready(handle),
            Some(Err(())) => {
                let Some(dynamic) = self.dynamic_import.as_ref() else {
                    return BufferHandleResolution::Refused(
                        ImportedBackingRefusal::InvalidRangeOrConfig,
                    );
                };
                match dynamic.reacquire_full(self.gpu_address, self.desc.width, op) {
                    Ok(full) => BufferHandleResolution::Ready(ResolvedBufferHandle {
                        buf_id: full.buf_id,
                        host_offset: full.host_offset,
                    }),
                    Err(refusal) => BufferHandleResolution::Refused(refusal),
                }
            }
        }
    }

    /// Resolve a live host buffer handle for the resource-relative subrange
    /// `[offset .. offset + len)`.
    ///
    /// - Returns [`BufferSubrangeResolution::NotBuffer`] for textures.
    /// - When the initial import was never evicted (or a live full-range reacquired backing is
    ///   already cached), returns `Ready` with `host_offset = base_host_offset + offset`.
    /// - After eviction with no live full-range backing, re-acquires only
    ///   `[guest_va + offset .. guest_va + offset + len.max(1))` via clamped UMA slabs without
    ///   overwriting the cached full-range reacquired backing.
    /// - Callers must not add `offset` to the returned `host_offset`.
    pub(crate) fn resolve_buffer_subrange(
        &self,
        offset: u64,
        len: u64,
        op: &'static str,
    ) -> BufferSubrangeResolution {
        if self.desc.width > 0
            && (offset > self.desc.width
                || offset
                    .checked_add(len)
                    .is_none_or(|end| end > self.desc.width))
        {
            return BufferSubrangeResolution::Refused(ImportedBackingRefusal::InvalidRangeOrConfig);
        }
        match self.try_buffer_handle_fast() {
            None => BufferSubrangeResolution::NotBuffer,
            Some(Ok(handle)) => match handle.host_offset.checked_add(offset) {
                Some(host_offset) => BufferSubrangeResolution::Ready(ResolvedBufferSubrange {
                    buf_id: handle.buf_id,
                    host_offset,
                }),
                None => {
                    BufferSubrangeResolution::Refused(ImportedBackingRefusal::InvalidRangeOrConfig)
                }
            },
            Some(Err(())) => {
                let Some(dynamic) = self.dynamic_import.as_ref() else {
                    return BufferSubrangeResolution::Refused(
                        ImportedBackingRefusal::InvalidRangeOrConfig,
                    );
                };
                if offset == 0 && len >= self.desc.width {
                    return match dynamic.reacquire_full(self.gpu_address, self.desc.width, op) {
                        Ok(full) => BufferSubrangeResolution::Ready(ResolvedBufferSubrange {
                            buf_id: full.buf_id,
                            host_offset: full.host_offset,
                        }),
                        Err(refusal) => BufferSubrangeResolution::Refused(refusal),
                    };
                }
                match dynamic.reacquire_subrange(self.gpu_address, self.desc.width, offset, len, op)
                {
                    Ok(sub) => BufferSubrangeResolution::Ready(ResolvedBufferSubrange {
                        buf_id: sub.buf_id,
                        host_offset: sub.host_offset,
                    }),
                    Err(refusal) => BufferSubrangeResolution::Refused(refusal),
                }
            }
        }
    }

    /// Resolve a live host import and CPU map pointer for `ID3D12Resource::Map`.
    pub(super) fn resolve_imported_for_map(
        &self,
    ) -> Result<ResolvedImportedBuffer, ImportedBackingRefusal> {
        let ResourceHandle::Buffer(initial_buf_id) = self.handle else {
            return Err(ImportedBackingRefusal::InvalidRangeOrConfig);
        };
        let initial_addr = self
            .external_host_import_addr
            .or_else(|| self.guest_allocation.as_ref().map(|a| a.address))
            .unwrap_or(0);
        let Some(dynamic) = self.dynamic_import.as_ref() else {
            if let Some(evictable) = self.evictable_external_host_import.as_ref()
                && evictable
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .is_none()
            {
                let refusal = ImportedBackingRefusal::UnmappedOrUncommitted;
                record_evicted_refusal("Map", refusal);
                return Err(refusal);
            }
            if initial_addr == 0 {
                return Err(ImportedBackingRefusal::InvalidRangeOrConfig);
            }
            return Ok(ResolvedImportedBuffer {
                buf_id: initial_buf_id,
                host_offset: self.host_buffer_offset,
                map_addr: initial_addr,
            });
        };
        if !dynamic.initial_evicted.load(Ordering::SeqCst) {
            if initial_addr == 0 {
                return Err(ImportedBackingRefusal::InvalidRangeOrConfig);
            }
            return Ok(ResolvedImportedBuffer {
                buf_id: initial_buf_id,
                host_offset: self.host_buffer_offset,
                map_addr: initial_addr,
            });
        }
        if let Some(importer) = dynamic.importer.as_ref()
            && self.gpu_address != 0
            && importer.overlaps_excluded(self.gpu_address, self.desc.width)
        {
            let Some(query) = importer.virtual_allocation_query() else {
                let refusal = ImportedBackingRefusal::InvalidRangeOrConfig;
                dynamic.refusals.fetch_add(1, Ordering::Relaxed);
                record_evicted_refusal("Map", refusal);
                return Err(refusal);
            };
            if !super::is_committed_readable_guest_range(query, self.gpu_address, self.desc.width) {
                let refusal = ImportedBackingRefusal::UnmappedOrUncommitted;
                dynamic.refusals.fetch_add(1, Ordering::Relaxed);
                record_evicted_refusal("Map", refusal);
                return Err(refusal);
            }
            let Ok(map_addr) = usize::try_from(self.gpu_address) else {
                let refusal = ImportedBackingRefusal::InvalidRangeOrConfig;
                dynamic.refusals.fetch_add(1, Ordering::Relaxed);
                record_evicted_refusal("Map", refusal);
                return Err(refusal);
            };
            return Ok(ResolvedImportedBuffer {
                buf_id: initial_buf_id,
                host_offset: self.host_buffer_offset,
                map_addr,
            });
        }
        match dynamic.reacquire_full(self.gpu_address, self.desc.width, "Map") {
            Ok(resolved) => Ok(resolved),
            Err(ImportedBackingRefusal::ImportOverlap) => {
                if let Some(importer) = dynamic.importer.as_ref()
                    && let Some(query) = importer.virtual_allocation_query()
                    && self.gpu_address != 0
                    && super::is_committed_readable_guest_range(
                        query,
                        self.gpu_address,
                        self.desc.width,
                    )
                    && let Ok(map_addr) = usize::try_from(self.gpu_address)
                {
                    return Ok(ResolvedImportedBuffer {
                        buf_id: initial_buf_id,
                        host_offset: self.host_buffer_offset,
                        map_addr,
                    });
                }
                Err(ImportedBackingRefusal::ImportOverlap)
            }
            Err(err) => Err(err),
        }
    }

    /// Number of uses of this resource refused after import eviction (test helper).
    #[cfg(test)]
    pub(crate) fn evicted_refusal_count(&self) -> u64 {
        self.dynamic_import
            .as_ref()
            .map_or(0, |d| d.refusals.load(Ordering::Relaxed))
    }
}
