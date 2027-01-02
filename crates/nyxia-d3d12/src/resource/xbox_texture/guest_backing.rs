//! Guest UMA texture backing metadata, dirty tracking, detiling, and upload preparation.

use std::ops::Range;
#[cfg(test)]
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use gantry_host_api::command::{
    Barrier, BufferTextureCopy, CommandListKind, Extent3, Offset3, TextureSubresource,
};
use gantry_host_api::resource::{
    Format, ResourceState as GpuResourceState, SubresourceRange, TextureAspect,
};
use gantry_host_api::{BufferId, GpuError, GpuResult, HostGpu, TextureId};

use crate::frame_cost;

use super::super::gfx10_swizzle::{
    DetileParams2d, DetileParams3d, covering_byte_range_2d, covering_byte_range_3d,
    detile_subresource_2d, detile_subresource_2d_sparse, detile_subresource_3d,
    detile_subresource_3d_sparse, subresource_has_nonzero_2d, subresource_has_nonzero_2d_sparse,
    subresource_has_nonzero_3d, subresource_has_nonzero_3d_sparse,
};
use super::super::upload::MAX_COMMITTED_RUN_STEPS;
use super::super::{
    CommittedReadableRuns, DYNAMIC_XBOX_TEXTURE_COLD_STREAK_THRESHOLD,
    LINEAR_COLD_STREAK_THRESHOLD, TrackerBinding, collect_committed_readable_runs_in,
    committed_readable_prefix_len, committed_readable_runs, has_any_committed_readable_guest_byte,
    is_committed_readable_guest_range,
};
use super::batch::{PreparedTextureUpload, SubresourceStagingPlan};
use super::layout::{XboxTextureLayout, has_any_nonzero_byte, lcm_u64};
use super::staging::XboxTextureStagingReaper;
use crate::exports::{GuestMemoryPin, GuestMemoryPinner, VirtualAllocationQueryCallback};
use crate::mem_ledger::{SpareBytes, TrackedBytes};
use crate::trace::InlineTextureResidencyTelemetry;
use crate::types::{
    D3D12_TEXTURE_DATA_PITCH_ALIGNMENT, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, DXGI_FORMAT,
    DXGI_FORMAT_B4G4R4A4_UNORM, dxgi_format_block_info, unpack_b4g4r4a4_to_b8g8r8a8,
};

/// How long a spare snapshot buffer goes unused before its texture gives it back. A time and
/// not a number of scans: one frame can hold hundreds of submissions, and each one scans.
pub(crate) const SPARE_IDLE: Duration = Duration::from_secs(2);

mod arriving;
mod dirty_check;
mod guest_bytes;

pub(crate) use arriving::arriving_counts;
use guest_bytes::{GuestBytes, PinnedGuestBytes};

const FIRST_UPLOAD_NONE: u8 = 0;
/// On the list; the guest content has not been read yet.
const FIRST_UPLOAD_QUEUED: u8 = 1;
/// Being read and submitted.
const FIRST_UPLOAD_RUNNING: u8 = 2;

/// Print `error` once per kind in this process.
pub(crate) fn report_upload_failure(error: &GpuError) {
    static SEEN: Mutex<Vec<std::mem::Discriminant<GpuError>>> = Mutex::new(Vec::new());
    let kind = std::mem::discriminant(error);
    let mut seen = SEEN.lock().unwrap_or_else(|p| p.into_inner());
    if !seen.contains(&kind) {
        seen.push(kind);
        eprintln!(
            "[nyxia-d3d12] texture upload failed, the texture keeps what was sent before \
             (undefined if nothing was): {error}"
        );
    }
}

/// Per-subresource raw tiled baseline tracking state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in super::super) enum TiledSubresourceBaseline {
    /// Subresource has never been uploaded while tracked (known zero on host); clean iff
    /// `subresource_has_nonzero` is false.
    UnuploadedZero,
    /// Subresource was uploaded from the exact raw guest bytes stored in
    /// `TiledRawBaseline::bytes[range]`. Clean iff the current clamped covering range equals
    /// `range` and `&guest_bytes[range] == &bytes[range]`.
    Captured(Range<usize>),
    /// Subresource had a prior baseline that was invalidated by an overlapping subresource write
    /// or a covering-range overflow; must be re-checked or re-uploaded on the next scan.
    Invalidated,
}

/// Raw tiled guest baseline for zero-detile clean checks on mapped/ever-mapped tiled textures.
pub(in super::super) struct TiledRawBaseline {
    pub(in super::super) bytes: TrackedBytes,
    pub(in super::super) sub_states: Vec<TiledSubresourceBaseline>,
}

/// Raw tiled guest bytes captured atomically alongside a detiled subresource snapshot at prepare
/// time so commit never recaptures guest memory (TOCTOU-safe).
pub(super) enum RawTiledCapture {
    /// Linear texture or unmapped tiled texture that does not maintain a raw tiled baseline.
    NotNeeded,
    /// Clamped covering byte range and exact raw tiled guest bytes from which `detiled` was
    /// produced.
    Captured { range: Range<usize>, bytes: Vec<u8> },
    /// `covering_byte_range_2d`/`3d` overflowed (`None`); commit must retain/update the detiled
    /// `last_flushed` fallback for this subresource.
    CoveringRangeOverflow,
}

/// Self-contained prepared snapshot for a single subresource.
pub(in super::super) struct PreparedSubresourceSnapshot {
    pub(super) sub_idx: usize,
    pub(super) detiled: Vec<u8>,
    pub(super) raw_tiled: RawTiledCapture,
    /// Hash of the guest bytes this snapshot was detiled from, and how many they were, when the
    /// texture keeps no baseline.
    pub(super) content_hash: arriving::SentContent,
}

pub(in super::super) struct XboxTextureUploadState {
    last_submitted_value: u64,
    pub(in super::super) last_flushed: Option<TrackedBytes>,
    pub(in super::super) raw_tiled_baseline: Option<TiledRawBaseline>,
    /// Subresource indices of a tiled texture that were all-zero (or unreadable) at creation time
    /// and await async population (e.g. DirectStorage streaming).
    pub(in super::super) pending_unpopulated: Vec<usize>,
    /// Per subresource, the hash of the guest bytes last uploaded. Only for a tiled texture that
    /// keeps no baseline; empty otherwise.
    uploaded_hashes: Vec<arriving::SentContent>,
    /// Per subresource, the committed guest byte length observed on the last scan of a never-sent
    /// pending tiled subresource, so `PendingCold` can skip unchanged levels and rely on
    /// `WatchList`.
    pending_scanned_len: Vec<Option<usize>>,
}

impl Default for XboxTextureUploadState {
    fn default() -> Self {
        Self {
            last_submitted_value: 0,
            last_flushed: None,
            raw_tiled_baseline: None,
            pending_unpopulated: Vec::new(),
            uploaded_hashes: Vec::new(),
            pending_scanned_len: Vec::new(),
        }
    }
}

#[derive(Default)]
struct BatchGateState {
    /// Number of upload batches currently between pre-record liveness check and recording
    /// `last_submitted_value` for this backing.
    active_batches: u32,
    /// Set permanently once `mark_destroyed` or `destroy_host_resources` starts.
    destroyed: bool,
}

/// RAII pin held by [`super::TextureUploadBatch`] for one backing across recording, submission,
/// and recording `last_submitted_value` in `XboxTextureGuestBacking::upload_state`.
///
/// Acquired strictly after staging memcpy so a concurrent
/// [`XboxTextureGuestBacking::destroy_host_resources`] never waits for a 32 MiB CPU copy.
pub(super) struct BatchUploadGuard {
    backing: Arc<XboxTextureGuestBacking>,
}

impl Drop for BatchUploadGuard {
    fn drop(&mut self) {
        let (lock, cvar) = &self.backing.batch_gate;
        let mut gate = lock.lock().unwrap_or_else(|p| p.into_inner());
        gate.active_batches = gate.active_batches.saturating_sub(1);
        if gate.active_batches == 0 && gate.destroyed {
            cvar.notify_all();
        }
    }
}

/// Guest UMA backing metadata and deadlock-free asynchronous staging-upload state for an Xbox
/// placed or committed color texture.
pub(crate) struct XboxTextureGuestBacking {
    pub(crate) base_addr: usize,
    pub(crate) layout: XboxTextureLayout,
    pub(crate) query: VirtualAllocationQueryCallback,
    pub(crate) memory_pinner: Option<Arc<dyn GuestMemoryPinner>>,
    pub(crate) guest_dxgi_format: DXGI_FORMAT,
    pub(crate) host_format: Format,
    pub(crate) tex_id: TextureId,
    pub(crate) map_count: AtomicU32,
    pub(crate) ever_mapped: AtomicBool,
    upload_count: AtomicU32,
    clean_submit_streak: AtomicU32,
    has_pending: AtomicBool,
    may_wait: AtomicBool,
    watch: OnceLock<super::super::upload_watch::Watch>,
    /// No descriptor refers to the texture.
    unreferred: AtomicBool,
    /// A DirectStorage completion wrote into this backing's guest VA range since the last scan.
    ///
    /// Forces content hash/baseline re-verification on the next upload check even when the
    /// committed readable prefix length did not grow.
    dstorage_dirty: AtomicBool,
    tracker_binding: OnceLock<Arc<TrackerBinding>>,
    /// Optional weak sink linking placed/committed Xbox textures back to the owning
    /// [`super::super::UploadTracker`]'s batched first-upload queue for deferred `Unmap` uploads.
    unmap_sink: OnceLock<super::super::upload::UnmapUploadSink>,
    destroyed: AtomicBool,
    /// Coordinates [`super::TextureUploadBatch`] recording/submission against
    /// [`Self::destroy_host_resources`] without holding any mutex across `HostGpu` calls or
    /// blocking destruction on a staging memcpy.
    ///
    /// Lock order: `batch_gate.0` is a strict leaf mutex (never held across another lock or host
    /// call). The logical active-batch wait (`active_batches > 0`) sits after
    /// `XboxTextureStagingReaper::first_upload_order()` and before `upload_state`,
    /// `reaper.submit_order`, and `reaper.state`; `destroy_host_resources` holds no locks while
    /// waiting on `batch_gate.1`.
    batch_gate: (Mutex<BatchGateState>, Condvar),
    #[cfg(test)]
    detile_count: AtomicUsize,
    tracked_states: Mutex<Vec<GpuResourceState>>,
    reaper: Arc<XboxTextureStagingReaper>,
    pub(in super::super) upload_state: Mutex<XboxTextureUploadState>,
    /// The buffer the last linear snapshot or baseline left over, for the next snapshot.
    spare: Mutex<Option<(SpareBytes, Instant)>>,
    /// Submission window in which a descriptor reference last compared the content.
    checked_in: AtomicU64,
    /// Another reference came in that window; the next submission compares once more.
    recheck_queued: AtomicBool,
    /// Shaders or passes can write the host texture.
    gpu_writable: AtomicBool,
    /// Its guest range was not readable when the descriptor was written, and has not been read
    /// since.
    unreadable_since_creation: AtomicBool,
    /// Where the texture stands on the first-upload list.
    first_upload: AtomicU8,
    telemetry: Option<Arc<InlineTextureResidencyTelemetry>>,
}

impl XboxTextureGuestBacking {
    #[cfg(test)]
    pub(crate) fn new(
        base_addr: usize,
        layout: XboxTextureLayout,
        query: VirtualAllocationQueryCallback,
        guest_dxgi_format: DXGI_FORMAT,
        host_format: Format,
        tex_id: TextureId,
        initial_state: GpuResourceState,
    ) -> Self {
        Self::new_with_reaper(
            base_addr,
            layout,
            query,
            guest_dxgi_format,
            host_format,
            tex_id,
            initial_state,
            Arc::new(XboxTextureStagingReaper::new_standalone()),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_with_reaper(
        base_addr: usize,
        layout: XboxTextureLayout,
        query: VirtualAllocationQueryCallback,
        guest_dxgi_format: DXGI_FORMAT,
        host_format: Format,
        tex_id: TextureId,
        initial_state: GpuResourceState,
        reaper: Arc<XboxTextureStagingReaper>,
    ) -> Self {
        let count = layout.subresources.len();
        Self {
            base_addr,
            layout,
            query,
            memory_pinner: None,
            guest_dxgi_format,
            host_format,
            tex_id,
            map_count: AtomicU32::new(0),
            ever_mapped: AtomicBool::new(false),
            upload_count: AtomicU32::new(0),
            clean_submit_streak: AtomicU32::new(0),
            has_pending: AtomicBool::new(false),
            may_wait: AtomicBool::new(false),
            watch: OnceLock::new(),
            unreferred: AtomicBool::new(false),
            dstorage_dirty: AtomicBool::new(false),
            tracker_binding: OnceLock::new(),
            unmap_sink: OnceLock::new(),
            destroyed: AtomicBool::new(false),
            batch_gate: (Mutex::new(BatchGateState::default()), Condvar::new()),
            #[cfg(test)]
            detile_count: AtomicUsize::new(0),
            tracked_states: Mutex::new(vec![initial_state; count]),
            reaper,
            upload_state: Mutex::new(XboxTextureUploadState::default()),
            spare: Mutex::new(None),
            checked_in: AtomicU64::new(u64::MAX),
            recheck_queued: AtomicBool::new(false),
            gpu_writable: AtomicBool::new(false),
            unreadable_since_creation: AtomicBool::new(false),
            first_upload: AtomicU8::new(FIRST_UPLOAD_NONE),
            telemetry: None,
        }
    }

    /// Count skipped and deferred uploads in `telemetry`.
    #[must_use]
    pub(crate) fn with_telemetry(
        mut self,
        telemetry: Arc<InlineTextureResidencyTelemetry>,
    ) -> Self {
        self.telemetry = Some(telemetry);
        self
    }

    /// Whether a descriptor reference in submission window `window` should compare now. A second
    /// reference in the same window returns `false`.
    pub(crate) fn first_reference_in(&self, window: u64) -> bool {
        self.checked_in.swap(window, Ordering::AcqRel) != window
    }

    /// `true` when the caller has to queue this backing for the next submission.
    pub(crate) fn queue_recheck(&self) -> bool {
        let queue = !self.recheck_queued.swap(true, Ordering::AcqRel);
        if queue && let Some(telemetry) = self.telemetry.as_ref() {
            telemetry.record_reupload_deferred();
        }
        queue
    }

    /// An upload failed for a caller that goes on either way. The texture keeps its old content,
    /// so the failure is counted, and the first of each kind is reported.
    pub(crate) fn count_upload_failure(&self, error: &GpuError) {
        if let Some(telemetry) = self.telemetry.as_ref() {
            telemetry.record_reupload_failed();
        }
        report_upload_failure(error);
    }

    pub(crate) fn mark_gpu_writable(&self) {
        self.gpu_writable.store(true, Ordering::Release);
    }

    pub(crate) fn gpu_writable(&self) -> bool {
        self.gpu_writable.load(Ordering::Acquire)
    }

    pub(super) fn never_uploaded(&self) -> bool {
        self.upload_count.load(Ordering::Acquire) == 0
    }

    /// Like [`Self::queue_recheck`], for an upload that a shortage refused.
    pub(crate) fn queue_retry(&self) -> bool {
        !self.recheck_queued.swap(true, Ordering::AcqRel)
    }

    pub(crate) fn recheck_taken(&self) {
        self.recheck_queued.store(false, Ordering::Release);
    }

    /// Count a texture whose guest range cannot be read when its descriptor is written. A later
    /// successful pin counts it as readable.
    pub(crate) fn note_creation_readability(&self) {
        if self.has_readable_guest_bytes() {
            return;
        }
        self.unreadable_since_creation
            .store(true, Ordering::Relaxed);
        if let Some(telemetry) = self.telemetry.as_ref() {
            telemetry.record_unreadable_created(self.layout.total_size as u64);
        }
    }

    fn note_readable(&self) {
        if self.unreadable_since_creation.load(Ordering::Relaxed)
            && self
                .unreadable_since_creation
                .swap(false, Ordering::Relaxed)
            && let Some(telemetry) = self.telemetry.as_ref()
        {
            telemetry.record_readable_later(self.layout.total_size as u64);
        }
    }

    /// A batch that is preparing or submitting this texture keeps its mark, so a concurrent
    /// reference waits for it.
    pub(crate) fn mark_first_upload_queued(&self) {
        let _ = self.first_upload.compare_exchange(
            FIRST_UPLOAD_NONE,
            FIRST_UPLOAD_QUEUED,
            Ordering::SeqCst,
            Ordering::SeqCst,
        );
    }

    /// Never uploaded, with subresources still to come, or freshly written by DirectStorage.
    /// A descriptor reference lists such a texture without comparing it first.
    pub(crate) fn awaits_content(&self) -> bool {
        self.upload_count.load(Ordering::Acquire) == 0
            || self.has_pending_unpopulated()
            || self.dstorage_dirty.load(Ordering::Acquire)
    }

    /// Mark this backing as having received a DirectStorage write overlapping its guest VA range.
    ///
    /// Resets `clean_submit_streak` so it leaves cold queues immediately.
    #[inline]
    pub(crate) fn mark_dstorage_dirty(&self) {
        self.dstorage_dirty.store(true, Ordering::Release);
        self.record_dirty_upload();
    }

    /// Return `true` when DirectStorage reported a write into this backing since its last scan.
    #[inline]
    pub(crate) fn is_dstorage_dirty(&self) -> bool {
        self.dstorage_dirty.load(Ordering::Acquire)
    }

    /// [`Self::upload_dirty_subresources`] for a backing on the list.
    pub(crate) fn prepare_late_upload(
        self: &Arc<Self>,
        host: &Arc<dyn HostGpu>,
    ) -> GpuResult<Option<PreparedTextureUpload>> {
        // The same order against `destroy_host_resources` as in `prepare_first_upload`.
        self.first_upload
            .store(FIRST_UPLOAD_RUNNING, Ordering::SeqCst);
        if self.destroyed.load(Ordering::SeqCst) {
            self.dstorage_dirty.store(false, Ordering::Release);
            return Ok(None);
        }
        self.prepare_dirty_upload(host, true, None)
    }

    /// Attach the owning `UploadTracker`'s deferred `Unmap` batch queue (called once at
    /// registration when the tracker is bound to a live host).
    #[inline]
    pub(in super::super) fn attach_unmap_sink(&self, sink: super::super::upload::UnmapUploadSink) {
        let _ = self.unmap_sink.set(sink);
    }

    /// Queue `targets` onto the owning `UploadTracker`'s batched upload list.
    ///
    /// Returns `Ok(())` when the upload was queued (or skipped because the backing is already
    /// destroyed), or `Err(targets)` when no live bound `UploadTracker` is attached so the caller
    /// can fall back to synchronous upload.
    pub(crate) fn try_queue_unmap_upload(
        self: &Arc<Self>,
        targets: Vec<usize>,
    ) -> Result<(), Vec<usize>> {
        if self.destroyed.load(Ordering::Acquire) {
            return Ok(());
        }
        let Some(sink) = self.unmap_sink.get() else {
            return Err(targets);
        };
        sink.queue_unmap(self, targets)
    }

    /// [`Self::upload_subresources`] for a deferred `Resource::Unmap` entry on the shared batch
    /// upload list.
    pub(crate) fn prepare_unmap_upload(
        self: &Arc<Self>,
        host: &Arc<dyn HostGpu>,
        targets: &[usize],
        owner_resource: Option<Arc<super::super::ResourceInner>>,
    ) -> GpuResult<Option<PreparedTextureUpload>> {
        // The same order against `destroy_host_resources` as in `prepare_first_upload`.
        self.first_upload
            .store(FIRST_UPLOAD_RUNNING, Ordering::SeqCst);
        if self.destroyed.load(Ordering::SeqCst) {
            return Ok(None);
        }
        self.prepare_upload_from_subs(host, targets, None, false, owner_resource)
    }

    #[cfg(test)]
    pub(crate) fn set_first_upload_running_for_test(&self) {
        self.first_upload
            .store(FIRST_UPLOAD_RUNNING, Ordering::SeqCst);
    }

    /// The content has not been read yet; the coming upload takes whatever guest memory holds.
    pub(crate) fn first_upload_queued(&self) -> bool {
        self.first_upload.load(Ordering::SeqCst) == FIRST_UPLOAD_QUEUED
    }

    pub(crate) fn first_upload_running(&self) -> bool {
        self.first_upload.load(Ordering::SeqCst) == FIRST_UPLOAD_RUNNING
    }

    pub(crate) fn first_upload_done(&self) {
        self.first_upload.store(FIRST_UPLOAD_NONE, Ordering::SeqCst);
    }

    /// Attach a [`GuestMemoryPinner`] that pins `[base_addr .. base_addr + readable_len)` across
    /// every guest-RAM scan, baseline comparison, snapshot capture, and detile pass (`#1070`).
    #[must_use]
    pub(crate) fn with_memory_pinner(
        mut self,
        memory_pinner: Option<Arc<dyn GuestMemoryPinner>>,
    ) -> Self {
        self.memory_pinner = memory_pinner;
        self
    }

    /// A zeroed retained CPU baseline counted on this backing's reaper.
    fn new_baseline(&self, len: usize) -> TrackedBytes {
        TrackedBytes::zeroed(len, self.reaper.baselines(), self.layout.is_tiled())
    }

    fn spare(&self) -> std::sync::MutexGuard<'_, Option<(SpareBytes, Instant)>> {
        self.spare.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// An empty buffer of at least `len` bytes capacity: the spare one when it is large enough.
    fn snapshot_buffer(&self, len: usize) -> Vec<u8> {
        let spare = self.spare().take().map(|(spare, _)| spare.take());
        match spare {
            Some(buffer) if buffer.capacity() >= len => buffer,
            _ => {
                frame_cost::add_upload_fresh_buffer();
                Vec::with_capacity(len)
            }
        }
    }

    /// Keep `buffer` for the next snapshot, within the device's limit.
    fn recycle(&self, buffer: Vec<u8>) {
        let mut spare = self.spare();
        // Give the old one back first, so that it does not count against the limit.
        *spare = None;
        *spare =
            SpareBytes::keep(buffer, self.reaper.baselines()).map(|spare| (spare, Instant::now()));
    }

    /// Address of the spare snapshot buffer this texture holds.
    #[cfg(test)]
    pub(crate) fn spare_address(&self) -> Option<usize> {
        self.spare().as_ref().map(|(spare, _)| spare.address())
    }

    /// Pretend the spare snapshot buffer was last used `by` earlier.
    #[cfg(test)]
    pub(crate) fn age_spare(&self, by: Duration) {
        if let Some((_, used)) = self.spare().as_mut() {
            *used = used.checked_sub(by).expect("uptime");
        }
    }

    /// Attach the owning [`super::super::UploadTracker`] slot binding (called once at
    /// registration).
    #[inline]
    pub(crate) fn attach_tracker_binding(&self, binding: &Arc<TrackerBinding>) {
        let _ = self.tracker_binding.set(Arc::clone(binding));
    }

    /// Return the owning [`super::super::UploadTracker`] slot binding, if registered.
    #[inline]
    pub(crate) fn tracker_binding(&self) -> Option<&Arc<TrackerBinding>> {
        self.tracker_binding.get()
    }

    /// Notify the owning [`super::super::UploadTracker`] to re-evaluate this backing's bucket.
    #[inline]
    pub(crate) fn notify_tracker_reclassify(&self) {
        if let Some(binding) = self.tracker_binding.get() {
            binding.notify_reclassify();
        }
    }

    /// Notify the owning [`super::super::UploadTracker`] to remove this backing's slot in O(1).
    #[inline]
    pub(crate) fn notify_tracker_remove(&self) {
        if let Some(binding) = self.tracker_binding.get() {
            binding.notify_remove();
        }
    }

    /// Estimated guest bytes covered by still-unpopulated tiled subresources.
    pub(crate) fn pending_scan_bytes(&self) -> u64 {
        if !self.has_pending.load(Ordering::Acquire) {
            return 0;
        }
        let st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
        st.pending_unpopulated
            .iter()
            .filter_map(|&idx| self.layout.subresources.get(idx))
            .fold(0u64, |acc, sub| acc.saturating_add(sub.size as u64))
    }

    /// Estimated guest bytes to be scanned/prepared for this texture during a flush pass
    /// (used to threshold bounded parallel preparation without acquiring host resources).
    pub(crate) fn estimated_prepare_bytes(&self) -> u64 {
        if self.layout.is_tiled()
            && !self.ever_mapped.load(Ordering::Acquire)
            && self.map_count.load(Ordering::Acquire) == 0
            && self.has_pending.load(Ordering::Acquire)
        {
            self.pending_scan_bytes()
        } else {
            self.layout.total_size as u64
        }
    }

    #[cfg(test)]
    pub(crate) fn has_last_flushed(&self) -> bool {
        let st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
        st.last_flushed.is_some() || st.raw_tiled_baseline.is_some()
    }

    #[cfg(test)]
    pub(crate) fn has_raw_tiled_baseline(&self) -> bool {
        self.upload_state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .raw_tiled_baseline
            .is_some()
    }

    #[cfg(test)]
    pub(crate) fn has_detiled_last_flushed(&self) -> bool {
        self.upload_state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .last_flushed
            .is_some()
    }

    #[cfg(test)]
    pub(crate) fn mark_pending_for_test(&self, subs: Vec<usize>) {
        let has = !subs.is_empty();
        {
            let mut st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
            st.pending_unpopulated = subs;
            self.has_pending.store(has, Ordering::Release);
        }
        self.notify_tracker_reclassify();
    }

    #[cfg(test)]
    pub(crate) fn detile_count(&self) -> usize {
        self.detile_count.load(Ordering::Acquire)
    }

    /// Return the shared staging reaper attached to this backing.
    #[inline]
    pub(crate) fn reaper(&self) -> &Arc<XboxTextureStagingReaper> {
        &self.reaper
    }

    /// Return `true` once the owning host texture is destroyed or marked torn down.
    pub(crate) fn is_destroyed(&self) -> bool {
        self.destroyed.load(Ordering::Acquire)
    }

    /// Return `true` when this tiled backing still has unpopulated subresources awaiting upload.
    #[inline]
    pub(crate) fn has_pending_unpopulated(&self) -> bool {
        self.has_pending.load(Ordering::Acquire)
    }

    /// Return the number of consecutive clean dirty-subresource compares since the last upload
    /// or `Map`/`Unmap`.
    #[inline]
    pub(crate) fn clean_submit_streak(&self) -> u32 {
        self.clean_submit_streak.load(Ordering::Acquire)
    }

    /// Record a completed clean dirty-subresource compare (saturating at `u32::MAX`) and return
    /// the updated streak.
    #[inline]
    pub(crate) fn record_clean_scan(&self) -> u32 {
        let new_streak = match self.clean_submit_streak.try_update(
            Ordering::AcqRel,
            Ordering::Acquire,
            |streak| streak.checked_add(1),
        ) {
            Ok(prev) => prev.saturating_add(1),
            Err(cur) => cur,
        };
        let mut spare = self.spare();
        if spare
            .as_ref()
            .is_some_and(|(_, used)| used.elapsed() >= SPARE_IDLE)
        {
            *spare = None;
        }
        new_streak
    }

    /// Reset the clean-scan streak so the backing remains on the hot every-submit scan path,
    /// returning the previous streak.
    #[inline]
    pub(crate) fn record_dirty_upload(&self) -> u32 {
        self.clean_submit_streak.swap(0, Ordering::AcqRel)
    }

    /// Record a completed staging upload (saturating at `u32::MAX`).
    #[inline]
    fn record_completed_upload(&self) {
        let _ = self
            .upload_count
            .try_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                count.checked_add(1)
            });
    }

    /// Return `true` when this backing has been dynamically updated (either `Map()` was called
    /// or more than one upload submission completed after creation).
    #[inline]
    pub(crate) fn is_dynamic(&self) -> bool {
        self.ever_mapped.load(Ordering::Acquire) || self.upload_count.load(Ordering::Acquire) >= 2
    }

    /// Return the clean-submit streak threshold before cold round-robin demotion for this backing.
    #[inline]
    pub(crate) fn cold_streak_threshold(&self) -> u32 {
        if self.is_dynamic() {
            DYNAMIC_XBOX_TEXTURE_COLD_STREAK_THRESHOLD
        } else {
            LINEAR_COLD_STREAK_THRESHOLD
        }
    }

    /// Enter the recording/submission exclusion section for this backing, returning `None` if
    /// destruction has already begun.
    pub(super) fn try_enter_batch(self: &Arc<Self>) -> Option<BatchUploadGuard> {
        let (lock, _) = &self.batch_gate;
        let mut gate = lock.lock().unwrap_or_else(|p| p.into_inner());
        if gate.destroyed || self.destroyed.load(Ordering::Acquire) {
            return None;
        }
        gate.active_batches = gate.active_batches.checked_add(1)?;
        Some(BatchUploadGuard {
            backing: Arc::clone(self),
        })
    }

    /// Mark this backing destroyed so weak tracker entries never issue uploads against it.
    pub(crate) fn mark_destroyed(&self) {
        {
            let (lock, _) = &self.batch_gate;
            let mut gate = lock.lock().unwrap_or_else(|p| p.into_inner());
            gate.destroyed = true;
        }
        {
            let _st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
            self.destroyed.store(true, Ordering::SeqCst);
            self.has_pending.store(false, Ordering::Release);
        }
        self.leave_watch();
        self.notify_tracker_remove();
    }

    /// Return `(width, height)` of subresource 0 for trace diagnostics.
    pub(crate) fn trace_dims(&self) -> (u32, u32) {
        self.layout
            .subresources
            .first()
            .map_or((0, 0), |s| (s.width, s.height))
    }

    /// Return the currently tracked state for `subresource`, if in range.
    pub(crate) fn tracked_state(&self, subresource: usize) -> Option<GpuResourceState> {
        self.tracked_states
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(subresource)
            .copied()
    }

    /// Update the tracked host resource state after a command-list transition barrier.
    pub(crate) fn update_tracked_state_range(
        &self,
        subresource_opt: Option<u32>,
        after: GpuResourceState,
    ) {
        let mut states = self
            .tracked_states
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        match subresource_opt {
            None => states.fill(after),
            Some(sub) => {
                if let Some(slot) = states.get_mut(sub as usize) {
                    *slot = after;
                }
            }
        }
    }

    /// Return the safe contiguous committed readable guest byte length (up to `layout.total_size`).
    ///
    /// Linear textures require the full range; tiled textures allow a shorter prefix so
    /// trailing tile-alignment padding past an allocation boundary never drops valid data or
    /// causes out-of-bounds reads.
    pub(crate) fn readable_guest_len(&self) -> usize {
        if self.base_addr == 0 || self.layout.total_size == 0 {
            return 0;
        }
        if self.layout.is_tiled() {
            committed_readable_prefix_len(
                &self.query,
                self.base_addr as u64,
                self.layout.total_size as u64,
            )
        } else if is_committed_readable_guest_range(
            &self.query,
            self.base_addr as u64,
            self.layout.total_size as u64,
        ) {
            self.layout.total_size
        } else {
            0
        }
    }

    /// Pin `[self.base_addr .. self.base_addr + initial_len)` via `self.memory_pinner` (when
    /// wired) and re-verify [`Self::readable_guest_len`] strictly under the active pin (`#1070`).
    ///
    /// Uses [`GuestMemoryPinner::query_and_pin_readable_runs`] to query and pin in a single lock
    /// acquisition whenever supported, falling back to separate query + pin + verify walks
    /// otherwise. Fails closed cleanly (`None`) if `initial_len == 0`, `pin_readable` returns
    /// `None` (e.g. uncommitted `MEM_RESERVE` page), or post-pin readability shrinks to `0`.
    /// Callers MUST hold the returned pin strictly across guest-RAM reads/detiles and drop it
    /// BEFORE any host Vulkan staging/submission calls.
    pub(crate) fn pin_readable_guest_len(
        &self,
    ) -> Option<(usize, Option<Box<dyn GuestMemoryPin>>)> {
        let _cost = crate::frame_cost::scope(crate::frame_cost::Category::TexturePinScan);
        if self.base_addr == 0 || self.layout.total_size == 0 {
            return None;
        }
        if let Some(pinner) = self.memory_pinner.as_ref() {
            let max_span = self.layout.total_size.min(isize::MAX as usize);
            if let Some(range_end) = self.base_addr.checked_add(max_span)
                && let Some(batched) = pinner.query_and_pin_readable_runs(
                    self.base_addr,
                    range_end,
                    self.base_addr,
                    1,
                    MAX_COMMITTED_RUN_STEPS,
                )
            {
                if batched.is_empty() {
                    return None;
                }
                if !self.layout.is_tiled() {
                    if batched.len() == 1 {
                        let (sub_addr, sub_bytes, pin) = batched.into_iter().next()?;
                        if sub_addr == self.base_addr && sub_bytes == self.layout.total_size {
                            self.note_readable();
                            return Some((sub_bytes, Some(pin)));
                        }
                    }
                } else if let Some((sub_addr, sub_bytes, pin)) = batched.into_iter().next() {
                    let clamped = sub_bytes.min(self.layout.total_size);
                    if sub_addr == self.base_addr && clamped > 0 {
                        self.note_readable();
                        return Some((clamped, Some(pin)));
                    }
                }
                // Non-coalesced, truncated, or leading-hole batched result: drop those pins and
                // fall through to the query + pin_readable + re-verify path below.
            }
        }
        let initial_len = self.readable_guest_len();
        if initial_len == 0 {
            return None;
        }
        if let Some(pinner) = self.memory_pinner.as_ref() {
            let pin = pinner.pin_readable(self.base_addr, initial_len)?;
            let verified_len = self.readable_guest_len().min(initial_len);
            if verified_len == 0 {
                drop(pin);
                return None;
            }
            self.note_readable();
            Some((verified_len, Some(pin)))
        } else {
            self.note_readable();
            Some((initial_len, None))
        }
    }

    /// Return `true` if any committed readable guest byte exists inside `0..layout.total_size`.
    ///
    /// For tiled textures, walks past uncommitted holes (e.g. uncommitted mip 0 with committed
    /// lower mips) without allocating.
    pub(crate) fn has_readable_guest_bytes(&self) -> bool {
        if self.base_addr == 0 || self.layout.total_size == 0 {
            return false;
        }
        if self.layout.is_tiled() {
            has_any_committed_readable_guest_byte(
                &self.query,
                self.base_addr as u64,
                self.layout.total_size as u64,
            )
        } else {
            is_committed_readable_guest_range(
                &self.query,
                self.base_addr as u64,
                self.layout.total_size as u64,
            )
        }
    }

    /// Collect committed readable guest byte runs (zero-allocation [`CommittedReadableRuns::Contiguous`]
    /// fast path for contiguous, prefix-only, or linear textures).
    pub(crate) fn readable_guest_runs(&self) -> CommittedReadableRuns {
        if self.base_addr == 0 || self.layout.total_size == 0 {
            return CommittedReadableRuns::Contiguous(0);
        }
        if self.layout.is_tiled() {
            committed_readable_runs(
                &self.query,
                self.base_addr as u64,
                self.layout.total_size as u64,
            )
        } else if is_committed_readable_guest_range(
            &self.query,
            self.base_addr as u64,
            self.layout.total_size as u64,
        ) {
            CommittedReadableRuns::Contiguous(self.layout.total_size)
        } else {
            CommittedReadableRuns::Contiguous(0)
        }
    }

    /// Pin all committed readable guest byte runs (zero-allocation single pin for contiguous and
    /// prefix-only textures; per-run pin for non-contiguous tiled textures) strictly before
    /// returning any borrowable byte view (`#1070`, `#1343`).
    ///
    /// Uses [`GuestMemoryPinner::query_and_pin_readable_runs`] to query and pin in a single lock
    /// acquisition whenever supported, falling back to separate query + pin + verify walks
    /// otherwise.
    pub(crate) fn pin_readable_guest_bytes(&self) -> Option<PinnedGuestBytes> {
        let _cost = crate::frame_cost::scope(crate::frame_cost::Category::TexturePinScan);
        if self.base_addr == 0 || self.layout.total_size == 0 {
            return None;
        }
        if let Some(pinner) = self.memory_pinner.as_ref() {
            let max_span = self.layout.total_size.min(isize::MAX as usize);
            if let Some(range_end) = self.base_addr.checked_add(max_span)
                && let Some(batched) = pinner.query_and_pin_readable_runs(
                    self.base_addr,
                    range_end,
                    self.base_addr,
                    1,
                    MAX_COMMITTED_RUN_STEPS,
                )
            {
                return self.finish_batched_pinned_runs(batched);
            }
        }
        match self.readable_guest_runs() {
            CommittedReadableRuns::Contiguous(0) => None,
            CommittedReadableRuns::Contiguous(initial_len) => {
                let Some(pinner) = self.memory_pinner.as_ref() else {
                    self.note_readable();
                    return Some(PinnedGuestBytes::contiguous(
                        self.base_addr,
                        initial_len,
                        None,
                    ));
                };
                let pin = pinner.pin_readable(self.base_addr, initial_len)?;
                if !self.layout.is_tiled() {
                    let verified_len = self.readable_guest_len().min(initial_len);
                    if verified_len == 0 {
                        drop(pin);
                        return None;
                    }
                    self.note_readable();
                    return Some(PinnedGuestBytes::contiguous(
                        self.base_addr,
                        verified_len,
                        Some(pin),
                    ));
                }
                match committed_readable_runs(
                    &self.query,
                    self.base_addr as u64,
                    initial_len as u64,
                ) {
                    CommittedReadableRuns::Contiguous(0) => {
                        drop(pin);
                        None
                    }
                    CommittedReadableRuns::Contiguous(verified_len) => {
                        self.note_readable();
                        Some(PinnedGuestBytes::contiguous(
                            self.base_addr,
                            verified_len.min(initial_len),
                            Some(pin),
                        ))
                    }
                    CommittedReadableRuns::Sparse(runs) => {
                        self.note_readable();
                        Some(PinnedGuestBytes::sparse_single_pin(
                            self.base_addr,
                            self.layout.total_size,
                            runs,
                            Some(pin),
                        ))
                    }
                }
            }
            CommittedReadableRuns::Sparse(initial_runs) => {
                self.pin_and_verify_sparse_runs(initial_runs)
            }
        }
    }

    fn finish_batched_pinned_runs(
        &self,
        batched: Vec<crate::exports::PinnedReadableRun>,
    ) -> Option<PinnedGuestBytes> {
        if batched.is_empty() {
            return None;
        }
        let total_len = self.layout.total_size;
        if !self.layout.is_tiled() {
            if batched.len() != 1 {
                return None;
            }
            let (sub_addr, sub_bytes, pin) = batched.into_iter().next()?;
            if sub_addr != self.base_addr || sub_bytes != total_len {
                return None;
            }
            self.note_readable();
            return Some(PinnedGuestBytes::contiguous(
                self.base_addr,
                sub_bytes,
                Some(pin),
            ));
        }
        if batched.len() == 1 && batched[0].0 == self.base_addr {
            let (_, sub_bytes, pin) = batched.into_iter().next()?;
            let clamped = sub_bytes.min(total_len);
            if clamped == 0 {
                return None;
            }
            self.note_readable();
            return Some(PinnedGuestBytes::contiguous(
                self.base_addr,
                clamped,
                Some(pin),
            ));
        }
        let mut runs: Vec<Range<usize>> = Vec::with_capacity(batched.len());
        let mut pins: Vec<Box<dyn GuestMemoryPin>> = Vec::with_capacity(batched.len());
        for (sub_addr, sub_bytes, pin) in batched {
            if sub_bytes == 0 || sub_addr < self.base_addr {
                continue;
            }
            let rel_start = sub_addr - self.base_addr;
            if rel_start >= total_len {
                continue;
            }
            let rel_end = rel_start.saturating_add(sub_bytes).min(total_len);
            if rel_start >= rel_end {
                continue;
            }
            if let Some(last) = runs.last_mut() {
                if rel_start < last.end {
                    // Reject unsorted or overlapping runs from an untrusted pinner so
                    // `PinnedGuestBytes` keeps its strictly sorted, disjoint, non-adjacent
                    // invariant.
                    return None;
                }
                if last.end == rel_start {
                    last.end = rel_end;
                } else {
                    runs.push(rel_start..rel_end);
                }
            } else {
                runs.push(rel_start..rel_end);
            }
            pins.push(pin);
        }
        if runs.is_empty() {
            return None;
        }
        self.note_readable();
        Some(PinnedGuestBytes::sparse_many_pins(
            self.base_addr,
            total_len,
            runs,
            pins,
        ))
    }

    fn pin_and_verify_sparse_runs(
        &self,
        initial_runs: Vec<Range<usize>>,
    ) -> Option<PinnedGuestBytes> {
        let total_len = self.layout.total_size;
        let Some(pinner) = self.memory_pinner.as_ref() else {
            self.note_readable();
            return Some(PinnedGuestBytes::sparse_many_pins(
                self.base_addr,
                total_len,
                initial_runs,
                Vec::new(),
            ));
        };
        let mut pins = Vec::with_capacity(initial_runs.len());
        let mut pinned_runs = Vec::with_capacity(initial_runs.len());
        for run in initial_runs {
            let Some(run_addr) = self.base_addr.checked_add(run.start) else {
                continue;
            };
            if let Some(pin) = pinner.pin_readable(run_addr, run.len()) {
                pins.push(pin);
                pinned_runs.push(run);
            }
        }
        if pinned_runs.is_empty() {
            return None;
        }
        // Re-verify STRICTLY under the active pins that every pinned run (or its clamped readable
        // sub-range) is STILL committed and readable before constructing any `&[u8]` slice (`#1070`).
        let mut verified = Vec::with_capacity(pinned_runs.len());
        for run in pinned_runs {
            collect_committed_readable_runs_in(
                &self.query,
                self.base_addr as u64,
                &run,
                &mut verified,
            );
        }
        if verified.is_empty() {
            drop(pins);
            return None;
        }
        self.note_readable();
        Some(PinnedGuestBytes::sparse_many_pins(
            self.base_addr,
            total_len,
            verified,
            pins,
        ))
    }

    fn subresource_has_nonzero_guest(&self, guest_bytes: &GuestBytes<'_>, sub_idx: usize) -> bool {
        if let Some(s) = guest_bytes.as_contiguous() {
            return self.subresource_has_nonzero(s, sub_idx);
        }
        let Some(sub) = self.layout.subresources.get(sub_idx) else {
            return false;
        };
        let Some(mode) = self.layout.swizzle_mode else {
            return false;
        };
        let width_el = sub.row_bytes / self.layout.block_bytes;
        if !self.layout.is_3d
            && !sub.in_mip_tail
            && width_el == sub.padded_width
            && sub.rows == sub.padded_height
            && let Some(end) = sub.offset.checked_add(sub.size)
        {
            return guest_bytes.has_any_nonzero_in(&(sub.offset..end));
        }
        let total_len = guest_bytes.total_len();
        if self.layout.is_3d {
            let params = DetileParams3d {
                mode,
                elem_bytes: self.layout.block_bytes,
                width_el,
                height_el: sub.rows,
                depth: sub.depth,
                padded_width_el: sub.padded_width,
                slice_stride: sub.slice_stride,
                macro_block_offset: sub.macro_block_offset,
                tail_coord_x: sub.mip_tail_coord_x,
                tail_coord_y: sub.mip_tail_coord_y,
                tail_coord_z: sub.mip_tail_coord_z,
            };
            if let Some(cover) = covering_byte_range_3d(params, total_len) {
                if !guest_bytes.has_any_nonzero_in(&cover) {
                    return false;
                }
                if let Some(slice) = guest_bytes.single_slice_for(&cover) {
                    let rebased = DetileParams3d {
                        macro_block_offset: 0,
                        ..params
                    };
                    return subresource_has_nonzero_3d(rebased, slice);
                }
            }
            match guest_bytes.sparse_runs() {
                Some(runs) => subresource_has_nonzero_3d_sparse(params, runs),
                None => false,
            }
        } else {
            let params = DetileParams2d {
                mode,
                elem_bytes: self.layout.block_bytes,
                width_el,
                height_el: sub.rows,
                padded_width_el: sub.padded_width,
                base_offset: sub.offset,
                tail_coord_x: sub.mip_tail_coord_x,
                tail_coord_y: sub.mip_tail_coord_y,
            };
            if let Some(cover) = covering_byte_range_2d(params, total_len) {
                if !guest_bytes.has_any_nonzero_in(&cover) {
                    return false;
                }
                if let Some(slice) = guest_bytes.single_slice_for(&cover) {
                    let rebased = DetileParams2d {
                        base_offset: 0,
                        ..params
                    };
                    return subresource_has_nonzero_2d(rebased, slice);
                }
            }
            match guest_bytes.sparse_runs() {
                Some(runs) => subresource_has_nonzero_2d_sparse(params, runs),
                None => false,
            }
        }
    }

    pub(in super::super) fn subresource_has_nonzero(
        &self,
        guest_bytes: &[u8],
        sub_idx: usize,
    ) -> bool {
        let Some(sub) = self.layout.subresources.get(sub_idx) else {
            return false;
        };
        if let Some(mode) = self.layout.swizzle_mode {
            let width_el = sub.row_bytes / self.layout.block_bytes;
            if !self.layout.is_3d
                && !sub.in_mip_tail
                && width_el == sub.padded_width
                && sub.rows == sub.padded_height
                && let Some(end) = sub.offset.checked_add(sub.size)
                && end <= guest_bytes.len()
            {
                return has_any_nonzero_byte(&guest_bytes[sub.offset..end]);
            }
            if self.layout.is_3d {
                let params = DetileParams3d {
                    mode,
                    elem_bytes: self.layout.block_bytes,
                    width_el,
                    height_el: sub.rows,
                    depth: sub.depth,
                    padded_width_el: sub.padded_width,
                    slice_stride: sub.slice_stride,
                    macro_block_offset: sub.macro_block_offset,
                    tail_coord_x: sub.mip_tail_coord_x,
                    tail_coord_y: sub.mip_tail_coord_y,
                    tail_coord_z: sub.mip_tail_coord_z,
                };
                if let Some(cover) = covering_byte_range_3d(params, guest_bytes.len())
                    && !has_any_nonzero_byte(&guest_bytes[cover])
                {
                    return false;
                }
                subresource_has_nonzero_3d(params, guest_bytes)
            } else {
                let params = DetileParams2d {
                    mode,
                    elem_bytes: self.layout.block_bytes,
                    width_el,
                    height_el: sub.rows,
                    padded_width_el: sub.padded_width,
                    base_offset: sub.offset,
                    tail_coord_x: sub.mip_tail_coord_x,
                    tail_coord_y: sub.mip_tail_coord_y,
                };
                if let Some(cover) = covering_byte_range_2d(params, guest_bytes.len())
                    && !has_any_nonzero_byte(&guest_bytes[cover])
                {
                    return false;
                }
                subresource_has_nonzero_2d(params, guest_bytes)
            }
        } else {
            let end = sub.offset.saturating_add(sub.size);
            if end > guest_bytes.len() {
                return false;
            }
            has_any_nonzero_byte(&guest_bytes[sub.offset..end])
        }
    }

    fn tiled_covering_byte_range(&self, sub_idx: usize, src_len: usize) -> Option<Range<usize>> {
        let mode = self.layout.swizzle_mode?;
        let sub = self.layout.subresources.get(sub_idx)?;
        let width_el = sub.row_bytes / self.layout.block_bytes;
        if self.layout.is_3d {
            covering_byte_range_3d(
                DetileParams3d {
                    mode,
                    elem_bytes: self.layout.block_bytes,
                    width_el,
                    height_el: sub.rows,
                    depth: sub.depth,
                    padded_width_el: sub.padded_width,
                    slice_stride: sub.slice_stride,
                    macro_block_offset: sub.macro_block_offset,
                    tail_coord_x: sub.mip_tail_coord_x,
                    tail_coord_y: sub.mip_tail_coord_y,
                    tail_coord_z: sub.mip_tail_coord_z,
                },
                src_len,
            )
        } else {
            covering_byte_range_2d(
                DetileParams2d {
                    mode,
                    elem_bytes: self.layout.block_bytes,
                    width_el,
                    height_el: sub.rows,
                    padded_width_el: sub.padded_width,
                    base_offset: sub.offset,
                    tail_coord_x: sub.mip_tail_coord_x,
                    tail_coord_y: sub.mip_tail_coord_y,
                },
                src_len,
            )
        }
    }

    fn detile_tiled_subresource(
        &self,
        src: &[u8],
        sub_idx: usize,
        rebase_offset_to_zero: bool,
    ) -> Vec<u8> {
        let sub = &self.layout.subresources[sub_idx];
        let mode = self
            .layout
            .swizzle_mode
            .expect("detile_tiled_subresource requires a tiled layout");
        #[cfg(test)]
        self.detile_count.fetch_add(1, Ordering::AcqRel);
        let mut out = self.reaper.take_snapshot_buffer(sub.logical_size);
        if self.layout.is_3d {
            detile_subresource_3d(
                DetileParams3d {
                    mode,
                    elem_bytes: self.layout.block_bytes,
                    width_el: sub.row_bytes / self.layout.block_bytes,
                    height_el: sub.rows,
                    depth: sub.depth,
                    padded_width_el: sub.padded_width,
                    slice_stride: sub.slice_stride,
                    macro_block_offset: if rebase_offset_to_zero {
                        0
                    } else {
                        sub.macro_block_offset
                    },
                    tail_coord_x: sub.mip_tail_coord_x,
                    tail_coord_y: sub.mip_tail_coord_y,
                    tail_coord_z: sub.mip_tail_coord_z,
                },
                src,
                &mut out,
            );
        } else {
            detile_subresource_2d(
                DetileParams2d {
                    mode,
                    elem_bytes: self.layout.block_bytes,
                    width_el: sub.row_bytes / self.layout.block_bytes,
                    height_el: sub.rows,
                    padded_width_el: sub.padded_width,
                    base_offset: if rebase_offset_to_zero { 0 } else { sub.offset },
                    tail_coord_x: sub.mip_tail_coord_x,
                    tail_coord_y: sub.mip_tail_coord_y,
                },
                src,
                &mut out,
            );
        }
        out
    }

    fn detile_tiled_subresource_sparse(&self, runs: &[(usize, &[u8])], sub_idx: usize) -> Vec<u8> {
        let sub = &self.layout.subresources[sub_idx];
        let mode = self
            .layout
            .swizzle_mode
            .expect("detile_tiled_subresource_sparse requires a tiled layout");
        #[cfg(test)]
        self.detile_count.fetch_add(1, Ordering::AcqRel);
        let mut out = self.reaper.take_snapshot_buffer(sub.logical_size);
        if self.layout.is_3d {
            detile_subresource_3d_sparse(
                DetileParams3d {
                    mode,
                    elem_bytes: self.layout.block_bytes,
                    width_el: sub.row_bytes / self.layout.block_bytes,
                    height_el: sub.rows,
                    depth: sub.depth,
                    padded_width_el: sub.padded_width,
                    slice_stride: sub.slice_stride,
                    macro_block_offset: sub.macro_block_offset,
                    tail_coord_x: sub.mip_tail_coord_x,
                    tail_coord_y: sub.mip_tail_coord_y,
                    tail_coord_z: sub.mip_tail_coord_z,
                },
                runs,
                &mut out,
            );
        } else {
            detile_subresource_2d_sparse(
                DetileParams2d {
                    mode,
                    elem_bytes: self.layout.block_bytes,
                    width_el: sub.row_bytes / self.layout.block_bytes,
                    height_el: sub.rows,
                    padded_width_el: sub.padded_width,
                    base_offset: sub.offset,
                    tail_coord_x: sub.mip_tail_coord_x,
                    tail_coord_y: sub.mip_tail_coord_y,
                },
                runs,
                &mut out,
            );
        }
        out
    }

    fn detile_tiled_subresource_from_guest(
        &self,
        guest_bytes: &GuestBytes<'_>,
        sub_idx: usize,
    ) -> Vec<u8> {
        match guest_bytes {
            GuestBytes::Contiguous(s) => self.detile_tiled_subresource(s, sub_idx, false),
            GuestBytes::Sparse { runs, .. } => self.detile_tiled_subresource_sparse(runs, sub_idx),
        }
    }

    fn detile_tiled_copied_runs(
        &self,
        whole: &Range<usize>,
        copied: &[(usize, Vec<u8>)],
        sub_idx: usize,
    ) -> Vec<u8> {
        if copied.is_empty() {
            let sub = &self.layout.subresources[sub_idx];
            #[cfg(test)]
            self.detile_count.fetch_add(1, Ordering::AcqRel);
            return self.reaper.take_snapshot_buffer(sub.logical_size);
        }
        if copied.len() == 1 && copied[0].0 == whole.start {
            return self.detile_tiled_subresource(&copied[0].1, sub_idx, true);
        }
        let refs: Vec<(usize, &[u8])> = copied
            .iter()
            .map(|(off, bytes)| (*off, bytes.as_slice()))
            .collect();
        self.detile_tiled_subresource_sparse(&refs, sub_idx)
    }

    /// Atomically capture a subresource snapshot from a pinned [`GuestBytes`] view.
    ///
    /// For tiled textures with `capture_raw_baseline == true` and a single contiguous slice
    /// covering the subresource's covering byte range, copies the raw tiled range ONCE and detiles
    /// directly from that copy (TOCTOU-safe). For sparse subresources spanning an uncommitted hole,
    /// copies ONLY the committed intersecting runs (leaving gaps unallocated and zeroed) and falls
    /// back to the detiled `last_flushed` baseline when `capture_raw_baseline == true`.
    fn capture_subresource_snapshot_guest(
        &self,
        guest_bytes: &GuestBytes<'_>,
        sub_idx: usize,
        capture_raw_baseline: bool,
    ) -> PreparedSubresourceSnapshot {
        let _cost = crate::frame_cost::scope(crate::frame_cost::Category::TextureDetile);
        let sub = &self.layout.subresources[sub_idx];
        if !self.layout.is_tiled() {
            let bytes = guest_bytes
                .as_contiguous()
                .expect("linear textures are always contiguous");
            // The one read of the guest bytes: staging and baseline both come from this copy.
            let mut detiled = self.snapshot_buffer(sub.size);
            detiled.extend_from_slice(&bytes[sub.offset..sub.offset + sub.size]);
            frame_cost::add_upload_snapshot_bytes(sub.size as u64);
            return PreparedSubresourceSnapshot {
                sub_idx,
                detiled,
                raw_tiled: RawTiledCapture::NotNeeded,
                content_hash: None,
            };
        }
        if !capture_raw_baseline {
            // Copy once: the hash and the uploaded pixels must come from the same bytes, or a
            // guest write between two reads would be taken as uploaded.
            let Some(whole) = self.tiled_covering_byte_range(sub_idx, self.layout.total_size)
            else {
                return PreparedSubresourceSnapshot {
                    sub_idx,
                    content_hash: None,
                    detiled: self.detile_tiled_subresource_from_guest(guest_bytes, sub_idx),
                    raw_tiled: RawTiledCapture::NotNeeded,
                };
            };
            if let Some(slice) = guest_bytes.single_slice_for(&whole) {
                let mut bytes = self.reaper.take_snapshot_buffer_empty(slice.len());
                bytes.extend_from_slice(slice);
                let content_hash = Some(arriving::hash_runs_iter(
                    &whole,
                    (!bytes.is_empty())
                        .then_some((whole.start, bytes.as_slice()))
                        .into_iter(),
                ));
                let detiled = self.detile_tiled_subresource(&bytes, sub_idx, true);
                self.reaper.recycle_snapshot_buffer(bytes);
                return PreparedSubresourceSnapshot {
                    sub_idx,
                    content_hash,
                    detiled,
                    raw_tiled: RawTiledCapture::NotNeeded,
                };
            }
            let copied = guest_bytes.copy_runs_in(&whole);
            let content_hash = Some(arriving::hash_copied_runs(&whole, &copied));
            let detiled = self.detile_tiled_copied_runs(&whole, &copied, sub_idx);
            return PreparedSubresourceSnapshot {
                sub_idx,
                content_hash,
                detiled,
                raw_tiled: RawTiledCapture::NotNeeded,
            };
        }
        match self.tiled_covering_byte_range(sub_idx, guest_bytes.total_len()) {
            Some(range) => {
                if let Some(slice) = guest_bytes.single_slice_for(&range) {
                    let raw_bytes = slice.to_vec();
                    let detiled = self.detile_tiled_subresource(&raw_bytes, sub_idx, true);
                    PreparedSubresourceSnapshot {
                        sub_idx,
                        detiled,
                        raw_tiled: RawTiledCapture::Captured {
                            range,
                            bytes: raw_bytes,
                        },
                        content_hash: None,
                    }
                } else {
                    let copied = guest_bytes.copy_runs_in(&range);
                    let detiled = self.detile_tiled_copied_runs(&range, &copied, sub_idx);
                    PreparedSubresourceSnapshot {
                        sub_idx,
                        detiled,
                        raw_tiled: RawTiledCapture::CoveringRangeOverflow,
                        content_hash: None,
                    }
                }
            }
            None => PreparedSubresourceSnapshot {
                sub_idx,
                detiled: self.detile_tiled_subresource_from_guest(guest_bytes, sub_idx),
                raw_tiled: RawTiledCapture::CoveringRangeOverflow,
                content_hash: None,
            },
        }
    }

    #[inline]
    fn needs_tiled_raw_baseline(&self) -> bool {
        self.layout.is_tiled()
            && (self.ever_mapped.load(Ordering::Acquire)
                || self.map_count.load(Ordering::Acquire) > 0)
    }

    /// Perform the one-time creation scan for an Xbox texture backing.
    ///
    /// For linear textures, uploads all subresources if any byte is non-zero.
    /// For tiled textures, checks each subresource individually: already-populated subresources
    /// upload immediately (avoiding any future submit-time scans), while zero or unreadable
    /// subresources are recorded in `pending_unpopulated` when `track_pending_if_zero` is true.
    #[cfg(test)]
    pub(crate) fn upload_initial_or_mark_pending(
        &self,
        host: &Arc<dyn HostGpu>,
        allow_initial_upload: bool,
        track_pending_if_zero: bool,
    ) -> u64 {
        if !allow_initial_upload {
            return 0;
        }
        match self.scan_initial_content(track_pending_if_zero) {
            Some((subs, snapshots)) => self
                .upload_subresources_with_snapshots(host, &subs, snapshots)
                .unwrap_or(0),
            None => 0,
        }
    }

    /// [`Self::upload_initial_or_mark_pending`] for a backing on the first-upload list: read the
    /// content now and return it for the shared batch.
    pub(crate) fn prepare_first_upload(
        self: &Arc<Self>,
        host: &Arc<dyn HostGpu>,
        track_pending_if_zero: bool,
    ) -> GpuResult<Option<PreparedTextureUpload>> {
        // `destroy_host_resources` stores `destroyed` and then reads this; in this order one of
        // the two sees the other.
        self.first_upload
            .store(FIRST_UPLOAD_RUNNING, Ordering::SeqCst);
        if self.destroyed.load(Ordering::SeqCst) {
            return Ok(None);
        }
        match self.scan_initial_content(track_pending_if_zero) {
            Some((subs, snapshots)) => {
                self.prepare_upload_from_subs(host, &subs, snapshots, true, None)
            }
            None => Ok(None),
        }
    }

    /// The subresources a new texture has content for, with their snapshots when they had to be
    /// detiled, and the others recorded as pending.
    fn scan_initial_content(
        &self,
        track_pending_if_zero: bool,
    ) -> Option<(Vec<usize>, Option<Vec<PreparedSubresourceSnapshot>>)> {
        if self.destroyed.load(Ordering::Acquire) {
            return None;
        }
        let sub_count = self.layout.subresources.len();
        if !self.layout.is_tiled() {
            let (readable_len, pin) = self.pin_readable_guest_len()?;
            // SAFETY: `pin_readable_guest_len` verified `[base_addr .. base_addr + readable_len)`
            // is committed, readable, bounded by `isize::MAX`, and pinned (when wired) for `pin`.
            let guest_bytes =
                unsafe { std::slice::from_raw_parts(self.base_addr as *const u8, readable_len) };
            let scan_cost = crate::frame_cost::scope(crate::frame_cost::Category::TexturePinScan);
            let has_nonzero = has_any_nonzero_byte(guest_bytes);
            drop(scan_cost);
            drop(pin);
            // No snapshot: the upload can copy straight from guest memory.
            return has_nonzero.then(|| ((0..sub_count).collect(), None));
        }

        if track_pending_if_zero {
            self.may_wait.store(true, Ordering::Release);
        }
        let Some(pinned) = self.pin_readable_guest_bytes() else {
            if track_pending_if_zero && sub_count > 0 {
                let marked = {
                    let mut st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
                    if self.destroyed.load(Ordering::Acquire) {
                        false
                    } else {
                        st.pending_unpopulated = (0..sub_count).collect();
                        self.has_pending.store(true, Ordering::Release);
                        true
                    }
                };
                if marked {
                    self.notify_tracker_reclassify();
                }
            }
            return None;
        };
        let guest_bytes = pinned.as_guest_bytes();
        let scan_cost = crate::frame_cost::scope(crate::frame_cost::Category::TexturePinScan);
        let mut nonzero = Vec::new();
        let mut zero = Vec::new();
        for idx in 0..sub_count {
            if self.subresource_has_nonzero_guest(&guest_bytes, idx) {
                nonzero.push(idx);
            } else {
                zero.push(idx);
            }
        }
        drop(scan_cost);
        // Capture & detile non-zero snapshots strictly under `pinned`, then drop `pinned` BEFORE
        // acquiring `upload_state` or performing any host Vulkan staging calls.
        let capture_raw = self.needs_tiled_raw_baseline();
        let snapshots: Vec<PreparedSubresourceSnapshot> = nonzero
            .iter()
            .map(|&idx| self.capture_subresource_snapshot_guest(&guest_bytes, idx, capture_raw))
            .collect();
        drop(pinned);

        if track_pending_if_zero && !zero.is_empty() {
            let marked = {
                let mut st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
                if self.destroyed.load(Ordering::Acquire) {
                    false
                } else {
                    st.pending_unpopulated = zero;
                    self.has_pending.store(true, Ordering::Release);
                    true
                }
            };
            if marked {
                self.notify_tracker_reclassify();
            }
        }
        (!nonzero.is_empty()).then_some((nonzero, Some(snapshots)))
    }

    fn compute_staging_plans(
        &self,
        valid_subs: &[usize],
    ) -> GpuResult<(Vec<SubresourceStagingPlan>, u64, u64, bool)> {
        let unpack_b4g4r4a4 = self.guest_dxgi_format == DXGI_FORMAT_B4G4R4A4_UNORM
            && self.host_format == Format::B8G8R8A8Unorm;
        let dst_block_bytes: u32 = if unpack_b4g4r4a4 {
            4
        } else {
            dxgi_format_block_info(self.guest_dxgi_format).map_or(1, |(_, b)| b)
        };
        let dst_offset_align = lcm_u64(
            D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT,
            u64::from(dst_block_bytes),
        )
        .ok_or(GpuError::OutOfMemory)?;
        let dst_pitch_align = u32::try_from(
            lcm_u64(
                u64::from(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT),
                u64::from(dst_block_bytes),
            )
            .ok_or(GpuError::OutOfMemory)?,
        )
        .map_err(|_| GpuError::OutOfMemory)?;

        let mut plans = Vec::with_capacity(valid_subs.len());
        let mut staging_total = 0u64;
        for &sub_idx in valid_subs {
            let sub = &self.layout.subresources[sub_idx];
            let buffer_offset = staging_total
                .checked_next_multiple_of(dst_offset_align)
                .ok_or(GpuError::OutOfMemory)?;
            let dst_row_bytes = if unpack_b4g4r4a4 {
                sub.width.checked_mul(4).ok_or(GpuError::OutOfMemory)?
            } else {
                sub.row_bytes
            };
            let dst_row_pitch = dst_row_bytes
                .checked_next_multiple_of(dst_pitch_align)
                .ok_or(GpuError::OutOfMemory)?;
            let dst_slice_pitch = dst_row_pitch
                .checked_mul(sub.rows)
                .ok_or(GpuError::OutOfMemory)?;
            let sub_staging_size = u64::from(dst_slice_pitch)
                .checked_mul(u64::from(sub.depth))
                .ok_or(GpuError::OutOfMemory)?;
            staging_total = buffer_offset
                .checked_add(sub_staging_size)
                .ok_or(GpuError::OutOfMemory)?;
            plans.push(SubresourceStagingPlan {
                sub_idx,
                buffer_offset,
                dst_row_bytes,
                dst_row_pitch,
                dst_slice_pitch,
            });
        }
        Ok((plans, staging_total, dst_offset_align, unpack_b4g4r4a4))
    }

    pub(super) fn write_snapshot_to_mapped(
        &self,
        mapped: &mut gantry_host_api::resource::MappedRange<'_>,
        base_offset: u64,
        plan: &SubresourceStagingPlan,
        snap: &[u8],
        is_tiled: bool,
        unpack_b4g4r4a4: bool,
        unpack_row: &mut Vec<u8>,
    ) -> GpuResult<()> {
        let sub = &self.layout.subresources[plan.sub_idx];
        let src_row_pitch = if is_tiled {
            sub.row_bytes
        } else {
            sub.row_pitch
        };
        let src_slice_2d_size = if is_tiled {
            (sub.row_bytes as usize).saturating_mul(sub.rows as usize)
        } else {
            sub.slice_2d_size
        };
        if !unpack_b4g4r4a4 && plan.dst_row_pitch == src_row_pitch {
            return mapped.write(base_offset + plan.buffer_offset, snap);
        }
        if unpack_b4g4r4a4 {
            unpack_row.resize(plan.dst_row_bytes as usize, 0);
        }
        for z in 0..u64::from(sub.depth) {
            for y in 0..u64::from(sub.rows) {
                let src_off = (z as usize)
                    .saturating_mul(src_slice_2d_size)
                    .saturating_add((y as usize).saturating_mul(src_row_pitch as usize));
                let src_end = src_off + sub.row_bytes as usize;
                let dst_off = base_offset
                    + plan.buffer_offset
                    + z * u64::from(plan.dst_slice_pitch)
                    + y * u64::from(plan.dst_row_pitch);
                if unpack_b4g4r4a4 {
                    unpack_b4g4r4a4_to_b8g8r8a8(&snap[src_off..src_end], unpack_row);
                    mapped.write(dst_off, unpack_row)?;
                } else {
                    mapped.write(dst_off, &snap[src_off..src_end])?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn collect_barriers_and_copies(
        &self,
        staging_id: BufferId,
        base_offset: u64,
        plans: &[SubresourceStagingPlan],
        pre_barriers: &mut Vec<Barrier>,
        post_barriers: &mut Vec<Barrier>,
        copies: &mut Vec<BufferTextureCopy>,
    ) -> Vec<usize> {
        let mut undefined_indices = Vec::new();
        let states = self
            .tracked_states
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        for plan in plans {
            let sub = &self.layout.subresources[plan.sub_idx];
            let cur = states
                .get(plan.sub_idx)
                .copied()
                .unwrap_or(GpuResourceState::Common);
            let range = SubresourceRange {
                aspect: TextureAspect::Color,
                base_mip: sub.mip,
                mip_count: 1,
                base_layer: sub.array_slice,
                layer_count: 1,
            };
            if cur != GpuResourceState::CopyDest {
                pre_barriers.push(Barrier::texture(
                    self.tex_id,
                    range,
                    cur,
                    GpuResourceState::CopyDest,
                ));
                let restore = if cur == GpuResourceState::Undefined {
                    undefined_indices.push(plan.sub_idx);
                    GpuResourceState::Common
                } else {
                    cur
                };
                post_barriers.push(Barrier::texture(
                    self.tex_id,
                    range,
                    GpuResourceState::CopyDest,
                    restore,
                ));
            }
            copies.push(BufferTextureCopy {
                buffer: staging_id,
                buffer_offset: base_offset + plan.buffer_offset,
                row_pitch: plan.dst_row_pitch,
                slice_pitch: plan.dst_slice_pitch,
                texture: TextureSubresource {
                    texture: self.tex_id,
                    subresource: range,
                    offset: Offset3::ZERO,
                },
                extent: Extent3::new(sub.width, sub.height, sub.depth),
            });
        }
        undefined_indices
    }

    fn commit_baselines_locked(
        &self,
        st: &mut XboxTextureUploadState,
        valid_subs: &[usize],
        snapshots: Vec<PreparedSubresourceSnapshot>,
    ) -> u64 {
        let is_tiled = self.layout.is_tiled();
        let keep_baseline = !is_tiled
            || self.ever_mapped.load(Ordering::Acquire)
            || self.map_count.load(Ordering::Acquire) > 0;
        let mut total_guest_bytes = 0u64;
        if !keep_baseline {
            let count = self.layout.subresources.len();
            st.uploaded_hashes.resize(count, None);
            for snap in snapshots {
                let sub = &self.layout.subresources[snap.sub_idx];
                total_guest_bytes = total_guest_bytes.saturating_add(sub.logical_size as u64);
                st.uploaded_hashes[snap.sub_idx] = snap.content_hash;
                self.reaper.recycle_snapshot_buffer(snap.detiled);
            }
            return total_guest_bytes;
        }
        st.uploaded_hashes = Vec::new();
        if !is_tiled {
            let snap_len = self.layout.total_size;
            let prev = st
                .last_flushed
                .get_or_insert_with(|| self.new_baseline(snap_len));
            if prev.len() != snap_len {
                *prev = self.new_baseline(snap_len);
            }
            for mut snap in snapshots {
                let sub = &self.layout.subresources[snap.sub_idx];
                // A snapshot of the whole texture becomes the baseline as it is.
                let whole = sub.offset == 0 && sub.size == snap_len;
                if !(whole && prev.swap_data(&mut snap.detiled)) {
                    prev[sub.offset..sub.offset + sub.size].copy_from_slice(&snap.detiled);
                    frame_cost::add_upload_baseline_bytes(sub.size as u64);
                }
                self.recycle(snap.detiled);
                total_guest_bytes = total_guest_bytes.saturating_add(sub.size as u64);
            }
            return total_guest_bytes;
        }

        // Tiled texture with `keep_baseline == true`: commit captured raw tiled bytes without
        // recapturing guest memory, falling back to `last_flushed` only when a subresource's
        // covering byte range overflowed.
        let sub_count = self.layout.subresources.len();
        let total_size = self.layout.total_size;
        let logical_total = self.layout.logical_total_size;
        let mut saw_overflow = false;
        let mut saw_not_needed = false;
        for snap in snapshots {
            let sub = &self.layout.subresources[snap.sub_idx];
            total_guest_bytes = total_guest_bytes.saturating_add(sub.logical_size as u64);
            match snap.raw_tiled {
                RawTiledCapture::Captured { range, bytes } => {
                    let had_detiled = st.last_flushed.is_some();
                    let baseline = st.raw_tiled_baseline.get_or_insert_with(|| {
                        let init_state = if had_detiled {
                            TiledSubresourceBaseline::Invalidated
                        } else {
                            TiledSubresourceBaseline::UnuploadedZero
                        };
                        TiledRawBaseline {
                            bytes: self.new_baseline(total_size),
                            sub_states: vec![init_state; sub_count],
                        }
                    });
                    if baseline.bytes.len() != total_size || baseline.sub_states.len() != sub_count
                    {
                        let init_state = if had_detiled {
                            TiledSubresourceBaseline::Invalidated
                        } else {
                            TiledSubresourceBaseline::UnuploadedZero
                        };
                        *baseline = TiledRawBaseline {
                            bytes: self.new_baseline(total_size),
                            sub_states: vec![init_state; sub_count],
                        };
                    }
                    if !range.is_empty() {
                        // If this subresource's covering range overlaps another captured
                        // subresource (e.g. shared mip tail or interleaved 3D slices) that was NOT
                        // part of this upload, invalidate that sibling whenever the overlapping
                        // raw bytes actually changed so its updates are never silently absorbed.
                        for (other_idx, other_state) in baseline.sub_states.iter_mut().enumerate() {
                            if valid_subs.binary_search(&other_idx).is_ok() {
                                continue;
                            }
                            if let TiledSubresourceBaseline::Captured(other_range) = other_state {
                                let ov_start = range.start.max(other_range.start);
                                let ov_end = range.end.min(other_range.end);
                                if ov_start < ov_end {
                                    let new_slice =
                                        &bytes[(ov_start - range.start)..(ov_end - range.start)];
                                    if &baseline.bytes[ov_start..ov_end] != new_slice {
                                        *other_state = TiledSubresourceBaseline::Invalidated;
                                    }
                                }
                            }
                        }
                        baseline.bytes[range.clone()].copy_from_slice(&bytes);
                    }
                    self.reaper.recycle_snapshot_buffer(bytes);
                    baseline.sub_states[snap.sub_idx] = TiledSubresourceBaseline::Captured(range);
                    if let Some(prev) = st.last_flushed.as_mut()
                        && prev.len() == logical_total
                    {
                        prev[sub.logical_offset..sub.logical_offset + sub.logical_size]
                            .copy_from_slice(&snap.detiled);
                    }
                    self.reaper.recycle_snapshot_buffer(snap.detiled);
                }
                RawTiledCapture::CoveringRangeOverflow => {
                    saw_overflow = true;
                    if let Some(baseline) = st.raw_tiled_baseline.as_mut()
                        && let Some(slot) = baseline.sub_states.get_mut(snap.sub_idx)
                    {
                        *slot = TiledSubresourceBaseline::Invalidated;
                    }
                    let prev = st
                        .last_flushed
                        .get_or_insert_with(|| self.new_baseline(logical_total));
                    if prev.len() != logical_total {
                        *prev = self.new_baseline(logical_total);
                    }
                    prev[sub.logical_offset..sub.logical_offset + sub.logical_size]
                        .copy_from_slice(&snap.detiled);
                    self.reaper.recycle_snapshot_buffer(snap.detiled);
                }
                RawTiledCapture::NotNeeded => {
                    saw_not_needed = true;
                    if let Some(baseline) = st.raw_tiled_baseline.as_mut()
                        && let Some(slot) = baseline.sub_states.get_mut(snap.sub_idx)
                    {
                        *slot = TiledSubresourceBaseline::Invalidated;
                    }
                    if let Some(prev) = st.last_flushed.as_mut()
                        && prev.len() == logical_total
                    {
                        prev[sub.logical_offset..sub.logical_offset + sub.logical_size]
                            .copy_from_slice(&snap.detiled);
                    }
                    self.reaper.recycle_snapshot_buffer(snap.detiled);
                }
            }
        }
        // Drop the detiled fallback once every subresource is tracked cleanly by the raw baseline
        // so mapped tiled textures never double retained CPU memory.
        if !saw_overflow
            && !saw_not_needed
            && st.last_flushed.is_some()
            && st.raw_tiled_baseline.as_ref().is_some_and(|b| {
                b.sub_states
                    .iter()
                    .all(|s| !matches!(s, TiledSubresourceBaseline::Invalidated))
            })
        {
            st.last_flushed = None;
        }
        total_guest_bytes
    }

    pub(super) fn commit_uploaded_snapshots(
        &self,
        ticket: u64,
        undefined_indices: &[usize],
        valid_subs: &[usize],
        snapshots: Vec<PreparedSubresourceSnapshot>,
    ) -> u64 {
        let mut st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
        let overtaken = st.last_submitted_value > ticket;
        st.last_submitted_value = st.last_submitted_value.max(ticket);
        let is_destroyed = self.destroyed.load(Ordering::Acquire);
        if !undefined_indices.is_empty() {
            let mut states = self
                .tracked_states
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            for &sub_idx in undefined_indices {
                if let Some(slot) = states.get_mut(sub_idx)
                    && *slot == GpuResourceState::Undefined
                {
                    *slot = GpuResourceState::Common;
                }
            }
        }
        let sent: Vec<_> = snapshots
            .iter()
            .map(|snap| (snap.sub_idx, snap.content_hash))
            .collect();
        let look_again = self.note_sent(&mut st, valid_subs, &sent);
        let total_guest_bytes = self.commit_baselines_locked(&mut st, valid_subs, snapshots);
        if overtaken {
            st.uploaded_hashes = Vec::new();
        }
        let mut promoted_from_cold = false;
        if total_guest_bytes > 0 {
            let prev_streak = self.record_dirty_upload();
            promoted_from_cold = prev_streak >= LINEAR_COLD_STREAK_THRESHOLD;
            self.record_completed_upload();
        }
        drop(st);
        if look_again || (!is_destroyed && promoted_from_cold) {
            self.notify_tracker_reclassify();
        }
        total_guest_bytes
    }

    /// Asynchronously upload the specified subresources from guest UMA memory into `self.tex_id`
    /// using a single staging buffer and a lazily created timeline fence (never calling
    /// `wait_idle()`).
    ///
    /// Returns the number of guest bytes uploaded (`0` if nothing was uploaded or the guest range
    /// is no longer committed and readable).
    pub(crate) fn upload_subresources(
        &self,
        host: &Arc<dyn HostGpu>,
        subresources: &[usize],
    ) -> GpuResult<u64> {
        self.upload_subresources_with_snapshots(host, subresources, None)
    }

    /// Internal variant of [`Self::upload_subresources`] accepting pre-captured snapshots from
    /// [`Self::upload_dirty_subresources`] so dirty tiled subresources are detiled only once.
    pub(super) fn upload_subresources_with_snapshots(
        &self,
        host: &Arc<dyn HostGpu>,
        subresources: &[usize],
        pre_snapped: Option<Vec<PreparedSubresourceSnapshot>>,
    ) -> GpuResult<u64> {
        if self.destroyed.load(Ordering::Acquire) || subresources.is_empty() {
            return Ok(0);
        }
        let total_subs = self.layout.subresources.len();
        let mut valid_subs: Vec<usize> = subresources
            .iter()
            .copied()
            .filter(|&idx| idx < total_subs)
            .collect();
        if valid_subs.is_empty() {
            return Ok(0);
        }
        valid_subs.sort_unstable();
        valid_subs.dedup();

        let is_tiled = self.layout.is_tiled();
        let (plans, staging_total, _dst_offset_align, unpack_b4g4r4a4) =
            self.compute_staging_plans(&valid_subs)?;
        if staging_total == 0 {
            return Ok(0);
        }

        let in_place_linear = pre_snapped.is_none() && !is_tiled && !unpack_b4g4r4a4;
        let mut snapshots: Vec<PreparedSubresourceSnapshot> = Vec::new();

        // For non-in-place paths without pre-captured snapshots, capture & detile under a guest
        // pin strictly BEFORE locking `upload_state` or issuing any host Vulkan staging calls.
        if !in_place_linear {
            if let Some(provided) = pre_snapped {
                snapshots = provided;
                snapshots.sort_unstable_by_key(|snap| snap.sub_idx);
            } else {
                let Some(pinned) = self.pin_readable_guest_bytes() else {
                    return Ok(0);
                };
                let guest_bytes = pinned.as_guest_bytes();
                let capture_raw = self.needs_tiled_raw_baseline();
                snapshots.reserve(plans.len());
                for plan in &plans {
                    snapshots.push(self.capture_subresource_snapshot_guest(
                        &guest_bytes,
                        plan.sub_idx,
                        capture_raw,
                    ));
                }
                drop(pinned);
            }
        } else if self.readable_guest_len() == 0 {
            return Ok(0);
        }

        let mut st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
        if self.destroyed.load(Ordering::Acquire) {
            return Ok(0);
        }
        let Some(fence) = self.reaper.ensure_fence_and_reap(host)? else {
            return Ok(0);
        };

        let (staging_id, staging_capacity) = self
            .reaper
            .acquire_staging_buffer(host.as_ref(), staging_total)?;

        let staging_cost = crate::frame_cost::scope(crate::frame_cost::Category::TextureStaging);
        if in_place_linear {
            // Acquire guest-RAM pin ONLY for the `memcpy(guest -> st.last_flushed)` after staging
            // buffer acquisition (preserving prior `last_flushed` on `create_buffer` failure) and
            // drop `pin` STRICTLY BEFORE `map_buffer` / `unmap_buffer` / `submit_staging` (`#1070`).
            let Some((readable_len, pin)) = self.pin_readable_guest_len() else {
                host.destroy_buffer(staging_id);
                return Ok(0);
            };
            let snap_len = self.layout.total_size;
            if readable_len < snap_len {
                drop(pin);
                host.destroy_buffer(staging_id);
                return Ok(0);
            }
            // SAFETY: `pin_readable_guest_len` verified `[base_addr .. base_addr + readable_len)`
            // is committed, readable, bounded by `isize::MAX`, and pinned (when wired) for `pin`.
            let guest_bytes =
                unsafe { std::slice::from_raw_parts(self.base_addr as *const u8, readable_len) };
            let prev = st
                .last_flushed
                .get_or_insert_with(|| self.new_baseline(snap_len));
            if prev.len() != snap_len {
                *prev = self.new_baseline(snap_len);
            }
            for plan in &plans {
                let sub = &self.layout.subresources[plan.sub_idx];
                let range = sub.offset..sub.offset + sub.size;
                prev[range.clone()].copy_from_slice(&guest_bytes[range]);
                frame_cost::add_upload_snapshot_bytes(sub.size as u64);
            }
            drop(pin);
        }

        let write_res = host
            .map_buffer(staging_id, 0, staging_total)
            .and_then(|mut mapped| {
                let mut r = Ok(());
                let mut unpack_row = Vec::new();
                let prev_slice = if in_place_linear {
                    st.last_flushed.as_deref()
                } else {
                    None
                };
                for (plan_idx, plan) in plans.iter().enumerate() {
                    let sub = &self.layout.subresources[plan.sub_idx];
                    let snap: &[u8] = if let Some(prev) = prev_slice {
                        &prev[sub.offset..sub.offset + sub.size]
                    } else {
                        snapshots[plan_idx].detiled.as_slice()
                    };
                    frame_cost::add_upload_staged_bytes(snap.len() as u64);
                    if let Err(e) = self.write_snapshot_to_mapped(
                        &mut mapped,
                        0,
                        plan,
                        snap,
                        is_tiled,
                        unpack_b4g4r4a4,
                        &mut unpack_row,
                    ) {
                        r = Err(e);
                        break;
                    }
                }
                host.unmap_buffer(mapped);
                r
            });
        if let Err(e) = write_res {
            if in_place_linear {
                st.last_flushed = None;
                st.raw_tiled_baseline = None;
            }
            host.destroy_buffer(staging_id);
            return Err(e);
        }
        drop(staging_cost);
        let submit_cost = crate::frame_cost::scope(crate::frame_cost::Category::TextureSubmit);

        let mut pre_barriers = Vec::new();
        let mut post_barriers = Vec::new();
        let mut copies = Vec::with_capacity(plans.len());
        let undefined_indices = self.collect_barriers_and_copies(
            staging_id,
            0,
            &plans,
            &mut pre_barriers,
            &mut post_barriers,
            &mut copies,
        );

        let cmd = match self
            .reaper
            .acquire_command_list(host.as_ref(), CommandListKind::Graphics)
        {
            Ok(c) => c,
            Err(e) => {
                if in_place_linear {
                    st.last_flushed = None;
                    st.raw_tiled_baseline = None;
                }
                host.destroy_buffer(staging_id);
                return Err(e);
            }
        };
        let rec_res = host
            .begin_command_list(cmd)
            .and_then(|()| {
                if pre_barriers.is_empty() {
                    Ok(())
                } else {
                    host.barriers(cmd, &pre_barriers)
                }
            })
            .and_then(|()| {
                for copy in &copies {
                    host.copy_buffer_to_texture(cmd, copy)?;
                }
                Ok(())
            })
            .and_then(|()| {
                if post_barriers.is_empty() {
                    Ok(())
                } else {
                    host.barriers(cmd, &post_barriers)
                }
            })
            .and_then(|()| host.end_command_list(cmd));
        if let Err(e) = rec_res {
            if in_place_linear {
                st.last_flushed = None;
                st.raw_tiled_baseline = None;
            }
            host.destroy_command_list(cmd);
            host.destroy_buffer(staging_id);
            return Err(e);
        }

        let ticket = match self.reaper.submit_staging(
            host.as_ref(),
            fence,
            cmd,
            staging_id,
            staging_capacity,
        ) {
            Ok(Some(ticket)) => ticket,
            Ok(None) => {
                if in_place_linear {
                    st.last_flushed = None;
                    st.raw_tiled_baseline = None;
                }
                return Ok(0);
            }
            Err(e) => {
                if in_place_linear {
                    st.last_flushed = None;
                    st.raw_tiled_baseline = None;
                }
                return Err(e);
            }
        };
        st.last_submitted_value = ticket;
        drop(submit_cost);
        let _baseline_cost = crate::frame_cost::scope(crate::frame_cost::Category::TextureStaging);

        if !undefined_indices.is_empty() {
            let mut states = self
                .tracked_states
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            for sub_idx in undefined_indices {
                if let Some(slot) = states.get_mut(sub_idx)
                    && *slot == GpuResourceState::Undefined
                {
                    *slot = GpuResourceState::Common;
                }
            }
        }

        let sent: Vec<_> = snapshots
            .iter()
            .map(|snap| (snap.sub_idx, snap.content_hash))
            .collect();
        let look_again = self.note_sent(&mut st, &valid_subs, &sent);
        let total_guest_bytes = if in_place_linear {
            let mut sum = 0u64;
            for plan in &plans {
                let sub = &self.layout.subresources[plan.sub_idx];
                sum = sum.saturating_add(sub.size as u64);
            }
            sum
        } else {
            self.commit_baselines_locked(&mut st, &valid_subs, snapshots)
        };
        let mut promoted_from_cold = false;
        if total_guest_bytes > 0 {
            let prev_streak = self.record_dirty_upload();
            promoted_from_cold = prev_streak >= LINEAR_COLD_STREAK_THRESHOLD;
            self.record_completed_upload();
        }
        drop(st);
        if look_again || promoted_from_cold {
            self.notify_tracker_reclassify();
        }

        Ok(total_guest_bytes)
    }

    /// Snapshot guest bytes for pending unpopulated tiled subresources (returning `None` if clean
    /// or unreadable) for either batched or direct submission.
    pub(crate) fn prepare_pending_upload(
        self: &Arc<Self>,
        host: &Arc<dyn HostGpu>,
        inline_trace: bool,
        owner_resource: Option<Arc<super::super::ResourceInner>>,
    ) -> GpuResult<Option<PreparedTextureUpload>> {
        if self.destroyed.load(Ordering::Acquire) {
            self.dstorage_dirty.store(false, Ordering::Release);
            return Ok(None);
        }
        if !self.layout.is_tiled()
            || self.ever_mapped.load(Ordering::Acquire)
            || self.map_count.load(Ordering::Acquire) > 0
            || self.dstorage_dirty.load(Ordering::Acquire)
        {
            return self.prepare_dirty_upload(host, inline_trace, owner_resource);
        }
        if !self.has_pending.load(Ordering::Acquire) {
            return Ok(None);
        }
        let Some(pinned) = self.pin_readable_guest_bytes() else {
            self.dstorage_dirty.store(false, Ordering::Release);
            self.record_clean_scan();
            return Ok(None);
        };
        // Clear strictly before reading `guest_bytes` so a concurrent DirectStorage completion
        // either precedes this read (and is observed below) or follows it (and re-arms the flag).
        self.dstorage_dirty.store(false, Ordering::Release);
        let guest_bytes = pinned.as_guest_bytes();
        let watched_cold = self.clean_submit_streak() >= LINEAR_COLD_STREAK_THRESHOLD
            && self.is_watched_and_referred();
        let mut newly_populated: Vec<usize> = {
            let mut st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
            if self.destroyed.load(Ordering::Acquire) || st.pending_unpopulated.is_empty() {
                self.has_pending.store(false, Ordering::Release);
                drop(pinned);
                return Ok(None);
            }
            let _cost = crate::frame_cost::scope(crate::frame_cost::Category::TexturePinScan);
            let pending = std::mem::take(&mut st.pending_unpopulated);
            let found = pending
                .iter()
                .copied()
                .filter(|&idx| {
                    self.should_scan_pending_level(&mut st, idx, &guest_bytes, watched_cold)
                })
                .collect();
            st.pending_unpopulated = pending;
            found
        };
        if newly_populated.is_empty() {
            drop(pinned);
            self.record_clean_scan();
            return Ok(None);
        }
        newly_populated.sort_unstable();
        newly_populated.dedup();
        let capture_raw = self.needs_tiled_raw_baseline();
        let snapshots: Vec<PreparedSubresourceSnapshot> = newly_populated
            .iter()
            .map(|&idx| self.capture_subresource_snapshot_guest(&guest_bytes, idx, capture_raw))
            .collect();
        drop(pinned);
        self.prepare_upload_from_subs(
            host,
            &newly_populated,
            Some(snapshots),
            inline_trace,
            owner_resource,
        )
    }

    /// Scan guest UMA memory against the stored baseline (`raw_tiled_baseline` for tiled textures
    /// with zero allocation and zero CPU detiling on clean subresources, falling back to detiled
    /// `last_flushed` only before a raw baseline exists, when a subresource is sparse, or when
    /// `covering_byte_range_*` overflows).
    ///
    /// Callers MUST borrow `guest_bytes` strictly under an active
    /// [`Self::pin_readable_guest_bytes`] guard (`#1070`, `#1343`). Returns `None` when destroyed
    /// or when all subresources are clean (recording a clean scan), or `Some((dirty_subs,
    /// pre_snapped))` when at least one subresource must upload.
    fn scan_dirty_subresources(
        &self,
        guest_bytes: &GuestBytes<'_>,
    ) -> Option<(Vec<usize>, Option<Vec<PreparedSubresourceSnapshot>>)> {
        let _cost = crate::frame_cost::scope(crate::frame_cost::Category::TexturePinScan);
        let is_tiled = self.layout.is_tiled();
        let st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
        if self.destroyed.load(Ordering::Acquire) {
            return None;
        }

        if !is_tiled {
            let bytes = guest_bytes.as_contiguous()?;
            let snap_len = self.layout.total_size;
            let subs: Vec<usize> = match st.last_flushed.as_ref() {
                Some(prev) if prev.len() == snap_len => self
                    .layout
                    .subresources
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, sub)| {
                        let range = sub.offset..sub.offset + sub.size;
                        (bytes[range.clone()] != prev[range]).then_some(idx)
                    })
                    .collect(),
                _ => (0..self.layout.subresources.len())
                    .filter(|&idx| self.subresource_has_nonzero(bytes, idx))
                    .collect(),
            };
            if subs.is_empty() {
                self.record_clean_scan();
                return None;
            }
            return Some((subs, None));
        }

        let capture_raw = self.needs_tiled_raw_baseline();
        let logical_total = self.layout.logical_total_size;
        let detiled_prev = st
            .last_flushed
            .as_ref()
            .filter(|prev| prev.len() == logical_total);

        if let Some(raw) = st.raw_tiled_baseline.as_ref()
            && raw.bytes.len() == self.layout.total_size
            && raw.sub_states.len() == self.layout.subresources.len()
        {
            let mut subs = Vec::new();
            let mut snaps = Vec::new();
            for (idx, sub) in self.layout.subresources.iter().enumerate() {
                match &raw.sub_states[idx] {
                    TiledSubresourceBaseline::Captured(prev_range) => {
                        match self.tiled_covering_byte_range(idx, guest_bytes.total_len()) {
                            Some(cur_range) => {
                                if let Some(cur_slice) = guest_bytes.single_slice_for(&cur_range) {
                                    // Fast path: compare raw guest bytes over the clamped covering
                                    // range with ZERO heap allocation and ZERO CPU detiling.
                                    // A clamped-range/length mismatch counts as dirty.
                                    if cur_range == *prev_range
                                        && cur_slice == &raw.bytes[cur_range.clone()]
                                    {
                                        continue;
                                    }
                                    let snap = if capture_raw {
                                        let raw_bytes = cur_slice.to_vec();
                                        let detiled =
                                            self.detile_tiled_subresource(&raw_bytes, idx, true);
                                        PreparedSubresourceSnapshot {
                                            sub_idx: idx,
                                            detiled,
                                            raw_tiled: RawTiledCapture::Captured {
                                                range: cur_range,
                                                bytes: raw_bytes,
                                            },
                                            content_hash: None,
                                        }
                                    } else {
                                        PreparedSubresourceSnapshot {
                                            sub_idx: idx,
                                            detiled: self.detile_tiled_subresource_from_guest(
                                                guest_bytes,
                                                idx,
                                            ),
                                            raw_tiled: RawTiledCapture::NotNeeded,
                                            content_hash: None,
                                        }
                                    };
                                    subs.push(idx);
                                    snaps.push(snap);
                                } else {
                                    // Subresource became sparse (hole inside covering range):
                                    // copy committed runs only, detile with gaps zeroed, compare
                                    // against `detiled_prev` if present, and fall back to
                                    // `CoveringRangeOverflow` so the raw baseline is invalidated.
                                    let copied = guest_bytes.copy_runs_in(&cur_range);
                                    let detiled =
                                        self.detile_tiled_copied_runs(&cur_range, &copied, idx);
                                    if let Some(prev) = detiled_prev {
                                        let range = sub.logical_offset
                                            ..sub.logical_offset + sub.logical_size;
                                        if detiled.as_slice() == &prev[range] {
                                            continue;
                                        }
                                    }
                                    subs.push(idx);
                                    snaps.push(PreparedSubresourceSnapshot {
                                        sub_idx: idx,
                                        detiled,
                                        raw_tiled: if capture_raw {
                                            RawTiledCapture::CoveringRangeOverflow
                                        } else {
                                            RawTiledCapture::NotNeeded
                                        },
                                        content_hash: None,
                                    });
                                }
                            }
                            None => {
                                let detiled =
                                    self.detile_tiled_subresource_from_guest(guest_bytes, idx);
                                if let Some(prev) = detiled_prev {
                                    let range =
                                        sub.logical_offset..sub.logical_offset + sub.logical_size;
                                    if detiled.as_slice() == &prev[range] {
                                        continue;
                                    }
                                }
                                subs.push(idx);
                                snaps.push(PreparedSubresourceSnapshot {
                                    sub_idx: idx,
                                    detiled,
                                    raw_tiled: if capture_raw {
                                        RawTiledCapture::CoveringRangeOverflow
                                    } else {
                                        RawTiledCapture::NotNeeded
                                    },
                                    content_hash: None,
                                });
                            }
                        }
                    }
                    TiledSubresourceBaseline::UnuploadedZero => {
                        if !self.subresource_has_nonzero_guest(guest_bytes, idx) {
                            continue;
                        }
                        subs.push(idx);
                        snaps.push(self.capture_subresource_snapshot_guest(
                            guest_bytes,
                            idx,
                            capture_raw,
                        ));
                    }
                    TiledSubresourceBaseline::Invalidated => {
                        let snap =
                            self.capture_subresource_snapshot_guest(guest_bytes, idx, capture_raw);
                        if matches!(snap.raw_tiled, RawTiledCapture::CoveringRangeOverflow)
                            && let Some(prev) = detiled_prev
                        {
                            let range = sub.logical_offset..sub.logical_offset + sub.logical_size;
                            if snap.detiled.as_slice() == &prev[range] {
                                continue;
                            }
                        }
                        subs.push(idx);
                        snaps.push(snap);
                    }
                }
            }
            if subs.is_empty() {
                self.record_clean_scan();
                return None;
            }
            return Some((subs, Some(snaps)));
        }

        if let Some(prev) = detiled_prev {
            // One-cycle fallback when a detiled baseline exists without a raw baseline.
            let mut subs = Vec::new();
            let mut snaps = Vec::new();
            for (idx, sub) in self.layout.subresources.iter().enumerate() {
                let snap = self.capture_subresource_snapshot_guest(guest_bytes, idx, capture_raw);
                let range = sub.logical_offset..sub.logical_offset + sub.logical_size;
                if snap.detiled.as_slice() != &prev[range] {
                    subs.push(idx);
                    snaps.push(snap);
                }
            }
            if subs.is_empty() {
                self.record_clean_scan();
                return None;
            }
            return Some((subs, Some(snaps)));
        }

        // A texture with no baseline at all. Skip what still has the bytes that were uploaded:
        // uploading them again would cost as much as the first time, and would replace whatever
        // the GPU rendered into the texture since.
        let mut hashes = arriving::Hashes::default();
        let (mut skipped, mut skipped_bytes) = (0u64, 0u64);
        let subs: Vec<usize> = (0..self.layout.subresources.len())
            .filter(|&idx| {
                let uploaded = if !capture_raw {
                    st.uploaded_hashes.get(idx).copied().flatten()
                } else {
                    None
                };
                if let Some((hash, len)) = uploaded {
                    let Some(whole) = self.tiled_covering_byte_range(idx, self.layout.total_size)
                    else {
                        return false;
                    };
                    let cur_len = guest_bytes.committed_bytes_in(&whole);
                    if cur_len < len {
                        return false;
                    }
                    if cur_len == len && hashes.of_guest(guest_bytes, whole).0 == hash {
                        skipped += 1;
                        skipped_bytes += self.layout.subresources[idx].logical_size as u64;
                        return false;
                    }
                } else if self.given_back(&st, idx, guest_bytes) {
                    return false;
                }
                self.subresource_has_nonzero_guest(guest_bytes, idx)
            })
            .collect();
        if let Some(telemetry) = self.telemetry.as_ref()
            && hashes.bytes > 0
        {
            telemetry.record_reupload_check(hashes.bytes, skipped, skipped_bytes);
        }
        if subs.is_empty() {
            self.record_clean_scan();
            return None;
        }
        Some((subs, None))
    }

    /// Compare guest UMA memory against the last flushed baseline (zero-detile raw check for
    /// mapped/ever-mapped tiled textures; detiling dirty tiled subresources ONCE) and return a
    /// [`PreparedTextureUpload`] ready for [`super::TextureUploadBatch`], or `None` when all
    /// subresources are clean or unreadable.
    pub(crate) fn prepare_dirty_upload(
        self: &Arc<Self>,
        host: &Arc<dyn HostGpu>,
        inline_trace: bool,
        owner_resource: Option<Arc<super::super::ResourceInner>>,
    ) -> GpuResult<Option<PreparedTextureUpload>> {
        if self.destroyed.load(Ordering::Acquire) {
            self.dstorage_dirty.store(false, Ordering::Release);
            return Ok(None);
        }
        let Some(pinned) = self.pin_readable_guest_bytes() else {
            self.dstorage_dirty.store(false, Ordering::Release);
            self.record_clean_scan();
            return Ok(None);
        };
        // Clear strictly before reading `guest_bytes` so a concurrent DirectStorage completion
        // either precedes this read (and is observed below) or follows it (and re-arms the flag).
        self.dstorage_dirty.store(false, Ordering::Release);
        let guest_bytes = pinned.as_guest_bytes();
        let Some((dirty_subs, pre_snapped)) = self.scan_dirty_subresources(&guest_bytes) else {
            drop(pinned);
            return Ok(None);
        };
        // Capture snapshots strictly under the same `pinned` guard so there is zero TOCTOU between
        // dirty detection and snapshot capture, and drop `pinned` before returning.
        let snapshots = match pre_snapped {
            Some(snaps) => snaps,
            None => {
                let capture_raw = self.needs_tiled_raw_baseline();
                dirty_subs
                    .iter()
                    .map(|&idx| {
                        self.capture_subresource_snapshot_guest(&guest_bytes, idx, capture_raw)
                    })
                    .collect()
            }
        };
        drop(pinned);
        self.prepare_upload_from_subs(
            host,
            &dirty_subs,
            Some(snapshots),
            inline_trace,
            owner_resource,
        )
    }

    pub(in super::super) fn prepare_upload_from_subs(
        self: &Arc<Self>,
        host: &Arc<dyn HostGpu>,
        subresources: &[usize],
        pre_snapped: Option<Vec<PreparedSubresourceSnapshot>>,
        inline_trace: bool,
        owner_resource: Option<Arc<super::super::ResourceInner>>,
    ) -> GpuResult<Option<PreparedTextureUpload>> {
        if self.destroyed.load(Ordering::Acquire) || subresources.is_empty() {
            return Ok(None);
        }
        let total_subs = self.layout.subresources.len();
        let mut valid_subs: Vec<usize> = subresources
            .iter()
            .copied()
            .filter(|&idx| idx < total_subs)
            .collect();
        if valid_subs.is_empty() {
            return Ok(None);
        }
        valid_subs.sort_unstable();
        valid_subs.dedup();
        let (plans, staging_total, dst_offset_align, unpack_b4g4r4a4) =
            self.compute_staging_plans(&valid_subs)?;
        if staging_total == 0 {
            return Ok(None);
        }
        let snapshots = if let Some(mut provided) = pre_snapped {
            provided.sort_unstable_by_key(|snap| snap.sub_idx);
            provided
        } else {
            let Some(pinned) = self.pin_readable_guest_bytes() else {
                return Ok(None);
            };
            let guest_bytes = pinned.as_guest_bytes();
            let capture_raw = self.needs_tiled_raw_baseline();
            let snaps = plans
                .iter()
                .map(|plan| {
                    self.capture_subresource_snapshot_guest(&guest_bytes, plan.sub_idx, capture_raw)
                })
                .collect();
            drop(pinned);
            snaps
        };
        Ok(Some(PreparedTextureUpload {
            backing: Arc::clone(self),
            host: Arc::clone(host),
            valid_subs,
            plans,
            snapshots,
            staging_total,
            dst_offset_align,
            unpack_b4g4r4a4,
            inline_trace,
            owner_resource,
        }))
    }

    /// For tiled textures with pending unpopulated subresources (and not mapped), scan ONLY those
    /// still-unpopulated subresources and upload any that have become non-zero.
    ///
    /// Returns `Ok(0)` with zero guest reads once all pending subresources have been populated.
    /// Linear textures and mapped tiled textures delegate to [`Self::upload_dirty_subresources`].
    pub(crate) fn upload_pending_subresources(&self, host: &Arc<dyn HostGpu>) -> GpuResult<u64> {
        if self.destroyed.load(Ordering::Acquire) {
            self.dstorage_dirty.store(false, Ordering::Release);
            return Ok(0);
        }
        if !self.layout.is_tiled()
            || self.ever_mapped.load(Ordering::Acquire)
            || self.map_count.load(Ordering::Acquire) > 0
            || self.dstorage_dirty.load(Ordering::Acquire)
        {
            return self.upload_dirty_subresources(host);
        }
        if !self.has_pending.load(Ordering::Acquire) {
            return Ok(0);
        }
        let Some(pinned) = self.pin_readable_guest_bytes() else {
            self.dstorage_dirty.store(false, Ordering::Release);
            let streak = self.record_clean_scan();
            if streak == LINEAR_COLD_STREAK_THRESHOLD {
                self.notify_tracker_reclassify();
            }
            return Ok(0);
        };
        let guest_bytes = pinned.as_guest_bytes();
        let watched_cold = self.clean_submit_streak() >= LINEAR_COLD_STREAK_THRESHOLD
            && self.is_watched_and_referred();
        let mut newly_populated: Vec<usize> = {
            let mut st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
            if self.destroyed.load(Ordering::Acquire) || st.pending_unpopulated.is_empty() {
                self.has_pending.store(false, Ordering::Release);
                drop(pinned);
                return Ok(0);
            }
            let _cost = crate::frame_cost::scope(crate::frame_cost::Category::TexturePinScan);
            let pending = std::mem::take(&mut st.pending_unpopulated);
            let found = pending
                .iter()
                .copied()
                .filter(|&idx| {
                    self.should_scan_pending_level(&mut st, idx, &guest_bytes, watched_cold)
                })
                .collect();
            st.pending_unpopulated = pending;
            found
        };
        if newly_populated.is_empty() {
            drop(pinned);
            let streak = self.record_clean_scan();
            if streak == LINEAR_COLD_STREAK_THRESHOLD {
                self.notify_tracker_reclassify();
            }
            return Ok(0);
        }
        newly_populated.sort_unstable();
        newly_populated.dedup();
        let capture_raw = self.needs_tiled_raw_baseline();
        let snapshots: Vec<PreparedSubresourceSnapshot> = newly_populated
            .iter()
            .map(|&idx| self.capture_subresource_snapshot_guest(&guest_bytes, idx, capture_raw))
            .collect();
        drop(pinned);
        self.upload_subresources_with_snapshots(host, &newly_populated, Some(snapshots))
    }

    /// Compare guest UMA memory against the last flushed baseline (or check for any non-zero byte
    /// when never flushed) and asynchronously upload only dirty subresources.
    ///
    /// Performs zero-detile raw checks on clean mapped/ever-mapped tiled subresources, detiles
    /// dirty tiled subresources ONCE, and passes the pre-captured snapshots into
    /// [`Self::upload_subresources_with_snapshots`]. Never holds `upload_state` or guest memory
    /// pins across upload submission. Returns `0` with zero GPU work when the range is unreadable
    /// or all subresources are clean.
    pub(crate) fn upload_dirty_subresources(&self, host: &Arc<dyn HostGpu>) -> GpuResult<u64> {
        if self.destroyed.load(Ordering::Acquire) {
            self.dstorage_dirty.store(false, Ordering::Release);
            return Ok(0);
        }
        let Some(pinned) = self.pin_readable_guest_bytes() else {
            self.dstorage_dirty.store(false, Ordering::Release);
            let streak = self.record_clean_scan();
            if streak == self.cold_streak_threshold() {
                self.notify_tracker_reclassify();
            }
            return Ok(0);
        };
        // Clear strictly before reading `guest_bytes` so a concurrent DirectStorage completion
        // either precedes this read (and is observed below) or follows it (and re-arms the flag).
        self.dstorage_dirty.store(false, Ordering::Release);
        let guest_bytes = pinned.as_guest_bytes();
        let Some((dirty_subs, pre_snapped)) = self.scan_dirty_subresources(&guest_bytes) else {
            drop(pinned);
            if self.clean_submit_streak() == self.cold_streak_threshold() {
                self.notify_tracker_reclassify();
            }
            return Ok(0);
        };
        // For tiled textures without pre-captured snapshots, capture under the SAME pin before
        // dropping `pinned`; linear textures keep `in_place_linear` zero-extra-alloc in
        // `upload_subresources_with_snapshots` (which pins strictly around its memcpy and drops
        // before host staging).
        let pre_snapped = match pre_snapped {
            Some(snaps) => Some(snaps),
            None if self.layout.is_tiled() => {
                let capture_raw = self.needs_tiled_raw_baseline();
                Some(
                    dirty_subs
                        .iter()
                        .map(|&idx| {
                            self.capture_subresource_snapshot_guest(&guest_bytes, idx, capture_raw)
                        })
                        .collect(),
                )
            }
            None => None,
        };
        drop(pinned);
        self.upload_subresources_with_snapshots(host, &dirty_subs, pre_snapped)
    }

    /// Wait for any pending upload submissions owned by this backing and destroy staging buffers.
    ///
    /// For a shared device-wide reaper, waits only up to this backing's `last_submitted_value`
    /// without destroying the shared fence (`DeviceState::drop` drains and destroys it). For a
    /// standalone test reaper, drains and destroys its fence as well.
    ///
    /// Returns `true` when the owning texture may be safely destroyed, or `false` if waiting
    /// failed so the caller must leave the texture alive.
    pub(crate) fn destroy_host_resources(&self, host: &dyn HostGpu) -> bool {
        {
            let (lock, _) = &self.batch_gate;
            let mut gate = lock.lock().unwrap_or_else(|p| p.into_inner());
            gate.destroyed = true;
        }
        {
            let _st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
            self.destroyed.store(true, Ordering::SeqCst);
            self.has_pending.store(false, Ordering::Release);
        }
        self.leave_watch();
        self.notify_tracker_remove();
        // Wait for any batch that already passed the pre-record gate for this backing to finish
        // recording, submitting, and writing `last_submitted_value` before reading that ticket.
        // Holds no other locks while waiting and never waits on `first_upload_order()` or a
        // staging memcpy.
        {
            let (lock, cvar) = &self.batch_gate;
            let mut gate = lock.lock().unwrap_or_else(|p| p.into_inner());
            while gate.active_batches > 0 {
                gate = cvar.wait(gate).unwrap_or_else(|p| p.into_inner());
            }
        }
        let last_val = self
            .upload_state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .last_submitted_value;
        if !self.reaper.is_shared() {
            self.reaper.drain_and_destroy(host)
        } else if last_val == 0 {
            true
        } else {
            self.reaper.wait_for_ticket(host, last_val)
        }
    }
}

impl Drop for XboxTextureGuestBacking {
    fn drop(&mut self) {
        self.notify_tracker_remove();
    }
}
