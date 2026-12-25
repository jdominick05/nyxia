//! Guest UMA texture backing metadata, dirty tracking, detiling, and upload preparation.

use std::ops::Range;
#[cfg(test)]
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use gantry_host_api::command::{
    Barrier, BufferTextureCopy, CommandListKind, Extent3, Offset3, TextureSubresource,
};
use gantry_host_api::resource::{
    Format, ResourceState as GpuResourceState, SubresourceRange, TextureAspect,
};
use gantry_host_api::{BufferId, GpuError, GpuResult, HostGpu, TextureId};

use super::super::gfx10_swizzle::{
    DetileParams2d, DetileParams3d, covering_byte_range_2d, covering_byte_range_3d,
    detile_subresource_2d, detile_subresource_3d, subresource_has_nonzero_2d,
    subresource_has_nonzero_3d,
};
use super::super::{
    DYNAMIC_XBOX_TEXTURE_COLD_STREAK_THRESHOLD, LINEAR_COLD_STREAK_THRESHOLD,
    committed_readable_prefix_len, is_committed_readable_guest_range,
};
use super::batch::{PreparedTextureUpload, SubresourceStagingPlan};
use super::layout::{XboxTextureLayout, has_any_nonzero_byte, lcm_u64};
use super::staging::XboxTextureStagingReaper;
use crate::exports::VirtualAllocationQueryCallback;
use crate::types::{
    D3D12_TEXTURE_DATA_PITCH_ALIGNMENT, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, DXGI_FORMAT,
    DXGI_FORMAT_B4G4R4A4_UNORM, dxgi_format_block_info, unpack_b4g4r4a4_to_b8g8r8a8,
};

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
    pub(in super::super) bytes: Vec<u8>,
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
}

pub(in super::super) struct XboxTextureUploadState {
    last_submitted_value: u64,
    pub(in super::super) last_flushed: Option<Vec<u8>>,
    pub(in super::super) raw_tiled_baseline: Option<TiledRawBaseline>,
    /// Subresource indices of a tiled texture that were all-zero (or unreadable) at creation time
    /// and await async population (e.g. DirectStorage streaming).
    pub(in super::super) pending_unpopulated: Vec<usize>,
}

impl Default for XboxTextureUploadState {
    fn default() -> Self {
        Self {
            last_submitted_value: 0,
            last_flushed: None,
            raw_tiled_baseline: None,
            pending_unpopulated: Vec::new(),
        }
    }
}

/// Guest UMA backing metadata and deadlock-free asynchronous staging-upload state for an Xbox
/// placed or committed color texture.
pub(crate) struct XboxTextureGuestBacking {
    pub(crate) base_addr: usize,
    pub(crate) layout: XboxTextureLayout,
    pub(crate) query: VirtualAllocationQueryCallback,
    pub(crate) guest_dxgi_format: DXGI_FORMAT,
    pub(crate) host_format: Format,
    pub(crate) tex_id: TextureId,
    pub(crate) map_count: AtomicU32,
    pub(crate) ever_mapped: AtomicBool,
    upload_count: AtomicU32,
    clean_submit_streak: AtomicU32,
    has_pending: AtomicBool,
    in_dormant: AtomicBool,
    dormant_wake: OnceLock<Arc<AtomicBool>>,
    destroyed: AtomicBool,
    #[cfg(test)]
    detile_count: AtomicUsize,
    tracked_states: Mutex<Vec<GpuResourceState>>,
    reaper: Arc<XboxTextureStagingReaper>,
    pub(in super::super) upload_state: Mutex<XboxTextureUploadState>,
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
            guest_dxgi_format,
            host_format,
            tex_id,
            map_count: AtomicU32::new(0),
            ever_mapped: AtomicBool::new(false),
            upload_count: AtomicU32::new(0),
            clean_submit_streak: AtomicU32::new(0),
            has_pending: AtomicBool::new(false),
            in_dormant: AtomicBool::new(false),
            dormant_wake: OnceLock::new(),
            destroyed: AtomicBool::new(false),
            #[cfg(test)]
            detile_count: AtomicUsize::new(0),
            tracked_states: Mutex::new(vec![initial_state; count]),
            reaper,
            upload_state: Mutex::new(XboxTextureUploadState::default()),
        }
    }

    /// Attach the owning [`super::super::UploadTracker`]'s dormant-reactivation flag.
    #[inline]
    pub(crate) fn set_dormant_wake(&self, flag: &Arc<AtomicBool>) {
        let _ = self.dormant_wake.set(Arc::clone(flag));
    }

    /// Return `true` when this backing has a dormant-reactivation flag attached.
    #[inline]
    pub(crate) fn has_dormant_wake(&self) -> bool {
        self.dormant_wake.get().is_some()
    }

    /// Record whether this backing currently sits in `UploadTracker`'s dormant list.
    #[inline]
    pub(crate) fn set_in_dormant(&self, dormant: bool) {
        self.in_dormant.store(dormant, Ordering::Release);
    }

    /// Signal the owning `UploadTracker` to reactivate this backing if it is currently dormant.
    #[inline]
    pub(crate) fn wake_from_dormant(&self) {
        if self.in_dormant.load(Ordering::Acquire)
            && let Some(flag) = self.dormant_wake.get()
        {
            flag.store(true, Ordering::Release);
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
        let mut st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
        let has = !subs.is_empty();
        st.pending_unpopulated = subs;
        self.has_pending.store(has, Ordering::Release);
        if has {
            self.wake_from_dormant();
        }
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

    /// Record a completed clean dirty-subresource compare (saturating at `u32::MAX`).
    #[inline]
    pub(crate) fn record_clean_scan(&self) {
        let _ =
            self.clean_submit_streak
                .try_update(Ordering::AcqRel, Ordering::Acquire, |streak| {
                    streak.checked_add(1)
                });
    }

    /// Reset the clean-scan streak so the backing remains on the hot every-submit scan path.
    #[inline]
    pub(crate) fn record_dirty_upload(&self) {
        self.clean_submit_streak.store(0, Ordering::Release);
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

    /// Mark this backing destroyed so weak tracker entries never issue uploads against it.
    pub(crate) fn mark_destroyed(&self) {
        let _st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
        self.destroyed.store(true, Ordering::Release);
        self.has_pending.store(false, Ordering::Release);
        self.wake_from_dormant();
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
        if self.layout.total_size == 0 {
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
        let mut out = vec![0u8; sub.logical_size];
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

    /// Atomically capture a subresource snapshot from `guest_bytes`.
    ///
    /// For tiled textures with `capture_raw_baseline == true` and a valid covering byte range,
    /// copies the clamped raw tiled range ONCE and detiles directly from that copy so the
    /// committed raw baseline and uploaded detiled pixels can never disagree under concurrent
    /// guest CPU writes (TOCTOU-safe).
    fn capture_subresource_snapshot(
        &self,
        guest_bytes: &[u8],
        sub_idx: usize,
        capture_raw_baseline: bool,
    ) -> PreparedSubresourceSnapshot {
        let sub = &self.layout.subresources[sub_idx];
        if !self.layout.is_tiled() {
            return PreparedSubresourceSnapshot {
                sub_idx,
                detiled: guest_bytes[sub.offset..sub.offset + sub.size].to_vec(),
                raw_tiled: RawTiledCapture::NotNeeded,
            };
        }
        if !capture_raw_baseline {
            return PreparedSubresourceSnapshot {
                sub_idx,
                detiled: self.detile_tiled_subresource(guest_bytes, sub_idx, false),
                raw_tiled: RawTiledCapture::NotNeeded,
            };
        }
        match self.tiled_covering_byte_range(sub_idx, guest_bytes.len()) {
            Some(range) => {
                let raw_bytes = guest_bytes[range.clone()].to_vec();
                let detiled = self.detile_tiled_subresource(&raw_bytes, sub_idx, true);
                PreparedSubresourceSnapshot {
                    sub_idx,
                    detiled,
                    raw_tiled: RawTiledCapture::Captured {
                        range,
                        bytes: raw_bytes,
                    },
                }
            }
            None => PreparedSubresourceSnapshot {
                sub_idx,
                detiled: self.detile_tiled_subresource(guest_bytes, sub_idx, false),
                raw_tiled: RawTiledCapture::CoveringRangeOverflow,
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
    pub(crate) fn upload_initial_or_mark_pending(
        &self,
        host: &Arc<dyn HostGpu>,
        allow_initial_upload: bool,
        track_pending_if_zero: bool,
    ) -> u64 {
        if self.destroyed.load(Ordering::Acquire) {
            return 0;
        }
        let sub_count = self.layout.subresources.len();
        if !self.layout.is_tiled() {
            if !allow_initial_upload {
                return 0;
            }
            let readable_len = self.readable_guest_len();
            if readable_len == 0 {
                return 0;
            }
            // SAFETY: `readable_guest_len` verified `[base_addr .. base_addr + readable_len)` is
            // committed, readable, and bounded by `isize::MAX`.
            let guest_bytes =
                unsafe { std::slice::from_raw_parts(self.base_addr as *const u8, readable_len) };
            if has_any_nonzero_byte(guest_bytes) {
                let all_subs: Vec<usize> = (0..sub_count).collect();
                return self.upload_subresources(host, &all_subs).unwrap_or(0);
            }
            return 0;
        }

        if !allow_initial_upload {
            return 0;
        }
        let readable_len = self.readable_guest_len();
        if readable_len == 0 {
            if track_pending_if_zero && sub_count > 0 {
                let mut st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
                st.pending_unpopulated = (0..sub_count).collect();
                self.has_pending.store(true, Ordering::Release);
            }
            return 0;
        }
        // SAFETY: `readable_guest_len` verified `[base_addr .. base_addr + readable_len)` is
        // committed, readable, and bounded by `isize::MAX`.
        let guest_bytes =
            unsafe { std::slice::from_raw_parts(self.base_addr as *const u8, readable_len) };
        let mut nonzero = Vec::new();
        let mut zero = Vec::new();
        for idx in 0..sub_count {
            if self.subresource_has_nonzero(guest_bytes, idx) {
                nonzero.push(idx);
            } else {
                zero.push(idx);
            }
        }
        if track_pending_if_zero && !zero.is_empty() {
            let mut st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
            st.pending_unpopulated = zero;
            self.has_pending.store(true, Ordering::Release);
            self.wake_from_dormant();
        }
        if nonzero.is_empty() {
            0
        } else {
            self.upload_subresources(host, &nonzero).unwrap_or(0)
        }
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
            for snap in snapshots {
                let sub = &self.layout.subresources[snap.sub_idx];
                total_guest_bytes = total_guest_bytes.saturating_add(sub.logical_size as u64);
            }
            return total_guest_bytes;
        }
        if !is_tiled {
            let snap_len = self.layout.total_size;
            let prev = st.last_flushed.get_or_insert_with(|| vec![0u8; snap_len]);
            if prev.len() != snap_len {
                *prev = vec![0u8; snap_len];
            }
            for snap in snapshots {
                let sub = &self.layout.subresources[snap.sub_idx];
                prev[sub.offset..sub.offset + sub.size].copy_from_slice(&snap.detiled);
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
                            bytes: vec![0u8; total_size],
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
                            bytes: vec![0u8; total_size],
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
                    baseline.sub_states[snap.sub_idx] = TiledSubresourceBaseline::Captured(range);
                    if let Some(prev) = st.last_flushed.as_mut()
                        && prev.len() == logical_total
                    {
                        prev[sub.logical_offset..sub.logical_offset + sub.logical_size]
                            .copy_from_slice(&snap.detiled);
                    }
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
                        .get_or_insert_with(|| vec![0u8; logical_total]);
                    if prev.len() != logical_total {
                        *prev = vec![0u8; logical_total];
                    }
                    prev[sub.logical_offset..sub.logical_offset + sub.logical_size]
                        .copy_from_slice(&snap.detiled);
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
        st.last_submitted_value = st.last_submitted_value.max(ticket);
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
        let total_guest_bytes = self.commit_baselines_locked(&mut st, valid_subs, snapshots);
        if !st.pending_unpopulated.is_empty() {
            st.pending_unpopulated
                .retain(|idx| valid_subs.binary_search(idx).is_err());
            self.has_pending
                .store(!st.pending_unpopulated.is_empty(), Ordering::Release);
        }
        if total_guest_bytes > 0 {
            self.record_dirty_upload();
            self.record_completed_upload();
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

        let readable_len = if pre_snapped.is_some() {
            self.layout.total_size
        } else {
            let len = self.readable_guest_len();
            if len == 0 {
                return Ok(0);
            }
            len
        };
        let is_tiled = self.layout.is_tiled();
        let (plans, staging_total, _dst_offset_align, unpack_b4g4r4a4) =
            self.compute_staging_plans(&valid_subs)?;
        if staging_total == 0 {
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

        let in_place_linear = pre_snapped.is_none() && !is_tiled && !unpack_b4g4r4a4;
        let mut snapshots: Vec<PreparedSubresourceSnapshot> = Vec::new();
        if in_place_linear {
            // SAFETY: `readable_guest_len` verified `[base_addr .. base_addr + readable_len)` is
            // committed, readable, and bounded by `isize::MAX`.
            let guest_bytes =
                unsafe { std::slice::from_raw_parts(self.base_addr as *const u8, readable_len) };
            let snap_len = self.layout.total_size;
            let prev = st.last_flushed.get_or_insert_with(|| vec![0u8; snap_len]);
            if prev.len() != snap_len {
                *prev = vec![0u8; snap_len];
            }
            for plan in &plans {
                let sub = &self.layout.subresources[plan.sub_idx];
                let range = sub.offset..sub.offset + sub.size;
                prev[range.clone()].copy_from_slice(&guest_bytes[range]);
            }
        } else if let Some(provided) = pre_snapped {
            snapshots = provided;
            snapshots.sort_unstable_by_key(|snap| snap.sub_idx);
        } else {
            // SAFETY: `readable_guest_len` verified `[base_addr .. base_addr + readable_len)` is
            // committed, readable, and bounded by `isize::MAX`.
            let guest_bytes =
                unsafe { std::slice::from_raw_parts(self.base_addr as *const u8, readable_len) };
            let capture_raw = self.needs_tiled_raw_baseline();
            snapshots.reserve(plans.len());
            for plan in &plans {
                snapshots.push(self.capture_subresource_snapshot(
                    guest_bytes,
                    plan.sub_idx,
                    capture_raw,
                ));
            }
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

        let cmd = match host.create_command_list(CommandListKind::Graphics) {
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
        if !st.pending_unpopulated.is_empty() {
            st.pending_unpopulated
                .retain(|idx| valid_subs.binary_search(idx).is_err());
            self.has_pending
                .store(!st.pending_unpopulated.is_empty(), Ordering::Release);
        }
        if total_guest_bytes > 0 {
            self.record_dirty_upload();
            self.record_completed_upload();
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
            return Ok(None);
        }
        if !self.layout.is_tiled()
            || self.ever_mapped.load(Ordering::Acquire)
            || self.map_count.load(Ordering::Acquire) > 0
        {
            return self.prepare_dirty_upload(host, inline_trace, owner_resource);
        }
        if !self.has_pending.load(Ordering::Acquire) {
            return Ok(None);
        }
        let readable_len = self.readable_guest_len();
        if readable_len == 0 {
            return Ok(None);
        }
        let newly_populated: Vec<usize> = {
            let st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
            if self.destroyed.load(Ordering::Acquire) || st.pending_unpopulated.is_empty() {
                self.has_pending.store(false, Ordering::Release);
                return Ok(None);
            }
            // SAFETY: `readable_guest_len` verified `[base_addr .. base_addr + readable_len)` is
            // committed, readable, and bounded by `isize::MAX`.
            let guest_bytes =
                unsafe { std::slice::from_raw_parts(self.base_addr as *const u8, readable_len) };
            st.pending_unpopulated
                .iter()
                .copied()
                .filter(|&idx| self.subresource_has_nonzero(guest_bytes, idx))
                .collect()
        };
        if newly_populated.is_empty() {
            self.record_clean_scan();
            return Ok(None);
        }
        self.prepare_upload_from_subs(host, &newly_populated, None, inline_trace, owner_resource)
    }

    /// Scan guest UMA memory against the stored baseline (`raw_tiled_baseline` for tiled textures
    /// with zero allocation and zero CPU detiling on clean subresources, falling back to detiled
    /// `last_flushed` only before a raw baseline exists or when `covering_byte_range_*` overflows).
    ///
    /// Returns `None` when destroyed or when all subresources are clean (recording a clean scan),
    /// or `Some((dirty_subs, pre_snapped))` when at least one subresource must upload.
    fn scan_dirty_subresources(
        &self,
        readable_len: usize,
    ) -> Option<(Vec<usize>, Option<Vec<PreparedSubresourceSnapshot>>)> {
        let is_tiled = self.layout.is_tiled();
        let st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
        if self.destroyed.load(Ordering::Acquire) {
            return None;
        }
        // SAFETY: `readable_guest_len` verified `[base_addr .. base_addr + readable_len)` is
        // committed, readable, and bounded by `isize::MAX`.
        let guest_bytes =
            unsafe { std::slice::from_raw_parts(self.base_addr as *const u8, readable_len) };

        if !is_tiled {
            let snap_len = self.layout.total_size;
            let subs: Vec<usize> = match st.last_flushed.as_ref() {
                Some(prev) if prev.len() == snap_len => self
                    .layout
                    .subresources
                    .iter()
                    .enumerate()
                    .filter_map(|(idx, sub)| {
                        let range = sub.offset..sub.offset + sub.size;
                        (guest_bytes[range.clone()] != prev[range]).then_some(idx)
                    })
                    .collect(),
                _ => (0..self.layout.subresources.len())
                    .filter(|&idx| self.subresource_has_nonzero(guest_bytes, idx))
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
                        match self.tiled_covering_byte_range(idx, readable_len) {
                            Some(cur_range) => {
                                // Fast path: compare raw guest bytes over the clamped covering
                                // range with ZERO heap allocation and ZERO CPU detiling.
                                // A clamped-range/length mismatch counts as dirty.
                                if cur_range == *prev_range
                                    && guest_bytes[cur_range.clone()]
                                        == raw.bytes[cur_range.clone()]
                                {
                                    continue;
                                }
                                let snap = if capture_raw {
                                    let raw_bytes = guest_bytes[cur_range.clone()].to_vec();
                                    let detiled =
                                        self.detile_tiled_subresource(&raw_bytes, idx, true);
                                    PreparedSubresourceSnapshot {
                                        sub_idx: idx,
                                        detiled,
                                        raw_tiled: RawTiledCapture::Captured {
                                            range: cur_range,
                                            bytes: raw_bytes,
                                        },
                                    }
                                } else {
                                    PreparedSubresourceSnapshot {
                                        sub_idx: idx,
                                        detiled: self.detile_tiled_subresource(
                                            guest_bytes,
                                            idx,
                                            false,
                                        ),
                                        raw_tiled: RawTiledCapture::NotNeeded,
                                    }
                                };
                                subs.push(idx);
                                snaps.push(snap);
                            }
                            None => {
                                let detiled =
                                    self.detile_tiled_subresource(guest_bytes, idx, false);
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
                                });
                            }
                        }
                    }
                    TiledSubresourceBaseline::UnuploadedZero => {
                        if !self.subresource_has_nonzero(guest_bytes, idx) {
                            continue;
                        }
                        subs.push(idx);
                        snaps.push(self.capture_subresource_snapshot(
                            guest_bytes,
                            idx,
                            capture_raw,
                        ));
                    }
                    TiledSubresourceBaseline::Invalidated => {
                        let snap = self.capture_subresource_snapshot(guest_bytes, idx, capture_raw);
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
                let snap = self.capture_subresource_snapshot(guest_bytes, idx, capture_raw);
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

        let subs: Vec<usize> = (0..self.layout.subresources.len())
            .filter(|&idx| self.subresource_has_nonzero(guest_bytes, idx))
            .collect();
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
            return Ok(None);
        }
        let readable_len = self.readable_guest_len();
        if readable_len == 0 {
            return Ok(None);
        }
        let Some((dirty_subs, pre_snapped)) = self.scan_dirty_subresources(readable_len) else {
            return Ok(None);
        };
        self.prepare_upload_from_subs(host, &dirty_subs, pre_snapped, inline_trace, owner_resource)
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
            let readable_len = self.readable_guest_len();
            if readable_len == 0 {
                return Ok(None);
            }
            // SAFETY: `readable_guest_len` verified `[base_addr .. base_addr + readable_len)` is
            // committed, readable, and bounded by `isize::MAX`.
            let guest_bytes =
                unsafe { std::slice::from_raw_parts(self.base_addr as *const u8, readable_len) };
            let capture_raw = self.needs_tiled_raw_baseline();
            plans
                .iter()
                .map(|plan| {
                    self.capture_subresource_snapshot(guest_bytes, plan.sub_idx, capture_raw)
                })
                .collect()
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
            return Ok(0);
        }
        if !self.layout.is_tiled()
            || self.ever_mapped.load(Ordering::Acquire)
            || self.map_count.load(Ordering::Acquire) > 0
        {
            return self.upload_dirty_subresources(host);
        }
        if !self.has_pending.load(Ordering::Acquire) {
            return Ok(0);
        }
        let readable_len = self.readable_guest_len();
        if readable_len == 0 {
            return Ok(0);
        }
        let newly_populated: Vec<usize> = {
            let st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
            if self.destroyed.load(Ordering::Acquire) || st.pending_unpopulated.is_empty() {
                self.has_pending.store(false, Ordering::Release);
                return Ok(0);
            }
            // SAFETY: `readable_guest_len` verified `[base_addr .. base_addr + readable_len)` is
            // committed, readable, and bounded by `isize::MAX`.
            let guest_bytes =
                unsafe { std::slice::from_raw_parts(self.base_addr as *const u8, readable_len) };
            st.pending_unpopulated
                .iter()
                .copied()
                .filter(|&idx| self.subresource_has_nonzero(guest_bytes, idx))
                .collect()
        };
        if newly_populated.is_empty() {
            self.record_clean_scan();
            return Ok(0);
        }
        self.upload_subresources(host, &newly_populated)
    }

    /// Compare guest UMA memory against the last flushed baseline (or check for any non-zero byte
    /// when never flushed) and asynchronously upload only dirty subresources.
    ///
    /// Performs zero-detile raw checks on clean mapped/ever-mapped tiled subresources, detiles
    /// dirty tiled subresources ONCE, and passes the pre-captured snapshots into
    /// [`Self::upload_subresources_with_snapshots`]. Never holds `upload_state` across upload
    /// submission. Returns `0` with zero GPU work when the range is unreadable or all subresources
    /// are clean.
    pub(crate) fn upload_dirty_subresources(&self, host: &Arc<dyn HostGpu>) -> GpuResult<u64> {
        if self.destroyed.load(Ordering::Acquire) {
            return Ok(0);
        }
        let readable_len = self.readable_guest_len();
        if readable_len == 0 {
            return Ok(0);
        }
        let Some((dirty_subs, pre_snapped)) = self.scan_dirty_subresources(readable_len) else {
            return Ok(0);
        };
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
        let last_val = {
            let st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
            self.destroyed.store(true, Ordering::Release);
            self.has_pending.store(false, Ordering::Release);
            st.last_submitted_value
        };
        if !self.reaper.is_shared() {
            self.reaper.drain_and_destroy(host)
        } else if last_val == 0 {
            true
        } else {
            self.reaper.wait_for_ticket(host, last_val)
        }
    }
}
