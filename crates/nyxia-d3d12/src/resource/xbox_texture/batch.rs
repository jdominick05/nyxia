//! Batched staging-buffer submission for prepared Xbox UMA texture uploads.

use std::sync::Arc;

use gantry_host_api::command::CommandListKind;
use gantry_host_api::{GpuError, GpuResult, HostGpu};

use super::guest_backing::{
    BatchUploadGuard, PreparedSubresourceSnapshot, XboxTextureGuestBacking,
};

pub(super) struct SubresourceStagingPlan {
    pub(super) sub_idx: usize,
    pub(super) buffer_offset: u64,
    pub(super) dst_row_bytes: u32,
    pub(super) dst_row_pitch: u32,
    pub(super) dst_slice_pitch: u32,
}

/// Self-contained prepared upload snapshot for a single Xbox texture, ready to be bump-allocated
/// and submitted in a shared [`TextureUploadBatch`].
pub(crate) struct PreparedTextureUpload {
    pub(crate) backing: Arc<XboxTextureGuestBacking>,
    pub(super) host: Arc<dyn HostGpu>,
    pub(super) valid_subs: Vec<usize>,
    pub(super) plans: Vec<SubresourceStagingPlan>,
    pub(super) snapshots: Vec<PreparedSubresourceSnapshot>,
    pub(super) staging_total: u64,
    pub(super) dst_offset_align: u64,
    pub(super) unpack_b4g4r4a4: bool,
    pub(super) inline_trace: bool,
    pub(super) owner_resource: Option<Arc<super::super::ResourceInner>>,
}

/// Entry whose backing has passed the pre-record destruction gate for this chunk.
///
/// Dropping the last reference to an `owner_resource` can re-enter `destroy_host_resources`, which
/// waits for every guard of its backing. `flush_chunk` therefore keeps all owners of a chunk alive
/// until the chunk holds no guard any more.
struct GuardedBatchEntry {
    guard: BatchUploadGuard,
    entry: PreparedTextureUpload,
    base_offset: u64,
}

/// Accumulates [`PreparedTextureUpload`] entries across one `UploadTracker::flush_all_mapped`
/// or `UploadTracker::flush_first_uploads` pass, bump-allocates them into a single reusable
/// staging buffer chunk (splitting only when a chunk exceeds [`super::BATCH_STAGING_CHUNK_BYTES`]),
/// records all barriers and copies into one command list per chunk, and commits `last_flushed` /
/// `pending_unpopulated` ONLY after the single batched `submit` succeeds (leaving snapshots
/// untouched on error).
///
/// Per-backing destruction exclusion (`BatchUploadGuard`) is acquired only after staging memcpy
/// completes and right before recording barriers/copies, so a destroying thread never waits for a
/// 32 MiB CPU copy. Any texture destroyed before recording is omitted; if recording or submission
/// is still refused with [`GpuError::InvalidHandle`] because one member's host handle disappeared,
/// surviving members retry once against the same staging buffer.
pub(crate) struct TextureUploadBatch {
    chunk_limit: u64,
    entries: Vec<(PreparedTextureUpload, u64)>,
    chunk_bytes: u64,
    /// Textures of failed chunks that the caller has to see to.
    refused: Vec<Arc<XboxTextureGuestBacking>>,
    /// Every live texture of a failed chunk.
    failed: Vec<Arc<XboxTextureGuestBacking>>,
}

impl XboxTextureGuestBacking {
    /// For a texture the GPU can write whose first upload was refused: the submission that goes on
    /// without it may write it, so what guest memory holds now is taken as sent. Neither a retry
    /// nor a later descriptor then puts it over what the GPU wrote; what the title writes from
    /// here on is sent as usual.
    pub(crate) fn give_up_first_upload(self: &Arc<Self>, host: &Arc<dyn HostGpu>) {
        if !self.never_uploaded() {
            return;
        }
        if let Ok(Some(upload)) = self.prepare_first_upload(host, false) {
            let _ = self.commit_uploaded_snapshots(0, &[], &upload.valid_subs, upload.snapshots);
        }
    }
}

impl TextureUploadBatch {
    pub(crate) fn new(chunk_limit: u64) -> Self {
        Self {
            chunk_limit: chunk_limit.max(1),
            entries: Vec::new(),
            chunk_bytes: 0,
            refused: Vec::new(),
            failed: Vec::new(),
        }
    }

    /// Since the last call: the textures that no memory or no time could be found for, which are
    /// still dirty and need another look where nothing else gives them one, and every texture the
    /// GPU can write whose chunk failed.
    pub(crate) fn take_refused(&mut self) -> Vec<Arc<XboxTextureGuestBacking>> {
        std::mem::take(&mut self.refused)
    }

    /// Since the last call: every texture of a failed chunk that was not destroyed meanwhile.
    pub(crate) fn take_failed(&mut self) -> Vec<Arc<XboxTextureGuestBacking>> {
        std::mem::take(&mut self.failed)
    }

    pub(crate) fn push<F>(&mut self, upload: PreparedTextureUpload, mut on_chunk: F)
    where
        F: FnMut(GpuResult<(u64, u64, u64)>),
    {
        if !self.entries.is_empty() {
            let same_host = Arc::ptr_eq(&self.entries[0].0.host, &upload.host)
                && Arc::ptr_eq(self.entries[0].0.backing.reaper(), upload.backing.reaper());
            let aligned_base = self
                .chunk_bytes
                .checked_next_multiple_of(upload.dst_offset_align);
            let fits = same_host
                && aligned_base
                    .and_then(|b| b.checked_add(upload.staging_total))
                    .is_some_and(|total| total <= self.chunk_limit);
            if !fits {
                on_chunk(self.flush_chunk());
            }
        }
        let base_offset = self
            .chunk_bytes
            .checked_next_multiple_of(upload.dst_offset_align)
            .unwrap_or(self.chunk_bytes);
        let new_total = base_offset.saturating_add(upload.staging_total);
        self.chunk_bytes = new_total;
        self.entries.push((upload, base_offset));
        if self.chunk_bytes >= self.chunk_limit {
            on_chunk(self.flush_chunk());
        }
    }

    pub(crate) fn flush<F>(&mut self, mut on_chunk: F)
    where
        F: FnMut(GpuResult<(u64, u64, u64)>),
    {
        if !self.entries.is_empty() {
            on_chunk(self.flush_chunk());
        }
    }

    /// Returns `Ok((textures_uploaded, total_guest_bytes, largest_single_bytes))`.
    ///
    /// A chunk that cannot go up costs its own textures and nothing else: each is counted and
    /// keeps what was sent of it before, and the caller's submission goes on. Only a lost device
    /// is an error here.
    fn flush_chunk(&mut self) -> GpuResult<(u64, u64, u64)> {
        // Members the stage found gone on the host and counted itself. They failed whatever the
        // rest of the chunk did.
        let mut gone = Vec::new();
        let members: Vec<_> = self
            .entries
            .iter()
            .map(|(entry, _)| Arc::clone(&entry.backing))
            .collect();
        let error = match self.stage_chunk(&mut gone) {
            Err(error) if !matches!(error, GpuError::DeviceLost) => error,
            result => {
                self.failed.append(&mut gone);
                return result;
            }
        };
        let shortage = matches!(error, GpuError::OutOfMemory | GpuError::Timeout);
        for backing in members {
            if backing.is_destroyed() {
                continue;
            }
            self.failed.push(Arc::clone(&backing));
            if gone.iter().any(|counted| Arc::ptr_eq(counted, &backing)) {
                continue;
            }
            backing.count_upload_failure(&error);
            if shortage || backing.gpu_writable() {
                self.refused.push(backing);
            }
        }
        Ok((0, 0, 0))
    }

    fn stage_chunk(
        &mut self,
        counted: &mut Vec<Arc<XboxTextureGuestBacking>>,
    ) -> GpuResult<(u64, u64, u64)> {
        let entries = std::mem::take(&mut self.entries);
        let chunk_total = std::mem::take(&mut self.chunk_bytes);
        let live_entries: Vec<(PreparedTextureUpload, u64)> = entries
            .into_iter()
            .filter(|(e, _)| !e.backing.is_destroyed())
            .collect();
        if live_entries.is_empty() || chunk_total == 0 {
            return Ok((0, 0, 0));
        }

        let host = Arc::clone(&live_entries[0].0.host);
        let reaper = Arc::clone(live_entries[0].0.backing.reaper());

        let staging_cost = crate::frame_cost::scope(crate::frame_cost::Category::TextureStaging);
        // Commit-nothing on batch error: `PreparedTextureUpload` snapshots never mutated
        // `last_flushed`, so preserving prior snapshots keeps zeroed subresources dirty for retry.
        let Some(fence) = reaper.ensure_fence_and_reap(&host)? else {
            return Ok((0, 0, 0));
        };

        let (staging_id, staging_capacity) =
            reaper.acquire_staging_buffer(host.as_ref(), chunk_total)?;

        let write_res = host
            .map_buffer(staging_id, 0, chunk_total)
            .and_then(|mut mapped| {
                let mut r = Ok(());
                let mut unpack_row = Vec::new();
                'outer: for (entry, base_offset) in &live_entries {
                    if entry.backing.is_destroyed() {
                        continue;
                    }
                    let is_tiled = entry.backing.layout.is_tiled();
                    for (plan_idx, plan) in entry.plans.iter().enumerate() {
                        let snap = entry.snapshots[plan_idx].detiled.as_slice();
                        crate::frame_cost::add_upload_staged_bytes(snap.len() as u64);
                        if let Err(e) = entry.backing.write_snapshot_to_mapped(
                            &mut mapped,
                            *base_offset,
                            plan,
                            snap,
                            is_tiled,
                            entry.unpack_b4g4r4a4,
                            &mut unpack_row,
                        ) {
                            r = Err(e);
                            break 'outer;
                        }
                    }
                }
                host.unmap_buffer(mapped);
                r
            });
        if let Err(e) = write_res {
            host.destroy_buffer(staging_id);
            return Err(e);
        }

        drop(staging_cost);
        let submit_cost = crate::frame_cost::scope(crate::frame_cost::Category::TextureSubmit);

        // Acquire per-backing batch exclusion strictly AFTER the staging memcpy so a destroying
        // thread never waits for a 32 MiB CPU copy. Any texture destroyed before or during the
        // memcpy, or already absent on the host, is left out before recording.
        // Declared before the guards, so it drops after all of them on every path: the last
        // reference to an owner can drain the reaper, and that may wait for a guard of this batch.
        let _owners: Vec<_> = live_entries
            .iter()
            .filter_map(|(entry, _)| entry.owner_resource.clone())
            .collect();
        let mut guarded_entries: Vec<GuardedBatchEntry> = Vec::with_capacity(live_entries.len());
        let mut had_host_gone = false;
        let mut count_gone = |gone: &Arc<XboxTextureGuestBacking>| {
            if !gone.is_destroyed() {
                gone.count_upload_failure(&GpuError::InvalidHandle);
                counted.push(Arc::clone(gone));
            }
        };
        for (entry, base_offset) in live_entries {
            let Some(guard) = entry.backing.try_enter_batch() else {
                continue;
            };
            match host.texture_desc(entry.backing.tex_id) {
                Ok(_) => guarded_entries.push(GuardedBatchEntry {
                    guard,
                    entry,
                    base_offset,
                }),
                Err(GpuError::InvalidHandle) => {
                    drop(guard);
                    had_host_gone = true;
                    count_gone(&entry.backing);
                }
                Err(err) => {
                    drop(guard);
                    drop(guarded_entries);
                    host.destroy_buffer(staging_id);
                    return Err(err);
                }
            }
        }
        if guarded_entries.is_empty() {
            host.destroy_buffer(staging_id);
            return if had_host_gone {
                Err(GpuError::InvalidHandle)
            } else {
                Ok((0, 0, 0))
            };
        }
        let mut submitted_ticket: Option<u64> = None;
        let mut undefined_per_entry: Vec<Vec<usize>> = Vec::new();
        for attempt in 0..2 {
            let mut pre_barriers = Vec::new();
            let mut post_barriers = Vec::new();
            let mut copies = Vec::new();
            undefined_per_entry.clear();
            undefined_per_entry.reserve(guarded_entries.len());
            for guarded in &guarded_entries {
                let undef = guarded.entry.backing.collect_barriers_and_copies(
                    staging_id,
                    guarded.base_offset,
                    &guarded.entry.plans,
                    &mut pre_barriers,
                    &mut post_barriers,
                    &mut copies,
                );
                undefined_per_entry.push(undef);
            }

            let cmd_kind = CommandListKind::Graphics;
            let cmd = match reaper.acquire_command_list(host.as_ref(), cmd_kind) {
                Ok(c) => c,
                Err(e) => {
                    drop(guarded_entries);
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

            let attempt_err = match rec_res {
                Ok(()) => match reaper.submit_staging_kind_or_retry_buffer(
                    host.as_ref(),
                    fence,
                    cmd_kind,
                    cmd,
                    staging_id,
                    staging_capacity,
                ) {
                    Ok(Some(ticket)) => {
                        submitted_ticket = Some(ticket);
                        break;
                    }
                    Ok(None) => return Ok((0, 0, 0)),
                    Err((err, preserved)) => {
                        if preserved.is_none() {
                            return Err(err);
                        }
                        err
                    }
                },
                Err(e) => {
                    host.destroy_command_list(cmd);
                    e
                }
            };

            // If a member texture disappeared despite pre-record checks, drop dead members and
            // retry the remaining live members once against the same staging buffer.
            if attempt == 0
                && matches!(attempt_err, GpuError::InvalidHandle)
                && host.buffer_desc(staging_id).is_ok()
            {
                let before_len = guarded_entries.len();
                let mut surviving = Vec::with_capacity(before_len);
                for guarded in std::mem::take(&mut guarded_entries) {
                    if guarded.entry.backing.is_destroyed() {
                        drop(guarded);
                        continue;
                    }
                    match host.texture_desc(guarded.entry.backing.tex_id) {
                        Ok(_) => surviving.push(guarded),
                        Err(GpuError::InvalidHandle) => {
                            let GuardedBatchEntry { guard, entry, .. } = guarded;
                            drop(guard);
                            count_gone(&entry.backing);
                        }
                        Err(other) => {
                            drop(guarded);
                            drop(surviving);
                            host.destroy_buffer(staging_id);
                            return Err(other);
                        }
                    }
                }
                if !surviving.is_empty() && surviving.len() < before_len {
                    guarded_entries = surviving;
                    continue;
                }
            }

            drop(guarded_entries);
            host.destroy_buffer(staging_id);
            return Err(attempt_err);
        }

        let Some(ticket) = submitted_ticket else {
            return Ok((0, 0, 0));
        };

        drop(submit_cost);
        let _commit_cost = crate::frame_cost::scope(crate::frame_cost::Category::TextureStaging);

        let mut uploaded_count = 0u64;
        let mut total_bytes = 0u64;
        let mut largest_bytes = 0u64;
        for (guarded, undef) in guarded_entries.into_iter().zip(undefined_per_entry) {
            let GuardedBatchEntry {
                guard,
                entry,
                base_offset: _,
            } = guarded;
            let bytes = entry.backing.commit_uploaded_snapshots(
                ticket,
                &undef,
                &entry.valid_subs,
                entry.snapshots,
            );
            drop(guard);
            if let Some(res) = entry.owner_resource {
                res.current_texture_state(); // takes over what the upload did
            }
            if bytes > 0 {
                let (w, h) = entry.backing.trace_dims();
                crate::trace::trace_xbox_uma_tex_flush(
                    crate::trace::opaque_texture_id(entry.backing.tex_id),
                    w,
                    h,
                    entry.backing.guest_dxgi_format,
                    bytes,
                    entry.inline_trace,
                );
                uploaded_count = uploaded_count.saturating_add(1);
                total_bytes = total_bytes.saturating_add(bytes);
                largest_bytes = largest_bytes.max(bytes);
            }
        }
        Ok((uploaded_count, total_bytes, largest_bytes))
    }
}
