//! Batched staging-buffer submission for prepared Xbox UMA texture uploads.

use std::sync::Arc;

use gantry_host_api::command::CommandListKind;
use gantry_host_api::resource::ResourceState as GpuResourceState;
use gantry_host_api::{GpuResult, HostGpu};

use super::guest_backing::{PreparedSubresourceSnapshot, XboxTextureGuestBacking};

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

/// Accumulates [`PreparedTextureUpload`] entries across one `UploadTracker::flush_all_mapped`
/// pass, bump-allocates them into a single reusable staging buffer chunk (splitting only when a
/// chunk exceeds [`super::BATCH_STAGING_CHUNK_BYTES`]), records all barriers and copies into one command
/// list per chunk, and commits `last_flushed` / `pending_unpopulated` ONLY after the single
/// batched `submit` succeeds (invalidating all entries in the chunk on error).
pub(crate) struct TextureUploadBatch {
    chunk_limit: u64,
    entries: Vec<(PreparedTextureUpload, u64)>,
    chunk_bytes: u64,
}

impl TextureUploadBatch {
    pub(crate) fn new(chunk_limit: u64) -> Self {
        Self {
            chunk_limit: chunk_limit.max(1),
            entries: Vec::new(),
            chunk_bytes: 0,
        }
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
    fn flush_chunk(&mut self) -> GpuResult<(u64, u64, u64)> {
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

        let mut pre_barriers = Vec::new();
        let mut post_barriers = Vec::new();
        let mut copies = Vec::new();
        let mut undefined_per_entry: Vec<Vec<usize>> = Vec::with_capacity(live_entries.len());
        for (entry, base_offset) in &live_entries {
            let undef = entry.backing.collect_barriers_and_copies(
                staging_id,
                *base_offset,
                &entry.plans,
                &mut pre_barriers,
                &mut post_barriers,
                &mut copies,
            );
            undefined_per_entry.push(undef);
        }

        let cmd = match host.create_command_list(CommandListKind::Graphics) {
            Ok(c) => c,
            Err(e) => {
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
            host.destroy_command_list(cmd);
            host.destroy_buffer(staging_id);
            return Err(e);
        }

        let Some(ticket) =
            reaper.submit_staging(host.as_ref(), fence, cmd, staging_id, staging_capacity)?
        else {
            return Ok((0, 0, 0));
        };

        drop(submit_cost);
        let _commit_cost = crate::frame_cost::scope(crate::frame_cost::Category::TextureStaging);

        let mut uploaded_count = 0u64;
        let mut total_bytes = 0u64;
        let mut largest_bytes = 0u64;
        for ((entry, _), undef) in live_entries.into_iter().zip(undefined_per_entry) {
            let bytes = entry.backing.commit_uploaded_snapshots(
                ticket,
                &undef,
                &entry.valid_subs,
                entry.snapshots,
            );
            if let Some(res) = entry.owner_resource
                && res.current_texture_state() == GpuResourceState::Undefined
                && entry.backing.tracked_state(0) == Some(GpuResourceState::Common)
            {
                res.set_tracked_texture_state(GpuResourceState::Common);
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
