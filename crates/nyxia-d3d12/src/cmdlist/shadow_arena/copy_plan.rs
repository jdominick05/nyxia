//! Shadow-aware buffer copy planning, in-band gap copies with pre-copy and post-copy barriers,
//! and consumer read-buffer routing (`#1054`, `#1066`, `#1070`, `#1072`).

use std::sync::atomic::Ordering;

use gantry_host_api::command::{Barrier, BufferCopy, BufferRange, CommandListKind};
use gantry_host_api::execution::{GlobalBarrier, MemoryAccess, SyncStages};
use gantry_host_api::resource::ResourceState;
use gantry_host_api::{BufferId, CommandListId, GpuError, GpuResult, HostGpu};

use super::diag::{ShadowCopyPlanDiagEntry, record_shadow_copy_plan_diag};
use super::owner::{ShadowArenaEntry, ShadowArenaOwner};
use super::ownership::{PromoteMode, RangeClassification};

/// Result of resolving a GPU buffer read against [`ShadowArenaOwner`] (`#1066`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedShadowBuffer {
    /// Host `BufferId` to read from (live guest slab or GPU-only shadow chunk).
    pub buffer_id: BufferId,
    /// Byte offset inside `buffer_id`.
    pub offset: u64,
    /// Host `VkDeviceAddress` at `(buffer_id, offset)`.
    pub bda: u64,
    /// `true` when routed to a GPU-only shadow chunk; `false` when routed to live guest slab.
    pub is_shadow: bool,
}

/// Planned host buffer-copy sequence produced by
/// [`ShadowArenaOwner::plan_shadow_aware_buffer_copies`] (`#1054`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShadowAwareBufferCopyPlan {
    /// Contiguous host [`BufferCopy`] sub-spans covering `[0 .. len)` in order.
    pub copies: Vec<BufferCopy>,
    /// `true` when at least one sub-span redirected `src` to a shadow chunk buffer.
    pub src_shadowed: bool,
    /// `true` when `src_id` is a shadowed slab and at least one sub-span read from live guest
    /// `src_id` (no overlapping `shadow_ranges`) (`#1062`).
    pub src_guest_fallback: bool,
    /// `true` when `dst_id` resolved to a live shadow entry.
    pub dst_shadowed: bool,
}

#[inline]
pub(crate) fn resolve_shadow_chunk_span(
    entry: &ShadowArenaEntry,
    offset: u64,
) -> Option<(BufferId, u64, u64)> {
    let chunk = entry.chunks.iter().find(|c| {
        offset >= c.offset && c.offset.checked_add(c.size).is_some_and(|end| offset < end)
    })?;
    let off_in_chunk = offset - chunk.offset;
    let avail = chunk.size - off_in_chunk;
    Some((chunk.buffer_id, off_in_chunk, avail))
}

/// Execute `copy` on `cmd`, redirecting shadowed source and/or destination UMA slab buffers to
/// their retained GPU-only shadow chunk buffer(s) with pre-copy and post-copy visibility barriers
/// (`#1054`, `#1072`).
///
/// When `shadow_arena` is `None`, has no active shadows, or neither endpoint is shadowed, emits
/// the single original `host.copy_buffer(cmd, &copy)` directly with zero barriers and zero heap
/// allocation.
pub(crate) fn emit_shadow_aware_buffer_copy(
    host: &dyn HostGpu,
    cmd: CommandListId,
    cmd_kind: CommandListKind,
    copy: BufferCopy,
    shadow_arena: Option<&ShadowArenaOwner>,
    anchors_enabled: bool,
) -> GpuResult<()> {
    let Some(sa) = shadow_arena.filter(|sa| sa.has_any()) else {
        return host.copy_buffer(cmd, &copy);
    };
    let plan = sa.plan_shadow_aware_buffer_copies_with_anchors(
        copy.src.buffer,
        copy.src.offset,
        copy.dst_buffer,
        copy.dst_offset,
        copy.src.size,
        anchors_enabled,
    )?;
    if !plan.src_shadowed && !plan.dst_shadowed {
        let res = host.copy_buffer(cmd, &copy);
        if res.is_ok() && plan.src_guest_fallback && copy.src.size > 0 {
            crate::trace::record_diag_shadow_copy_src_guest_fallback();
        }
        return res;
    }
    // Emit pre-copy barriers whenever EITHER source OR destination is redirected to `S_shadow`
    // (`#1072`: previously skipped when `!plan.src_shadowed && plan.dst_shadowed`).
    if (plan.src_shadowed || plan.dst_shadowed) && copy.src.size > 0 {
        if host.features().global_barriers {
            let mut before_access = MemoryAccess::NONE;
            let mut after_access = MemoryAccess::NONE;
            if plan.src_shadowed {
                before_access = before_access.union(MemoryAccess::ANY_WRITE);
                after_access = after_access.union(MemoryAccess::COPY_READ);
            }
            if plan.dst_shadowed {
                before_access = before_access
                    .union(MemoryAccess::ANY_READ)
                    .union(MemoryAccess::ANY_WRITE);
                after_access = after_access.union(MemoryAccess::COPY_WRITE);
            }
            let gb = crate::enhanced_barriers::adapt_global_barrier_for_kind(
                GlobalBarrier::new(
                    SyncStages::ALL,
                    before_access,
                    SyncStages::COPY,
                    after_access,
                ),
                cmd_kind,
            );
            host.global_barriers(cmd, &[gb])?;
        } else {
            let pre_state = if cmd_kind == CommandListKind::Copy {
                ResourceState::Common
            } else {
                ResourceState::UnorderedAccess
            };
            let mut seen_src: Vec<BufferId> = Vec::new();
            let mut seen_dst: Vec<BufferId> = Vec::new();
            let mut barriers = Vec::new();
            for sub in &plan.copies {
                if plan.src_shadowed
                    && sub.src.buffer != copy.src.buffer
                    && !seen_src.contains(&sub.src.buffer)
                {
                    seen_src.push(sub.src.buffer);
                    barriers.push(Barrier::buffer(
                        sub.src.buffer,
                        pre_state,
                        ResourceState::CopySource,
                    ));
                }
                if plan.dst_shadowed
                    && sub.dst_buffer != copy.dst_buffer
                    && !seen_dst.contains(&sub.dst_buffer)
                {
                    seen_dst.push(sub.dst_buffer);
                    barriers.push(Barrier::buffer(
                        sub.dst_buffer,
                        pre_state,
                        ResourceState::CopyDest,
                    ));
                }
            }
            if !barriers.is_empty() {
                host.barriers(cmd, &barriers)?;
            }
        }
    }
    for sub in &plan.copies {
        host.copy_buffer(cmd, sub)?;
    }
    if copy.src.size > 0 {
        if plan.src_shadowed {
            crate::trace::record_diag_shadow_copy_src_shadow_hit();
        }
        if plan.src_guest_fallback {
            crate::trace::record_diag_shadow_copy_src_guest_fallback();
        }
        if plan.src_shadowed && plan.src_guest_fallback {
            crate::trace::record_diag_shadow_copy_hybrid_split();
        }
        record_shadow_copy_plan_diag(ShadowCopyPlanDiagEntry {
            src_off: copy.src.offset,
            dst_off: copy.dst_offset,
            len: copy.src.size,
            src_shadowed: plan.src_shadowed,
            src_guest_fallback: plan.src_guest_fallback,
            dst_shadowed: plan.dst_shadowed,
            sub_copies: u32::try_from(plan.copies.len()).unwrap_or(u32::MAX),
        });
    }
    if plan.dst_shadowed && copy.src.size > 0 {
        // Destination copy overwrites `[dst_offset, dst_offset + size)` completely: promote via
        // `FullOverwrite` (skipping redundant pre-copy) and snapshot 4 KiB guest page hashes.
        let _ = sa.promote_range_to_shadow(
            host,
            cmd,
            cmd_kind,
            copy.dst_buffer,
            copy.dst_offset,
            copy.src.size,
            PromoteMode::FullOverwrite,
        )?;
        if host.features().global_barriers {
            let gb = crate::enhanced_barriers::adapt_global_barrier_for_kind(
                GlobalBarrier::new(
                    SyncStages::COPY,
                    MemoryAccess::COPY_WRITE,
                    SyncStages::ALL,
                    MemoryAccess::ANY_READ.union(MemoryAccess::ANY_WRITE),
                ),
                cmd_kind,
            );
            host.global_barriers(cmd, &[gb])?;
        } else {
            let post_state = if cmd_kind == CommandListKind::Copy {
                ResourceState::Common
            } else {
                ResourceState::UnorderedAccess
            };
            let mut seen_bufs: Vec<BufferId> = Vec::new();
            let mut barriers = Vec::new();
            for sub in &plan.copies {
                if !seen_bufs.contains(&sub.dst_buffer) {
                    seen_bufs.push(sub.dst_buffer);
                    barriers.push(Barrier::buffer(
                        sub.dst_buffer,
                        ResourceState::CopyDest,
                        post_state,
                    ));
                }
            }
            if !barriers.is_empty() {
                host.barriers(cmd, &barriers)?;
            }
        }
    }
    Ok(())
}

impl ShadowArenaOwner {
    /// Emit in-band `guest slab -> shadow chunks` `CopyBuffer` operations for every `(gap_start,
    /// gap_end)` in `gaps`, splitting cleanly at shadow chunk boundaries, bracketed by:
    /// - **Pre-copy** barriers (`slab_id`: write -> copy read; `chunk_buf`: read|write -> copy
    ///   write) so prior GPU writes to `slab_id` and prior shader/copy accesses on `chunk_buf`
    ///   complete before the gap copy starts (`#1072`).
    /// - **Post-copy** barriers (`TransferWrite -> ShaderRead | ShaderWrite`) so subsequent shader
    ///   reads/writes observe the copied bytes (`#1066`, `#1070`).
    pub(super) fn emit_in_band_guest_to_shadow_copies(
        &self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        cmd_kind: CommandListKind,
        slab_id: BufferId,
        entry: &ShadowArenaEntry,
        gaps: &[(u64, u64)],
    ) -> GpuResult<()> {
        let mut copies: Vec<BufferCopy> = Vec::new();
        let mut copied_chunks: Vec<BufferId> = Vec::new();
        for &(gap_start, gap_end) in gaps {
            let mut cur = gap_start;
            while cur < gap_end {
                let (chunk_buf, off_in_chunk, chunk_avail) =
                    resolve_shadow_chunk_span(entry, cur).ok_or(GpuError::OutOfRange)?;
                let take = (gap_end - cur).min(chunk_avail);
                if take == 0 {
                    return Err(GpuError::OutOfRange);
                }
                copies.push(BufferCopy::new(
                    BufferRange::new(slab_id, cur, take),
                    chunk_buf,
                    off_in_chunk,
                ));
                if !copied_chunks.contains(&chunk_buf) {
                    copied_chunks.push(chunk_buf);
                }
                cur += take;
            }
        }
        self.emit_shadow_copies(host, cmd, cmd_kind, slab_id, &copies, &copied_chunks)
    }

    /// Record `copies` from `source` into the shadow chunks `chunks`, between the barriers that
    /// order them after earlier work and before later reads.
    pub(super) fn emit_shadow_copies(
        &self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        cmd_kind: CommandListKind,
        source: BufferId,
        copies: &[BufferCopy],
        chunks: &[BufferId],
    ) -> GpuResult<()> {
        if copies.is_empty() {
            return Ok(());
        }

        let state = if cmd_kind == CommandListKind::Copy {
            ResourceState::Common
        } else {
            ResourceState::UnorderedAccess
        };

        // Pre-copy synchronization (`#1072`).
        if host.features().global_barriers {
            let pre_gb = crate::enhanced_barriers::adapt_global_barrier_for_kind(
                GlobalBarrier::new(
                    SyncStages::ALL,
                    MemoryAccess::ANY_READ.union(MemoryAccess::ANY_WRITE),
                    SyncStages::COPY,
                    MemoryAccess::COPY_READ.union(MemoryAccess::COPY_WRITE),
                ),
                cmd_kind,
            );
            host.global_barriers(cmd, &[pre_gb])?;
        } else {
            let mut pre_barriers = Vec::with_capacity(1 + chunks.len());
            pre_barriers.push(Barrier::buffer(source, state, ResourceState::CopySource));
            for &chunk_buf in chunks {
                pre_barriers.push(Barrier::buffer(chunk_buf, state, ResourceState::CopyDest));
            }
            host.barriers(cmd, &pre_barriers)?;
        }

        for copy in copies {
            host.copy_buffer(cmd, copy)?;
        }
        let emitted_count = copies.len() as u64;
        self.core
            .gap_copies
            .fetch_add(emitted_count, Ordering::Relaxed);
        super::diag::record_global_shadow_gap_copies(emitted_count);

        // Post-copy visibility barrier.
        if host.features().global_barriers {
            let post_gb = crate::enhanced_barriers::adapt_global_barrier_for_kind(
                GlobalBarrier::new(
                    SyncStages::COPY,
                    MemoryAccess::COPY_WRITE,
                    SyncStages::ALL,
                    MemoryAccess::SHADER_READ
                        .union(MemoryAccess::SHADER_WRITE)
                        .union(MemoryAccess::ANY_READ)
                        .union(MemoryAccess::ANY_WRITE),
                ),
                cmd_kind,
            );
            host.global_barriers(cmd, &[post_gb])?;
        } else {
            let mut post_barriers = Vec::with_capacity(1 + chunks.len());
            post_barriers.push(Barrier::buffer(source, ResourceState::CopySource, state));
            for &chunk_buf in chunks {
                post_barriers.push(Barrier::buffer(chunk_buf, ResourceState::CopyDest, state));
            }
            host.barriers(cmd, &post_barriers)?;
        }
        Ok(())
    }

    /// Unified consumer read router (`#1066`): resolves a GPU read of `(buf_id, offset, len)`
    /// against `SlabOwnershipMap`:
    /// - Not shadowed -> returns `Ok(None)`.
    /// - `AllGuest` -> returns `Ok(Some(guest))` (`is_shadow = false`, zero copies).
    /// - `AllShadow` -> returns `Ok(Some(shadow_chunk))` (`is_shadow = true`, zero copies).
    /// - `Mixed` -> promotes remaining `Guest` gaps in-band (`PromoteMode::ReadModifyWrite`) and
    ///   returns `Ok(Some(shadow_chunk))` (`is_shadow = true`).
    ///
    /// Fails closed with [`GpuError::OutOfRange`] if a `Shadow` or `Mixed` read crosses a shadow
    /// chunk boundary.
    pub fn resolve_read_buffer(
        &self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        cmd_kind: CommandListKind,
        buf_id: BufferId,
        offset: u64,
        len: u64,
    ) -> GpuResult<Option<ResolvedShadowBuffer>> {
        if !self.has_any() || len == 0 {
            return Ok(None);
        }
        let Some(entry) = self.get(buf_id) else {
            return Ok(None);
        };
        let end = offset.checked_add(len).ok_or(GpuError::OutOfRange)?;
        if end > entry.total_bytes {
            return Err(GpuError::OutOfRange);
        }
        let class = entry.classify_range(offset, end);
        match class {
            RangeClassification::AllGuest => {
                let bda = entry
                    .slab_host_bda
                    .checked_add(offset)
                    .ok_or(GpuError::OutOfRange)?;
                Ok(Some(ResolvedShadowBuffer {
                    buffer_id: buf_id,
                    offset,
                    bda,
                    is_shadow: false,
                }))
            }
            RangeClassification::AllShadow => {
                let (bda, _, chunk_buf) = entry
                    .resolve_range(offset, len)
                    .map_err(|_| GpuError::OutOfRange)?;
                let (_, off_in_chunk, _) =
                    resolve_shadow_chunk_span(&entry, offset).ok_or(GpuError::OutOfRange)?;
                Ok(Some(ResolvedShadowBuffer {
                    buffer_id: chunk_buf,
                    offset: off_in_chunk,
                    bda,
                    is_shadow: true,
                }))
            }
            RangeClassification::Mixed => {
                // Verify the range fits within a single chunk BEFORE emitting in-band gap copies.
                let (bda, _, chunk_buf) = entry
                    .resolve_range(offset, len)
                    .map_err(|_| GpuError::OutOfRange)?;
                let (_, off_in_chunk, _) =
                    resolve_shadow_chunk_span(&entry, offset).ok_or(GpuError::OutOfRange)?;
                let _ = self.promote_range_to_shadow(
                    host,
                    cmd,
                    cmd_kind,
                    buf_id,
                    offset,
                    len,
                    PromoteMode::ReadModifyWrite,
                )?;
                Ok(Some(ResolvedShadowBuffer {
                    buffer_id: chunk_buf,
                    offset: off_in_chunk,
                    bda,
                    is_shadow: true,
                }))
            }
        }
    }

    /// Plan one or more host [`BufferCopy`] operations for copying `len` bytes from
    /// `(src_id, src_off)` to `(dst_id, dst_off)`, splitting strictly by source
    /// `SlabOwnershipMap` boundaries (`Owner::Guest` -> guest slab, `Owner::Shadow` -> shadow
    /// chunks) and shadow chunk boundaries (`#1054`, `#1060`, `#1066`).
    pub fn plan_shadow_aware_buffer_copies(
        &self,
        src_id: BufferId,
        src_off: u64,
        dst_id: BufferId,
        dst_off: u64,
        len: u64,
    ) -> GpuResult<ShadowAwareBufferCopyPlan> {
        self.plan_shadow_aware_buffer_copies_with_anchors(
            src_id, src_off, dst_id, dst_off, len, false,
        )
    }

    /// Same as [`Self::plan_shadow_aware_buffer_copies`] (`_anchors_enabled` accepted for call-site
    /// compatibility and ignored now that `#1066`'s `SlabOwnershipMap` is authoritative).
    pub fn plan_shadow_aware_buffer_copies_with_anchors(
        &self,
        src_id: BufferId,
        src_off: u64,
        dst_id: BufferId,
        dst_off: u64,
        len: u64,
        _anchors_enabled: bool,
    ) -> GpuResult<ShadowAwareBufferCopyPlan> {
        let orig = BufferCopy::new(BufferRange::new(src_id, src_off, len), dst_id, dst_off);
        if !self.has_any() || len == 0 {
            return Ok(ShadowAwareBufferCopyPlan {
                copies: vec![orig],
                src_shadowed: false,
                src_guest_fallback: false,
                dst_shadowed: false,
            });
        }
        let (src_shadow, dst_shadow) = {
            let state = self
                .core
                .query
                .state
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            (
                state.entries.get(&src_id).cloned(),
                state.entries.get(&dst_id).cloned(),
            )
        };
        if src_shadow.is_none() && dst_shadow.is_none() {
            return Ok(ShadowAwareBufferCopyPlan {
                copies: vec![orig],
                src_shadowed: false,
                src_guest_fallback: false,
                dst_shadowed: false,
            });
        }
        let src_end = src_off.checked_add(len).ok_or(GpuError::OutOfRange)?;
        let dst_end = dst_off.checked_add(len).ok_or(GpuError::OutOfRange)?;
        if let Some(entry) = src_shadow.as_deref()
            && src_end > entry.total_bytes
        {
            return Err(GpuError::OutOfRange);
        }
        if let Some(entry) = dst_shadow.as_deref()
            && dst_end > entry.total_bytes
        {
            return Err(GpuError::OutOfRange);
        }
        let src_written_overlaps = match src_shadow.as_deref() {
            Some(entry) => entry.overlapping_shadow_ranges(src_off, src_end),
            None => Vec::new(),
        };
        if dst_shadow.is_none() && src_written_overlaps.is_empty() {
            return Ok(ShadowAwareBufferCopyPlan {
                copies: vec![orig],
                src_shadowed: false,
                src_guest_fallback: src_shadow.is_some(),
                dst_shadowed: false,
            });
        }
        let mut copies = Vec::new();
        let mut copied = 0u64;
        let mut overlap_idx = 0usize;
        let mut any_src_shadowed = false;
        let mut any_src_guest_fallback = false;
        while copied < len {
            let rem = len - copied;
            let cur_src_off = src_off + copied;
            let cur_dst_off = dst_off + copied;
            while overlap_idx < src_written_overlaps.len()
                && src_written_overlaps[overlap_idx].1 <= cur_src_off
            {
                overlap_idx += 1;
            }
            let (eff_src_id, eff_src_off, src_avail, this_src_shadowed) =
                if let Some(&(ov_start, ov_end)) = src_written_overlaps.get(overlap_idx) {
                    if cur_src_off < ov_start {
                        (src_id, cur_src_off, rem.min(ov_start - cur_src_off), false)
                    } else {
                        let entry = src_shadow
                            .as_deref()
                            .expect("src_written_overlaps requires src_shadow");
                        let (chunk_buf, off_in_chunk, chunk_avail) =
                            resolve_shadow_chunk_span(entry, cur_src_off)
                                .ok_or(GpuError::OutOfRange)?;
                        let ov_rem = ov_end - cur_src_off;
                        (
                            chunk_buf,
                            off_in_chunk,
                            rem.min(ov_rem).min(chunk_avail),
                            true,
                        )
                    }
                } else {
                    (src_id, cur_src_off, rem, false)
                };
            let (eff_dst_id, eff_dst_off, dst_avail) = match dst_shadow.as_deref() {
                Some(entry) => {
                    resolve_shadow_chunk_span(entry, cur_dst_off).ok_or(GpuError::OutOfRange)?
                }
                None => (dst_id, cur_dst_off, rem),
            };
            let span = rem.min(src_avail).min(dst_avail);
            if span == 0 {
                return Err(GpuError::OutOfRange);
            }
            if this_src_shadowed {
                any_src_shadowed = true;
            } else if src_shadow.is_some() {
                any_src_guest_fallback = true;
            }
            copies.push(BufferCopy::new(
                BufferRange::new(eff_src_id, eff_src_off, span),
                eff_dst_id,
                eff_dst_off,
            ));
            copied += span;
        }
        Ok(ShadowAwareBufferCopyPlan {
            copies,
            src_shadowed: any_src_shadowed,
            src_guest_fallback: any_src_guest_fallback,
            dst_shadowed: dst_shadow.is_some(),
        })
    }
}
