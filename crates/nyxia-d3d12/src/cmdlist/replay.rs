//! Command-list replay engine (`ReplayOp` materialization, indirect-shadow barriers, and epoch
//! pinning).

use std::sync::Arc;

use gantry_host_api::command::{CommandListKind, RootConstants};
use gantry_host_api::{BufferId, CommandListId, GpuError, GpuResult, HostGpu};

use super::recording::ReplayOp;
use super::rt_replay;
use super::shadow_arena::{
    self, PromoteMode, RangeClassification, ShadowArenaOwner, ShadowResolveError,
};
use super::va_table::{GpuVaTableOwner, VaTableUpload};

/// RAII guard holding a pinned [`crate::resource::DeviceTimeline`] recording epoch across
/// command-list replay materialization and queue submission (`#1064`).
///
/// Releases the pinned epoch automatically on `Drop` if replay or queue submission fails before
/// [`Self::transition_to_submitted`] binds it to the submitted queue `(reaper, ticket)`.
pub(crate) struct ReplayEpochPinGuard {
    timeline: Option<Arc<crate::resource::DeviceTimeline>>,
    epoch: u64,
    /// RT timestamp slots written by this replay, released unless it is submitted.
    pub(super) rt_slots: Vec<crate::rt_control::RecordedRtTimestamp>,
    pub(super) rt_collector: Option<Arc<crate::rt_control::RtTimestampCollector>>,
}

impl ReplayEpochPinGuard {
    pub(crate) fn pin(timeline: Option<Arc<crate::resource::DeviceTimeline>>) -> Self {
        let epoch = timeline.as_deref().map_or(0, |tl| tl.pin_recording_epoch());
        Self {
            timeline,
            epoch,
            rt_slots: Vec::new(),
            rt_collector: None,
        }
    }

    /// Whether the submission needs a ticket so the replay's timestamps can be read.
    pub(crate) fn has_rt_timestamps(&self) -> bool {
        !self.rt_slots.is_empty()
    }

    #[inline]
    pub(crate) fn is_pinned(&self) -> bool {
        self.timeline.is_some() && self.epoch != 0
    }

    pub(crate) fn mark_queue_failed(&self) {
        if let Some(ref tl) = self.timeline {
            tl.mark_queue_failed();
        }
    }

    pub(crate) fn transition_to_submitted(
        mut self,
        reaper: &Arc<crate::queue::ScratchBufferReaper>,
        ticket: u64,
    ) {
        if let Some(collector) = self.rt_collector.as_ref() {
            collector.commit_submitted_slots(std::mem::take(&mut self.rt_slots), reaper, ticket);
        }
        if let Some(tl) = self.timeline.take()
            && self.epoch != 0
        {
            tl.transition_epoch_to_submitted(self.epoch, reaper, ticket);
            self.epoch = 0;
        }
    }
}

impl Drop for ReplayEpochPinGuard {
    fn drop(&mut self) {
        if let Some(collector) = self.rt_collector.as_ref() {
            collector.release_unsubmitted_slots(&self.rt_slots);
        }
        if let Some(tl) = self.timeline.take()
            && self.epoch != 0
        {
            tl.release_recording_epoch(self.epoch);
            self.epoch = 0;
        }
    }
}

/// Replay `ops` onto the fresh one-shot host command list `id` (`begin` .. `end`).
///
/// When `injector` is present it observes every op: pass-boundary samples are emitted
/// immediately before `BeginRenderPass` and immediately after `EndRenderPass` replay, never
/// between them. With `None` the host sees exactly the recorded op stream.
#[cfg(test)]
pub(crate) fn replay_ops_with_boundary(
    host: &dyn HostGpu,
    id: CommandListId,
    ops: &[ReplayOp],
    injector: &mut Option<crate::frame_inspect::BoundaryInjector>,
) -> GpuResult<()> {
    replay_ops_with_boundary_and_va(
        host,
        id,
        CommandListKind::Compute,
        ops,
        injector,
        None,
        None,
        None,
        false,
        true,
    )
}

pub(super) fn restore_replay_indirect_chunk(
    host: &dyn HostGpu,
    cmd: CommandListId,
    indirect_chunks: &mut Vec<BufferId>,
    buf_id: BufferId,
) -> GpuResult<()> {
    let Some(pos) = indirect_chunks.iter().position(|&id| id == buf_id) else {
        return Ok(());
    };
    let barrier = gantry_host_api::command::Barrier::buffer(
        buf_id,
        gantry_host_api::resource::ResourceState::IndirectArgument,
        gantry_host_api::resource::ResourceState::UnorderedAccess,
    );
    host.barriers(cmd, &[barrier])?;
    indirect_chunks.swap_remove(pos);
    Ok(())
}

fn restore_all_replay_indirect_chunks(
    host: &dyn HostGpu,
    cmd: CommandListId,
    indirect_chunks: &mut Vec<BufferId>,
) -> GpuResult<()> {
    if indirect_chunks.is_empty() {
        return Ok(());
    }
    let barriers: Vec<gantry_host_api::command::Barrier> = indirect_chunks
        .iter()
        .map(|&buf_id| {
            gantry_host_api::command::Barrier::buffer(
                buf_id,
                gantry_host_api::resource::ResourceState::IndirectArgument,
                gantry_host_api::resource::ResourceState::UnorderedAccess,
            )
        })
        .collect();
    host.barriers(cmd, &barriers)?;
    indirect_chunks.clear();
    Ok(())
}

fn collect_pass_indirect_shadow_chunks(
    sa: &ShadowArenaOwner,
    ops_in_pass: &[ReplayOp],
    already_indirect: &[BufferId],
) -> Vec<BufferId> {
    let mut to_transition = Vec::new();
    let mut push_addr = |address: u64, span: u64| {
        let Some((_slab_id, slab_off, entry)) = sa.find_by_slab_bda(address) else {
            return;
        };
        let end = slab_off.saturating_add(span);
        if entry.classify_range(slab_off, end) != RangeClassification::AllShadow {
            return;
        }
        if let Ok((_, _, chunk_buf)) = entry.resolve_range(slab_off, span)
            && !already_indirect.contains(&chunk_buf)
            && !to_transition.contains(&chunk_buf)
        {
            to_transition.push(chunk_buf);
        }
    };
    for op in ops_in_pass {
        match op {
            ReplayOp::EndRenderPass => break,
            ReplayOp::DrawIndirect(args)
            | ReplayOp::DrawIndexedIndirect(args)
            | ReplayOp::DrawMeshTasksIndirect(args) => {
                let default_stride = match op {
                    ReplayOp::DrawIndexedIndirect(_) => 20u32,
                    ReplayOp::DrawIndirect(_) => 16u32,
                    _ => 12u32,
                };
                let arg_span = u64::from(args.count.max(1))
                    .saturating_mul(u64::from(args.stride.max(default_stride)));
                push_addr(args.address, arg_span);
                if let Some(cnt_addr) = args.count_address {
                    push_addr(cnt_addr, 4);
                }
            }
            _ => {}
        }
    }
    to_transition
}

struct PlannedReplayIndirect {
    orig_addr: u64,
    slab_id: BufferId,
    slab_off: u64,
    span: u64,
    chunk_buf: BufferId,
    shadow_bda: u64,
    needs_promote: bool,
}

fn plan_replay_indirect_addr(
    sa: &ShadowArenaOwner,
    address: u64,
    span: u64,
) -> GpuResult<Option<PlannedReplayIndirect>> {
    let Some((slab_id, slab_off, entry)) = sa.find_by_slab_bda(address) else {
        return Ok(None);
    };
    let end = slab_off.saturating_add(span);
    match entry.classify_range(slab_off, end) {
        RangeClassification::AllGuest => Ok(None),
        class @ (RangeClassification::AllShadow | RangeClassification::Mixed) => {
            let (shadow_bda, _, chunk_buf) = match entry.resolve_range(slab_off, span) {
                Ok(r) => r,
                Err(ShadowResolveError::CrossesChunkBoundary) => return Err(GpuError::OutOfRange),
                Err(_) => return Err(GpuError::InvalidHandle),
            };
            Ok(Some(PlannedReplayIndirect {
                orig_addr: address,
                slab_id,
                slab_off,
                span,
                chunk_buf,
                shadow_bda,
                needs_promote: class == RangeClassification::Mixed,
            }))
        }
    }
}

/// Resolve recorded indirect argument and optional count buffer BDAs against live
/// [`ShadowArenaOwner`] state during replay (`#1072`, `#1096`).
///
/// - Never returns an unpromoted `S_shadow` BDA when `allow_promote == false` (inside an active
///   render pass) or after a concurrent CPU invalidation.
/// - When `allow_promote == true`, promotes all `Mixed` ranges first (restoring any chunk already
///   in `indirect_chunks` to `UnorderedAccess` before gap copies), then transitions each
///   newly-needed unique `AllShadow` chunk once from `UnorderedAccess -> IndirectArgument`.
/// - When `allow_promote == false`, only redirects `AllShadow` ranges whose chunk was already
///   pre-transitioned into `IndirectArgument` before `BeginRenderPass`.
#[allow(clippy::too_many_arguments)]
fn resolve_indirect_args_for_replay(
    host: &dyn HostGpu,
    cmd: CommandListId,
    kind: CommandListKind,
    sa: &ShadowArenaOwner,
    arg_address: u64,
    arg_span: u64,
    count_address: Option<u64>,
    allow_promote: bool,
    indirect_chunks: &mut Vec<BufferId>,
) -> GpuResult<(u64, Option<u64>)> {
    let arg_plan = plan_replay_indirect_addr(sa, arg_address, arg_span)?;
    let count_plan = match count_address {
        Some(addr) => plan_replay_indirect_addr(sa, addr, 4)?,
        None => None,
    };

    if !allow_promote {
        let eff_arg = match arg_plan {
            Some(p) if !p.needs_promote && indirect_chunks.contains(&p.chunk_buf) => p.shadow_bda,
            _ => arg_address,
        };
        let eff_cnt = match (count_address, count_plan) {
            (Some(_), Some(p)) if !p.needs_promote && indirect_chunks.contains(&p.chunk_buf) => {
                Some(p.shadow_bda)
            }
            (Some(addr), _) => Some(addr),
            (None, _) => None,
        };
        return Ok((eff_arg, eff_cnt));
    }

    // Phase 1: promote all `Mixed` ranges before emitting any `UnorderedAccess -> IndirectArgument`
    // barrier, restoring any chunk currently in `IndirectArgument` first.
    let mut arg_active = arg_plan.as_ref().is_some_and(|p| !p.needs_promote);
    if let Some(p) = arg_plan.as_ref()
        && p.needs_promote
    {
        restore_replay_indirect_chunk(host, cmd, indirect_chunks, p.chunk_buf)?;
        let _ = sa.promote_range_to_shadow(
            host,
            cmd,
            kind,
            p.slab_id,
            p.slab_off,
            p.span,
            PromoteMode::ReadModifyWrite,
        )?;
        arg_active = sa.get(p.slab_id).is_some_and(|e| {
            e.classify_range(p.slab_off, p.slab_off.saturating_add(p.span))
                == RangeClassification::AllShadow
        });
    }
    let mut count_active = count_plan.as_ref().is_some_and(|p| !p.needs_promote);
    if let Some(p) = count_plan.as_ref()
        && p.needs_promote
    {
        restore_replay_indirect_chunk(host, cmd, indirect_chunks, p.chunk_buf)?;
        let _ = sa.promote_range_to_shadow(
            host,
            cmd,
            kind,
            p.slab_id,
            p.slab_off,
            p.span,
            PromoteMode::ReadModifyWrite,
        )?;
        count_active = sa.get(p.slab_id).is_some_and(|e| {
            e.classify_range(p.slab_off, p.slab_off.saturating_add(p.span))
                == RangeClassification::AllShadow
        });
    }

    // Phase 2: transition each newly-needed unique shadow chunk once to `IndirectArgument`.
    let mut to_transition = Vec::new();
    if arg_active
        && let Some(p) = arg_plan.as_ref()
        && !indirect_chunks.contains(&p.chunk_buf)
        && !to_transition.contains(&p.chunk_buf)
    {
        to_transition.push(p.chunk_buf);
    }
    if count_active
        && let Some(p) = count_plan.as_ref()
        && !indirect_chunks.contains(&p.chunk_buf)
        && !to_transition.contains(&p.chunk_buf)
    {
        to_transition.push(p.chunk_buf);
    }
    if !to_transition.is_empty() {
        let barriers: Vec<gantry_host_api::command::Barrier> = to_transition
            .iter()
            .map(|&buf_id| {
                gantry_host_api::command::Barrier::buffer(
                    buf_id,
                    gantry_host_api::resource::ResourceState::UnorderedAccess,
                    gantry_host_api::resource::ResourceState::IndirectArgument,
                )
            })
            .collect();
        host.barriers(cmd, &barriers)?;
        indirect_chunks.extend(to_transition);
    }

    let eff_arg = match arg_plan {
        Some(p) if arg_active => p.shadow_bda,
        Some(p) => p.orig_addr,
        None => arg_address,
    };
    let eff_cnt = match (count_address, count_plan) {
        (Some(_), Some(p)) if count_active => Some(p.shadow_bda),
        (Some(_), Some(p)) => Some(p.orig_addr),
        (Some(addr), None) => Some(addr),
        (None, _) => None,
    };
    Ok((eff_arg, eff_cnt))
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn replay_ops_with_boundary_and_va(
    host: &dyn HostGpu,
    id: CommandListId,
    kind: CommandListKind,
    ops: &[ReplayOp],
    injector: &mut Option<crate::frame_inspect::BoundaryInjector>,
    va_owner: Option<&GpuVaTableOwner>,
    pending_va_uploads: Option<&mut Vec<VaTableUpload>>,
    shadow_arena: Option<&ShadowArenaOwner>,
    shadow_mode: bool,
    anchors_enabled: bool,
) -> GpuResult<()> {
    replay_ops_timed(
        host,
        id,
        kind,
        ops,
        injector,
        va_owner,
        pending_va_uploads,
        shadow_arena,
        shadow_mode,
        anchors_enabled,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn resolve_replay_indirect_with_shadow_roots(
    host: &dyn HostGpu,
    id: CommandListId,
    kind: CommandListKind,
    sa: &ShadowArenaOwner,
    arg_address: u64,
    arg_span: u64,
    count_address: Option<u64>,
    in_pass: bool,
    indirect_chunks: &mut Vec<BufferId>,
    shadow_roots: &mut Option<super::replay_shadow_roots::ReplayShadowRoots>,
) -> GpuResult<(u64, Option<u64>)> {
    if let Some(sr) = shadow_roots.as_mut() {
        sr.sync_before_use(host, id, kind, sa, in_pass, indirect_chunks)?;
    }
    let (mut eff_arg, mut eff_cnt) = resolve_indirect_args_for_replay(
        host,
        id,
        kind,
        sa,
        arg_address,
        arg_span,
        count_address,
        !in_pass,
        indirect_chunks,
    )?;
    if !in_pass
        && let Some(sr) = shadow_roots.as_mut()
        && sa.generation() != sr.last_gen()
    {
        // `resolve_indirect_args_for_replay` promoted a `Mixed` indirect-arg/count range (or a
        // concurrent thread advanced `sa.generation()`): re-synchronize live root descriptors
        // outside the render pass, then re-establish indirect-argument barriers if any chunk was
        // restored for a root promotion.
        sr.sync_before_use(host, id, kind, sa, false, indirect_chunks)?;
        (eff_arg, eff_cnt) = resolve_indirect_args_for_replay(
            host,
            id,
            kind,
            sa,
            arg_address,
            arg_span,
            count_address,
            true,
            indirect_chunks,
        )?;
        if sa.generation() != sr.last_gen() {
            // Rebind-only fallback without emitting barriers that would undo `IndirectArgument`.
            sr.sync_before_use(host, id, kind, sa, true, indirect_chunks)?;
        }
    }
    Ok((eff_arg, eff_cnt))
}

/// [`replay_ops_with_boundary_and_va`], also timing marked RT dispatches.
#[allow(clippy::too_many_arguments)]
pub(super) fn replay_ops_timed(
    host: &dyn HostGpu,
    id: CommandListId,
    kind: CommandListKind,
    ops: &[ReplayOp],
    injector: &mut Option<crate::frame_inspect::BoundaryInjector>,
    va_owner: Option<&GpuVaTableOwner>,
    mut pending_va_uploads: Option<&mut Vec<VaTableUpload>>,
    shadow_arena: Option<&ShadowArenaOwner>,
    shadow_mode: bool,
    anchors_enabled: bool,
    mut rt_timer: Option<rt_replay::ReplayRtTimer<'_>>,
) -> GpuResult<()> {
    host.begin_command_list(id)?;
    let active_sa = shadow_mode
        .then_some(shadow_arena)
        .flatten()
        .filter(|sa| sa.has_any());
    let mut shadow_roots =
        active_sa.map(|sa| super::replay_shadow_roots::ReplayShadowRoots::new(sa.generation()));
    let mut in_pass = false;
    let mut indirect_chunks: Vec<BufferId> = Vec::new();
    for (op_idx, op) in ops.iter().enumerate() {
        if let Some(inj) = injector.as_mut() {
            inj.before_replay(id, op)?;
        }
        let rt_span = rt_timer.as_mut().and_then(|t| t.before(host, id, op));
        match op {
            ReplayOp::BeginRenderPass { .. } => {
                if let Some(sa) = active_sa {
                    if let Some(sr) = shadow_roots.as_mut() {
                        sr.sync_before_use(host, id, kind, sa, false, &mut indirect_chunks)?;
                    }
                    let to_transition = collect_pass_indirect_shadow_chunks(
                        sa,
                        &ops[op_idx + 1..],
                        &indirect_chunks,
                    );
                    if !to_transition.is_empty() {
                        let barriers: Vec<gantry_host_api::command::Barrier> = to_transition
                            .iter()
                            .map(|&buf_id| {
                                gantry_host_api::command::Barrier::buffer(
                                    buf_id,
                                    gantry_host_api::resource::ResourceState::UnorderedAccess,
                                    gantry_host_api::resource::ResourceState::IndirectArgument,
                                )
                            })
                            .collect();
                        host.barriers(id, &barriers)?;
                        indirect_chunks.extend(to_transition);
                    }
                }
                in_pass = true;
                op.replay(host, id)?;
            }
            ReplayOp::EndRenderPass => {
                in_pass = false;
                op.replay(host, id)?;
            }
            ReplayOp::BindGraphicsPipeline(pipe) => {
                if let Some(sr) = shadow_roots.as_mut() {
                    sr.on_bind_graphics_pipeline(*pipe);
                }
                op.replay(host, id)?;
            }
            ReplayOp::BindComputePipeline(pipe) => {
                if let Some(sr) = shadow_roots.as_mut() {
                    sr.on_bind_compute_pipeline(*pipe);
                }
                op.replay(host, id)?;
            }
            ReplayOp::Barriers(barriers) => {
                if !in_pass
                    && !indirect_chunks.is_empty()
                    && barriers.iter().any(|b| {
                        matches!(
                            b.target,
                            gantry_host_api::command::BarrierTarget::Buffer(buf_id)
                                if indirect_chunks.contains(&buf_id)
                        )
                    })
                {
                    restore_all_replay_indirect_chunks(host, id, &mut indirect_chunks)?;
                }
                op.replay(host, id)?;
            }
            ReplayOp::GlobalBarriers(_) => {
                if !in_pass && !indirect_chunks.is_empty() {
                    restore_all_replay_indirect_chunks(host, id, &mut indirect_chunks)?;
                }
                op.replay(host, id)?;
            }
            ReplayOp::Dispatch(_) => {
                if !in_pass && !indirect_chunks.is_empty() {
                    restore_all_replay_indirect_chunks(host, id, &mut indirect_chunks)?;
                }
                if let (Some(sa), Some(sr)) = (active_sa, shadow_roots.as_mut()) {
                    sr.sync_before_use(host, id, kind, sa, in_pass, &mut indirect_chunks)?;
                }
                op.replay(host, id)?;
            }
            ReplayOp::Draw(_) | ReplayOp::DrawIndexed(_) | ReplayOp::DrawMeshTasks(_)
                if let Some(sa) = active_sa =>
            {
                if let Some(sr) = shadow_roots.as_mut() {
                    sr.sync_before_use(host, id, kind, sa, in_pass, &mut indirect_chunks)?;
                }
                op.replay(host, id)?;
            }
            ReplayOp::CopyBuffer(copy) if let Some(sa) = active_sa => {
                if !in_pass && kind != CommandListKind::Copy && !indirect_chunks.is_empty() {
                    restore_all_replay_indirect_chunks(host, id, &mut indirect_chunks)?;
                }
                shadow_arena::emit_shadow_aware_buffer_copy(
                    host,
                    id,
                    kind,
                    *copy,
                    Some(sa),
                    anchors_enabled,
                )?;
            }
            ReplayOp::CopyBufferToTexture(copy) if !in_pass && let Some(sa) = active_sa => {
                let bh = host
                    .texture_desc(copy.texture.texture)
                    .ok()
                    .map_or(1, |td| td.format.block_extent().1);
                let block_rows = u64::from(copy.extent.height.max(1).div_ceil(bh));
                let depth = u64::from(copy.extent.depth.max(1));
                let slice = u64::from(copy.slice_pitch)
                    .max(u64::from(copy.row_pitch).saturating_mul(block_rows));
                let span = slice.saturating_mul(depth);
                if kind != CommandListKind::Copy
                    && span > 0
                    && !indirect_chunks.is_empty()
                    && let Some(entry) = sa.get(copy.buffer)
                    && let Some(end) = copy.buffer_offset.checked_add(span)
                    && end <= entry.total_bytes
                    && entry.classify_range(copy.buffer_offset, end)
                        != RangeClassification::AllGuest
                    && let Ok((_, _, chunk_buf)) = entry.resolve_range(copy.buffer_offset, span)
                {
                    restore_replay_indirect_chunk(host, id, &mut indirect_chunks, chunk_buf)?;
                }
                let mut exec_copy = *copy;
                let mut src_shadow_chunk = None;
                if let Some(resolved) =
                    sa.resolve_read_buffer(host, id, kind, copy.buffer, copy.buffer_offset, span)?
                    && resolved.is_shadow
                {
                    restore_replay_indirect_chunk(
                        host,
                        id,
                        &mut indirect_chunks,
                        resolved.buffer_id,
                    )?;
                    let barrier = gantry_host_api::command::Barrier::buffer(
                        resolved.buffer_id,
                        gantry_host_api::resource::ResourceState::UnorderedAccess,
                        gantry_host_api::resource::ResourceState::CopySource,
                    );
                    host.barriers(id, &[barrier])?;
                    exec_copy.buffer = resolved.buffer_id;
                    exec_copy.buffer_offset = resolved.offset;
                    src_shadow_chunk = Some(resolved.buffer_id);
                }
                let copy_res = host.copy_buffer_to_texture(id, &exec_copy);
                if let Some(chunk_buf) = src_shadow_chunk {
                    let to_uav = gantry_host_api::command::Barrier::buffer(
                        chunk_buf,
                        gantry_host_api::resource::ResourceState::CopySource,
                        gantry_host_api::resource::ResourceState::UnorderedAccess,
                    );
                    let _ = host.barriers(id, &[to_uav]);
                }
                copy_res?;
            }
            ReplayOp::CopyTextureToBuffer(copy) if !in_pass && let Some(sa) = active_sa => {
                let bh = host
                    .texture_desc(copy.texture.texture)
                    .ok()
                    .map_or(1, |td| td.format.block_extent().1);
                let block_rows = u64::from(copy.extent.height.max(1).div_ceil(bh));
                let depth = u64::from(copy.extent.depth.max(1));
                let slice = u64::from(copy.slice_pitch)
                    .max(u64::from(copy.row_pitch).saturating_mul(block_rows));
                let span = slice.saturating_mul(depth);
                let mut exec_copy = *copy;
                let mut dst_shadow_chunk = None;
                if span > 0
                    && let Some(entry) = sa.get(copy.buffer)
                    && let Ok((chunk_buf, off_in_chunk, _)) =
                        entry.resolve_chunk_range(copy.buffer_offset, span)
                {
                    if kind != CommandListKind::Copy && !indirect_chunks.is_empty() {
                        restore_all_replay_indirect_chunks(host, id, &mut indirect_chunks)?;
                    }
                    let _ = sa.promote_range_to_shadow(
                        host,
                        id,
                        kind,
                        copy.buffer,
                        copy.buffer_offset,
                        span,
                        PromoteMode::ReadModifyWrite,
                    )?;
                    let to_dst = gantry_host_api::command::Barrier::buffer(
                        chunk_buf,
                        gantry_host_api::resource::ResourceState::UnorderedAccess,
                        gantry_host_api::resource::ResourceState::CopyDest,
                    );
                    host.barriers(id, &[to_dst])?;
                    exec_copy.buffer = chunk_buf;
                    exec_copy.buffer_offset = off_in_chunk;
                    dst_shadow_chunk = Some(chunk_buf);
                }
                host.copy_texture_to_buffer(id, &exec_copy)?;
                if let Some(chunk_buf) = dst_shadow_chunk {
                    let to_uav = gantry_host_api::command::Barrier::buffer(
                        chunk_buf,
                        gantry_host_api::resource::ResourceState::CopyDest,
                        gantry_host_api::resource::ResourceState::UnorderedAccess,
                    );
                    host.barriers(id, &[to_uav])?;
                }
            }
            ReplayOp::FillBuffer(fill) if !in_pass && let Some(sa) = active_sa => {
                if let Some(entry) = sa.get(fill.buffer) {
                    if kind != CommandListKind::Copy && !indirect_chunks.is_empty() {
                        restore_all_replay_indirect_chunks(host, id, &mut indirect_chunks)?;
                    }
                    let _ = sa.promote_range_to_shadow(
                        host,
                        id,
                        kind,
                        fill.buffer,
                        fill.offset,
                        fill.size,
                        PromoteMode::FullOverwrite,
                    )?;
                    let end = fill.offset.saturating_add(fill.size);
                    for chunk in &entry.chunks {
                        let s = fill.offset.max(chunk.offset);
                        let e = end.min(chunk.offset.saturating_add(chunk.size));
                        if s < e {
                            let to_dst = gantry_host_api::command::Barrier::buffer(
                                chunk.buffer_id,
                                gantry_host_api::resource::ResourceState::UnorderedAccess,
                                gantry_host_api::resource::ResourceState::CopyDest,
                            );
                            host.barriers(id, &[to_dst])?;
                            let sub_fill = gantry_host_api::command::BufferFill::new(
                                chunk.buffer_id,
                                s - chunk.offset,
                                e - s,
                                fill.data,
                            );
                            host.fill_buffer(id, &sub_fill)?;
                            let to_uav = gantry_host_api::command::Barrier::buffer(
                                chunk.buffer_id,
                                gantry_host_api::resource::ResourceState::CopyDest,
                                gantry_host_api::resource::ResourceState::UnorderedAccess,
                            );
                            host.barriers(id, &[to_uav])?;
                        }
                    }
                } else {
                    op.replay(host, id)?;
                }
            }
            ReplayOp::SetVertexBuffers { first_slot, views }
                if !in_pass && let Some(sa) = active_sa =>
            {
                let mut resolved_views = Vec::with_capacity(views.len());
                for vb in views {
                    if !indirect_chunks.is_empty()
                        && let Some(entry) = sa.get(vb.buffer)
                        && let Some(end) = vb.offset.checked_add(vb.size)
                        && end <= entry.total_bytes
                        && entry.classify_range(vb.offset, end) == RangeClassification::Mixed
                        && let Ok((_, _, chunk_buf)) = entry.resolve_range(vb.offset, vb.size)
                    {
                        restore_replay_indirect_chunk(host, id, &mut indirect_chunks, chunk_buf)?;
                    }
                    if let Some(resolved) =
                        sa.resolve_read_buffer(host, id, kind, vb.buffer, vb.offset, vb.size)?
                    {
                        resolved_views.push(gantry_host_api::command::VertexBufferView {
                            buffer: resolved.buffer_id,
                            offset: resolved.offset,
                            stride: vb.stride,
                            size: vb.size,
                        });
                    } else {
                        resolved_views.push(*vb);
                    }
                }
                host.set_vertex_buffers(id, *first_slot, &resolved_views)?;
            }
            ReplayOp::SetIndexBuffer(ib) if !in_pass && let Some(sa) = active_sa => {
                if !indirect_chunks.is_empty()
                    && let Some(entry) = sa.get(ib.buffer)
                    && let Some(end) = ib.offset.checked_add(ib.size)
                    && end <= entry.total_bytes
                    && entry.classify_range(ib.offset, end) == RangeClassification::Mixed
                    && let Ok((_, _, chunk_buf)) = entry.resolve_range(ib.offset, ib.size)
                {
                    restore_replay_indirect_chunk(host, id, &mut indirect_chunks, chunk_buf)?;
                }
                if let Some(resolved) =
                    sa.resolve_read_buffer(host, id, kind, ib.buffer, ib.offset, ib.size)?
                {
                    let resolved_ib = gantry_host_api::command::IndexBufferView {
                        buffer: resolved.buffer_id,
                        offset: resolved.offset,
                        size: ib.size,
                        format: ib.format,
                    };
                    host.set_index_buffer(id, resolved_ib)?;
                } else {
                    op.replay(host, id)?;
                }
            }
            ReplayOp::SetMutatingRootDescriptor(desc) if let Some(sa) = active_sa => {
                let mut eff_addr = desc.address;
                let mut deferred_in_pass = false;
                if let Some((slab_id, slab_off, entry)) = sa.find_by_slab_bda(desc.address) {
                    let end = slab_off.saturating_add(desc.size);
                    let mut class = entry.classify_range(slab_off, end);
                    if !in_pass && !indirect_chunks.is_empty() {
                        match entry.resolve_range(slab_off, desc.size) {
                            Ok((_, _, chunk_buf)) => {
                                restore_replay_indirect_chunk(
                                    host,
                                    id,
                                    &mut indirect_chunks,
                                    chunk_buf,
                                )?;
                            }
                            Err(ShadowResolveError::CrossesChunkBoundary) => {
                                return Err(GpuError::OutOfRange);
                            }
                            Err(_) => return Err(GpuError::InvalidHandle),
                        }
                    }
                    if class != RangeClassification::AllShadow && !in_pass {
                        match entry.resolve_range(slab_off, desc.size) {
                            Ok(_) => {}
                            Err(ShadowResolveError::CrossesChunkBoundary) => {
                                return Err(GpuError::OutOfRange);
                            }
                            Err(_) => return Err(GpuError::InvalidHandle),
                        }
                        let _ = sa.promote_range_to_shadow(
                            host,
                            id,
                            kind,
                            slab_id,
                            slab_off,
                            desc.size,
                            PromoteMode::ReadModifyWrite,
                        )?;
                        class = entry.classify_range(slab_off, end);
                    }
                    if class == RangeClassification::AllShadow {
                        match entry.resolve_range(slab_off, desc.size) {
                            Ok((shadow_bda, _, _)) => {
                                eff_addr = shadow_bda;
                                host.set_root_descriptor(
                                    id,
                                    gantry_host_api::command::RootDescriptor {
                                        parameter: desc.parameter,
                                        address: shadow_bda,
                                        size: desc.size,
                                    },
                                )?;
                            }
                            Err(ShadowResolveError::CrossesChunkBoundary) => {
                                return Err(GpuError::OutOfRange);
                            }
                            Err(_) => return Err(GpuError::InvalidHandle),
                        }
                    } else {
                        if in_pass {
                            deferred_in_pass = true;
                        }
                        // Unpromoted / Mixed while `in_pass == true` (or raced invalidation):
                        // NEVER bind uninitialized `S_shadow` VRAM (`#1072`).
                        op.replay(host, id)?;
                    }
                } else {
                    op.replay(host, id)?;
                }
                if let Some(sr) = shadow_roots.as_mut() {
                    sr.record_bound(*desc, true, eff_addr, desc.size, deferred_in_pass);
                }
            }
            ReplayOp::SetRootDescriptor(desc) if let Some(sa) = active_sa => {
                let mut eff_addr = desc.address;
                let mut deferred_in_pass = false;
                if let Some((slab_id, slab_off, entry)) = sa.find_by_slab_bda(desc.address) {
                    let end = slab_off.saturating_add(desc.size);
                    let class = entry.classify_range(slab_off, end);
                    match class {
                        RangeClassification::AllGuest => op.replay(host, id)?,
                        RangeClassification::AllShadow => {
                            match entry.resolve_range(slab_off, desc.size) {
                                Ok((shadow_bda, _, _)) => {
                                    eff_addr = shadow_bda;
                                    host.set_root_descriptor(
                                        id,
                                        gantry_host_api::command::RootDescriptor {
                                            parameter: desc.parameter,
                                            address: shadow_bda,
                                            size: desc.size,
                                        },
                                    )?;
                                }
                                Err(ShadowResolveError::CrossesChunkBoundary) => {
                                    return Err(GpuError::OutOfRange);
                                }
                                Err(_) => return Err(GpuError::InvalidHandle),
                            }
                        }
                        RangeClassification::Mixed => {
                            if !in_pass {
                                let chunk_buf = match entry.resolve_range(slab_off, desc.size) {
                                    Ok((_, _, chunk_buf)) => chunk_buf,
                                    Err(ShadowResolveError::CrossesChunkBoundary) => {
                                        return Err(GpuError::OutOfRange);
                                    }
                                    Err(_) => return Err(GpuError::InvalidHandle),
                                };
                                restore_replay_indirect_chunk(
                                    host,
                                    id,
                                    &mut indirect_chunks,
                                    chunk_buf,
                                )?;
                                let _ = sa.promote_range_to_shadow(
                                    host,
                                    id,
                                    kind,
                                    slab_id,
                                    slab_off,
                                    desc.size,
                                    PromoteMode::ReadModifyWrite,
                                )?;
                                if entry.classify_range(slab_off, end)
                                    == RangeClassification::AllShadow
                                {
                                    match entry.resolve_range(slab_off, desc.size) {
                                        Ok((shadow_bda, _, _)) => {
                                            eff_addr = shadow_bda;
                                            host.set_root_descriptor(
                                                id,
                                                gantry_host_api::command::RootDescriptor {
                                                    parameter: desc.parameter,
                                                    address: shadow_bda,
                                                    size: desc.size,
                                                },
                                            )?;
                                        }
                                        Err(ShadowResolveError::CrossesChunkBoundary) => {
                                            return Err(GpuError::OutOfRange);
                                        }
                                        Err(_) => return Err(GpuError::InvalidHandle),
                                    }
                                } else {
                                    op.replay(host, id)?;
                                }
                            } else {
                                deferred_in_pass = true;
                                // `in_pass == true`: NEVER bind `shadow_bda` over unpromoted
                                // `Guest` gaps (`#1072`).
                                op.replay(host, id)?;
                            }
                        }
                    }
                } else {
                    op.replay(host, id)?;
                }
                if let Some(sr) = shadow_roots.as_mut() {
                    sr.record_bound(*desc, false, eff_addr, desc.size, deferred_in_pass);
                }
            }
            ReplayOp::DispatchIndirect(address) if !in_pass && let Some(sa) = active_sa => {
                if !indirect_chunks.is_empty() {
                    restore_all_replay_indirect_chunks(host, id, &mut indirect_chunks)?;
                }
                let (eff_addr, _) = resolve_replay_indirect_with_shadow_roots(
                    host,
                    id,
                    kind,
                    sa,
                    *address,
                    12,
                    None,
                    false,
                    &mut indirect_chunks,
                    &mut shadow_roots,
                )?;
                host.dispatch_indirect(id, eff_addr)?;
            }
            ReplayOp::DispatchIndirectEx(args) if !in_pass && let Some(sa) = active_sa => {
                if !indirect_chunks.is_empty() {
                    restore_all_replay_indirect_chunks(host, id, &mut indirect_chunks)?;
                }
                let arg_span =
                    u64::from(args.count.max(1)).saturating_mul(u64::from(args.stride.max(12)));
                let (eff_arg, eff_cnt) = resolve_replay_indirect_with_shadow_roots(
                    host,
                    id,
                    kind,
                    sa,
                    args.address,
                    arg_span,
                    args.count_address,
                    false,
                    &mut indirect_chunks,
                    &mut shadow_roots,
                )?;
                let mut eff_args = *args;
                eff_args.address = eff_arg;
                eff_args.count_address = eff_cnt;
                host.dispatch_indirect_ex(id, eff_args)?;
            }
            ReplayOp::DrawIndirect(args)
            | ReplayOp::DrawIndexedIndirect(args)
            | ReplayOp::DrawMeshTasksIndirect(args)
                if let Some(sa) = active_sa =>
            {
                let default_stride = match op {
                    ReplayOp::DrawIndexedIndirect(_) => 20u32,
                    ReplayOp::DrawIndirect(_) => 16u32,
                    _ => 12u32,
                };
                let arg_span = u64::from(args.count.max(1))
                    .saturating_mul(u64::from(args.stride.max(default_stride)));
                let (eff_arg, eff_cnt) = resolve_replay_indirect_with_shadow_roots(
                    host,
                    id,
                    kind,
                    sa,
                    args.address,
                    arg_span,
                    args.count_address,
                    in_pass,
                    &mut indirect_chunks,
                    &mut shadow_roots,
                )?;
                let mut eff_args = *args;
                eff_args.address = eff_arg;
                eff_args.count_address = eff_cnt;
                match op {
                    ReplayOp::DrawIndirect(_) => host.draw_indirect(id, eff_args)?,
                    ReplayOp::DrawIndexedIndirect(_) => host.draw_indexed_indirect(id, eff_args)?,
                    ReplayOp::DrawMeshTasksIndirect(_) => {
                        host.draw_mesh_tasks_indirect(id, eff_args)?
                    }
                    _ => unreachable!(),
                }
            }
            ReplayOp::SetVaTableRootConstants {
                parameter,
                shadow_safe,
            } => {
                let Some(owner) = va_owner else {
                    return Err(GpuError::InvalidHandle);
                };
                let use_shadow_safe = *shadow_safe && shadow_mode;
                let binding = if !in_pass && let Some(uploads) = pending_va_uploads.as_deref_mut() {
                    let upload = if use_shadow_safe {
                        owner.sync_shadow_safe_snapshot_with_copy(id, kind)?
                    } else {
                        owner.sync_snapshot_with_copy(id, kind)?
                    };
                    let binding = upload.binding;
                    if upload.uploaded_new_version {
                        uploads.push(upload);
                    }
                    binding
                } else if use_shadow_safe {
                    owner.sync_shadow_safe_snapshot()?
                } else {
                    owner.sync_snapshot()?
                };
                let dwords = binding.header.to_shader_dwords();
                host.set_root_constants(id, RootConstants::new(*parameter, &dwords))?;
            }
            _ => op.replay(host, id)?,
        }
        if let (Some(timer), Some(span)) = (rt_timer.as_mut(), rt_span) {
            timer.after(host, id, span);
        }
        if let Some(inj) = injector.as_mut() {
            inj.after_replay(id, op)?;
        }
    }
    if kind != CommandListKind::Copy && !indirect_chunks.is_empty() {
        restore_all_replay_indirect_chunks(host, id, &mut indirect_chunks)?;
    }
    host.end_command_list(id)?;
    Ok(())
}
