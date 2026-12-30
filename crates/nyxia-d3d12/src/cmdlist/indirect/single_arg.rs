//! Single-argument `ExecuteIndirect` graphics and compute dispatch lowering, staging, and
//! shadow-arena planning.

use std::sync::Arc;

use gantry_host_api::command::{CommandListKind, IndirectArgs};
use gantry_host_api::resource::{BufferUsage, GpuAddress};
use gantry_host_api::{BufferId, CommandListId, GpuError, GpuResult, HostGpu};

use crate::command_signature::IndirectArgumentDesc;
use crate::trace::{
    ExecuteIndirectActionKind, classify_host_pipeline_error, d3d12_trace_enabled,
    record_inline_va_dispatch_skipped, record_inline_va_draw_skipped,
    record_unavailable_pso_dispatch_skipped, record_unavailable_pso_draw_skipped,
    record_unbounded_psb_bitcast_draw_skipped, trace_inline_va_dispatch_skipped,
    trace_inline_va_draw_skipped, trace_unavailable_pso_skipped,
    trace_unbounded_psb_bitcast_draw_skipped,
};

use super::super::ID3D12GraphicsCommandList;
use super::super::draws::upload_temp_buffer;
use super::super::epoch_pin::EpochForLookup;
use super::super::recording::{BoundGraphicsPso, Recording, ReplayOpRef, SkippedCall};
use super::{ResolvedIndirectBuffer, read_host_visible_range, record_indirect_ok, reject_indirect};

/// Defensive upper bound on uncounted multi-dispatch `dispatch_indirect` fallback loop entries
/// when `HostGpu::dispatch_indirect_ex` returns [`GpuError::Unsupported`].
const MAX_INDIRECT_DISPATCH_FALLBACK_COMMANDS: u32 = 4096;

#[inline]
fn is_missing_indirect_usage_err(err: &GpuError) -> bool {
    matches!(err, GpuError::InvalidArgument(msg) if msg.contains("lacks INDIRECT usage"))
}

/// Stage any host-visible indirect argument/count buffer lacking `BufferUsage::indirect` into a
/// scratch `Upload` buffer with `indirect | shader_read | copy_source` usage (retained on
/// `rec.scratch_buffers` until `Reset`/`Drop`) so desktop `UPLOAD`-heap indirect buffers execute
/// cleanly on `VkHost`.
fn stage_host_visible_indirect_buffers(
    host: &dyn HostGpu,
    rec: &mut Recording,
    arg: &ResolvedIndirectBuffer<'_>,
    count: Option<&ResolvedIndirectBuffer<'_>>,
) -> GpuResult<(GpuAddress, Option<GpuAddress>)> {
    let indirect_usage = BufferUsage {
        indirect: true,
        shader_read: true,
        copy_source: true,
        ..BufferUsage::NONE
    };
    let mut staged_scratch: Vec<BufferId> = Vec::with_capacity(2);

    let arg_addr = if arg.inner.memory_class.is_host_visible() {
        let bytes = read_host_visible_range(host, arg.buf_id, arg.host_offset, arg.span_bytes)?;
        let scratch_id = upload_temp_buffer(host, indirect_usage, &bytes)?;
        match host.buffer_address(scratch_id) {
            Ok(addr) => {
                staged_scratch.push(scratch_id);
                addr
            }
            Err(e) => {
                host.destroy_buffer(scratch_id);
                return Err(e);
            }
        }
    } else {
        arg.host_addr
    };

    let count_addr = match count {
        Some(cnt) if cnt.inner.memory_class.is_host_visible() => {
            let bytes =
                match read_host_visible_range(host, cnt.buf_id, cnt.host_offset, cnt.span_bytes) {
                    Ok(b) => b,
                    Err(e) => {
                        for id in staged_scratch {
                            host.destroy_buffer(id);
                        }
                        return Err(e);
                    }
                };
            let scratch_id = match upload_temp_buffer(host, indirect_usage, &bytes) {
                Ok(id) => id,
                Err(e) => {
                    for id in staged_scratch {
                        host.destroy_buffer(id);
                    }
                    return Err(e);
                }
            };
            match host.buffer_address(scratch_id) {
                Ok(addr) => {
                    staged_scratch.push(scratch_id);
                    Some(addr)
                }
                Err(e) => {
                    host.destroy_buffer(scratch_id);
                    for id in staged_scratch {
                        host.destroy_buffer(id);
                    }
                    return Err(e);
                }
            }
        }
        Some(cnt) => Some(cnt.host_addr),
        None => None,
    };

    rec.scratch_buffers.extend(staged_scratch);
    Ok((arg_addr, count_addr))
}

/// Planned resolution of one indirect argument or count buffer against
/// [`super::super::shadow_arena::ShadowArenaOwner`] (`#1066`, `#1091`).
struct IndirectShadowPlan {
    buf_id: BufferId,
    host_offset: u64,
    span_bytes: u64,
    chunk_buf: BufferId,
    shadow_bda: GpuAddress,
    /// `true` when the range is currently `Mixed` and requires an in-band guest→shadow gap copy.
    needs_promote: bool,
}

/// Purely classify `buf` against `shadow_arena` without ending render passes or emitting barriers
/// (`#1091`).
///
/// - Returns `Ok(None)` when `buf` is unshadowed or `AllGuest` (read live guest BDA directly).
/// - Returns `Ok(Some(plan))` when `buf` is `AllShadow` (`needs_promote: false`) or `Mixed`
///   (`needs_promote: true`), verifying it fits within a single shadow chunk.
/// - Fails closed with `Err(GpuError::OutOfRange)` if a shadowed/mixed span crosses a chunk
///   boundary or lies outside the shadowed slab.
fn plan_indirect_shadow_buffer(
    buf: &ResolvedIndirectBuffer<'_>,
    shadow_arena: &super::super::shadow_arena::ShadowArenaOwner,
) -> GpuResult<Option<IndirectShadowPlan>> {
    if !shadow_arena.has_any() || buf.span_bytes == 0 {
        return Ok(None);
    }
    let Some(entry) = shadow_arena.get(buf.buf_id) else {
        return Ok(None);
    };
    let end = buf
        .host_offset
        .checked_add(buf.span_bytes)
        .ok_or(GpuError::OutOfRange)?;
    if end > entry.total_bytes {
        return Err(GpuError::OutOfRange);
    }
    let class = entry.classify_range(buf.host_offset, end);
    match class {
        super::super::shadow_arena::RangeClassification::AllGuest => Ok(None),
        super::super::shadow_arena::RangeClassification::AllShadow
        | super::super::shadow_arena::RangeClassification::Mixed => {
            let (shadow_bda, _, chunk_buf) = entry
                .resolve_range(buf.host_offset, buf.span_bytes)
                .map_err(|_| GpuError::OutOfRange)?;
            Ok(Some(IndirectShadowPlan {
                buf_id: buf.buf_id,
                host_offset: buf.host_offset,
                span_bytes: buf.span_bytes,
                chunk_buf,
                shadow_bda,
                needs_promote: class == super::super::shadow_arena::RangeClassification::Mixed,
            }))
        }
    }
}

/// Apply `Mixed -> AllShadow` promotions and once-per-chunk `UnorderedAccess -> IndirectArgument`
/// transitions strictly outside any render pass (`#1066`, `#1091`).
///
/// Always performs **all** promotions (restoring any target chunk already in `IndirectArgument`
/// back to `UnorderedAccess` before gap-copying into it) **before** emitting any
/// `UnorderedAccess -> IndirectArgument` transition so `arg` and `count` sharing a chunk never
/// suffer a copy-while-`IndirectArgument` hazard or emit duplicate barriers.
fn apply_indirect_shadow_plans(
    host: &dyn HostGpu,
    rec: &mut Recording,
    cmd: CommandListId,
    cmd_kind: CommandListKind,
    shadow_arena: &super::super::shadow_arena::ShadowArenaOwner,
    arg_default: GpuAddress,
    arg_plan: Option<&IndirectShadowPlan>,
    count_default: Option<GpuAddress>,
    count_plan: Option<&IndirectShadowPlan>,
) -> GpuResult<((GpuAddress, bool), (Option<GpuAddress>, bool))> {
    // Phase 1: promote all `Mixed` ranges first (restoring their chunk to `UnorderedAccess` if
    // already transitioned to `IndirectArgument`).
    let mut arg_active = arg_plan.is_some();
    if let Some(plan) = arg_plan
        && plan.needs_promote
    {
        rec.restore_shadow_chunk_indirect_to_uav(host, cmd, plan.chunk_buf)?;
        let _ = shadow_arena.promote_range_to_shadow(
            host,
            cmd,
            cmd_kind,
            plan.buf_id,
            plan.host_offset,
            plan.span_bytes,
            super::super::shadow_arena::PromoteMode::ReadModifyWrite,
        )?;
        arg_active = shadow_arena.get(plan.buf_id).is_some_and(|e| {
            e.classify_range(
                plan.host_offset,
                plan.host_offset.saturating_add(plan.span_bytes),
            ) == super::super::shadow_arena::RangeClassification::AllShadow
        });
    }
    let mut count_active = count_plan.is_some();
    if let Some(plan) = count_plan
        && plan.needs_promote
    {
        rec.restore_shadow_chunk_indirect_to_uav(host, cmd, plan.chunk_buf)?;
        let _ = shadow_arena.promote_range_to_shadow(
            host,
            cmd,
            cmd_kind,
            plan.buf_id,
            plan.host_offset,
            plan.span_bytes,
            super::super::shadow_arena::PromoteMode::ReadModifyWrite,
        )?;
        count_active = shadow_arena.get(plan.buf_id).is_some_and(|e| {
            e.classify_range(
                plan.host_offset,
                plan.host_offset.saturating_add(plan.span_bytes),
            ) == super::super::shadow_arena::RangeClassification::AllShadow
        });
    }

    // Phase 2: transition each newly-needed unique shadow chunk once to `IndirectArgument`.
    let mut to_transition: Vec<BufferId> = Vec::new();
    if arg_active
        && let Some(plan) = arg_plan
        && !rec.is_shadow_chunk_in_indirect_state(plan.chunk_buf)
        && !to_transition.contains(&plan.chunk_buf)
    {
        to_transition.push(plan.chunk_buf);
    }
    if count_active
        && let Some(plan) = count_plan
        && !rec.is_shadow_chunk_in_indirect_state(plan.chunk_buf)
        && !to_transition.contains(&plan.chunk_buf)
    {
        to_transition.push(plan.chunk_buf);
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
        for buf_id in to_transition {
            rec.mark_shadow_chunk_indirect_state(buf_id);
        }
    }

    let arg_res = match arg_plan {
        Some(plan) if arg_active => (plan.shadow_bda, true),
        _ => (arg_default, false),
    };
    let count_res = match count_plan {
        Some(plan) if count_active => (Some(plan.shadow_bda), true),
        _ => (count_default, false),
    };
    Ok((arg_res, count_res))
}

#[allow(clippy::too_many_arguments)]
fn skip_unavailable_graphics_indirect(
    rec: &mut Recording,
    obj: &ID3D12GraphicsCommandList,
    terminal: IndirectArgumentDesc,
    max_command_count: u32,
    byte_stride: u32,
    arg: &ResolvedIndirectBuffer<'_>,
    has_count_buffer: bool,
    info: crate::pipeline::UnavailablePsoInfo,
) {
    record_unavailable_pso_draw_skipped();
    if terminal == IndirectArgumentDesc::DispatchMesh {
        crate::trace::record_mesh_draw_skipped();
    }
    trace_unavailable_pso_skipped("indirect_draw", info.ordinal, info.stage, info.reason);
    rec.note_skip(
        &obj.state,
        false,
        SkippedCall::Indirect {
            max_commands: max_command_count,
            byte_stride,
            buffer: arg.buf_id,
            offset: arg.host_offset,
            cpu_visible: arg.inner.memory_class.is_host_visible(),
            count_buffer: has_count_buffer,
        },
        info,
    );
    if crate::frame_inspect::is_capturing() {
        rec.record_frame_inspect_skip("unavailable_pso_draws", info.ordinal, info.reason);
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn execute_single_arg_graphics(
    obj: &ID3D12GraphicsCommandList,
    terminal: IndirectArgumentDesc,
    action_kind: ExecuteIndirectActionKind,
    byte_stride: u32,
    max_command_count: u32,
    arg: &ResolvedIndirectBuffer<'_>,
    count: Option<&ResolvedIndirectBuffer<'_>>,
    epoch: EpochForLookup<'_>,
) {
    let has_count_buffer = count.is_some();
    let host = &*obj.state.host;
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if rec.closed {
        reject_indirect(
            action_kind,
            "closed_cmdlist",
            max_command_count,
            has_count_buffer,
        );
        return;
    }
    if let Some(info) = rec.unavailable_graphics_pso {
        skip_unavailable_graphics_indirect(
            &mut rec,
            obj,
            terminal,
            max_command_count,
            byte_stride,
            arg,
            has_count_buffer,
            info,
        );
        return;
    }
    if rec.graphics_pso.is_none() {
        if terminal == IndirectArgumentDesc::DispatchMesh {
            crate::trace::record_mesh_draw_skipped();
        }
        reject_indirect(
            action_kind,
            "no_graphics_pipeline",
            max_command_count,
            has_count_buffer,
        );
        return;
    }
    if obj.state.is_xbox && rec.graphics_pso_uses_unrooted_bda {
        let op = match terminal {
            IndirectArgumentDesc::Draw => "indirect_draw",
            IndirectArgumentDesc::DrawIndexed => "indirect_draw_indexed",
            IndirectArgumentDesc::DispatchMesh => {
                crate::trace::record_mesh_draw_skipped();
                "indirect_dispatch_mesh"
            }
            _ => "indirect_draw",
        };
        record_inline_va_draw_skipped();
        trace_inline_va_draw_skipped(
            op,
            max_command_count,
            0,
            u32::try_from(rec.inline_upload_blocks.len()).unwrap_or(u32::MAX),
            u8::try_from(rec.graphics_root.descriptors.len()).unwrap_or(u8::MAX),
            u8::try_from(rec.graphics_root.constants.len()).unwrap_or(u8::MAX),
        );
        if crate::frame_inspect::is_capturing() {
            let ord = rec.bound_graphics_variant.and_then(|id| {
                crate::frame_inspect::lookup_graphics_pso_ordinal(&obj.state.host, id)
            });
            rec.record_frame_inspect_skip("inline_va_draws", ord, "unrooted_bda");
        }
        return;
    }
    if let Some(reason) =
        rec.eval_graphics_psb_bitcast_skip_reason(obj.state.rt_control.diag_psb_uma_mode())
    {
        let op = match terminal {
            IndirectArgumentDesc::Draw => "indirect_draw",
            IndirectArgumentDesc::DrawIndexed => "indirect_draw_indexed",
            IndirectArgumentDesc::DispatchMesh => {
                crate::trace::record_mesh_draw_skipped();
                "indirect_dispatch_mesh"
            }
            _ => "indirect_draw",
        };
        record_unbounded_psb_bitcast_draw_skipped();
        trace_unbounded_psb_bitcast_draw_skipped(
            op,
            max_command_count,
            0,
            u8::try_from(rec.graphics_root.descriptors.len()).unwrap_or(u8::MAX),
            u8::try_from(rec.graphics_root.constants.len()).unwrap_or(u8::MAX),
        );
        let pending_extents = if crate::frame_inspect::is_capturing() {
            let ord = rec.bound_graphics_variant.and_then(|id| {
                crate::frame_inspect::lookup_graphics_pso_ordinal(&obj.state.host, id)
            });
            rec.record_frame_inspect_skip("unbounded_psb_bitcast_draws", ord, reason)
        } else {
            None
        };
        drop(rec);
        if let Some((ev_idx, probes)) = pending_extents {
            super::super::recording::resolve_and_patch_psb_skip_extents(obj, ev_idx, &probes);
        }
        return;
    }
    if terminal == IndirectArgumentDesc::DispatchMesh {
        if !rec
            .graphics_pso
            .as_ref()
            .is_some_and(BoundGraphicsPso::is_mesh)
        {
            crate::trace::record_mesh_draw_skipped();
            reject_indirect(
                action_kind,
                "vertex_pipeline_bound",
                max_command_count,
                has_count_buffer,
            );
            return;
        }
    } else if rec
        .graphics_pso
        .as_ref()
        .is_some_and(BoundGraphicsPso::is_mesh)
    {
        reject_indirect(
            action_kind,
            "mesh_pipeline_bound",
            max_command_count,
            has_count_buffer,
        );
        return;
    }
    let shadow_mode =
        obj.state.rt_control.diag_psb_uma_mode() == crate::rt_control::DiagPsbUmaMode::ShadowArena;
    let active_shadow = obj.state.shadow_arena().map(Arc::as_ref);
    // From here on something goes to the host. Until here the call was free to leave nothing, and
    // `epoch`, dropped after the lock's guard, is given back then.
    epoch.keep();
    if let Err(reason) = rec.prepare_graphics_shadow_state(host, active_shadow, shadow_mode) {
        if terminal == IndirectArgumentDesc::DispatchMesh {
            crate::trace::record_mesh_draw_skipped();
        }
        reject_indirect(action_kind, reason, max_command_count, has_count_buffer);
        return;
    }
    let mut effective_arg_addr = arg.host_addr;
    let mut effective_count_addr = count.map(|c| c.host_addr);
    let mut arg_is_shadow = false;
    let mut count_is_shadow = false;
    if let Some(sa) = shadow_mode
        .then_some(active_shadow)
        .flatten()
        .filter(|sa| sa.has_any())
    {
        let arg_plan = match plan_indirect_shadow_buffer(arg, sa) {
            Ok(plan) => plan,
            Err(e) => {
                if terminal == IndirectArgumentDesc::DispatchMesh {
                    crate::trace::record_mesh_draw_skipped();
                }
                let reason = classify_host_pipeline_error(&e);
                rec.record_err_for("ShadowResolveIndirectArg", Err(e));
                reject_indirect(action_kind, reason, max_command_count, has_count_buffer);
                return;
            }
        };
        let count_plan = match count {
            Some(cnt) => match plan_indirect_shadow_buffer(cnt, sa) {
                Ok(plan) => plan,
                Err(e) => {
                    if terminal == IndirectArgumentDesc::DispatchMesh {
                        crate::trace::record_mesh_draw_skipped();
                    }
                    let reason = classify_host_pipeline_error(&e);
                    rec.record_err_for("ShadowResolveIndirectCount", Err(e));
                    reject_indirect(action_kind, reason, max_command_count, has_count_buffer);
                    return;
                }
            },
            None => None,
        };
        let needs_slow_path = arg_plan.as_ref().is_some_and(|p| {
            p.needs_promote || !rec.is_shadow_chunk_in_indirect_state(p.chunk_buf)
        }) || count_plan.as_ref().is_some_and(|p| {
            p.needs_promote || !rec.is_shadow_chunk_in_indirect_state(p.chunk_buf)
        });
        if needs_slow_path {
            rec.end_pass_if_active(host);
            let Some(pre_cmd) = rec.ensure_segment_kind(host, CommandListKind::Graphics) else {
                if terminal == IndirectArgumentDesc::DispatchMesh {
                    crate::trace::record_mesh_draw_skipped();
                }
                reject_indirect(
                    action_kind,
                    "ensure_segment_failed",
                    max_command_count,
                    has_count_buffer,
                );
                return;
            };
            match apply_indirect_shadow_plans(
                host,
                &mut rec,
                pre_cmd,
                CommandListKind::Graphics,
                sa,
                arg.host_addr,
                arg_plan.as_ref(),
                count.map(|c| c.host_addr),
                count_plan.as_ref(),
            ) {
                Ok(((addr, is_s), (cnt_addr, cnt_is_s))) => {
                    effective_arg_addr = addr;
                    arg_is_shadow = is_s;
                    effective_count_addr = cnt_addr;
                    count_is_shadow = cnt_is_s;
                }
                Err(e) => {
                    if terminal == IndirectArgumentDesc::DispatchMesh {
                        crate::trace::record_mesh_draw_skipped();
                    }
                    let reason = classify_host_pipeline_error(&e);
                    rec.record_err_for("ShadowResolveIndirectArg", Err(e));
                    reject_indirect(action_kind, reason, max_command_count, has_count_buffer);
                    return;
                }
            }
        } else {
            // Steady-state fast path (`#1091`): all shadowed indirect buffers are already
            // `AllShadow` and their chunk(s) are already in `ResourceState::IndirectArgument`
            // on this segment — zero pass break, zero barrier.
            if let Some(plan) = arg_plan {
                effective_arg_addr = plan.shadow_bda;
                arg_is_shadow = true;
            }
            if let Some(plan) = count_plan {
                effective_count_addr = Some(plan.shadow_bda);
                count_is_shadow = true;
            }
        }
    }
    let prepared_va = if terminal == IndirectArgumentDesc::DispatchMesh {
        let va_shadow_safe = shadow_mode && rec.graphics_pso_mutating_va_translated;
        match super::super::draws::prepare_va_table_for_mesh_draw(
            &mut rec,
            obj.state.va_table.as_ref(),
            &obj.state.buffer_addrs,
            host,
            va_shadow_safe,
        ) {
            Ok(prepared) => prepared,
            Err(reason) => {
                crate::trace::record_mesh_draw_skipped();
                reject_indirect(action_kind, reason, max_command_count, has_count_buffer);
                return;
            }
        }
    } else {
        None
    };
    let Some(cmd) = rec.ensure_pass_open(host) else {
        if let Some(info) = rec.unavailable_graphics_pso {
            skip_unavailable_graphics_indirect(
                &mut rec,
                obj,
                terminal,
                max_command_count,
                byte_stride,
                arg,
                has_count_buffer,
                info,
            );
        } else {
            if terminal == IndirectArgumentDesc::DispatchMesh {
                crate::trace::record_mesh_draw_skipped();
            }
            reject_indirect(
                action_kind,
                "ensure_pass_open_failed",
                max_command_count,
                has_count_buffer,
            );
        }
        return;
    };
    if let Err(reason) =
        rec.flush_graphics_root_with_shadow(&obj.state.host, cmd, active_shadow, shadow_mode)
    {
        if terminal == IndirectArgumentDesc::DispatchMesh {
            crate::trace::record_mesh_draw_skipped();
        }
        reject_indirect(action_kind, reason, max_command_count, has_count_buffer);
        return;
    }
    if let Err(reason) =
        super::super::draws::bind_prepared_va_table_for_mesh_draw(&mut rec, host, cmd, prepared_va)
    {
        crate::trace::record_mesh_draw_skipped();
        reject_indirect(action_kind, reason, max_command_count, has_count_buffer);
        return;
    }

    let make_args = |arg_addr: GpuAddress, count_addr: Option<GpuAddress>| -> IndirectArgs {
        let mut args = match terminal {
            IndirectArgumentDesc::Draw => IndirectArgs::draws(arg_addr, max_command_count),
            IndirectArgumentDesc::DrawIndexed => {
                IndirectArgs::indexed_draws(arg_addr, max_command_count)
            }
            IndirectArgumentDesc::DispatchMesh => {
                IndirectArgs::mesh_draws(arg_addr, max_command_count)
            }
            _ => unreachable!("non-graphics terminal passed to execute_single_arg_graphics"),
        }
        .with_stride(byte_stride);
        if let Some(c_addr) = count_addr {
            args = args.counted_by(c_addr);
        }
        args
    };

    let call_host = |args: IndirectArgs| -> GpuResult<()> {
        match terminal {
            IndirectArgumentDesc::Draw => host.draw_indirect(cmd, args),
            IndirectArgumentDesc::DrawIndexed => host.draw_indexed_indirect(cmd, args),
            IndirectArgumentDesc::DispatchMesh => host.draw_mesh_tasks_indirect(cmd, args),
            _ => unreachable!("non-graphics terminal passed to execute_single_arg_graphics"),
        }
    };

    let mut final_args = make_args(effective_arg_addr, effective_count_addr);
    let mut res = call_host(final_args);

    if let Err(ref err) = res
        && is_missing_indirect_usage_err(err)
        && !arg_is_shadow
        && !count_is_shadow
        && (arg.inner.memory_class.is_host_visible()
            || count.is_some_and(|c| c.inner.memory_class.is_host_visible()))
    {
        match stage_host_visible_indirect_buffers(host, &mut rec, arg, count) {
            Ok((staged_arg_addr, staged_cnt_addr)) => {
                final_args = make_args(staged_arg_addr, staged_cnt_addr);
                res = call_host(final_args);
            }
            Err(stage_err) => {
                res = Err(stage_err);
            }
        }
    }

    let replay_args = make_args(
        if arg_is_shadow {
            arg.host_addr
        } else {
            final_args.address
        },
        if count_is_shadow {
            count.map(|c| c.host_addr)
        } else {
            final_args.count_address
        },
    );
    match res {
        Ok(()) => {
            let op = match terminal {
                IndirectArgumentDesc::Draw => ReplayOpRef::DrawIndirect(replay_args),
                IndirectArgumentDesc::DrawIndexed => ReplayOpRef::DrawIndexedIndirect(replay_args),
                IndirectArgumentDesc::DispatchMesh => {
                    crate::trace::record_mesh_draw_recorded();
                    ReplayOpRef::DrawMeshTasksIndirect(replay_args)
                }
                _ => unreachable!("non-graphics terminal passed to execute_single_arg_graphics"),
            };
            rec.push_replay_op(op);
            if crate::frame_inspect::should_record_indirect_capture() {
                let kind = match terminal {
                    IndirectArgumentDesc::Draw => crate::frame_inspect::IndirectDrawKind::Draw,
                    IndirectArgumentDesc::DrawIndexed => {
                        crate::frame_inspect::IndirectDrawKind::DrawIndexed
                    }
                    IndirectArgumentDesc::DispatchMesh => {
                        crate::frame_inspect::IndirectDrawKind::DispatchMesh
                    }
                    _ => {
                        unreachable!("non-graphics terminal passed to execute_single_arg_graphics")
                    }
                };
                let pso_ordinal = rec.bound_graphics_variant.and_then(|id| {
                    crate::frame_inspect::lookup_graphics_pso_ordinal(&obj.state.host, id)
                });
                let local_pass_index = rec.current_local_pass_index();
                let replay_op_index = rec.last_replay_op_index();
                rec.record_frame_inspect_indirect_capture(
                    crate::frame_inspect::LocalIndirectCapture {
                        kind,
                        pso_ordinal,
                        local_pass_index,
                        replay_op_index,
                        max_command_count,
                        stride: byte_stride,
                        source: crate::frame_inspect::IndirectCaptureSource::GpuBuffer {
                            arg_resource: Arc::clone(arg.inner),
                            arg_buf_id: arg.buf_id,
                            arg_host_offset: arg.host_offset,
                            arg_address: arg.host_addr,
                            count_resource: count.map(|c| Arc::clone(c.inner)),
                            count_buf_id: count.map(|c| c.buf_id),
                            count_host_offset: count.map(|c| c.host_offset),
                            count_address: count.map(|c| c.host_addr),
                        },
                    },
                );
            }
            if d3d12_trace_enabled()
                && let Some(tex_id) = rec.bound_rtv0_tex_id
            {
                rec.last_drawn_rtv0 =
                    crate::resource::lookup_trace_rtv_resource(&obj.state.host, tex_id);
            }
            record_indirect_ok(action_kind, max_command_count, has_count_buffer, false);
        }
        Err(GpuError::Unsupported(_)) => {
            if terminal == IndirectArgumentDesc::DispatchMesh {
                crate::trace::record_mesh_draw_skipped();
            }
            reject_indirect(
                action_kind,
                "unsupported",
                max_command_count,
                has_count_buffer,
            );
        }
        Err(e) => {
            if terminal == IndirectArgumentDesc::DispatchMesh {
                crate::trace::record_mesh_draw_skipped();
            }
            reject_indirect(
                action_kind,
                classify_host_pipeline_error(&e),
                max_command_count,
                has_count_buffer,
            );
            rec.record_err_for("ExecuteIndirect", Err(e));
        }
    }
}

fn record_compute_indirect_capture(
    host: &Arc<dyn HostGpu>,
    rec: &mut Recording,
    max_command_count: u32,
    byte_stride: u32,
    arg: &ResolvedIndirectBuffer<'_>,
    count: Option<&ResolvedIndirectBuffer<'_>>,
    arg_offset_delta: u64,
) {
    if !crate::frame_inspect::should_record_indirect_capture() {
        return;
    }
    let pso_ordinal = rec
        .compute_pso
        .as_ref()
        .and_then(|p| crate::frame_inspect::lookup_compute_pso_ordinal(host, p.id()));
    let replay_op_index = rec.last_replay_op_index();
    rec.record_frame_inspect_indirect_capture(crate::frame_inspect::LocalIndirectCapture {
        kind: crate::frame_inspect::IndirectDrawKind::Dispatch,
        pso_ordinal,
        local_pass_index: None,
        replay_op_index,
        max_command_count,
        stride: byte_stride,
        source: crate::frame_inspect::IndirectCaptureSource::GpuBuffer {
            arg_resource: Arc::clone(arg.inner),
            arg_buf_id: arg.buf_id,
            arg_host_offset: arg.host_offset.saturating_add(arg_offset_delta),
            arg_address: arg.host_addr.saturating_add(arg_offset_delta),
            count_resource: count.map(|c| Arc::clone(c.inner)),
            count_buf_id: count.map(|c| c.buf_id),
            count_host_offset: count.map(|c| c.host_offset),
            count_address: count.map(|c| c.host_addr),
        },
    });
}

pub(super) fn execute_single_arg_dispatch(
    obj: &ID3D12GraphicsCommandList,
    action_kind: ExecuteIndirectActionKind,
    byte_stride: u32,
    max_command_count: u32,
    arg: &ResolvedIndirectBuffer<'_>,
    count: Option<&ResolvedIndirectBuffer<'_>>,
    epoch: EpochForLookup<'_>,
) {
    let has_count_buffer = count.is_some();
    let host = &*obj.state.host;
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if rec.closed {
        reject_indirect(
            action_kind,
            "closed_cmdlist",
            max_command_count,
            has_count_buffer,
        );
        return;
    }
    let call = SkippedCall::Indirect {
        max_commands: max_command_count,
        byte_stride,
        buffer: arg.buf_id,
        offset: arg.host_offset,
        cpu_visible: arg.inner.memory_class.is_host_visible(),
        count_buffer: has_count_buffer,
    };
    if let Some(info) = rec.unavailable_compute_pso {
        record_unavailable_pso_dispatch_skipped();
        trace_unavailable_pso_skipped("indirect_dispatch", info.ordinal, info.stage, info.reason);
        rec.note_skip(&obj.state, true, call, info);
        if crate::frame_inspect::is_capturing() {
            rec.record_frame_inspect_skip("unavailable_pso_dispatches", info.ordinal, info.reason);
        }
        return;
    }
    if rec.compute_pso.is_none() {
        reject_indirect(
            action_kind,
            "no_compute_pipeline",
            max_command_count,
            has_count_buffer,
        );
        return;
    }
    if obj.state.is_xbox && rec.compute_pso_uses_unrooted_bda {
        record_inline_va_dispatch_skipped();
        trace_inline_va_dispatch_skipped(
            max_command_count,
            0,
            0,
            u32::try_from(rec.inline_upload_blocks.len()).unwrap_or(u32::MAX),
            u8::try_from(rec.compute_root.descriptors.len()).unwrap_or(u8::MAX),
            u8::try_from(rec.compute_root.constants.len()).unwrap_or(u8::MAX),
        );
        if crate::frame_inspect::is_capturing() {
            let ord = rec.compute_pso.as_ref().and_then(|p| {
                crate::frame_inspect::lookup_compute_pso_ordinal(&obj.state.host, p.id())
            });
            rec.record_frame_inspect_skip("inline_va_dispatches", ord, "unrooted_bda");
        }
        return;
    }
    let diag_mode = obj.state.rt_control.diag_psb_uma_mode();
    let Some(admitted) = super::super::recording::admit_compute_psb_two_phase(
        obj,
        rec,
        diag_mode,
        max_command_count,
        0,
        0,
        call,
    ) else {
        return;
    };
    let mut rec = admitted.rec;
    let zero_unbound_params = admitted.zero_unbound_params;
    let use_shadow_safe_va_table = admitted.use_shadow_safe_va_table;
    let mut pending_written = Some(admitted.pending_written);
    let admitted_via_shadow = admitted.admitted_via_shadow;
    if rec.compute_pso_uses_va_translated_bda
        && let crate::rt_control::RtGateDecision::Skip {
            kind,
            reason,
            pso_hash,
        } = obj.state.rt_control.evaluate_va_compute(
            rec.compute_pso_uses_bvh_software_traversal,
            rec.compute_pso_shader_digest,
        )
    {
        crate::trace::record_rt_stage_gated_dispatch_skipped();
        crate::trace::trace_rt_stage_gated_dispatch_skipped(
            "indirect_dispatch",
            kind.as_str(),
            reason.as_str(),
            &pso_hash,
            max_command_count,
            0,
            0,
        );
        if crate::frame_inspect::is_capturing() {
            let ord = rec.compute_pso.as_ref().and_then(|p| {
                crate::frame_inspect::lookup_compute_pso_ordinal(&obj.state.host, p.id())
            });
            rec.record_frame_inspect_rt_skip(
                "rt_stage_gated_dispatches",
                ord,
                reason.as_str(),
                pso_hash,
                kind.as_str(),
            );
        }
        return;
    }
    // From here on something goes to the host. Until here the call was free to leave nothing, and
    // `epoch`, dropped after the lock's guard, is given back then.
    epoch.keep();
    rec.end_pass_if_active(host);
    let Some(cmd) =
        rec.ensure_compute_segment_for_dispatch_with_zero_params(host, &zero_unbound_params)
    else {
        reject_indirect(
            action_kind,
            "ensure_segment_failed",
            max_command_count,
            has_count_buffer,
        );
        return;
    };
    if let Err(e) = rec.restore_shadow_indirect_chunks_to_uav(host, cmd) {
        let reason = classify_host_pipeline_error(&e);
        rec.record_err_for("ShadowRestoreIndirectChunks", Err(e));
        reject_indirect(action_kind, reason, max_command_count, has_count_buffer);
        return;
    }
    let shadow_mode = diag_mode == crate::rt_control::DiagPsbUmaMode::ShadowArena;
    let active_sa = shadow_mode
        .then(|| obj.state.shadow_arena().map(Arc::as_ref))
        .flatten();
    if let Some(pw) = pending_written.as_ref()
        && let Err(e) = pw.promote_in_band(host, cmd, CommandListKind::Compute, active_sa)
    {
        let reason = classify_host_pipeline_error(&e);
        rec.record_err_for("ShadowPromoteIndirectCompute", Err(e));
        reject_indirect(action_kind, reason, max_command_count, has_count_buffer);
        return;
    }
    if let Err(reason) = rec.flush_compute_root(
        &obj.state.host,
        cmd,
        obj.state.shadow_arena().map(Arc::as_ref),
        shadow_mode,
    ) {
        if reason == "shadow_chunk_crossing" {
            crate::trace::record_diag_psb_uma_rejected_unknown();
        }
        reject_indirect(action_kind, reason, max_command_count, has_count_buffer);
        return;
    }
    if let Err(reason) = rec.sync_and_bind_va_table_for_compute(
        obj.state.va_table.as_ref(),
        &obj.state.buffer_addrs,
        host,
        cmd,
        shadow_mode && use_shadow_safe_va_table,
    ) {
        reject_indirect(action_kind, reason, max_command_count, has_count_buffer);
        return;
    }
    rec.bind_bvh_telemetry_for_compute(&obj.state.rt_control, obj.state.bvh_telemetry(), host, cmd);

    let (mut effective_arg_addr, mut arg_is_shadow) = (arg.host_addr, false);
    let (mut effective_count_addr, mut count_is_shadow) = (count.map(|c| c.host_addr), false);
    if let Some(sa) = active_sa.filter(|sa| sa.has_any()) {
        let arg_plan = match plan_indirect_shadow_buffer(arg, sa) {
            Ok(plan) => plan,
            Err(e) => {
                let reason = classify_host_pipeline_error(&e);
                rec.record_err_for("ShadowResolveIndirectArg", Err(e));
                reject_indirect(action_kind, reason, max_command_count, has_count_buffer);
                return;
            }
        };
        let count_plan = match count {
            Some(cnt) => match plan_indirect_shadow_buffer(cnt, sa) {
                Ok(plan) => plan,
                Err(e) => {
                    let reason = classify_host_pipeline_error(&e);
                    rec.record_err_for("ShadowResolveIndirectCount", Err(e));
                    reject_indirect(action_kind, reason, max_command_count, has_count_buffer);
                    return;
                }
            },
            None => None,
        };
        match apply_indirect_shadow_plans(
            host,
            &mut rec,
            cmd,
            CommandListKind::Compute,
            sa,
            arg.host_addr,
            arg_plan.as_ref(),
            count.map(|c| c.host_addr),
            count_plan.as_ref(),
        ) {
            Ok(((addr, is_s), (cnt_addr, cnt_is_s))) => {
                effective_arg_addr = addr;
                arg_is_shadow = is_s;
                effective_count_addr = cnt_addr;
                count_is_shadow = cnt_is_s;
            }
            Err(e) => {
                let reason = classify_host_pipeline_error(&e);
                rec.record_err_for("ShadowResolveIndirectArg", Err(e));
                reject_indirect(action_kind, reason, max_command_count, has_count_buffer);
                return;
            }
        }
    }

    let ts_slot = rec.begin_rt_dispatch_timestamp(
        &obj.state.rt_control,
        obj.state.rt_timestamps.as_ref(),
        host,
        cmd,
    );

    if max_command_count == 1 && !has_count_buffer {
        let mut final_addr = effective_arg_addr;
        let mut res = host.dispatch_indirect(cmd, final_addr);
        if let Err(ref err) = res
            && is_missing_indirect_usage_err(err)
            && !arg_is_shadow
            && arg.inner.memory_class.is_host_visible()
        {
            match stage_host_visible_indirect_buffers(host, &mut rec, arg, None) {
                Ok((staged_arg_addr, _)) => {
                    final_addr = staged_arg_addr;
                    res = host.dispatch_indirect(cmd, final_addr);
                }
                Err(stage_err) => {
                    res = Err(stage_err);
                }
            }
        }
        if let Some(slot) = ts_slot {
            rec.end_rt_dispatch_timestamp(
                slot,
                obj.state.rt_timestamps.as_ref(),
                host,
                cmd,
                res.is_ok(),
                None,
            );
        }
        match res {
            Ok(()) => {
                if let Some(id) = rec.compute_pso_template_id {
                    crate::pipeline_wait::stale_ran(id);
                }
                if let Some(pw) = pending_written.take() {
                    let active_sa = obj.state.shadow_arena().map(Arc::as_ref);
                    pw.commit(&mut rec, active_sa);
                    if shadow_mode
                        && (rec.compute_pso_uses_va_translated_bda || admitted_via_shadow)
                    {
                        let kind = if rec.compute_pso_uses_va_translated_bda {
                            crate::rt_control::RtPassKind::from_bvh_flag(
                                rec.compute_pso_uses_bvh_software_traversal,
                            )
                            .as_str()
                        } else {
                            "shadow_psb"
                        };
                        super::super::shadow_arena::record_shadow_rt_dispatch_diag(
                            rec.compute_pso_shader_digest,
                            kind,
                            [max_command_count, 0, 0],
                            active_sa.map_or(
                                0,
                                super::super::shadow_arena::ShadowArenaOwner::live_slab_count,
                            ),
                        );
                    }
                }
                if obj.state.rt_control.diag_validate_enabled() {
                    rec.harvest_traversal_roots_for_validate();
                }
                let replay_addr = if arg_is_shadow {
                    arg.host_addr
                } else {
                    final_addr
                };
                rec.push_replay_op(ReplayOpRef::DispatchIndirect(replay_addr));
                rec.increment_active_segment_dispatch_count();
                record_compute_indirect_capture(
                    &obj.state.host,
                    &mut rec,
                    max_command_count,
                    byte_stride,
                    arg,
                    None,
                    0,
                );
                record_indirect_ok(action_kind, max_command_count, false, false);
            }
            Err(GpuError::Unsupported(_)) => {
                reject_indirect(action_kind, "unsupported", max_command_count, false);
            }
            Err(e) => {
                reject_indirect(
                    action_kind,
                    classify_host_pipeline_error(&e),
                    max_command_count,
                    false,
                );
                rec.record_err_for("ExecuteIndirect", Err(e));
            }
        }
        return;
    }

    let make_args = |arg_addr: GpuAddress, count_addr: Option<GpuAddress>| -> IndirectArgs {
        let mut args = IndirectArgs::dispatches(arg_addr, max_command_count, byte_stride);
        if let Some(c_addr) = count_addr {
            args = args.counted_by(c_addr);
        }
        args
    };

    let mut final_args = make_args(effective_arg_addr, effective_count_addr);
    let mut res = host.dispatch_indirect_ex(cmd, final_args);

    if let Err(ref err) = res
        && is_missing_indirect_usage_err(err)
        && !arg_is_shadow
        && !count_is_shadow
        && (arg.inner.memory_class.is_host_visible()
            || count.is_some_and(|c| c.inner.memory_class.is_host_visible()))
    {
        match stage_host_visible_indirect_buffers(host, &mut rec, arg, count) {
            Ok((staged_arg_addr, staged_cnt_addr)) => {
                final_args = make_args(staged_arg_addr, staged_cnt_addr);
                res = host.dispatch_indirect_ex(cmd, final_args);
            }
            Err(stage_err) => {
                res = Err(stage_err);
            }
        }
    }

    match res {
        Ok(()) => {
            if let Some(id) = rec.compute_pso_template_id {
                crate::pipeline_wait::stale_ran(id);
            }
            if let Some(pw) = pending_written.take() {
                let active_sa = obj.state.shadow_arena().map(Arc::as_ref);
                pw.commit(&mut rec, active_sa);
                if shadow_mode && (rec.compute_pso_uses_va_translated_bda || admitted_via_shadow) {
                    let kind = if rec.compute_pso_uses_va_translated_bda {
                        crate::rt_control::RtPassKind::from_bvh_flag(
                            rec.compute_pso_uses_bvh_software_traversal,
                        )
                        .as_str()
                    } else {
                        "shadow_psb"
                    };
                    super::super::shadow_arena::record_shadow_rt_dispatch_diag(
                        rec.compute_pso_shader_digest,
                        kind,
                        [max_command_count, 0, 0],
                        active_sa.map_or(
                            0,
                            super::super::shadow_arena::ShadowArenaOwner::live_slab_count,
                        ),
                    );
                }
            }
            if let Some(slot) = ts_slot {
                rec.end_rt_dispatch_timestamp(
                    slot,
                    obj.state.rt_timestamps.as_ref(),
                    host,
                    cmd,
                    true,
                    None,
                );
            }
            if obj.state.rt_control.diag_validate_enabled() {
                rec.harvest_traversal_roots_for_validate();
            }
            let replay_args = make_args(
                if arg_is_shadow {
                    arg.host_addr
                } else {
                    final_args.address
                },
                if count_is_shadow {
                    count.map(|c| c.host_addr)
                } else {
                    final_args.count_address
                },
            );
            rec.push_replay_op(ReplayOpRef::DispatchIndirectEx(replay_args));
            rec.increment_active_segment_dispatch_count();
            record_compute_indirect_capture(
                &obj.state.host,
                &mut rec,
                max_command_count,
                byte_stride,
                arg,
                count,
                0,
            );
            record_indirect_ok(action_kind, max_command_count, has_count_buffer, false);
        }
        Err(GpuError::Unsupported(_)) if !has_count_buffer => {
            if max_command_count > MAX_INDIRECT_DISPATCH_FALLBACK_COMMANDS {
                if let Some(slot) = ts_slot {
                    rec.end_rt_dispatch_timestamp(
                        slot,
                        obj.state.rt_timestamps.as_ref(),
                        host,
                        cmd,
                        false,
                        None,
                    );
                }
                reject_indirect(
                    action_kind,
                    "dispatch_count_too_large",
                    max_command_count,
                    false,
                );
                return;
            }
            let mut base_addr = final_args.address;
            for i in 0..max_command_count {
                let Some(entry_off) = u64::from(i).checked_mul(u64::from(byte_stride)) else {
                    if let Some(slot) = ts_slot {
                        rec.end_rt_dispatch_timestamp(
                            slot,
                            obj.state.rt_timestamps.as_ref(),
                            host,
                            cmd,
                            false,
                            None,
                        );
                    }
                    reject_indirect(
                        action_kind,
                        "argument_span_overflow",
                        max_command_count,
                        false,
                    );
                    return;
                };
                let Some(entry_addr) = base_addr.checked_add(entry_off) else {
                    if let Some(slot) = ts_slot {
                        rec.end_rt_dispatch_timestamp(
                            slot,
                            obj.state.rt_timestamps.as_ref(),
                            host,
                            cmd,
                            false,
                            None,
                        );
                    }
                    reject_indirect(
                        action_kind,
                        "host_address_overflow",
                        max_command_count,
                        false,
                    );
                    return;
                };
                let mut entry_res = host.dispatch_indirect(cmd, entry_addr);
                if i == 0
                    && let Err(ref err) = entry_res
                    && is_missing_indirect_usage_err(err)
                    && !arg_is_shadow
                    && arg.inner.memory_class.is_host_visible()
                {
                    match stage_host_visible_indirect_buffers(host, &mut rec, arg, None) {
                        Ok((staged_arg_addr, _)) => {
                            base_addr = staged_arg_addr;
                            entry_res = host.dispatch_indirect(cmd, base_addr);
                        }
                        Err(stage_err) => {
                            entry_res = Err(stage_err);
                        }
                    }
                }
                match entry_res {
                    Ok(()) => {
                        if let Some(id) = rec.compute_pso_template_id {
                            crate::pipeline_wait::stale_ran(id);
                        }
                        if let Some(pw) = pending_written.take() {
                            let active_sa = obj.state.shadow_arena().map(Arc::as_ref);
                            pw.commit(&mut rec, active_sa);
                            if shadow_mode
                                && (rec.compute_pso_uses_va_translated_bda || admitted_via_shadow)
                            {
                                let kind = if rec.compute_pso_uses_va_translated_bda {
                                    crate::rt_control::RtPassKind::from_bvh_flag(
                                        rec.compute_pso_uses_bvh_software_traversal,
                                    )
                                    .as_str()
                                } else {
                                    "shadow_psb"
                                };
                                super::super::shadow_arena::record_shadow_rt_dispatch_diag(
                                    rec.compute_pso_shader_digest,
                                    kind,
                                    [max_command_count, 0, 0],
                                    active_sa.map_or(
                                        0,
                                        super::super::shadow_arena::ShadowArenaOwner::live_slab_count,
                                    ),
                                );
                            }
                        }
                        if obj.state.rt_control.diag_validate_enabled() {
                            rec.harvest_traversal_roots_for_validate();
                        }
                        let actual_addr = if i == 0 { base_addr } else { entry_addr };
                        let replay_actual_addr = if arg_is_shadow {
                            arg.host_addr.saturating_add(entry_off)
                        } else {
                            actual_addr
                        };
                        rec.push_replay_op(ReplayOpRef::DispatchIndirect(replay_actual_addr));
                        rec.increment_active_segment_dispatch_count();
                        record_compute_indirect_capture(
                            &obj.state.host,
                            &mut rec,
                            1,
                            byte_stride,
                            arg,
                            None,
                            entry_off,
                        );
                    }
                    Err(GpuError::Unsupported(_)) => {
                        if let Some(slot) = ts_slot {
                            rec.end_rt_dispatch_timestamp(
                                slot,
                                obj.state.rt_timestamps.as_ref(),
                                host,
                                cmd,
                                false,
                                None,
                            );
                        }
                        reject_indirect(action_kind, "unsupported", max_command_count, false);
                        return;
                    }
                    Err(e) => {
                        if let Some(slot) = ts_slot {
                            rec.end_rt_dispatch_timestamp(
                                slot,
                                obj.state.rt_timestamps.as_ref(),
                                host,
                                cmd,
                                false,
                                None,
                            );
                        }
                        reject_indirect(
                            action_kind,
                            classify_host_pipeline_error(&e),
                            max_command_count,
                            false,
                        );
                        rec.record_err_for("ExecuteIndirect", Err(e));
                        return;
                    }
                }
            }
            if let Some(slot) = ts_slot {
                rec.end_rt_dispatch_timestamp(
                    slot,
                    obj.state.rt_timestamps.as_ref(),
                    host,
                    cmd,
                    true,
                    None,
                );
            }
            record_indirect_ok(action_kind, max_command_count, false, false);
        }
        Err(GpuError::Unsupported(_)) => {
            if let Some(slot) = ts_slot {
                rec.end_rt_dispatch_timestamp(
                    slot,
                    obj.state.rt_timestamps.as_ref(),
                    host,
                    cmd,
                    false,
                    None,
                );
            }
            reject_indirect(
                action_kind,
                "unsupported",
                max_command_count,
                has_count_buffer,
            );
        }
        Err(e) => {
            if let Some(slot) = ts_slot {
                rec.end_rt_dispatch_timestamp(
                    slot,
                    obj.state.rt_timestamps.as_ref(),
                    host,
                    cmd,
                    false,
                    None,
                );
            }
            reject_indirect(
                action_kind,
                classify_host_pipeline_error(&e),
                max_command_count,
                has_count_buffer,
            );
            rec.record_err_for("ExecuteIndirect", Err(e));
        }
    }
}
