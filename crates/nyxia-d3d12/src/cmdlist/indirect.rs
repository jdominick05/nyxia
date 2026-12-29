//! `ID3D12GraphicsCommandList::ExecuteIndirect` bridge to Gantry `HostGpu` indirect execution
//! and bounded CPU-side expansion for host-visible multi-argument command signatures.

use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

use gantry_host_api::command::{CommandListKind, DispatchArgs, IndirectArgs};
use gantry_host_api::resource::{BufferUsage, GpuAddress};
use gantry_host_api::{BufferId, CommandListId, GpuError, GpuResult, HostGpu};

use super::recording::BoundGraphicsPso;
use super::recording::SkippedCall;
use crate::command_signature::{
    ID3D12CommandSignature, IndirectArgumentDesc, XBOX_EXT_105_ARGS_BYTES,
    is_live_command_signature,
};
use crate::resource::{ID3D12Resource, ResourceHandle, ResourceInner, is_active_resource};
use crate::trace::{
    ExecuteIndirectActionKind, classify_host_pipeline_error, d3d12_trace_enabled,
    record_execute_indirect_call, record_execute_indirect_recorded,
    record_execute_indirect_rejected, record_inline_va_dispatch_skipped,
    record_inline_va_draw_skipped, record_unavailable_pso_dispatch_skipped,
    record_unavailable_pso_draw_skipped, record_unbounded_psb_bitcast_dispatch_skipped,
    record_unbounded_psb_bitcast_draw_skipped, trace_cmdlist_execute_indirect,
    trace_cmdlist_execute_indirect_recorded, trace_cmdlist_execute_indirect_rejected,
    trace_cmdlist_execute_indirect_xbox_ext, trace_inline_va_dispatch_skipped,
    trace_inline_va_draw_skipped, trace_unavailable_pso_skipped,
    trace_unbounded_psb_bitcast_dispatch_skipped, trace_unbounded_psb_bitcast_draw_skipped,
};
use crate::types::{
    D3D12_INDEX_BUFFER_VIEW, D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_VERTEX_BUFFER_VIEW,
};

use super::draws::{
    cmd_dispatch, cmd_draw_indexed_instanced, cmd_draw_instanced, cmd_ia_set_index_buffer,
    cmd_ia_set_vertex_buffers, upload_temp_buffer,
};
use super::recording::{Recording, ReplayOp};
use super::roots::{
    cmd_set_compute_root_32bit_constant, cmd_set_compute_root_32bit_constants,
    cmd_set_compute_root_constant_buffer_view, cmd_set_compute_root_shader_resource_view,
    cmd_set_compute_root_unordered_access_view, cmd_set_graphics_root_32bit_constant,
    cmd_set_graphics_root_32bit_constants, cmd_set_graphics_root_constant_buffer_view,
    cmd_set_graphics_root_shader_resource_view, cmd_set_graphics_root_unordered_access_view,
};
use super::{ID3D12GraphicsCommandList, is_active_cmdlist};

/// Defensive upper bound on uncounted multi-dispatch `dispatch_indirect` fallback loop entries
/// when `HostGpu::dispatch_indirect_ex` returns [`GpuError::Unsupported`].
const MAX_INDIRECT_DISPATCH_FALLBACK_COMMANDS: u32 = 4096;

/// Defensive upper bound on CPU-expanded multi-argument commands in a single `ExecuteIndirect`.
const MAX_MULTI_ARG_EXPAND_COMMANDS: u32 = 4096;

/// Defensive upper bound (16 MiB) on bytes snapshotted for CPU-expanded multi-argument signatures.
const MAX_MULTI_ARG_SNAPSHOT_BYTES: u64 = 16 * 1024 * 1024;

/// Returns `true` only for the supported 12-byte Xbox-origin extended indirect action (`0x69`),
/// which carries a standard `(ThreadGroupCountX, ThreadGroupCountY, ThreadGroupCountZ)` compute
/// indirect dispatch payload. Every other extended discriminant or byte size fails closed.
#[inline]
const fn is_xbox_ext_compute_dispatch(desc: IndirectArgumentDesc) -> bool {
    matches!(
        desc,
        IndirectArgumentDesc::XboxExtAction { ty, byte_size }
            if ty == D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105
                && byte_size == XBOX_EXT_105_ARGS_BYTES
    )
}

/// Most distinct multi-argument layouts logged by one process.
const MAX_LOGGED_MULTI_ARG_LAYOUTS: usize = 64;

/// The log line of a multi-argument command signature: each argument's kind and the layout indices
/// the signature itself declares. No argument values or addresses.
pub(super) fn multi_arg_line(arguments: &[IndirectArgumentDesc]) -> String {
    use IndirectArgumentDesc as Argument;
    let layout: Vec<String> = arguments
        .iter()
        .map(|argument| match *argument {
            Argument::Draw => "draw".to_owned(),
            Argument::DrawIndexed => "draw_indexed".to_owned(),
            Argument::Dispatch => "dispatch".to_owned(),
            Argument::VertexBufferView { slot } => format!("vertex_buffer_view(slot={slot})"),
            Argument::IndexBufferView => "index_buffer_view".to_owned(),
            Argument::Constant {
                root_parameter_index,
                dest_offset_in_32bit_values,
                num_32bit_values_to_set,
            } => format!(
                "constant(param={root_parameter_index},offset={dest_offset_in_32bit_values},\
                 count={num_32bit_values_to_set})"
            ),
            Argument::ConstantBufferView {
                root_parameter_index,
            } => format!("constant_buffer_view(param={root_parameter_index})"),
            Argument::ShaderResourceView {
                root_parameter_index,
            } => format!("shader_resource_view(param={root_parameter_index})"),
            Argument::UnorderedAccessView {
                root_parameter_index,
            } => format!("unordered_access_view(param={root_parameter_index})"),
            Argument::DispatchRays => "dispatch_rays".to_owned(),
            Argument::DispatchMesh => "dispatch_mesh".to_owned(),
            Argument::IncrementingConstant {
                root_parameter_index,
                dest_offset_in_32bit_values,
            } => format!(
                "incrementing_constant(param={root_parameter_index},\
                 offset={dest_offset_in_32bit_values})"
            ),
            Argument::XboxExtAction { ty, byte_size } => {
                format!("xbox_ext(type={ty},bytes={byte_size})")
            }
        })
        .collect();
    format!(
        "[nyxia-d3d12] execute_indirect_multi_arg args={} layout={}",
        layout.len(),
        layout.join(",")
    )
}

/// The layouts already logged, and whether there is room for more.
#[derive(Default)]
pub(super) struct MultiArgLog {
    full: AtomicBool,
    logged: Mutex<HashSet<Vec<IndirectArgumentDesc>>>,
}

impl MultiArgLog {
    /// The line to log for this signature, once per layout. A signature that was logged, or that
    /// no longer fits, costs neither an allocation nor formatting.
    pub(super) fn claim(&self, arguments: &[IndirectArgumentDesc]) -> Option<String> {
        if self.full.load(Ordering::Relaxed) {
            return None;
        }
        let mut logged = self.logged.lock().unwrap_or_else(|p| p.into_inner());
        if logged.len() >= MAX_LOGGED_MULTI_ARG_LAYOUTS || logged.contains(arguments) {
            return None;
        }
        logged.insert(arguments.to_vec());
        if logged.len() == MAX_LOGGED_MULTI_ARG_LAYOUTS {
            self.full.store(true, Ordering::Relaxed);
        }
        Some(multi_arg_line(arguments))
    }
}

static MULTI_ARG_LOG: LazyLock<MultiArgLog> = LazyLock::new(MultiArgLog::default);

#[inline]
fn classify_action_kind(desc: IndirectArgumentDesc) -> ExecuteIndirectActionKind {
    match desc {
        IndirectArgumentDesc::Draw => ExecuteIndirectActionKind::Draw,
        IndirectArgumentDesc::DrawIndexed => ExecuteIndirectActionKind::DrawIndexed,
        IndirectArgumentDesc::Dispatch => ExecuteIndirectActionKind::Dispatch,
        IndirectArgumentDesc::DispatchMesh => ExecuteIndirectActionKind::DispatchMesh,
        IndirectArgumentDesc::DispatchRays => ExecuteIndirectActionKind::DispatchRays,
        IndirectArgumentDesc::XboxExtAction { .. } => ExecuteIndirectActionKind::XboxExt,
        _ => ExecuteIndirectActionKind::Unknown,
    }
}

#[inline]
fn reject_indirect(
    kind: ExecuteIndirectActionKind,
    reason: &'static str,
    max_command_count: u32,
    has_count_buffer: bool,
) {
    record_execute_indirect_rejected(kind);
    trace_cmdlist_execute_indirect_rejected(kind, reason, max_command_count, has_count_buffer);
}

#[inline]
fn record_indirect_ok(
    kind: ExecuteIndirectActionKind,
    max_command_count: u32,
    has_count_buffer: bool,
    multi_arg: bool,
) {
    record_execute_indirect_recorded(kind);
    trace_cmdlist_execute_indirect_recorded(kind, max_command_count, has_count_buffer, multi_arg);
}

fn read_host_visible_range(
    host: &dyn HostGpu,
    buf_id: BufferId,
    offset: u64,
    len: u64,
) -> GpuResult<Vec<u8>> {
    let len_usize = usize::try_from(len).map_err(|_| GpuError::OutOfRange)?;
    if len_usize == 0 {
        return Ok(Vec::new());
    }
    let mut mapped = host.map_buffer(buf_id, offset, len)?;
    let mut out = vec![0u8; len_usize];
    let res = mapped.read(0, &mut out);
    host.unmap_buffer(mapped);
    res?;
    Ok(out)
}

#[inline]
fn read_u32_le(bytes: &[u8], offset: usize) -> Option<u32> {
    let slice = bytes.get(offset..offset.checked_add(4)?)?;
    Some(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline]
fn read_i32_le(bytes: &[u8], offset: usize) -> Option<i32> {
    read_u32_le(bytes, offset).map(|v| v as i32)
}

#[inline]
fn read_u64_le(bytes: &[u8], offset: usize) -> Option<u64> {
    let slice = bytes.get(offset..offset.checked_add(8)?)?;
    Some(u64::from_le_bytes([
        slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
    ]))
}

#[inline]
fn is_missing_indirect_usage_err(err: &GpuError) -> bool {
    matches!(err, GpuError::InvalidArgument(msg) if msg.contains("lacks INDIRECT usage"))
}

struct ResolvedIndirectBuffer<'a> {
    inner: &'a Arc<ResourceInner>,
    buf_id: BufferId,
    host_offset: u64,
    host_addr: GpuAddress,
    span_bytes: u64,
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
/// [`super::shadow_arena::ShadowArenaOwner`] (`#1066`, `#1091`).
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
    shadow_arena: &super::shadow_arena::ShadowArenaOwner,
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
        super::shadow_arena::RangeClassification::AllGuest => Ok(None),
        super::shadow_arena::RangeClassification::AllShadow
        | super::shadow_arena::RangeClassification::Mixed => {
            let (shadow_bda, _, chunk_buf) = entry
                .resolve_range(buf.host_offset, buf.span_bytes)
                .map_err(|_| GpuError::OutOfRange)?;
            Ok(Some(IndirectShadowPlan {
                buf_id: buf.buf_id,
                host_offset: buf.host_offset,
                span_bytes: buf.span_bytes,
                chunk_buf,
                shadow_bda,
                needs_promote: class == super::shadow_arena::RangeClassification::Mixed,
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
    shadow_arena: &super::shadow_arena::ShadowArenaOwner,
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
            super::shadow_arena::PromoteMode::ReadModifyWrite,
        )?;
        arg_active = shadow_arena.get(plan.buf_id).is_some_and(|e| {
            e.classify_range(
                plan.host_offset,
                plan.host_offset.saturating_add(plan.span_bytes),
            ) == super::shadow_arena::RangeClassification::AllShadow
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
            super::shadow_arena::PromoteMode::ReadModifyWrite,
        )?;
        count_active = shadow_arena.get(plan.buf_id).is_some_and(|e| {
            e.classify_range(
                plan.host_offset,
                plan.host_offset.saturating_add(plan.span_bytes),
            ) == super::shadow_arena::RangeClassification::AllShadow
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
fn execute_single_arg_graphics(
    obj: &ID3D12GraphicsCommandList,
    terminal: IndirectArgumentDesc,
    action_kind: ExecuteIndirectActionKind,
    byte_stride: u32,
    max_command_count: u32,
    arg: &ResolvedIndirectBuffer<'_>,
    count: Option<&ResolvedIndirectBuffer<'_>>,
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
                count_buffer: count.is_some(),
            },
            info,
        );
        if crate::frame_inspect::is_capturing() {
            rec.record_frame_inspect_skip("unavailable_pso_draws", info.ordinal, info.reason);
        }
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
            super::recording::resolve_and_patch_psb_skip_extents(obj, ev_idx, &probes);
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
        match super::draws::prepare_va_table_for_mesh_draw(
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
        if terminal == IndirectArgumentDesc::DispatchMesh {
            crate::trace::record_mesh_draw_skipped();
        }
        reject_indirect(
            action_kind,
            "ensure_pass_open_failed",
            max_command_count,
            has_count_buffer,
        );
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
        super::draws::bind_prepared_va_table_for_mesh_draw(&mut rec, host, cmd, prepared_va)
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
                IndirectArgumentDesc::Draw => ReplayOp::DrawIndirect(replay_args),
                IndirectArgumentDesc::DrawIndexed => ReplayOp::DrawIndexedIndirect(replay_args),
                IndirectArgumentDesc::DispatchMesh => {
                    crate::trace::record_mesh_draw_recorded();
                    ReplayOp::DrawMeshTasksIndirect(replay_args)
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

fn execute_single_arg_dispatch(
    obj: &ID3D12GraphicsCommandList,
    action_kind: ExecuteIndirectActionKind,
    byte_stride: u32,
    max_command_count: u32,
    arg: &ResolvedIndirectBuffer<'_>,
    count: Option<&ResolvedIndirectBuffer<'_>>,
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
    if let Some(info) = rec.unavailable_compute_pso {
        record_unavailable_pso_dispatch_skipped();
        trace_unavailable_pso_skipped("indirect_dispatch", info.ordinal, info.stage, info.reason);
        rec.note_skip(
            &obj.state,
            true,
            SkippedCall::Indirect {
                max_commands: max_command_count,
                byte_stride,
                buffer: arg.buf_id,
                offset: arg.host_offset,
                cpu_visible: arg.inner.memory_class.is_host_visible(),
                count_buffer: count.is_some(),
            },
            info,
        );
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
    let Some(admitted) = super::recording::admit_compute_psb_two_phase(
        obj,
        rec,
        diag_mode,
        max_command_count,
        0,
        0,
        true,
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
    // Reconcile any pending coherent CPU writes (e.g. from Unmap/submit) before promoting this
    // dispatch's destination ranges so the post-promotion VA-table sync does not re-hash and
    // immediately revert a just-promoted page (#1139).
    if let Some(sa) = active_sa {
        let _ = sa.reconcile_coherent_cpu_writes();
    }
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

    super::builder_diag::note_builder_dispatch(
        obj,
        &rec,
        super::builder_diag::DispatchSource::Indirect,
        None,
    );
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
                        super::shadow_arena::record_shadow_rt_dispatch_diag(
                            rec.compute_pso_shader_digest,
                            kind,
                            [max_command_count, 0, 0],
                            active_sa
                                .map_or(0, super::shadow_arena::ShadowArenaOwner::live_slab_count),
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
                rec.push_replay_op(ReplayOp::DispatchIndirect(replay_addr));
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
                    super::shadow_arena::record_shadow_rt_dispatch_diag(
                        rec.compute_pso_shader_digest,
                        kind,
                        [max_command_count, 0, 0],
                        active_sa.map_or(0, super::shadow_arena::ShadowArenaOwner::live_slab_count),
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
            rec.push_replay_op(ReplayOp::DispatchIndirectEx(replay_args));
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
                                super::shadow_arena::record_shadow_rt_dispatch_diag(
                                    rec.compute_pso_shader_digest,
                                    kind,
                                    [max_command_count, 0, 0],
                                    active_sa.map_or(
                                        0,
                                        super::shadow_arena::ShadowArenaOwner::live_slab_count,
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
                        rec.push_replay_op(ReplayOp::DispatchIndirect(replay_actual_addr));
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

/// CPU-side expansion for multi-argument (state-changing) command signatures when no count buffer
/// is present and the argument buffer has host-visible CPU-readable backing.
#[allow(clippy::too_many_arguments)]
fn execute_multi_arg_cpu_expanded(
    this: *mut c_void,
    obj: &ID3D12GraphicsCommandList,
    arguments: &[IndirectArgumentDesc],
    terminal: IndirectArgumentDesc,
    action_kind: ExecuteIndirectActionKind,
    byte_stride: u32,
    max_command_count: u32,
    arg_inner: &Arc<ResourceInner>,
    arg_buf_id: BufferId,
    arg_host_off: u64,
    required_span: u64,
) {
    let is_compute = matches!(terminal, IndirectArgumentDesc::Dispatch)
        || is_xbox_ext_compute_dispatch(terminal);
    if !matches!(
        terminal,
        IndirectArgumentDesc::Draw
            | IndirectArgumentDesc::DrawIndexed
            | IndirectArgumentDesc::Dispatch
            | IndirectArgumentDesc::DispatchMesh
    ) && !is_xbox_ext_compute_dispatch(terminal)
    {
        reject_indirect(
            action_kind,
            "unsupported_terminal",
            max_command_count,
            false,
        );
        return;
    }

    if !arg_inner.memory_class.is_host_visible() {
        reject_indirect(
            action_kind,
            "multi_arg_gpu_only_buffer",
            max_command_count,
            false,
        );
        return;
    }

    if max_command_count > MAX_MULTI_ARG_EXPAND_COMMANDS
        || required_span > MAX_MULTI_ARG_SNAPSHOT_BYTES
    {
        reject_indirect(action_kind, "multi_arg_too_large", max_command_count, false);
        return;
    }

    // When a multi-arg signature updates root descriptors per command, guarded-mutating PSB
    // pipelines defer the unclamped-UMA check to each expanded command (after its indirect root
    // descriptors are bound via `cmd_set_*_root_*_view`). Unguarded PSB bitcasts and signatures
    // that do not alter root descriptors still fail closed upfront before mutating any state.
    let sig_updates_root_descriptors = arguments.iter().any(|arg| {
        matches!(
            arg,
            IndirectArgumentDesc::ConstantBufferView { .. }
                | IndirectArgumentDesc::ShaderResourceView { .. }
                | IndirectArgumentDesc::UnorderedAccessView { .. }
        )
    });

    // Validate open command list and bound pipeline before mutating any VB/IB/root state.
    let had_err_before = {
        let mut rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if rec.closed {
            reject_indirect(action_kind, "closed_cmdlist", max_command_count, false);
            return;
        }
        if is_compute {
            if let Some(info) = rec.unavailable_compute_pso {
                record_unavailable_pso_dispatch_skipped();
                trace_unavailable_pso_skipped(
                    "indirect_dispatch",
                    info.ordinal,
                    info.stage,
                    info.reason,
                );
                rec.note_skip(
                    &obj.state,
                    true,
                    SkippedCall::Indirect {
                        max_commands: max_command_count,
                        byte_stride,
                        buffer: arg_buf_id,
                        offset: arg_host_off,
                        cpu_visible: true,
                        count_buffer: false,
                    },
                    info,
                );
                if crate::frame_inspect::is_capturing() {
                    rec.record_frame_inspect_skip(
                        "unavailable_pso_dispatches",
                        info.ordinal,
                        info.reason,
                    );
                }
                return;
            }
            if rec.compute_pso.is_none() {
                reject_indirect(action_kind, "no_compute_pipeline", max_command_count, false);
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
            if rec.compute_pso_uses_unguarded_psb_bitcast || !sig_updates_root_descriptors {
                let diag_mode = obj.state.rt_control.diag_psb_uma_mode();
                let early_skip = if diag_mode == crate::rt_control::DiagPsbUmaMode::ShadowArena {
                    match super::recording::diag_compute_psb_shadow_decision_with_shifted(
                        rec.is_xbox,
                        rec.compute_pso_uses_unguarded_psb_bitcast,
                        rec.compute_pso_uses_guarded_mutating_psb_bitcast,
                        rec.compute_pso_mutating_root_param_mask,
                        rec.compute_pso_mutating_unknown_root,
                        rec.compute_pso_mutating_va_translated,
                        &rec.compute_pso_mutating_root_const_va_pairs,
                        &rec.compute_pso_mutating_root_const_shifted_vas,
                        None,
                        obj.state.rt_control.diag_shadow_loop3_enabled(),
                        obj.state.rt_control.diag_shadow_ordinary_uav_enabled(),
                        &rec.compute_root,
                        obj.state.shadow_arena().map(Arc::as_ref),
                    ) {
                        super::recording::DiagComputePsbDecision::Skip(reason) => {
                            if matches!(
                                reason,
                                "guarded_mutating_psb_unclamped_uma" | "shadow_chunk_crossing"
                            ) {
                                crate::trace::record_diag_psb_uma_rejected_unknown();
                            }
                            Some(reason)
                        }
                        // Defer `NeedsShadows` / `AdmitShadow` / `Admit` to the expanded
                        // `cmd_dispatch` calls so zero-count indirects never allocate shadows.
                        super::recording::DiagComputePsbDecision::NeedsShadows(_)
                        | super::recording::DiagComputePsbDecision::AdmitShadow { .. }
                        | super::recording::DiagComputePsbDecision::Admit { .. } => None,
                    }
                } else {
                    rec.eval_compute_psb_bitcast_skip_reason(diag_mode)
                };
                if let Some(reason) = early_skip {
                    record_unbounded_psb_bitcast_dispatch_skipped();
                    trace_unbounded_psb_bitcast_dispatch_skipped(
                        max_command_count,
                        0,
                        0,
                        u8::try_from(rec.compute_root.descriptors.len()).unwrap_or(u8::MAX),
                        u8::try_from(rec.compute_root.constants.len()).unwrap_or(u8::MAX),
                    );
                    let pending_extents = if crate::frame_inspect::is_capturing() {
                        let ord = rec.compute_pso.as_ref().and_then(|p| {
                            crate::frame_inspect::lookup_compute_pso_ordinal(
                                &obj.state.host,
                                p.id(),
                            )
                        });
                        rec.record_frame_inspect_skip(
                            "unbounded_psb_bitcast_dispatches",
                            ord,
                            reason,
                        )
                    } else {
                        None
                    };
                    drop(rec);
                    if let Some((ev_idx, probes)) = pending_extents {
                        super::recording::resolve_and_patch_psb_skip_extents(obj, ev_idx, &probes);
                    }
                    return;
                }
            }
        } else {
            if let Some(info) = rec.unavailable_graphics_pso {
                record_unavailable_pso_draw_skipped();
                if terminal == IndirectArgumentDesc::DispatchMesh {
                    crate::trace::record_mesh_draw_skipped();
                }
                trace_unavailable_pso_skipped(
                    "indirect_draw",
                    info.ordinal,
                    info.stage,
                    info.reason,
                );
                rec.note_skip(
                    &obj.state,
                    false,
                    SkippedCall::Indirect {
                        max_commands: max_command_count,
                        byte_stride,
                        buffer: arg_buf_id,
                        offset: arg_host_off,
                        cpu_visible: true,
                        count_buffer: false,
                    },
                    info,
                );
                if crate::frame_inspect::is_capturing() {
                    rec.record_frame_inspect_skip(
                        "unavailable_pso_draws",
                        info.ordinal,
                        info.reason,
                    );
                }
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
                    false,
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
            if (rec.graphics_pso_uses_unguarded_psb_bitcast || !sig_updates_root_descriptors)
                && let Some(reason) = rec
                    .eval_graphics_psb_bitcast_skip_reason(obj.state.rt_control.diag_psb_uma_mode())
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
                    super::recording::resolve_and_patch_psb_skip_extents(obj, ev_idx, &probes);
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
                        false,
                    );
                    return;
                }
            } else if rec
                .graphics_pso
                .as_ref()
                .is_some_and(BoundGraphicsPso::is_mesh)
            {
                reject_indirect(action_kind, "mesh_pipeline_bound", max_command_count, false);
                return;
            }
        }
        rec.last_error.is_some()
    };

    let snapshot =
        match read_host_visible_range(&*obj.state.host, arg_buf_id, arg_host_off, required_span) {
            Ok(bytes) => bytes,
            Err(_) => {
                reject_indirect(
                    action_kind,
                    "multi_arg_snapshot_failed",
                    max_command_count,
                    false,
                );
                return;
            }
        };

    let capture_multi_arg_kind = if crate::frame_inspect::should_record_indirect_capture() {
        match terminal {
            IndirectArgumentDesc::Draw => Some(crate::frame_inspect::IndirectDrawKind::Draw),
            IndirectArgumentDesc::DrawIndexed => {
                Some(crate::frame_inspect::IndirectDrawKind::DrawIndexed)
            }
            IndirectArgumentDesc::DispatchMesh => {
                Some(crate::frame_inspect::IndirectDrawKind::DispatchMesh)
            }
            IndirectArgumentDesc::Dispatch
            | IndirectArgumentDesc::XboxExtAction {
                ty: D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105,
                byte_size: XBOX_EXT_105_ARGS_BYTES,
            } => Some(crate::frame_inspect::IndirectDrawKind::Dispatch),
            _ => None,
        }
    } else {
        None
    };
    let mut captured_tuples: Vec<Vec<u32>> = Vec::new();
    let mut captured_truncated = false;
    let mut captured_truncation_reason: Option<&'static str> = None;
    let mut first_dispatch_op_index: Option<u32> = None;

    let stride = byte_stride as usize;
    for cmd_idx in 0..max_command_count {
        let Some(entry_base) = (cmd_idx as usize).checked_mul(stride) else {
            reject_indirect(
                action_kind,
                "argument_span_overflow",
                max_command_count,
                false,
            );
            return;
        };
        let mut cursor = entry_base;
        for &arg_desc in arguments {
            match arg_desc {
                IndirectArgumentDesc::VertexBufferView { slot } => {
                    let (Some(loc), Some(size), Some(vb_stride)) = (
                        read_u64_le(&snapshot, cursor),
                        read_u32_le(&snapshot, cursor + 8),
                        read_u32_le(&snapshot, cursor + 12),
                    ) else {
                        reject_indirect(
                            action_kind,
                            "argument_buffer_oob",
                            max_command_count,
                            false,
                        );
                        return;
                    };
                    let view = D3D12_VERTEX_BUFFER_VIEW {
                        buffer_location: loc,
                        size_in_bytes: size,
                        stride_in_bytes: vb_stride,
                    };
                    // SAFETY: `this` is a live `ID3D12GraphicsCommandList` and `view` is a valid
                    // stack-allocated `D3D12_VERTEX_BUFFER_VIEW`.
                    unsafe { cmd_ia_set_vertex_buffers(this, slot, 1, &view) };
                    cursor += 16;
                }
                IndirectArgumentDesc::IndexBufferView => {
                    let (Some(loc), Some(size), Some(format)) = (
                        read_u64_le(&snapshot, cursor),
                        read_u32_le(&snapshot, cursor + 8),
                        read_u32_le(&snapshot, cursor + 12),
                    ) else {
                        reject_indirect(
                            action_kind,
                            "argument_buffer_oob",
                            max_command_count,
                            false,
                        );
                        return;
                    };
                    let view = D3D12_INDEX_BUFFER_VIEW {
                        buffer_location: loc,
                        size_in_bytes: size,
                        format,
                    };
                    // SAFETY: `this` is a live `ID3D12GraphicsCommandList` and `view` is a valid
                    // stack-allocated `D3D12_INDEX_BUFFER_VIEW`.
                    unsafe { cmd_ia_set_index_buffer(this, &view) };
                    cursor += 16;
                }
                IndirectArgumentDesc::Constant {
                    root_parameter_index,
                    dest_offset_in_32bit_values,
                    num_32bit_values_to_set,
                } => {
                    let count = num_32bit_values_to_set as usize;
                    let mut words = Vec::with_capacity(count);
                    for i in 0..count {
                        let Some(word) = read_u32_le(&snapshot, cursor + i * 4) else {
                            reject_indirect(
                                action_kind,
                                "argument_buffer_oob",
                                max_command_count,
                                false,
                            );
                            return;
                        };
                        words.push(word);
                    }
                    // SAFETY: `this` is a live `ID3D12GraphicsCommandList` and `words` contains
                    // `num_32bit_values_to_set` initialized 4-byte-aligned `u32` words.
                    unsafe {
                        if is_compute {
                            cmd_set_compute_root_32bit_constants(
                                this,
                                root_parameter_index,
                                num_32bit_values_to_set,
                                words.as_ptr().cast(),
                                dest_offset_in_32bit_values,
                            );
                        } else {
                            cmd_set_graphics_root_32bit_constants(
                                this,
                                root_parameter_index,
                                num_32bit_values_to_set,
                                words.as_ptr().cast(),
                                dest_offset_in_32bit_values,
                            );
                        }
                    }
                    cursor += count * 4;
                }
                IndirectArgumentDesc::IncrementingConstant {
                    root_parameter_index,
                    dest_offset_in_32bit_values,
                } => {
                    // SAFETY: `this` is a live `ID3D12GraphicsCommandList`.
                    unsafe {
                        if is_compute {
                            cmd_set_compute_root_32bit_constant(
                                this,
                                root_parameter_index,
                                cmd_idx,
                                dest_offset_in_32bit_values,
                            );
                        } else {
                            cmd_set_graphics_root_32bit_constant(
                                this,
                                root_parameter_index,
                                cmd_idx,
                                dest_offset_in_32bit_values,
                            );
                        }
                    }
                }
                IndirectArgumentDesc::ConstantBufferView {
                    root_parameter_index,
                } => {
                    let Some(gpu_va) = read_u64_le(&snapshot, cursor) else {
                        reject_indirect(
                            action_kind,
                            "argument_buffer_oob",
                            max_command_count,
                            false,
                        );
                        return;
                    };
                    // SAFETY: `this` is a live `ID3D12GraphicsCommandList`.
                    unsafe {
                        if is_compute {
                            cmd_set_compute_root_constant_buffer_view(
                                this,
                                root_parameter_index,
                                gpu_va,
                            );
                        } else {
                            cmd_set_graphics_root_constant_buffer_view(
                                this,
                                root_parameter_index,
                                gpu_va,
                            );
                        }
                    }
                    cursor += 8;
                }
                IndirectArgumentDesc::ShaderResourceView {
                    root_parameter_index,
                } => {
                    let Some(gpu_va) = read_u64_le(&snapshot, cursor) else {
                        reject_indirect(
                            action_kind,
                            "argument_buffer_oob",
                            max_command_count,
                            false,
                        );
                        return;
                    };
                    // SAFETY: `this` is a live `ID3D12GraphicsCommandList`.
                    unsafe {
                        if is_compute {
                            cmd_set_compute_root_shader_resource_view(
                                this,
                                root_parameter_index,
                                gpu_va,
                            );
                        } else {
                            cmd_set_graphics_root_shader_resource_view(
                                this,
                                root_parameter_index,
                                gpu_va,
                            );
                        }
                    }
                    cursor += 8;
                }
                IndirectArgumentDesc::UnorderedAccessView {
                    root_parameter_index,
                } => {
                    let Some(gpu_va) = read_u64_le(&snapshot, cursor) else {
                        reject_indirect(
                            action_kind,
                            "argument_buffer_oob",
                            max_command_count,
                            false,
                        );
                        return;
                    };
                    // SAFETY: `this` is a live `ID3D12GraphicsCommandList`.
                    unsafe {
                        if is_compute {
                            cmd_set_compute_root_unordered_access_view(
                                this,
                                root_parameter_index,
                                gpu_va,
                            );
                        } else {
                            cmd_set_graphics_root_unordered_access_view(
                                this,
                                root_parameter_index,
                                gpu_va,
                            );
                        }
                    }
                    cursor += 8;
                }
                IndirectArgumentDesc::Draw => {
                    let (Some(v_count), Some(i_count), Some(start_v), Some(start_i)) = (
                        read_u32_le(&snapshot, cursor),
                        read_u32_le(&snapshot, cursor + 4),
                        read_u32_le(&snapshot, cursor + 8),
                        read_u32_le(&snapshot, cursor + 12),
                    ) else {
                        reject_indirect(
                            action_kind,
                            "argument_buffer_oob",
                            max_command_count,
                            false,
                        );
                        return;
                    };
                    // SAFETY: `this` is a live `ID3D12GraphicsCommandList`.
                    unsafe { cmd_draw_instanced(this, v_count, i_count, start_v, start_i) };
                    if capture_multi_arg_kind.is_some() {
                        if captured_tuples.len()
                            < crate::frame_inspect::MAX_INDIRECT_TUPLES_PER_CAPTURE as usize
                        {
                            captured_tuples.push(vec![v_count, i_count, start_v, start_i]);
                        } else {
                            captured_truncated = true;
                            captured_truncation_reason.get_or_insert("tuple_cap_exceeded");
                        }
                    }
                    cursor += 16;
                }
                IndirectArgumentDesc::DrawIndexed => {
                    let (
                        Some(idx_count),
                        Some(inst_count),
                        Some(start_idx),
                        Some(base_vtx),
                        Some(start_inst),
                    ) = (
                        read_u32_le(&snapshot, cursor),
                        read_u32_le(&snapshot, cursor + 4),
                        read_u32_le(&snapshot, cursor + 8),
                        read_i32_le(&snapshot, cursor + 12),
                        read_u32_le(&snapshot, cursor + 16),
                    )
                    else {
                        reject_indirect(
                            action_kind,
                            "argument_buffer_oob",
                            max_command_count,
                            false,
                        );
                        return;
                    };
                    // SAFETY: `this` is a live `ID3D12GraphicsCommandList`.
                    unsafe {
                        cmd_draw_indexed_instanced(
                            this, idx_count, inst_count, start_idx, base_vtx, start_inst,
                        );
                    }
                    if capture_multi_arg_kind.is_some() {
                        if captured_tuples.len()
                            < crate::frame_inspect::MAX_INDIRECT_TUPLES_PER_CAPTURE as usize
                        {
                            captured_tuples.push(vec![
                                idx_count,
                                inst_count,
                                start_idx,
                                base_vtx as u32,
                                start_inst,
                            ]);
                        } else {
                            captured_truncated = true;
                            captured_truncation_reason.get_or_insert("tuple_cap_exceeded");
                        }
                    }
                    cursor += 20;
                }
                IndirectArgumentDesc::Dispatch
                | IndirectArgumentDesc::XboxExtAction {
                    ty: D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105,
                    byte_size: XBOX_EXT_105_ARGS_BYTES,
                } => {
                    let (Some(x), Some(y), Some(z)) = (
                        read_u32_le(&snapshot, cursor),
                        read_u32_le(&snapshot, cursor + 4),
                        read_u32_le(&snapshot, cursor + 8),
                    ) else {
                        reject_indirect(
                            action_kind,
                            "argument_buffer_oob",
                            max_command_count,
                            false,
                        );
                        return;
                    };
                    // Record the tuple before the zero-dimension guard so zero-group dispatches
                    // remain visible in `indirect_args`.
                    if capture_multi_arg_kind.is_some() {
                        if captured_tuples.len()
                            < crate::frame_inspect::MAX_INDIRECT_TUPLES_PER_CAPTURE as usize
                        {
                            captured_tuples.push(vec![x, y, z]);
                        } else {
                            captured_truncated = true;
                            captured_truncation_reason.get_or_insert("tuple_cap_exceeded");
                        }
                    }
                    if x > 0 && y > 0 && z > 0 {
                        let before_ops = if capture_multi_arg_kind.is_some()
                            && first_dispatch_op_index.is_none()
                        {
                            Some(
                                obj.state
                                    .recording
                                    .lock()
                                    .unwrap_or_else(|p| p.into_inner())
                                    .replay_op_len(),
                            )
                        } else {
                            None
                        };
                        let _from_cpu = super::builder_diag::ExpandingOnCpu::new();
                        // SAFETY: `this` is a live `ID3D12GraphicsCommandList`.
                        unsafe { cmd_dispatch(this, x, y, z) };
                        if let Some(before_len) = before_ops {
                            let rec = obj
                                .state
                                .recording
                                .lock()
                                .unwrap_or_else(|p| p.into_inner());
                            if rec.replay_op_len() > before_len && rec.last_replay_op_is_dispatch()
                            {
                                first_dispatch_op_index = rec.last_replay_op_index();
                            }
                        }
                    }
                    cursor += 12;
                }
                IndirectArgumentDesc::DispatchMesh => {
                    let (Some(x), Some(y), Some(z)) = (
                        read_u32_le(&snapshot, cursor),
                        read_u32_le(&snapshot, cursor + 4),
                        read_u32_le(&snapshot, cursor + 8),
                    ) else {
                        crate::trace::record_mesh_draw_skipped();
                        reject_indirect(
                            action_kind,
                            "argument_buffer_oob",
                            max_command_count,
                            false,
                        );
                        return;
                    };
                    let host = &*obj.state.host;
                    let mut rec = obj
                        .state
                        .recording
                        .lock()
                        .unwrap_or_else(|p| p.into_inner());
                    if let Some(reason) = rec.eval_graphics_psb_bitcast_skip_reason(
                        obj.state.rt_control.diag_psb_uma_mode(),
                    ) {
                        crate::trace::record_mesh_draw_skipped();
                        record_unbounded_psb_bitcast_draw_skipped();
                        trace_unbounded_psb_bitcast_draw_skipped(
                            "indirect_dispatch_mesh",
                            1,
                            0,
                            u8::try_from(rec.graphics_root.descriptors.len()).unwrap_or(u8::MAX),
                            u8::try_from(rec.graphics_root.constants.len()).unwrap_or(u8::MAX),
                        );
                        let pending_extents = if crate::frame_inspect::is_capturing() {
                            let ord = rec.bound_graphics_variant.and_then(|id| {
                                crate::frame_inspect::lookup_graphics_pso_ordinal(
                                    &obj.state.host,
                                    id,
                                )
                            });
                            rec.record_frame_inspect_skip(
                                "unbounded_psb_bitcast_draws",
                                ord,
                                reason,
                            )
                        } else {
                            None
                        };
                        drop(rec);
                        if let Some((ev_idx, probes)) = pending_extents {
                            super::recording::resolve_and_patch_psb_skip_extents(
                                obj, ev_idx, &probes,
                            );
                        }
                        cursor += 12;
                        continue;
                    }
                    let shadow_mode = obj.state.rt_control.diag_psb_uma_mode()
                        == crate::rt_control::DiagPsbUmaMode::ShadowArena;
                    let active_shadow = obj.state.shadow_arena().map(Arc::as_ref);
                    if let Err(reason) =
                        rec.prepare_graphics_shadow_state(host, active_shadow, shadow_mode)
                    {
                        crate::trace::record_mesh_draw_skipped();
                        reject_indirect(action_kind, reason, max_command_count, false);
                        return;
                    }
                    let va_shadow_safe = shadow_mode && rec.graphics_pso_mutating_va_translated;
                    let prepared_va = match super::draws::prepare_va_table_for_mesh_draw(
                        &mut rec,
                        obj.state.va_table.as_ref(),
                        &obj.state.buffer_addrs,
                        host,
                        va_shadow_safe,
                    ) {
                        Ok(prepared) => prepared,
                        Err(reason) => {
                            crate::trace::record_mesh_draw_skipped();
                            reject_indirect(action_kind, reason, max_command_count, false);
                            return;
                        }
                    };
                    let Some(cmd) = rec.ensure_pass_open(host) else {
                        crate::trace::record_mesh_draw_skipped();
                        reject_indirect(
                            action_kind,
                            "ensure_pass_open_failed",
                            max_command_count,
                            false,
                        );
                        return;
                    };
                    if let Err(reason) = rec.flush_graphics_root_with_shadow(
                        &obj.state.host,
                        cmd,
                        active_shadow,
                        shadow_mode,
                    ) {
                        crate::trace::record_mesh_draw_skipped();
                        reject_indirect(action_kind, reason, max_command_count, false);
                        return;
                    }
                    if let Err(reason) = super::draws::bind_prepared_va_table_for_mesh_draw(
                        &mut rec,
                        host,
                        cmd,
                        prepared_va,
                    ) {
                        crate::trace::record_mesh_draw_skipped();
                        reject_indirect(action_kind, reason, max_command_count, false);
                        return;
                    }
                    let args = DispatchArgs::new(x, y, z);
                    match host.draw_mesh_tasks(cmd, args) {
                        Ok(()) => {
                            crate::trace::record_mesh_draw_recorded();
                            rec.push_replay_op(ReplayOp::DrawMeshTasks(args));
                            if capture_multi_arg_kind.is_some() {
                                if captured_tuples.len()
                                    < crate::frame_inspect::MAX_INDIRECT_TUPLES_PER_CAPTURE as usize
                                {
                                    captured_tuples.push(vec![x, y, z]);
                                } else {
                                    captured_truncated = true;
                                    captured_truncation_reason.get_or_insert("tuple_cap_exceeded");
                                }
                            }
                        }
                        Err(GpuError::Unsupported(_)) => {
                            crate::trace::record_mesh_draw_skipped();
                            reject_indirect(action_kind, "unsupported", max_command_count, false);
                            return;
                        }
                        Err(e) => {
                            crate::trace::record_mesh_draw_skipped();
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
                    cursor += 12;
                }
                IndirectArgumentDesc::DispatchRays | IndirectArgumentDesc::XboxExtAction { .. } => {
                    reject_indirect(
                        action_kind,
                        "unsupported_terminal",
                        max_command_count,
                        false,
                    );
                    return;
                }
            }
        }
    }

    let failed = !had_err_before
        && obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .last_error
            .is_some();
    if failed {
        reject_indirect(action_kind, "host_error", max_command_count, false);
    } else {
        if let Some(kind) = capture_multi_arg_kind
            && !captured_tuples.is_empty()
        {
            let arg_address = obj
                .state
                .host
                .buffer_address(arg_buf_id)
                .ok()
                .and_then(|base| base.checked_add(arg_host_off))
                .unwrap_or(0);
            let mut rec = obj
                .state
                .recording
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            let pso_ordinal = if is_compute {
                rec.compute_pso.as_ref().and_then(|p| {
                    crate::frame_inspect::lookup_compute_pso_ordinal(&obj.state.host, p.id())
                })
            } else {
                rec.bound_graphics_variant.and_then(|id| {
                    crate::frame_inspect::lookup_graphics_pso_ordinal(&obj.state.host, id)
                })
            };
            let local_pass_index = rec.current_local_pass_index();
            let replay_op_index = if is_compute {
                first_dispatch_op_index
            } else {
                rec.last_replay_op_index()
            };
            rec.record_frame_inspect_indirect_capture(crate::frame_inspect::LocalIndirectCapture {
                kind,
                pso_ordinal,
                local_pass_index,
                replay_op_index,
                max_command_count,
                stride: byte_stride,
                source: crate::frame_inspect::IndirectCaptureSource::CpuSnapshot {
                    arg_address,
                    arg_host_offset: arg_host_off,
                    tuples: captured_tuples,
                    truncated: captured_truncated,
                    truncation_reason: captured_truncation_reason,
                },
            });
        }
        record_indirect_ok(action_kind, max_command_count, false, true);
    }
}

nyxia_guest_fn! {
/// `ID3D12GraphicsCommandList::ExecuteIndirect` (public slot 59, Xbox slot 61).
pub(super) unsafe extern "win64" fn cmd_execute_indirect(
    this: *mut c_void,
    command_signature: *mut c_void,
    max_command_count: u32,
    argument_buffer: *mut c_void,
    argument_buffer_offset: u64,
    count_buffer: *mut c_void,
    count_buffer_offset: u64,
) {
    let _cost = crate::frame_cost::scope(crate::frame_cost::Category::Record);
    let has_count_buffer = !count_buffer.is_null();
    record_execute_indirect_call();
    trace_cmdlist_execute_indirect(max_command_count, has_count_buffer);

    // 1. Validate live command list pointer before any dereference.
    if !is_active_cmdlist(this) {
        reject_indirect(
            ExecuteIndirectActionKind::Unknown,
            "invalid_cmdlist",
            max_command_count,
            has_count_buffer,
        );
        return;
    }
    // SAFETY: `is_active_cmdlist(this)` confirmed a live registered command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        reject_indirect(
            ExecuteIndirectActionKind::Unknown,
            "invalid_cmdlist",
            max_command_count,
            has_count_buffer,
        );
        return;
    };

    // 2. Validate live `ID3D12CommandSignature` pointer before any dereference.
    if !is_live_command_signature(command_signature) {
        reject_indirect(
            ExecuteIndirectActionKind::Unknown,
            "invalid_command_signature",
            max_command_count,
            has_count_buffer,
        );
        return;
    }
    // SAFETY: `is_live_command_signature` confirmed a live registered `ID3D12CommandSignature`.
    let Some(sig_obj) = (unsafe { ID3D12CommandSignature::from_raw(command_signature) }) else {
        reject_indirect(
            ExecuteIndirectActionKind::Unknown,
            "invalid_command_signature",
            max_command_count,
            has_count_buffer,
        );
        return;
    };

    let sig = &sig_obj.state;
    let Some(&terminal) = sig.arguments.last() else {
        reject_indirect(
            ExecuteIndirectActionKind::Unknown,
            "empty_command_signature",
            max_command_count,
            has_count_buffer,
        );
        return;
    };
    if !terminal.is_action() {
        reject_indirect(
            ExecuteIndirectActionKind::Unknown,
            "missing_terminal_action",
            max_command_count,
            has_count_buffer,
        );
        return;
    }
    let action_kind = classify_action_kind(terminal);
    if sig.arguments.len() > 1
        && let Some(line) = MULTI_ARG_LOG.claim(&sig.arguments)
    {
        eprintln!("{line}");
    }

    // Re-verify minimum required stride defensively using checked arithmetic.
    let mut min_required_stride = 0u32;
    for (idx, &arg) in sig.arguments.iter().enumerate() {
        let is_last = idx + 1 == sig.arguments.len();
        if !is_last && arg.is_action() {
            reject_indirect(
                action_kind,
                "non_terminal_action",
                max_command_count,
                has_count_buffer,
            );
            return;
        }
        let Some(sz) = arg.byte_size() else {
            reject_indirect(
                action_kind,
                "invalid_stride",
                max_command_count,
                has_count_buffer,
            );
            return;
        };
        let Some(next) = min_required_stride.checked_add(sz) else {
            reject_indirect(
                action_kind,
                "invalid_stride",
                max_command_count,
                has_count_buffer,
            );
            return;
        };
        min_required_stride = next;
    }
    if sig.byte_stride == 0 || min_required_stride == 0 || sig.byte_stride < min_required_stride {
        reject_indirect(
            action_kind,
            "invalid_stride",
            max_command_count,
            has_count_buffer,
        );
        return;
    }

    // 3. Validate live `argument_buffer` before any dereference.
    if !is_active_resource(argument_buffer) {
        reject_indirect(
            action_kind,
            "invalid_argument_buffer",
            max_command_count,
            has_count_buffer,
        );
        return;
    }
    // SAFETY: `is_active_resource` confirmed a live registered `ID3D12Resource`.
    let Some(arg_res) = (unsafe { ID3D12Resource::from_raw(argument_buffer) }) else {
        reject_indirect(
            action_kind,
            "invalid_argument_buffer",
            max_command_count,
            has_count_buffer,
        );
        return;
    };
    let arg_inner = &arg_res.state.inner;
    if arg_inner.desc.dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
        reject_indirect(
            action_kind,
            "argument_buffer_not_buffer",
            max_command_count,
            has_count_buffer,
        );
        return;
    }
    let ResourceHandle::Buffer(arg_buf_id) = arg_inner.handle else {
        reject_indirect(
            action_kind,
            "argument_buffer_not_buffer",
            max_command_count,
            has_count_buffer,
        );
        return;
    };
    let arg_buffer_size = arg_inner.desc.width;

    // 4. Validate optional live `count_buffer` before any dereference.
    let count_info = if has_count_buffer {
        if !is_active_resource(count_buffer) {
            reject_indirect(
                action_kind,
                "invalid_count_buffer",
                max_command_count,
                true,
            );
            return;
        }
        // SAFETY: `is_active_resource` confirmed a live registered `ID3D12Resource`.
        let Some(cnt_res) = (unsafe { ID3D12Resource::from_raw(count_buffer) }) else {
            reject_indirect(
                action_kind,
                "invalid_count_buffer",
                max_command_count,
                true,
            );
            return;
        };
        let cnt_inner = &cnt_res.state.inner;
        if cnt_inner.desc.dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
            reject_indirect(
                action_kind,
                "count_buffer_not_buffer",
                max_command_count,
                true,
            );
            return;
        }
        let ResourceHandle::Buffer(cnt_buf_id) = cnt_inner.handle else {
            reject_indirect(
                action_kind,
                "count_buffer_not_buffer",
                max_command_count,
                true,
            );
            return;
        };
        if !count_buffer_offset.is_multiple_of(4) {
            reject_indirect(
                action_kind,
                "unaligned_count_offset",
                max_command_count,
                true,
            );
            return;
        }
        let Some(cnt_end) = count_buffer_offset.checked_add(4) else {
            reject_indirect(
                action_kind,
                "count_span_overflow",
                max_command_count,
                true,
            );
            return;
        };
        if cnt_end > cnt_inner.desc.width {
            reject_indirect(action_kind, "count_buffer_oob", max_command_count, true);
            return;
        }
        Some((cnt_inner, cnt_buf_id))
    } else {
        None
    };

    // 5. Reject recording onto a closed command list (even when `max_command_count == 0`).
    {
        let rec = obj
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
    }

    // 6. Clean no-op after validation when `max_command_count == 0`.
    if max_command_count == 0 {
        if argument_buffer_offset > arg_buffer_size {
            reject_indirect(
                action_kind,
                "argument_buffer_oob",
                max_command_count,
                has_count_buffer,
            );
        }
        return;
    }

    // 7. Full argument span check with checked arithmetic:
    // `argument_buffer_offset + byte_stride * (max_command_count - 1) + min_required_stride <= arg_buffer_size`.
    let Some(required_span) = u64::from(sig.byte_stride)
        .checked_mul(u64::from(max_command_count - 1))
        .and_then(|s| s.checked_add(u64::from(min_required_stride)))
    else {
        reject_indirect(
            action_kind,
            "argument_span_overflow",
            max_command_count,
            has_count_buffer,
        );
        return;
    };
    let Some(arg_end) = argument_buffer_offset.checked_add(required_span) else {
        reject_indirect(
            action_kind,
            "argument_span_overflow",
            max_command_count,
            has_count_buffer,
        );
        return;
    };
    if arg_end > arg_buffer_size {
        reject_indirect(
            action_kind,
            "argument_buffer_oob",
            max_command_count,
            has_count_buffer,
        );
        return;
    }

    // 8. Unsupported terminal actions fail closed with bounded telemetry before any GPU/state touch.
    match terminal {
        IndirectArgumentDesc::XboxExtAction { ty, .. }
            if !is_xbox_ext_compute_dispatch(terminal) =>
        {
            record_execute_indirect_rejected(ExecuteIndirectActionKind::XboxExt);
            trace_cmdlist_execute_indirect_xbox_ext(ty, max_command_count, has_count_buffer);
            return;
        }
        IndirectArgumentDesc::DispatchRays => {
            reject_indirect(
                ExecuteIndirectActionKind::DispatchRays,
                "unsupported_dispatch_rays",
                max_command_count,
                has_count_buffer,
            );
            return;
        }
        _ => {}
    }

    // 9. Flush pending CPU shadow / `GuestVaSync` writes on argument & count buffers before recording.
    if let Err(e) = arg_inner.flush_upload_if_mapped() {
        reject_indirect(
            action_kind,
            classify_host_pipeline_error(&e),
            max_command_count,
            has_count_buffer,
        );
        obj.state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .record_err_for("ExecuteIndirect", Err(e));
        return;
    }
    if let Some((cnt_inner, _)) = count_info
        && let Err(e) = cnt_inner.flush_upload_if_mapped()
    {
        reject_indirect(
            action_kind,
            classify_host_pipeline_error(&e),
            max_command_count,
            true,
        );
        obj.state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .record_err_for("ExecuteIndirect", Err(e));
        return;
    }

    let Some(arg_host_off) = arg_inner
        .host_buffer_offset()
        .checked_add(argument_buffer_offset)
    else {
        reject_indirect(
            action_kind,
            "host_offset_overflow",
            max_command_count,
            has_count_buffer,
        );
        return;
    };

    // 10. Multi-argument (state-changing) signatures: bounded CPU expansion when uncounted & host-visible.
    if sig.arguments.len() > 1 {
        if has_count_buffer {
            reject_indirect(
                action_kind,
                "multi_arg_count_buffer_unsupported",
                max_command_count,
                true,
            );
            return;
        }
        execute_multi_arg_cpu_expanded(
            this,
            obj,
            &sig.arguments,
            terminal,
            action_kind,
            sig.byte_stride,
            max_command_count,
            arg_inner,
            arg_buf_id,
            arg_host_off,
            required_span,
        );
        return;
    }

    // 11. Single-argument direct Gantry bridge: validate 4-byte alignment preconditions and resolve
    // host BDA from `HostGpu::buffer_address(buf_id) + host_buffer_offset() + offset`.
    if !argument_buffer_offset.is_multiple_of(4) {
        reject_indirect(
            action_kind,
            "unaligned_argument_offset",
            max_command_count,
            has_count_buffer,
        );
        return;
    }
    if !sig.byte_stride.is_multiple_of(4) {
        reject_indirect(
            action_kind,
            "unaligned_stride",
            max_command_count,
            has_count_buffer,
        );
        return;
    }

    let arg_base = match obj.state.host.buffer_address(arg_buf_id) {
        Ok(addr) => addr,
        Err(e) => {
            reject_indirect(
                action_kind,
                classify_host_pipeline_error(&e),
                max_command_count,
                has_count_buffer,
            );
            obj.state
                .recording
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .record_err_for("ExecuteIndirect", Err(e));
            return;
        }
    };
    let Some(arg_addr) = arg_base.checked_add(arg_host_off) else {
        reject_indirect(
            action_kind,
            "host_address_overflow",
            max_command_count,
            has_count_buffer,
        );
        return;
    };
    if !arg_addr.is_multiple_of(4) {
        reject_indirect(
            action_kind,
            "unaligned_argument_offset",
            max_command_count,
            has_count_buffer,
        );
        return;
    }
    let resolved_arg = ResolvedIndirectBuffer {
        inner: arg_inner,
        buf_id: arg_buf_id,
        host_offset: arg_host_off,
        host_addr: arg_addr,
        span_bytes: required_span,
    };

    let resolved_count = if let Some((cnt_inner, cnt_buf_id)) = count_info {
        let Some(cnt_host_off) = cnt_inner
            .host_buffer_offset()
            .checked_add(count_buffer_offset)
        else {
            reject_indirect(action_kind, "host_offset_overflow", max_command_count, true);
            return;
        };
        let cnt_base = match obj.state.host.buffer_address(cnt_buf_id) {
            Ok(addr) => addr,
            Err(e) => {
                reject_indirect(
                    action_kind,
                    classify_host_pipeline_error(&e),
                    max_command_count,
                    true,
                );
                obj.state
                    .recording
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .record_err_for("ExecuteIndirect", Err(e));
                return;
            }
        };
        let Some(cnt_addr) = cnt_base.checked_add(cnt_host_off) else {
            reject_indirect(
                action_kind,
                "host_address_overflow",
                max_command_count,
                true,
            );
            return;
        };
        if !cnt_addr.is_multiple_of(4) {
            reject_indirect(
                action_kind,
                "unaligned_count_offset",
                max_command_count,
                true,
            );
            return;
        }
        Some(ResolvedIndirectBuffer {
            inner: cnt_inner,
            buf_id: cnt_buf_id,
            host_offset: cnt_host_off,
            host_addr: cnt_addr,
            span_bytes: 4,
        })
    } else {
        None
    };

    match terminal {
        IndirectArgumentDesc::Draw
        | IndirectArgumentDesc::DrawIndexed
        | IndirectArgumentDesc::DispatchMesh => {
            execute_single_arg_graphics(
                obj,
                terminal,
                action_kind,
                sig.byte_stride,
                max_command_count,
                &resolved_arg,
                resolved_count.as_ref(),
            );
        }
        IndirectArgumentDesc::Dispatch => {
            execute_single_arg_dispatch(
                obj,
                ExecuteIndirectActionKind::Dispatch,
                sig.byte_stride,
                max_command_count,
                &resolved_arg,
                resolved_count.as_ref(),
            );
        }
        desc if is_xbox_ext_compute_dispatch(desc) => {
            execute_single_arg_dispatch(
                obj,
                ExecuteIndirectActionKind::XboxExt,
                sig.byte_stride,
                max_command_count,
                &resolved_arg,
                resolved_count.as_ref(),
            );
        }
        _ => {
            reject_indirect(
                action_kind,
                "unsupported_terminal",
                max_command_count,
                has_count_buffer,
            );
        }
    }
}
}
