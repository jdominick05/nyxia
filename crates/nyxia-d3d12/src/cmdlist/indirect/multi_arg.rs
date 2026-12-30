//! Bounded CPU-side expansion for multi-argument (state-changing) `ExecuteIndirect` command
//! signatures backed by host-visible memory.

use std::ffi::c_void;
use std::sync::Arc;

use gantry_host_api::command::DispatchArgs;
use gantry_host_api::{BufferId, GpuError};

use crate::command_signature::{IndirectArgumentDesc, XBOX_EXT_105_ARGS_BYTES};
use crate::resource::ResourceInner;
use crate::trace::{
    ExecuteIndirectActionKind, classify_host_pipeline_error, record_inline_va_dispatch_skipped,
    record_inline_va_draw_skipped, record_unavailable_pso_dispatch_skipped,
    record_unavailable_pso_draw_skipped, record_unbounded_psb_bitcast_dispatch_skipped,
    record_unbounded_psb_bitcast_draw_skipped, trace_inline_va_dispatch_skipped,
    trace_inline_va_draw_skipped, trace_unavailable_pso_skipped,
    trace_unbounded_psb_bitcast_dispatch_skipped, trace_unbounded_psb_bitcast_draw_skipped,
};
use crate::types::{
    D3D12_INDEX_BUFFER_VIEW, D3D12_INDIRECT_ARGUMENT_TYPE_XBOX_EXT_105, D3D12_VERTEX_BUFFER_VIEW,
};

use super::super::ID3D12GraphicsCommandList;
use super::super::draws::{
    cmd_dispatch, cmd_draw_indexed_instanced, cmd_draw_instanced, cmd_ia_set_index_buffer,
    cmd_ia_set_vertex_buffers,
};
use super::super::epoch_pin::EpochForLookup;
use super::super::recording::{BoundGraphicsPso, ReplayOpRef, SkippedCall};
use super::super::roots::{
    cmd_set_compute_root_32bit_constant, cmd_set_compute_root_32bit_constants,
    cmd_set_compute_root_constant_buffer_view, cmd_set_compute_root_shader_resource_view,
    cmd_set_compute_root_unordered_access_view, cmd_set_graphics_root_32bit_constant,
    cmd_set_graphics_root_32bit_constants, cmd_set_graphics_root_constant_buffer_view,
    cmd_set_graphics_root_shader_resource_view, cmd_set_graphics_root_unordered_access_view,
};
use super::{
    is_xbox_ext_compute_dispatch, read_host_visible_range, record_indirect_ok, reject_indirect,
};

/// Defensive upper bound on CPU-expanded multi-argument commands in a single `ExecuteIndirect`.
const MAX_MULTI_ARG_EXPAND_COMMANDS: u32 = 4096;

/// Defensive upper bound (16 MiB) on bytes snapshotted for CPU-expanded multi-argument signatures.
const MAX_MULTI_ARG_SNAPSHOT_BYTES: u64 = 16 * 1024 * 1024;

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

/// Why a multi-argument signature cannot be expanded, whatever pipeline is bound.
pub(super) fn refusal(
    terminal: IndirectArgumentDesc,
    arg_inner: &ResourceInner,
    max_command_count: u32,
    required_span: u64,
) -> Option<&'static str> {
    if !matches!(
        terminal,
        IndirectArgumentDesc::Draw
            | IndirectArgumentDesc::DrawIndexed
            | IndirectArgumentDesc::Dispatch
            | IndirectArgumentDesc::DispatchMesh
    ) && !is_xbox_ext_compute_dispatch(terminal)
    {
        return Some("unsupported_terminal");
    }
    if !arg_inner.memory_class.is_host_visible() {
        return Some("multi_arg_gpu_only_buffer");
    }
    if max_command_count > MAX_MULTI_ARG_EXPAND_COMMANDS
        || required_span > MAX_MULTI_ARG_SNAPSHOT_BYTES
    {
        return Some("multi_arg_too_large");
    }
    None
}

/// CPU-side expansion for multi-argument (state-changing) command signatures when no count buffer
/// is present and the argument buffer has host-visible CPU-readable backing.
#[allow(clippy::too_many_arguments)]
pub(super) fn execute_multi_arg_cpu_expanded(
    this: *mut c_void,
    obj: &ID3D12GraphicsCommandList,
    arguments: &[IndirectArgumentDesc],
    terminal: IndirectArgumentDesc,
    action_kind: ExecuteIndirectActionKind,
    byte_stride: u32,
    max_command_count: u32,
    arg_buf_id: BufferId,
    arg_host_off: u64,
    required_span: u64,
    epoch: EpochForLookup<'_>,
) {
    let is_compute = matches!(terminal, IndirectArgumentDesc::Dispatch)
        || is_xbox_ext_compute_dispatch(terminal);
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
                    match super::super::recording::diag_compute_psb_shadow_decision_with_shifted(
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
                        super::super::recording::DiagComputePsbDecision::Skip(reason) => {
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
                        super::super::recording::DiagComputePsbDecision::NeedsShadows(_)
                        | super::super::recording::DiagComputePsbDecision::AdmitShadow { .. }
                        | super::super::recording::DiagComputePsbDecision::Admit { .. } => None,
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
                    rec.note_psb_skip(
                        &obj.state,
                        SkippedCall::Indirect {
                            max_commands: max_command_count,
                            byte_stride,
                            buffer: arg_buf_id,
                            offset: arg_host_off,
                            cpu_visible: true,
                            count_buffer: false,
                        },
                        reason,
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
                        super::super::recording::resolve_and_patch_psb_skip_extents(
                            obj, ev_idx, &probes,
                        );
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
                    super::super::recording::resolve_and_patch_psb_skip_extents(
                        obj, ev_idx, &probes,
                    );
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
    // Not only once something is recorded: the commands bind what they name, and a promotion or a
    // copy to a shadow goes to the host before a draw and may be all that comes of the call.
    epoch.keep();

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
                            super::super::recording::resolve_and_patch_psb_skip_extents(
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
                    let prepared_va = match super::super::draws::prepare_va_table_for_mesh_draw(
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
                        if let Some(info) = rec.unavailable_graphics_pso {
                            record_unavailable_pso_draw_skipped();
                            crate::trace::record_mesh_draw_skipped();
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
                        } else {
                            crate::trace::record_mesh_draw_skipped();
                            reject_indirect(
                                action_kind,
                                "ensure_pass_open_failed",
                                max_command_count,
                                false,
                            );
                        }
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
                    if let Err(reason) = super::super::draws::bind_prepared_va_table_for_mesh_draw(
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
                            rec.push_replay_op(ReplayOpRef::DrawMeshTasks(args));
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
