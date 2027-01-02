//! Pipeline binds, IA/OM/RS state, `RECTLIST`/`QUADLIST` lowering, and draw/dispatch handlers.

use super::epoch_pin::EpochForLookup;
use super::recording::BoundGraphicsPso;
use super::recording::SkippedCall;
use super::recording::{HeldPso, PendingCompute};
use crate::com::ComPtr;
use crate::heap::CpuDescriptorSlot;
use crate::pipeline::{ID3D12PipelineState, PipelineKind};
use crate::resource::DirtyState;
use crate::trace::{
    PsoTraceStage, trace_cmdlist_set_pso_null, trace_cmdlist_topo_fallback,
    trace_va_translate_miss_with_span,
};
use crate::types::{
    D3D_PRIMITIVE_TOPOLOGY, D3D_PRIMITIVE_TOPOLOGY_XBOX_QUADLIST,
    D3D_PRIMITIVE_TOPOLOGY_XBOX_RECTLIST, D3D12_CPU_DESCRIPTOR_HANDLE,
    D3D12_DESCRIPTOR_HEAP_TYPE_DSV, D3D12_DESCRIPTOR_HEAP_TYPE_RTV, D3D12_INDEX_BUFFER_VIEW,
    D3D12_RECT, D3D12_RESOURCE_DESC, D3D12_VERTEX_BUFFER_VIEW, D3D12_VIEWPORT,
    d3d_topology_to_gantry, dxgi_to_index_format,
};
use gantry_host_api::command::{
    CommandListKind, DispatchArgs, DrawArgs, DrawIndexedArgs, IndexBufferView, IndexFormat,
    RootConstants, ScissorRect, VertexBufferView, Viewport,
};
use gantry_host_api::pipeline::{PrimitiveTopology, VertexElement, VertexFormat};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass, ResourceState};
use gantry_host_api::{
    BufferId, CommandListId, GpuError, GpuResult, HostGpu, TextureId, TextureViewId,
};
use std::ffi::c_void;
use std::mem::align_of;
use std::sync::Arc;

use super::barriers::{mark_dual_range_dirty, sync_dual_range_storage_to_depth};
use super::recording::ReplayOpRef;
use super::roots::{MAX_VERTEX_BUFFER_SLOTS, MAX_VIEWPORTS_PER_PIPELINE, ffi_array};
use super::{CommandListState, ID3D12GraphicsCommandList, ffi_read_aligned};

pub(super) struct PreparedMeshVaTableBinding {
    param: u32,
    binding: super::va_table::VaTableBinding,
    shadow_safe: bool,
}

/// Synchronize the GPU VA->BDA table snapshot for a VA-translated mesh draw **before** opening
/// the render pass so any required `copy_buffer` + global visibility barrier executes strictly
/// outside a Vulkan render pass.
///
/// Returns `Ok(None)` when the active graphics PSO is not a VA-translated mesh PSO.
/// Fails closed when `va_owner` or `graphics_pso_va_table_root_param` is missing, when segment
/// creation fails, or when uploading the VA table snapshot returns a host error.
pub(super) fn prepare_va_table_for_mesh_draw(
    rec: &mut super::recording::Recording,
    va_owner: Option<&Arc<super::va_table::GpuVaTableOwner>>,
    buffer_addrs: &super::uma::BufferAddressRegistry,
    host: &dyn HostGpu,
    shadow_safe: bool,
) -> Result<Option<PreparedMeshVaTableBinding>, &'static str> {
    if !rec
        .graphics_pso
        .as_ref()
        .is_some_and(BoundGraphicsPso::is_mesh)
        || !rec.graphics_pso_uses_va_translated_bda
    {
        return Ok(None);
    }
    let (Some(va_owner), Some(va_param)) = (va_owner, rec.graphics_pso_va_table_root_param) else {
        return Err("missing_va_table_owner");
    };
    let current_gen = buffer_addrs.mutation_generation();
    let current_shadow_gen = va_owner.active_shadow_generation();
    let cached = if shadow_safe {
        rec.last_shadow_safe_va_table_binding
    } else {
        rec.last_va_table_binding
    };
    let binding = if let Some(last) = cached
        && last.mutation_generation == current_gen
        && last.shadow_generation == current_shadow_gen
    {
        last
    } else {
        // Upload copies and visibility barriers must execute outside an active render pass.
        rec.end_pass_if_active(host);
        let Some(sync_cmd) = rec.ensure_segment_kind(host, CommandListKind::Graphics) else {
            return Err("ensure_segment_failed");
        };
        let upload_res = if shadow_safe {
            va_owner.sync_shadow_safe_snapshot_with_copy(sync_cmd, CommandListKind::Graphics)
        } else {
            va_owner.sync_snapshot_with_copy(sync_cmd, CommandListKind::Graphics)
        };
        let upload = match upload_res {
            Ok(upload) => upload,
            Err(e) => {
                let reason = crate::trace::classify_host_pipeline_error(&e);
                rec.record_err_for("SyncVaTable", Err(e));
                return Err(reason);
            }
        };
        let binding = upload.binding;
        if upload.uploaded_new_version {
            rec.pending_va_table_uploads.push(upload);
        }
        if shadow_safe {
            rec.last_shadow_safe_va_table_binding = Some(binding);
        } else {
            rec.last_va_table_binding = Some(binding);
        }
        binding
    };
    Ok(Some(PreparedMeshVaTableBinding {
        param: va_param,
        binding,
        shadow_safe,
    }))
}

/// Push the 8-dword `VaTableHeader` root constants for a previously prepared mesh VA table
/// binding onto the active graphics segment `cmd`, skipping redundant pushes for the same
/// `(cmd, va_param, version)` on the same bound PSO.
pub(super) fn bind_prepared_va_table_for_mesh_draw(
    rec: &mut super::recording::Recording,
    host: &dyn HostGpu,
    cmd: CommandListId,
    prepared: Option<PreparedMeshVaTableBinding>,
) -> Result<(), &'static str> {
    let Some(prepared) = prepared else {
        return Ok(());
    };
    let state_key = (cmd, prepared.param, prepared.binding.header.version);
    if rec.bound_va_table_state != Some(state_key) {
        rec.ensure_host_graphics_active(host, cmd)?;
        let dwords = prepared.binding.header.to_shader_dwords();
        match host.set_root_constants(cmd, RootConstants::new(prepared.param, &dwords)) {
            Ok(()) => {
                rec.push_replay_op(ReplayOpRef::SetVaTableRootConstants {
                    parameter: prepared.param,
                    shadow_safe: prepared.shadow_safe,
                });
                rec.bound_va_table_state = Some(state_key);
                rec.note_va_table_bound(prepared.binding.shadow_generation);
            }
            Err(e) => {
                let reason = crate::trace::classify_host_pipeline_error(&e);
                rec.record_err_for("BindVaTableRootConstants", Err(e));
                return Err(reason);
            }
        }
    }
    Ok(())
}

pub(super) enum TopoLowerOutcome {
    Handled(GpuResult<()>),
    Fallback(&'static str),
}

pub(super) fn upload_temp_buffer(
    host: &dyn HostGpu,
    usage: BufferUsage,
    data: &[u8],
) -> GpuResult<BufferId> {
    let size = u64::try_from(data.len()).map_err(|_| GpuError::OutOfMemory)?;
    if size == 0 || size > host.features().max_buffer_bytes {
        return Err(GpuError::OutOfMemory);
    }
    let desc = BufferDesc::new(size, usage).in_memory(MemoryClass::Upload);
    let buf_id = host.create_buffer(&desc)?;
    let write_res = host.map_buffer(buf_id, 0, size).and_then(|mut mapped| {
        let r = mapped.write(0, data);
        host.unmap_buffer(mapped);
        r
    });
    if let Err(e) = write_res {
        host.destroy_buffer(buf_id);
        return Err(e);
    }
    Ok(buf_id)
}

/// Exact IEEE-754 binary16 -> binary32 conversion (handles normals, subnormals, ±0, ±Inf, NaN).
pub(super) fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = (bits >> 10) & 0x1F;
    let mant = bits & 0x03FF;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = u32::from(mant);
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        f32::from_bits(sign | f_exp | (m << 13))
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (u32::from(mant) << 13))
    } else {
        let f_exp = ((i32::from(exp) - 15 + 127) as u32) << 23;
        f32::from_bits(sign | f_exp | (u32::from(mant) << 13))
    }
}

/// Exact IEEE-754 binary32 -> binary16 conversion with round-to-nearest-even.
pub(super) fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let raw_exp = (bits >> 23) & 0xFF;
    let mant = bits & 0x007F_FFFF;
    let exp = raw_exp as i32 - 127 + 15;
    if raw_exp == 0xFF {
        return if mant != 0 {
            sign | 0x7E00
        } else {
            sign | 0x7C00
        };
    }
    if exp >= 31 {
        return sign | 0x7C00;
    }
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - exp) as u32;
        let half = 1u32 << (shift - 1);
        let rem = m & ((1u32 << shift) - 1);
        let mut h_mant = m >> shift;
        if rem > half || (rem == half && (h_mant & 1) != 0) {
            h_mant += 1;
        }
        return sign | (h_mant as u16);
    }
    let half = 0x1000u32;
    let rem = mant & 0x1FFFu32;
    let mut h_mant = mant >> 13;
    let mut h_exp = exp as u16;
    if rem > half || (rem == half && (h_mant & 1) != 0) {
        h_mant += 1;
        if h_mant == 0x0400 {
            h_mant = 0;
            h_exp += 1;
            if h_exp >= 31 {
                return sign | 0x7C00;
            }
        }
    }
    sign | (h_exp << 10) | (h_mant as u16)
}

fn compute_rectlist_v3_attr(
    v0: &[u8],
    v1: &[u8],
    v2: &[u8],
    v3: &mut [u8],
    offset: usize,
    format: VertexFormat,
) {
    let elem_size = format.size() as usize;
    let Some(end) = offset.checked_add(elem_size) else {
        return;
    };
    if end > v0.len() || end > v1.len() || end > v2.len() || end > v3.len() {
        return;
    }
    match format {
        VertexFormat::Float32
        | VertexFormat::Float32x2
        | VertexFormat::Float32x3
        | VertexFormat::Float32x4 => {
            let comps = elem_size / 4;
            for c in 0..comps {
                let off = offset + c * 4;
                let a = f32::from_le_bytes(v0[off..off + 4].try_into().unwrap());
                let b = f32::from_le_bytes(v1[off..off + 4].try_into().unwrap());
                let d = f32::from_le_bytes(v2[off..off + 4].try_into().unwrap());
                v3[off..off + 4].copy_from_slice(&(a + d - b).to_le_bytes());
            }
        }
        VertexFormat::Float16 | VertexFormat::Float16x2 | VertexFormat::Float16x4 => {
            let comps = elem_size / 2;
            for c in 0..comps {
                let off = offset + c * 2;
                let a = f16_to_f32(u16::from_le_bytes([v0[off], v0[off + 1]]));
                let b = f16_to_f32(u16::from_le_bytes([v1[off], v1[off + 1]]));
                let d = f16_to_f32(u16::from_le_bytes([v2[off], v2[off + 1]]));
                v3[off..off + 2].copy_from_slice(&f32_to_f16(a + d - b).to_le_bytes());
            }
        }
        VertexFormat::Unorm8x2 | VertexFormat::Unorm8x4 => {
            for c in 0..elem_size {
                let off = offset + c;
                let val = i32::from(v0[off]) + i32::from(v2[off]) - i32::from(v1[off]);
                v3[off] = val.clamp(0, 255) as u8;
            }
        }
        VertexFormat::Snorm8x2 | VertexFormat::Snorm8x4 => {
            for c in 0..elem_size {
                let off = offset + c;
                let a = i32::from((v0[off] as i8).max(-127));
                let b = i32::from((v1[off] as i8).max(-127));
                let d = i32::from((v2[off] as i8).max(-127));
                v3[off] = (a + d - b).clamp(-127, 127) as i8 as u8;
            }
        }
        VertexFormat::Unorm16 | VertexFormat::Unorm16x2 | VertexFormat::Unorm16x4 => {
            let comps = elem_size / 2;
            for c in 0..comps {
                let off = offset + c * 2;
                let a = i32::from(u16::from_le_bytes([v0[off], v0[off + 1]]));
                let b = i32::from(u16::from_le_bytes([v1[off], v1[off + 1]]));
                let d = i32::from(u16::from_le_bytes([v2[off], v2[off + 1]]));
                let val = (a + d - b).clamp(0, 65535) as u16;
                v3[off..off + 2].copy_from_slice(&val.to_le_bytes());
            }
        }
        VertexFormat::Snorm16 | VertexFormat::Snorm16x2 | VertexFormat::Snorm16x4 => {
            let comps = elem_size / 2;
            for c in 0..comps {
                let off = offset + c * 2;
                let a = i32::from((i16::from_le_bytes([v0[off], v0[off + 1]])).max(-32767));
                let b = i32::from((i16::from_le_bytes([v1[off], v1[off + 1]])).max(-32767));
                let d = i32::from((i16::from_le_bytes([v2[off], v2[off + 1]])).max(-32767));
                let val = (a + d - b).clamp(-32767, 32767) as i16;
                v3[off..off + 2].copy_from_slice(&val.to_le_bytes());
            }
        }
        // Integer and packed formats preserve the v0 copy unchanged.
        _ => {}
    }
}

/// Expand `rect_count` console `RECTLIST` triples `(v0, v1, v2)` into `rect_count * 6`
/// triangle-list vertices `(v0, v1, v2, v0, v2, v3)` with `v3 = v0 + v2 - v1`.
pub(super) fn expand_rectlist_vertex_data(
    src: &[u8],
    stride: usize,
    rect_count: usize,
    elements: &[VertexElement],
) -> Option<Vec<u8>> {
    if stride == 0 {
        return None;
    }
    let rect_src_bytes = stride.checked_mul(3)?;
    let total_src_bytes = rect_count.checked_mul(rect_src_bytes)?;
    if src.len() < total_src_bytes {
        return None;
    }
    let rect_dst_bytes = stride.checked_mul(6)?;
    let total_dst_bytes = rect_count.checked_mul(rect_dst_bytes)?;
    let mut dst = vec![0u8; total_dst_bytes];
    for r in 0..rect_count {
        let s = r * rect_src_bytes;
        let d = r * rect_dst_bytes;
        let v0 = &src[s..s + stride];
        let v1 = &src[s + stride..s + 2 * stride];
        let v2 = &src[s + 2 * stride..s + 3 * stride];
        // Triangle 0: (v0, v1, v2)
        dst[d..d + stride].copy_from_slice(v0);
        dst[d + stride..d + 2 * stride].copy_from_slice(v1);
        dst[d + 2 * stride..d + 3 * stride].copy_from_slice(v2);
        // Triangle 1: (v0, v2, v3)
        dst[d + 3 * stride..d + 4 * stride].copy_from_slice(v0);
        dst[d + 4 * stride..d + 5 * stride].copy_from_slice(v2);
        let v3 = &mut dst[d + 5 * stride..d + 6 * stride];
        v3.copy_from_slice(v0);
        for elem in elements {
            compute_rectlist_v3_attr(v0, v1, v2, v3, elem.offset as usize, elem.format);
        }
    }
    Some(dst)
}

/// Generate little-endian `Uint32` triangle-list indices for `quads` console `QUADLIST` quads:
/// each quad `(b, b+1, b+2, b+3)` becomes `(b, b+1, b+2, b, b+2, b+3)`.
pub(super) fn build_quadlist_u32_indices(quads: u32) -> Option<Vec<u8>> {
    let index_count = quads.checked_mul(6)?;
    let byte_len = (index_count as usize).checked_mul(4)?;
    let mut out = Vec::with_capacity(byte_len);
    for q in 0..quads {
        let base = q * 4;
        for idx in [base, base + 1, base + 2, base, base + 2, base + 3] {
            out.extend_from_slice(&idx.to_le_bytes());
        }
    }
    Some(out)
}

/// Expand `quads` groups of 4 guest indices `(a, b, c, d)` into `quads * 6` triangle-list indices
/// `(a, b, c, a, c, d)` preserving the index element width (`Uint16` or `Uint32`).
pub(super) fn expand_quadlist_indices(
    src: &[u8],
    format: IndexFormat,
    quads: u32,
) -> Option<Vec<u8>> {
    let elem_size = match format {
        IndexFormat::Uint16 => 2usize,
        IndexFormat::Uint32 => 4usize,
    };
    let in_quad_bytes = elem_size.checked_mul(4)?;
    let total_in_bytes = (quads as usize).checked_mul(in_quad_bytes)?;
    if src.len() < total_in_bytes {
        return None;
    }
    let out_quad_bytes = elem_size.checked_mul(6)?;
    let total_out_bytes = (quads as usize).checked_mul(out_quad_bytes)?;
    let mut out = Vec::with_capacity(total_out_bytes);
    for q in 0..(quads as usize) {
        let base = q * in_quad_bytes;
        let a = &src[base..base + elem_size];
        let b = &src[base + elem_size..base + 2 * elem_size];
        let c = &src[base + 2 * elem_size..base + 3 * elem_size];
        let d = &src[base + 3 * elem_size..base + 4 * elem_size];
        out.extend_from_slice(a);
        out.extend_from_slice(b);
        out.extend_from_slice(c);
        out.extend_from_slice(a);
        out.extend_from_slice(c);
        out.extend_from_slice(d);
    }
    Some(out)
}
fn skip_unavailable_graphics_draw(
    rec: &mut super::recording::Recording,
    state: &CommandListState,
    op: &'static str,
    call: SkippedCall,
    info: crate::pipeline::UnavailablePsoInfo,
) {
    crate::trace::record_unavailable_pso_draw_skipped();
    crate::trace::trace_unavailable_pso_skipped(op, info.ordinal, info.stage, info.reason);
    rec.note_skip(state, false, call, info);
    if crate::frame_inspect::is_capturing() {
        rec.record_frame_inspect_skip("unavailable_pso_draws", info.ordinal, info.reason);
    }
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_draw_instanced(
    this: *mut c_void,
    vertex_count_per_instance: u32,
    instance_count: u32,
    start_vertex_location: u32,
    start_instance_location: u32,
) {
    let _cost = crate::frame_cost::scope(crate::frame_cost::Category::Record);
    crate::trace::record_draw_call_attempted();
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        crate::trace::record_draw_call_rejected();
        crate::trace::trace_cmdlist_draw_rejected("DrawInstanced", "null_this");
        return;
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if rec.closed {
        crate::trace::record_draw_call_rejected();
        crate::trace::trace_cmdlist_draw_rejected("DrawInstanced", "closed");
        return;
    }
    if let Some(info) = rec.unavailable_graphics_pso {
        skip_unavailable_graphics_draw(
            &mut rec,
            &obj.state,
            "draw",
            SkippedCall::Draw {
                vertices: vertex_count_per_instance,
                instances: instance_count,
            },
            info,
        );
        return;
    }
    if rec.graphics_pso.is_none() {
        crate::trace::record_draw_call_rejected();
        crate::trace::trace_cmdlist_draw_rejected("DrawInstanced", "no_graphics_pipeline");
        return;
    }
    if rec.graphics_pso.as_ref().is_some_and(BoundGraphicsPso::is_mesh) {
        crate::trace::record_draw_call_rejected();
        crate::trace::trace_cmdlist_draw_rejected("DrawInstanced", "mesh_pipeline_bound");
        return;
    }
    if obj.state.is_xbox && rec.graphics_pso_uses_unrooted_bda {
        crate::trace::record_inline_va_draw_skipped();
        crate::trace::trace_inline_va_draw_skipped(
            "draw",
            vertex_count_per_instance,
            instance_count,
            u32::try_from(rec.inline_upload_blocks.len()).unwrap_or(u32::MAX),
            u8::try_from(rec.graphics_root.descriptors.len()).unwrap_or(u8::MAX),
            u8::try_from(rec.graphics_root.constants.len()).unwrap_or(u8::MAX),
        );
        if crate::frame_inspect::is_capturing() {
            let ord = rec
                .bound_graphics_variant
                .and_then(|id| crate::frame_inspect::lookup_graphics_pso_ordinal(&obj.state.host, id));
            rec.record_frame_inspect_skip("inline_va_draws", ord, "unrooted_bda");
        }
        return;
    }
    let diag_mode = obj.state.rt_control.diag_psb_uma_mode();
    if let Some(reason) = rec.eval_graphics_psb_bitcast_skip_reason(diag_mode) {
        crate::trace::record_unbounded_psb_bitcast_draw_skipped();
        crate::trace::trace_unbounded_psb_bitcast_draw_skipped(
            "draw",
            vertex_count_per_instance,
            instance_count,
            u8::try_from(rec.graphics_root.descriptors.len()).unwrap_or(u8::MAX),
            u8::try_from(rec.graphics_root.constants.len()).unwrap_or(u8::MAX),
        );
        let pending_extents = if crate::frame_inspect::is_capturing() {
            let ord = rec
                .bound_graphics_variant
                .and_then(|id| crate::frame_inspect::lookup_graphics_pso_ordinal(&obj.state.host, id));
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
    let shadow_mode = diag_mode == crate::rt_control::DiagPsbUmaMode::ShadowArena;
    let active_shadow = obj.state.shadow_arena().map(Arc::as_ref);
    if let Err(reason) =
        rec.prepare_graphics_shadow_state(&*obj.state.host, active_shadow, shadow_mode)
    {
        crate::trace::record_draw_call_rejected();
        crate::trace::trace_cmdlist_draw_rejected("DrawInstanced", reason);
        return;
    }
    let Some(cmd) = rec.ensure_pass_open(&*obj.state.host) else {
        if let Some(info) = rec.unavailable_graphics_pso {
            skip_unavailable_graphics_draw(
                &mut rec,
                &obj.state,
                "draw",
                SkippedCall::Draw {
                    vertices: vertex_count_per_instance,
                    instances: instance_count,
                },
                info,
            );
        } else {
            crate::trace::record_draw_call_rejected();
            crate::trace::trace_cmdlist_draw_rejected("DrawInstanced", "ensure_pass_open_failed");
        }
        return;
    };
    if let Err(reason) =
        rec.flush_graphics_root_with_shadow(&obj.state.host, cmd, active_shadow, shadow_mode)
    {
        crate::trace::record_draw_call_rejected();
        crate::trace::trace_cmdlist_draw_rejected("DrawInstanced", reason);
        return;
    }
    let lowered = if obj.state.is_xbox {
        match rec.raw_topology {
            D3D_PRIMITIVE_TOPOLOGY_XBOX_RECTLIST
                if rec.topology != Some(PrimitiveTopology::RectList) =>
            {
                let query = obj
                    .state
                    .uma_importer
                    .as_ref()
                    .and_then(|u| u.virtual_allocation_query());
                Some(rec.try_draw_xbox_rectlist_instanced(
                    &*obj.state.host,
                    cmd,
                    query,
                    vertex_count_per_instance,
                    instance_count,
                    start_vertex_location,
                    start_instance_location,
                ))
            }
            D3D_PRIMITIVE_TOPOLOGY_XBOX_QUADLIST => Some(rec.try_draw_xbox_quadlist_instanced(
                &*obj.state.host,
                cmd,
                vertex_count_per_instance,
                instance_count,
                start_vertex_location,
                start_instance_location,
            )),
            _ => None,
        }
    } else {
        None
    };
    let r = match lowered {
        Some(TopoLowerOutcome::Handled(res)) => res,
        other => {
            if let Some(TopoLowerOutcome::Fallback(reason)) = other {
                trace_cmdlist_topo_fallback(rec.raw_topology, reason);
            }
            let args = DrawArgs {
                vertex_count: vertex_count_per_instance,
                instance_count,
                first_vertex: start_vertex_location,
                first_instance: start_instance_location,
            };
            let res = obj.state.host.draw(cmd, args);
            if res.is_ok() {
                rec.push_replay_op(ReplayOpRef::Draw(args));
            }
            res
        }
    };
    match &r {
        Ok(()) => {
            let ordinal = crate::trace::record_draw_call_with_ordinal();
            if crate::trace::d3d12_trace_enabled() {
                if let Some(tex_id) = rec.bound_rtv0_tex_id {
                    rec.last_drawn_rtv0 =
                        crate::resource::lookup_trace_rtv_resource(&obj.state.host, tex_id);
                }
                let info = rec.draw_diag_info(
                    "instanced",
                    ordinal,
                    vertex_count_per_instance,
                    instance_count,
                    start_vertex_location,
                    0,
                );
                crate::trace::trace_cmdlist_draw_diag(&info);
            }
        }
        Err(e) => {
            crate::trace::record_draw_call_rejected();
            crate::trace::trace_cmdlist_draw_rejected(
                "DrawInstanced",
                crate::trace::classify_host_pipeline_error(e),
            );
        }
    }
    rec.record_err_for("DrawInstanced", r);
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_draw_indexed_instanced(
    this: *mut c_void,
    index_count_per_instance: u32,
    instance_count: u32,
    start_index_location: u32,
    base_vertex_location: i32,
    start_instance_location: u32,
) {
    let _cost = crate::frame_cost::scope(crate::frame_cost::Category::Record);
    crate::trace::record_draw_call_attempted();
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        crate::trace::record_draw_call_rejected();
        crate::trace::trace_cmdlist_draw_rejected("DrawIndexedInstanced", "null_this");
        return;
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if rec.closed {
        crate::trace::record_draw_call_rejected();
        crate::trace::trace_cmdlist_draw_rejected("DrawIndexedInstanced", "closed");
        return;
    }
    if let Some(info) = rec.unavailable_graphics_pso {
        skip_unavailable_graphics_draw(
            &mut rec,
            &obj.state,
            "draw_indexed",
            SkippedCall::DrawIndexed {
                indices: index_count_per_instance,
                instances: instance_count,
            },
            info,
        );
        return;
    }
    if rec.graphics_pso.is_none() {
        crate::trace::record_draw_call_rejected();
        crate::trace::trace_cmdlist_draw_rejected("DrawIndexedInstanced", "no_graphics_pipeline");
        return;
    }
    if rec.graphics_pso.as_ref().is_some_and(BoundGraphicsPso::is_mesh) {
        crate::trace::record_draw_call_rejected();
        crate::trace::trace_cmdlist_draw_rejected("DrawIndexedInstanced", "mesh_pipeline_bound");
        return;
    }
    if obj.state.is_xbox && rec.graphics_pso_uses_unrooted_bda {
        crate::trace::record_inline_va_draw_skipped();
        crate::trace::trace_inline_va_draw_skipped(
            "draw_indexed",
            index_count_per_instance,
            instance_count,
            u32::try_from(rec.inline_upload_blocks.len()).unwrap_or(u32::MAX),
            u8::try_from(rec.graphics_root.descriptors.len()).unwrap_or(u8::MAX),
            u8::try_from(rec.graphics_root.constants.len()).unwrap_or(u8::MAX),
        );
        if crate::frame_inspect::is_capturing() {
            let ord = rec
                .bound_graphics_variant
                .and_then(|id| crate::frame_inspect::lookup_graphics_pso_ordinal(&obj.state.host, id));
            rec.record_frame_inspect_skip("inline_va_draws", ord, "unrooted_bda");
        }
        return;
    }
    let diag_mode = obj.state.rt_control.diag_psb_uma_mode();
    if let Some(reason) = rec.eval_graphics_psb_bitcast_skip_reason(diag_mode) {
        crate::trace::record_unbounded_psb_bitcast_draw_skipped();
        crate::trace::trace_unbounded_psb_bitcast_draw_skipped(
            "draw_indexed",
            index_count_per_instance,
            instance_count,
            u8::try_from(rec.graphics_root.descriptors.len()).unwrap_or(u8::MAX),
            u8::try_from(rec.graphics_root.constants.len()).unwrap_or(u8::MAX),
        );
        let pending_extents = if crate::frame_inspect::is_capturing() {
            let ord = rec
                .bound_graphics_variant
                .and_then(|id| crate::frame_inspect::lookup_graphics_pso_ordinal(&obj.state.host, id));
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
    let shadow_mode = diag_mode == crate::rt_control::DiagPsbUmaMode::ShadowArena;
    let active_shadow = obj.state.shadow_arena().map(Arc::as_ref);
    if let Err(reason) =
        rec.prepare_graphics_shadow_state(&*obj.state.host, active_shadow, shadow_mode)
    {
        crate::trace::record_draw_call_rejected();
        crate::trace::trace_cmdlist_draw_rejected("DrawIndexedInstanced", reason);
        return;
    }
    let Some(cmd) = rec.ensure_pass_open(&*obj.state.host) else {
        if let Some(info) = rec.unavailable_graphics_pso {
            skip_unavailable_graphics_draw(
                &mut rec,
                &obj.state,
                "draw_indexed",
                SkippedCall::DrawIndexed {
                    indices: index_count_per_instance,
                    instances: instance_count,
                },
                info,
            );
        } else {
            crate::trace::record_draw_call_rejected();
            crate::trace::trace_cmdlist_draw_rejected(
                "DrawIndexedInstanced",
                "ensure_pass_open_failed",
            );
        }
        return;
    };
    if let Err(reason) =
        rec.flush_graphics_root_with_shadow(&obj.state.host, cmd, active_shadow, shadow_mode)
    {
        crate::trace::record_draw_call_rejected();
        crate::trace::trace_cmdlist_draw_rejected("DrawIndexedInstanced", reason);
        return;
    }
    let lowered = if obj.state.is_xbox {
        match rec.raw_topology {
            D3D_PRIMITIVE_TOPOLOGY_XBOX_RECTLIST
                if rec.topology != Some(PrimitiveTopology::RectList) =>
            {
                let query = obj
                    .state
                    .uma_importer
                    .as_ref()
                    .and_then(|u| u.virtual_allocation_query());
                Some(rec.try_draw_xbox_rectlist_indexed(
                    &*obj.state.host,
                    cmd,
                    query,
                    index_count_per_instance,
                    instance_count,
                    start_index_location,
                    base_vertex_location,
                    start_instance_location,
                ))
            }
            D3D_PRIMITIVE_TOPOLOGY_XBOX_QUADLIST => {
                let query = obj
                    .state
                    .uma_importer
                    .as_ref()
                    .and_then(|u| u.virtual_allocation_query());
                Some(rec.try_draw_xbox_quadlist_indexed(
                    &*obj.state.host,
                    cmd,
                    query,
                    index_count_per_instance,
                    instance_count,
                    start_index_location,
                    base_vertex_location,
                    start_instance_location,
                ))
            }
            _ => None,
        }
    } else {
        None
    };
    let r = match lowered {
        Some(TopoLowerOutcome::Handled(res)) => res,
        other => {
            if let Some(TopoLowerOutcome::Fallback(reason)) = other {
                trace_cmdlist_topo_fallback(rec.raw_topology, reason);
            }
            let args = DrawIndexedArgs {
                index_count: index_count_per_instance,
                instance_count,
                first_index: start_index_location,
                base_vertex: base_vertex_location,
                first_instance: start_instance_location,
            };
            let res = obj.state.host.draw_indexed(cmd, args);
            if res.is_ok() {
                rec.push_replay_op(ReplayOpRef::DrawIndexed(args));
            }
            res
        }
    };
    match &r {
        Ok(()) => {
            let ordinal = crate::trace::record_draw_call_with_ordinal();
            if crate::trace::d3d12_trace_enabled() {
                if let Some(tex_id) = rec.bound_rtv0_tex_id {
                    rec.last_drawn_rtv0 =
                        crate::resource::lookup_trace_rtv_resource(&obj.state.host, tex_id);
                }
                let info = rec.draw_diag_info(
                    "indexed",
                    ordinal,
                    index_count_per_instance,
                    instance_count,
                    start_index_location,
                    base_vertex_location,
                );
                crate::trace::trace_cmdlist_draw_diag(&info);
            }
        }
        Err(e) => {
            crate::trace::record_draw_call_rejected();
            crate::trace::trace_cmdlist_draw_rejected(
                "DrawIndexedInstanced",
                crate::trace::classify_host_pipeline_error(e),
            );
        }
    }
    rec.record_err_for("DrawIndexedInstanced", r);
}
}

/// Xbox `DispatchX` flag bit 5 (`0x20`): `(x, y, z)` specify thread dimensions rather than
/// threadgroup counts and must be converted with ceiling division by the bound compute pipeline's
/// `LocalSize` (preserving `0` as `0`).
pub(crate) const XBOX_DISPATCH_FLAG_THREAD_DIMENSIONS: u32 = 0x20;

/// Convert `DispatchX` `(x, y, z)` arguments into threadgroup counts according to `flags`.
///
/// When `flags & XBOX_DISPATCH_FLAG_THREAD_DIMENSIONS != 0`, each non-zero axis is divided by the
/// corresponding `workgroup_size` axis with `div_ceil`, while `0` stays `0`. Otherwise `(x, y, z)`
/// are returned unchanged.
#[inline]
pub(super) fn convert_dispatch_dimensions(
    x: u32,
    y: u32,
    z: u32,
    flags: u32,
    workgroup_size: [u32; 3],
) -> (u32, u32, u32) {
    if (flags & XBOX_DISPATCH_FLAG_THREAD_DIMENSIONS) == 0 {
        return (x, y, z);
    }
    let [lx, ly, lz] = workgroup_size;
    let gx = if x == 0 { 0 } else { x.div_ceil(lx.max(1)) };
    let gy = if y == 0 { 0 } else { y.div_ceil(ly.max(1)) };
    let gz = if z == 0 { 0 } else { z.div_ceil(lz.max(1)) };
    (gx, gy, gz)
}

/// Shared compute-dispatch implementation for `ID3D12GraphicsCommandList::Dispatch` (slot 14) and
/// Xbox `ID3D12GraphicsCommandList::DispatchX` (slot 80).
pub(super) unsafe fn cmd_dispatch_inner(
    this: *mut c_void,
    x: u32,
    y: u32,
    z: u32,
    dispatch_x_flags: Option<u32>,
) {
    crate::trace::record_compute_dispatch_attempted();
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        crate::trace::record_compute_dispatch_rejected();
        crate::trace::trace_cmdlist_dispatch_rejected("null_this");
        return;
    };
    let _ = super::recording::wait_for_compute(this, obj);
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if rec.closed {
        crate::trace::record_compute_dispatch_rejected();
        crate::trace::trace_cmdlist_dispatch_rejected("closed");
        return;
    }
    if let Some(info) = rec.unavailable_compute_pso {
        crate::trace::record_unavailable_pso_dispatch_skipped();
        crate::trace::trace_unavailable_pso_skipped(
            "dispatch",
            info.ordinal,
            info.stage,
            info.reason,
        );
        rec.note_skip(
            &obj.state,
            true,
            SkippedCall::Dispatch {
                groups: [x, y, z],
                flags: dispatch_x_flags,
            },
            info,
        );
        if crate::frame_inspect::is_capturing() {
            rec.record_frame_inspect_skip("unavailable_pso_dispatches", info.ordinal, info.reason);
        }
        return;
    }
    if rec.compute_pso.is_none() {
        crate::trace::record_compute_dispatch_rejected();
        crate::trace::trace_cmdlist_dispatch_rejected("no_compute_pipeline");
        return;
    }
    let (gx, gy, gz) = match dispatch_x_flags {
        Some(flags) => convert_dispatch_dimensions(x, y, z, flags, rec.compute_workgroup_size),
        None => (x, y, z),
    };
    if dispatch_x_flags.is_some_and(|f| (f & XBOX_DISPATCH_FLAG_THREAD_DIMENSIONS) != 0)
        && (gx == 0 || gy == 0 || gz == 0)
    {
        crate::trace::record_compute_dispatch_rejected();
        crate::trace::trace_cmdlist_dispatch_rejected("zero_dispatch_dimensions");
        return;
    }
    if obj.state.is_xbox && rec.compute_pso_uses_unrooted_bda {
        crate::trace::record_inline_va_dispatch_skipped();
        crate::trace::trace_inline_va_dispatch_skipped(
            gx,
            gy,
            gz,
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
    let call = SkippedCall::Dispatch {
        groups: [gx, gy, gz],
        flags: None,
    };
    let Some(admitted) =
        super::recording::admit_compute_psb_two_phase(obj, rec, diag_mode, gx, gy, gz, call)
    else {
        return;
    };
    let mut rec = admitted.rec;
    let zero_unbound_params = admitted.zero_unbound_params;
    let use_shadow_safe_va_table = admitted.use_shadow_safe_va_table;
    let pending_written = admitted.pending_written;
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
            "dispatch",
            kind.as_str(),
            reason.as_str(),
            &pso_hash,
            gx,
            gy,
            gz,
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
    rec.end_pass_if_active(&*obj.state.host);
    let Some(cmd) = rec.ensure_compute_segment_for_dispatch_with_zero_params(
        &*obj.state.host,
        &zero_unbound_params,
    ) else {
        crate::trace::record_compute_dispatch_rejected();
        crate::trace::trace_cmdlist_dispatch_rejected("ensure_segment_failed");
        return;
    };
    if let Err(e) = rec.restore_shadow_indirect_chunks_to_uav(&*obj.state.host, cmd) {
        let reason = crate::trace::classify_host_pipeline_error(&e);
        rec.record_err_for("ShadowRestoreIndirectChunks", Err(e));
        crate::trace::record_compute_dispatch_rejected();
        crate::trace::trace_cmdlist_dispatch_rejected(reason);
        return;
    }
    let shadow_mode = diag_mode == crate::rt_control::DiagPsbUmaMode::ShadowArena;
    let active_sa = shadow_mode
        .then(|| obj.state.shadow_arena().map(Arc::as_ref))
        .flatten();
    if let Err(e) =
        pending_written.promote_in_band(&*obj.state.host, cmd, CommandListKind::Compute, active_sa)
    {
        let reason = crate::trace::classify_host_pipeline_error(&e);
        rec.record_err_for("ShadowPromoteCompute", Err(e));
        crate::trace::record_compute_dispatch_rejected();
        crate::trace::trace_cmdlist_dispatch_rejected(reason);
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
        crate::trace::record_compute_dispatch_rejected();
        crate::trace::trace_cmdlist_dispatch_rejected(reason);
        return;
    }
    if let Err(reason) = rec.sync_and_bind_va_table_for_compute(
        obj.state.va_table.as_ref(),
        &obj.state.buffer_addrs,
        &*obj.state.host,
        cmd,
        shadow_mode && use_shadow_safe_va_table,
    ) {
        crate::trace::record_compute_dispatch_rejected();
        crate::trace::trace_cmdlist_dispatch_rejected(reason);
        return;
    }
    rec.bind_bvh_telemetry_for_compute(
        &obj.state.rt_control,
        obj.state.bvh_telemetry(),
        &*obj.state.host,
        cmd,
    );
    let ts_slot = rec.begin_rt_dispatch_timestamp(
        &obj.state.rt_control,
        obj.state.rt_timestamps.as_ref(),
        &*obj.state.host,
        cmd,
    );
    let args = DispatchArgs::new(gx, gy, gz);
    let r = obj.state.host.dispatch(cmd, args);
    if let Some(slot) = ts_slot {
        rec.end_rt_dispatch_timestamp(
            slot,
            obj.state.rt_timestamps.as_ref(),
            &*obj.state.host,
            cmd,
            r.is_ok(),
            Some([gx, gy, gz]),
        );
    }
    match &r {
        Ok(()) => {
            if let Some(id) = rec.compute_pso_template_id {
                crate::pipeline_wait::stale_ran(id);
            }
            let active_sa = obj.state.shadow_arena().map(Arc::as_ref);
            pending_written.commit(&mut rec, active_sa);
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
                    [gx, gy, gz],
                    active_sa.map_or(0, super::shadow_arena::ShadowArenaOwner::live_slab_count),
                );
            }
            if obj.state.rt_control.diag_validate_enabled() {
                rec.harvest_traversal_roots_for_validate();
            }
            rec.push_replay_op(ReplayOpRef::Dispatch(args));
            rec.increment_active_segment_dispatch_count();
            let ordinal = crate::trace::record_compute_dispatch_with_ordinal();
            if crate::trace::d3d12_trace_enabled() {
                let info = rec.dispatch_diag_info(ordinal, gx, gy, gz);
                crate::trace::trace_cmdlist_dispatch_diag(&info);
            }
        }
        Err(e) => {
            crate::trace::record_compute_dispatch_rejected();
            crate::trace::trace_cmdlist_dispatch_rejected(
                crate::trace::classify_host_pipeline_error(e),
            );
        }
    }
    rec.record_err_for("Dispatch", r);
}

/// Dispatch helper for Xbox `DispatchX` (slot 80) carrying the caller's `flags` word.
pub(super) unsafe fn cmd_dispatch_with_flags(
    this: *mut c_void,
    x: u32,
    y: u32,
    z: u32,
    flags: u32,
) {
    // SAFETY: Caller passes a validated live command-list pointer.
    unsafe { cmd_dispatch_inner(this, x, y, z, Some(flags)) };
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_dispatch(this: *mut c_void, x: u32, y: u32, z: u32) {
    let _cost = crate::frame_cost::scope(crate::frame_cost::Category::Record);
    // SAFETY: Caller passes a valid command-list pointer or null (handled in `cmd_dispatch_inner`).
    unsafe { cmd_dispatch_inner(this, x, y, z, None) };
}
}
nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_ia_set_primitive_topology(
    this: *mut c_void,
    topology: D3D_PRIMITIVE_TOPOLOGY,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.raw_topology = topology;
    rec.topology = Some(
        if obj.state.is_xbox
            && topology == D3D_PRIMITIVE_TOPOLOGY_XBOX_RECTLIST
            && obj.state.host.features().rect_list
        {
            PrimitiveTopology::RectList
        } else {
            d3d_topology_to_gantry(topology)
        },
    );
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_rs_set_viewports(
    this: *mut c_void,
    num_viewports: u32,
    viewports: *const D3D12_VIEWPORT,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    // Zero counts are no-ops that ignore the pointer. Positive counts require a non-null,
    // aligned pointer within the public per-pipeline viewport bound and a slice-safe layout;
    // any violation is a whole-call no-op before any typed read, mutation, or host call.
    // SAFETY: Caller passes `num_viewports` valid `D3D12_VIEWPORT` structs when accepted.
    let Some(slice) = (unsafe { ffi_array(viewports, num_viewports, MAX_VIEWPORTS_PER_PIPELINE) })
    else {
        return;
    };
    let mut stack_vps = [const {
        Viewport {
            x: 0.0,
            y: 0.0,
            width: 0.0,
            height: 0.0,
            min_depth: 0.0,
            max_depth: 0.0,
        }
    }; MAX_VIEWPORTS_PER_PIPELINE as usize];
    let count = slice.len();
    for (dst, v) in stack_vps[..count].iter_mut().zip(slice.iter()) {
        *dst = Viewport {
            x: v.top_left_x,
            y: v.top_left_y,
            width: v.width,
            height: v.height,
            min_depth: v.min_depth,
            max_depth: v.max_depth,
        };
    }
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.viewports.clear();
    rec.viewports.extend_from_slice(&stack_vps[..count]);
    if let Some(seg) = rec.active_segment()
        && !seg.ended
        && seg.kind.allows_graphics()
        && let Some(cmd) = seg.id
    {
        rec.ensure_recording_epoch();
        let r = obj.state.host.set_viewports(cmd, &rec.viewports);
        if r.is_ok() {
            rec.push_current_viewports();
        } else {
            rec.record_err_for("RSSetViewports", r);
        }
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_rs_set_scissor_rects(
    this: *mut c_void,
    num_rects: u32,
    rects: *const D3D12_RECT,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    // Zero counts are no-ops that ignore the pointer. Positive counts require a non-null,
    // aligned pointer within the public per-pipeline scissor bound and a slice-safe layout;
    // any violation is a whole-call no-op before any typed read, mutation, or host call.
    // SAFETY: Caller passes `num_rects` valid `D3D12_RECT` structs when accepted.
    let Some(slice) = (unsafe { ffi_array(rects, num_rects, MAX_VIEWPORTS_PER_PIPELINE) }) else {
        return;
    };
    let mut stack_scs = [const {
        ScissorRect {
            x: 0,
            y: 0,
            width: 0,
            height: 0,
        }
    }; MAX_VIEWPORTS_PER_PIPELINE as usize];
    let count = slice.len();
    for (dst, r) in stack_scs[..count].iter_mut().zip(slice.iter()) {
        *dst = ScissorRect {
            x: r.left,
            y: r.top,
            width: r.right.saturating_sub(r.left).max(0) as u32,
            height: r.bottom.saturating_sub(r.top).max(0) as u32,
        };
    }
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.scissors.clear();
    rec.scissors.extend_from_slice(&stack_scs[..count]);
    if let Some(seg) = rec.active_segment()
        && !seg.ended
        && seg.kind.allows_graphics()
        && let Some(cmd) = seg.id
    {
        rec.ensure_recording_epoch();
        let r = rec.send_scissors(&*obj.state.host, cmd);
        rec.record_err_for("RSSetScissorRects", r);
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_om_set_blend_factor(this: *mut c_void, factor: *const [f32; 4]) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    // Public D3D12 contract: `BlendFactor == NULL` is valid and stores `{ 1, 1, 1, 1 }`.
    // Non-null pointers must be naturally aligned for `[f32; 4]` before dereferencing.
    let f = if factor.is_null() {
        [1.0; 4]
    } else {
        // SAFETY: Checked non-null; `ffi_read_aligned` verifies natural alignment before copying.
        let Some(f) = (unsafe { ffi_read_aligned(factor) }) else {
            return;
        };
        f
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.blend_factor = Some(f);
    if let Some(seg) = rec.active_segment()
        && !seg.ended
        && seg.kind.allows_graphics()
        && obj.state.host.features().blend_factor
        && let Some(cmd) = seg.id
    {
        rec.ensure_recording_epoch();
        if obj.state.host.set_blend_factor(cmd, f).is_ok() {
            rec.push_replay_op(ReplayOpRef::SetBlendFactor(f));
        }
    }
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_om_set_stencil_ref(this: *mut c_void, stencil_ref: u32) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.stencil_ref = Some(stencil_ref);
    if let Some(seg) = rec.active_segment()
        && !seg.ended
        && seg.kind.allows_graphics()
        && obj.state.host.features().stencil_reference
        && let Some(cmd) = seg.id
    {
        rec.ensure_recording_epoch();
        if obj
            .state
            .host
            .set_stencil_reference(cmd, stencil_ref)
            .is_ok()
        {
            rec.push_replay_op(ReplayOpRef::SetStencilReference(stencil_ref));
        }
    }
}
}

/// Whether the command list has been closed (brief recording-lock read, never held across a compile).
fn is_recording_closed(obj: &ID3D12GraphicsCommandList) -> bool {
    obj.state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .closed
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_set_pipeline_state(this: *mut c_void, pso_ptr: *mut c_void) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    // SAFETY: Valid `ID3D12PipelineState` pointer.
    let Some(pso) = (unsafe { ID3D12PipelineState::from_raw(pso_ptr) }) else {
        trace_cmdlist_set_pso_null(pso_ptr.is_null());
        return;
    };
    // Deferred host pipelines (Option B) compile here, at first bind, with NO command list
    // recording lock held: resolve what is needed under a brief lock, release it, then
    // materialize single-flight. The materializing thread never takes any recording lock, so
    // waiting on another thread's compile of the same template cannot form a lock cycle.
    // Prewarm workers use the very same single-flight path, so a bind racing a prewarm job
    // coalesces into one compile.
    let mut prepared_gfx = None;
    let mut prepared_mesh = None;
    let mut prepared_compute = None;
    let mut compiling = None;
    match &pso.state.kind {
        PipelineKind::Graphics(tmpl) => {
            let wanted_topo = {
                let rec = obj
                    .state
                    .recording
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                if rec.closed {
                    return;
                }
                rec.topology.unwrap_or(tmpl.base_topology)
            };
            prepared_gfx = Some(crate::pipeline_wait::variant_owned(
                tmpl,
                &obj.state.host,
                &obj.state.deferred_host_handle_reaper,
                wanted_topo,
            ));
        }
        PipelineKind::Mesh(mesh) => {
            if is_recording_closed(obj) {
                return;
            }
            prepared_mesh = Some(crate::pipeline_wait::mesh(
                mesh,
                &obj.state.host,
                &obj.state.deferred_host_handle_reaper,
            ));
        }
        PipelineKind::Compute(tmpl) => {
            if is_recording_closed(obj) {
                return;
            }
            let (prepared, job) = crate::pipeline_wait::compute(
                tmpl,
                &obj.state.host,
                &obj.state.deferred_host_handle_reaper,
            );
            prepared_compute = Some(prepared);
            compiling = job.and_then(|job| {
                // SAFETY: `pso_ptr` is the live pipeline state of this call.
                let pso = unsafe { ComPtr::from_raw_addref(pso_ptr.cast()) }?;
                Some(PendingCompute {
                    pso: HeldPso(pso),
                    template: Arc::clone(tmpl),
                    job,
                })
            });
        }
        PipelineKind::Unavailable(_) => {}
    }
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if !rec.closed {
        rec.note_bound_identity(&pso.state);
        let compute = matches!(
            &pso.state.kind,
            PipelineKind::Compute(_)
                | PipelineKind::Unavailable(crate::pipeline::UnavailablePsoInfo {
                    stage: PsoTraceStage::Compute,
                    ..
                })
        );
        rec.note_compiling(compute, compiling);
    }
    match &pso.state.kind {
        PipelineKind::Compute(tmpl) => {
            if rec.closed {
                return;
            }
            // Consume the prepared materialization result BEFORE touching the segment so a
            // failure is always counted and latched, even when no segment can be opened.
            let owned = match prepared_compute.take() {
                Some(Ok(owned)) => owned,
                Some(Err(e)) => {
                    // Windows-origin: fail closed (latch the recording error). Xbox-origin: skipped
                    // `Unavailable` PSO, no `Close` error. Both drop the previous compute
                    // binding so no later `Dispatch` can run a stale pipeline. Never bind a
                    // placeholder pipeline.
                    rec.fail_deferred_compute_bind(e);
                    return;
                }
                None => return,
            };
            let id = owned.id();
            if let Some(cmd) = rec.ensure_segment_kind(&*obj.state.host, CommandListKind::Compute) {
                if rec.host_bound_compute_pso != Some(id)
                    || rec.host_active_phase
                        != Some(super::recording::HostActivePhase::Compute)
                {
                    let r = obj.state.host.bind_compute_pipeline(cmd, id);
                    if r.is_err() {
                        rec.record_err_for("SetPipelineState", r);
                        return;
                    }
                    rec.push_replay_op(ReplayOpRef::BindComputePipeline(id));
                    rec.host_bound_compute_pso = Some(id);
                    rec.host_active_phase = Some(super::recording::HostActivePhase::Compute);
                }
            }
            tmpl.note_bound();
            rec.unavailable_compute_pso = None;
            rec.compute_pso_template_id = Some(tmpl.id());
            // Resolved (translated) metadata is bound together with the host pipeline: a deferred
            // compute PSO's workgroup size and BDA/PSB guard flags come from its single-flight
            // translation, which completed before `prepared_compute` could succeed, never from
            // construction-time placeholders.
            let meta = pso.state.compute_meta();
            rec.compute_root.sync_pso_params(&pso.state.root_params);
            rec.compute_workgroup_size = meta.workgroup_size;
            rec.compute_pso_uses_unrooted_bda = meta.uses_unrooted_bda;
            rec.compute_pso_uses_directly_indexed_heap = pso.state.uses_directly_indexed_heap();
            rec.compute_pso_uses_va_translated_bda = meta.uses_va_translated_bda;
            rec.binds_va_pipeline |= meta.uses_va_translated_bda;
            rec.compute_pso_uses_bvh_software_traversal = meta.uses_bvh_software_traversal;
            rec.compute_pso_shader_digest = pso.state.compute_shader_digest();
            rec.label_compute_pipeline_for_timing(id);
            crate::frame_inspect::record_compute_pso_digest_if_enabled(
                &obj.state.host,
                id,
                rec.compute_pso_shader_digest,
            );
            rec.compute_pso_va_table_root_param = meta.va_table_root_param;
            rec.compute_pso_bvh_telemetry_root_param = meta.bvh_telemetry_root_param;
            rec.compute_pso_uses_unguarded_psb_bitcast = meta.uses_unguarded_psb_bitcast;
            rec.compute_pso_uses_guarded_mutating_psb_bitcast =
                meta.uses_guarded_mutating_psb_bitcast;
            rec.compute_pso_uses_unbounded_psb_bitcast = meta.uses_unbounded_psb_bitcast;
            rec.compute_pso_mutating_root_param_mask = meta.mutating_root_param_mask;
            rec.compute_pso_mutating_unknown_root = meta.mutating_unknown_root;
            rec.compute_pso_mutating_va_translated = meta.mutating_va_translated;
            let changed = rec.compute_pso.as_ref().map(|p| p.id()) != Some(id);
            if changed {
                rec.compute_pso_mutating_root_const_va_pairs =
                    pso.state.compute_mutating_root_const_va_pairs();
                rec.compute_pso_mutating_root_const_shifted_vas =
                    pso.state.compute_mutating_root_const_shifted_vas();
                rec.compute_pso_mutating_indirect_va_descs =
                    pso.state.compute_mutating_indirect_va_descs();
                rec.compute_pso = Some(Arc::clone(&owned));
                rec.compute_root.mark_all_dirty();
                rec.bound_va_table_state = None;
            }
            rec.retain_compute_pipeline(&owned);
            if let Some(rs_owner) = pso.state.owned_root_signature.as_ref() {
                rec.retain_root_signature(rs_owner);
            }
            // A deferred template's effective (possibly inline-sampler augmented) root signature
            // only exists after translation; keep it alive for this list as well.
            if let Some(rs_owner) = tmpl.effective_root_signature_owner()
                && !pso
                    .state
                    .owned_root_signature
                    .as_ref()
                    .is_some_and(|base| Arc::ptr_eq(base, &rs_owner))
            {
                rec.retain_root_signature(&rs_owner);
            }
        }
        PipelineKind::Graphics(tmpl) => {
            if rec.closed {
                return;
            }
            let pso_changed = !matches!(
                rec.graphics_pso.as_ref(),
                Some(BoundGraphicsPso::Vertex(cur)) if Arc::ptr_eq(cur, tmpl)
            );
            // Consume the prepared materialization result BEFORE touching the segment so a
            // failure is always counted and latched, even when no segment can be opened.
            let pipe_id = match prepared_gfx.take() {
                Some(Ok(owned)) => owned.id(),
                Some(Err(e)) => {
                    // Windows-origin: fail closed (latch the recording error that surfaces at
                    // `Close`). Xbox-origin: degrade to a skipped `Unavailable` PSO like the
                    // eager path (no `Close` error). Both drop the previous PSO binding so a
                    // draw can never run a stale pipeline; never bind a placeholder pipeline.
                    // The fresh failure was already counted and traced by the template.
                    rec.fail_deferred_graphics_bind(PsoTraceStage::Vertex, e);
                    return;
                }
                None => return,
            };
            // A new segment binds what is bound. The outgoing pipeline is not bound to it: a
            // variant of it that is not compiled yet would be waited for, for nothing.
            if pso_changed {
                rec.graphics_pso = None;
            }
            if let Some(cmd) = rec.ensure_segment_kind(&*obj.state.host, CommandListKind::Graphics)
            {
                tmpl.note_bound();
                let variant_changed = rec.bound_graphics_variant != Some(pipe_id);
                let phase_changed =
                    rec.host_active_phase != Some(super::recording::HostActivePhase::Graphics);
                if pso_changed || variant_changed || phase_changed {
                    let r = obj.state.host.bind_graphics_pipeline(cmd, pipe_id);
                    if r.is_err() {
                        rec.record_err_for("SetPipelineState", r);
                        return;
                    }
                    rec.push_replay_op(ReplayOpRef::BindGraphicsPipeline(pipe_id));
                    rec.bound_graphics_variant = Some(pipe_id);
                    rec.host_active_phase = Some(super::recording::HostActivePhase::Graphics);
                    if pso_changed || variant_changed {
                        rec.graphics_root.mark_all_dirty();
                    }
                }
            } else if pso_changed {
                // Deferred bind (no active segment yet, e.g. segment creation failed):
                // clear cached variant so the next segment rebinds this template.
                rec.bound_graphics_variant = None;
                rec.graphics_root.mark_all_dirty();
            }
            rec.unavailable_graphics_pso = None;
            rec.graphics_root.sync_pso_params(&pso.state.root_params);
            // Resolved (translated) guard flags are bound together with the host pipeline: a
            // deferred graphics PSO's flags come from its single-flight translation, which
            // completed before `prepared_gfx` could succeed, never from construction-time
            // placeholders.
            let guard_meta = pso.state.graphics_guard_flags();
            rec.graphics_pso_uses_unrooted_bda = guard_meta.uses_unrooted_bda;
            rec.graphics_pso_uses_directly_indexed_heap = pso.state.uses_directly_indexed_heap();
            rec.graphics_pso_uses_va_translated_bda = false;
            rec.graphics_pso_va_table_root_param = None;
            rec.graphics_pso_uses_unguarded_psb_bitcast = guard_meta.uses_unguarded_psb_bitcast;
            rec.graphics_pso_uses_guarded_mutating_psb_bitcast =
                guard_meta.uses_guarded_mutating_psb_bitcast;
            rec.graphics_pso_uses_unbounded_psb_bitcast = guard_meta.uses_unbounded_psb_bitcast;
            rec.graphics_pso_mutating_root_param_mask = guard_meta.mutating_root_param_mask;
            rec.graphics_pso_mutating_unknown_root = guard_meta.mutating_unknown_root;
            rec.graphics_pso_mutating_va_translated = guard_meta.mutating_va_translated;
            if pso_changed {
                rec.graphics_pso = Some(BoundGraphicsPso::Vertex(Arc::clone(tmpl)));
                rec.bound_va_table_state = None;
            }
            rec.retain_graphics_pipeline(tmpl);
            if let Some(rs_owner) = pso.state.owned_root_signature.as_ref() {
                rec.retain_root_signature(rs_owner);
            }
            // A deferred template's effective (possibly inline-sampler augmented) root signature
            // only exists after translation; keep it alive for this list as well.
            if let Some(rs_owner) = tmpl.effective_root_signature_owner()
                && !pso
                    .state
                    .owned_root_signature
                    .as_ref()
                    .is_some_and(|base| Arc::ptr_eq(base, &rs_owner))
            {
                rec.retain_root_signature(&rs_owner);
            }
        }
        PipelineKind::Mesh(mesh) => {
            if rec.closed {
                return;
            }
            crate::trace::record_mesh_pso_bind();
            // Consume the prepared materialization result BEFORE touching the segment so a
            // failure is always counted and latched, even when no segment can be opened.
            let pipe_id = match prepared_mesh.take() {
                Some(Ok(owned)) => owned.id(),
                Some(Err(e)) => {
                    // Windows-origin: fail closed (latch the recording error). Xbox-origin:
                    // skipped `Unavailable` PSO, no `Close` error. Both drop the previous
                    // graphics binding so no draw (including `DispatchMesh` and its indirect
                    // form) can run a stale pipeline. Never bind a placeholder pipeline.
                    rec.fail_deferred_graphics_bind(PsoTraceStage::Mesh, e);
                    return;
                }
                None => return,
            };
            mesh.note_bound();
            let pso_changed = !matches!(
                rec.graphics_pso.as_ref(),
                Some(BoundGraphicsPso::Mesh(cur)) if Arc::ptr_eq(cur, mesh)
            );
            // As above: the outgoing pipeline is not bound to a new segment.
            if pso_changed {
                rec.graphics_pso = None;
            }
            if let Some(cmd) = rec.ensure_segment_kind(&*obj.state.host, CommandListKind::Graphics)
            {
                let variant_changed = rec.bound_graphics_variant != Some(pipe_id);
                let phase_changed =
                    rec.host_active_phase != Some(super::recording::HostActivePhase::Graphics);
                if pso_changed || variant_changed || phase_changed {
                    let r = obj.state.host.bind_graphics_pipeline(cmd, pipe_id);
                    if r.is_err() {
                        rec.record_err_for("SetPipelineState", r);
                        return;
                    }
                    rec.push_replay_op(ReplayOpRef::BindGraphicsPipeline(pipe_id));
                    rec.bound_graphics_variant = Some(pipe_id);
                    rec.host_active_phase = Some(super::recording::HostActivePhase::Graphics);
                    if pso_changed || variant_changed {
                        rec.graphics_root.mark_all_dirty();
                    }
                }
            } else if pso_changed {
                rec.bound_graphics_variant = None;
                rec.graphics_root.mark_all_dirty();
            }
            rec.unavailable_graphics_pso = None;
            rec.graphics_root.sync_pso_params(&pso.state.root_params);
            // Resolved (translated) guard flags are bound together with the host pipeline: a
            // deferred mesh PSO's flags come from its single-flight translation, which completed
            // before `prepared_mesh` could succeed, never from construction-time placeholders.
            let guard_meta = pso.state.graphics_guard_flags();
            let va_meta = pso.state.mesh_va_table_meta();
            rec.graphics_pso_uses_unrooted_bda = guard_meta.uses_unrooted_bda;
            rec.graphics_pso_uses_directly_indexed_heap = pso.state.uses_directly_indexed_heap();
            rec.graphics_pso_uses_va_translated_bda = va_meta.uses_va_translated_bda;
            rec.binds_va_pipeline |= va_meta.uses_va_translated_bda;
            rec.graphics_pso_va_table_root_param = va_meta.va_table_root_param;
            rec.graphics_pso_uses_unguarded_psb_bitcast = guard_meta.uses_unguarded_psb_bitcast;
            rec.graphics_pso_uses_guarded_mutating_psb_bitcast =
                guard_meta.uses_guarded_mutating_psb_bitcast;
            rec.graphics_pso_uses_unbounded_psb_bitcast = guard_meta.uses_unbounded_psb_bitcast;
            rec.graphics_pso_mutating_root_param_mask = guard_meta.mutating_root_param_mask;
            rec.graphics_pso_mutating_unknown_root = guard_meta.mutating_unknown_root;
            rec.graphics_pso_mutating_va_translated = guard_meta.mutating_va_translated;
            if pso_changed {
                rec.graphics_pso = Some(BoundGraphicsPso::Mesh(Arc::clone(mesh)));
                rec.bound_va_table_state = None;
            }
            rec.retain_mesh_pipeline(mesh);
            if let Some(rs_owner) = pso.state.owned_root_signature.as_ref() {
                rec.retain_root_signature(rs_owner);
            }
            // A deferred template's effective (possibly inline-sampler augmented) root signature
            // only exists after translation; keep it alive for this list as well.
            if let Some(rs_owner) = mesh.effective_root_signature_owner()
                && !pso
                    .state
                    .owned_root_signature
                    .as_ref()
                    .is_some_and(|base| Arc::ptr_eq(base, &rs_owner))
            {
                rec.retain_root_signature(&rs_owner);
            }
        }
        PipelineKind::Unavailable(info) => match info.stage {
            PsoTraceStage::Compute => rec.apply_unavailable_pso(*info),
            PsoTraceStage::Vertex | PsoTraceStage::Pixel | PsoTraceStage::Mesh => {
                if info.stage == PsoTraceStage::Mesh {
                    crate::trace::record_mesh_pso_bind();
                }
                rec.apply_unavailable_pso(*info);
            }
        },
    }
}
}
fn resolve_cmdlist_buffer(
    state: &CommandListState,
    op: &'static str,
    buffer_location: u64,
    size_in_bytes: u32,
) -> Option<(BufferId, u64)> {
    let required = u64::from(size_in_bytes);
    let min_span = required.max(1);
    if let Some((buf, off, rem)) = state
        .buffer_addrs
        .resolve_covering(buffer_location, min_span)
        && rem >= required
    {
        return Some((buf, off));
    }
    if state.is_xbox {
        let res = match state.uma_importer.as_ref() {
            Some(importer) => importer.resolve_or_auto_import_buffer(buffer_location, min_span),
            None => Err(if state.buffer_addrs.resolve(buffer_location).is_some() {
                "span_exceeds_buffer"
            } else if buffer_location == 0 {
                "zero_va"
            } else {
                "unmapped_va"
            }),
        };
        match res {
            Ok((buf, off, rem)) if rem >= required => return Some((buf, off)),
            Ok(_) => {
                trace_va_translate_miss_with_span(op, "span_exceeds_buffer", min_span);
            }
            Err(reason) => {
                trace_va_translate_miss_with_span(op, reason, min_span);
            }
        }
    } else if state.buffer_addrs.resolve(buffer_location).is_some() {
        trace_va_translate_miss_with_span(op, "span_exceeds_buffer", min_span);
    }
    None
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_ia_set_index_buffer(
    this: *mut c_void,
    view: *const D3D12_INDEX_BUFFER_VIEW,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    if view.is_null() {
        let mut rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        rec.index_buffer = None;
        rec.guest_index_buffer = None;
        rec.last_ia_shadow_generation = 0;
        crate::trace::trace_cmdlist_ia_set_index_buffer(false, 0, false);
        return;
    }
    // Reject misaligned non-null view pointers before dereferencing or mutating state.
    // SAFETY: `ffi_read_aligned` verifies natural alignment before copying the view once.
    let Some(v) = (unsafe { ffi_read_aligned(view) }) else {
        crate::trace::trace_cmdlist_ia_set_index_buffer(true, 0, false);
        return;
    };
    let Some(format) = dxgi_to_index_format(v.format) else {
        trace_va_translate_miss_with_span(
            "IASetIndexBuffer",
            "unsupported_index_format",
            u64::from(v.size_in_bytes),
        );
        crate::trace::trace_cmdlist_ia_set_index_buffer(true, v.format, false);
        return;
    };
    // Before the lookup: what is found has to outlast it until it is recorded.
    let epoch = EpochForLookup::take(obj);
    let Some((buffer, offset)) = resolve_cmdlist_buffer(
        &obj.state,
        "IASetIndexBuffer",
        v.buffer_location,
        v.size_in_bytes,
    ) else {
        crate::trace::trace_cmdlist_ia_set_index_buffer(true, v.format, false);
        return;
    };
    let ib_view = IndexBufferView {
        buffer,
        offset,
        size: u64::from(v.size_in_bytes),
        format,
    };
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.index_buffer = Some(ib_view);
    rec.guest_index_buffer = Some((ib_view, v));
    rec.last_ia_shadow_generation = 0;
    rec.ensure_recording_epoch();
    epoch.keep();
    if let Some(seg) = rec.active_segment()
        && !seg.ended
        && seg.kind.allows_graphics()
        && let Some(cmd) = seg.id
    {
        let r = obj.state.host.set_index_buffer(cmd, ib_view);
        rec.record_op(r, ReplayOpRef::SetIndexBuffer(ib_view));
    }
    crate::trace::trace_cmdlist_ia_set_index_buffer(true, v.format, true);
}
}

/// Replace vertex-buffer slots in a normalized, non-overlapping, sorted list of contiguous
/// `(first_slot, views)` runs. `updates[i]` is for slot `start_slot + i`; a slot without a view
/// keeps its binding.
fn apply_vertex_buffer_slot_updates(
    runs: &mut Vec<(u32, Vec<VertexBufferView>)>,
    start_slot: u32,
    updates: &[Option<VertexBufferView>],
) {
    let mut by_slot: std::collections::BTreeMap<u32, VertexBufferView> =
        std::collections::BTreeMap::new();
    for (first, views) in runs.drain(..) {
        for (i, view) in views.into_iter().enumerate() {
            if let Some(slot) = first.checked_add(i as u32) {
                by_slot.insert(slot, view);
            }
        }
    }
    for (i, update) in updates.iter().enumerate() {
        let Some(slot) = start_slot.checked_add(i as u32) else {
            break;
        };
        if let Some(view) = update {
            by_slot.insert(slot, *view);
        }
    }
    let mut cur_start: Option<u32> = None;
    let mut cur_views: Vec<VertexBufferView> = Vec::new();
    for (slot, view) in by_slot {
        match cur_start {
            Some(start) if start.checked_add(cur_views.len() as u32) == Some(slot) => {
                cur_views.push(view);
            }
            Some(start) => {
                runs.push((start, std::mem::take(&mut cur_views)));
                cur_start = Some(slot);
                cur_views.push(view);
            }
            None => {
                cur_start = Some(slot);
                cur_views.push(view);
            }
        }
    }
    if let Some(start) = cur_start {
        runs.push((start, cur_views));
    }
}

/// Extract maximal contiguous runs of bound vertex-buffer views from an update slice.
fn contiguous_bound_vb_runs(
    start_slot: u32,
    updates: &[Option<VertexBufferView>],
) -> Vec<(u32, Vec<VertexBufferView>)> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < updates.len() {
        if updates[i].is_none() {
            i += 1;
            continue;
        }
        let run_start = start_slot + i as u32;
        let mut run = Vec::new();
        while i < updates.len()
            && let Some(view) = updates[i]
        {
            run.push(view);
            i += 1;
        }
        out.push((run_start, run));
    }
    out
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_ia_set_vertex_buffers(
    this: *mut c_void,
    start_slot: u32,
    num_views: u32,
    views: *const D3D12_VERTEX_BUFFER_VIEW,
) {
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        return;
    };
    if num_views == 0 {
        // Zero views is a no-op that does not clear bindings and ignores the pointer.
        crate::trace::trace_cmdlist_ia_set_vertex_buffers(start_slot, 0, 0);
        return;
    }
    let Some(end_slot) = start_slot.checked_add(num_views) else {
        crate::trace::trace_cmdlist_ia_set_vertex_buffers(start_slot, num_views, 0);
        return;
    };
    if end_slot > MAX_VERTEX_BUFFER_SLOTS {
        crate::trace::trace_cmdlist_ia_set_vertex_buffers(start_slot, num_views, 0);
        return;
    }
    // Public D3D12: `pViews == NULL` unbinds `[StartSlot, StartSlot + NumViews)`, and so does a
    // view of no size. The host has no unbind, and a draw that reads an unbound slot fails its
    // whole list, so such slots keep the bindings they have. They are counted.
    if views.is_null() {
        let rec = obj
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if (start_slot..end_slot).any(|slot| rec.guest_vertex_buffers.contains_key(&slot)) {
            crate::trace::record_ia_vertex_buffer_unbind_unsupported();
            crate::trace::trace_ia_vertex_buffer_unbind_unsupported(start_slot, num_views);
        }
        crate::trace::trace_cmdlist_ia_set_vertex_buffers(start_slot, num_views, 0);
        return;
    }
    // Local validity uses the public D3D12 bound (32 slots): non-null pointers require natural
    // alignment and a slice-safe layout; otherwise the call is a whole-call no-op before any
    // typed read, address resolution, mutation, or host call. A D3D12-valid-shaped request above
    // the host's smaller `features().max_vertex_buffers` is still forwarded so the host's
    // existing OutOfRange error is recorded exactly as before.
    // SAFETY: Caller passes `num_views` valid `D3D12_VERTEX_BUFFER_VIEW` structs when accepted.
    let Some(slice) = (unsafe { ffi_array(views, num_views, MAX_VERTEX_BUFFER_SLOTS) }) else {
        crate::trace::trace_cmdlist_ia_set_vertex_buffers(start_slot, num_views, 0);
        return;
    };
    let mut updates: [Option<(VertexBufferView, D3D12_VERTEX_BUFFER_VIEW)>;
        MAX_VERTEX_BUFFER_SLOTS as usize] = [None; MAX_VERTEX_BUFFER_SLOTS as usize];
    let mut host_updates: [Option<VertexBufferView>; MAX_VERTEX_BUFFER_SLOTS as usize] =
        [None; MAX_VERTEX_BUFFER_SLOTS as usize];
    let slice_len = slice.len();
    let mut resolved_count = 0u32;
    // Before the lookups: what is found has to outlast them until it is recorded.
    let epoch = EpochForLookup::take(obj);
    for (idx, &v) in slice.iter().enumerate() {
        if v.size_in_bytes == 0 {
            continue;
        }
        let Some((buffer, offset)) = resolve_cmdlist_buffer(
            &obj.state,
            "IASetVertexBuffers",
            v.buffer_location,
            v.size_in_bytes,
        ) else {
            crate::trace::trace_cmdlist_ia_set_vertex_buffers(
                start_slot,
                num_views,
                resolved_count,
            );
            return;
        };
        resolved_count += 1;
        let host_vb = VertexBufferView {
            buffer,
            offset,
            stride: v.stride_in_bytes,
            size: u64::from(v.size_in_bytes),
        };
        updates[idx] = Some((host_vb, v));
        host_updates[idx] = Some(host_vb);
    }
    let bound_runs = contiguous_bound_vb_runs(start_slot, &host_updates[..slice_len]);
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    apply_vertex_buffer_slot_updates(
        &mut rec.vertex_buffers,
        start_slot,
        &host_updates[..slice_len],
    );
    let mut left_bound = false;
    for (idx, entry) in updates[..slice_len].iter().enumerate() {
        let slot = start_slot + idx as u32;
        match entry {
            Some((host_vb, guest_vb)) => {
                rec.guest_vertex_buffers.insert(slot, (*host_vb, *guest_vb));
            }
            None => left_bound |= rec.guest_vertex_buffers.contains_key(&slot),
        }
    }
    if left_bound {
        crate::trace::record_ia_vertex_buffer_unbind_unsupported();
        crate::trace::trace_ia_vertex_buffer_unbind_unsupported(start_slot, num_views);
    }
    rec.last_ia_shadow_generation = 0;
    if !bound_runs.is_empty() {
        rec.ensure_recording_epoch();
        epoch.keep();
    }
    if let Some(seg) = rec.active_segment()
        && !seg.ended
        && seg.kind.allows_graphics()
        && let Some(cmd) = seg.id
    {
        for (run_start, run_views) in bound_runs {
            let r = obj.state.host.set_vertex_buffers(cmd, run_start, &run_views);
            rec.record_op(
                r,
                ReplayOpRef::SetVertexBuffers {
                    first_slot: run_start,
                    views: &run_views,
                },
            );
        }
    }
    crate::trace::trace_cmdlist_ia_set_vertex_buffers(start_slot, num_views, resolved_count);
}
}

nyxia_guest_fn! {
pub(super) unsafe extern "win64" fn cmd_om_set_render_targets(
    this: *mut c_void,
    num_rtvs: u32,
    rtv_descriptors: *const D3D12_CPU_DESCRIPTOR_HANDLE,
    rts_single_handle_to_descriptor_range: i32,
    dsv_descriptor: *const D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    let single_range = rts_single_handle_to_descriptor_range != 0;
    let has_dsv_ptr = !dsv_descriptor.is_null();
    // SAFETY: Valid command list pointer.
    let Some(obj) = (unsafe { ID3D12GraphicsCommandList::from_raw(this) }) else {
        crate::trace::trace_cmdlist_rt_rejected(
            "OMSetRenderTargets",
            "null_this",
            num_rtvs,
            single_range,
            has_dsv_ptr,
        );
        return;
    };
    // Validate every RTV/DSV handle and the aggregate RTV array pointer before taking the
    // recording lock, so invalid calls are whole-call no-ops preserving prior bindings.
    if num_rtvs > 8 {
        crate::trace::trace_cmdlist_rt_rejected(
            "OMSetRenderTargets",
            "num_rtvs_oob",
            num_rtvs,
            single_range,
            has_dsv_ptr,
        );
        return;
    }
    let mut raw_rtvs: [Option<TextureViewId>; 8] = [None; 8];
    let mut raw_rtv_len = 0usize;
    let mut rtv0_dims: Option<(u32, u32)> = None;
    let mut rtv0_tex_id: Option<TextureId> = None;
    let mut targets: [(TextureId, u32); 9] = [(TextureId::new(0, 0), 0); 9];
    let mut target_len = 0usize;
    if num_rtvs > 0 {
        if rtv_descriptors.is_null() {
            crate::trace::trace_cmdlist_rt_rejected(
                "OMSetRenderTargets",
                "null_rtv_ptr",
                num_rtvs,
                single_range,
                has_dsv_ptr,
            );
            return;
        }
        if single_range {
            // SAFETY: Single contiguous descriptor handle.
            let base = unsafe { std::ptr::read_unaligned(rtv_descriptors) };
            let Some(resolved) = obj.state.descriptors.resolve_cpu_handle(base) else {
                let reason = if base.ptr == 0 {
                    "rtv_zero_handle"
                } else {
                    "rtv_unresolved"
                };
                crate::trace::trace_cmdlist_rt_rejected(
                    "OMSetRenderTargets",
                    reason,
                    num_rtvs,
                    single_range,
                    has_dsv_ptr,
                );
                return;
            };
            if resolved.entry.desc.ty != D3D12_DESCRIPTOR_HEAP_TYPE_RTV {
                crate::trace::trace_cmdlist_rt_rejected(
                    "OMSetRenderTargets",
                    "rtv_wrong_heap",
                    num_rtvs,
                    single_range,
                    has_dsv_ptr,
                );
                return;
            }
            let slots = resolved
                .entry
                .slots
                .read()
                .unwrap_or_else(|p| p.into_inner());
            for i in 0..num_rtvs {
                let Some(slot_index) = resolved.slot.checked_add(i) else {
                    crate::trace::trace_cmdlist_rt_rejected(
                        "OMSetRenderTargets",
                        "rtv_slot_oob",
                        num_rtvs,
                        single_range,
                        has_dsv_ptr,
                    );
                    return;
                };
                if slot_index >= resolved.entry.desc.num_descriptors {
                    crate::trace::trace_cmdlist_rt_rejected(
                        "OMSetRenderTargets",
                        "rtv_slot_oob",
                        num_rtvs,
                        single_range,
                        has_dsv_ptr,
                    );
                    return;
                }
                match slots.get(slot_index as usize) {
                    Some(CpuDescriptorSlot::Rtv {
                        view,
                        texture,
                        width,
                        height,
                        mip,
                        ..
                    }) => {
                        if rtv0_dims.is_none() {
                            rtv0_dims = Some((*width, *height));
                            rtv0_tex_id = Some(*texture);
                        }
                        raw_rtvs[raw_rtv_len] = Some(*view);
                        raw_rtv_len += 1;
                        targets[target_len] = (*texture, *mip);
                        target_len += 1;
                    }
                    Some(CpuDescriptorSlot::NullRtv) => {
                        raw_rtvs[raw_rtv_len] = None;
                        raw_rtv_len += 1;
                    }
                    _ => {
                        crate::trace::trace_cmdlist_rt_rejected(
                            "OMSetRenderTargets",
                            "rtv_slot_empty",
                            num_rtvs,
                            single_range,
                            has_dsv_ptr,
                        );
                        return;
                    }
                }
            }
        } else {
            // Reject a misaligned non-null array pointer before reading any typed handle.
            if !(rtv_descriptors as usize).is_multiple_of(align_of::<D3D12_CPU_DESCRIPTOR_HANDLE>())
            {
                crate::trace::trace_cmdlist_rt_rejected(
                    "OMSetRenderTargets",
                    "unaligned_rtv_ptr",
                    num_rtvs,
                    single_range,
                    has_dsv_ptr,
                );
                return;
            }
            for index in 0..num_rtvs as usize {
                // SAFETY: `rtv_descriptors` was checked non-null and aligned, and
                // `num_rtvs` is bounded by the public maximum of 8 handles.
                let h = unsafe { *rtv_descriptors.add(index) };
                let Some(resolved) = obj.state.descriptors.resolve_cpu_handle(h) else {
                    let reason = if h.ptr == 0 {
                        "rtv_zero_handle"
                    } else {
                        "rtv_unresolved"
                    };
                    crate::trace::trace_cmdlist_rt_rejected(
                        "OMSetRenderTargets",
                        reason,
                        num_rtvs,
                        single_range,
                        has_dsv_ptr,
                    );
                    return;
                };
                if resolved.entry.desc.ty != D3D12_DESCRIPTOR_HEAP_TYPE_RTV {
                    crate::trace::trace_cmdlist_rt_rejected(
                        "OMSetRenderTargets",
                        "rtv_wrong_heap",
                        num_rtvs,
                        single_range,
                        has_dsv_ptr,
                    );
                    return;
                }
                let slots = resolved
                    .entry
                    .slots
                    .read()
                    .unwrap_or_else(|p| p.into_inner());
                match slots.get(resolved.slot as usize) {
                    Some(CpuDescriptorSlot::Rtv {
                        view,
                        texture,
                        width,
                        height,
                        mip,
                        ..
                    }) => {
                        if rtv0_dims.is_none() {
                            rtv0_dims = Some((*width, *height));
                            rtv0_tex_id = Some(*texture);
                        }
                        raw_rtvs[raw_rtv_len] = Some(*view);
                        raw_rtv_len += 1;
                        targets[target_len] = (*texture, *mip);
                        target_len += 1;
                    }
                    Some(CpuDescriptorSlot::NullRtv) => {
                        raw_rtvs[raw_rtv_len] = None;
                        raw_rtv_len += 1;
                    }
                    _ => {
                        crate::trace::trace_cmdlist_rt_rejected(
                            "OMSetRenderTargets",
                            "rtv_slot_empty",
                            num_rtvs,
                            single_range,
                            has_dsv_ptr,
                        );
                        return;
                    }
                }
            }
        }
    }

    // Trailing null slots bind nothing. A null slot before a bound one needs a pipeline with a
    // hole, which cannot be created yet: such a call is ignored, and counted, rather than
    // failing the list at its first draw.
    while raw_rtv_len > 0 && raw_rtvs[raw_rtv_len - 1].is_none() {
        raw_rtv_len -= 1;
    }
    if raw_rtvs[..raw_rtv_len].iter().any(Option::is_none) {
        crate::trace::record_sparse_render_target_unsupported();
        crate::trace::trace_sparse_render_target_unsupported(raw_rtv_len);
        return;
    }
    let dsv_info = if dsv_descriptor.is_null() {
        None
    } else {
        // SAFETY: Checked non-null.
        let h = unsafe { std::ptr::read_unaligned(dsv_descriptor) };
        let Some(resolved) = obj.state.descriptors.resolve_cpu_handle(h) else {
            let reason = if h.ptr == 0 {
                "dsv_zero_handle"
            } else {
                "dsv_unresolved"
            };
            crate::trace::trace_cmdlist_rt_rejected(
                "OMSetRenderTargets",
                reason,
                num_rtvs,
                single_range,
                has_dsv_ptr,
            );
            return;
        };
        if resolved.entry.desc.ty != D3D12_DESCRIPTOR_HEAP_TYPE_DSV {
            crate::trace::trace_cmdlist_rt_rejected(
                "OMSetRenderTargets",
                "dsv_wrong_heap",
                num_rtvs,
                single_range,
                has_dsv_ptr,
            );
            return;
        }
        let slots = resolved
            .entry
            .slots
            .read()
            .unwrap_or_else(|p| p.into_inner());
        match slots.get(resolved.slot as usize) {
            Some(CpuDescriptorSlot::Dsv {
                view,
                texture,
                mip,
                base_layer,
                layer_count,
                res_dxgi_fmt,
                res_flags,
                ..
            }) => Some((
                *view,
                *texture,
                *mip,
                *base_layer,
                *layer_count,
                *res_dxgi_fmt,
                *res_flags,
            )),
            Some(CpuDescriptorSlot::NullDsv) => None,
            _ => {
                crate::trace::trace_cmdlist_rt_rejected(
                    "OMSetRenderTargets",
                    "dsv_slot_empty",
                    num_rtvs,
                    single_range,
                    has_dsv_ptr,
                );
                return;
            }
        }
    };

    if let Some((_, texture, mip, ..)) = dsv_info {
        targets[target_len] = (texture, mip);
        target_len += 1;
    }
    let common_area = super::recording::common_area(&*obj.state.host, &targets[..target_len]);
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.end_pass_if_active(&*obj.state.host);
    if let Some((_, texture, mip, base_layer, layer_count, res_dxgi_fmt, res_flags)) = dsv_info {
        let dual = obj
            .state
            .dual_depth_uav_textures
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(&texture)
            .cloned();
        if let Some(dual) = dual {
            if let Some(cmd) = rec.active_segment_id_pinned(&*obj.state.host) {
                let dummy_desc = D3D12_RESOURCE_DESC {
                    format: res_dxgi_fmt,
                    flags: res_flags,
                    ..Default::default()
                };
                sync_dual_range_storage_to_depth(
                    &*obj.state.host,
                    &mut rec,
                    cmd,
                    &dual,
                    "OMSetRenderTargets",
                    &dummy_desc,
                    mip,
                    1,
                    base_layer,
                    layer_count,
                    Some(ResourceState::DepthStencilWrite),
                    None,
                );
                mark_dual_range_dirty(
                    &dual,
                    mip,
                    1,
                    base_layer,
                    layer_count,
                    DirtyState::DepthDirty,
                    Some(ResourceState::DepthStencilWrite),
                    None,
                );
            }
        }
    }
    rec.bound_rtvs.clear();
    rec.bound_rtvs
        .extend(raw_rtvs[..raw_rtv_len].iter().copied().flatten());
    rec.bound_rtv0_dims = rtv0_dims;
    rec.bound_common_area = common_area;
    rec.bound_rtv0_tex_id = rtv0_tex_id;
    rec.bound_dsv = dsv_info.map(|(view, ..)| view);
    crate::trace::trace_cmdlist_rt_event(
        "OMSetRenderTargets",
        rec.bound_rtvs.len() as u32,
        rec.bound_dsv.is_some(),
        rec.bound_rtv0_tex_id,
    );
}
}
