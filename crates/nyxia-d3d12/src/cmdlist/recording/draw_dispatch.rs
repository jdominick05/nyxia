//! Draw/dispatch diagnostics and Xbox RECTLIST/QUADLIST topology lowering.

use crate::resource::is_committed_readable_guest_range;
use crate::trace::opaque_texture_id;
use crate::types::dxgi_to_index_format;
use gantry_host_api::command::{
    DrawArgs, DrawIndexedArgs, IndexBufferView, IndexFormat, VertexBufferView,
};
use gantry_host_api::pipeline::VertexElement;
use gantry_host_api::resource::BufferUsage;
use gantry_host_api::{BufferId, CommandListId, GpuError, HostGpu};

use super::super::draws::{
    TopoLowerOutcome, build_quadlist_u32_indices, expand_quadlist_indices,
    expand_rectlist_vertex_data, upload_temp_buffer,
};
use super::{BoundGraphicsPso, Recording, ReplayOpRef};

impl Recording {
    fn vb_slot_mask(&self) -> u32 {
        let mut mask = 0u32;
        for (start_slot, views) in &self.vertex_buffers {
            for i in 0..views.len() {
                if let Some(slot) = start_slot.checked_add(i as u32) {
                    if slot < 32 {
                        mask |= 1u32 << slot;
                    }
                }
            }
        }
        mask
    }

    pub(in crate::cmdlist) fn draw_diag_info(
        &self,
        kind: &'static str,
        ordinal: u64,
        count: u32,
        instance_count: u32,
        first: u32,
        base_vertex: i32,
    ) -> crate::trace::DrawDiagInfo {
        let (cull, front_ccw, depth_test, stencil_test, blend0, wmask0, int_vfmt) =
            if let Some(pso) = self
                .graphics_pso
                .as_ref()
                .and_then(BoundGraphicsPso::as_vertex)
            {
                let cull = match pso.raster.cull {
                    gantry_host_api::pipeline::CullMode::None => "none",
                    gantry_host_api::pipeline::CullMode::Front => "front",
                    gantry_host_api::pipeline::CullMode::Back => "back",
                };
                let front_ccw =
                    pso.raster.front_face == gantry_host_api::pipeline::FrontFace::CounterClockwise;
                let (blend0, wmask0) = pso
                    .render_targets
                    .first()
                    .map_or((false, 0), |rt| (rt.blend.enabled, rt.write_mask.bits()));
                let int_vfmt = pso.vertices.iter().any(|v| {
                    use gantry_host_api::pipeline::VertexFormat as Vf;
                    matches!(
                        v.format,
                        Vf::Uint8x2
                            | Vf::Sint8x2
                            | Vf::Uint8x4
                            | Vf::Sint8x4
                            | Vf::Uint16
                            | Vf::Sint16
                            | Vf::Uint16x2
                            | Vf::Sint16x2
                            | Vf::Uint16x4
                            | Vf::Sint16x4
                            | Vf::Uint32
                            | Vf::Uint32x2
                            | Vf::Uint32x3
                            | Vf::Uint32x4
                            | Vf::Sint32
                            | Vf::Sint32x2
                            | Vf::Sint32x3
                            | Vf::Sint32x4
                    )
                });
                (
                    cull,
                    front_ccw,
                    pso.depth.test,
                    pso.depth.stencil.is_some(),
                    blend0,
                    wmask0,
                    int_vfmt,
                )
            } else {
                ("none", false, false, false, false, 0, false)
            };
        let vp0 = self.viewports.first().map(|vp| {
            (
                vp.x as i32,
                vp.y as i32,
                vp.width.max(0.0) as u32,
                vp.height.max(0.0) as u32,
            )
        });
        let sc0 = self
            .scissors
            .first()
            .map(|sc| (sc.x, sc.y, sc.width, sc.height));
        crate::trace::DrawDiagInfo {
            kind,
            ordinal,
            count,
            instance_count,
            first,
            base_vertex,
            has_pipeline: self.graphics_pso.is_some(),
            has_root_sig: self.graphics_root.bound,
            rtv_count: u8::try_from(self.bound_rtvs.len()).unwrap_or(u8::MAX),
            has_dsv: self.bound_dsv.is_some(),
            vb_slot_mask: self.vb_slot_mask(),
            has_ib: self.index_buffer.is_some(),
            viewport_count: u8::try_from(self.viewports.len()).unwrap_or(u8::MAX),
            scissor_count: u8::try_from(self.scissors.len()).unwrap_or(u8::MAX),
            root_constants_count: u8::try_from(self.graphics_root.constants.len())
                .unwrap_or(u8::MAX),
            root_descriptors_count: u8::try_from(self.graphics_root.descriptors.len())
                .unwrap_or(u8::MAX),
            root_tables_count: u8::try_from(self.graphics_root.tables.len()).unwrap_or(u8::MAX),
            first_rtv_dims: self.bound_rtv0_dims,
            cull,
            front_ccw,
            depth_test,
            stencil_test,
            stencil_ref: self.stencil_ref.unwrap_or(0),
            blend0,
            wmask0,
            int_vfmt,
            raw_topo: self.raw_topology,
            vp0,
            sc0,
            rtv0_tex_id: self.bound_rtv0_tex_id.map(opaque_texture_id),
        }
    }

    pub(in crate::cmdlist) fn dispatch_diag_info(
        &self,
        ordinal: u64,
        x: u32,
        y: u32,
        z: u32,
    ) -> crate::trace::DispatchDiagInfo {
        crate::trace::DispatchDiagInfo {
            ordinal,
            x,
            y,
            z,
            has_pipeline: self.compute_pso.is_some(),
            has_root_sig: self.compute_root.bound,
            root_constants_count: u8::try_from(self.compute_root.constants.len())
                .unwrap_or(u8::MAX),
            root_descriptors_count: u8::try_from(self.compute_root.descriptors.len())
                .unwrap_or(u8::MAX),
            root_tables_count: u8::try_from(self.compute_root.tables.len()).unwrap_or(u8::MAX),
        }
    }

    fn collect_rectlist_vb_slots(&self) -> (Vec<u32>, Vec<VertexElement>) {
        let Some(pso) = self
            .graphics_pso
            .as_ref()
            .and_then(BoundGraphicsPso::as_vertex)
        else {
            return (Vec::new(), Vec::new());
        };
        let mut slots = Vec::new();
        // Always include slot 0 when bound so callers with empty or slot-0 input layouts lower.
        if self.guest_vertex_buffers.contains_key(&0) && !pso.per_instance_slots.contains(&0) {
            slots.push(0);
        }
        for elem in &pso.vertices {
            if !pso.per_instance_slots.contains(&elem.buffer_slot)
                && !slots.contains(&elem.buffer_slot)
                && self.guest_vertex_buffers.contains_key(&elem.buffer_slot)
            {
                slots.push(elem.buffer_slot);
            }
        }
        (slots, pso.vertices.clone())
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_and_draw_expanded_rectlist(
        &mut self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        expanded_slots: Vec<(u32, VertexBufferView, Vec<u8>)>,
        expanded_vertex_count: u32,
        instance_count: u32,
        first_instance: u32,
    ) -> TopoLowerOutcome {
        let mut staged: Vec<(u32, VertexBufferView, BufferId, u64)> =
            Vec::with_capacity(expanded_slots.len());
        for (slot, orig_vb, data) in expanded_slots {
            let Ok(byte_len) = u64::try_from(data.len()) else {
                for (_, _, buf_id, _) in staged {
                    host.destroy_buffer(buf_id);
                }
                return TopoLowerOutcome::Fallback("size_overflow");
            };
            match upload_temp_buffer(
                host,
                BufferUsage {
                    vertex: true,
                    ..BufferUsage::NONE
                },
                &data,
            ) {
                Ok(buf_id) => staged.push((slot, orig_vb, buf_id, byte_len)),
                Err(_) => {
                    for (_, _, buf_id, _) in staged {
                        host.destroy_buffer(buf_id);
                    }
                    return TopoLowerOutcome::Fallback("temp_buffer_alloc_failed");
                }
            }
        }
        // Retain all temporary vertex buffers until `Reset`/`Drop` (guarded by `wait_idle`)
        // so closed command-list resubmission remains valid and `VkHost` never destroys in-flight
        // buffers prematurely.
        for &(_, _, buf_id, _) in &staged {
            self.scratch_buffers.push(buf_id);
        }

        let mut bound_for_restore: Vec<(u32, VertexBufferView)> = Vec::with_capacity(staged.len());
        let mut bind_err: Option<GpuError> = None;
        for (slot, orig_vb, buf_id, byte_len) in staged {
            let temp_vb = VertexBufferView {
                buffer: buf_id,
                offset: 0,
                stride: orig_vb.stride,
                size: byte_len,
            };
            let res = host.set_vertex_buffers(cmd, slot, &[temp_vb]);
            match res {
                Ok(()) => {
                    self.push_replay_op(ReplayOpRef::SetVertexBuffers {
                        first_slot: slot,
                        views: &[temp_vb],
                    });
                    bound_for_restore.push((slot, orig_vb));
                }
                Err(e) => {
                    bind_err = Some(e);
                    break;
                }
            }
        }

        let draw_res = if let Some(e) = bind_err {
            Err(e)
        } else {
            let args = DrawArgs {
                vertex_count: expanded_vertex_count,
                instance_count,
                first_vertex: 0,
                first_instance,
            };
            let res = host.draw(cmd, args);
            if res.is_ok() {
                self.push_replay_op(ReplayOpRef::Draw(args));
            }
            res
        };

        // Immediately restore every overwritten VB slot on both live host and replay ops.
        for (slot, orig_vb) in bound_for_restore {
            let restore_res = host.set_vertex_buffers(cmd, slot, &[orig_vb]);
            if restore_res.is_ok() {
                self.push_replay_op(ReplayOpRef::SetVertexBuffers {
                    first_slot: slot,
                    views: &[orig_vb],
                });
            } else {
                self.record_err_for("IASetVertexBuffers", restore_res);
            }
        }

        TopoLowerOutcome::Handled(draw_res)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::cmdlist) fn try_draw_xbox_rectlist_instanced(
        &mut self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        query: Option<&crate::exports::VirtualAllocationQueryCallback>,
        vertex_count: u32,
        instance_count: u32,
        start_vertex: u32,
        start_instance: u32,
    ) -> TopoLowerOutcome {
        if vertex_count < 3 || !vertex_count.is_multiple_of(3) {
            return TopoLowerOutcome::Fallback("invalid_vertex_count");
        }
        let Some(expanded_vertex_count) = vertex_count.checked_mul(2) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        let Some(query) = query else {
            return TopoLowerOutcome::Fallback("no_virtual_query");
        };
        let (slots, elements) = self.collect_rectlist_vb_slots();
        if !slots.contains(&0) {
            return TopoLowerOutcome::Fallback("no_readable_vb");
        }
        let rect_count = (vertex_count / 3) as usize;
        let max_buf = host.features().max_buffer_bytes;
        let mut expanded_slots = Vec::with_capacity(slots.len());
        for slot in slots {
            let Some(&(orig_vb, guest_vb)) = self.guest_vertex_buffers.get(&slot) else {
                return TopoLowerOutcome::Fallback("no_readable_vb");
            };
            let stride = guest_vb.stride_in_bytes;
            if stride == 0 {
                return TopoLowerOutcome::Fallback("zero_stride");
            }
            let Some(start_off) = u64::from(start_vertex).checked_mul(u64::from(stride)) else {
                return TopoLowerOutcome::Fallback("size_overflow");
            };
            let Some(src_len) = u64::from(vertex_count).checked_mul(u64::from(stride)) else {
                return TopoLowerOutcome::Fallback("size_overflow");
            };
            let Some(src_end) = start_off.checked_add(src_len) else {
                return TopoLowerOutcome::Fallback("size_overflow");
            };
            if src_end > u64::from(guest_vb.size_in_bytes) {
                return TopoLowerOutcome::Fallback("vb_out_of_bounds");
            }
            let Some(expanded_len) =
                u64::from(expanded_vertex_count).checked_mul(u64::from(stride))
            else {
                return TopoLowerOutcome::Fallback("size_overflow");
            };
            if expanded_len > max_buf {
                return TopoLowerOutcome::Fallback("temp_buffer_too_large");
            }
            let Some(base_va) = guest_vb.buffer_location.checked_add(start_off) else {
                return TopoLowerOutcome::Fallback("size_overflow");
            };
            if !is_committed_readable_guest_range(query, base_va, src_len) {
                return TopoLowerOutcome::Fallback("no_readable_vb");
            }
            let Ok(base_addr) = usize::try_from(base_va) else {
                return TopoLowerOutcome::Fallback("no_readable_vb");
            };
            let Ok(src_len_usize) = usize::try_from(src_len) else {
                return TopoLowerOutcome::Fallback("size_overflow");
            };
            // SAFETY: `is_committed_readable_guest_range` verified that
            // `[base_addr .. base_addr + src_len_usize)` is committed, CPU-readable, and bounded
            // by `isize::MAX`.
            let src = unsafe { std::slice::from_raw_parts(base_addr as *const u8, src_len_usize) };
            let slot_elems: Vec<VertexElement> = elements
                .iter()
                .copied()
                .filter(|e| e.buffer_slot == slot)
                .collect();
            let Some(expanded) =
                expand_rectlist_vertex_data(src, stride as usize, rect_count, &slot_elems)
            else {
                return TopoLowerOutcome::Fallback("size_overflow");
            };
            expanded_slots.push((slot, orig_vb, expanded));
        }
        self.bind_and_draw_expanded_rectlist(
            host,
            cmd,
            expanded_slots,
            expanded_vertex_count,
            instance_count,
            start_instance,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::cmdlist) fn try_draw_xbox_rectlist_indexed(
        &mut self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        query: Option<&crate::exports::VirtualAllocationQueryCallback>,
        index_count: u32,
        instance_count: u32,
        start_index: u32,
        base_vertex: i32,
        start_instance: u32,
    ) -> TopoLowerOutcome {
        if index_count < 3 || !index_count.is_multiple_of(3) {
            return TopoLowerOutcome::Fallback("invalid_index_count");
        }
        let Some(expanded_vertex_count) = index_count.checked_mul(2) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        let Some(query) = query else {
            return TopoLowerOutcome::Fallback("no_virtual_query");
        };
        let Some((_, guest_ib)) = self.guest_index_buffer else {
            return TopoLowerOutcome::Fallback("no_readable_ib");
        };
        let Some(idx_fmt) = dxgi_to_index_format(guest_ib.format) else {
            return TopoLowerOutcome::Fallback("unsupported_index_format");
        };
        let idx_size = match idx_fmt {
            IndexFormat::Uint16 => 2u64,
            IndexFormat::Uint32 => 4u64,
        };
        let Some(ib_start_off) = u64::from(start_index).checked_mul(idx_size) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        let Some(ib_len) = u64::from(index_count).checked_mul(idx_size) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        let Some(ib_end) = ib_start_off.checked_add(ib_len) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        if ib_end > u64::from(guest_ib.size_in_bytes) {
            return TopoLowerOutcome::Fallback("ib_out_of_bounds");
        }
        let Some(ib_va) = guest_ib.buffer_location.checked_add(ib_start_off) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        if !is_committed_readable_guest_range(query, ib_va, ib_len) {
            return TopoLowerOutcome::Fallback("no_readable_ib");
        }
        let Ok(ib_addr) = usize::try_from(ib_va) else {
            return TopoLowerOutcome::Fallback("no_readable_ib");
        };
        let Ok(ib_len_usize) = usize::try_from(ib_len) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        // SAFETY: `is_committed_readable_guest_range` verified that
        // `[ib_addr .. ib_addr + ib_len_usize)` is committed, CPU-readable, and bounded by
        // `isize::MAX`.
        let ib_bytes = unsafe { std::slice::from_raw_parts(ib_addr as *const u8, ib_len_usize) };
        let mut indices = Vec::with_capacity(index_count as usize);
        let mut max_vidx = 0u32;
        match idx_fmt {
            IndexFormat::Uint16 => {
                for chunk in ib_bytes.chunks_exact(2) {
                    let raw = u16::from_le_bytes([chunk[0], chunk[1]]);
                    let vidx_i64 = i64::from(raw) + i64::from(base_vertex);
                    let Ok(vidx) = u32::try_from(vidx_i64) else {
                        return TopoLowerOutcome::Fallback("index_out_of_bounds");
                    };
                    max_vidx = max_vidx.max(vidx);
                    indices.push(vidx);
                }
            }
            IndexFormat::Uint32 => {
                for chunk in ib_bytes.chunks_exact(4) {
                    let raw = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    let vidx_i64 = i64::from(raw) + i64::from(base_vertex);
                    let Ok(vidx) = u32::try_from(vidx_i64) else {
                        return TopoLowerOutcome::Fallback("index_out_of_bounds");
                    };
                    max_vidx = max_vidx.max(vidx);
                    indices.push(vidx);
                }
            }
        }

        let (slots, elements) = self.collect_rectlist_vb_slots();
        if !slots.contains(&0) {
            return TopoLowerOutcome::Fallback("no_readable_vb");
        }
        let Some(needed_verts) = u64::from(max_vidx).checked_add(1) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        let rect_count = (index_count / 3) as usize;
        let max_buf = host.features().max_buffer_bytes;
        let mut expanded_slots = Vec::with_capacity(slots.len());
        for slot in slots {
            let Some(&(orig_vb, guest_vb)) = self.guest_vertex_buffers.get(&slot) else {
                return TopoLowerOutcome::Fallback("no_readable_vb");
            };
            let stride = guest_vb.stride_in_bytes;
            if stride == 0 {
                return TopoLowerOutcome::Fallback("zero_stride");
            }
            let Some(src_len) = needed_verts.checked_mul(u64::from(stride)) else {
                return TopoLowerOutcome::Fallback("size_overflow");
            };
            if src_len > u64::from(guest_vb.size_in_bytes) {
                return TopoLowerOutcome::Fallback("vb_out_of_bounds");
            }
            let Some(expanded_len) =
                u64::from(expanded_vertex_count).checked_mul(u64::from(stride))
            else {
                return TopoLowerOutcome::Fallback("size_overflow");
            };
            if expanded_len > max_buf {
                return TopoLowerOutcome::Fallback("temp_buffer_too_large");
            }
            if !is_committed_readable_guest_range(query, guest_vb.buffer_location, src_len) {
                return TopoLowerOutcome::Fallback("no_readable_vb");
            }
            let Ok(base_addr) = usize::try_from(guest_vb.buffer_location) else {
                return TopoLowerOutcome::Fallback("no_readable_vb");
            };
            let Ok(src_len_usize) = usize::try_from(src_len) else {
                return TopoLowerOutcome::Fallback("size_overflow");
            };
            // SAFETY: `is_committed_readable_guest_range` verified that
            // `[base_addr .. base_addr + src_len_usize)` is committed, CPU-readable, and bounded
            // by `isize::MAX`.
            let src = unsafe { std::slice::from_raw_parts(base_addr as *const u8, src_len_usize) };
            let stride_usize = stride as usize;
            let Some(gathered_len) = (index_count as usize).checked_mul(stride_usize) else {
                return TopoLowerOutcome::Fallback("size_overflow");
            };
            let mut gathered = Vec::with_capacity(gathered_len);
            for &vidx in &indices {
                let off = (vidx as usize) * stride_usize;
                gathered.extend_from_slice(&src[off..off + stride_usize]);
            }
            let slot_elems: Vec<VertexElement> = elements
                .iter()
                .copied()
                .filter(|e| e.buffer_slot == slot)
                .collect();
            let Some(expanded) =
                expand_rectlist_vertex_data(&gathered, stride_usize, rect_count, &slot_elems)
            else {
                return TopoLowerOutcome::Fallback("size_overflow");
            };
            expanded_slots.push((slot, orig_vb, expanded));
        }
        self.bind_and_draw_expanded_rectlist(
            host,
            cmd,
            expanded_slots,
            expanded_vertex_count,
            instance_count,
            start_instance,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_and_draw_temp_ib(
        &mut self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        idx_bytes: &[u8],
        format: IndexFormat,
        index_count: u32,
        instance_count: u32,
        base_vertex: i32,
        start_instance: u32,
    ) -> TopoLowerOutcome {
        let Ok(byte_len) = u64::try_from(idx_bytes.len()) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        if byte_len > host.features().max_buffer_bytes {
            return TopoLowerOutcome::Fallback("temp_buffer_too_large");
        }
        let Ok(ib_buf_id) = upload_temp_buffer(
            host,
            BufferUsage {
                index: true,
                ..BufferUsage::NONE
            },
            idx_bytes,
        ) else {
            return TopoLowerOutcome::Fallback("temp_buffer_alloc_failed");
        };
        // Retain the temporary index buffer until `Reset`/`Drop` (guarded by `wait_idle`).
        self.scratch_buffers.push(ib_buf_id);
        let temp_ib = IndexBufferView {
            buffer: ib_buf_id,
            offset: 0,
            size: byte_len,
            format,
        };
        let bind_res = host.set_index_buffer(cmd, temp_ib);
        let draw_res = match bind_res {
            Ok(()) => {
                self.push_replay_op(ReplayOpRef::SetIndexBuffer(temp_ib));
                let args = DrawIndexedArgs {
                    index_count,
                    instance_count,
                    first_index: 0,
                    base_vertex,
                    first_instance: start_instance,
                };
                let res = host.draw_indexed(cmd, args);
                if res.is_ok() {
                    self.push_replay_op(ReplayOpRef::DrawIndexed(args));
                }
                if let Some(orig_ib) = self.index_buffer {
                    let restore_res = host.set_index_buffer(cmd, orig_ib);
                    if restore_res.is_ok() {
                        self.push_replay_op(ReplayOpRef::SetIndexBuffer(orig_ib));
                    } else {
                        self.record_err_for("IASetIndexBuffer", restore_res);
                    }
                }
                res
            }
            Err(e) => Err(e),
        };
        TopoLowerOutcome::Handled(draw_res)
    }

    pub(in crate::cmdlist) fn try_draw_xbox_quadlist_instanced(
        &mut self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        vertex_count: u32,
        instance_count: u32,
        start_vertex: u32,
        start_instance: u32,
    ) -> TopoLowerOutcome {
        if vertex_count < 4 || !vertex_count.is_multiple_of(4) {
            return TopoLowerOutcome::Fallback("invalid_vertex_count");
        }
        let Ok(base_vertex) = i32::try_from(start_vertex) else {
            return TopoLowerOutcome::Fallback("start_vertex_overflow");
        };
        let quads = vertex_count / 4;
        let Some(index_count) = quads.checked_mul(6) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        let Some(idx_bytes) = build_quadlist_u32_indices(quads) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        self.bind_and_draw_temp_ib(
            host,
            cmd,
            &idx_bytes,
            IndexFormat::Uint32,
            index_count,
            instance_count,
            base_vertex,
            start_instance,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(in crate::cmdlist) fn try_draw_xbox_quadlist_indexed(
        &mut self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        query: Option<&crate::exports::VirtualAllocationQueryCallback>,
        index_count: u32,
        instance_count: u32,
        start_index: u32,
        base_vertex: i32,
        start_instance: u32,
    ) -> TopoLowerOutcome {
        if index_count < 4 || !index_count.is_multiple_of(4) {
            return TopoLowerOutcome::Fallback("invalid_index_count");
        }
        let quads = index_count / 4;
        let Some(expanded_index_count) = quads.checked_mul(6) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        let Some(query) = query else {
            return TopoLowerOutcome::Fallback("no_virtual_query");
        };
        let Some((_, guest_ib)) = self.guest_index_buffer else {
            return TopoLowerOutcome::Fallback("no_readable_ib");
        };
        let Some(idx_fmt) = dxgi_to_index_format(guest_ib.format) else {
            return TopoLowerOutcome::Fallback("unsupported_index_format");
        };
        let idx_size = match idx_fmt {
            IndexFormat::Uint16 => 2u64,
            IndexFormat::Uint32 => 4u64,
        };
        let Some(ib_start_off) = u64::from(start_index).checked_mul(idx_size) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        let Some(ib_len) = u64::from(index_count).checked_mul(idx_size) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        let Some(ib_end) = ib_start_off.checked_add(ib_len) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        if ib_end > u64::from(guest_ib.size_in_bytes) {
            return TopoLowerOutcome::Fallback("ib_out_of_bounds");
        }
        let Some(ib_va) = guest_ib.buffer_location.checked_add(ib_start_off) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        if !is_committed_readable_guest_range(query, ib_va, ib_len) {
            return TopoLowerOutcome::Fallback("no_readable_ib");
        }
        let Ok(ib_addr) = usize::try_from(ib_va) else {
            return TopoLowerOutcome::Fallback("no_readable_ib");
        };
        let Ok(ib_len_usize) = usize::try_from(ib_len) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        // SAFETY: `is_committed_readable_guest_range` verified that
        // `[ib_addr .. ib_addr + ib_len_usize)` is committed, CPU-readable, and bounded by
        // `isize::MAX`.
        let ib_bytes = unsafe { std::slice::from_raw_parts(ib_addr as *const u8, ib_len_usize) };
        let Some(expanded_bytes) = expand_quadlist_indices(ib_bytes, idx_fmt, quads) else {
            return TopoLowerOutcome::Fallback("size_overflow");
        };
        self.bind_and_draw_temp_ib(
            host,
            cmd,
            &expanded_bytes,
            idx_fmt,
            expanded_index_count,
            instance_count,
            base_vertex,
            start_instance,
        )
    }
}
