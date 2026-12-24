//! Command-list recording state, segments, replay log, and lazy root flushing.

use crate::heap::{CpuDescriptorSlot, HeapEntry};
use crate::host_handle::{OwnedComputePipeline, OwnedDescriptorHeap, OwnedRootSignature};
use crate::pipeline::{GraphicsPipelineTemplate, UnavailablePsoInfo};
use crate::resource::{ResourceInner, XboxTextureGuestBacking, is_committed_readable_guest_range};
use crate::root_sig::RootParamMeta;
use crate::trace::{PsoTraceStage, d3d12_trace_enabled, opaque_texture_id};
use crate::types::{
    D3D_PRIMITIVE_TOPOLOGY, D3D12_COMMAND_LIST_TYPE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, D3D12_INDEX_BUFFER_VIEW, D3D12_VERTEX_BUFFER_VIEW,
    dxgi_to_index_format,
};
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferFill, BufferTextureCopy, ClearColor, ColorAttachment,
    CommandListKind, DepthAttachment, DescriptorTable, DispatchArgs, DrawArgs, DrawIndexedArgs,
    IndexBufferView, IndexFormat, IndirectArgs, LoadOp, Rect, RenderPassDesc, RootConstants,
    RootDescriptor, ScissorRect, StoreOp, TextureCopy, TextureResolve, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{
    BufferView, Descriptor, DescriptorKind, DescriptorRange, SamplerDesc,
};
use gantry_host_api::pipeline::{PrimitiveTopology, VertexElement};
use gantry_host_api::resource::{BufferUsage, GpuAddress, ResourceState, SubresourceRange};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, GpuError, GpuResult,
    GraphicsPipelineId, HostGpu, TextureId, TextureViewId,
};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Weak};

use super::draws::{
    TopoLowerOutcome, build_quadlist_u32_indices, expand_quadlist_indices,
    expand_rectlist_vertex_data, upload_temp_buffer,
};
use super::queries::PendingQueryResolve;
use super::readback::PendingB4g4r4a4Readback;

/// Owned replay record for one `HostGpu` command-list recording call.
///
/// Replayed onto a fresh one-shot [`CommandListId`] only when a closed D3D12 command list is
/// resubmitted (or appears more than once in the same `ExecuteCommandLists` batch), keeping the
/// first submit zero-overhead.
#[derive(Clone, Debug)]
pub(crate) enum ReplayOp {
    Barriers(Vec<Barrier>),
    CopyBuffer(BufferCopy),
    CopyTexture(TextureCopy),
    CopyBufferToTexture(BufferTextureCopy),
    CopyTextureToBuffer(BufferTextureCopy),
    FillBuffer(BufferFill),
    ClearColorTexture {
        texture: TextureId,
        subresource: SubresourceRange,
        color: ClearColor,
    },
    ClearRenderTarget {
        view: TextureViewId,
        color: [f32; 4],
    },
    ClearDepthStencil {
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    },
    ClearDepthStencilPlanes {
        view: TextureViewId,
        depth: Option<f32>,
        stencil: Option<u8>,
    },
    ResolveTexture(TextureResolve),
    BeginRenderPass {
        colors: Vec<ColorAttachment>,
        depth: Option<DepthAttachment>,
        area: Option<Rect>,
    },
    EndRenderPass,
    SetDescriptorHeaps(Vec<DescriptorHeapId>),
    BindGraphicsPipeline(GraphicsPipelineId),
    BindComputePipeline(ComputePipelineId),
    SetRootConstants {
        parameter: u32,
        data: Vec<u32>,
    },
    SetRootDescriptor(RootDescriptor),
    SetDescriptorTable {
        parameter: u32,
        ranges: Vec<DescriptorRange>,
    },
    SetViewports(Vec<Viewport>),
    SetScissors(Vec<ScissorRect>),
    SetBlendFactor([f32; 4]),
    SetStencilReference(u32),
    SetDepthBounds(f32, f32),
    SetVertexBuffers {
        first_slot: u32,
        views: Vec<VertexBufferView>,
    },
    SetIndexBuffer(IndexBufferView),
    Draw(DrawArgs),
    DrawIndexed(DrawIndexedArgs),
    Dispatch(DispatchArgs),
    DrawIndirect(IndirectArgs),
    DrawIndexedIndirect(IndirectArgs),
    DispatchIndirect(GpuAddress),
    DispatchIndirectEx(IndirectArgs),
    DrawMeshTasks(DispatchArgs),
    DrawMeshTasksIndirect(IndirectArgs),
}

impl ReplayOp {
    /// Privacy-safe static command-list operation name for first-error attribution.
    pub(super) const fn op_name(&self) -> &'static str {
        match self {
            ReplayOp::Barriers(_) => "ResourceBarrier",
            ReplayOp::CopyBuffer(_) => "CopyBuffer",
            ReplayOp::CopyTexture(_) => "CopyTexture",
            ReplayOp::CopyBufferToTexture(_) => "CopyBufferToTexture",
            ReplayOp::CopyTextureToBuffer(_) => "CopyTextureToBuffer",
            ReplayOp::FillBuffer(_) => "FillBuffer",
            ReplayOp::ClearColorTexture { .. } => "ClearUnorderedAccessView",
            ReplayOp::ClearRenderTarget { .. } => "ClearRenderTargetView",
            ReplayOp::ClearDepthStencil { .. } | ReplayOp::ClearDepthStencilPlanes { .. } => {
                "ClearDepthStencilView"
            }
            ReplayOp::ResolveTexture(_) => "ResolveSubresource",
            ReplayOp::BeginRenderPass { .. } => "BeginRenderPass",
            ReplayOp::EndRenderPass => "EndRenderPass",
            ReplayOp::SetDescriptorHeaps(_) => "SetDescriptorHeaps",
            ReplayOp::BindGraphicsPipeline(_) | ReplayOp::BindComputePipeline(_) => {
                "SetPipelineState"
            }
            ReplayOp::SetRootConstants { .. } => "SetRootConstants",
            ReplayOp::SetRootDescriptor(_) => "SetRootDescriptor",
            ReplayOp::SetDescriptorTable { .. } => "SetDescriptorTable",
            ReplayOp::SetViewports(_) => "RSSetViewports",
            ReplayOp::SetScissors(_) => "RSSetScissorRects",
            ReplayOp::SetBlendFactor(_) => "OMSetBlendFactor",
            ReplayOp::SetStencilReference(_) => "OMSetStencilRef",
            ReplayOp::SetDepthBounds(_, _) => "OMSetDepthBounds",
            ReplayOp::SetVertexBuffers { .. } => "IASetVertexBuffers",
            ReplayOp::SetIndexBuffer(_) => "IASetIndexBuffer",
            ReplayOp::Draw(_) => "DrawInstanced",
            ReplayOp::DrawIndexed(_) => "DrawIndexedInstanced",
            ReplayOp::Dispatch(_) => "Dispatch",
            ReplayOp::DrawIndirect(_)
            | ReplayOp::DrawIndexedIndirect(_)
            | ReplayOp::DispatchIndirect(_)
            | ReplayOp::DispatchIndirectEx(_)
            | ReplayOp::DrawMeshTasksIndirect(_) => "ExecuteIndirect",
            ReplayOp::DrawMeshTasks(_) => "DrawMeshTasks",
        }
    }

    pub(super) fn replay(&self, host: &dyn HostGpu, cmd: CommandListId) -> GpuResult<()> {
        match self {
            ReplayOp::Barriers(barriers) => host.barriers(cmd, barriers),
            ReplayOp::CopyBuffer(copy) => host.copy_buffer(cmd, copy),
            ReplayOp::CopyTexture(copy) => host.copy_texture(cmd, copy),
            ReplayOp::CopyBufferToTexture(copy) => host.copy_buffer_to_texture(cmd, copy),
            ReplayOp::CopyTextureToBuffer(copy) => host.copy_texture_to_buffer(cmd, copy),
            ReplayOp::FillBuffer(fill) => host.fill_buffer(cmd, fill),
            ReplayOp::ClearColorTexture {
                texture,
                subresource,
                color,
            } => host.clear_color_texture(cmd, *texture, *subresource, *color),
            ReplayOp::ClearRenderTarget { view, color } => {
                host.clear_render_target(cmd, *view, *color)
            }
            ReplayOp::ClearDepthStencil {
                view,
                depth,
                stencil,
            } => host.clear_depth_stencil(cmd, *view, *depth, *stencil),
            ReplayOp::ClearDepthStencilPlanes {
                view,
                depth,
                stencil,
            } => host.clear_depth_stencil_planes(cmd, *view, *depth, *stencil),
            ReplayOp::ResolveTexture(resolve) => host.resolve_texture(cmd, resolve),
            ReplayOp::BeginRenderPass {
                colors,
                depth,
                area,
            } => {
                let mut desc = RenderPassDesc::color(colors);
                if let Some(d) = *depth {
                    desc = desc.with_depth(d);
                }
                if let Some(r) = *area {
                    desc = desc.in_area(r);
                }
                host.begin_render_pass(cmd, &desc)
            }
            ReplayOp::EndRenderPass => host.end_render_pass(cmd),
            ReplayOp::SetDescriptorHeaps(heaps) => host.set_descriptor_heaps(cmd, heaps),
            ReplayOp::BindGraphicsPipeline(pipe) => host.bind_graphics_pipeline(cmd, *pipe),
            ReplayOp::BindComputePipeline(pipe) => host.bind_compute_pipeline(cmd, *pipe),
            ReplayOp::SetRootConstants { parameter, data } => {
                host.set_root_constants(cmd, RootConstants::new(*parameter, data))
            }
            ReplayOp::SetRootDescriptor(desc) => host.set_root_descriptor(cmd, *desc),
            ReplayOp::SetDescriptorTable { parameter, ranges } => {
                host.set_descriptor_table(cmd, DescriptorTable::new(*parameter, ranges))
            }
            ReplayOp::SetViewports(viewports) => host.set_viewports(cmd, viewports),
            ReplayOp::SetScissors(scissors) => host.set_scissors(cmd, scissors),
            ReplayOp::SetBlendFactor(factor) => host.set_blend_factor(cmd, *factor),
            ReplayOp::SetStencilReference(reference) => host.set_stencil_reference(cmd, *reference),
            ReplayOp::SetDepthBounds(min_depth, max_depth) => {
                host.set_depth_bounds(cmd, *min_depth, *max_depth)
            }
            ReplayOp::SetVertexBuffers { first_slot, views } => {
                host.set_vertex_buffers(cmd, *first_slot, views)
            }
            ReplayOp::SetIndexBuffer(view) => host.set_index_buffer(cmd, *view),
            ReplayOp::Draw(args) => host.draw(cmd, *args),
            ReplayOp::DrawIndexed(args) => host.draw_indexed(cmd, *args),
            ReplayOp::Dispatch(args) => host.dispatch(cmd, *args),
            ReplayOp::DrawIndirect(args) => host.draw_indirect(cmd, *args),
            ReplayOp::DrawIndexedIndirect(args) => host.draw_indexed_indirect(cmd, *args),
            ReplayOp::DispatchIndirect(address) => host.dispatch_indirect(cmd, *address),
            ReplayOp::DispatchIndirectEx(args) => host.dispatch_indirect_ex(cmd, *args),
            ReplayOp::DrawMeshTasks(args) => host.draw_mesh_tasks(cmd, *args),
            ReplayOp::DrawMeshTasksIndirect(args) => host.draw_mesh_tasks_indirect(cmd, *args),
        }
    }
}

/// Process-wide cap on `NYXIA_TRACE_D3D12`-gated `cmdlist_resubmit` trace lines.
const CMDLIST_RESUBMIT_TRACE_CAP: usize = 64;

/// Process-wide counter for `cmdlist_resubmit` trace lines; touched only when trace is enabled.
static CMDLIST_RESUBMIT_TRACE_COUNT: AtomicUsize = AtomicUsize::new(0);

pub(super) fn trace_cmdlist_resubmit(ops: usize, empty: bool, status: &str) {
    if !d3d12_trace_enabled() {
        return;
    }
    if CMDLIST_RESUBMIT_TRACE_COUNT.load(Ordering::Relaxed) >= CMDLIST_RESUBMIT_TRACE_CAP {
        return;
    }
    if CMDLIST_RESUBMIT_TRACE_COUNT.fetch_add(1, Ordering::Relaxed) >= CMDLIST_RESUBMIT_TRACE_CAP {
        return;
    }
    eprintln!("[nyxia-d3d12] cmdlist_resubmit ops={ops} empty={empty} status={status}");
}

/// Maximum compute dispatches recorded into one `CommandListKind::Compute` segment before
/// splitting onto a fresh segment so chunked queue submission can insert WDDM preemption
/// boundaries without CPU `wait_fence` stalls.
pub(crate) const COMPUTE_SEGMENT_MAX_DISPATCHES: u32 = 128;

pub(super) struct Segment {
    pub(super) id: CommandListId,
    pub(super) kind: CommandListKind,
    pub(super) ended: bool,
    pub(super) dispatch_count: u32,
    pub(super) replay_ops: Vec<ReplayOp>,
}

const SPARSE_NULL_WRITE_CHUNK: usize = 4096;

pub(super) struct BoundTable {
    pub(super) heap: Arc<HeapEntry>,
    pub(super) ranges: Vec<DescriptorRange>,
}

/// Lazily populate any still-`Empty` slots in `ranges` with a heap-type-appropriate null
/// descriptor before passing the ranges to `host.set_descriptor_table`.
///
/// The read-locked fast path allocates nothing and issues no host calls when every slot in
/// `ranges` is already populated. On the slow path the write lock is acquired and each slot is
/// re-checked so concurrently populated descriptors are never overwritten.
pub(super) fn ensure_table_ranges_written(
    host: &dyn HostGpu,
    heap: &HeapEntry,
    ranges: &[DescriptorRange],
) -> GpuResult<()> {
    let Some(host_heap) = heap.host_heap_id() else {
        return Ok(());
    };
    let null_desc = match heap.desc.ty {
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV => Descriptor::Buffer(BufferView::raw(0, 0)),
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER => Descriptor::Sampler(SamplerDesc::default()),
        _ => return Ok(()),
    };
    let has_empty = {
        let slots = heap.slots.read().unwrap_or_else(|p| p.into_inner());
        let cap = (heap.desc.num_descriptors as usize).min(slots.len());
        let mut found = false;
        'scan: for range in ranges {
            let start = range.first as usize;
            let Some(end) = start.checked_add(range.count as usize) else {
                continue;
            };
            if end > cap {
                continue;
            }
            if slots[start..end]
                .iter()
                .any(|slot| matches!(slot, CpuDescriptorSlot::Empty))
            {
                found = true;
                break 'scan;
            }
        }
        found
    };
    if !has_empty {
        return Ok(());
    }

    let mut slots = heap.slots.write().unwrap_or_else(|p| p.into_inner());
    let cap = (heap.desc.num_descriptors as usize).min(slots.len());
    let mut nulls: Vec<Descriptor> = Vec::new();
    for range in ranges {
        let start = range.first as usize;
        let Some(end) = start.checked_add(range.count as usize) else {
            continue;
        };
        if end > cap {
            continue;
        }
        let mut idx = start;
        while idx < end {
            if !matches!(slots[idx], CpuDescriptorSlot::Empty) {
                idx += 1;
                continue;
            }
            let run_start = idx;
            while idx < end && matches!(slots[idx], CpuDescriptorSlot::Empty) {
                idx += 1;
            }
            let mut cursor = run_start;
            while cursor < idx {
                let chunk_len = (idx - cursor).min(SPARSE_NULL_WRITE_CHUNK);
                if nulls.len() < chunk_len {
                    nulls.resize(chunk_len, null_desc);
                }
                let chunk_start_u32 = cursor as u32;
                let chunk_len_u32 = chunk_len as u32;
                host.write_descriptors(host_heap, chunk_start_u32, &nulls[..chunk_len])?;
                host.descriptors_written(DescriptorRange::new(
                    host_heap,
                    chunk_start_u32,
                    chunk_len_u32,
                ));
                for slot in &mut slots[cursor..cursor + chunk_len] {
                    *slot = CpuDescriptorSlot::Shader(null_desc);
                }
                cursor += chunk_len;
            }
        }
    }
    Ok(())
}

fn heap_kind_token(heap_ty: u32) -> &'static str {
    match heap_ty {
        D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV => "cbv_srv_uav",
        D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER => "sampler",
        _ => "other",
    }
}

fn pso_param_table_diag(
    pso_params: Option<&[RootParamMeta]>,
    param: u32,
) -> (Option<&'static str>, Option<usize>, Option<u64>) {
    let Some(meta) = pso_params.and_then(|ps| ps.get(param as usize)) else {
        return (None, None, None);
    };
    match meta {
        RootParamMeta::Constants { .. } => (Some("constants"), None, None),
        RootParamMeta::Cbv { .. } => (Some("cbv"), None, None),
        RootParamMeta::Srv { .. } => (Some("srv"), None, None),
        RootParamMeta::Uav { .. } => (Some("uav"), None, None),
        RootParamMeta::ResourceHeap => (Some("res_heap"), None, None),
        RootParamMeta::SamplerHeap => (Some("smp_heap"), None, None),
        RootParamMeta::Table { ranges, .. } => {
            let host_ranges = crate::root_sig::coalesce_host_table_ranges(ranges);
            let total_descs: u64 = host_ranges
                .iter()
                .fold(0u64, |acc, r| acc.saturating_add(u64::from(r.count)));
            let kind = if host_ranges.is_empty() {
                "empty_table"
            } else if host_ranges
                .iter()
                .all(|r| r.kind == DescriptorKind::Sampler)
            {
                "sampler_table"
            } else if host_ranges
                .iter()
                .all(|r| r.kind != DescriptorKind::Sampler)
            {
                "cbv_srv_uav_table"
            } else {
                "mixed_table"
            };
            (Some(kind), Some(host_ranges.len()), Some(total_descs))
        }
    }
}

/// Privacy-safe bounded scan of descriptor-slot kinds inside a failing table range.
///
/// Called only when `d3d12_trace_enabled()` is true and a root-table flush fails. Counts slot
/// kinds and records the table-relative index of the first texture or storage-texture slot; never
/// inspects or emits absolute addresses.
fn scan_table_slot_summary(
    heap: &HeapEntry,
    ranges: &[DescriptorRange],
) -> (u32, u32, u32, u32, u32, Option<u32>) {
    const MAX_SCAN: usize = 4096;
    let slots = heap.slots.read().unwrap_or_else(|p| p.into_inner());
    let mut empty = 0u32;
    let mut buffer = 0u32;
    let mut tex = 0u32;
    let mut storage_tex = 0u32;
    let mut sampler = 0u32;
    let mut first_tex_slot: Option<u32> = None;
    let mut budget = MAX_SCAN;
    let mut table_slot = 0u32;
    for r in ranges {
        if budget == 0 {
            break;
        }
        let start = r.first as usize;
        let want = (r.count as usize).min(budget);
        let end = start.saturating_add(want).min(slots.len());
        if start < end {
            for (i, slot) in slots[start..end].iter().enumerate() {
                let rel = table_slot.saturating_add(i as u32);
                match slot {
                    CpuDescriptorSlot::Empty => empty = empty.saturating_add(1),
                    CpuDescriptorSlot::Shader(Descriptor::Buffer(_)) => {
                        buffer = buffer.saturating_add(1);
                    }
                    CpuDescriptorSlot::Shader(Descriptor::Texture(_)) => {
                        tex = tex.saturating_add(1);
                        if first_tex_slot.is_none() {
                            first_tex_slot = Some(rel);
                        }
                    }
                    CpuDescriptorSlot::Shader(Descriptor::StorageTexture(_)) => {
                        storage_tex = storage_tex.saturating_add(1);
                        if first_tex_slot.is_none() {
                            first_tex_slot = Some(rel);
                        }
                    }
                    CpuDescriptorSlot::Shader(
                        Descriptor::Sampler(_) | Descriptor::SamplerEx(_),
                    ) => {
                        sampler = sampler.saturating_add(1);
                    }
                    _ => {}
                }
            }
            budget -= end - start;
        }
        table_slot = table_slot.saturating_add(r.count);
    }
    (empty, buffer, tex, storage_tex, sampler, first_tex_slot)
}

#[derive(Default)]
pub(super) struct PhaseRootState {
    pub(super) bound: bool,
    pub(super) params: Vec<RootParamMeta>,
    /// Root-signature parameters from the currently bound PSO for this phase, when known.
    ///
    /// Preserved across `Set*RootSignature` (`clear`), cleared on `Reset`, `ClearState`, or
    /// binding an unavailable PSO (`clear_all` / `pso_params = None`).
    pub(super) pso_params: Option<Arc<Vec<RootParamMeta>>>,
    pub(super) constants: HashMap<u32, Vec<u32>>,
    pub(super) descriptors: HashMap<u32, (u64, u64)>,
    pub(super) tables: HashMap<u32, BoundTable>,
    pub(super) dirty: bool,
}

impl PhaseRootState {
    pub(super) fn clear(&mut self) {
        self.bound = false;
        self.params.clear();
        self.constants.clear();
        self.descriptors.clear();
        self.tables.clear();
        self.dirty = false;
    }

    pub(super) fn clear_all(&mut self) {
        self.clear();
        self.pso_params = None;
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn replay(
        &mut self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        phase_name: &'static str,
        replay_ops: &mut Vec<ReplayOp>,
    ) -> GpuResult<()> {
        self.replay_with_bound_tables(host, cmd, phase_name, replay_ops, None, None)
    }

    pub(super) fn replay_with_bound_tables(
        &mut self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        phase_name: &'static str,
        replay_ops: &mut Vec<ReplayOp>,
        mut bound_table_ranges: Option<&mut Vec<(Arc<HeapEntry>, u32, u32)>>,
        pso_ordinal: Option<u64>,
    ) -> GpuResult<()> {
        let mut first_err: Option<gantry_host_api::GpuError> = None;
        for (&param, words) in &self.constants {
            match host.set_root_constants(cmd, RootConstants::new(param, words)) {
                Ok(()) => replay_ops.push(ReplayOp::SetRootConstants {
                    parameter: param,
                    data: words.clone(),
                }),
                Err(e) => {
                    crate::trace::trace_cmdlist_root_flush_err(
                        phase_name,
                        "constants",
                        param,
                        crate::trace::classify_host_pipeline_error(&e),
                    );
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        for (&param, &(address, size)) in &self.descriptors {
            let desc = RootDescriptor {
                parameter: param,
                address,
                size,
            };
            match host.set_root_descriptor(cmd, desc) {
                Ok(()) => replay_ops.push(ReplayOp::SetRootDescriptor(desc)),
                Err(e) => {
                    crate::trace::trace_cmdlist_root_flush_err(
                        phase_name,
                        "descriptor",
                        param,
                        crate::trace::classify_host_pipeline_error(&e),
                    );
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        let pso_params = self.pso_params.as_deref().map(Vec::as_slice);
        for (&param, bound) in &self.tables {
            let effective_ranges: Cow<'_, [DescriptorRange]> = if let Some(RootParamMeta::Table {
                ranges: pso_ranges,
                ..
            }) =
                pso_params.and_then(|ps| ps.get(param as usize))
                && let (Some(host_heap), Some(first_range)) =
                    (bound.heap.host_heap_id(), bound.ranges.first())
                && let Some(adapted) = super::roots::build_table_descriptor_ranges(
                    host_heap,
                    bound.heap.desc.ty,
                    bound.heap.desc.num_descriptors,
                    first_range.first,
                    pso_ranges,
                ) {
                if adapted == bound.ranges {
                    Cow::Borrowed(&bound.ranges)
                } else {
                    if let Some(tracked) = bound_table_ranges.as_deref_mut()
                        && !tracked.is_empty()
                    {
                        for range in &adapted {
                            if !tracked.iter().any(|(h, s, c)| {
                                Arc::ptr_eq(h, &bound.heap)
                                    && *s == range.first
                                    && *c == range.count
                            }) {
                                tracked.push((Arc::clone(&bound.heap), range.first, range.count));
                            }
                        }
                    }
                    Cow::Owned(adapted)
                }
            } else {
                Cow::Borrowed(&bound.ranges)
            };
            let emit_table_err = |e: &gantry_host_api::GpuError| {
                if !crate::trace::d3d12_trace_enabled() {
                    return;
                }
                let bound_descs: u64 = effective_ranges
                    .iter()
                    .fold(0u64, |acc, r| acc.saturating_add(u64::from(r.count)));
                let (pso_kind, pso_ranges, pso_descs) = pso_param_table_diag(pso_params, param);
                let (
                    empty_slots,
                    buffer_slots,
                    tex_slots,
                    storage_tex_slots,
                    sampler_slots,
                    first_tex_slot,
                ) = scan_table_slot_summary(&bound.heap, effective_ranges.as_ref());
                let diag = crate::trace::RootFlushTableDiag {
                    heap_kind: heap_kind_token(bound.heap.desc.ty),
                    bound_ranges: effective_ranges.len(),
                    bound_descs,
                    pso_kind,
                    pso_ranges,
                    pso_descs,
                    pso_ordinal,
                    empty_slots,
                    buffer_slots,
                    tex_slots,
                    storage_tex_slots,
                    sampler_slots,
                    first_tex_slot,
                };
                crate::trace::trace_cmdlist_root_flush_table_err(
                    phase_name,
                    param,
                    crate::trace::classify_host_pipeline_error(e),
                    &diag,
                );
            };
            if let Err(e) =
                ensure_table_ranges_written(host, &bound.heap, effective_ranges.as_ref())
            {
                emit_table_err(&e);
                if first_err.is_none() {
                    first_err = Some(e);
                }
                continue;
            }
            match host
                .set_descriptor_table(cmd, DescriptorTable::new(param, effective_ranges.as_ref()))
            {
                Ok(()) => replay_ops.push(ReplayOp::SetDescriptorTable {
                    parameter: param,
                    ranges: effective_ranges.into_owned(),
                }),
                Err(e) => {
                    emit_table_err(&e);
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => {
                self.dirty = false;
                Ok(())
            }
        }
    }
}
/// Deferred bottom-of-pipe guest-memory store recorded on Xbox command-list slots 71 and 72.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PendingBottomOfPipeWrite {
    /// Atomic 32-bit `Release` store (`Write32BitValueBottomOfPipeX`, slot 71).
    U32 { address: u64, value: u32 },
    /// Atomic 64-bit `Release` store (`Write64BitValueBottomOfPipeX`, slot 72).
    U64 { address: u64, value: u64 },
}
/// Deferred guest-UMA memory-to-memory copy recorded via Xbox slot 62 (`CopyMemoryToMemoryX`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PendingGuestUmaCopy {
    /// Destination guest virtual address.
    pub(crate) dst_va: u64,
    /// Source guest virtual address.
    pub(crate) src_va: u64,
    /// Byte length to copy (always `> 0`).
    pub(crate) size: u64,
    /// Caller-supplied flags word.
    pub(crate) flags: u32,
}

/// Owned aligned zero-initialized Rust heap buffer backing a slot-148 inline upload chunk when
/// no guest `GuestResourceAllocator` allocation is active.
pub(super) struct AlignedHeapBlock {
    ptr: std::ptr::NonNull<u8>,
    layout: std::alloc::Layout,
}

// SAFETY: `AlignedHeapBlock` uniquely owns its heap allocation from `std::alloc::alloc_zeroed`,
// and raw pointers derived from it are synchronized via `Recording` and GPU retirement before
// `Drop` calls `std::alloc::dealloc`.
unsafe impl Send for AlignedHeapBlock {}
unsafe impl Sync for AlignedHeapBlock {}

impl AlignedHeapBlock {
    pub(super) fn new_zeroed(size: usize, align: usize) -> Option<Self> {
        if size == 0 || !align.is_power_of_two() {
            return None;
        }
        let layout = std::alloc::Layout::from_size_align(size, align).ok()?;
        // SAFETY: `size > 0` and `layout` was validated by `Layout::from_size_align`.
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        let ptr = std::ptr::NonNull::new(raw)?;
        Some(Self { ptr, layout })
    }

    #[inline]
    pub(super) fn base_addr(&self) -> usize {
        self.ptr.as_ptr() as usize
    }
}

impl Drop for AlignedHeapBlock {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated via `std::alloc::alloc_zeroed(self.layout)`.
        unsafe { std::alloc::dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

/// CPU-writable backing memory owned by one Xbox slot-148 inline command-buffer upload chunk.
///
/// Implements [`crate::exports::GuestMemoryPin`] so `GuestVaSync` fallback blocks retain the CPU
/// backing strictly until after `ResourceInner::drop` destroys the host buffer and any concurrent
/// `UploadTracker::flush_all_mapped` upgrade finishes.
pub(super) enum InlineUploadCpuBacking {
    /// Guest virtual allocation acquired from [`crate::exports::GuestResourceAllocator`].
    Guest {
        allocator: Arc<dyn crate::exports::GuestResourceAllocator>,
        raw_addr: usize,
        attributes: u64,
    },
    /// Process-heap aligned zero-initialized allocation fallback (retained strictly for `Drop`).
    Heap(#[allow(dead_code)] AlignedHeapBlock),
}

impl Drop for InlineUploadCpuBacking {
    fn drop(&mut self) {
        if let InlineUploadCpuBacking::Guest {
            allocator,
            raw_addr,
            attributes,
        } = self
        {
            allocator.free(*raw_addr, *attributes);
        }
    }
}

impl crate::exports::GuestMemoryPin for InlineUploadCpuBacking {}

/// Host-GPU synchronization backing for an Xbox slot-148 inline command-buffer upload chunk.
pub(super) enum InlineUploadBacking {
    /// Zero-copy GPU-visible buffer created via `HostGpu::import_host_buffer`.
    Imported {
        import_range: Option<crate::resource::HostImportRangeGuard>,
        cpu_backing: InlineUploadCpuBacking,
    },
    /// `MemoryClass::Upload` host buffer synchronized on `Close` and `ExecuteCommandLists` via
    /// `UploadTracker` (`GuestVaSync`), which owns both `buf_id` destruction and `cpu_backing`.
    GuestVaSync { resource_inner: Arc<ResourceInner> },
    /// Standalone `MemoryClass::Upload` fallback used when no `UploadTracker` is wired (e.g.
    /// unit tests creating a command list directly via `new_xbox_command_list`).
    HostUploadFallback { cpu_backing: InlineUploadCpuBacking },
}

/// Per-command-list bump-allocated upload chunk created by Xbox slot 148.
///
/// Retained across `ClearState`, `Close`, and `ExecuteCommandLists` (including resubmission) and
/// retired only on `Reset` or `Drop` after GPU completion is confirmed.
pub(super) struct InlineUploadBlock {
    pub(super) buf_id: BufferId,
    pub(super) usable_base: usize,
    pub(super) usable_size: u64,
    pub(super) cursor: u64,
    pub(super) backing: InlineUploadBacking,
}

impl InlineUploadBlock {
    /// Bump-allocate `size` bytes aligned to `effective_align` inside this block while preserving
    /// at least `min_tail` remaining bytes from the returned pointer to the end of the block.
    ///
    /// Zero-initializes `[ptr .. ptr + size)` before returning.
    pub(super) fn try_bump_alloc(
        &mut self,
        size: u64,
        effective_align: u64,
        min_tail: u64,
    ) -> Option<*mut u8> {
        let base = self.usable_base as u64;
        if !base.is_multiple_of(effective_align) {
            return None;
        }
        let aligned_off = super::copy::align_up_u64(self.cursor, effective_align)?;
        let end_off = aligned_off.checked_add(size)?;
        let tail_end = aligned_off.checked_add(size.max(min_tail))?;
        if end_off > self.usable_size || tail_end > self.usable_size {
            return None;
        }
        let aligned_addr = base.checked_add(aligned_off)?;
        let addr_usize = usize::try_from(aligned_addr).ok()?;
        let size_usize = usize::try_from(size).ok()?;
        self.cursor = end_off;
        let ptr = addr_usize as *mut u8;
        // SAFETY: `[addr_usize .. addr_usize + size_usize)` lies strictly within our owned,
        // committed, CPU-writable `[usable_base .. usable_base + usable_size)` chunk.
        unsafe { ptr.write_bytes(0, size_usize) };
        Some(ptr)
    }

    /// Flush CPU writes into the host `Upload` buffer on `Close()` for non-imported fallbacks.
    pub(super) fn flush_on_close(&self, host: &dyn HostGpu) -> GpuResult<()> {
        match &self.backing {
            InlineUploadBacking::Imported { .. } => Ok(()),
            InlineUploadBacking::GuestVaSync { resource_inner } => {
                resource_inner.flush_upload_if_mapped()
            }
            InlineUploadBacking::HostUploadFallback { .. } => {
                let len = self.cursor.min(self.usable_size);
                if len == 0 {
                    return Ok(());
                }
                let upload_len = super::copy::align_up_u64(len, 4)
                    .unwrap_or(len)
                    .min(self.usable_size);
                let upload_usize = usize::try_from(upload_len).map_err(|_| GpuError::OutOfRange)?;
                // SAFETY: `[self.usable_base .. self.usable_base + upload_usize)` lies inside
                // `cpu_backing`, which is owned by `self`, committed, and initialized.
                let data = unsafe {
                    std::slice::from_raw_parts(self.usable_base as *const u8, upload_usize)
                };
                let mut mapped = host.map_buffer(self.buf_id, 0, upload_len)?;
                let write_res = mapped.write(0, data);
                host.unmap_buffer(mapped);
                write_res
            }
        }
    }

    /// Destroy the host buffer and release all CPU/import resources after GPU quiescence (or when
    /// the command list was never submitted).
    pub(super) fn destroy_after_quiesce(self, host: &dyn HostGpu) {
        match self.backing {
            InlineUploadBacking::Imported {
                import_range,
                cpu_backing,
            } => {
                host.destroy_buffer(self.buf_id);
                drop(import_range);
                drop(cpu_backing);
            }
            InlineUploadBacking::GuestVaSync { resource_inner } => {
                drop(resource_inner);
            }
            InlineUploadBacking::HostUploadFallback { cpu_backing } => {
                host.destroy_buffer(self.buf_id);
                drop(cpu_backing);
            }
        }
    }

    /// Fail closed when GPU completion cannot be confirmed (e.g. device loss): skip destroying
    /// potentially in-flight host buffers and keep any imported/synced CPU backing pinned.
    pub(super) fn leak_on_quiesce_failure(self) {
        match self.backing {
            InlineUploadBacking::Imported {
                import_range,
                cpu_backing,
            } => {
                std::mem::forget(import_range);
                std::mem::forget(cpu_backing);
            }
            InlineUploadBacking::GuestVaSync { resource_inner } => {
                std::mem::forget(resource_inner);
            }
            InlineUploadBacking::HostUploadFallback { cpu_backing } => {
                drop(cpu_backing);
            }
        }
    }
}

pub(super) struct Recording {
    pub(super) list_type: D3D12_COMMAND_LIST_TYPE,
    /// Xbox-origin command list: a deferred host pipeline failure degrades to the same skipped
    /// Unavailable PSO the eager path produces instead of latching a Close() error.
    pub(super) is_xbox: bool,
    pub(super) segments: Vec<Segment>,
    /// `true` when at least one `CommandListKind::Compute` segment was split via
    /// [`Self::split_compute_segment`] since creation or the last `Reset`.
    pub(super) has_split_compute_segments: bool,
    /// Temporary upload staging buffers referenced by recorded commands (e.g. `ClearUAV`,
    /// `RECTLIST`/`QUADLIST` draw lowering, and `CopyTextureRegion`).
    ///
    /// Kept alive until `Reset` or `Drop`, then retired non-blockingly on the submitting queue's
    /// monotonic timeline fence (or destroyed immediately if never submitted).
    pub(super) scratch_buffers: Vec<BufferId>,
    /// Bump-allocated inline command-buffer upload chunks created by Xbox slot 148.
    ///
    /// Kept alive across `ClearState`, `Close`, and `ExecuteCommandLists` and released only on
    /// `Reset` or `Drop` after GPU completion is confirmed.
    pub(super) inline_upload_blocks: Vec<InlineUploadBlock>,
    /// Per-queue `(reaper, latest_ticket)` pairs for submissions that executed this recording
    /// while `scratch_buffers` or `inline_upload_blocks` was non-empty.
    pub(super) scratch_retire_tickets: Vec<(Arc<crate::queue::ScratchBufferReaper>, u64)>,
    /// Deferred `B8G8R8A8_UNORM` -> `DXGI_FORMAT_B4G4R4A4_UNORM` texture-to-buffer repacks.
    ///
    /// Retained until `Reset` or `Drop` (matching `scratch_buffers`) so closed command-list
    /// resubmission repacks consistently after each execution.
    pub(super) pending_b4g4r4a4_readbacks: Vec<PendingB4g4r4a4Readback>,
    /// Xbox placed texture state transitions recorded on this command list, applied only after
    /// `HostGpu::submit` succeeds so unsubmitted or reset barriers never corrupt tracked state.
    pub(super) pending_xbox_texture_transitions:
        Vec<(Arc<XboxTextureGuestBacking>, Option<u32>, ResourceState)>,
    /// Per-resource subresource-0 texture layout/state transitions recorded on this command list,
    /// committed only after `HostGpu::submit` succeeds so unsubmitted or reset lists never
    /// mutate live `ResourceInner` state. Stored as `Weak` so unsubmitted or un-reset command
    /// lists never keep destroyed resources alive.
    pub(super) pending_texture_state_transitions: Vec<(Weak<ResourceInner>, ResourceState)>,
    /// Bottom-of-pipe guest-memory writes recorded via Xbox slots 71 and 72.
    ///
    /// Snapshotted on submit (so resubmission re-triggers them) and cleared on `Reset`,
    /// `ClearState`, and `Drop`.
    pub(super) pending_bop_writes: Vec<PendingBottomOfPipeWrite>,
    /// Deferred guest-UMA memory copies recorded via Xbox slot 62 (`CopyMemoryToMemoryX`).
    ///
    /// Snapshotted on submit (so resubmission replays them) and cleared on `Reset`,
    /// `ClearState`, and `Drop`.
    pub(super) pending_uma_copies: Vec<PendingGuestUmaCopy>,
    /// Deferred query resolutions recorded via `ResolveQueryData`.
    ///
    /// Snapshotted on submit (so resubmission re-materializes them) and cleared on `Reset`,
    /// `ClearState`, and `Drop`.
    pub(super) pending_query_resolves: Vec<PendingQueryResolve>,
    /// Shader-visible descriptor table ranges bound on Xbox-origin command lists.
    ///
    /// Cleared on `Reset` and `ClearState`; mirrored immediately in `record_root_table` and
    /// again (alongside full shader-visible heap scans) before `HostGpu::submit`.
    pub(super) bound_table_ranges: Vec<(Arc<HeapEntry>, u32, u32)>,
    pub(super) closed: bool,
    pub(super) submitted_since_reset: bool,
    pub(super) in_pass: bool,
    /// Optional device timeline used to pin an active recording epoch while this command list is
    /// recording host commands or closed-unsubmitted.
    pub(super) device_timeline: Option<Arc<crate::resource::DeviceTimeline>>,
    /// Active recording epoch pinned on `device_timeline` once host commands are recorded; held
    /// across `Close` and released on `Reset`, `Drop`, or transitioned to a submitted queue ticket
    /// in `ExecuteCommandLists`.
    pub(super) recording_epoch: Option<u64>,
    pub(super) bound_rtvs: Vec<TextureViewId>,
    pub(super) bound_rtv0_dims: Option<(u32, u32)>,
    pub(super) bound_rtv0_tex_id: Option<TextureId>,
    pub(super) last_drawn_rtv0: Option<Weak<ResourceInner>>,
    pub(super) bound_dsv: Option<TextureViewId>,
    pub(super) compute_root: PhaseRootState,
    pub(super) graphics_root: PhaseRootState,
    pub(super) compute_pso: Option<Arc<OwnedComputePipeline>>,
    /// Workgroup dimensions (`LocalSize` / resolved `LocalSizeId`) of `compute_pso`, or `[1, 1, 1]`.
    pub(super) compute_workgroup_size: [u32; 3],
    /// Whether `compute_pso`'s `"main"` entry converts unrooted addresses to `PhysicalStorageBuffer`.
    pub(super) compute_pso_uses_unrooted_bda: bool,
    /// Whether `compute_pso`'s `"main"` entry (or a reachable helper) executes `OpBitcast` from a
    /// non-PSB value directly to `PhysicalStorageBuffer`.
    pub(super) compute_pso_uses_unbounded_psb_bitcast: bool,
    pub(super) graphics_pso: Option<BoundGraphicsPso>,
    /// Whether `graphics_pso`'s vertex/mesh or fragment `"main"` entry converts unrooted addresses
    /// to `PhysicalStorageBuffer`.
    pub(super) graphics_pso_uses_unrooted_bda: bool,
    /// Whether `graphics_pso`'s vertex/mesh or fragment `"main"` entry (or a reachable helper)
    /// executes `OpBitcast` from a non-PSB value directly to `PhysicalStorageBuffer`.
    pub(super) graphics_pso_uses_unbounded_psb_bitcast: bool,
    pub(super) unavailable_compute_pso: Option<UnavailablePsoInfo>,
    pub(super) unavailable_graphics_pso: Option<UnavailablePsoInfo>,
    pub(super) bound_graphics_variant: Option<GraphicsPipelineId>,
    pub(super) topology: Option<PrimitiveTopology>,
    pub(super) raw_topology: D3D_PRIMITIVE_TOPOLOGY,
    pub(super) descriptor_heaps: Vec<Arc<OwnedDescriptorHeap>>,
    /// Every compute pipeline bound on this command list since creation/`Reset`.
    pub(super) retained_compute_pipelines: Vec<Arc<OwnedComputePipeline>>,
    /// Every graphics pipeline template bound on this command list since creation/`Reset`.
    pub(super) retained_graphics_pipelines: Vec<Arc<GraphicsPipelineTemplate>>,
    /// Every mesh pipeline bound on this command list since creation/`Reset`.
    pub(super) retained_mesh_pipelines: Vec<Arc<crate::pipeline::MeshPipelineTemplate>>,
    /// Every descriptor heap bound on this command list since creation/`Reset`.
    pub(super) retained_descriptor_heaps: Vec<Arc<OwnedDescriptorHeap>>,
    /// Every effective root signature referenced by bound PSOs since creation/`Reset`.
    /// Declared after pipeline/heap retention so pipelines drop before root signatures.
    pub(super) retained_root_signatures: Vec<Arc<OwnedRootSignature>>,
    pub(super) viewports: Vec<Viewport>,
    pub(super) scissors: Vec<ScissorRect>,
    pub(super) stencil_ref: Option<u32>,
    pub(super) blend_factor: Option<[f32; 4]>,
    /// Persisted dynamic depth-bounds range `[min_depth, max_depth]` set via Xbox slot 70
    /// (`OMSetDepthBounds`). Always holds a Gantry-valid range (`0.0 <= min <= max <= 1.0`, after
    /// D3D12 `NaN -> 0.0` conversion); inverted post-conversion ranges clear this field to `None`
    /// so stale bounds are never replayed. Replayed on graphics-segment creation and render-pass
    /// open when `host.features().depth_bounds` is enabled, and cleared on `Reset`/`ClearState`.
    ///
    /// Graphics PSO streams whose `DEPTH_STENCIL1` sets `depth_bounds_test_enable != 0` enable
    /// `DepthState::depth_bounds_test` when `host.features().depth_bounds` is enabled and a valid
    /// depth format is attached; otherwise stream creation fails closed with `E_NOTIMPL`.
    ///
    /// Residual limitation: inverted post-conversion ranges (`min > max`) still clear this field
    /// rather than performing fail-all draw blanking, because Gantry refuses `min > max`.
    pub(super) depth_bounds: Option<(f32, f32)>,
    pub(super) vertex_buffers: Vec<(u32, Vec<VertexBufferView>)>,
    pub(super) guest_vertex_buffers: BTreeMap<u32, (VertexBufferView, D3D12_VERTEX_BUFFER_VIEW)>,
    pub(super) index_buffer: Option<IndexBufferView>,
    pub(super) guest_index_buffer: Option<(IndexBufferView, D3D12_INDEX_BUFFER_VIEW)>,
    pub(super) last_error: Option<gantry_host_api::GpuError>,
    pub(super) last_error_op: Option<&'static str>,
    /// Last validated slot-131 scalar flag pair, or `None` after creation/reset/clear.
    pub(super) ext_slot_131: Option<(u32, u32)>,
    /// Last validated slot-132 scalar flag word, or `None` after creation/reset/clear.
    pub(super) ext_slot_132: Option<u32>,
    /// Accepted slot-131 call count since creation/reset/clear.
    pub(super) ext_slot_131_accepted: u64,
    /// Accepted slot-132 call count since creation/reset/clear.
    pub(super) ext_slot_132_accepted: u64,
    /// Inspector-local skip events recorded strictly while `frame_inspect::is_capturing()` is true.
    /// Remains empty (zero heap allocation) during normal execution.
    pub(super) local_skip_events: Vec<crate::frame_inspect::LocalSkipEvent>,
}

/// Bound graphics-phase pipeline state (`Vertex` template or `Mesh` pipeline).
#[derive(Clone)]
pub(super) enum BoundGraphicsPso {
    Vertex(Arc<GraphicsPipelineTemplate>),
    Mesh(Arc<crate::pipeline::MeshPipelineTemplate>),
}

impl BoundGraphicsPso {
    pub(super) fn as_vertex(&self) -> Option<&Arc<GraphicsPipelineTemplate>> {
        match self {
            Self::Vertex(tmpl) => Some(tmpl),
            Self::Mesh(_) => None,
        }
    }

    pub(super) fn is_mesh(&self) -> bool {
        matches!(self, Self::Mesh(_))
    }
}

impl Recording {
    pub(super) fn descriptor_heap_ids(&self) -> Vec<DescriptorHeapId> {
        self.descriptor_heaps.iter().map(|h| h.id()).collect()
    }

    pub(super) fn retain_compute_pipeline(&mut self, pipeline: &Arc<OwnedComputePipeline>) {
        if !self
            .retained_compute_pipelines
            .iter()
            .any(|cur| Arc::ptr_eq(cur, pipeline))
        {
            self.retained_compute_pipelines.push(Arc::clone(pipeline));
        }
    }

    pub(super) fn retain_graphics_pipeline(&mut self, tmpl: &Arc<GraphicsPipelineTemplate>) {
        if !self
            .retained_graphics_pipelines
            .iter()
            .any(|cur| Arc::ptr_eq(cur, tmpl))
        {
            self.retained_graphics_pipelines.push(Arc::clone(tmpl));
        }
    }

    pub(super) fn retain_mesh_pipeline(
        &mut self,
        pso: &Arc<crate::pipeline::MeshPipelineTemplate>,
    ) {
        if !self
            .retained_mesh_pipelines
            .iter()
            .any(|cur| Arc::ptr_eq(cur, pso))
        {
            self.retained_mesh_pipelines.push(Arc::clone(pso));
        }
    }

    pub(super) fn retain_descriptor_heap(&mut self, heap: &Arc<OwnedDescriptorHeap>) {
        if !self
            .retained_descriptor_heaps
            .iter()
            .any(|cur| Arc::ptr_eq(cur, heap))
        {
            self.retained_descriptor_heaps.push(Arc::clone(heap));
        }
    }

    pub(super) fn retain_root_signature(&mut self, rs: &Arc<OwnedRootSignature>) {
        if !self
            .retained_root_signatures
            .iter()
            .any(|cur| Arc::ptr_eq(cur, rs))
        {
            self.retained_root_signatures.push(Arc::clone(rs));
        }
    }

    pub(super) fn active_segment(&self) -> Option<&Segment> {
        self.segments.last()
    }

    pub(super) fn ensure_recording_epoch(&mut self) {
        if self.closed {
            return;
        }
        if self.recording_epoch.is_none()
            && let Some(ref timeline) = self.device_timeline
        {
            self.recording_epoch = Some(timeline.pin_recording_epoch());
        }
    }

    pub(super) fn release_recording_epoch(&mut self) {
        if let Some(epoch) = self.recording_epoch.take()
            && let Some(ref timeline) = self.device_timeline
        {
            timeline.release_recording_epoch(epoch);
        }
    }

    pub(super) fn transition_recording_epoch_to_submitted(
        &mut self,
        reaper: &Arc<crate::queue::ScratchBufferReaper>,
        ticket: u64,
    ) {
        if let Some(epoch) = self.recording_epoch.take()
            && let Some(ref timeline) = self.device_timeline
        {
            timeline.transition_epoch_to_submitted(epoch, reaper, ticket);
        }
    }

    pub(super) fn active_segment_id_pinned(&mut self) -> Option<CommandListId> {
        if self.closed {
            return None;
        }
        let id = self.segments.last()?.id;
        self.ensure_recording_epoch();
        Some(id)
    }

    pub(super) fn record_err_for(&mut self, op: &'static str, res: GpuResult<()>) {
        if let Err(e) = res {
            if self.last_error.is_none() {
                self.last_error = Some(e);
                self.last_error_op = Some(op);
            }
        }
    }

    pub(super) fn record_err(&mut self, res: GpuResult<()>) {
        if let Err(e) = res {
            if self.last_error.is_none() {
                self.last_error = Some(e);
            }
        }
    }

    pub(super) fn push_replay_op(&mut self, op: ReplayOp) {
        if let Some(seg) = self.segments.last_mut() {
            seg.replay_ops.push(op);
        }
    }

    pub(super) fn record_frame_inspect_skip(
        &mut self,
        class: &'static str,
        pso_ordinal: Option<u64>,
        reason: &'static str,
    ) {
        let local_pass_index = if self.in_pass {
            let pass_count = self
                .segments
                .iter()
                .flat_map(|s| s.replay_ops.iter())
                .filter(|op| matches!(op, ReplayOp::BeginRenderPass { .. }))
                .count();
            pass_count
                .checked_sub(1)
                .and_then(|n| u32::try_from(n).ok())
        } else {
            None
        };
        if self.local_skip_events.len() < 4096 {
            let replay_op_index = u32::try_from(
                self.segments
                    .iter()
                    .map(|s| s.replay_ops.len())
                    .sum::<usize>(),
            )
            .unwrap_or(u32::MAX);
            // Compute skip guards run before `flush_compute_root` emits `SetDescriptorTable` ops,
            // so the bound UAVs must be read from the live compute root state here.
            let bound_uav_views = if class.ends_with("_dispatches") {
                let mut bound: Vec<(&u32, &BoundTable)> = self.compute_root.tables.iter().collect();
                bound.sort_unstable_by_key(|(param, _)| **param);
                crate::frame_inspect::collect_bound_uav_views(
                    bound
                        .iter()
                        .map(|(_, t)| (t.heap.as_ref(), t.ranges.as_slice())),
                )
            } else {
                Vec::new()
            };
            self.local_skip_events
                .push(crate::frame_inspect::LocalSkipEvent {
                    class,
                    pso_ordinal,
                    reason,
                    local_pass_index,
                    replay_op_index,
                    bound_uav_views,
                });
        }
    }

    pub(super) fn record_op_for(
        &mut self,
        op_name: &'static str,
        res: GpuResult<()>,
        op: ReplayOp,
    ) {
        if res.is_ok() {
            self.push_replay_op(op);
        } else {
            self.record_err_for(op_name, res);
        }
    }

    pub(super) fn record_op(&mut self, res: GpuResult<()>, op: ReplayOp) {
        let op_name = op.op_name();
        self.record_op_for(op_name, res, op);
    }

    pub(super) fn flush_graphics_root(
        &mut self,
        host: &Arc<dyn HostGpu>,
        cmd: CommandListId,
    ) -> Result<(), &'static str> {
        if self.graphics_pso.is_none() {
            return Err("no_graphics_pipeline");
        }
        if !self.graphics_root.dirty {
            return Ok(());
        }
        let pso_ordinal = if crate::trace::d3d12_trace_enabled() {
            self.bound_graphics_variant
                .and_then(|id| crate::frame_inspect::lookup_graphics_pso_ordinal(host, id))
        } else {
            None
        };
        let mut ops = Vec::new();
        let res = self.graphics_root.replay_with_bound_tables(
            &**host,
            cmd,
            "graphics",
            &mut ops,
            Some(&mut self.bound_table_ranges),
            pso_ordinal,
        );
        if let Some(seg) = self.segments.last_mut() {
            seg.replay_ops.extend(ops);
        }
        match res {
            Ok(()) => Ok(()),
            Err(e) => {
                let reason = crate::trace::classify_host_pipeline_error(&e);
                self.record_err_for("FlushGraphicsRoot", Err(e));
                Err(reason)
            }
        }
    }

    pub(super) fn flush_compute_root(
        &mut self,
        host: &Arc<dyn HostGpu>,
        cmd: CommandListId,
    ) -> Result<(), &'static str> {
        if self.compute_pso.is_none() {
            return Err("no_compute_pipeline");
        }
        if !self.compute_root.dirty {
            return Ok(());
        }
        let pso_ordinal = if crate::trace::d3d12_trace_enabled() {
            self.compute_pso
                .as_ref()
                .and_then(|p| crate::frame_inspect::lookup_compute_pso_ordinal(host, p.id()))
        } else {
            None
        };
        let mut ops = Vec::new();
        let res = self.compute_root.replay_with_bound_tables(
            &**host,
            cmd,
            "compute",
            &mut ops,
            Some(&mut self.bound_table_ranges),
            pso_ordinal,
        );
        if let Some(seg) = self.segments.last_mut() {
            seg.replay_ops.extend(ops);
        }
        match res {
            Ok(()) => Ok(()),
            Err(e) => {
                let reason = crate::trace::classify_host_pipeline_error(&e);
                self.record_err_for("FlushComputeRoot", Err(e));
                Err(reason)
            }
        }
    }

    /// Bind the variant of the current graphics PSO for the effective topology.
    ///
    /// Returns `false` when deferred host materialization failed (the error is latched and the
    /// PSO binding is dropped), so callers can fail closed instead of drawing without a pipeline.
    pub(super) fn ensure_graphics_variant(
        &mut self,
        host: &dyn HostGpu,
        cmd: CommandListId,
    ) -> bool {
        let Some(bound) = &self.graphics_pso else {
            return true;
        };
        match bound {
            BoundGraphicsPso::Vertex(tmpl) => {
                let wanted_topo = self.topology.unwrap_or(tmpl.base_topology);
                // Lock hierarchy: the (per-command-list) recording mutex is held by the caller
                // here, then the template's single-flight cache (leaf locks only). The
                // materializing leader never takes any recording lock, so this wait cannot
                // deadlock. Base variants are already materialized at `SetPipelineState` (outside
                // the recording lock); only topology-override variants can compile here.
                match tmpl.get_or_create(host, wanted_topo) {
                    Ok(pipe_id) => {
                        tmpl.note_bound();
                        if let Some(meta) = tmpl.resolved_meta() {
                            self.graphics_pso_uses_unrooted_bda = meta.uses_unrooted_bda;
                            self.graphics_pso_uses_unbounded_psb_bitcast =
                                meta.uses_unbounded_psb_bitcast;
                        }
                        if self.bound_graphics_variant != Some(pipe_id) {
                            let r = host.bind_graphics_pipeline(cmd, pipe_id);
                            if r.is_ok() {
                                self.push_replay_op(ReplayOp::BindGraphicsPipeline(pipe_id));
                                self.bound_graphics_variant = Some(pipe_id);
                                self.graphics_root.dirty = true;
                            } else {
                                self.record_err_for("SetPipelineState", r);
                            }
                        }
                    }
                    Err(e) => {
                        self.fail_deferred_graphics_bind(PsoTraceStage::Vertex, e);
                        return false;
                    }
                }
            }
            BoundGraphicsPso::Mesh(mesh) => {
                // Already materialized at `SetPipelineState`; a hit here never compiles. Should
                // it ever have to (no host handle yet), the single-flight leader still takes no
                // recording lock, so waiting here cannot deadlock.
                match mesh.get_or_create(host) {
                    Ok(pipe_id) => {
                        mesh.note_bound();
                        if self.bound_graphics_variant != Some(pipe_id) {
                            let r = host.bind_graphics_pipeline(cmd, pipe_id);
                            if r.is_ok() {
                                self.push_replay_op(ReplayOp::BindGraphicsPipeline(pipe_id));
                                self.bound_graphics_variant = Some(pipe_id);
                                self.graphics_root.dirty = true;
                            } else {
                                self.record_err_for("SetPipelineState", r);
                            }
                        }
                    }
                    Err(e) => {
                        self.fail_deferred_graphics_bind(PsoTraceStage::Mesh, e);
                        return false;
                    }
                }
            }
        }
        true
    }

    /// Handle a failed deferred graphics/mesh host materialization at bind time (the failure was
    /// already counted and traced by the template when it was fresh).
    ///
    /// Windows-origin lists fail closed: the error is latched for Close(). Xbox-origin lists
    /// mirror the eager Unavailable PSO fallback instead (draws skip, Close() stays S_OK,
    /// a later valid PSO bind works). Either way the previous binding is dropped so no draw can
    /// run a stale pipeline.
    pub(super) fn fail_deferred_graphics_bind(&mut self, stage: PsoTraceStage, err: GpuError) {
        if self.is_xbox {
            self.apply_unavailable_pso(UnavailablePsoInfo {
                stage,
                ordinal: None,
                reason: crate::trace::classify_host_pipeline_error(&err),
            });
        } else {
            self.record_err_for("SetPipelineState", Err(err));
            self.graphics_pso = None;
            self.bound_graphics_variant = None;
        }
    }

    /// Xbox-origin counterpart of [Self::fail_deferred_graphics_bind] for compute.
    pub(super) fn fail_deferred_compute_bind(&mut self, err: GpuError) {
        if self.is_xbox {
            self.apply_unavailable_pso(UnavailablePsoInfo {
                stage: PsoTraceStage::Compute,
                ordinal: None,
                reason: crate::trace::classify_host_pipeline_error(&err),
            });
        } else {
            self.record_err_for("SetPipelineState", Err(err));
            self.compute_pso = None;
            self.compute_workgroup_size = [1, 1, 1];
            self.compute_pso_uses_unrooted_bda = false;
            self.compute_pso_uses_unbounded_psb_bitcast = false;
            self.compute_root.pso_params = None;
        }
    }

    /// Bind an Unavailable PSO: remember why it is unavailable (so draws/dispatches skip) and
    /// drop the previous live binding of the matching phase.
    pub(super) fn apply_unavailable_pso(&mut self, info: UnavailablePsoInfo) {
        match info.stage {
            PsoTraceStage::Compute => {
                self.unavailable_compute_pso = Some(info);
                self.compute_pso = None;
                self.compute_workgroup_size = [1, 1, 1];
                self.compute_pso_uses_unrooted_bda = false;
                self.compute_pso_uses_unbounded_psb_bitcast = false;
                self.compute_root.pso_params = None;
            }
            PsoTraceStage::Vertex | PsoTraceStage::Pixel | PsoTraceStage::Mesh => {
                self.unavailable_graphics_pso = Some(info);
                self.graphics_pso = None;
                self.graphics_pso_uses_unrooted_bda = false;
                self.graphics_pso_uses_unbounded_psb_bitcast = false;
                self.graphics_root.pso_params = None;
                self.bound_graphics_variant = None;
            }
        }
    }

    fn replay_dynamic_om_state(&mut self, host: &dyn HostGpu, cmd: CommandListId) {
        let features = host.features();
        if let Some(f) = self.blend_factor
            && features.blend_factor
        {
            let r = host.set_blend_factor(cmd, f);
            self.record_op(r, ReplayOp::SetBlendFactor(f));
        }
        if let Some(s) = self.stencil_ref
            && features.stencil_reference
        {
            let r = host.set_stencil_reference(cmd, s);
            self.record_op(r, ReplayOp::SetStencilReference(s));
        }
        if let Some((min_depth, max_depth)) = self.depth_bounds
            && features.depth_bounds
        {
            let r = host.set_depth_bounds(cmd, min_depth, max_depth);
            self.record_op(r, ReplayOp::SetDepthBounds(min_depth, max_depth));
        }
    }

    pub(super) fn ensure_segment_kind(
        &mut self,
        host: &dyn HostGpu,
        wanted: CommandListKind,
    ) -> Option<CommandListId> {
        if self.closed {
            return None;
        }
        self.ensure_recording_epoch();
        if let Some(seg) = self.segments.last() {
            if seg.kind == wanted && !seg.ended {
                return Some(seg.id);
            }
        }
        // End current pass and current segment if switching kind on a DIRECT list.
        if self.in_pass {
            if let Some(seg) = self.segments.last() {
                let r = host.end_render_pass(seg.id);
                self.record_op(r, ReplayOp::EndRenderPass);
            }
            self.in_pass = false;
        }
        if let Some(seg) = self.segments.last_mut() {
            if !seg.ended {
                let seg_id = seg.id;
                seg.ended = true;
                let r = host.end_command_list(seg_id);
                self.record_err_for("EndCommandList", r);
            }
        }
        match host.create_command_list(wanted) {
            Ok(id) => {
                if let Err(e) = host.begin_command_list(id) {
                    self.record_err_for("BeginCommandList", Err(e));
                    host.destroy_command_list(id);
                    return None;
                }
                self.segments.push(Segment {
                    id,
                    kind: wanted,
                    ended: false,
                    dispatch_count: 0,
                    replay_ops: Vec::new(),
                });
                // Replay retained state onto the newly created segment.
                if !self.descriptor_heaps.is_empty() && host.features().descriptor_heap_roots {
                    let heaps = self.descriptor_heap_ids();
                    let r = host.set_descriptor_heaps(id, &heaps);
                    if r.is_ok() {
                        self.push_replay_op(ReplayOp::SetDescriptorHeaps(heaps));
                    } else {
                        self.record_err_for("SetDescriptorHeaps", r);
                    }
                }
                match wanted {
                    CommandListKind::Compute => {
                        if let Some(pso) = self.compute_pso.as_ref() {
                            let pso_id = pso.id();
                            let r = host.bind_compute_pipeline(id, pso_id);
                            self.record_op(r, ReplayOp::BindComputePipeline(pso_id));
                        }
                        self.compute_root.dirty = true;
                    }
                    CommandListKind::Graphics => {
                        self.bound_graphics_variant = None;
                        self.ensure_graphics_variant(host, id);
                        self.graphics_root.dirty = true;
                        if !self.viewports.is_empty() {
                            let r = host.set_viewports(id, &self.viewports);
                            if r.is_ok() {
                                let vps = self.viewports.clone();
                                self.push_replay_op(ReplayOp::SetViewports(vps));
                            } else {
                                self.record_err_for("RSSetViewports", r);
                            }
                        }
                        if !self.scissors.is_empty() {
                            let r = host.set_scissors(id, &self.scissors);
                            if r.is_ok() {
                                let scs = self.scissors.clone();
                                self.push_replay_op(ReplayOp::SetScissors(scs));
                            } else {
                                self.record_err_for("RSSetScissorRects", r);
                            }
                        }
                        self.replay_dynamic_om_state(host, id);
                        let mut vb_err = None;
                        let mut ok_vbs = Vec::new();
                        for (slot, views) in &self.vertex_buffers {
                            match host.set_vertex_buffers(id, *slot, views) {
                                Ok(()) => ok_vbs.push(ReplayOp::SetVertexBuffers {
                                    first_slot: *slot,
                                    views: views.clone(),
                                }),
                                Err(e) => {
                                    vb_err = Some(e);
                                    break;
                                }
                            }
                        }
                        if let Some(seg) = self.segments.last_mut() {
                            seg.replay_ops.extend(ok_vbs);
                        }
                        if let Some(e) = vb_err {
                            self.record_err_for("IASetVertexBuffers", Err(e));
                        }
                        if let Some(ib) = self.index_buffer {
                            let r = host.set_index_buffer(id, ib);
                            self.record_op(r, ReplayOp::SetIndexBuffer(ib));
                        }
                    }
                    CommandListKind::Copy => {}
                }
                Some(id)
            }
            Err(e) => {
                self.record_err_for("CreateCommandList", Err(e));
                None
            }
        }
    }

    /// End the active open `CommandListKind::Compute` segment and open a fresh `Compute` segment,
    /// replaying descriptor heaps and the bound compute PSO and marking `compute_root.dirty = true`
    /// so the next dispatch flushes root bindings onto the new segment.
    pub(super) fn split_compute_segment(&mut self, host: &dyn HostGpu) -> Option<CommandListId> {
        if self.closed {
            return None;
        }
        if let Some(seg) = self.segments.last_mut()
            && seg.kind == CommandListKind::Compute
            && !seg.ended
        {
            let seg_id = seg.id;
            seg.ended = true;
            let r = host.end_command_list(seg_id);
            self.record_err_for("EndCommandList", r);
        }
        let next_id = self.ensure_segment_kind(host, CommandListKind::Compute)?;
        self.has_split_compute_segments = true;
        Some(next_id)
    }

    /// Return the active open `Compute` segment for a dispatch, splitting onto a fresh `Compute`
    /// segment first if the current segment already reached [`COMPUTE_SEGMENT_MAX_DISPATCHES`].
    pub(super) fn ensure_compute_segment_for_dispatch(
        &mut self,
        host: &dyn HostGpu,
    ) -> Option<CommandListId> {
        let needs_split = self.active_segment().is_some_and(|seg| {
            seg.kind == CommandListKind::Compute
                && !seg.ended
                && seg.dispatch_count >= COMPUTE_SEGMENT_MAX_DISPATCHES
        });
        if needs_split {
            self.split_compute_segment(host)
        } else {
            self.ensure_segment_kind(host, CommandListKind::Compute)
        }
    }

    /// Increment the recorded dispatch counter on the active segment (saturating).
    #[inline]
    pub(super) fn increment_active_segment_dispatch_count(&mut self) {
        if let Some(seg) = self.segments.last_mut() {
            seg.dispatch_count = seg.dispatch_count.saturating_add(1);
        }
    }

    pub(super) fn end_pass_if_active(&mut self, host: &dyn HostGpu) {
        if self.in_pass {
            if let Some(seg) = self.active_segment() {
                let r = host.end_render_pass(seg.id);
                self.record_op(r, ReplayOp::EndRenderPass);
            }
            self.in_pass = false;
        }
    }

    pub(super) fn ensure_pass_open(&mut self, host: &dyn HostGpu) -> Option<CommandListId> {
        let cmd = self.ensure_segment_kind(host, CommandListKind::Graphics)?;
        if !self.ensure_graphics_variant(host, cmd) {
            // Deferred materialization failed: fail closed, never draw with a stale pipeline.
            return None;
        }
        if !self.in_pass {
            if self.bound_rtvs.is_empty() && self.bound_dsv.is_none() {
                return Some(cmd);
            }
            let colors: Vec<ColorAttachment> = self
                .bound_rtvs
                .iter()
                .map(|&v| ColorAttachment::load(v))
                .collect();
            let depth = self.bound_dsv.map(|v| DepthAttachment {
                view: v,
                depth_load: LoadOp::Load,
                depth_store: StoreOp::Store,
                stencil_load: LoadOp::Load,
                stencil_store: StoreOp::Store,
                clear_depth: 0.0,
                clear_stencil: 0,
                read_only: false,
                stencil_read_only: None,
            });
            let mut desc = RenderPassDesc::color(&colors);
            if let Some(d) = depth {
                desc = desc.with_depth(d);
            }
            if let Err(e) = host.begin_render_pass(cmd, &desc) {
                self.record_err_for("BeginRenderPass", Err(e));
                return None;
            }
            self.push_replay_op(ReplayOp::BeginRenderPass {
                colors,
                depth,
                area: None,
            });
            self.in_pass = true;
            // Re-apply dynamic viewport/scissor state inside the newly opened render pass.
            if !self.viewports.is_empty() {
                let r = host.set_viewports(cmd, &self.viewports);
                if r.is_ok() {
                    let vps = self.viewports.clone();
                    self.push_replay_op(ReplayOp::SetViewports(vps));
                } else {
                    self.record_err_for("RSSetViewports", r);
                }
            }
            if !self.scissors.is_empty() {
                let r = host.set_scissors(cmd, &self.scissors);
                if r.is_ok() {
                    let scs = self.scissors.clone();
                    self.push_replay_op(ReplayOp::SetScissors(scs));
                } else {
                    self.record_err_for("RSSetScissorRects", r);
                }
            }
            self.replay_dynamic_om_state(host, cmd);
        }
        Some(cmd)
    }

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

    pub(super) fn draw_diag_info(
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

    pub(super) fn dispatch_diag_info(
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
                    self.push_replay_op(ReplayOp::SetVertexBuffers {
                        first_slot: slot,
                        views: vec![temp_vb],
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
                self.push_replay_op(ReplayOp::Draw(args));
            }
            res
        };

        // Immediately restore every overwritten VB slot on both live host and replay ops.
        for (slot, orig_vb) in bound_for_restore {
            let restore_res = host.set_vertex_buffers(cmd, slot, &[orig_vb]);
            if restore_res.is_ok() {
                self.push_replay_op(ReplayOp::SetVertexBuffers {
                    first_slot: slot,
                    views: vec![orig_vb],
                });
            } else {
                self.record_err_for("IASetVertexBuffers", restore_res);
            }
        }

        TopoLowerOutcome::Handled(draw_res)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_draw_xbox_rectlist_instanced(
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
    pub(super) fn try_draw_xbox_rectlist_indexed(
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
                self.push_replay_op(ReplayOp::SetIndexBuffer(temp_ib));
                let args = DrawIndexedArgs {
                    index_count,
                    instance_count,
                    first_index: 0,
                    base_vertex,
                    first_instance: start_instance,
                };
                let res = host.draw_indexed(cmd, args);
                if res.is_ok() {
                    self.push_replay_op(ReplayOp::DrawIndexed(args));
                }
                if let Some(orig_ib) = self.index_buffer {
                    let restore_res = host.set_index_buffer(cmd, orig_ib);
                    if restore_res.is_ok() {
                        self.push_replay_op(ReplayOp::SetIndexBuffer(orig_ib));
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

    pub(super) fn try_draw_xbox_quadlist_instanced(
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
    pub(super) fn try_draw_xbox_quadlist_indexed(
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
