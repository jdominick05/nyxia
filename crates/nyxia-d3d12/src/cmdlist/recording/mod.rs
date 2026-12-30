//! Command-list recording state, segments, replay log, and lazy root flushing.

mod draw_dispatch;
mod psb_admission;
mod root_dirty;
mod root_flush;
mod skips;
pub(in crate::cmdlist) use root_dirty::RootDirtySet;
pub(in crate::cmdlist) use skips::SkippedCall;
pub(crate) use skips::{Bindings, PendingTable, SkipTextures};
mod state;

pub(crate) use psb_admission::recheck_loop3_late_writes;
pub(in crate::cmdlist) use psb_admission::{
    DiagComputePsbDecision, admit_compute_psb_two_phase,
    diag_compute_psb_shadow_decision_with_shifted, resolve_and_patch_psb_skip_extents,
};
#[cfg(test)]
pub(in crate::cmdlist) use psb_admission::{
    IndirectVaDispatchCtx, diag_compute_psb_shadow_decision,
    diag_compute_psb_shadow_decision_with_rebar, diag_xbox_psb_bitcast_skip_reason,
    xbox_psb_bitcast_skip_reason,
};
#[cfg(test)]
pub(in crate::cmdlist) use state::derive_attachmentless_render_area;

use crate::heap::{CpuDescriptorSlot, HeapEntry};
use crate::host_handle::{OwnedComputePipeline, OwnedDescriptorHeap, OwnedRootSignature};
use crate::pipeline::{GraphicsPipelineTemplate, UnavailablePsoInfo};
use crate::resource::{ResourceInner, XboxTextureGuestBacking};
use crate::root_sig::RootParamMeta;
use crate::trace::d3d12_trace_enabled;
use crate::types::{
    D3D_PRIMITIVE_TOPOLOGY, D3D12_COMMAND_LIST_TYPE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
    D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, D3D12_INDEX_BUFFER_VIEW, D3D12_VERTEX_BUFFER_VIEW,
};
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferFill, BufferTextureCopy, ClearColor, ColorAttachment,
    CommandListKind, DepthAttachment, DescriptorTable, DispatchArgs, DrawArgs, DrawIndexedArgs,
    IndexBufferView, IndirectArgs, Rect, RenderPassDesc, RootConstants, RootDescriptor,
    ScissorRect, TextureCopy, TextureResolve, VertexBufferView, Viewport,
};
use gantry_host_api::descriptor::{
    BufferView, Descriptor, DescriptorKind, DescriptorRange, SamplerDesc,
};
use gantry_host_api::execution::GlobalBarrier;
use gantry_host_api::pipeline::PrimitiveTopology;
use gantry_host_api::resource::{GpuAddress, ResourceState, SubresourceRange};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, GpuError, GpuResult,
    GraphicsPipelineId, HostGpu, TextureId, TextureViewId,
};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Weak};

use super::queries::PendingQueryResolve;
use super::readback::PendingB4g4r4a4Readback;

/// Owned replay record for one `HostGpu` command-list recording call.
///
/// Replayed onto a fresh one-shot [`CommandListId`] only when a closed D3D12 command list is
/// resubmitted (or appears more than once in the same `ExecuteCommandLists` batch), keeping the
/// first submit zero-overhead.
#[derive(Clone, Debug)]
pub(crate) enum ReplayOp {
    /// Marks the next dispatch as RT-timed; records nothing itself.
    RtTimestamp(crate::rt_control::RtTimestampDispatchTag),
    Barriers(Vec<Barrier>),
    GlobalBarriers(Vec<GlobalBarrier>),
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
    SetVaTableRootConstants {
        parameter: u32,
        /// When `true` and replaying in `ShadowArena` mode, bind the shadow-safe VA table
        /// snapshot excluding unshadowed host-imported UMA slabs (`#1036`).
        shadow_safe: bool,
    },
    SetRootDescriptor(RootDescriptor),
    /// Mutating/UAV root descriptor (always promotes `[slab_off, slab_off + size)` to `S_shadow`
    /// on replay when its slab is shadowed, even after shadow refresh or CPU invalidation, `#1066`).
    SetMutatingRootDescriptor(RootDescriptor),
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
            ReplayOp::RtTimestamp(_) => "Dispatch",
            ReplayOp::Barriers(_) => "ResourceBarrier",
            ReplayOp::GlobalBarriers(_) => "GlobalBarrier",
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
            ReplayOp::SetRootConstants { .. } | ReplayOp::SetVaTableRootConstants { .. } => {
                "SetRootConstants"
            }
            ReplayOp::SetRootDescriptor(_) => "SetRootDescriptor",
            ReplayOp::SetMutatingRootDescriptor(_) => "SetMutatingRootDescriptor",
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
            ReplayOp::RtTimestamp(_) => Ok(()),
            ReplayOp::Barriers(barriers) => host.barriers(cmd, barriers),
            ReplayOp::GlobalBarriers(barriers) => host.global_barriers(cmd, barriers),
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
            ReplayOp::SetVaTableRootConstants { .. } => Err(GpuError::InvalidHandle),
            ReplayOp::SetRootDescriptor(desc) | ReplayOp::SetMutatingRootDescriptor(desc) => {
                host.set_root_descriptor(cmd, *desc)
            }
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
/// The lock-free fast path checks the heap's [`crate::heap::WrittenSlotTracker`] with `Acquire`
/// atomic loads only (one load when the whole heap has no unwritten slots left, or one load per
/// covering 64-slot word for `ranges`). Only when a range still has an untracked/unwritten slot
/// does it take the `slots` read lock (and write lock if any `Empty` slot remains), re-checking
/// under the write lock so concurrently populated descriptors are never overwritten.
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
    let written_tracker = heap.written_slots();
    if let Some(tracker) = written_tracker {
        if tracker.all_written() {
            return Ok(());
        }
        let mut all_covered = true;
        for range in ranges {
            let start = range.first as usize;
            let Some(end) = start.checked_add(range.count as usize) else {
                continue;
            };
            if end > heap.desc.num_descriptors as usize {
                continue;
            }
            if !tracker.range_all_written(range.first, range.count) {
                all_covered = false;
                break;
            }
        }
        if all_covered {
            return Ok(());
        }
    }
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
        if !found && let Some(tracker) = written_tracker {
            // Still holding `slots.read()`, so no `mark_empty_slot` (`slots.write()`) can race.
            for range in ranges {
                let start = range.first as usize;
                let Some(end) = start.checked_add(range.count as usize) else {
                    continue;
                };
                if end > cap {
                    continue;
                }
                tracker.mark_written_range(range.first, range.count);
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
                let non_empty_start = idx;
                while idx < end && !matches!(slots[idx], CpuDescriptorSlot::Empty) {
                    idx += 1;
                }
                if let Some(tracker) = written_tracker {
                    tracker
                        .mark_written_range(non_empty_start as u32, (idx - non_empty_start) as u32);
                }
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
                if let Some(tracker) = written_tracker {
                    tracker.mark_written_range(chunk_start_u32, chunk_len_u32);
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

/// Strictly internal bind-time metadata used to classify a root descriptor's guest
/// allocation/mapping extent ONLY at guarded PSB skip-capture time (outside the `rec` mutex).
///
/// Never serialized, traced, or logged. `guest_va` is populated (`!= 0`) only for unclamped UMA
/// descriptors (`is_unclamped_uma == true`); placed descriptors carry `placed_rem_src` only, and
/// ordinary committed buffers store `None`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct GuestExtentBindMeta {
    pub(super) guest_va: u64,
    pub(super) placed_rem_src: Option<(u64, bool)>,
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
    /// Bound root descriptor entries `(host_address, size, optional_buffer_id, extent_meta)`
    /// keyed by root parameter index.
    ///
    /// The `Option<BufferId>` and `Option<GuestExtentBindMeta>` are strictly internal snapshots
    /// for diagnostic attribution at skip-capture time; raw guest VAs are never serialized.
    pub(super) descriptors: HashMap<u32, (u64, u64, Option<BufferId>, Option<GuestExtentBindMeta>)>,
    /// Guest virtual address last bound to each root descriptor parameter index (strictly internal,
    /// never serialized), used for SPIR-V-proven indirect-VA task buffer inspection (`#1060`).
    pub(super) descriptor_guest_vas: HashMap<u32, u64>,
    /// Root descriptor parameters whose pushed size is not the recorded one: the bytes of the
    /// bound entry behind the address. A shader may build its own buffer description from a root
    /// view's address, and a translator that bounds it by this size must not cut it at a shorter
    /// placed buffer over the same address.
    pub(super) descriptor_reach: HashMap<u32, u64>,
    /// Bound root descriptor parameter indices whose recorded span came from an unclamped UMA
    /// auto-import / `GuestVaSync` slab (`is_uma_slab && placed_rem.is_none()` at bind time).
    pub(super) unclamped_uma_descriptors: HashSet<u32>,
    /// Bound root descriptor parameter indices backed by a host-imported UMA slab
    /// (`is_uma_slab == true` at bind time, including placed buffers and `verified_bounded`
    /// `sparse_alias`/`xmem_*` bindings). Used by `ShadowArena` mode so every mutating UMA-slab
    /// descriptor routes into `ShadowArenaOwner` rather than mutating live `ImportedUmaSlab`
    /// memory directly (`#1050`).
    pub(super) uma_slab_descriptors: HashSet<u32>,
    /// Subset of `unclamped_uma_descriptors` whose recorded span was clamped at bind time to a
    /// trustworthy logical extent (`sparse_alias`, `xmem_alloc`, or `xmem_mapping`) while
    /// `NYXIA_DIAG_PSB_UMA_MODE=verified_extent` was active (`#1009`). Always empty when `Off`.
    pub(super) verified_bounded_descriptors: HashSet<u32>,
    /// Bound root descriptor parameter indices backed by a pre-allocated ReBAR-coherent slab
    /// (`is_rebar_coherent == true, is_uma_slab == false`) (`#1075`). Bypass `ShadowArena`
    /// while preserving full `unbounded_psb_bitcast` and slab-bounds validation.
    pub(super) rebar_coherent_descriptors: HashSet<u32>,
    pub(super) tables: HashMap<u32, BoundTable>,
    /// Heap and first slot of tables the host could not bind, such as unbounded ranges; kept
    /// only so that the skipped-work log can still look at their slots. An entry is the latest
    /// bind of its parameter, so it takes precedence over the one in `tables`.
    pub(super) unbound_tables: HashMap<u32, (Arc<HeapEntry>, u32)>,
    pub(super) dirty: RootDirtySet,
    /// Last [`crate::heap::WrittenSlotTracker::empty_slot_epoch`] snapshot verified across all
    /// bound descriptor tables in this phase.
    pub(super) last_empty_slot_epoch: u64,
    /// Kept reusable range buffer for adapting bound descriptor tables against `pso_params`
    /// without per-draw heap allocation.
    range_scratch: Vec<DescriptorRange>,
}

#[allow(clippy::too_many_arguments)]
fn emit_root_table_flush_err(
    phase_name: &'static str,
    param: u32,
    pso_params: Option<&[RootParamMeta]>,
    pso_ordinal: Option<u64>,
    heap: &HeapEntry,
    effective_ranges: &[DescriptorRange],
    err: &gantry_host_api::GpuError,
) {
    if !crate::trace::d3d12_trace_enabled() {
        return;
    }
    let bound_descs: u64 = effective_ranges
        .iter()
        .fold(0u64, |acc, r| acc.saturating_add(u64::from(r.count)));
    let (pso_kind, pso_ranges, pso_descs) = pso_param_table_diag(pso_params, param);
    let (empty_slots, buffer_slots, tex_slots, storage_tex_slots, sampler_slots, first_tex_slot) =
        scan_table_slot_summary(heap, effective_ranges);
    let diag = crate::trace::RootFlushTableDiag {
        heap_kind: heap_kind_token(heap.desc.ty),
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
        crate::trace::classify_host_pipeline_error(err),
        &diag,
    );
}

impl PhaseRootState {
    #[inline]
    pub(in crate::cmdlist) fn mark_param_dirty(&mut self, param: u32) {
        self.dirty.mark_param(param);
    }

    #[inline]
    pub(in crate::cmdlist) fn mark_all_dirty(&mut self) {
        self.dirty.mark_all();
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(in crate::cmdlist) fn clear_dirty(&mut self) {
        self.dirty.clear();
    }

    #[inline]
    pub(in crate::cmdlist) const fn is_dirty(&self) -> bool {
        self.dirty.is_dirty()
    }

    /// Update `pso_params` from a pipeline's shared root-parameter metadata without touching the
    /// `Arc` refcount when the same `Arc` is already installed.
    ///
    /// Marks all parameters dirty if the effective layout content changed.
    pub(in crate::cmdlist) fn sync_pso_params(&mut self, next: &Option<Arc<Vec<RootParamMeta>>>) {
        let same_ptr = match (&self.pso_params, next) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        };
        if same_ptr {
            return;
        }
        let content_changed = self.pso_params.as_deref() != next.as_deref();
        self.pso_params = next.as_ref().map(Arc::clone);
        if content_changed {
            self.mark_all_dirty();
        }
    }
    /// Whether setting a root signature with `parameters` is D3D12's redundant set, which keeps
    /// every binding: a root signature is set, and it has the same parameters.
    ///
    /// Compared by content, because the desktop runtime returns one object for identical
    /// serialized root signatures while every create call here returns a new one.
    pub(super) fn is_same_signature(&self, parameters: &[RootParamMeta]) -> bool {
        self.bound && self.params == parameters
    }

    /// Whether any root argument is bound.
    pub(super) fn has_bindings(&self) -> bool {
        !self.constants.is_empty()
            || !self.descriptors.is_empty()
            || !self.tables.is_empty()
            || !self.unbound_tables.is_empty()
    }

    pub(super) fn clear(&mut self) {
        self.bound = false;
        self.params.clear();
        self.constants.clear();
        self.descriptors.clear();
        self.descriptor_guest_vas.clear();
        self.descriptor_reach.clear();
        self.unclamped_uma_descriptors.clear();
        self.uma_slab_descriptors.clear();
        self.verified_bounded_descriptors.clear();
        self.rebar_coherent_descriptors.clear();
        self.tables.clear();
        self.unbound_tables.clear();
        self.dirty.clear();
        self.last_empty_slot_epoch = 0;
    }

    pub(super) fn clear_all(&mut self) {
        self.clear();
        self.pso_params = None;
    }

    /// Record a bound root descriptor `(address, size)` together with its snapshotted UMA
    /// provenance (`is_unclamped_uma`, `is_uma_slab`), optional backing [`BufferId`], and optional
    /// internal extent metadata (used only at guarded PSB skip-capture time), replacing any prior
    /// binding on `param`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn set_descriptor(
        &mut self,
        param: u32,
        address: u64,
        size: u64,
        is_unclamped_uma: bool,
        is_uma_slab: bool,
        buffer_id: Option<BufferId>,
        extent_meta: Option<GuestExtentBindMeta>,
    ) {
        self.descriptors
            .insert(param, (address, size, buffer_id, extent_meta));
        self.descriptor_guest_vas.remove(&param);
        self.descriptor_reach.remove(&param);
        if is_unclamped_uma {
            self.unclamped_uma_descriptors.insert(param);
        } else {
            self.unclamped_uma_descriptors.remove(&param);
        }
        if is_uma_slab || is_unclamped_uma {
            self.uma_slab_descriptors.insert(param);
        } else {
            self.uma_slab_descriptors.remove(&param);
        }
        // Any rebind clears prior diagnostic verification until the caller explicitly re-marks it.
        self.verified_bounded_descriptors.remove(&param);
        self.rebar_coherent_descriptors.remove(&param);
        self.mark_param_dirty(param);
    }

    /// Push `reach` bytes as the size of the view just recorded for `param`.
    pub(super) fn set_descriptor_reach(&mut self, param: u32, reach: u64) {
        // A root field holds its size in 32 bits.
        self.descriptor_reach
            .insert(param, reach.min(u64::from(u32::MAX)));
        self.mark_param_dirty(param);
    }

    /// Whether any descriptor slot in the process was overwritten back to `Empty` since this phase
    /// last verified its bound descriptor tables.
    ///
    /// Zero atomic loads when no descriptor tables are bound; one read-mostly `Acquire` load when
    /// at least one table is bound.
    #[inline]
    pub(super) fn has_emptied_slots_since_last_check(&self) -> bool {
        !self.tables.is_empty()
            && crate::heap::WrittenSlotTracker::empty_slot_epoch() != self.last_empty_slot_epoch
    }

    /// Ensure any slot re-emptied via `CopyDescriptors` on bound descriptor tables skipped by a
    /// partial (or clean) flush receives a valid null descriptor on the host, without re-sending
    /// `host.set_descriptor_table`.
    ///
    /// Returns the pre-check `Acquire` snapshot of [`crate::heap::WrittenSlotTracker::empty_slot_epoch`]
    /// so the caller commits that snapshot only after the flush succeeds and never swallows a
    /// concurrent re-empty.
    pub(super) fn ensure_unchanged_tables_written_if_emptied(
        &mut self,
        host: &dyn HostGpu,
        phase_name: &'static str,
        pso_ordinal: Option<u64>,
        dirty: RootDirtySet,
    ) -> GpuResult<u64> {
        let empty_epoch = crate::heap::WrittenSlotTracker::empty_slot_epoch();
        if dirty.is_all() {
            return Ok(empty_epoch);
        }
        let pso_params = self.pso_params.as_deref().map(Vec::as_slice);
        let mut first_err: Option<gantry_host_api::GpuError> = None;
        for (&param, bound) in &self.tables {
            if dirty.contains(param) {
                continue;
            }
            let use_adapted = if let Some(RootParamMeta::Table {
                ranges: pso_ranges, ..
            }) = pso_params.and_then(|ps| ps.get(param as usize))
                && let (Some(host_heap), Some(first_range)) =
                    (bound.heap.host_heap_id(), bound.ranges.first())
                && super::roots::fill_table_descriptor_ranges(
                    host_heap,
                    bound.heap.desc.ty,
                    bound.heap.desc.num_descriptors,
                    first_range.first,
                    pso_ranges,
                    &mut self.range_scratch,
                ) {
                self.range_scratch.as_slice() != bound.ranges.as_slice()
            } else {
                false
            };
            let effective_ranges: &[DescriptorRange] = if use_adapted {
                self.range_scratch.as_slice()
            } else {
                bound.ranges.as_slice()
            };
            if let Err(e) = ensure_table_ranges_written(host, &bound.heap, effective_ranges) {
                emit_root_table_flush_err(
                    phase_name,
                    param,
                    pso_params,
                    pso_ordinal,
                    &bound.heap,
                    effective_ranges,
                    &e,
                );
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(empty_epoch),
        }
    }

    /// Record that `param` resolved to a ReBAR-coherent slab (`#1075`).
    #[inline]
    pub(super) fn mark_rebar_coherent(&mut self, param: u32) {
        self.rebar_coherent_descriptors.insert(param);
    }

    /// Record that `param` (bound as an unclamped UMA root descriptor) was clamped to a
    /// trustworthy logical extent under `NYXIA_DIAG_PSB_UMA_MODE=verified_extent` (`#1009`).
    #[inline]
    pub(super) fn mark_verified_bounded(&mut self, param: u32) {
        self.verified_bounded_descriptors.insert(param);
    }

    /// Record the original guest virtual address bound to root descriptor parameter `param`
    /// (`#1060`). Strictly internal; never serialized.
    #[inline]
    pub(super) fn set_descriptor_guest_va(&mut self, param: u32, guest_va: u64) {
        if guest_va != 0 {
            self.descriptor_guest_vas.insert(param, guest_va);
        } else {
            self.descriptor_guest_vas.remove(&param);
        }
    }

    /// Whether any currently bound root descriptor in this phase resolved to an unclamped UMA
    /// slab remainder (`is_uma_slab && placed_rem.is_none()`).
    #[inline]
    pub(super) fn has_unclamped_uma_root_descriptor(&self) -> bool {
        !self.unclamped_uma_descriptors.is_empty()
    }

    /// Whether any currently bound root descriptor in this phase is backed by a host-imported UMA
    /// slab (`is_uma_slab == true`), including placed or `verified_bounded` descriptors (`#1050`).
    #[inline]
    pub(super) fn has_uma_slab_root_descriptor(&self) -> bool {
        !self.uma_slab_descriptors.is_empty()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn replay(
        &mut self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        phase_name: &'static str,
        replay_ops: &mut Vec<ReplayOp>,
    ) -> GpuResult<()> {
        self.replay_with_bound_tables(
            host,
            cmd,
            CommandListKind::Graphics,
            phase_name,
            replay_ops,
            None,
            None,
            None,
            0,
            false,
        )
    }

    #[cfg_attr(not(test), allow(dead_code))]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn replay_with_bound_tables(
        &mut self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        cmd_kind: CommandListKind,
        phase_name: &'static str,
        replay_ops: &mut Vec<ReplayOp>,
        bound_table_ranges: Option<&mut Vec<(Arc<HeapEntry>, u32, u32)>>,
        pso_ordinal: Option<u64>,
        shadow_arena: Option<&super::shadow_arena::ShadowArenaOwner>,
        mutating_root_param_mask: u64,
        allow_in_band_promote: bool,
    ) -> GpuResult<()> {
        self.flush_dirty_with_bound_tables(
            host,
            cmd,
            cmd_kind,
            phase_name,
            replay_ops,
            bound_table_ranges,
            pso_ordinal,
            shadow_arena,
            mutating_root_param_mask,
            allow_in_band_promote,
            RootDirtySet::all(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn flush_dirty_with_bound_tables(
        &mut self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        cmd_kind: CommandListKind,
        phase_name: &'static str,
        replay_ops: &mut Vec<ReplayOp>,
        bound_table_ranges: Option<&mut Vec<(Arc<HeapEntry>, u32, u32)>>,
        pso_ordinal: Option<u64>,
        shadow_arena: Option<&super::shadow_arena::ShadowArenaOwner>,
        mutating_root_param_mask: u64,
        allow_in_band_promote: bool,
        dirty: RootDirtySet,
    ) -> GpuResult<()> {
        self.flush_dirty_with_bound_tables_inner(
            host,
            cmd,
            cmd_kind,
            phase_name,
            replay_ops,
            bound_table_ranges,
            pso_ordinal,
            shadow_arena,
            mutating_root_param_mask,
            allow_in_band_promote,
            dirty,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn flush_dirty_with_bound_tables_inner(
        &mut self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        cmd_kind: CommandListKind,
        phase_name: &'static str,
        replay_ops: &mut Vec<ReplayOp>,
        mut bound_table_ranges: Option<&mut Vec<(Arc<HeapEntry>, u32, u32)>>,
        pso_ordinal: Option<u64>,
        shadow_arena: Option<&super::shadow_arena::ShadowArenaOwner>,
        mutating_root_param_mask: u64,
        allow_in_band_promote: bool,
        dirty: RootDirtySet,
        mut promoted_out: Option<&mut bool>,
    ) -> GpuResult<()> {
        let mut first_err: Option<gantry_host_api::GpuError> = None;
        for (&param, words) in &self.constants {
            if !dirty.contains(param) {
                continue;
            }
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
        let shadow_active = shadow_arena.filter(|sa| sa.has_any());
        let active_params = self
            .pso_params
            .as_deref()
            .map(Vec::as_slice)
            .unwrap_or(&self.params);
        for (&param, &(address, size, buffer_id, _)) in &self.descriptors {
            if !dirty.contains(param) {
                continue;
            }
            // The shadow arena copies and redirects by the recorded size, so it keeps that one.
            let recorded = size;
            let size = match self.descriptor_reach.get(&param) {
                Some(&reach) if shadow_active.is_none() => reach,
                _ => size,
            };
            let is_mutating_param = matches!(
                active_params.get(param as usize),
                Some(RootParamMeta::Uav { .. })
            ) || (param < 64
                && (mutating_root_param_mask & (1u64 << param)) != 0);
            let (eff_addr, eff_size) = if let Some(sa) = shadow_active
                && let Some(buf_id) = buffer_id
                && let Some(entry) = sa.get(buf_id)
            {
                let Some(slab_off) = address.checked_sub(entry.slab_host_bda) else {
                    return Err(GpuError::InvalidArgument(
                        "shadow descriptor offset out of range",
                    ));
                };
                let end = slab_off.saturating_add(size);
                let class = entry.classify_range(slab_off, end);
                if is_mutating_param {
                    match class {
                        super::shadow_arena::RangeClassification::AllShadow => {
                            match entry.resolve_range(slab_off, size) {
                                Ok((shadow_bda, shadow_size, _)) => (shadow_bda, shadow_size),
                                Err(
                                    super::shadow_arena::ShadowResolveError::CrossesChunkBoundary,
                                ) => return Err(GpuError::OutOfRange),
                                Err(_) => {
                                    return Err(GpuError::InvalidArgument(
                                        "shadow descriptor offset out of range",
                                    ));
                                }
                            }
                        }
                        _ if allow_in_band_promote => {
                            let (shadow_bda, shadow_size, _) = match entry
                                .resolve_range(slab_off, size)
                            {
                                Ok(r) => r,
                                Err(
                                    super::shadow_arena::ShadowResolveError::CrossesChunkBoundary,
                                ) => return Err(GpuError::OutOfRange),
                                Err(_) => {
                                    return Err(GpuError::InvalidArgument(
                                        "shadow descriptor offset out of range",
                                    ));
                                }
                            };
                            let promoted = sa.promote_range_to_shadow(
                                host,
                                cmd,
                                cmd_kind,
                                buf_id,
                                slab_off,
                                size,
                                super::shadow_arena::PromoteMode::ReadModifyWrite,
                            )?;
                            if promoted && let Some(out) = promoted_out.as_deref_mut() {
                                *out = true;
                            }
                            // Re-check ownership after promotion in case a concurrent CPU
                            // invalidation raced before returning to the bind (`#1072`).
                            if entry.classify_range(slab_off, end)
                                == super::shadow_arena::RangeClassification::AllShadow
                            {
                                (shadow_bda, shadow_size)
                            } else {
                                (address, size)
                            }
                        }
                        // `allow_in_band_promote == false` (inside render pass): NEVER bind
                        // `shadow_bda` over unpromoted/uninitialized `S_shadow` bytes (`#1072`).
                        _ => (address, size),
                    }
                } else {
                    match class {
                        super::shadow_arena::RangeClassification::AllGuest => (address, size),
                        super::shadow_arena::RangeClassification::AllShadow => {
                            match entry.resolve_range(slab_off, size) {
                                Ok((shadow_bda, shadow_size, _)) => (shadow_bda, shadow_size),
                                Err(
                                    super::shadow_arena::ShadowResolveError::CrossesChunkBoundary,
                                ) => return Err(GpuError::OutOfRange),
                                Err(_) => {
                                    return Err(GpuError::InvalidArgument(
                                        "shadow descriptor offset out of range",
                                    ));
                                }
                            }
                        }
                        super::shadow_arena::RangeClassification::Mixed => {
                            if allow_in_band_promote {
                                let (shadow_bda, shadow_size, _) =
                                    match entry.resolve_range(slab_off, size) {
                                        Ok(r) => r,
                                        Err(
                                            super::shadow_arena::ShadowResolveError::CrossesChunkBoundary,
                                        ) => return Err(GpuError::OutOfRange),
                                        Err(_) => {
                                            return Err(GpuError::InvalidArgument(
                                                "shadow descriptor offset out of range",
                                            ));
                                        }
                                    };
                                let promoted = sa.promote_range_to_shadow(
                                    host,
                                    cmd,
                                    cmd_kind,
                                    buf_id,
                                    slab_off,
                                    size,
                                    super::shadow_arena::PromoteMode::ReadModifyWrite,
                                )?;
                                if promoted && let Some(out) = promoted_out.as_deref_mut() {
                                    *out = true;
                                }
                                if entry.classify_range(slab_off, end)
                                    == super::shadow_arena::RangeClassification::AllShadow
                                {
                                    (shadow_bda, shadow_size)
                                } else {
                                    (address, size)
                                }
                            } else {
                                // `allow_in_band_promote == false`: NEVER bind `shadow_bda` over
                                // unpromoted `Guest` gaps (`#1072`).
                                (address, size)
                            }
                        }
                    }
                }
            } else {
                (address, size)
            };
            let live_desc = RootDescriptor {
                parameter: param,
                address: eff_addr,
                size: eff_size,
            };
            // Always retain the original (pre-redirect) descriptor in `replay_ops` so replaying
            // after shadow refresh/eviction resolves against the live shadow state instead of a
            // baked-in retired chunk BDA (`#1015`).
            // A replay under the shadow arena classifies and promotes by its size, and a shadow may
            // exist by then; without the arena the replay pushes what the live bind did.
            let replay_desc = RootDescriptor {
                parameter: param,
                address,
                size: if shadow_arena.is_some() {
                    recorded
                } else {
                    size
                },
            };
            match host.set_root_descriptor(cmd, live_desc) {
                Ok(()) => replay_ops.push(if is_mutating_param {
                    ReplayOp::SetMutatingRootDescriptor(replay_desc)
                } else {
                    ReplayOp::SetRootDescriptor(replay_desc)
                }),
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
            if !dirty.contains(param) {
                continue;
            }
            let use_adapted = if let Some(RootParamMeta::Table {
                ranges: pso_ranges, ..
            }) = pso_params.and_then(|ps| ps.get(param as usize))
                && let (Some(host_heap), Some(first_range)) =
                    (bound.heap.host_heap_id(), bound.ranges.first())
                && super::roots::fill_table_descriptor_ranges(
                    host_heap,
                    bound.heap.desc.ty,
                    bound.heap.desc.num_descriptors,
                    first_range.first,
                    pso_ranges,
                    &mut self.range_scratch,
                ) {
                if self.range_scratch.as_slice() == bound.ranges.as_slice() {
                    false
                } else {
                    if let Some(tracked) = bound_table_ranges.as_deref_mut()
                        && !tracked.is_empty()
                    {
                        for range in &self.range_scratch {
                            if !tracked.iter().any(|(h, s, c)| {
                                Arc::ptr_eq(h, &bound.heap)
                                    && *s == range.first
                                    && *c == range.count
                            }) {
                                tracked.push((Arc::clone(&bound.heap), range.first, range.count));
                            }
                        }
                    }
                    true
                }
            } else {
                false
            };
            let effective_ranges: &[DescriptorRange] = if use_adapted {
                self.range_scratch.as_slice()
            } else {
                bound.ranges.as_slice()
            };
            if let Err(e) = ensure_table_ranges_written(host, &bound.heap, effective_ranges) {
                emit_root_table_flush_err(
                    phase_name,
                    param,
                    pso_params,
                    pso_ordinal,
                    &bound.heap,
                    effective_ranges,
                    &e,
                );
                if first_err.is_none() {
                    first_err = Some(e);
                }
                continue;
            }
            match host.set_descriptor_table(cmd, DescriptorTable::new(param, effective_ranges)) {
                Ok(()) => replay_ops.push(ReplayOp::SetDescriptorTable {
                    parameter: param,
                    ranges: effective_ranges.to_vec(),
                }),
                Err(e) => {
                    emit_root_table_flush_err(
                        phase_name,
                        param,
                        pso_params,
                        pso_ordinal,
                        &bound.heap,
                        effective_ranges,
                        &e,
                    );
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => {
                self.dirty.clear();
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

    /// Snapshot `[offset, offset + len)` of this chunk's CPU memory, which is newer than a
    /// non-imported host buffer until `Close()` or submit (`#1147`).
    pub(super) fn copy_cpu_bytes(&self, offset: u64, len: u64) -> Option<Vec<u8>> {
        if len == 0 || offset.checked_add(len)? > self.usable_size {
            return None;
        }
        let src = self
            .usable_base
            .checked_add(usize::try_from(offset).ok()?)?;
        let len = usize::try_from(len).ok()?;
        let mut out = vec![0u8; len];
        // SAFETY: `[src .. src + len)` lies inside `[usable_base .. usable_base + usable_size)`,
        // which `backing` keeps committed while `self` is borrowed, and `out` is a distinct
        // allocation. The guest may write concurrently, so the result is only a snapshot.
        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, out.as_mut_ptr(), len) };
        Some(out)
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
    /// Whether `compute_pso` is structurally proven guarded by the `#934`/`#935` VA->BDA
    /// translation helper and requires host VA-table synchronization + private root-constant binding.
    pub(super) compute_pso_uses_va_translated_bda: bool,
    /// Whether the list has bound a pipeline that follows guest pointers since its last `Reset`.
    pub(super) binds_va_pipeline: bool,
    /// Whether `compute_pso` is structurally proven to use `#935`'s guarded software BVH
    /// VA-translation hook (always implies `compute_pso_uses_va_translated_bda`).
    pub(super) compute_pso_uses_bvh_software_traversal: bool,
    /// Deterministic 32-byte BLAKE3 shader digest of `compute_pso` for RT allow/deny prefix
    /// matching, `frame_inspect` skip attribution, and per-PSO GPU timestamp summaries.
    pub(super) compute_pso_shader_digest: Option<[u8; 32]>,
    /// Appended private root-parameter index carrying the 8-dword `VaTableHeader` push-constant
    /// payload when `compute_pso_uses_va_translated_bda` is `true`.
    pub(super) compute_pso_va_table_root_param: Option<u32>,
    /// Appended private root-parameter index carrying the 2-dword `#1019` software BVH telemetry
    /// counter BDA (`[lo, hi]`) when compiled with `BvhTelemetry::CountersAt`.
    pub(super) compute_pso_bvh_telemetry_root_param: Option<u32>,
    /// Opt-in internal RT timestamp slots recorded on this command list awaiting queue submission
    /// (drained into `InFlight` on submit, or released back to `Free` on unsubmitted `Reset`/`Drop`).
    pub(super) recorded_rt_timestamps: Vec<crate::rt_control::RecordedRtTimestamp>,
    /// Submission-gated device-local VA->BDA table uploads recorded into this command list.
    ///
    /// Committed strictly after `HostGpu::submit` succeeds; dropped (retiring unsubmitted buffers
    /// without publishing) on `Reset` or `Drop`.
    pub(super) pending_va_table_uploads: Vec<super::va_table::VaTableUpload>,
    /// Loop 3 task buffers to read again at submit (`#1157`). Cleared on `Reset` only:
    /// `ClearState` keeps the dispatches already recorded.
    pub(super) loop3_scans: super::shadow_arena::deferred_scan::Loop3ScanLog,
    /// Lowest shadow generation among the VA tables bound by this recording, so a submission can
    /// tell that a later promotion is missing from one of them (`#1157`). Cleared on `Reset` only.
    pub(super) oldest_va_table_shadow_generation: Option<u64>,
    /// Last VA->BDA table binding synchronized during this recording, reused across multiple
    /// dispatches within the same open list while `BufferAddressRegistry::mutation_generation()`
    /// is unchanged.
    pub(super) last_va_table_binding: Option<super::va_table::VaTableBinding>,
    /// Last shadow-safe VA->BDA table binding (excluding unshadowed UMA slabs, `#1036`)
    /// synchronized during this recording, cached separately from [`Self::last_va_table_binding`].
    pub(super) last_shadow_safe_va_table_binding: Option<super::va_table::VaTableBinding>,
    /// `(segment_cmd_id, va_table_root_param, table_version)` last pushed via `set_root_constants`
    /// so redundant pushes on the same segment and version are skipped.
    pub(super) bound_va_table_state: Option<(CommandListId, u32, u64)>,
    /// Root descriptor parameter indices written on the active `CommandListKind::Compute` segment
    /// via `set_root_descriptor`. Used by `ShadowArena` mode (`#1036`) to force a fresh segment
    /// (all-zero host push-constant shadow) when a previously written slot is later left unbound.
    pub(super) segment_bound_descriptor_params: HashSet<u32>,
    /// Whether `compute_pso` has an unguarded / untracked / non-converged non-PSB -> PSB bitcast.
    pub(super) compute_pso_uses_unguarded_psb_bitcast: bool,
    /// Whether `!compute_pso_uses_unguarded_psb_bitcast` and a `#715`-guarded PSB bitcast reaches
    /// a proven mutating memory op.
    pub(super) compute_pso_uses_guarded_mutating_psb_bitcast: bool,
    /// Legacy union (`unguarded || guarded_mutating`).
    pub(super) compute_pso_uses_unbounded_psb_bitcast: bool,
    /// Bitmask of guest root descriptor parameters (`0..64`) that may flow into a mutating PSB
    /// sink for `compute_pso`.
    pub(super) compute_pso_mutating_root_param_mask: u64,
    /// `true` when `compute_pso`'s mutating PSB sink may derive from an unknown root or metadata
    /// is absent.
    pub(super) compute_pso_mutating_unknown_root: bool,
    /// `true` when `compute_pso`'s mutating PSB sink may derive from a verified `#935` VA-table
    /// helper call.
    pub(super) compute_pso_mutating_va_translated: bool,
    /// SPIR-V-proven root-constant `(param, dword)` pairs for `compute_pso` whose assembled 64-bit
    /// guest VA reaches a mutating `F_va(..., is_write != false)` call (`#1058`).
    pub(super) compute_pso_mutating_root_const_va_pairs: Arc<[crate::pipeline::RootConstVaPair]>,
    /// SPIR-V-proven single-dword shifted 40-bit root-constant VAs (`va >> shift_bits`) for
    /// `compute_pso` reaching a mutating `F_va(..., is_write != false)` call (`#1135`).
    pub(super) compute_pso_mutating_root_const_shifted_vas:
        Arc<[crate::pipeline::RootConstShiftedVa]>,
    /// SPIR-V-proven root-descriptor structured task buffers for `compute_pso` whose 64-bit guest
    /// VA fields reach a mutating `F_va(..., is_write != false)` call (`#1060`).
    pub(super) compute_pso_mutating_indirect_va_descs: Arc<[crate::pipeline::IndirectVaRootDesc]>,
    pub(super) graphics_pso: Option<BoundGraphicsPso>,
    /// Whether `graphics_pso`'s vertex/mesh or fragment `"main"` entry converts unrooted addresses
    /// to `PhysicalStorageBuffer`.
    pub(super) graphics_pso_uses_unrooted_bda: bool,
    /// Whether `graphics_pso` is a mesh PSO structurally proven guarded by the `#934`/`#935`
    /// VA->BDA translation helper requiring host VA-table sync + private root-constant binding.
    pub(super) graphics_pso_uses_va_translated_bda: bool,
    /// Appended private root-parameter index carrying the 8-dword `VaTableHeader` push-constant
    /// payload when `graphics_pso_uses_va_translated_bda` is `true`.
    pub(super) graphics_pso_va_table_root_param: Option<u32>,
    /// Whether `graphics_pso` has an unguarded / untracked / non-converged non-PSB -> PSB bitcast.
    pub(super) graphics_pso_uses_unguarded_psb_bitcast: bool,
    /// Whether `!graphics_pso_uses_unguarded_psb_bitcast` and a `#715`-guarded PSB bitcast reaches
    /// a proven mutating memory op.
    pub(super) graphics_pso_uses_guarded_mutating_psb_bitcast: bool,
    /// Legacy union (`unguarded || guarded_mutating`).
    pub(super) graphics_pso_uses_unbounded_psb_bitcast: bool,
    /// Bitmask of guest root descriptor parameters (`0..64`) that may flow into a mutating PSB
    /// sink for `graphics_pso`.
    pub(super) graphics_pso_mutating_root_param_mask: u64,
    /// `true` when `graphics_pso`'s mutating PSB sink may derive from an unknown root or metadata
    /// is absent.
    pub(super) graphics_pso_mutating_unknown_root: bool,
    /// `true` when `graphics_pso`'s mutating PSB sink may derive from a verified `#935` VA-table
    /// helper call.
    pub(super) graphics_pso_mutating_va_translated: bool,
    /// `true` when at least one draw/dispatch on this command list was admitted via
    /// `NYXIA_DIAG_PSB_UMA_MODE=verified_extent` or `shadow_arena` (`#1009`, `#1015`).
    /// Cleared on `Reset` and `ClearState`.
    pub(super) diag_psb_uma_admitted_in_list: bool,
    /// Per-command-list bounded list of admitted mutating shadow subranges recorded while
    /// `NYXIA_RT_DIAG_VALIDATE` is enabled (`#1016`). Cleared on `Reset` and `ClearState` so
    /// queue submission validates strictly the subranges touched by this submitted batch.
    pub(super) recorded_mutating_shadow_subranges: Vec<super::shadow_arena::MutatingShadowSubrange>,
    /// Per-command-list bounded list of candidate TLAS root guest VAs harvested from active BVH
    /// software traversal dispatches while `NYXIA_RT_DIAG_VALIDATE` is enabled (`#1067`).
    /// Cleared on `Reset` and `ClearState`.
    pub(super) recorded_traversal_roots: Vec<u64>,
    /// Telemetry-instrumented compute shaders this list dispatches, recorded while
    /// `NYXIA_RT_BVH_TELEMETRY` is active. Cleared by `Reset` only, because `ClearState` keeps the
    /// recorded dispatches.
    pub(super) telemetry_shaders: Vec<crate::rt_control::TelemetryShader>,
    /// Last `ShadowArenaOwner::generation()` flushed to compute root descriptors on this
    /// recording (`#1015`). Cleared on `Reset` and `ClearState`.
    pub(super) last_shadow_generation: u64,
    /// Last `ShadowArenaOwner::generation()` flushed to graphics root descriptors on this
    /// recording (`#1066`). Cleared on `Reset` and `ClearState`.
    pub(super) last_graphics_shadow_generation: u64,
    /// Last `ShadowArenaOwner::generation()` reconciled for IA vertex/index buffers (`#1066`).
    pub(super) last_ia_shadow_generation: u64,
    /// Whether any currently bound IA vertex/index buffer was redirected to `S_shadow` (`#1066`).
    pub(super) ia_shadow_redirected: bool,
    /// Shadow chunk `BufferId`s currently transitioned to `ResourceState::IndirectArgument` on the
    /// active host command-list segment (`#1091`). Restored to canonical
    /// `ResourceState::UnorderedAccess` before shadow writes/copies/clears/barriers and before
    /// closing or switching the segment; cleared on `Reset` (preserved across `ClearState` because
    /// the host command list stays open).
    pub(super) shadow_chunks_in_indirect_state: Vec<BufferId>,
    /// Currently bound shader-visible `CBV_SRV_UAV` descriptor heap entry (for bindless buffer
    /// view shadow reconciliation, `#1066`).
    pub(super) bound_cbv_srv_uav_heap: Option<Arc<HeapEntry>>,
    /// Every shader-visible `CBV_SRV_UAV` descriptor heap bound (via `SetDescriptorHeaps` or
    /// compute/graphics descriptor tables) since creation/`Reset` so submit-time shadow
    /// reconciliation covers multi-heap command lists and both compute and graphics paths (`#1084`).
    pub(super) retained_cbv_srv_uav_heaps: Vec<Arc<HeapEntry>>,
    pub(super) unavailable_compute_pso: Option<UnavailablePsoInfo>,
    pub(super) unavailable_graphics_pso: Option<UnavailablePsoInfo>,
    /// Bound pipeline identities and the skips waiting for submission.
    pub(super) skips: crate::skip_ledger::ListSkips,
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
    /// Whether the list has set a shader-visible descriptor heap, of either kind, or bound a
    /// table in one, since creation or `Reset`. Without that nothing in it reads a descriptor.
    pub(super) uses_descriptor_heaps: bool,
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
    /// Inspector-local indirect draw argument captures recorded strictly while
    /// `frame_inspect::should_record_indirect_capture()` is true. Remains empty (zero heap
    /// allocation) during normal execution.
    pub(super) local_indirect_captures: Vec<crate::frame_inspect::LocalIndirectCapture>,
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
