//! Legacy resource barriers, `DualDepthUav` plane sync, Enhanced Barriers, and bottom-of-pipe slots.

mod dual_plane;
mod resource_barrier;
mod xbox_enhanced;

use crate::enhanced_barriers::adapt_global_barrier_for_kind;
use crate::resource::{BufferHandleResolution, ResourceInner, XboxTextureGuestBacking};
use crate::types::{
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
};
use gantry_host_api::command::{Barrier, Extent3, Offset3, TextureSubresource};
use gantry_host_api::execution::GlobalBarrier;
use gantry_host_api::resource::{Format, ResourceState, SubresourceRange, TextureAspect};
use gantry_host_api::{BufferId, CommandListId, HostGpu, TextureId};
use std::sync::{Arc, MutexGuard, Weak};

use super::ID3D12GraphicsCommandList;
use super::recording::{Recording, ReplayOpRef};
use super::shadow_arena::ShadowArenaOwner;

pub(super) use dual_plane::{
    mark_dual_plane_dirty, mark_dual_range_dirty, sync_dual_plane_depth_to_storage,
    sync_dual_plane_storage_to_depth, sync_dual_range_storage_to_depth,
    transition_dual_backing_range,
};
pub(super) use resource_barrier::cmd_resource_barrier;
pub(super) use xbox_enhanced::xbox_cmdlist_ext_slot_146;
pub(crate) use xbox_enhanced::{
    xbox_cmdlist_ext_slot_71, xbox_cmdlist_ext_slot_72, xbox_cmdlist_ext_slot_73,
    xbox_cmdlist_ext_slot_74,
};

pub(super) fn decode_d3d12_subresource(
    subresource: u32,
    mip_levels: u32,
    array_layers: u32,
) -> (u32, u32) {
    let mips = mip_levels.max(1);
    let layers = array_layers.max(1);
    let mip = subresource % mips;
    let layer = (subresource / mips) % layers;
    (mip, layer)
}

pub(super) fn decode_d3d12_plane(subresource: u32, mip_levels: u32, array_layers: u32) -> u32 {
    let plane_size = u64::from(mip_levels.max(1)).saturating_mul(u64::from(array_layers.max(1)));
    (u64::from(subresource) / plane_size) as u32
}

pub(super) fn single_texture_subresource(
    texture: TextureId,
    format: Format,
    rd: &D3D12_RESOURCE_DESC,
    subresource_index: u32,
    buffer_copy: bool,
) -> TextureSubresource {
    let mips = u32::from(rd.mip_levels).max(1);
    let layers = if rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        u32::from(rd.depth_or_array_size).max(1)
    };
    let (mip, layer) = decode_d3d12_subresource(subresource_index, mips, layers);
    let aspect = if buffer_copy && format.has_stencil() {
        if decode_d3d12_plane(subresource_index, mips, layers) == 0 {
            TextureAspect::Depth
        } else {
            TextureAspect::Stencil
        }
    } else {
        format.aspect()
    };
    TextureSubresource {
        texture,
        subresource: SubresourceRange {
            aspect,
            base_mip: mip,
            mip_count: 1,
            base_layer: layer,
            layer_count: 1,
        },
        offset: Offset3::ZERO,
    }
}

pub(super) fn default_subresource_extent(rd: &D3D12_RESOURCE_DESC, mip: u32) -> Extent3 {
    let width = (rd.width.min(u64::from(u32::MAX)) as u32 >> mip).max(1);
    let height = if rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D {
        1
    } else {
        (rd.height >> mip).max(1)
    };
    let depth = if rd.dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        (u32::from(rd.depth_or_array_size).max(1) >> mip).max(1)
    } else {
        1
    };
    Extent3::new(width, height, depth)
}

/// Outcome of slow-path re-acquisition for an evicted buffer barrier while keeping the barrier
/// loop alive for any remaining barriers in the slice.
enum BarrierBufferStep<'a> {
    Ready {
        rec: MutexGuard<'a, Recording>,
        cmd: CommandListId,
        buf_id: BufferId,
    },
    Refused {
        rec: MutexGuard<'a, Recording>,
        cmd: CommandListId,
    },
    CmdListClosed,
}

/// Slow path for a buffer barrier whose underlying host import was evicted.
///
/// Callers must flush any already-queued barriers before calling this helper so `rec` can be
/// dropped across `UmaAutoImporter` without reordering earlier barriers. Re-locks `rec`, ends any
/// render pass, refreshes `cmd`, and verifies the replacement handle under the pinned epoch.
fn resolve_evicted_barrier_buffer_slow<'a>(
    obj: &'a ID3D12GraphicsCommandList,
    rec: MutexGuard<'a, Recording>,
    res: &ResourceInner,
    op: &'static str,
) -> BarrierBufferStep<'a> {
    drop(rec);
    for _ in 0..3 {
        match res.resolve_buffer_handle(op) {
            BufferHandleResolution::Ready(_) => {
                let mut rec = obj
                    .state
                    .recording
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                rec.end_pass_if_active(&*obj.state.host);
                let Some(cmd) = rec.active_segment_id_pinned(&*obj.state.host) else {
                    return BarrierBufferStep::CmdListClosed;
                };
                if let Some(Ok(handle)) = res.try_buffer_handle_fast() {
                    return BarrierBufferStep::Ready {
                        rec,
                        cmd,
                        buf_id: handle.buf_id,
                    };
                }
                drop(rec);
            }
            BufferHandleResolution::NotBuffer | BufferHandleResolution::Refused(_) => {
                let mut rec = obj
                    .state
                    .recording
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                rec.end_pass_if_active(&*obj.state.host);
                let Some(cmd) = rec.active_segment_id_pinned(&*obj.state.host) else {
                    return BarrierBufferStep::CmdListClosed;
                };
                return BarrierBufferStep::Refused { rec, cmd };
            }
        }
    }
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    rec.end_pass_if_active(&*obj.state.host);
    let Some(cmd) = rec.active_segment_id_pinned(&*obj.state.host) else {
        return BarrierBufferStep::CmdListClosed;
    };
    BarrierBufferStep::Refused { rec, cmd }
}

/// Push a D3D12 buffer barrier and, when `buf_id` has a live [`ShadowArenaEntry`], mirror the
/// same barrier onto all live `S_shadow` chunk `BufferId`s (`#1072`).
///
/// Fast-path skipped in a single acquire load when `shadow_arena` is absent or empty.
#[inline]
fn push_buffer_barrier_with_shadow(
    out: &mut Vec<Barrier>,
    shadow_arena: Option<&ShadowArenaOwner>,
    buf_id: BufferId,
    before: ResourceState,
    after: ResourceState,
) {
    out.push(Barrier::buffer(buf_id, before, after));
    if let Some(sa) = shadow_arena.filter(|sa| sa.has_any())
        && let Some(entry) = sa.get(buf_id)
    {
        for chunk in &entry.chunks {
            out.push(Barrier::buffer(chunk.buffer_id, before, after));
        }
    }
}

fn restore_indirect_chunks_for_barriers(
    host: &dyn HostGpu,
    rec: &mut Recording,
    cmd: CommandListId,
    barriers: &[Barrier],
) {
    if rec.shadow_chunks_in_indirect_state.is_empty() {
        return;
    }
    let targets_indirect_chunk = barriers.iter().any(|b| {
        matches!(
            b.target,
            gantry_host_api::command::BarrierTarget::Buffer(id)
                if rec.is_shadow_chunk_in_indirect_state(id)
        )
    });
    if targets_indirect_chunk {
        let r = rec.restore_shadow_indirect_chunks_to_uav(host, cmd);
        rec.record_err_for("ShadowRestoreIndirectChunks", r);
    }
}

fn emit_barriers_slice(
    host: &dyn HostGpu,
    rec: &mut Recording,
    cmd: CommandListId,
    barriers: &[Barrier],
) {
    if barriers.is_empty() {
        return;
    }
    restore_indirect_chunks_for_barriers(host, rec, cmd, barriers);
    let r = host.barriers(cmd, barriers);
    rec.record_op(r, ReplayOpRef::Barriers(barriers));
}

fn emit_barriers_op(
    host: &dyn HostGpu,
    rec: &mut Recording,
    cmd: CommandListId,
    barriers: Vec<Barrier>,
) {
    emit_barriers_slice(host, rec, cmd, &barriers);
}

fn emit_global_barriers_op(
    host: &dyn HostGpu,
    rec: &mut Recording,
    cmd: CommandListId,
    mut barriers: Vec<GlobalBarrier>,
) {
    if barriers.is_empty() {
        return;
    }
    if !rec.shadow_chunks_in_indirect_state.is_empty() {
        let r = rec.restore_shadow_indirect_chunks_to_uav(host, cmd);
        rec.record_err_for("ShadowRestoreIndirectChunks", r);
    }
    if let Some(seg) = rec.active_segment() {
        for barrier in &mut barriers {
            *barrier = adapt_global_barrier_for_kind(*barrier, seg.kind);
        }
    }
    let r = host.global_barriers(cmd, &barriers);
    rec.record_op(r, ReplayOpRef::GlobalBarriers(&barriers));
}

fn emit_barriers_with_tex_transitions(
    host: &dyn HostGpu,
    rec: &mut Recording,
    cmd: CommandListId,
    barriers: Vec<Barrier>,
    tex_transitions: Vec<(Arc<XboxTextureGuestBacking>, Option<u32>, ResourceState)>,
    state_transitions: Vec<(Weak<ResourceInner>, ResourceState)>,
) {
    if barriers.is_empty() {
        return;
    }
    restore_indirect_chunks_for_barriers(host, rec, cmd, &barriers);
    let r = host.barriers(cmd, &barriers);
    let ok = r.is_ok();
    rec.record_op(r, ReplayOpRef::Barriers(&barriers));
    if ok {
        rec.pending_xbox_texture_transitions.extend(tex_transitions);
        rec.pending_texture_state_transitions
            .extend(state_transitions);
    }
}

enum PendingBarrierBatch {
    Resource {
        barriers: Vec<Barrier>,
        tex_transitions: Vec<(Arc<XboxTextureGuestBacking>, Option<u32>, ResourceState)>,
        state_transitions: Vec<(Weak<ResourceInner>, ResourceState)>,
    },
    Global(Vec<GlobalBarrier>),
}

/// Ordered queue of resource and global barrier batches collected before locking `Recording`.
#[derive(Default)]
struct PendingBarrierQueue {
    batches: Vec<PendingBarrierBatch>,
    barriers: Vec<Barrier>,
    tex_transitions: Vec<(Arc<XboxTextureGuestBacking>, Option<u32>, ResourceState)>,
    state_transitions: Vec<(Weak<ResourceInner>, ResourceState)>,
}

impl PendingBarrierQueue {
    fn is_empty(&self) -> bool {
        self.batches.is_empty() && self.barriers.is_empty()
    }

    fn push_resource(&mut self, barrier: Barrier) {
        self.barriers.push(barrier);
    }

    fn push_buffer_with_shadow(
        &mut self,
        shadow_arena: Option<&ShadowArenaOwner>,
        buf_id: BufferId,
        before: ResourceState,
        after: ResourceState,
    ) {
        push_buffer_barrier_with_shadow(&mut self.barriers, shadow_arena, buf_id, before, after);
    }

    fn push_tex_transition(
        &mut self,
        backing: Arc<XboxTextureGuestBacking>,
        subresource: Option<u32>,
        after: ResourceState,
    ) {
        self.tex_transitions.push((backing, subresource, after));
    }

    fn push_state_transition(&mut self, inner: Weak<ResourceInner>, after: ResourceState) {
        self.state_transitions.push((inner, after));
    }

    fn flush_resources_into_batches(&mut self) {
        if self.barriers.is_empty() {
            return;
        }
        let barriers = std::mem::take(&mut self.barriers);
        let tex_transitions = std::mem::take(&mut self.tex_transitions);
        let state_transitions = std::mem::take(&mut self.state_transitions);
        self.batches.push(PendingBarrierBatch::Resource {
            barriers,
            tex_transitions,
            state_transitions,
        });
    }

    fn push_global(&mut self, barrier: GlobalBarrier) {
        self.flush_resources_into_batches();
        if let Some(PendingBarrierBatch::Global(existing)) = self.batches.last_mut() {
            existing.push(barrier);
        } else {
            self.batches
                .push(PendingBarrierBatch::Global(vec![barrier]));
        }
    }

    fn push_globals(&mut self, barriers: Vec<GlobalBarrier>) {
        if barriers.is_empty() {
            return;
        }
        self.flush_resources_into_batches();
        if let Some(PendingBarrierBatch::Global(existing)) = self.batches.last_mut() {
            existing.extend(barriers);
        } else {
            self.batches.push(PendingBarrierBatch::Global(barriers));
        }
    }

    fn emit_all(mut self, host: &dyn HostGpu, rec: &mut Recording, cmd: CommandListId) {
        self.flush_resources_into_batches();
        for batch in self.batches {
            match batch {
                PendingBarrierBatch::Resource {
                    barriers,
                    tex_transitions,
                    state_transitions,
                } => emit_barriers_with_tex_transitions(
                    host,
                    rec,
                    cmd,
                    barriers,
                    tex_transitions,
                    state_transitions,
                ),
                PendingBarrierBatch::Global(barriers) => {
                    emit_global_barriers_op(host, rec, cmd, barriers);
                }
            }
        }
    }
}
