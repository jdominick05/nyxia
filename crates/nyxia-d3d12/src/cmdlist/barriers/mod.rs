//! Legacy resource barriers, `DualDepthUav` plane sync, Enhanced Barriers, and bottom-of-pipe slots.

mod dual_plane;
mod resource_barrier;
mod xbox_enhanced;

use crate::enhanced_barriers::adapt_global_barrier_for_kind;
use crate::resource::{
    BufferHandleResolution, ImportedBackingRefusal, ResourceInner, XboxTextureGuestBacking,
};
use crate::types::{
    D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_TEXTURE1D, D3D12_RESOURCE_DIMENSION_TEXTURE3D,
};
use gantry_host_api::command::{Barrier, BarrierTarget, Extent3, Offset3, TextureSubresource};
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
    /// Full-range re-acquisition hit `ImportOverlap` (e.g. a placed descriptor heap excluded part
    /// of the buffer's span); callers emit a conservative `GlobalBarrier::FULL` instead of
    /// dropping the barrier.
    GlobalFallback {
        rec: MutexGuard<'a, Recording>,
        cmd: CommandListId,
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
            BufferHandleResolution::Refused(ImportedBackingRefusal::ImportOverlap) => {
                let mut rec = obj
                    .state
                    .recording
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                rec.end_pass_if_active(&*obj.state.host);
                let Some(cmd) = rec.active_segment_id_pinned(&*obj.state.host) else {
                    return BarrierBufferStep::CmdListClosed;
                };
                return BarrierBufferStep::GlobalFallback { rec, cmd };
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

/// Bounded reverse-scan window for deduplicating redundant barriers in a single zero-work batch,
/// keeping worst-case coalescing strictly `O(n)`.
const BARRIER_DEDUP_LOOKBACK: usize = 64;

/// Whether `state` is strictly read-only so a `state -> state` transition is a pure no-op.
///
/// Write-capable, general, and special states (`UnorderedAccess`, `RenderTarget`,
/// `DepthStencilWrite`, `CopyDest`, `Common`, `Undefined`, `Present`, and any future unknown
/// variant) conservatively return `false`.
#[inline]
fn is_read_only_barrier_state(state: ResourceState) -> bool {
    matches!(
        state,
        ResourceState::DepthStencilRead
            | ResourceState::ShaderResource
            | ResourceState::CopySource
            | ResourceState::VertexBuffer
            | ResourceState::IndexBuffer
            | ResourceState::IndirectArgument
    )
}

#[inline]
fn subresource_ranges_overlap(a: &SubresourceRange, b: &SubresourceRange) -> bool {
    if a.aspect != b.aspect {
        return false;
    }
    let a_mip_end = a.base_mip.saturating_add(a.mip_count);
    let b_mip_end = b.base_mip.saturating_add(b.mip_count);
    if a.base_mip >= b_mip_end || b.base_mip >= a_mip_end {
        return false;
    }
    let a_layer_end = a.base_layer.saturating_add(a.layer_count);
    let b_layer_end = b.base_layer.saturating_add(b.layer_count);
    a.base_layer < b_layer_end && b.base_layer < a_layer_end
}

#[inline]
fn subresource_range_contains(outer: &SubresourceRange, inner: &SubresourceRange) -> bool {
    if outer.aspect != inner.aspect {
        return false;
    }
    let outer_mip_end = outer.base_mip.saturating_add(outer.mip_count);
    let inner_mip_end = inner.base_mip.saturating_add(inner.mip_count);
    let outer_layer_end = outer.base_layer.saturating_add(outer.layer_count);
    let inner_layer_end = inner.base_layer.saturating_add(inner.layer_count);
    outer.base_mip <= inner.base_mip
        && inner_mip_end <= outer_mip_end
        && outer.base_layer <= inner.base_layer
        && inner_layer_end <= outer_layer_end
}

#[inline]
fn targets_overlap(a: BarrierTarget, b: BarrierTarget) -> bool {
    match (a, b) {
        (BarrierTarget::Buffer(x), BarrierTarget::Buffer(y)) => x == y,
        (
            BarrierTarget::Texture {
                texture: tx,
                subresource: rx,
            },
            BarrierTarget::Texture {
                texture: ty,
                subresource: ry,
            },
        ) => tx == ty && subresource_ranges_overlap(&rx, &ry),
        _ => false,
    }
}

#[inline]
fn barrier_subsumes(earlier: &Barrier, later: &Barrier) -> bool {
    if earlier.before != later.before || earlier.after != later.after {
        return false;
    }
    match (earlier.target, later.target) {
        (BarrierTarget::Buffer(x), BarrierTarget::Buffer(y)) => x == y,
        (
            BarrierTarget::Texture {
                texture: tx,
                subresource: rx,
            },
            BarrierTarget::Texture {
                texture: ty,
                subresource: ry,
            },
        ) => tx == ty && subresource_range_contains(&rx, &ry),
        _ => false,
    }
}

/// Merge `next` into `prev` when both target the same texture, aspect, and `(before, after)`
/// transition across contiguous mip or array-layer ranges.
fn try_merge_adjacent_texture_barrier(prev: &mut Barrier, next: Barrier) -> bool {
    if prev.before != next.before || prev.after != next.after {
        return false;
    }
    let (
        BarrierTarget::Texture {
            texture: pt,
            subresource: pr,
        },
        BarrierTarget::Texture {
            texture: nt,
            subresource: nr,
        },
    ) = (&mut prev.target, next.target)
    else {
        return false;
    };
    if *pt != nt || pr.aspect != nr.aspect {
        return false;
    }
    if pr.base_layer == nr.base_layer && pr.layer_count == nr.layer_count {
        if pr.base_mip.checked_add(pr.mip_count) == Some(nr.base_mip)
            && let Some(new_count) = pr.mip_count.checked_add(nr.mip_count)
        {
            pr.mip_count = new_count;
            return true;
        }
        if nr.base_mip.checked_add(nr.mip_count) == Some(pr.base_mip)
            && let Some(new_count) = nr.mip_count.checked_add(pr.mip_count)
        {
            pr.base_mip = nr.base_mip;
            pr.mip_count = new_count;
            return true;
        }
    }
    if pr.base_mip == nr.base_mip && pr.mip_count == nr.mip_count {
        if pr.base_layer.checked_add(pr.layer_count) == Some(nr.base_layer)
            && let Some(new_count) = pr.layer_count.checked_add(nr.layer_count)
        {
            pr.layer_count = new_count;
            return true;
        }
        if nr.base_layer.checked_add(nr.layer_count) == Some(pr.base_layer)
            && let Some(new_count) = nr.layer_count.checked_add(pr.layer_count)
        {
            pr.base_layer = nr.base_layer;
            pr.layer_count = new_count;
            return true;
        }
    }
    false
}

/// Drop provably redundant barriers and merge adjacent identical texture subresource ranges
/// within one zero-work barrier batch before handing it to `host.barriers`.
///
/// Invariants:
/// - Read-only self-transitions (`before == after` and [`is_read_only_barrier_state`]) are dropped.
/// - Write-capable/general/special self-transitions (e.g. `UnorderedAccess -> UnorderedAccess`,
///   `RenderTarget -> RenderTarget`, `CopyDest -> CopyDest`, `DepthStencilWrite -> DepthStencilWrite`)
///   are never dropped solely for having `before == after`; only an identical barrier whose
///   resource/subresource had no intervening conflicting barrier in the same batch is collapsed.
/// - Sequential chained transitions (`A -> B`, `B -> C`) and round-trips (`A -> B`, `B -> A`,
///   `A -> B`) preserve exact ordering.
fn coalesce_resource_barriers(barriers: &mut Vec<Barrier>) {
    if barriers.is_empty() {
        return;
    }
    let mut write = 0usize;
    for read in 0..barriers.len() {
        let next = barriers[read];
        if next.before == next.after && is_read_only_barrier_state(next.before) {
            continue;
        }
        if write > 0 {
            let start = write.saturating_sub(BARRIER_DEDUP_LOOKBACK);
            if let Some(last_overlap) = barriers[start..write]
                .iter()
                .rev()
                .find(|prev| targets_overlap(prev.target, next.target))
                && barrier_subsumes(last_overlap, &next)
            {
                continue;
            }
            if try_merge_adjacent_texture_barrier(&mut barriers[write - 1], next) {
                continue;
            }
        }
        barriers[write] = next;
        write += 1;
    }
    barriers.truncate(write);
}

/// Collapse exact duplicate [`GlobalBarrier`] entries within one zero-work global barrier batch.
fn coalesce_global_barriers(barriers: &mut Vec<GlobalBarrier>) {
    if barriers.len() <= 1 {
        return;
    }
    let mut write = 0usize;
    for read in 0..barriers.len() {
        let next = barriers[read];
        let start = write.saturating_sub(BARRIER_DEDUP_LOOKBACK);
        if barriers[start..write].contains(&next) {
            continue;
        }
        barriers[write] = next;
        write += 1;
    }
    barriers.truncate(write);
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
    coalesce_global_barriers(&mut barriers);
    let r = host.global_barriers(cmd, &barriers);
    rec.record_op(r, ReplayOpRef::GlobalBarriers(&barriers));
}

fn emit_barriers_with_tex_transitions(
    host: &dyn HostGpu,
    rec: &mut Recording,
    cmd: CommandListId,
    mut barriers: Vec<Barrier>,
    tex_transitions: Vec<(Arc<XboxTextureGuestBacking>, Option<u32>, ResourceState)>,
    state_transitions: Vec<(Weak<ResourceInner>, ResourceState)>,
) {
    coalesce_resource_barriers(&mut barriers);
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

#[cfg(test)]
mod tests {
    use super::super::tests::{CaptureBarriersHost, CapturedBarrierEvent};
    use super::*;
    use crate::cmdlist::BufferAddressRegistry;
    use crate::cmdlist::lifecycle::new_command_list;
    use crate::heap::DescriptorRegistry;
    use crate::types::D3D12_COMMAND_LIST_TYPE_DIRECT;
    use gantry_host_api::execution::{MemoryAccess, SyncStages};
    use gantry_host_api::resource::{BufferDesc, BufferUsage, TextureDesc, TextureUsage};

    fn tex_range(
        base_mip: u32,
        mip_count: u32,
        base_layer: u32,
        layer_count: u32,
    ) -> SubresourceRange {
        SubresourceRange {
            aspect: TextureAspect::Color,
            base_mip,
            mip_count,
            base_layer,
            layer_count,
        }
    }

    #[test]
    fn coalesce_drops_read_only_noops_and_preserves_write_and_general_self_barriers() {
        let buf = BufferId::new(1, 1);
        let tex = TextureId::new(2, 1);
        let whole = tex_range(0, 1, 0, 1);

        let mut barriers = vec![
            Barrier::buffer(
                buf,
                ResourceState::ShaderResource,
                ResourceState::ShaderResource,
            ),
            Barrier::texture(
                tex,
                whole,
                ResourceState::CopySource,
                ResourceState::CopySource,
            ),
            Barrier::texture(
                tex,
                SubresourceRange::single(TextureAspect::Depth),
                ResourceState::DepthStencilRead,
                ResourceState::DepthStencilRead,
            ),
            Barrier::buffer(
                buf,
                ResourceState::VertexBuffer,
                ResourceState::VertexBuffer,
            ),
            Barrier::buffer(buf, ResourceState::IndexBuffer, ResourceState::IndexBuffer),
            Barrier::buffer(
                buf,
                ResourceState::IndirectArgument,
                ResourceState::IndirectArgument,
            ),
            // Must NOT be dropped:
            Barrier::buffer(
                buf,
                ResourceState::UnorderedAccess,
                ResourceState::UnorderedAccess,
            ),
            Barrier::texture(
                tex,
                whole,
                ResourceState::RenderTarget,
                ResourceState::RenderTarget,
            ),
            Barrier::texture(
                tex,
                whole,
                ResourceState::DepthStencilWrite,
                ResourceState::DepthStencilWrite,
            ),
            Barrier::buffer(buf, ResourceState::CopyDest, ResourceState::CopyDest),
            Barrier::buffer(buf, ResourceState::Common, ResourceState::Common),
        ];

        coalesce_resource_barriers(&mut barriers);

        assert_eq!(
            barriers,
            vec![
                Barrier::buffer(
                    buf,
                    ResourceState::UnorderedAccess,
                    ResourceState::UnorderedAccess
                ),
                Barrier::texture(
                    tex,
                    whole,
                    ResourceState::RenderTarget,
                    ResourceState::RenderTarget
                ),
                Barrier::texture(
                    tex,
                    whole,
                    ResourceState::DepthStencilWrite,
                    ResourceState::DepthStencilWrite
                ),
                Barrier::buffer(buf, ResourceState::CopyDest, ResourceState::CopyDest),
                Barrier::buffer(buf, ResourceState::Common, ResourceState::Common),
            ]
        );
    }

    #[test]
    fn coalesce_dedups_exact_duplicates_without_corrupting_chains_or_round_trips() {
        let b1 = BufferId::new(10, 1);
        let b2 = BufferId::new(11, 1);
        let t1 = TextureId::new(20, 1);
        let whole = tex_range(0, 1, 0, 1);

        // Consecutive and non-consecutive exact duplicates (including UAV->UAV) collapse.
        let mut dups = vec![
            Barrier::buffer(
                b1,
                ResourceState::UnorderedAccess,
                ResourceState::UnorderedAccess,
            ),
            Barrier::buffer(
                b1,
                ResourceState::UnorderedAccess,
                ResourceState::UnorderedAccess,
            ),
            Barrier::buffer(
                b2,
                ResourceState::UnorderedAccess,
                ResourceState::UnorderedAccess,
            ),
            Barrier::buffer(
                b1,
                ResourceState::UnorderedAccess,
                ResourceState::UnorderedAccess,
            ),
            Barrier::texture(
                t1,
                whole,
                ResourceState::CopyDest,
                ResourceState::ShaderResource,
            ),
            Barrier::texture(
                t1,
                whole,
                ResourceState::CopyDest,
                ResourceState::ShaderResource,
            ),
        ];
        coalesce_resource_barriers(&mut dups);
        assert_eq!(
            dups,
            vec![
                Barrier::buffer(
                    b1,
                    ResourceState::UnorderedAccess,
                    ResourceState::UnorderedAccess
                ),
                Barrier::buffer(
                    b2,
                    ResourceState::UnorderedAccess,
                    ResourceState::UnorderedAccess
                ),
                Barrier::texture(
                    t1,
                    whole,
                    ResourceState::CopyDest,
                    ResourceState::ShaderResource
                ),
            ]
        );

        // Chained transitions (A -> B, B -> C) preserve exact order.
        let mut chain = vec![
            Barrier::texture(
                t1,
                whole,
                ResourceState::CopyDest,
                ResourceState::RenderTarget,
            ),
            Barrier::texture(
                t1,
                whole,
                ResourceState::RenderTarget,
                ResourceState::ShaderResource,
            ),
        ];
        let expected_chain = chain.clone();
        coalesce_resource_barriers(&mut chain);
        assert_eq!(chain, expected_chain);

        // Round-trip (A -> B, B -> A, A -> B) MUST NOT drop the trailing A -> B.
        let mut round_trip = vec![
            Barrier::texture(
                t1,
                whole,
                ResourceState::ShaderResource,
                ResourceState::CopyDest,
            ),
            Barrier::texture(
                t1,
                whole,
                ResourceState::CopyDest,
                ResourceState::ShaderResource,
            ),
            Barrier::texture(
                t1,
                whole,
                ResourceState::ShaderResource,
                ResourceState::CopyDest,
            ),
        ];
        let expected_round_trip = round_trip.clone();
        coalesce_resource_barriers(&mut round_trip);
        assert_eq!(round_trip, expected_round_trip);
    }

    #[test]
    fn coalesce_merges_contiguous_mips_and_layers_only_when_compatible() {
        let t1 = TextureId::new(30, 1);
        let t2 = TextureId::new(31, 1);

        // Forward contiguous mips + reverse contiguous layers.
        let mut mips = vec![
            Barrier::texture(
                t1,
                tex_range(0, 1, 0, 1),
                ResourceState::CopyDest,
                ResourceState::ShaderResource,
            ),
            Barrier::texture(
                t1,
                tex_range(1, 1, 0, 1),
                ResourceState::CopyDest,
                ResourceState::ShaderResource,
            ),
            Barrier::texture(
                t1,
                tex_range(2, 2, 0, 1),
                ResourceState::CopyDest,
                ResourceState::ShaderResource,
            ),
            // Gap at mip 4 -> must remain separate.
            Barrier::texture(
                t1,
                tex_range(5, 1, 0, 1),
                ResourceState::CopyDest,
                ResourceState::ShaderResource,
            ),
            // Different texture -> separate.
            Barrier::texture(
                t2,
                tex_range(0, 4, 2, 1),
                ResourceState::RenderTarget,
                ResourceState::ShaderResource,
            ),
            // Reverse contiguous layer on t2 -> merges to layers 1..3.
            Barrier::texture(
                t2,
                tex_range(0, 4, 1, 1),
                ResourceState::RenderTarget,
                ResourceState::ShaderResource,
            ),
            // Duplicate subresource already subsumed by preceding merged range -> dropped.
            Barrier::texture(
                t2,
                tex_range(0, 4, 2, 1),
                ResourceState::RenderTarget,
                ResourceState::ShaderResource,
            ),
        ];
        coalesce_resource_barriers(&mut mips);
        assert_eq!(
            mips,
            vec![
                Barrier::texture(
                    t1,
                    tex_range(0, 4, 0, 1),
                    ResourceState::CopyDest,
                    ResourceState::ShaderResource
                ),
                Barrier::texture(
                    t1,
                    tex_range(5, 1, 0, 1),
                    ResourceState::CopyDest,
                    ResourceState::ShaderResource
                ),
                Barrier::texture(
                    t2,
                    tex_range(0, 4, 1, 2),
                    ResourceState::RenderTarget,
                    ResourceState::ShaderResource
                ),
            ]
        );
    }

    #[test]
    fn coalesce_global_barriers_dedups_exact_entries_only() {
        let g1 = GlobalBarrier::FULL;
        let g2 = GlobalBarrier {
            before: SyncStages::COMPUTE_SHADING,
            before_access: MemoryAccess::SHADER_WRITE,
            after: SyncStages::COMPUTE_SHADING,
            after_access: MemoryAccess::SHADER_READ,
        };
        let mut globals = vec![g1, g1, g2, g1, g2];
        coalesce_global_barriers(&mut globals);
        assert_eq!(globals, vec![g1, g2]);
    }

    #[test]
    fn pending_barrier_queue_emit_all_skips_noop_batches_and_coalesces_globals() {
        let host_impl = Arc::new(CaptureBarriersHost::new());
        let host_arc: Arc<dyn HostGpu> = host_impl.clone();
        let buf = host_arc
            .create_buffer(&BufferDesc::new(
                256,
                BufferUsage {
                    unordered_access: true,
                    copy_source: true,
                    copy_dest: true,
                    ..BufferUsage::NONE
                },
            ))
            .unwrap();
        let mut tex_desc = TextureDesc::texture_2d(
            16,
            16,
            Format::R8G8B8A8Unorm,
            TextureUsage {
                sampled: true,
                copy_dest: true,
                ..TextureUsage::NONE
            },
        );
        tex_desc.mip_levels = 4;
        let tex = host_arc.create_texture(&tex_desc).unwrap();
        let cl = new_command_list(
            Arc::clone(&host_arc),
            Arc::new(DescriptorRegistry::new()),
            Arc::new(BufferAddressRegistry::default()),
            D3D12_COMMAND_LIST_TYPE_DIRECT,
            std::ptr::null_mut(),
        )
        .unwrap();

        let mut rec = cl.state.recording.lock().unwrap();
        let cmd = rec.active_segment_id_pinned(&*host_arc).unwrap();
        let mut q = PendingBarrierQueue::default();
        // Read-only no-op batch -> must emit zero host.barriers calls.
        q.push_resource(Barrier::buffer(
            buf,
            ResourceState::ShaderResource,
            ResourceState::ShaderResource,
        ));
        // Duplicate global barriers -> must collapse to one entry.
        q.push_global(GlobalBarrier::FULL);
        q.push_global(GlobalBarrier::FULL);
        // Adjacent mip barriers -> must merge to one barrier with mip_count=4.
        for mip in 0..4 {
            q.push_resource(Barrier::texture(
                tex,
                tex_range(mip, 1, 0, 1),
                ResourceState::CopyDest,
                ResourceState::ShaderResource,
            ));
        }
        q.emit_all(&*host_arc, &mut rec, cmd);
        drop(rec);

        let events = host_impl.recorded_events.lock().unwrap().clone();
        assert_eq!(events.len(), 2);
        assert!(matches!(
            events[0],
            CapturedBarrierEvent::Global(GlobalBarrier::FULL)
        ));
        assert!(matches!(
            events[1],
            CapturedBarrierEvent::Resource(b)
                if b == Barrier::texture(
                    tex,
                    tex_range(0, 4, 0, 1),
                    ResourceState::CopyDest,
                    ResourceState::ShaderResource
                )
        ));
    }
}
