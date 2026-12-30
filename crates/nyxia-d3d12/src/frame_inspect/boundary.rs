//! Pass-boundary pre/post patch sampling for `NYXIA_FRAME_INSPECT_WATCH_TEX_IDS`.
//!
//! End-of-frame readback cannot show what a texture held *before* a pass overwrote it, and a
//! copy cannot be retroactively inserted into a command list that was already submitted. Watched
//! captures therefore route every executed command list through
//! [`crate::cmdlist::CommandListState::materialize_replay_segments_for_submit`], whose replay
//! loop calls a [`BoundaryInjector`] immediately before replaying `BeginRenderPass` and
//! immediately after replaying `EndRenderPass` (never inside a render pass). For each watched
//! color attachment the injector emits `Barriers -> CopyTextureToBuffer -> Barriers`, restoring the
//! exact pre-copy resource state, into a retained staging buffer.
//!
//! Ordinals are assigned at harvest, which runs after submission. Samples therefore register
//! under a per-materialization *group* tagged with the pass's local `BeginRenderPass` index, and
//! [`ActiveCapture::bind_boundary_group`] resolves `(pass_ordinal, submission_index)` when the
//! same command list is harvested. Staging buffers are decoded and destroyed at
//! [`finalize_boundary_samples`] after the GPU has gone idle; a failed submission discards its
//! still-pending groups through [`PendingBoundaryGuard`].

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Weak};

use gantry_host_api::command::{
    Barrier, BarrierTarget, BufferTextureCopy, ColorAttachment, TextureSubresource,
};
use gantry_host_api::descriptor::DescriptorRange;
use gantry_host_api::resource::{
    BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, SubresourceRange, TextureAspect,
};
use gantry_host_api::{BufferId, CommandListId, GpuResult, HostGpu, TextureId};

use super::decode::{
    FormatClass, PatchRegion, decode_region_stats, inspect_format_spec, sample_patch_regions,
};
use super::descriptors::{HeapLookup, resolve_watched_compute_uav_views};
use super::graph::PassBoundarySampleReport;
use super::{
    ACTIVE_CAPTURE, ActiveCapture, TextureViewMeta, host_key, inspect_config, is_capturing,
    registries,
};
use crate::cmdlist::ReplayOpRef;
use crate::dxgi::compute_readback_layout;
use crate::resource::ResourceHandle;
use crate::trace::opaque_texture_id;
use crate::types::D3D12_RESOURCE_DIMENSION_TEXTURE2D;

/// Hard cap on boundary patch samples (each `before` or `after` copy counts as one) per frame.
pub(super) const MAX_BOUNDARY_SAMPLES: usize = 48;

/// Hard cap on boundary records (copied or skipped) per frame, bounding the report size when
/// many watched passes are skipped.
pub(super) const MAX_BOUNDARY_RECORDS: usize = 128;

const PATCH_CENTER_INDEX: usize = 0;
const PATCH_OUTER_TOP_INDEX: usize = 2;

/// Select the distinct boundary patches (`center`, plus `outer_top` when the clamped regions
/// differ for the attachment dimensions).
fn boundary_patch_regions(width: u32, height: u32) -> Vec<PatchRegion> {
    let all = sample_patch_regions(width, height);
    let center = all[PATCH_CENTER_INDEX];
    let outer_top = all[PATCH_OUTER_TOP_INDEX];
    if center.offset == outer_top.offset && center.extent == outer_top.extent {
        vec![center]
    } else {
        vec![center, outer_top]
    }
}

const PHASE_BEFORE: &str = "before";
const PHASE_AFTER: &str = "after";

/// Return `true` when `NYXIA_FRAME_INSPECT_WATCH_TEX_IDS` configured at least one texture.
#[inline]
#[must_use]
pub(crate) fn has_watched_textures() -> bool {
    inspect_config().is_some_and(|c| !c.watch_tex_ids.is_empty())
}

/// Begin boundary injection for one command-list materialization using the process-wide
/// configuration. Returns `None` (no extra host work at all) unless a watched capture is active.
pub(crate) fn begin_boundary_injection(
    host: &Arc<dyn HostGpu>,
    heaps: &HeapLookup,
) -> Option<BoundaryInjector> {
    if !is_capturing() {
        return None;
    }
    let cfg = inspect_config()?;
    BoundaryInjector::begin_with_heaps(host, &cfg.watch_tex_ids, cfg.max_bytes, heaps.clone())
}

/// Staged patch awaiting end-of-frame decode.
#[derive(Clone, Copy, Debug)]
struct StagedPatch {
    buffer: BufferId,
    row_pitch: u32,
    slice_pitch: u64,
}

#[derive(Clone, Copy, Debug)]
enum RecordOutcome {
    Skipped(&'static str),
    Staged(StagedPatch),
}

/// How a boundary sample maps back to a harvested timeline pass.
#[derive(Clone, Copy, Debug)]
enum BoundaryTarget {
    /// 0-based `BeginRenderPass` index within the command list.
    GraphicsPass(u32),
    /// Flat replay-op index of a `Dispatch` / `DispatchIndirect` / `DispatchIndirectEx` op.
    ComputeOp(u32),
}

#[cfg(test)]
impl BoundaryTarget {
    fn raw_index(self) -> u32 {
        match self {
            Self::GraphicsPass(i) | Self::ComputeOp(i) => i,
        }
    }
}

/// One registered pre/post sample (or skip) not yet bound to a harvested pass.
#[derive(Clone, Copy, Debug)]
struct BoundaryRecord {
    group: u64,
    host_key: usize,
    target: BoundaryTarget,
    tex_id: u64,
    phase: &'static str,
    patch: &'static str,
    format: Format,
    offset: [u32; 2],
    extent: [u32; 2],
    outcome: RecordOutcome,
}

#[derive(Clone, Copy, Debug)]
struct BoundRecord {
    rec: BoundaryRecord,
    pass_ordinal: Option<u32>,
    submission_index: u32,
}

/// Counters reserved against the per-frame caps by an injector that has not finished yet.
#[derive(Clone, Copy, Debug, Default)]
struct Reservation {
    records: usize,
    copies: usize,
    bytes: u64,
}

/// Boundary-sample bookkeeping retained in [`ActiveCapture`].
#[derive(Default)]
pub(super) struct BoundaryState {
    next_group: u64,
    /// Registered but not yet harvested (FIFO).
    pending: Vec<BoundaryRecord>,
    /// Bound to a harvested pass (FIFO, awaiting decode at finalize).
    bound: Vec<BoundRecord>,
    reserved: Reservation,
    /// Effective texture state of watched textures at the end of the last materialized list.
    tex_state: HashMap<(usize, TextureId), ResourceState>,
    truncated: bool,
}

impl BoundaryState {
    fn unreserve(&mut self, r: Reservation) {
        self.reserved.records = self.reserved.records.saturating_sub(r.records);
        self.reserved.copies = self.reserved.copies.saturating_sub(r.copies);
        self.reserved.bytes = self.reserved.bytes.saturating_sub(r.bytes);
    }
}

#[cfg(test)]
impl BoundaryState {
    pub(super) fn pending_len(&self) -> usize {
        self.pending.len()
    }

    pub(super) fn bound_len(&self) -> usize {
        self.bound.len()
    }

    pub(super) fn reserved_bytes(&self) -> u64 {
        self.reserved.bytes
    }

    /// `(local_pass_index_or_op_index, phase, skip_reason)` of every pending record, in FIFO order.
    pub(super) fn pending_view(&self) -> Vec<(u32, &'static str, Option<&'static str>)> {
        self.pending
            .iter()
            .map(|r| {
                let reason = match r.outcome {
                    RecordOutcome::Skipped(reason) => Some(reason),
                    RecordOutcome::Staged(_) => None,
                };
                (r.target.raw_index(), r.phase, reason)
            })
            .collect()
    }

    /// Staging buffers of every bound (harvested) record.
    pub(super) fn bound_staged_buffers(&self) -> Vec<BufferId> {
        self.bound
            .iter()
            .filter_map(|b| match b.rec.outcome {
                RecordOutcome::Staged(p) => Some(p.buffer),
                RecordOutcome::Skipped(_) => None,
            })
            .collect()
    }
}

impl ActiveCapture {
    /// Bind the pending boundary records of `group` to the passes harvested from the command list
    /// they were materialized for, resolving `(pass_ordinal, submission_index)` in FIFO order.
    pub(super) fn bind_boundary_group(
        &mut self,
        group: u64,
        submission_index: u32,
        local_pass_to_global: &[Option<u32>],
        compute_op_to_global: &HashMap<u32, Option<u32>>,
    ) {
        let state = &mut self.boundary;
        let pending = std::mem::take(&mut state.pending);
        for rec in pending {
            if rec.group == group {
                let pass_ordinal = match rec.target {
                    BoundaryTarget::GraphicsPass(li) => {
                        local_pass_to_global.get(li as usize).copied().flatten()
                    }
                    BoundaryTarget::ComputeOp(op_idx) => {
                        compute_op_to_global.get(&op_idx).copied().flatten()
                    }
                };
                state.bound.push(BoundRecord {
                    rec,
                    pass_ordinal,
                    submission_index,
                });
            } else {
                state.pending.push(rec);
            }
        }
    }
}

/// Per-attachment sampling decision made when the pass begins.
#[derive(Clone, Copy, Debug)]
enum AttachmentPlan {
    Skip(&'static str),
    Copy {
        buffer_before: BufferId,
        buffer_after: BufferId,
        row_pitch: u32,
        slice_pitch: u64,
    },
}

#[derive(Clone, Copy, Debug)]
struct OpenPatch {
    name: &'static str,
    offset: [u32; 2],
    extent: [u32; 2],
    plan: AttachmentPlan,
}

#[derive(Clone, Debug)]
struct OpenAttachment {
    tex_id: TextureId,
    opaque: u64,
    format: Format,
    seed_state: ResourceState,
    patches: Vec<OpenPatch>,
}

struct OpenPass {
    target: BoundaryTarget,
    attachments: Vec<OpenAttachment>,
}

/// Injects pass-boundary copies while one closed command list is replayed onto fresh one-shot
/// host command lists. Created by [`begin_boundary_injection`] (or [`BoundaryInjector::begin`]);
/// dropping it without [`BoundaryInjector::finish`] destroys its never-submitted staging buffers
/// and releases its cap reservations.
pub(crate) struct BoundaryInjector {
    host: Arc<dyn HostGpu>,
    hkey: usize,
    group: u64,
    watch: Vec<u64>,
    max_bytes: u64,
    next_local_pass: u32,
    cur_op_index: u32,
    /// Mirrors `harvest.rs`'s `active_pass.is_some()` so unwatched render passes still keep
    /// graphics descriptor tables out of `compute_tables`.
    in_render_pass: bool,
    heaps: HeapLookup,
    compute_tables: BTreeMap<u32, Vec<DescriptorRange>>,
    watched_compute_uavs: Option<Vec<TextureViewMeta>>,
    open: Option<OpenPass>,
    open_compute: Option<OpenPass>,
    /// Effective texture state of watched textures, tracked across replayed `Barriers` ops.
    tex_state: HashMap<TextureId, ResourceState>,
    records: Vec<BoundaryRecord>,
    created_buffers: Vec<BufferId>,
    reserved: Reservation,
    finished: bool,
}

impl BoundaryInjector {
    /// Start injection for one command-list materialization without descriptor-heap lookup
    /// (graphics render passes only).
    ///
    /// Returns `None` when `watch` is empty or no capture is active, so callers add zero host
    /// operations in those cases.
    #[cfg(test)]
    pub(crate) fn begin(host: &Arc<dyn HostGpu>, watch: &[u64], max_bytes: u64) -> Option<Self> {
        Self::begin_with_heaps(host, watch, max_bytes, HeapLookup::new())
    }

    /// Start injection for one command-list materialization with descriptor-heap lookup so
    /// compute dispatches writing watched `StorageTexture` UAVs are also sampled.
    pub(crate) fn begin_with_heaps(
        host: &Arc<dyn HostGpu>,
        watch: &[u64],
        max_bytes: u64,
        heaps: HeapLookup,
    ) -> Option<Self> {
        if watch.is_empty() {
            return None;
        }
        let hkey = host_key(host);
        let mut guard = ACTIVE_CAPTURE.lock().unwrap_or_else(|p| p.into_inner());
        let cap = guard.as_mut()?;
        let group = cap.boundary.next_group;
        cap.boundary.next_group = cap.boundary.next_group.saturating_add(1);
        let tex_state = cap
            .boundary
            .tex_state
            .iter()
            .filter(|((h, _), _)| *h == hkey)
            .map(|((_, t), s)| (*t, *s))
            .collect();
        Some(Self {
            host: Arc::clone(host),
            hkey,
            group,
            watch: watch.to_vec(),
            max_bytes,
            next_local_pass: 0,
            cur_op_index: 0,
            in_render_pass: false,
            heaps,
            compute_tables: BTreeMap::new(),
            watched_compute_uavs: None,
            open: None,
            open_compute: None,
            tex_state,
            records: Vec::new(),
            created_buffers: Vec::new(),
            reserved: Reservation::default(),
            finished: false,
        })
    }

    /// Observe `op` immediately before it is replayed. Emits the `before` samples when `op` is a
    /// `BeginRenderPass` (so the copy lands outside the render pass) or a compute dispatch writing
    /// a watched UAV, tracks compute descriptor tables outside render passes, and tracks
    /// watched-texture state across `Barriers`.
    pub(crate) fn before_replay(
        &mut self,
        cmd: CommandListId,
        op: ReplayOpRef<'_>,
    ) -> GpuResult<()> {
        match op {
            ReplayOpRef::Barriers(barriers) => self.observe_barriers(barriers),
            ReplayOpRef::SetDescriptorTable { parameter, ranges } => {
                if !self.in_render_pass {
                    let changed = self
                        .compute_tables
                        .get(&parameter)
                        .is_none_or(|old| old.as_slice() != ranges);
                    if changed {
                        self.compute_tables.insert(parameter, ranges.to_vec());
                        self.watched_compute_uavs = None;
                    }
                }
            }
            ReplayOpRef::BeginRenderPass { colors, .. } => {
                self.in_render_pass = true;
                self.begin_pass(cmd, colors)?;
            }
            ReplayOpRef::Dispatch(_)
            | ReplayOpRef::DispatchIndirect(_)
            | ReplayOpRef::DispatchIndirectEx(_) => {
                self.in_render_pass = false;
                self.begin_compute_dispatch(cmd)?;
            }
            ReplayOpRef::ClearColorTexture { .. }
            | ReplayOpRef::CopyTexture(_)
            | ReplayOpRef::ResolveTexture(_)
            | ReplayOpRef::CopyBufferToTexture(_)
            | ReplayOpRef::CopyTextureToBuffer(_) => {
                self.abandon_open_pass();
                self.in_render_pass = false;
            }
            _ => {}
        }
        Ok(())
    }

    /// Observe `op` immediately after it is replayed. Emits the `after` samples when `op` is an
    /// `EndRenderPass` or a compute dispatch with watched UAVs.
    pub(crate) fn after_replay(
        &mut self,
        cmd: CommandListId,
        op: ReplayOpRef<'_>,
    ) -> GpuResult<()> {
        match op {
            ReplayOpRef::EndRenderPass => {
                self.in_render_pass = false;
                self.end_pass(cmd)?;
            }
            ReplayOpRef::Dispatch(_)
            | ReplayOpRef::DispatchIndirect(_)
            | ReplayOpRef::DispatchIndirectEx(_) => {
                self.end_compute_dispatch(cmd)?;
            }
            _ => {}
        }
        self.cur_op_index = self.cur_op_index.saturating_add(1);
        Ok(())
    }

    /// Commit the registered samples to the active capture and return the group token that
    /// [`super::harvest_submitted_command_list_with_boundary`] binds to harvested passes.
    pub(crate) fn finish(mut self) -> u64 {
        self.abandon_open_pass();
        self.abandon_open_compute();
        self.finished = true;
        let mut guard = ACTIVE_CAPTURE.lock().unwrap_or_else(|p| p.into_inner());
        let mut used: Vec<BufferId> = Vec::new();
        if let Some(cap) = guard.as_mut() {
            for rec in &self.records {
                if let RecordOutcome::Staged(p) = rec.outcome {
                    used.push(p.buffer);
                }
            }
            cap.boundary.pending.append(&mut self.records);
            for (tex, state) in self.tex_state.drain() {
                cap.boundary.tex_state.insert((self.hkey, tex), state);
            }
            // Reservations now belong to the capture; nothing to roll back on drop.
            self.reserved = Reservation::default();
        } else {
            // The capture window closed while this list was being materialized. The staging
            // buffers are still referenced by the not-yet-submitted replay list, so they cannot
            // be destroyed here; the few KiB are deliberately leaked instead of risking a
            // use-after-free.
            used.extend(self.created_buffers.drain(..));
            self.records.clear();
        }
        drop(guard);
        let created = std::mem::take(&mut self.created_buffers);
        for buf in created {
            if !used.contains(&buf) {
                self.host.destroy_buffer(buf);
            }
        }
        self.group
    }

    fn observe_barriers(&mut self, barriers: &[Barrier]) {
        for b in barriers {
            if let BarrierTarget::Texture {
                texture,
                subresource,
            } = b.target
                && subresource.base_mip == 0
                && subresource.base_layer == 0
                && self.watch.contains(&opaque_texture_id(texture))
            {
                self.tex_state.insert(texture, b.after);
            }
        }
    }

    fn begin_pass(&mut self, cmd: CommandListId, colors: &[ColorAttachment]) -> GpuResult<()> {
        self.abandon_open_pass();
        let local_index = self.next_local_pass;
        self.next_local_pass = self.next_local_pass.saturating_add(1);

        let mut matched: Vec<TextureViewMeta> = Vec::new();
        {
            let views = registries().views.read().unwrap_or_else(|p| p.into_inner());
            for c in colors {
                if let Some(vm) = views.get(&(self.hkey, c.view))
                    && self.watch.contains(&opaque_texture_id(vm.tex_id))
                    && !matched.iter().any(|m| m.tex_id == vm.tex_id)
                {
                    matched.push(*vm);
                }
            }
        }
        if matched.is_empty() {
            return Ok(());
        }
        let target = BoundaryTarget::GraphicsPass(local_index);
        self.open = Some(OpenPass {
            target,
            attachments: Vec::new(),
        });
        for vm in matched {
            let att = self.plan_attachment(&vm);
            self.emit_phase(cmd, target, &att, PHASE_BEFORE)?;
            if let Some(open) = self.open.as_mut() {
                open.attachments.push(att);
            }
        }
        Ok(())
    }

    fn end_pass(&mut self, cmd: CommandListId) -> GpuResult<()> {
        let Some(open) = self.open.take() else {
            return Ok(());
        };
        for att in &open.attachments {
            self.emit_phase(cmd, open.target, att, PHASE_AFTER)?;
        }
        Ok(())
    }

    fn begin_compute_dispatch(&mut self, cmd: CommandListId) -> GpuResult<()> {
        self.abandon_open_pass();
        self.abandon_open_compute();
        if self.heaps.is_empty() || self.compute_tables.is_empty() {
            return Ok(());
        }
        let matched = match &self.watched_compute_uavs {
            Some(cached) => cached.clone(),
            None => {
                let views = registries().views.read().unwrap_or_else(|p| p.into_inner());
                let resolved = resolve_watched_compute_uav_views(
                    self.hkey,
                    &views,
                    &self.heaps,
                    &self.compute_tables,
                    &self.watch,
                );
                self.watched_compute_uavs = Some(resolved.clone());
                resolved
            }
        };
        if matched.is_empty() {
            return Ok(());
        }
        let target = BoundaryTarget::ComputeOp(self.cur_op_index);
        self.open_compute = Some(OpenPass {
            target,
            attachments: Vec::new(),
        });
        for vm in matched {
            let att = self.plan_attachment(&vm);
            self.emit_phase(cmd, target, &att, PHASE_BEFORE)?;
            if let Some(open) = self.open_compute.as_mut() {
                open.attachments.push(att);
            }
        }
        Ok(())
    }

    fn end_compute_dispatch(&mut self, cmd: CommandListId) -> GpuResult<()> {
        let Some(open) = self.open_compute.take() else {
            return Ok(());
        };
        for att in &open.attachments {
            self.emit_phase(cmd, open.target, att, PHASE_AFTER)?;
        }
        Ok(())
    }

    /// A pass that never closed within this list: record its `after` samples as skipped.
    fn abandon_open_pass(&mut self) {
        let Some(open) = self.open.take() else {
            return;
        };
        for att in &open.attachments {
            for patch in &att.patches {
                self.push_record(
                    open.target,
                    att,
                    patch,
                    PHASE_AFTER,
                    RecordOutcome::Skipped("pass_not_closed"),
                );
            }
        }
    }

    fn abandon_open_compute(&mut self) {
        let Some(open) = self.open_compute.take() else {
            return;
        };
        for att in &open.attachments {
            for patch in &att.patches {
                self.push_record(
                    open.target,
                    att,
                    patch,
                    PHASE_AFTER,
                    RecordOutcome::Skipped("dispatch_not_closed"),
                );
            }
        }
    }

    fn push_record(
        &mut self,
        target: BoundaryTarget,
        att: &OpenAttachment,
        patch: &OpenPatch,
        phase: &'static str,
        outcome: RecordOutcome,
    ) {
        self.records.push(BoundaryRecord {
            group: self.group,
            host_key: self.hkey,
            target,
            tex_id: att.opaque,
            phase,
            patch: patch.name,
            format: att.format,
            offset: patch.offset,
            extent: patch.extent,
            outcome,
        });
    }

    /// Decide whether and how to sample `vm`, reserving cap budget and allocating before/after
    /// staging buffers for each distinct patch (`center`, plus `outer_top` when distinct).
    fn plan_attachment(&mut self, vm: &TextureViewMeta) -> OpenAttachment {
        let mut att = OpenAttachment {
            tex_id: vm.tex_id,
            opaque: opaque_texture_id(vm.tex_id),
            format: vm.format,
            seed_state: ResourceState::Common,
            patches: Vec::new(),
        };
        let push_single_skip = |this: &mut Self, att: &mut OpenAttachment, reason: &'static str| {
            // Reserve the `before` + `after` record slots first so skips are bounded as well.
            if !this.reserve(Reservation {
                records: 2,
                copies: 0,
                bytes: 0,
            }) {
                mark_truncated();
                return;
            }
            att.patches.push(OpenPatch {
                name: "center",
                offset: [0, 0],
                extent: [0, 0],
                plan: AttachmentPlan::Skip(reason),
            });
        };
        let inner = registries()
            .textures
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(&(self.hkey, vm.tex_id))
            .and_then(Weak::upgrade);
        let Some(inner) = inner else {
            push_single_skip(self, &mut att, "texture_unavailable");
            return att;
        };
        let ResourceHandle::Texture { format, .. } = inner.handle else {
            push_single_skip(self, &mut att, "texture_unavailable");
            return att;
        };
        att.format = format;
        att.seed_state = inner.current_texture_state();
        if inner.desc.dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D {
            push_single_skip(self, &mut att, "not_2d_texture");
            return att;
        }
        if inner.desc.sample_desc.count > 1 {
            push_single_skip(self, &mut att, "msaa");
            return att;
        }
        let spec = match inspect_format_spec(format) {
            Some(spec) if spec.class != FormatClass::Depth => spec,
            _ => {
                push_single_skip(self, &mut att, "unsupported_format");
                return att;
            }
        };
        if vm.base_mip != 0 || vm.base_layer != 0 {
            push_single_skip(self, &mut att, "unsupported_subresource");
            return att;
        }
        let width = u32::try_from(inner.desc.width).unwrap_or(u32::MAX).max(1);
        let height = inner.desc.height.max(1);
        let copy_source = self
            .host
            .texture_desc(vm.tex_id)
            .is_ok_and(|d| d.usage.copy_source);
        for region in boundary_patch_regions(width, height) {
            if !self.reserve(Reservation {
                records: 2,
                copies: 0,
                bytes: 0,
            }) {
                mark_truncated();
                break;
            }
            let offset = [region.offset.x, region.offset.y];
            let extent = [region.extent.width, region.extent.height];
            let Ok((_, row_pitch, slice_pitch)) = compute_readback_layout(
                region.extent.width,
                region.extent.height,
                spec.bytes_per_texel,
            ) else {
                att.patches.push(OpenPatch {
                    name: region.name,
                    offset,
                    extent,
                    plan: AttachmentPlan::Skip("layout_overflow"),
                });
                continue;
            };
            if !copy_source {
                att.patches.push(OpenPatch {
                    name: region.name,
                    offset,
                    extent,
                    plan: AttachmentPlan::Skip("not_copy_source"),
                });
                continue;
            }
            // Charge both staging buffers (before + after) against the sample cap and byte budget.
            let pair = Reservation {
                records: 0,
                copies: 2,
                bytes: slice_pitch.saturating_mul(2),
            };
            if let Err(reason) = self.reserve_copies(pair) {
                att.patches.push(OpenPatch {
                    name: region.name,
                    offset,
                    extent,
                    plan: AttachmentPlan::Skip(reason),
                });
                continue;
            }
            let desc = BufferDesc::new(
                slice_pitch,
                BufferUsage {
                    copy_dest: true,
                    ..Default::default()
                },
            )
            .in_memory(MemoryClass::Readback);
            let before = self.host.create_buffer(&desc);
            let after = self.host.create_buffer(&desc);
            let plan = match (before, after) {
                (Ok(buffer_before), Ok(buffer_after)) => {
                    self.created_buffers.push(buffer_before);
                    self.created_buffers.push(buffer_after);
                    AttachmentPlan::Copy {
                        buffer_before,
                        buffer_after,
                        row_pitch,
                        slice_pitch,
                    }
                }
                (b, a) => {
                    for buf in [b, a].into_iter().flatten() {
                        self.host.destroy_buffer(buf);
                    }
                    self.release(pair);
                    AttachmentPlan::Skip("out_of_memory")
                }
            };
            att.patches.push(OpenPatch {
                name: region.name,
                offset,
                extent,
                plan,
            });
        }
        att
    }

    fn reserve(&mut self, r: Reservation) -> bool {
        let mut guard = ACTIVE_CAPTURE.lock().unwrap_or_else(|p| p.into_inner());
        let Some(cap) = guard.as_mut() else {
            return false;
        };
        let st = &mut cap.boundary;
        if st.reserved.records + r.records > MAX_BOUNDARY_RECORDS {
            return false;
        }
        st.reserved.records += r.records;
        self.reserved.records += r.records;
        true
    }

    fn reserve_copies(&mut self, r: Reservation) -> Result<(), &'static str> {
        let mut guard = ACTIVE_CAPTURE.lock().unwrap_or_else(|p| p.into_inner());
        let Some(cap) = guard.as_mut() else {
            return Err("capture_ended");
        };
        let st = &mut cap.boundary;
        if st.reserved.copies + r.copies > MAX_BOUNDARY_SAMPLES {
            return Err("cap_exceeded");
        }
        if st.reserved.bytes.saturating_add(r.bytes) > self.max_bytes {
            return Err("budget_exceeded");
        }
        st.reserved.copies += r.copies;
        st.reserved.bytes += r.bytes;
        self.reserved.copies += r.copies;
        self.reserved.bytes += r.bytes;
        Ok(())
    }

    fn release(&mut self, r: Reservation) {
        self.reserved.records = self.reserved.records.saturating_sub(r.records);
        self.reserved.copies = self.reserved.copies.saturating_sub(r.copies);
        self.reserved.bytes = self.reserved.bytes.saturating_sub(r.bytes);
        let mut guard = ACTIVE_CAPTURE.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(cap) = guard.as_mut() {
            cap.boundary.unreserve(r);
        }
    }

    fn emit_phase(
        &mut self,
        cmd: CommandListId,
        target: BoundaryTarget,
        att: &OpenAttachment,
        phase: &'static str,
    ) -> GpuResult<()> {
        for patch in &att.patches {
            match patch.plan {
                AttachmentPlan::Skip(reason) => {
                    self.push_record(target, att, patch, phase, RecordOutcome::Skipped(reason));
                }
                AttachmentPlan::Copy {
                    buffer_before,
                    buffer_after,
                    row_pitch,
                    slice_pitch,
                } => {
                    let buffer = if phase == PHASE_BEFORE {
                        buffer_before
                    } else {
                        buffer_after
                    };
                    self.emit_copy(cmd, att, patch, buffer, row_pitch, slice_pitch)?;
                    self.push_record(
                        target,
                        att,
                        patch,
                        phase,
                        RecordOutcome::Staged(StagedPatch {
                            buffer,
                            row_pitch,
                            slice_pitch,
                        }),
                    );
                }
            }
        }
        Ok(())
    }

    /// Emit `Barriers(-> CopySource) -> CopyTextureToBuffer -> Barriers(restore)` for one patch.
    fn emit_copy(
        &mut self,
        cmd: CommandListId,
        att: &OpenAttachment,
        patch: &OpenPatch,
        buffer: BufferId,
        row_pitch: u32,
        slice_pitch: u64,
    ) -> GpuResult<()> {
        let slice_pitch_u32 = u32::try_from(slice_pitch).map_err(|_| {
            gantry_host_api::GpuError::InvalidArgument("boundary slice pitch exceeds u32::MAX")
        })?;
        let state = *self.tex_state.entry(att.tex_id).or_insert(att.seed_state);
        let range = SubresourceRange::whole(TextureAspect::Color, 1, 1);
        if state != ResourceState::CopySource {
            self.host.barriers(
                cmd,
                &[Barrier::texture(
                    att.tex_id,
                    range,
                    state,
                    ResourceState::CopySource,
                )],
            )?;
        }
        let copy = BufferTextureCopy {
            buffer,
            buffer_offset: 0,
            row_pitch,
            slice_pitch: slice_pitch_u32,
            texture: TextureSubresource::whole(att.tex_id, TextureAspect::Color).at(
                gantry_host_api::command::Offset3::new(patch.offset[0], patch.offset[1], 0),
            ),
            extent: gantry_host_api::command::Extent3::new(patch.extent[0], patch.extent[1], 1),
        };
        self.host.copy_texture_to_buffer(cmd, &copy)?;
        if state != ResourceState::CopySource {
            // Never transition back to `Undefined` (illegal in Vulkan); promote to `Common`.
            let restore = if state == ResourceState::Undefined {
                ResourceState::Common
            } else {
                state
            };
            self.host.barriers(
                cmd,
                &[Barrier::texture(
                    att.tex_id,
                    range,
                    ResourceState::CopySource,
                    restore,
                )],
            )?;
            self.tex_state.insert(att.tex_id, restore);
        }
        Ok(())
    }
}

impl Drop for BoundaryInjector {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        // Never submitted: destroy staging buffers immediately and release cap reservations.
        for buf in std::mem::take(&mut self.created_buffers) {
            self.host.destroy_buffer(buf);
        }
        let r = std::mem::take(&mut self.reserved);
        let mut guard = ACTIVE_CAPTURE.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(cap) = guard.as_mut() {
            cap.boundary.unreserve(r);
        }
    }
}

fn mark_truncated() {
    let mut guard = ACTIVE_CAPTURE.lock().unwrap_or_else(|p| p.into_inner());
    if let Some(cap) = guard.as_mut() {
        cap.boundary.truncated = true;
    }
}

/// Discard the still-pending (unharvested) samples of `groups`: used when a submission fails
/// after materialization. Waits for the host to go idle before destroying staging buffers because
/// a partially submitted chunked batch may already reference them.
pub(crate) fn discard_boundary_groups(host: &Arc<dyn HostGpu>, groups: &[u64]) {
    let hkey = host_key(host);
    let removed: Vec<BoundaryRecord> = {
        let mut guard = ACTIVE_CAPTURE.lock().unwrap_or_else(|p| p.into_inner());
        let Some(cap) = guard.as_mut() else {
            return;
        };
        let st = &mut cap.boundary;
        let pending = std::mem::take(&mut st.pending);
        let (gone, keep): (Vec<_>, Vec<_>) = pending
            .into_iter()
            .partition(|r| r.host_key == hkey && groups.contains(&r.group));
        st.pending = keep;
        let mut r = Reservation::default();
        for rec in &gone {
            r.records += 1;
            if let RecordOutcome::Staged(p) = rec.outcome {
                r.copies += 1;
                r.bytes += p.slice_pitch;
            }
        }
        st.unreserve(r);
        gone
    };
    let staged: Vec<BufferId> = removed
        .iter()
        .filter_map(|r| match r.outcome {
            RecordOutcome::Staged(p) => Some(p.buffer),
            RecordOutcome::Skipped(_) => None,
        })
        .collect();
    if staged.is_empty() {
        return;
    }
    let _ = host.wait_idle();
    for buf in staged {
        host.destroy_buffer(buf);
    }
}

/// Discards the pending boundary groups of one `ExecuteCommandLists` batch when dropped.
///
/// Groups already bound to harvested passes are no longer pending, so dropping the guard after a
/// successful submit is a no-op; every early-return failure path releases its staging buffers.
pub(crate) struct PendingBoundaryGuard {
    host: Arc<dyn HostGpu>,
    groups: Vec<u64>,
}

impl PendingBoundaryGuard {
    pub(crate) fn new(host: Arc<dyn HostGpu>) -> Self {
        Self {
            host,
            groups: Vec::new(),
        }
    }

    pub(crate) fn push(&mut self, group: u64) {
        self.groups.push(group);
    }
}

impl Drop for PendingBoundaryGuard {
    fn drop(&mut self) {
        if !self.groups.is_empty() {
            discard_boundary_groups(&self.host, &self.groups);
        }
    }
}

fn read_staged(host: &Arc<dyn HostGpu>, patch: &StagedPatch) -> Result<Vec<u8>, &'static str> {
    let len = usize::try_from(patch.slice_pitch).map_err(|_| "layout_overflow")?;
    let mut mapped = host
        .map_buffer(patch.buffer, 0, patch.slice_pitch)
        .map_err(|_| "readback_failed")?;
    let mut raw = vec![0u8; len];
    let res = mapped.read(0, &mut raw);
    host.unmap_buffer(mapped);
    res.map_err(|_| "readback_failed")?;
    Ok(raw)
}

/// Decode every harvested boundary sample belonging to `host` and destroy all of its staging
/// buffers (including never-harvested pending ones). Waits for the host to go idle first so the
/// frame's GPU work has completed. Returns `(reports, staging bytes charged, truncated)`.
pub(super) fn finalize_boundary_samples(
    host: &Arc<dyn HostGpu>,
    state: &mut BoundaryState,
) -> (Vec<PassBoundarySampleReport>, u64, bool) {
    let hkey = host_key(host);
    let pending = std::mem::take(&mut state.pending);
    let bound = std::mem::take(&mut state.bound);
    let truncated = state.truncated;
    state.reserved = Reservation::default();

    let has_staged =
        |r: &BoundaryRecord| r.host_key == hkey && matches!(r.outcome, RecordOutcome::Staged(_));
    let any_staged = pending.iter().any(has_staged) || bound.iter().any(|b| has_staged(&b.rec));
    let idle = if any_staged {
        host.wait_idle().is_ok()
    } else {
        true
    };

    // Unharvested records belong to submissions that never completed harvest: release them.
    for rec in pending.iter().filter(|r| has_staged(r)) {
        if let RecordOutcome::Staged(p) = rec.outcome {
            host.destroy_buffer(p.buffer);
        }
    }

    let mut reports = Vec::with_capacity(bound.len());
    let mut bytes: u64 = 0;
    for b in bound.into_iter().filter(|b| b.rec.host_key == hkey) {
        let rec = b.rec;
        let (stats, skip_reason) = match rec.outcome {
            RecordOutcome::Skipped(reason) => (None, Some(reason)),
            RecordOutcome::Staged(patch) => {
                bytes = bytes.saturating_add(patch.slice_pitch);
                let result = if idle {
                    read_staged(host, &patch).and_then(|raw| {
                        decode_region_stats(
                            &raw,
                            rec.extent[0],
                            rec.extent[1],
                            patch.row_pitch as usize,
                            rec.format,
                        )
                    })
                } else {
                    Err("readback_failed")
                };
                host.destroy_buffer(patch.buffer);
                match result {
                    Ok(stats) => (Some(stats), None),
                    Err(reason) => (None, Some(reason)),
                }
            }
        };
        reports.push(PassBoundarySampleReport {
            pass_ordinal: b.pass_ordinal,
            submission_index: b.submission_index,
            tex_id: rec.tex_id,
            phase: rec.phase,
            patch: rec.patch,
            format: rec.format,
            offset: rec.offset,
            extent: rec.extent,
            stats,
            skip_reason,
        });
    }
    (reports, bytes, truncated)
}
