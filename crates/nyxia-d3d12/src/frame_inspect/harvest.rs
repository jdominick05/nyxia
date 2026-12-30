//! Active frame capture state and submitted command-list replay harvesting.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use gantry_host_api::descriptor::DescriptorRange;
use gantry_host_api::resource::{Format, ResourceState};
use gantry_host_api::{HostGpu, TextureId, TextureViewId};

#[cfg(test)]
use crate::cmdlist::{ReplayLog, ReplayOp};
use crate::cmdlist::{ReplayOpRef, ReplaySlice, ReplaySnapshot};
use crate::resource::{ResourceHandle, ResourceInner};
use crate::trace::{GpuExecutionMilestonesSnapshot, opaque_texture_id};
use crate::types::D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;

use super::boundary::BoundaryState;
use super::config::{
    FrameInspectConfig, MAX_BUFFER_SAMPLES, MAX_CAPTURED_PASSES, MAX_CAPTURED_SKIP_EVENTS,
    MAX_INDIRECT_ARG_CAPTURES, MAX_RETAINED_TEXTURES,
};
use super::descriptors::{
    ComputeBindingIds, HeapLookup, is_watched_consumption, resolve_compute_bindings,
    snapshot_watched_slots,
};
use super::graph::{
    CapturedSkipEvent, DescriptorSlotSampleReport, MAX_PASS_PSO_DRAWS, MAX_SKIP_BOUND_ROOT_BUFFERS,
    MAX_SKIP_BOUND_TABLE_BUFFERS, MAX_SKIP_BOUND_UAVS, MAX_SKIP_MUTATING_ROOT_PARAMS,
    MAX_SKIP_UNCLAMPED_ROOT_PARAMS, PassPsoDrawSummary, PassRecord, ScissorSummary,
    SkipBoundRootBuffer, SkipBoundTableBuffer, SkipUnclampedRootParam, TargetRef, ViewportSummary,
};
use super::indirect::{
    IndirectArgCaptureReport, IndirectCaptureSource, LocalIndirectCapture, PendingIndirectCapture,
    is_watched_indirect,
};
use super::registry::{PsoInspectMeta, host_key, registries};
use super::state::{ACTIVE_CAPTURE, is_capturing};

/// Skip event recorded locally on a `Recording` while `is_capturing()` is true.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct LocalSkipEvent {
    pub(crate) class: &'static str,
    pub(crate) pso_ordinal: Option<u64>,
    pub(crate) reason: &'static str,
    pub(crate) pso_hash: Option<String>,
    pub(crate) rt_kind: Option<&'static str>,
    /// 0-based `BeginRenderPass` index within the command list at the time of skip, if in a pass.
    pub(crate) local_pass_index: Option<u32>,
    /// Number of replay ops already recorded on the command list when the skip occurred, i.e.
    /// the index of the next op. Orders the skip against emitted passes at harvest time.
    pub(crate) replay_op_index: u32,
    /// UAV texture views bound through descriptor tables when a draw/dispatch was skipped.
    /// Captured at record time because skip guards run before root state is flushed into replay
    /// ops. Empty when nothing is bound.
    pub(crate) bound_uav_views: Vec<TextureViewId>,
    /// Unclamped UMA root descriptor parameters on PSB-bitcast skips.
    pub(crate) unclamped_root_params: Vec<SkipUnclampedRootParam>,
    /// Bound root descriptor buffers on PSB-bitcast skips (opaque IDs only, never raw addresses).
    pub(crate) bound_root_buffers: Vec<SkipBoundRootBuffer>,
    /// Capped summary of table-bound `Descriptor::Buffer` entries on PSB-bitcast skips.
    pub(crate) bound_table_buffers: Vec<SkipBoundTableBuffer>,
    /// Sorted root descriptor parameter indices (`0..64`) that may reach a mutating PSB sink.
    pub(crate) mutating_root_params: Vec<u32>,
    /// `true` when any mutating PSB sink may derive from an unknown/truncated root or missing meta.
    pub(crate) mutating_unknown_root: bool,
    /// Direct `Dispatch` grid dimensions `[gx, gy, gz]`, or `None` for indirect/graphics skips.
    pub(crate) dispatch_grid: Option<[u32; 3]>,
}

/// Snapshot of one texture retained strongly from capture time until end-of-frame readback.
#[derive(Clone)]
pub(super) struct CapturedTexture {
    pub(super) host_key: usize,
    pub(super) inner: Arc<ResourceInner>,
    pub(super) tex_id: TextureId,
    pub(super) format: Format,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) sample_count: u32,
    pub(super) tracked_state: ResourceState,
    pub(super) is_presented: bool,
    pub(super) is_depth: bool,
}

pub(super) struct ActiveCapture {
    pub(super) start_frame: u64,
    pub(super) baseline_milestones: GpuExecutionMilestonesSnapshot,
    pub(super) next_submission_index: u32,
    pub(super) next_pass_ordinal: u32,
    pub(super) passes: Vec<PassRecord>,
    pub(super) skip_events: Vec<CapturedSkipEvent>,
    pub(super) retained_textures: HashMap<(usize, TextureId), CapturedTexture>,
    pub(super) truncated: bool,
    /// Pass-boundary pre/post sample bookkeeping (`NYXIA_FRAME_INSPECT_WATCH_TEX_IDS`).
    pub(super) boundary: BoundaryState,
    /// Active watch configuration snapshot for this capture window.
    pub(super) watch_tex_ids: Vec<u64>,
    pub(super) watch_desc_slots: Vec<(u32, u32)>,
    pub(super) watch_psos: Vec<u64>,
    /// Consumption-time watched descriptor-slot snapshots.
    pub(super) descriptor_slot_samples: Vec<DescriptorSlotSampleReport>,
    /// Unique `(address, size)` buffer views referenced by watched `"buffer"` slots (FIFO, capped
    /// at [`MAX_BUFFER_SAMPLES`]).
    pub(super) watched_buffer_views: Vec<(u64, u64)>,
    /// Total indirect draw argument captures accepted across the frame (capped at
    /// [`MAX_INDIRECT_ARG_CAPTURES`]).
    pub(super) indirect_captures_total: usize,
    /// Pending GPU-backed indirect draw captures awaiting readback at finalize.
    pub(super) pending_indirect_captures: Vec<PendingIndirectCapture>,
    /// Optional RAII guard for the per-capture RT GPU timestamp delta window (`#937`),
    /// armed by [`ActiveCapture::begin_rt_timestamps_capture`] in `MachineAction::Start`.
    pub(super) rt_timestamps_guard: Option<crate::rt_control::RtTimestampCaptureGuard>,
    /// Optional baseline guard for the per-capture BVH shadow-subrange validation delta (`#1016`).
    pub(super) bvh_validation_guard: Option<crate::rt_control::BvhValidationCaptureGuard>,
}

impl ActiveCapture {
    pub(super) fn new(
        start_frame: u64,
        baseline_milestones: GpuExecutionMilestonesSnapshot,
    ) -> Self {
        Self {
            start_frame,
            baseline_milestones,
            next_submission_index: 0,
            next_pass_ordinal: 0,
            passes: Vec::new(),
            skip_events: Vec::new(),
            retained_textures: HashMap::new(),
            truncated: false,
            boundary: BoundaryState::default(),
            watch_tex_ids: Vec::new(),
            watch_desc_slots: Vec::new(),
            watch_psos: Vec::new(),
            descriptor_slot_samples: Vec::new(),
            watched_buffer_views: Vec::new(),
            indirect_captures_total: 0,
            pending_indirect_captures: Vec::new(),
            rt_timestamps_guard: None,
            bvh_validation_guard: None,
        }
    }

    /// Arm the process-global per-capture RT GPU timestamp window (`#937`) for a live
    /// `frame_inspect` capture started at `MachineAction::Start`.
    pub(super) fn begin_rt_timestamps_capture(&mut self) {
        self.rt_timestamps_guard = Some(crate::rt_control::RtTimestampCaptureGuard::begin());
    }

    /// Arm the process-global per-capture BVH validation baseline (`#1016`) for a live
    /// `frame_inspect` capture started at `MachineAction::Start`.
    pub(super) fn begin_bvh_validation_capture(&mut self) {
        self.bvh_validation_guard = Some(crate::rt_control::BvhValidationCaptureGuard::begin());
    }

    pub(super) fn set_watches(&mut self, config: &FrameInspectConfig) {
        self.watch_tex_ids.clone_from(&config.watch_tex_ids);
        self.watch_desc_slots.clone_from(&config.watch_desc_slots);
        self.watch_psos.clone_from(&config.watch_psos);
    }

    pub(super) fn record_watched_buffer_view(&mut self, address: u64, size: u64) {
        let key = (address, size);
        if self.watched_buffer_views.contains(&key) {
            return;
        }
        if self.watched_buffer_views.len() >= MAX_BUFFER_SAMPLES {
            self.truncated = true;
            return;
        }
        self.watched_buffer_views.push(key);
    }

    pub(super) fn retain_texture_inner(
        &mut self,
        hkey: usize,
        tex_id: TextureId,
        inner: &Arc<ResourceInner>,
        is_presented: bool,
        is_depth_hint: bool,
    ) -> Option<TargetRef> {
        let ResourceHandle::Texture { format, .. } = inner.handle else {
            return None;
        };
        let width = u32::try_from(inner.desc.width).unwrap_or(u32::MAX).max(1);
        let height = inner.desc.height.max(1);
        let sample_count = inner.desc.sample_desc.count.max(1);
        let tracked_state = inner.current_texture_state();
        let is_depth = is_depth_hint
            || (inner.desc.flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) != 0
            || format.is_depth();

        let key = (hkey, tex_id);
        if let Some(existing) = self.retained_textures.get_mut(&key) {
            existing.is_presented |= is_presented;
            existing.is_depth |= is_depth;
            existing.tracked_state = tracked_state;
        } else if self.retained_textures.len() < MAX_RETAINED_TEXTURES {
            self.retained_textures.insert(
                key,
                CapturedTexture {
                    host_key: hkey,
                    inner: Arc::clone(inner),
                    tex_id,
                    format,
                    width,
                    height,
                    sample_count,
                    tracked_state,
                    is_presented,
                    is_depth,
                },
            );
        } else {
            self.truncated = true;
        }

        Some(TargetRef {
            tex_id: opaque_texture_id(tex_id),
            width,
            height,
            format,
            state: tracked_state,
            mip_level: 0,
            array_layer: 0,
        })
    }

    fn retain_texture_by_id(
        &mut self,
        host: &Arc<dyn HostGpu>,
        tex_id: TextureId,
        is_presented: bool,
        is_depth_hint: bool,
    ) -> Option<TargetRef> {
        let hkey = host_key(host);
        let key = (hkey, tex_id);
        if let Some(existing) = self.retained_textures.get_mut(&key) {
            existing.is_presented |= is_presented;
            existing.is_depth |= is_depth_hint;
            let state = existing.inner.current_texture_state();
            existing.tracked_state = state;
            return Some(TargetRef {
                tex_id: opaque_texture_id(tex_id),
                width: existing.width,
                height: existing.height,
                format: existing.format,
                state,
                mip_level: 0,
                array_layer: 0,
            });
        }
        let weak = registries()
            .textures
            .read()
            .unwrap_or_else(|p| p.into_inner())
            .get(&key)
            .cloned()?;
        let inner = weak.upgrade()?;
        self.retain_texture_inner(hkey, tex_id, &inner, is_presented, is_depth_hint)
    }

    pub(super) fn push_pass(&mut self, mut pass: PassRecord) -> Option<u32> {
        if self.passes.len() >= MAX_CAPTURED_PASSES {
            self.truncated = true;
            return None;
        }
        let ord = self.next_pass_ordinal;
        self.next_pass_ordinal = self.next_pass_ordinal.saturating_add(1);
        pass.pass_ordinal = ord;
        self.passes.push(pass);
        Some(ord)
    }

    fn push_skip_event(&mut self, ev: CapturedSkipEvent) {
        if self.skip_events.len() >= MAX_CAPTURED_SKIP_EVENTS {
            self.truncated = true;
            return;
        }
        self.skip_events.push(ev);
    }
}

fn push_unique_u64(vec: &mut Vec<u64>, val: u64) {
    if !vec.contains(&val) {
        vec.push(val);
    }
}

/// Harvest replay operations and local skip events from one submitted command list while
/// `is_capturing()` is true.
/// Harvest replay operations and local skip events from one submitted command list while
/// `is_capturing()` is true, binding the pass-boundary samples registered by `boundary_group`
/// (see [`super::BoundaryInjector::finish`]) to the passes harvested from this command list.
pub(crate) fn harvest_submitted_command_list_with_boundary(
    host: &Arc<dyn HostGpu>,
    ops: &ReplaySnapshot,
    local_skips: &[LocalSkipEvent],
    local_indirects: &[LocalIndirectCapture],
    heaps: &HeapLookup,
    boundary_group: Option<u64>,
) {
    if !is_capturing() {
        return;
    }
    let mut cap_guard = ACTIVE_CAPTURE.lock().unwrap_or_else(|p| p.into_inner());
    let Some(cap) = cap_guard.as_mut() else {
        return;
    };
    harvest_slice_into_capture(
        cap,
        host,
        ops.as_slice(),
        local_skips,
        local_indirects,
        heaps,
        boundary_group,
    );
}

/// Emit deduplicated `(reads, writes)` opaque texture IDs for one compute pass, retaining
/// written (UAV) textures so compute-only outputs can be sampled or exported. Read (SRV)
/// textures are recorded without retention to preserve the `MAX_RETAINED_TEXTURES` budget.
fn compute_pass_binding_lists(
    cap: &mut ActiveCapture,
    host: &Arc<dyn HostGpu>,
    ids: &ComputeBindingIds,
) -> (Vec<u64>, Vec<u64>) {
    let reads: Vec<u64> = ids.reads.iter().map(|&t| opaque_texture_id(t)).collect();
    let writes: Vec<u64> = ids
        .writes
        .iter()
        .map(|&t| {
            let _ = cap.retain_texture_by_id(host, t, false, false);
            opaque_texture_id(t)
        })
        .collect();
    (reads, writes)
}

/// Resolve the PSO summary tuple (all `None` for an unregistered pipeline) used to key per-pass
/// draw attribution.
fn pso_draw_key(meta: Option<PsoInspectMeta>) -> PassPsoDrawSummary {
    PassPsoDrawSummary {
        pso_ordinal: meta.and_then(|p| p.ordinal),
        pso_stage: meta.map(|p| p.stage),
        draw_count: 0,
        indirect_count: 0,
        depth_test: meta.and_then(|p| p.depth_test),
        depth_write: meta.and_then(|p| p.depth_write),
        blend0_enabled: meta.and_then(|p| p.blend0_enabled),
        write_mask0: meta.and_then(|p| p.write_mask0),
    }
}

/// Index of the `pass.pso_draws` entry for `meta`, creating it when absent. Returns `None` and
/// sets `pso_draws_truncated` once [`MAX_PASS_PSO_DRAWS`] distinct summaries exist.
fn resolve_pso_draw_entry(pass: &mut PassRecord, meta: Option<PsoInspectMeta>) -> Option<usize> {
    let key = pso_draw_key(meta);
    if let Some(idx) = pass.pso_draws.iter().position(|e| e.same_key(&key)) {
        return Some(idx);
    }
    if pass.pso_draws.len() >= MAX_PASS_PSO_DRAWS {
        pass.pso_draws_truncated = true;
        return None;
    }
    pass.pso_draws.push(key);
    Some(pass.pso_draws.len() - 1)
}

/// Tracks which `pso_draws` entry in-pass draws are attributed to.
#[derive(Clone, Copy, Debug, Default)]
struct PsoDrawCursor {
    entry: Option<usize>,
    /// `false` until the first in-pass bind or draw; the first draw then lazily resolves the PSO
    /// seeded at `BeginRenderPass`.
    resolved: bool,
}

impl PsoDrawCursor {
    fn on_bind(&mut self, pass: &mut PassRecord, meta: Option<PsoInspectMeta>) {
        self.entry = resolve_pso_draw_entry(pass, meta);
        self.resolved = true;
    }

    fn on_draw(&mut self, pass: &mut PassRecord, current: Option<PsoInspectMeta>, indirect: bool) {
        if !self.resolved {
            self.on_bind(pass, current);
        }
        if let Some(entry) = self.entry.and_then(|i| pass.pso_draws.get_mut(i)) {
            let counter = if indirect {
                &mut entry.indirect_count
            } else {
                &mut entry.draw_count
            };
            *counter = counter.saturating_add(1);
        }
    }
}

#[cfg(test)]
pub(super) fn harvest_into_capture(
    cap: &mut ActiveCapture,
    host: &Arc<dyn HostGpu>,
    ops: &[ReplayOp],
    local_skips: &[LocalSkipEvent],
    heaps: &HeapLookup,
) {
    harvest_into_capture_impl(cap, host, ops, local_skips, &[], heaps, None);
}

#[cfg(test)]
pub(super) fn harvest_into_capture_with_indirect(
    cap: &mut ActiveCapture,
    host: &Arc<dyn HostGpu>,
    ops: &[ReplayOp],
    local_skips: &[LocalSkipEvent],
    local_indirects: &[LocalIndirectCapture],
    heaps: &HeapLookup,
) {
    harvest_into_capture_impl(cap, host, ops, local_skips, local_indirects, heaps, None);
}

#[cfg(test)]
pub(super) fn harvest_into_capture_impl(
    cap: &mut ActiveCapture,
    host: &Arc<dyn HostGpu>,
    ops: &[ReplayOp],
    local_skips: &[LocalSkipEvent],
    local_indirects: &[LocalIndirectCapture],
    heaps: &HeapLookup,
    boundary_group: Option<u64>,
) {
    let log = ReplayLog::from_test_ops(ops);
    harvest_slice_into_capture(
        cap,
        host,
        log.as_slice(),
        local_skips,
        local_indirects,
        heaps,
        boundary_group,
    );
}

fn harvest_slice_into_capture<'a>(
    cap: &mut ActiveCapture,
    host: &Arc<dyn HostGpu>,
    ops: ReplaySlice<'a>,
    local_skips: &[LocalSkipEvent],
    local_indirects: &[LocalIndirectCapture],
    heaps: &HeapLookup,
    boundary_group: Option<u64>,
) {
    let submission_index = cap.next_submission_index;
    cap.next_submission_index = cap.next_submission_index.saturating_add(1);

    let views_guard = registries().views.read().unwrap_or_else(|p| p.into_inner());
    let gfx_psos_guard = registries()
        .gfx_psos
        .read()
        .unwrap_or_else(|p| p.into_inner());
    let compute_psos_guard = registries()
        .compute_psos
        .read()
        .unwrap_or_else(|p| p.into_inner());
    let compute_pso_digests_guard = registries()
        .compute_pso_digests
        .read()
        .unwrap_or_else(|p| p.into_inner());
    let hkey = host_key(host);

    let mut cur_gfx_pso: Option<PsoInspectMeta> = None;
    let mut cur_compute_pso: Option<PsoInspectMeta> = None;
    let mut cur_compute_pso_hash: Option<String> = None;
    let mut cur_viewport: Option<ViewportSummary> = None;
    let mut cur_scissor: Option<ScissorSummary> = None;
    let mut active_pass: Option<PassRecord> = None;
    let mut pso_cursor = PsoDrawCursor::default();
    let mut local_pass_to_global: Vec<Option<u32>> = Vec::new();
    let mut local_pass_to_vec_idx: Vec<Option<usize>> = Vec::new();
    let mut op_to_pass_vec_idx: HashMap<u32, Option<usize>> = HashMap::new();
    let mut cur_local_pass_idx: Option<usize> = None;
    let mut active_compute_idx: Option<usize> = None;
    // Compute descriptor-table bindings by root parameter. `SetPipelineState` does not clear root
    // bindings in D3D12, so they persist across `BindComputePipeline` and are only replaced when a
    // parameter is rebound with different ranges. Graphics tables are flushed only inside an open
    // render pass, so `SetDescriptorTable` outside a pass belongs to the compute phase.
    let mut compute_tables: BTreeMap<u32, &'a [DescriptorRange]> = BTreeMap::new();
    let mut gfx_tables: BTreeMap<u32, &'a [DescriptorRange]> = BTreeMap::new();
    let mut compute_ids: Option<ComputeBindingIds> = None;
    let mut gfx_slot_snapshotted = false;
    let mut compute_slot_snapshotted = false;
    let mut pending_gfx_slot_samples: Vec<(usize, usize)> = Vec::new();
    let mut skip_preceding: Vec<Option<u32>> = vec![None; local_skips.len()];
    let mut skip_cursor = 0usize;

    let flush_active_pass = |cap: &mut ActiveCapture,
                             active_pass: &mut Option<PassRecord>,
                             map: &mut Vec<Option<u32>>,
                             vec_map: &mut Vec<Option<usize>>,
                             cur_local_idx: &mut Option<usize>,
                             pending_slots: &mut Vec<(usize, usize)>| {
        if let Some(pass) = active_pass.take() {
            let global_ord = cap.push_pass(pass);
            let vec_idx = global_ord.map(|_| cap.passes.len() - 1);
            if let Some(li) = cur_local_idx.take() {
                if let Some(slot) = map.get_mut(li) {
                    *slot = global_ord;
                }
                if let Some(slot) = vec_map.get_mut(li) {
                    *slot = vec_idx;
                }
                pending_slots.retain(|&(sample_li, sample_idx)| {
                    if sample_li == li {
                        if let Some(sample) = cap.descriptor_slot_samples.get_mut(sample_idx) {
                            sample.pass_ordinal = global_ord;
                        }
                        false
                    } else {
                        true
                    }
                });
            }
        }
    };

    for (op_idx, op) in ops.iter().enumerate() {
        while skip_cursor < local_skips.len()
            && (local_skips[skip_cursor].replay_op_index as usize) <= op_idx
        {
            skip_preceding[skip_cursor] = cap.passes.last().map(|p| p.pass_ordinal);
            skip_cursor += 1;
        }
        match op {
            ReplayOpRef::SetDescriptorTable { parameter, ranges } => {
                if active_pass.is_none() {
                    let changed = compute_tables
                        .get(&parameter)
                        .is_none_or(|old| *old != ranges);
                    if changed {
                        compute_tables.insert(parameter, ranges);
                        compute_ids = None;
                        active_compute_idx = None;
                        compute_slot_snapshotted = false;
                    }
                } else {
                    let changed = gfx_tables.get(&parameter).is_none_or(|old| *old != ranges);
                    if changed {
                        gfx_tables.insert(parameter, ranges);
                        gfx_slot_snapshotted = false;
                    }
                }
            }
            ReplayOpRef::BindGraphicsPipeline(id) => {
                cur_gfx_pso = gfx_psos_guard.get(&(hkey, id)).copied();
                gfx_slot_snapshotted = false;
                if let Some(pass) = active_pass.as_mut() {
                    pso_cursor.on_bind(pass, cur_gfx_pso);
                    if let Some(pso) = cur_gfx_pso {
                        pass.pso_ordinal = pso.ordinal;
                        pass.pso_stage = Some(pso.stage);
                        pass.depth_test = pso.depth_test;
                        pass.depth_write = pso.depth_write;
                        pass.blend0_enabled = pso.blend0_enabled;
                        pass.write_mask0 = pso.write_mask0;
                    }
                }
            }
            ReplayOpRef::BindComputePipeline(id) => {
                cur_compute_pso = compute_psos_guard.get(&(hkey, id)).copied();
                cur_compute_pso_hash = compute_pso_digests_guard
                    .get(&(hkey, id))
                    .copied()
                    .map(crate::rt_control::format_pso_hash_prefix);
                active_compute_idx = None;
                compute_slot_snapshotted = false;
            }
            ReplayOpRef::SetViewports(vps) => {
                cur_viewport = vps.first().map(|v| ViewportSummary {
                    x: v.x,
                    y: v.y,
                    width: v.width,
                    height: v.height,
                    min_depth: v.min_depth,
                    max_depth: v.max_depth,
                });
                if let Some(pass) = active_pass.as_mut() {
                    pass.viewport = cur_viewport;
                }
            }
            ReplayOpRef::SetScissors(scs) => {
                cur_scissor = scs.first().map(|s| ScissorSummary {
                    x: s.x,
                    y: s.y,
                    width: s.width,
                    height: s.height,
                });
                if let Some(pass) = active_pass.as_mut() {
                    pass.scissor = cur_scissor;
                }
            }
            ReplayOpRef::BeginRenderPass { colors, depth, .. } => {
                flush_active_pass(
                    cap,
                    &mut active_pass,
                    &mut local_pass_to_global,
                    &mut local_pass_to_vec_idx,
                    &mut cur_local_pass_idx,
                    &mut pending_gfx_slot_samples,
                );
                active_compute_idx = None;
                gfx_slot_snapshotted = false;
                let mut rtvs = Vec::with_capacity(colors.len());
                let mut writes = Vec::with_capacity(colors.len() + usize::from(depth.is_some()));
                for c in colors {
                    if let Some(vm) = views_guard.get(&(hkey, c.view)) {
                        if let Some(mut tref) =
                            cap.retain_texture_by_id(host, vm.tex_id, false, vm.is_depth)
                        {
                            tref.mip_level = vm.base_mip;
                            tref.array_layer = vm.base_layer;
                            push_unique_u64(&mut writes, tref.tex_id);
                            rtvs.push(tref);
                        } else {
                            let oid = opaque_texture_id(vm.tex_id);
                            push_unique_u64(&mut writes, oid);
                            rtvs.push(TargetRef {
                                tex_id: oid,
                                width: vm.width,
                                height: vm.height,
                                format: vm.format,
                                state: ResourceState::RenderTarget,
                                mip_level: vm.base_mip,
                                array_layer: vm.base_layer,
                            });
                        }
                    }
                }
                let dsv = depth.and_then(|d| {
                    let vm = views_guard.get(&(hkey, d.view))?;
                    if let Some(mut tref) = cap.retain_texture_by_id(host, vm.tex_id, false, true) {
                        tref.mip_level = vm.base_mip;
                        tref.array_layer = vm.base_layer;
                        push_unique_u64(&mut writes, tref.tex_id);
                        Some(tref)
                    } else {
                        let oid = opaque_texture_id(vm.tex_id);
                        push_unique_u64(&mut writes, oid);
                        Some(TargetRef {
                            tex_id: oid,
                            width: vm.width,
                            height: vm.height,
                            format: vm.format,
                            state: ResourceState::DepthStencilWrite,
                            mip_level: vm.base_mip,
                            array_layer: vm.base_layer,
                        })
                    }
                });
                let li = local_pass_to_global.len();
                local_pass_to_global.push(None);
                local_pass_to_vec_idx.push(None);
                cur_local_pass_idx = Some(li);
                pso_cursor = PsoDrawCursor::default();
                active_pass = Some(PassRecord {
                    pass_ordinal: 0,
                    kind: "graphics_pass",
                    submission_index,
                    rtvs,
                    dsv,
                    writes,
                    reads: Vec::new(),
                    viewport: cur_viewport,
                    scissor: cur_scissor,
                    depth_test: cur_gfx_pso.and_then(|p| p.depth_test),
                    depth_write: cur_gfx_pso.and_then(|p| p.depth_write),
                    blend0_enabled: cur_gfx_pso.and_then(|p| p.blend0_enabled),
                    write_mask0: cur_gfx_pso.and_then(|p| p.write_mask0),
                    pso_ordinal: cur_gfx_pso.and_then(|p| p.ordinal),
                    pso_hash: None,
                    pso_stage: cur_gfx_pso.map(|p| p.stage),
                    draw_count: 0,
                    indirect_count: 0,
                    dispatch_count: 0,
                    pso_draws: Vec::new(),
                    pso_draws_truncated: false,
                    indirect_args: Vec::new(),
                });
            }
            ReplayOpRef::EndRenderPass => {
                flush_active_pass(
                    cap,
                    &mut active_pass,
                    &mut local_pass_to_global,
                    &mut local_pass_to_vec_idx,
                    &mut cur_local_pass_idx,
                    &mut pending_gfx_slot_samples,
                );
            }
            ReplayOpRef::Draw(_) | ReplayOpRef::DrawIndexed(_) | ReplayOpRef::DrawMeshTasks(_) => {
                if let Some(pass) = active_pass.as_mut() {
                    pass.draw_count = pass.draw_count.saturating_add(1);
                    pso_cursor.on_draw(pass, cur_gfx_pso, false);
                    let pso_ord = cur_gfx_pso.and_then(|p| p.ordinal);
                    if !gfx_slot_snapshotted {
                        gfx_slot_snapshotted = true;
                        if is_watched_consumption(cap, &pass.writes, pso_ord) {
                            let pending =
                                cur_local_pass_idx.map(|li| (li, &mut pending_gfx_slot_samples));
                            snapshot_watched_slots(
                                cap,
                                hkey,
                                &views_guard,
                                heaps,
                                &gfx_tables,
                                None,
                                submission_index,
                                pso_ord,
                                pending,
                            );
                        }
                    }
                }
            }
            ReplayOpRef::DrawIndirect(_)
            | ReplayOpRef::DrawIndexedIndirect(_)
            | ReplayOpRef::DrawMeshTasksIndirect(_) => {
                if let Some(pass) = active_pass.as_mut() {
                    pass.indirect_count = pass.indirect_count.saturating_add(1);
                    pso_cursor.on_draw(pass, cur_gfx_pso, true);
                    let pso_ord = cur_gfx_pso.and_then(|p| p.ordinal);
                    if !gfx_slot_snapshotted {
                        gfx_slot_snapshotted = true;
                        if is_watched_consumption(cap, &pass.writes, pso_ord) {
                            let pending =
                                cur_local_pass_idx.map(|li| (li, &mut pending_gfx_slot_samples));
                            snapshot_watched_slots(
                                cap,
                                hkey,
                                &views_guard,
                                heaps,
                                &gfx_tables,
                                None,
                                submission_index,
                                pso_ord,
                                pending,
                            );
                        }
                    }
                }
            }
            ReplayOpRef::Dispatch(_) => {
                flush_active_pass(
                    cap,
                    &mut active_pass,
                    &mut local_pass_to_global,
                    &mut local_pass_to_vec_idx,
                    &mut cur_local_pass_idx,
                    &mut pending_gfx_slot_samples,
                );
                let pso_ord = cur_compute_pso.and_then(|p| p.ordinal);
                if let Some(idx) = active_compute_idx
                    && let Some(pass) = cap.passes.get_mut(idx)
                {
                    if let Ok(op_u32) = u32::try_from(op_idx) {
                        op_to_pass_vec_idx.insert(op_u32, Some(idx));
                    }
                    pass.dispatch_count = pass.dispatch_count.saturating_add(1);
                    let pass_ord = pass.pass_ordinal;
                    let writes_copy = if !compute_slot_snapshotted {
                        Some(pass.writes.clone())
                    } else {
                        None
                    };
                    if let Some(writes_copy) = writes_copy {
                        compute_slot_snapshotted = true;
                        if is_watched_consumption(cap, &writes_copy, pso_ord) {
                            snapshot_watched_slots(
                                cap,
                                hkey,
                                &views_guard,
                                heaps,
                                &compute_tables,
                                Some(pass_ord),
                                submission_index,
                                pso_ord,
                                None,
                            );
                        }
                    }
                } else {
                    let (reads, writes) = compute_pass_binding_lists(
                        cap,
                        host,
                        compute_ids.get_or_insert_with(|| {
                            resolve_compute_bindings(hkey, &views_guard, heaps, &compute_tables)
                        }),
                    );
                    let watched =
                        !compute_slot_snapshotted && is_watched_consumption(cap, &writes, pso_ord);
                    let ord = cap.push_pass(PassRecord {
                        pass_ordinal: 0,
                        kind: "compute",
                        submission_index,
                        rtvs: Vec::new(),
                        dsv: None,
                        writes,
                        reads,
                        viewport: None,
                        scissor: None,
                        depth_test: None,
                        depth_write: None,
                        blend0_enabled: None,
                        write_mask0: None,
                        pso_ordinal: pso_ord,
                        pso_hash: cur_compute_pso_hash.clone(),
                        pso_stage: cur_compute_pso.map(|p| p.stage).or(Some("compute")),
                        draw_count: 0,
                        indirect_count: 0,
                        dispatch_count: 1,
                        pso_draws: Vec::new(),
                        pso_draws_truncated: false,
                        indirect_args: Vec::new(),
                    });
                    if !compute_slot_snapshotted {
                        compute_slot_snapshotted = true;
                        if watched {
                            snapshot_watched_slots(
                                cap,
                                hkey,
                                &views_guard,
                                heaps,
                                &compute_tables,
                                ord,
                                submission_index,
                                pso_ord,
                                None,
                            );
                        }
                    }
                    let vec_idx = ord.map(|_| cap.passes.len() - 1);
                    if let Ok(op_u32) = u32::try_from(op_idx) {
                        op_to_pass_vec_idx.insert(op_u32, vec_idx);
                    }
                    active_compute_idx = vec_idx;
                }
            }
            ReplayOpRef::DispatchIndirect(_) | ReplayOpRef::DispatchIndirectEx(_) => {
                flush_active_pass(
                    cap,
                    &mut active_pass,
                    &mut local_pass_to_global,
                    &mut local_pass_to_vec_idx,
                    &mut cur_local_pass_idx,
                    &mut pending_gfx_slot_samples,
                );
                let pso_ord = cur_compute_pso.and_then(|p| p.ordinal);
                let (reads, writes) = compute_pass_binding_lists(
                    cap,
                    host,
                    compute_ids.get_or_insert_with(|| {
                        resolve_compute_bindings(hkey, &views_guard, heaps, &compute_tables)
                    }),
                );
                let watched =
                    !compute_slot_snapshotted && is_watched_consumption(cap, &writes, pso_ord);
                let ord = cap.push_pass(PassRecord {
                    pass_ordinal: 0,
                    kind: "compute",
                    submission_index,
                    rtvs: Vec::new(),
                    dsv: None,
                    writes,
                    reads,
                    viewport: None,
                    scissor: None,
                    depth_test: None,
                    depth_write: None,
                    blend0_enabled: None,
                    write_mask0: None,
                    pso_ordinal: pso_ord,
                    pso_hash: cur_compute_pso_hash.clone(),
                    pso_stage: cur_compute_pso.map(|p| p.stage).or(Some("compute")),
                    draw_count: 0,
                    indirect_count: 1,
                    dispatch_count: 0,
                    pso_draws: Vec::new(),
                    pso_draws_truncated: false,
                    indirect_args: Vec::new(),
                });
                let vec_idx = ord.map(|_| cap.passes.len() - 1);
                if let Ok(op_u32) = u32::try_from(op_idx) {
                    op_to_pass_vec_idx.insert(op_u32, vec_idx);
                }
                if !compute_slot_snapshotted {
                    compute_slot_snapshotted = true;
                    if watched {
                        snapshot_watched_slots(
                            cap,
                            hkey,
                            &views_guard,
                            heaps,
                            &compute_tables,
                            ord,
                            submission_index,
                            pso_ord,
                            None,
                        );
                    }
                }
                active_compute_idx = None;
            }
            ReplayOpRef::ClearColorTexture { texture, .. } => {
                flush_active_pass(
                    cap,
                    &mut active_pass,
                    &mut local_pass_to_global,
                    &mut local_pass_to_vec_idx,
                    &mut cur_local_pass_idx,
                    &mut pending_gfx_slot_samples,
                );
                active_compute_idx = None;
                let mut writes = Vec::new();
                if let Some(tref) = cap.retain_texture_by_id(host, texture, false, false) {
                    writes.push(tref.tex_id);
                } else {
                    writes.push(opaque_texture_id(texture));
                }
                let _ = cap.push_pass(PassRecord {
                    pass_ordinal: 0,
                    kind: "clear",
                    submission_index,
                    rtvs: Vec::new(),
                    dsv: None,
                    writes,
                    reads: Vec::new(),
                    viewport: None,
                    scissor: None,
                    depth_test: None,
                    depth_write: None,
                    blend0_enabled: None,
                    write_mask0: None,
                    pso_ordinal: None,
                    pso_hash: None,
                    pso_stage: None,
                    draw_count: 0,
                    indirect_count: 0,
                    dispatch_count: 0,
                    pso_draws: Vec::new(),
                    pso_draws_truncated: false,
                    indirect_args: Vec::new(),
                });
            }
            ReplayOpRef::ClearRenderTarget { view, .. } => {
                active_compute_idx = None;
                if let Some(vm) = views_guard.get(&(hkey, view)) {
                    let tref = cap.retain_texture_by_id(host, vm.tex_id, false, false);
                    let oid = tref
                        .as_ref()
                        .map_or_else(|| opaque_texture_id(vm.tex_id), |t| t.tex_id);
                    if let Some(pass) = active_pass.as_mut() {
                        push_unique_u64(&mut pass.writes, oid);
                    } else {
                        let _ = cap.push_pass(PassRecord {
                            pass_ordinal: 0,
                            kind: "clear",
                            submission_index,
                            rtvs: tref.into_iter().collect(),
                            dsv: None,
                            writes: vec![oid],
                            reads: Vec::new(),
                            viewport: None,
                            scissor: None,
                            depth_test: None,
                            depth_write: None,
                            blend0_enabled: None,
                            write_mask0: None,
                            pso_ordinal: None,
                            pso_hash: None,
                            pso_stage: None,
                            draw_count: 0,
                            indirect_count: 0,
                            dispatch_count: 0,
                            pso_draws: Vec::new(),
                            pso_draws_truncated: false,
                            indirect_args: Vec::new(),
                        });
                    }
                }
            }
            ReplayOpRef::ClearDepthStencil { view, .. }
            | ReplayOpRef::ClearDepthStencilPlanes { view, .. } => {
                active_compute_idx = None;
                if let Some(vm) = views_guard.get(&(hkey, view)) {
                    let tref = cap.retain_texture_by_id(host, vm.tex_id, false, true);
                    let oid = tref
                        .as_ref()
                        .map_or_else(|| opaque_texture_id(vm.tex_id), |t| t.tex_id);
                    if let Some(pass) = active_pass.as_mut() {
                        push_unique_u64(&mut pass.writes, oid);
                    } else {
                        let _ = cap.push_pass(PassRecord {
                            pass_ordinal: 0,
                            kind: "clear",
                            submission_index,
                            rtvs: Vec::new(),
                            dsv: tref,
                            writes: vec![oid],
                            reads: Vec::new(),
                            viewport: None,
                            scissor: None,
                            depth_test: None,
                            depth_write: None,
                            blend0_enabled: None,
                            write_mask0: None,
                            pso_ordinal: None,
                            pso_hash: None,
                            pso_stage: None,
                            draw_count: 0,
                            indirect_count: 0,
                            dispatch_count: 0,
                            pso_draws: Vec::new(),
                            pso_draws_truncated: false,
                            indirect_args: Vec::new(),
                        });
                    }
                }
            }
            ReplayOpRef::CopyTexture(copy) => {
                flush_active_pass(
                    cap,
                    &mut active_pass,
                    &mut local_pass_to_global,
                    &mut local_pass_to_vec_idx,
                    &mut cur_local_pass_idx,
                    &mut pending_gfx_slot_samples,
                );
                active_compute_idx = None;
                let src_oid = cap
                    .retain_texture_by_id(host, copy.src.texture, false, false)
                    .map_or_else(|| opaque_texture_id(copy.src.texture), |t| t.tex_id);
                let dst_oid = cap
                    .retain_texture_by_id(host, copy.dst.texture, false, false)
                    .map_or_else(|| opaque_texture_id(copy.dst.texture), |t| t.tex_id);
                let _ = cap.push_pass(PassRecord {
                    pass_ordinal: 0,
                    kind: "copy",
                    submission_index,
                    rtvs: Vec::new(),
                    dsv: None,
                    writes: vec![dst_oid],
                    reads: vec![src_oid],
                    viewport: None,
                    scissor: None,
                    depth_test: None,
                    depth_write: None,
                    blend0_enabled: None,
                    write_mask0: None,
                    pso_ordinal: None,
                    pso_hash: None,
                    pso_stage: None,
                    draw_count: 0,
                    indirect_count: 0,
                    dispatch_count: 0,
                    pso_draws: Vec::new(),
                    pso_draws_truncated: false,
                    indirect_args: Vec::new(),
                });
            }
            ReplayOpRef::ResolveTexture(resolve) => {
                flush_active_pass(
                    cap,
                    &mut active_pass,
                    &mut local_pass_to_global,
                    &mut local_pass_to_vec_idx,
                    &mut cur_local_pass_idx,
                    &mut pending_gfx_slot_samples,
                );
                active_compute_idx = None;
                let src_oid = cap
                    .retain_texture_by_id(host, resolve.src.texture, false, false)
                    .map_or_else(|| opaque_texture_id(resolve.src.texture), |t| t.tex_id);
                let dst_oid = cap
                    .retain_texture_by_id(host, resolve.dst.texture, false, false)
                    .map_or_else(|| opaque_texture_id(resolve.dst.texture), |t| t.tex_id);
                let _ = cap.push_pass(PassRecord {
                    pass_ordinal: 0,
                    kind: "copy",
                    submission_index,
                    rtvs: Vec::new(),
                    dsv: None,
                    writes: vec![dst_oid],
                    reads: vec![src_oid],
                    viewport: None,
                    scissor: None,
                    depth_test: None,
                    depth_write: None,
                    blend0_enabled: None,
                    write_mask0: None,
                    pso_ordinal: None,
                    pso_hash: None,
                    pso_stage: None,
                    draw_count: 0,
                    indirect_count: 0,
                    dispatch_count: 0,
                    pso_draws: Vec::new(),
                    pso_draws_truncated: false,
                    indirect_args: Vec::new(),
                });
            }
            ReplayOpRef::CopyBufferToTexture(copy) => {
                flush_active_pass(
                    cap,
                    &mut active_pass,
                    &mut local_pass_to_global,
                    &mut local_pass_to_vec_idx,
                    &mut cur_local_pass_idx,
                    &mut pending_gfx_slot_samples,
                );
                active_compute_idx = None;
                let dst_oid = cap
                    .retain_texture_by_id(host, copy.texture.texture, false, false)
                    .map_or_else(|| opaque_texture_id(copy.texture.texture), |t| t.tex_id);
                let _ = cap.push_pass(PassRecord {
                    pass_ordinal: 0,
                    kind: "copy",
                    submission_index,
                    rtvs: Vec::new(),
                    dsv: None,
                    writes: vec![dst_oid],
                    reads: Vec::new(),
                    viewport: None,
                    scissor: None,
                    depth_test: None,
                    depth_write: None,
                    blend0_enabled: None,
                    write_mask0: None,
                    pso_ordinal: None,
                    pso_hash: None,
                    pso_stage: None,
                    draw_count: 0,
                    indirect_count: 0,
                    dispatch_count: 0,
                    pso_draws: Vec::new(),
                    pso_draws_truncated: false,
                    indirect_args: Vec::new(),
                });
            }
            ReplayOpRef::CopyTextureToBuffer(copy) => {
                flush_active_pass(
                    cap,
                    &mut active_pass,
                    &mut local_pass_to_global,
                    &mut local_pass_to_vec_idx,
                    &mut cur_local_pass_idx,
                    &mut pending_gfx_slot_samples,
                );
                active_compute_idx = None;
                let src_oid = cap
                    .retain_texture_by_id(host, copy.texture.texture, false, false)
                    .map_or_else(|| opaque_texture_id(copy.texture.texture), |t| t.tex_id);
                let _ = cap.push_pass(PassRecord {
                    pass_ordinal: 0,
                    kind: "copy",
                    submission_index,
                    rtvs: Vec::new(),
                    dsv: None,
                    writes: Vec::new(),
                    reads: vec![src_oid],
                    viewport: None,
                    scissor: None,
                    depth_test: None,
                    depth_write: None,
                    blend0_enabled: None,
                    write_mask0: None,
                    pso_ordinal: None,
                    pso_hash: None,
                    pso_stage: None,
                    draw_count: 0,
                    indirect_count: 0,
                    dispatch_count: 0,
                    pso_draws: Vec::new(),
                    pso_draws_truncated: false,
                    indirect_args: Vec::new(),
                });
            }
            _ => {}
        }
    }
    while skip_cursor < local_skips.len() {
        skip_preceding[skip_cursor] = cap.passes.last().map(|p| p.pass_ordinal);
        skip_cursor += 1;
    }
    flush_active_pass(
        cap,
        &mut active_pass,
        &mut local_pass_to_global,
        &mut local_pass_to_vec_idx,
        &mut cur_local_pass_idx,
        &mut pending_gfx_slot_samples,
    );

    if let Some(group) = boundary_group {
        let compute_op_to_global: HashMap<u32, Option<u32>> = op_to_pass_vec_idx
            .iter()
            .map(|(&op_idx, &vec_idx)| {
                let ord = vec_idx.and_then(|vi| cap.passes.get(vi).map(|p| p.pass_ordinal));
                (op_idx, ord)
            })
            .collect();
        cap.bind_boundary_group(
            group,
            submission_index,
            &local_pass_to_global,
            &compute_op_to_global,
        );
    }

    for capture in local_indirects {
        let Some(pass_idx) = capture
            .local_pass_index
            .and_then(|li| local_pass_to_vec_idx.get(li as usize).copied().flatten())
            .or_else(|| {
                capture
                    .replay_op_index
                    .and_then(|op_idx| op_to_pass_vec_idx.get(&op_idx).copied().flatten())
            })
        else {
            continue;
        };
        let Some(pass) = cap.passes.get(pass_idx) else {
            continue;
        };
        let effective_pso = capture.pso_ordinal.or(pass.pso_ordinal);
        if !is_watched_indirect(cap, &pass.writes, effective_pso) {
            continue;
        }
        if cap.indirect_captures_total >= MAX_INDIRECT_ARG_CAPTURES {
            cap.truncated = true;
            continue;
        }
        cap.indirect_captures_total += 1;
        match &capture.source {
            IndirectCaptureSource::CpuSnapshot {
                arg_address,
                arg_host_offset,
                tuples,
                truncated,
                truncation_reason,
            } => {
                if *truncated {
                    cap.truncated = true;
                }
                cap.passes[pass_idx]
                    .indirect_args
                    .push(IndirectArgCaptureReport {
                        kind: capture.kind.as_str(),
                        pso_ordinal: effective_pso,
                        address: *arg_address,
                        offset: *arg_host_offset,
                        stride: capture.stride,
                        max_command_count: capture.max_command_count,
                        count_address: None,
                        count_word: None,
                        source: "cpu_expanded",
                        tuples: tuples.clone(),
                        truncated: *truncated,
                        truncation_reason: *truncation_reason,
                        skip_reason: None,
                    });
            }
            IndirectCaptureSource::GpuBuffer {
                arg_resource,
                arg_buf_id,
                arg_host_offset,
                arg_address,
                count_resource,
                count_buf_id,
                count_host_offset,
                count_address,
            } => {
                let entry_idx = cap.passes[pass_idx].indirect_args.len();
                cap.passes[pass_idx]
                    .indirect_args
                    .push(IndirectArgCaptureReport {
                        kind: capture.kind.as_str(),
                        pso_ordinal: effective_pso,
                        address: *arg_address,
                        offset: *arg_host_offset,
                        stride: capture.stride,
                        max_command_count: capture.max_command_count,
                        count_address: *count_address,
                        count_word: None,
                        source: "gpu_readback",
                        tuples: Vec::new(),
                        truncated: false,
                        truncation_reason: None,
                        skip_reason: None,
                    });
                cap.pending_indirect_captures.push(PendingIndirectCapture {
                    pass_idx,
                    entry_idx,
                    host_key: hkey,
                    kind: capture.kind,
                    stride: capture.stride,
                    max_command_count: capture.max_command_count,
                    arg_resource: Arc::clone(arg_resource),
                    arg_buf_id: *arg_buf_id,
                    arg_host_offset: *arg_host_offset,
                    count_resource: count_resource.clone(),
                    count_buf_id: *count_buf_id,
                    count_host_offset: *count_host_offset,
                });
            }
        }
    }

    for (skip, preceding_pass_ordinal) in local_skips.iter().zip(skip_preceding) {
        let enclosing_pass_ordinal = skip
            .local_pass_index
            .and_then(|li| local_pass_to_global.get(li as usize).copied().flatten());
        let mut bound_uavs: Vec<u64> = Vec::new();
        for view in &skip.bound_uav_views {
            if bound_uavs.len() >= MAX_SKIP_BOUND_UAVS {
                break;
            }
            if let Some(vm) = views_guard.get(&(hkey, *view)) {
                push_unique_u64(&mut bound_uavs, opaque_texture_id(vm.tex_id));
            }
        }
        let mut unclamped_root_params = skip.unclamped_root_params.clone();
        unclamped_root_params.truncate(MAX_SKIP_UNCLAMPED_ROOT_PARAMS);
        let mut bound_root_buffers = skip.bound_root_buffers.clone();
        bound_root_buffers.truncate(MAX_SKIP_BOUND_ROOT_BUFFERS);
        let mut bound_table_buffers = skip.bound_table_buffers.clone();
        bound_table_buffers.truncate(MAX_SKIP_BOUND_TABLE_BUFFERS);
        let mut mutating_root_params = skip.mutating_root_params.clone();
        let mut mutating_unknown_root = skip.mutating_unknown_root;
        if mutating_root_params.len() > MAX_SKIP_MUTATING_ROOT_PARAMS {
            mutating_root_params.truncate(MAX_SKIP_MUTATING_ROOT_PARAMS);
            mutating_unknown_root = true;
        }
        cap.push_skip_event(CapturedSkipEvent {
            class: skip.class,
            pso_ordinal: skip.pso_ordinal,
            reason: skip.reason,
            pso_hash: skip.pso_hash.clone(),
            rt_kind: skip.rt_kind,
            enclosing_pass_ordinal,
            submission_index,
            preceding_pass_ordinal,
            bound_uavs,
            unclamped_root_params,
            bound_root_buffers,
            bound_table_buffers,
            mutating_root_params,
            mutating_unknown_root,
            dispatch_grid: skip.dispatch_grid,
        });
    }
}
