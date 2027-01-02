//! Recording state retention, epoch tracking, deferred PSO binding, and segment/pass lifecycle.

use crate::host_handle::{OwnedComputePipeline, OwnedDescriptorHeap, OwnedRootSignature};
use crate::pipeline::{GraphicsPipelineTemplate, UnavailablePsoInfo};
use crate::trace::PsoTraceStage;
use gantry_host_api::command::{
    Barrier, ColorAttachment, CommandListKind, DepthAttachment, LoadOp, Rect, RenderPassDesc,
    ScissorRect, StoreOp, Viewport,
};
use gantry_host_api::resource::ResourceState;
use gantry_host_api::{BufferId, CommandListId, DescriptorHeapId, GpuError, GpuResult, HostGpu};
use std::sync::Arc;

use super::psb_admission::{diag_xbox_psb_bitcast_skip_reason, xbox_psb_bitcast_skip_reason};
use super::{
    BoundGraphicsPso, BoundTable, COMPUTE_SEGMENT_MAX_DISPATCHES, HostActivePhase, Recording,
    ReplayOpRef, Segment,
};

#[inline]
const fn segment_satisfies(seg_kind: CommandListKind, wanted: CommandListKind) -> bool {
    match (seg_kind, wanted) {
        (
            CommandListKind::Direct,
            CommandListKind::Graphics | CommandListKind::Compute | CommandListKind::Direct,
        )
        | (CommandListKind::Graphics, CommandListKind::Graphics)
        | (CommandListKind::Compute, CommandListKind::Compute)
        | (CommandListKind::Copy, CommandListKind::Copy) => true,
        _ => false,
    }
}

/// Derive a non-empty [`Rect`] render area for an attachment-less render pass from
/// `scissors[0]` when present, else `viewports[0]`.
///
/// Negative `x`/`y` origins are clamped to `0` while shrinking the corresponding extent; the
/// resulting width and height must be finite, strictly positive, and representable as `u32`
/// without `x + width` or `y + height` overflowing `u32::MAX`.
pub(in crate::cmdlist) fn derive_attachmentless_render_area(
    scissors: &[ScissorRect],
    viewports: &[Viewport],
) -> Option<Rect> {
    if let Some(sc) = scissors.first() {
        let x0 = i64::from(sc.x);
        let y0 = i64::from(sc.y);
        let x1 = x0.checked_add(i64::from(sc.width))?;
        let y1 = y0.checked_add(i64::from(sc.height))?;
        let cx0 = x0.max(0);
        let cy0 = y0.max(0);
        if x1 <= cx0 || y1 <= cy0 {
            return None;
        }
        let x = u32::try_from(cx0).ok()?;
        let y = u32::try_from(cy0).ok()?;
        let width = u32::try_from(x1 - cx0).ok()?;
        let height = u32::try_from(y1 - cy0).ok()?;
        if width == 0 || height == 0 {
            return None;
        }
        x.checked_add(width)?;
        y.checked_add(height)?;
        return Some(Rect::new(x, y, width, height));
    }

    let vp = viewports.first()?;
    if !vp.x.is_finite()
        || !vp.y.is_finite()
        || !vp.width.is_finite()
        || !vp.height.is_finite()
        || vp.width <= 0.0
        || vp.height <= 0.0
    {
        return None;
    }
    let x0 = f64::from(vp.x);
    let y0 = f64::from(vp.y);
    let x1 = x0 + f64::from(vp.width);
    let y1 = y0 + f64::from(vp.height);
    if !x1.is_finite() || !y1.is_finite() {
        return None;
    }
    let cx0 = x0.max(0.0);
    let cy0 = y0.max(0.0);
    if x1 <= cx0 || y1 <= cy0 {
        return None;
    }
    let x_f = cx0.floor();
    let y_f = cy0.floor();
    let end_x_f = x1.ceil();
    let end_y_f = y1.ceil();
    if x_f < 0.0 || y_f < 0.0 || end_x_f > f64::from(u32::MAX) || end_y_f > f64::from(u32::MAX) {
        return None;
    }
    let x = x_f as u32;
    let y = y_f as u32;
    let end_x = end_x_f as u32;
    let end_y = end_y_f as u32;
    let width = end_x.checked_sub(x)?;
    let height = end_y.checked_sub(y)?;
    if width == 0 || height == 0 {
        return None;
    }
    Some(Rect::new(x, y, width, height))
}

impl Recording {
    /// Evaluate the shared Xbox PSB-bitcast gate for the active compute PSO and root bindings.
    #[inline]
    pub(in crate::cmdlist) fn xbox_compute_psb_bitcast_skip_reason(&self) -> Option<&'static str> {
        xbox_psb_bitcast_skip_reason(
            self.is_xbox,
            self.compute_pso_uses_unguarded_psb_bitcast,
            self.compute_pso_uses_guarded_mutating_psb_bitcast,
            &self.compute_root,
        )
    }

    /// Evaluate the shared Xbox PSB-bitcast gate for the active graphics/mesh PSO and root bindings.
    #[inline]
    pub(in crate::cmdlist) fn xbox_graphics_psb_bitcast_skip_reason(&self) -> Option<&'static str> {
        xbox_psb_bitcast_skip_reason(
            self.is_xbox,
            self.graphics_pso_uses_unguarded_psb_bitcast,
            self.graphics_pso_uses_guarded_mutating_psb_bitcast,
            &self.graphics_root,
        )
    }

    /// Evaluate the compute PSB-bitcast gate honoring `mode`. When `mode == Off`, delegates
    /// identically to [`Self::xbox_compute_psb_bitcast_skip_reason`] with zero extra work or
    /// diagnostic counter updates.
    #[inline]
    pub(in crate::cmdlist) fn eval_compute_psb_bitcast_skip_reason(
        &mut self,
        mode: crate::rt_control::DiagPsbUmaMode,
    ) -> Option<&'static str> {
        if mode == crate::rt_control::DiagPsbUmaMode::Off {
            return self.xbox_compute_psb_bitcast_skip_reason();
        }
        let (skip, admitted_via_diag) = diag_xbox_psb_bitcast_skip_reason(
            mode,
            self.is_xbox,
            self.compute_pso_uses_unguarded_psb_bitcast,
            self.compute_pso_uses_guarded_mutating_psb_bitcast,
            self.compute_pso_mutating_root_param_mask,
            self.compute_pso_mutating_unknown_root,
            self.compute_pso_mutating_va_translated,
            &self.compute_root,
        );
        if admitted_via_diag {
            self.diag_psb_uma_admitted_in_list = true;
            crate::trace::record_diag_psb_uma_admitted();
        } else if skip == Some("guarded_mutating_psb_unclamped_uma") {
            crate::trace::record_diag_psb_uma_rejected_unknown();
        }
        skip
    }

    /// Evaluate the graphics/mesh PSB-bitcast gate honoring `mode`. When `mode == Off`, delegates
    /// identically to [`Self::xbox_graphics_psb_bitcast_skip_reason`] with zero extra work or
    /// diagnostic counter updates.
    #[inline]
    pub(in crate::cmdlist) fn eval_graphics_psb_bitcast_skip_reason(
        &mut self,
        mode: crate::rt_control::DiagPsbUmaMode,
    ) -> Option<&'static str> {
        if mode == crate::rt_control::DiagPsbUmaMode::Off {
            return self.xbox_graphics_psb_bitcast_skip_reason();
        }
        let (skip, admitted_via_diag) = diag_xbox_psb_bitcast_skip_reason(
            mode,
            self.is_xbox,
            self.graphics_pso_uses_unguarded_psb_bitcast,
            self.graphics_pso_uses_guarded_mutating_psb_bitcast,
            self.graphics_pso_mutating_root_param_mask,
            self.graphics_pso_mutating_unknown_root,
            self.graphics_pso_mutating_va_translated,
            &self.graphics_root,
        );
        if admitted_via_diag {
            self.diag_psb_uma_admitted_in_list = true;
            crate::trace::record_diag_psb_uma_admitted();
        } else if skip == Some("guarded_mutating_psb_unclamped_uma") {
            crate::trace::record_diag_psb_uma_rejected_unknown();
        }
        skip
    }
    pub(in crate::cmdlist) fn descriptor_heap_ids(&self) -> Vec<DescriptorHeapId> {
        self.descriptor_heaps.iter().map(|h| h.id()).collect()
    }

    pub(in crate::cmdlist) fn retain_compute_pipeline(
        &mut self,
        pipeline: &Arc<OwnedComputePipeline>,
    ) {
        if !self
            .retained_compute_pipelines
            .iter()
            .any(|cur| Arc::ptr_eq(cur, pipeline))
        {
            self.retained_compute_pipelines.push(Arc::clone(pipeline));
        }
    }

    pub(in crate::cmdlist) fn retain_graphics_pipeline(
        &mut self,
        tmpl: &Arc<GraphicsPipelineTemplate>,
    ) {
        if !self
            .retained_graphics_pipelines
            .iter()
            .any(|cur| Arc::ptr_eq(cur, tmpl))
        {
            self.retained_graphics_pipelines.push(Arc::clone(tmpl));
        }
    }

    pub(in crate::cmdlist) fn retain_mesh_pipeline(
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

    /// Retain a shader-visible `CBV_SRV_UAV` [`HeapEntry`] referenced by this recording so
    /// submit-time shadow descriptor reconciliation covers multi-heap command lists and both
    /// compute and graphics paths (`#1084`).
    pub(in crate::cmdlist) fn retain_cbv_srv_uav_heap(
        &mut self,
        heap: &Arc<crate::heap::HeapEntry>,
    ) {
        if heap.desc.ty != crate::types::D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
            || (heap.desc.flags & crate::types::D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE) == 0
            || heap.host_heap_id().is_none()
        {
            return;
        }
        if !self
            .retained_cbv_srv_uav_heaps
            .iter()
            .any(|existing| Arc::ptr_eq(existing, heap))
        {
            self.retained_cbv_srv_uav_heaps.push(Arc::clone(heap));
        }
    }

    pub(in crate::cmdlist) fn retain_descriptor_heap(&mut self, heap: &Arc<OwnedDescriptorHeap>) {
        if !self
            .retained_descriptor_heaps
            .iter()
            .any(|cur| Arc::ptr_eq(cur, heap))
        {
            self.retained_descriptor_heaps.push(Arc::clone(heap));
        }
    }

    pub(in crate::cmdlist) fn retain_root_signature(&mut self, rs: &Arc<OwnedRootSignature>) {
        if !self
            .retained_root_signatures
            .iter()
            .any(|cur| Arc::ptr_eq(cur, rs))
        {
            self.retained_root_signatures.push(Arc::clone(rs));
        }
    }

    pub(in crate::cmdlist) fn active_segment(&self) -> Option<&Segment> {
        self.segments.last()
    }

    pub(in crate::cmdlist) fn ensure_recording_epoch(&mut self) {
        if self.closed {
            return;
        }
        if self.recording_epoch.is_none()
            && let Some(ref timeline) = self.device_timeline
        {
            self.recording_epoch = Some(timeline.pin_recording_epoch());
            // Pair with the `SeqCst` fence in `evict_overlapping_slabs_detailed` and
            // `ResourceInner::drop` so a following `SeqCst` load of a slab's eviction flag cannot
            // miss an eviction that failed to observe this active epoch (x86-64 and ARM64).
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            self.has_recording_epoch
                .store(true, std::sync::atomic::Ordering::Release);
        }
    }

    pub(in crate::cmdlist) fn release_recording_epoch(&mut self) {
        self.has_recording_epoch
            .store(false, std::sync::atomic::Ordering::Release);
        if let Some(epoch) = self.recording_epoch.take()
            && let Some(ref timeline) = self.device_timeline
        {
            timeline.release_recording_epoch(epoch);
        }
    }

    pub(in crate::cmdlist) fn transition_recording_epoch_to_submitted(
        &mut self,
        reaper: &Arc<crate::queue::ScratchBufferReaper>,
        ticket: u64,
    ) {
        self.has_recording_epoch
            .store(false, std::sync::atomic::Ordering::Release);
        if let Some(epoch) = self.recording_epoch.take()
            && let Some(ref timeline) = self.device_timeline
        {
            timeline.transition_epoch_to_submitted(epoch, reaper, ticket);
        }
    }

    pub(in crate::cmdlist) fn active_segment_id_pinned(
        &mut self,
        host: &dyn HostGpu,
    ) -> Option<CommandListId> {
        if self.closed {
            return None;
        }
        if !self.seal_segment_before_next_work
            && let Some(last) = self.segments.last()
            && !last.ended
            && let Some(id) = last.id
        {
            self.ensure_recording_epoch();
            return Some(id);
        }
        let kind = self
            .segments
            .last()
            .map(|s| s.kind)
            .unwrap_or_else(|| crate::cmdlist::default_kind_for_type(self.list_type));
        self.ensure_segment_kind(host, kind)
    }

    pub(in crate::cmdlist) fn record_err_for(&mut self, op: &'static str, res: GpuResult<()>) {
        if let Err(e) = res {
            if self.last_error.is_none() {
                self.last_error = Some(e);
                self.last_error_op = Some(op);
            }
        }
    }

    pub(in crate::cmdlist) fn record_err(&mut self, res: GpuResult<()>) {
        if let Err(e) = res {
            if self.last_error.is_none() {
                self.last_error = Some(e);
            }
        }
    }

    pub(in crate::cmdlist) fn push_replay_op(&mut self, op: ReplayOpRef<'_>) {
        if let Some(seg) = self.segments.last_mut() {
            if op.is_gpu_work() {
                seg.has_recorded_work = true;
            }
            self.replay_log.push(op);
        }
    }

    pub(in crate::cmdlist) fn push_rt_timestamp_op(
        &mut self,
        tag: crate::rt_control::RtTimestampDispatchTag,
    ) {
        if let Some(seg) = self.segments.last_mut() {
            seg.has_recorded_work = true;
            self.replay_log.push_rt_timestamp(tag);
        }
    }

    pub(in crate::cmdlist) fn push_current_viewports(&mut self) {
        if !self.segments.is_empty() {
            self.replay_log
                .push(ReplayOpRef::SetViewports(&self.viewports));
        }
    }

    pub(in crate::cmdlist) fn push_current_scissors(&mut self) {
        if !self.segments.is_empty() {
            self.replay_log
                .push(ReplayOpRef::SetScissors(&self.scissors));
        }
    }

    pub(in crate::cmdlist) fn replay_op_len(&self) -> usize {
        self.replay_log.len()
    }

    pub(in crate::cmdlist) fn last_replay_op_index(&self) -> Option<u32> {
        self.replay_op_len()
            .checked_sub(1)
            .and_then(|n| u32::try_from(n).ok())
    }

    pub(in crate::cmdlist) fn last_replay_op_is_dispatch(&self) -> bool {
        self.replay_log
            .last()
            .is_some_and(|op| matches!(op, ReplayOpRef::Dispatch(_)))
    }

    pub(in crate::cmdlist) fn current_local_pass_index(&self) -> Option<u32> {
        if !self.in_pass {
            return None;
        }
        let pass_count = self
            .replay_log
            .iter()
            .filter(|op| matches!(op, ReplayOpRef::BeginRenderPass { .. }))
            .count();
        pass_count
            .checked_sub(1)
            .and_then(|n| u32::try_from(n).ok())
    }

    pub(in crate::cmdlist) fn record_frame_inspect_indirect_capture(
        &mut self,
        capture: crate::frame_inspect::LocalIndirectCapture,
    ) {
        // Bound per-command-list retention defensively; harvest enforces the 64-entry frame cap.
        if self.local_indirect_captures.len() < 4096 {
            self.local_indirect_captures.push(capture);
        }
    }

    pub(in crate::cmdlist) fn record_frame_inspect_skip(
        &mut self,
        class: &'static str,
        pso_ordinal: Option<u64>,
        reason: &'static str,
    ) -> Option<(usize, Vec<(usize, u64)>)> {
        self.record_frame_inspect_skip_inner(class, pso_ordinal, reason, None, None, None)
    }

    pub(in crate::cmdlist) fn record_frame_inspect_skip_with_grid(
        &mut self,
        class: &'static str,
        pso_ordinal: Option<u64>,
        reason: &'static str,
        dispatch_grid: [u32; 3],
    ) -> Option<(usize, Vec<(usize, u64)>)> {
        self.record_frame_inspect_skip_inner(
            class,
            pso_ordinal,
            reason,
            None,
            None,
            Some(dispatch_grid),
        )
    }

    pub(in crate::cmdlist) fn record_frame_inspect_rt_skip(
        &mut self,
        class: &'static str,
        pso_ordinal: Option<u64>,
        reason: &'static str,
        pso_hash: String,
        rt_kind: &'static str,
    ) {
        let _ = self.record_frame_inspect_skip_inner(
            class,
            pso_ordinal,
            reason,
            Some(pso_hash),
            Some(rt_kind),
            None,
        );
    }

    fn record_frame_inspect_skip_inner(
        &mut self,
        class: &'static str,
        pso_ordinal: Option<u64>,
        reason: &'static str,
        pso_hash: Option<String>,
        rt_kind: Option<&'static str>,
        dispatch_grid: Option<[u32; 3]>,
    ) -> Option<(usize, Vec<(usize, u64)>)> {
        fn root_param_kind_token(meta: Option<&crate::root_sig::RootParamMeta>) -> &'static str {
            match meta {
                Some(crate::root_sig::RootParamMeta::Cbv { .. }) => "cbv",
                Some(crate::root_sig::RootParamMeta::Srv { .. }) => "srv",
                Some(crate::root_sig::RootParamMeta::Uav { .. }) => "uav",
                _ => "unknown",
            }
        }

        let local_pass_index = self.current_local_pass_index();
        if self.local_skip_events.len() < 4096 {
            let replay_op_index = u32::try_from(self.replay_log.len()).unwrap_or(u32::MAX);
            let phase_root = if class.ends_with("_dispatches") {
                Some(&self.compute_root)
            } else if class.ends_with("_draws") {
                Some(&self.graphics_root)
            } else {
                None
            };
            // Skip guards run before `flush_*_root` emits `SetDescriptorTable` ops, so bound
            // UAVs and PSB root attribution must be read from the live phase root state here.
            let bound_uav_views = if let Some(root) = phase_root {
                let mut bound: Vec<(&u32, &BoundTable)> = root.tables.iter().collect();
                bound.sort_unstable_by_key(|(param, _)| **param);
                crate::frame_inspect::collect_bound_uav_views(
                    bound
                        .iter()
                        .map(|(_, t)| (t.heap.as_ref(), t.ranges.as_slice())),
                )
            } else {
                Vec::new()
            };
            let is_psb_skip = matches!(
                reason,
                "guarded_mutating_psb_unclamped_uma"
                    | "unbounded_psb_bitcast"
                    | "shadow_chunk_crossing"
            );
            let (mutating_root_params, mutating_unknown_root) = if is_psb_skip {
                let (mask, mut unknown) = if class.ends_with("_dispatches") {
                    (
                        self.compute_pso_mutating_root_param_mask,
                        self.compute_pso_mutating_unknown_root,
                    )
                } else if class.ends_with("_draws") {
                    (
                        self.graphics_pso_mutating_root_param_mask,
                        self.graphics_pso_mutating_unknown_root,
                    )
                } else {
                    (0, true)
                };
                let mut rem = mask;
                let mut params = Vec::new();
                while rem != 0 && params.len() < crate::frame_inspect::MAX_SKIP_MUTATING_ROOT_PARAMS
                {
                    let bit = rem.trailing_zeros();
                    params.push(bit);
                    rem &= rem - 1;
                }
                if rem != 0 {
                    unknown = true;
                }
                (params, unknown)
            } else {
                (Vec::new(), false)
            };
            let (
                unclamped_root_params,
                bound_root_buffers,
                bound_table_buffers,
                pending_extent_probes,
            ) = if is_psb_skip && let Some(root) = phase_root {
                let mut unclamped_params: Vec<u32> =
                    root.unclamped_uma_descriptors.iter().copied().collect();
                unclamped_params.sort_unstable();
                unclamped_params.truncate(crate::frame_inspect::MAX_SKIP_UNCLAMPED_ROOT_PARAMS);
                let unclamped_root_params = unclamped_params
                    .into_iter()
                    .map(|param_index| crate::frame_inspect::SkipUnclampedRootParam {
                        param_index,
                        kind: root_param_kind_token(root.params.get(param_index as usize)),
                        bound_size_bytes: root
                            .descriptors
                            .get(&param_index)
                            .map_or(0, |&(_, size, _, _)| size),
                    })
                    .collect();

                let mut pending_extent_probes: Vec<(usize, u64)> = Vec::new();
                let mut desc_params: Vec<u32> = root.descriptors.keys().copied().collect();
                desc_params.sort_unstable();
                desc_params.truncate(crate::frame_inspect::MAX_SKIP_BOUND_ROOT_BUFFERS);
                let bound_root_buffers = desc_params
                    .into_iter()
                    .enumerate()
                    .map(|(buf_idx, param_index)| {
                        let (
                            size_bytes,
                            opaque_buffer_id,
                            guest_extent_source,
                            guest_extent_remaining_bytes,
                        ) = root.descriptors.get(&param_index).map_or(
                            (0, None, None, None),
                            |&(_, size, buf_id, extent_meta)| {
                                let (src, rem) = match extent_meta {
                                    Some(meta) => {
                                        if let Some((r, via_alias)) = meta.placed_rem_src {
                                            (
                                                Some(if via_alias {
                                                    "sparse_alias"
                                                } else {
                                                    "placed"
                                                }),
                                                Some(r),
                                            )
                                        } else if meta.guest_va != 0 {
                                            pending_extent_probes.push((buf_idx, meta.guest_va));
                                            (Some("unknown"), None)
                                        } else {
                                            (None, None)
                                        }
                                    }
                                    None => (None, None),
                                };
                                (size, buf_id.map(crate::trace::opaque_buffer_id), src, rem)
                            },
                        );
                        crate::frame_inspect::SkipBoundRootBuffer {
                            param_index,
                            kind: root_param_kind_token(root.params.get(param_index as usize)),
                            opaque_buffer_id,
                            size_bytes,
                            clamped: !root.unclamped_uma_descriptors.contains(&param_index)
                                || root.verified_bounded_descriptors.contains(&param_index),
                            guest_extent_source,
                            guest_extent_remaining_bytes,
                        }
                    })
                    .collect();

                let mut bound: Vec<(&u32, &BoundTable)> = root.tables.iter().collect();
                bound.sort_unstable_by_key(|(param, _)| **param);
                let bound_table_buffers = crate::frame_inspect::collect_bound_table_buffers(
                    bound
                        .iter()
                        .map(|(param, t)| (**param, t.heap.as_ref(), t.ranges.as_slice())),
                );

                (
                    unclamped_root_params,
                    bound_root_buffers,
                    bound_table_buffers,
                    pending_extent_probes,
                )
            } else {
                (Vec::new(), Vec::new(), Vec::new(), Vec::new())
            };
            let event_index = self.local_skip_events.len();
            self.local_skip_events
                .push(crate::frame_inspect::LocalSkipEvent {
                    class,
                    pso_ordinal,
                    reason,
                    pso_hash,
                    rt_kind,
                    local_pass_index,
                    replay_op_index,
                    bound_uav_views,
                    unclamped_root_params,
                    bound_root_buffers,
                    bound_table_buffers,
                    mutating_root_params,
                    mutating_unknown_root,
                    dispatch_grid,
                });
            if !pending_extent_probes.is_empty() {
                return Some((event_index, pending_extent_probes));
            }
        }
        None
    }

    /// Name the bound compute pipeline in GPU frame timing reports.
    pub(in crate::cmdlist) fn label_compute_pipeline_for_timing(
        &self,
        pipeline: gantry_host_api::ComputePipelineId,
    ) {
        crate::frame_cost::gpu::label_compute_pipeline(pipeline, || {
            let digest = self.compute_pso_shader_digest.unwrap_or_default();
            let mut label = crate::rt_control::format_pso_hash_prefix(digest);
            if self.compute_pso_uses_bvh_software_traversal {
                label.push_str("(rt_traversal)");
            } else if self.compute_pso_uses_va_translated_bda {
                label.push_str("(rt_va)");
            }
            label
        });
    }

    /// Begin bracketing one executed `uses_va_translated_bda` compute dispatch with internal
    /// GPU timestamps when `rt_control.timestamps_enabled()` and `host.features().timestamps`.
    ///
    /// Zero-cost when disabled (single atomic load, zero allocations, zero host calls).
    pub(in crate::cmdlist) fn begin_rt_dispatch_timestamp(
        &mut self,
        rt_control: &crate::rt_control::RtControlState,
        rt_timestamps: Option<&Arc<crate::rt_control::RtTimestampCollector>>,
        host: &dyn HostGpu,
        cmd: CommandListId,
    ) -> Option<crate::rt_control::AcquiredRtTimestampSlot> {
        if !self.compute_pso_uses_va_translated_bda || !rt_control.timestamps_enabled() {
            return None;
        }
        let collector = rt_timestamps?;
        let tag = crate::rt_control::RtTimestampDispatchTag {
            pso_hash: self
                .compute_pso_shader_digest
                .map(crate::rt_control::format_pso_hash_prefix)
                .unwrap_or_else(|| "0000000000000000".to_string()),
            kind: crate::rt_control::RtPassKind::from_bvh_flag(
                self.compute_pso_uses_bvh_software_traversal,
            ),
            dispatch_dims: None,
        };
        // A replay of this list times the dispatch again with a slot of its own.
        self.push_rt_timestamp_op(tag);
        let slot = collector.try_acquire_slot()?;
        let range = gantry_host_api::query::QueryRange::new(slot.heap, slot.begin_query, 2);
        if host.reset_queries(cmd, range).is_err() {
            collector.release_unsubmitted_slot(slot.slot_index);
            collector.record_dropped(1);
            return None;
        }
        if host
            .write_timestamp(cmd, slot.heap, slot.begin_query)
            .is_err()
        {
            // `reset_queries` already referenced this slot on `cmd`: retain it as untagged so
            // it still awaits fence completion before reuse without emitting a timing sample.
            self.recorded_rt_timestamps
                .push(crate::rt_control::RecordedRtTimestamp {
                    slot_index: slot.slot_index,
                    tag: None,
                });
            collector.record_dropped(1);
            return None;
        }
        Some(slot)
    }

    /// Complete bracketing an executed `uses_va_translated_bda` compute dispatch with its end
    /// timestamp and `resolve_queries` copy into the device's bounded readback ring.
    pub(in crate::cmdlist) fn end_rt_dispatch_timestamp(
        &mut self,
        slot: crate::rt_control::AcquiredRtTimestampSlot,
        rt_timestamps: Option<&Arc<crate::rt_control::RtTimestampCollector>>,
        host: &dyn HostGpu,
        cmd: CommandListId,
        dispatch_ok: bool,
        dispatch_dims: Option<[u32; 3]>,
    ) {
        if !dispatch_ok {
            self.recorded_rt_timestamps
                .push(crate::rt_control::RecordedRtTimestamp {
                    slot_index: slot.slot_index,
                    tag: None,
                });
            return;
        }
        let range = gantry_host_api::query::QueryRange::new(slot.heap, slot.begin_query, 2);
        let ok = host.write_timestamp(cmd, slot.heap, slot.end_query).is_ok()
            && host
                .resolve_queries(cmd, range, slot.resolve_dst_addr)
                .is_ok();
        if ok {
            let pso_hash = self
                .compute_pso_shader_digest
                .map(crate::rt_control::format_pso_hash_prefix)
                .unwrap_or_else(|| "0000000000000000".to_string());
            let kind = crate::rt_control::RtPassKind::from_bvh_flag(
                self.compute_pso_uses_bvh_software_traversal,
            );
            self.recorded_rt_timestamps
                .push(crate::rt_control::RecordedRtTimestamp {
                    slot_index: slot.slot_index,
                    tag: Some(crate::rt_control::RtTimestampDispatchTag {
                        pso_hash,
                        kind,
                        dispatch_dims,
                    }),
                });
        } else {
            self.recorded_rt_timestamps
                .push(crate::rt_control::RecordedRtTimestamp {
                    slot_index: slot.slot_index,
                    tag: None,
                });
            if let Some(collector) = rt_timestamps {
                collector.record_dropped(1);
            }
        }
    }

    pub(in crate::cmdlist) fn record_op_for(
        &mut self,
        op_name: &'static str,
        res: GpuResult<()>,
        op: ReplayOpRef<'_>,
    ) {
        if res.is_ok() {
            self.push_replay_op(op);
        } else {
            self.record_err_for(op_name, res);
        }
    }

    pub(in crate::cmdlist) fn record_op(&mut self, res: GpuResult<()>, op: ReplayOpRef<'_>) {
        let op_name = op.op_name();
        self.record_op_for(op_name, res, op);
    }

    /// Bind the variant of the current graphics PSO for the effective topology.
    ///
    /// Returns `false` when deferred host materialization failed (the error is latched and the
    /// PSO binding is dropped), so callers can fail closed instead of drawing without a pipeline.
    pub(in crate::cmdlist) fn ensure_graphics_variant(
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
                match crate::pipeline_wait::variant(tmpl, host, wanted_topo) {
                    Ok(pipe_id) => {
                        tmpl.note_bound();
                        if let Some(meta) = tmpl.resolved_meta() {
                            self.graphics_pso_uses_unrooted_bda = meta.uses_unrooted_bda;
                            self.graphics_pso_uses_unguarded_psb_bitcast =
                                meta.uses_unguarded_psb_bitcast;
                            self.graphics_pso_uses_guarded_mutating_psb_bitcast =
                                meta.uses_guarded_mutating_psb_bitcast;
                            self.graphics_pso_uses_unbounded_psb_bitcast =
                                meta.uses_unbounded_psb_bitcast;
                            self.graphics_pso_mutating_root_param_mask =
                                meta.mutating_root_param_mask;
                            self.graphics_pso_mutating_unknown_root = meta.mutating_unknown_root;
                            self.graphics_pso_mutating_va_translated = meta.mutating_va_translated;
                        }
                        if let Some(uses) = tmpl.resolved_uses_directly_indexed_heap() {
                            self.graphics_pso_uses_directly_indexed_heap = uses;
                        }
                        if self.bound_graphics_variant != Some(pipe_id) {
                            let r = host.bind_graphics_pipeline(cmd, pipe_id);
                            if r.is_ok() {
                                self.push_replay_op(ReplayOpRef::BindGraphicsPipeline(pipe_id));
                                self.bound_graphics_variant = Some(pipe_id);
                                self.host_active_phase = Some(HostActivePhase::Graphics);
                                self.graphics_root.mark_all_dirty();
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
                        if let Some(meta) = mesh.resolved_meta() {
                            self.graphics_pso_uses_unrooted_bda = meta.uses_unrooted_bda;
                            self.graphics_pso_uses_unguarded_psb_bitcast =
                                meta.uses_unguarded_psb_bitcast;
                            self.graphics_pso_uses_guarded_mutating_psb_bitcast =
                                meta.uses_guarded_mutating_psb_bitcast;
                            self.graphics_pso_uses_unbounded_psb_bitcast =
                                meta.uses_unbounded_psb_bitcast;
                            self.graphics_pso_mutating_root_param_mask =
                                meta.mutating_root_param_mask;
                            self.graphics_pso_mutating_unknown_root = meta.mutating_unknown_root;
                            self.graphics_pso_mutating_va_translated = meta.mutating_va_translated;
                        }
                        if let Some(uses) = mesh.resolved_uses_directly_indexed_heap() {
                            self.graphics_pso_uses_directly_indexed_heap = uses;
                        }
                        if self.bound_graphics_variant != Some(pipe_id) {
                            let r = host.bind_graphics_pipeline(cmd, pipe_id);
                            if r.is_ok() {
                                self.push_replay_op(ReplayOpRef::BindGraphicsPipeline(pipe_id));
                                self.bound_graphics_variant = Some(pipe_id);
                                self.host_active_phase = Some(HostActivePhase::Graphics);
                                self.graphics_root.mark_all_dirty();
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
    pub(in crate::cmdlist) fn fail_deferred_graphics_bind(
        &mut self,
        stage: PsoTraceStage,
        err: GpuError,
    ) {
        if self.is_xbox || err == crate::pipeline_wait::COMPILING {
            self.apply_unavailable_pso(UnavailablePsoInfo {
                stage,
                ordinal: None,
                reason: crate::trace::classify_host_pipeline_error(&err),
            });
        } else {
            self.record_err_for("SetPipelineState", Err(err));
            self.graphics_pso = None;
            self.graphics_pso_uses_unrooted_bda = false;
            self.graphics_pso_uses_directly_indexed_heap = true;
            self.graphics_pso_uses_unguarded_psb_bitcast = false;
            self.graphics_pso_uses_guarded_mutating_psb_bitcast = false;
            self.graphics_pso_uses_unbounded_psb_bitcast = false;
            self.graphics_pso_mutating_root_param_mask = 0;
            self.graphics_pso_mutating_unknown_root = true;
            self.graphics_pso_mutating_va_translated = false;
            self.graphics_root.pso_params = None;
            self.bound_graphics_variant = None;
        }
    }

    /// Xbox-origin counterpart of [Self::fail_deferred_graphics_bind] for compute.
    pub(in crate::cmdlist) fn fail_deferred_compute_bind(&mut self, err: GpuError) {
        if self.is_xbox || err == crate::pipeline_wait::COMPILING {
            self.apply_unavailable_pso(UnavailablePsoInfo {
                stage: PsoTraceStage::Compute,
                ordinal: None,
                reason: crate::trace::classify_host_pipeline_error(&err),
            });
        } else {
            self.record_err_for("SetPipelineState", Err(err));
            self.compute_pso = None;
            self.compute_pso_template_id = None;
            self.host_bound_compute_pso = None;
            self.compute_workgroup_size = [1, 1, 1];
            self.compute_pso_uses_unrooted_bda = false;
            self.compute_pso_uses_directly_indexed_heap = true;
            self.compute_pso_uses_va_translated_bda = false;
            self.compute_pso_uses_bvh_software_traversal = false;
            self.compute_pso_shader_digest = None;
            self.compute_pso_va_table_root_param = None;
            self.compute_pso_bvh_telemetry_root_param = None;
            self.bound_va_table_state = None;
            self.compute_pso_uses_unguarded_psb_bitcast = false;
            self.compute_pso_uses_guarded_mutating_psb_bitcast = false;
            self.compute_pso_uses_unbounded_psb_bitcast = false;
            self.compute_pso_mutating_root_param_mask = 0;
            self.compute_pso_mutating_unknown_root = true;
            self.compute_pso_mutating_va_translated = false;
            self.compute_pso_mutating_root_const_va_pairs = Arc::from([]);
            self.compute_pso_mutating_root_const_shifted_vas = Arc::from([]);
            self.compute_pso_mutating_indirect_va_descs = Arc::from([]);
            self.compute_root.pso_params = None;
        }
    }

    /// Bind an Unavailable PSO: remember why it is unavailable (so draws/dispatches skip) and
    /// drop the previous live binding of the matching phase.
    pub(in crate::cmdlist) fn apply_unavailable_pso(&mut self, info: UnavailablePsoInfo) {
        match info.stage {
            PsoTraceStage::Compute => {
                self.unavailable_compute_pso = Some(info);
                self.compute_pso = None;
                self.compute_pso_template_id = None;
                self.host_bound_compute_pso = None;
                self.compute_workgroup_size = [1, 1, 1];
                self.compute_pso_uses_unrooted_bda = false;
                self.compute_pso_uses_directly_indexed_heap = true;
                self.compute_pso_uses_va_translated_bda = false;
                self.compute_pso_uses_bvh_software_traversal = false;
                self.compute_pso_shader_digest = None;
                self.compute_pso_va_table_root_param = None;
                self.compute_pso_bvh_telemetry_root_param = None;
                self.bound_va_table_state = None;
                self.compute_pso_uses_unguarded_psb_bitcast = false;
                self.compute_pso_uses_guarded_mutating_psb_bitcast = false;
                self.compute_pso_uses_unbounded_psb_bitcast = false;
                self.compute_pso_mutating_root_param_mask = 0;
                self.compute_pso_mutating_unknown_root = true;
                self.compute_pso_mutating_va_translated = false;
                self.compute_pso_mutating_root_const_va_pairs = Arc::from([]);
                self.compute_pso_mutating_root_const_shifted_vas = Arc::from([]);
                self.compute_pso_mutating_indirect_va_descs = Arc::from([]);
                self.compute_root.pso_params = None;
            }
            PsoTraceStage::Vertex | PsoTraceStage::Pixel | PsoTraceStage::Mesh => {
                self.unavailable_graphics_pso = Some(info);
                self.graphics_pso = None;
                self.graphics_pso_uses_unrooted_bda = false;
                self.graphics_pso_uses_directly_indexed_heap = true;
                self.graphics_pso_uses_unguarded_psb_bitcast = false;
                self.graphics_pso_uses_guarded_mutating_psb_bitcast = false;
                self.graphics_pso_uses_unbounded_psb_bitcast = false;
                self.graphics_pso_mutating_root_param_mask = 0;
                self.graphics_pso_mutating_unknown_root = true;
                self.graphics_pso_mutating_va_translated = false;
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
            self.record_op(r, ReplayOpRef::SetBlendFactor(f));
        }
        if let Some(s) = self.stencil_ref
            && features.stencil_reference
        {
            let r = host.set_stencil_reference(cmd, s);
            self.record_op(r, ReplayOpRef::SetStencilReference(s));
        }
        if let Some((min_depth, max_depth)) = self.depth_bounds
            && features.depth_bounds
        {
            let r = host.set_depth_bounds(cmd, min_depth, max_depth);
            self.record_op(r, ReplayOpRef::SetDepthBounds(min_depth, max_depth));
        }
    }

    /// Ensure the host command list's active root phase is [`HostActivePhase::Graphics`] before
    /// emitting untyped `set_root_*` / `set_descriptor_table` calls for graphics roots.
    pub(in crate::cmdlist) fn ensure_host_graphics_active(
        &mut self,
        host: &dyn HostGpu,
        cmd: CommandListId,
    ) -> Result<(), &'static str> {
        if self.host_active_phase == Some(HostActivePhase::Graphics) {
            return Ok(());
        }
        if self.bound_graphics_variant.is_none() && !self.ensure_graphics_variant(host, cmd) {
            return Err("no_graphics_pipeline");
        }
        if self.host_active_phase == Some(HostActivePhase::Graphics) {
            return Ok(());
        }
        let Some(gfx_id) = self.bound_graphics_variant else {
            return Err("no_graphics_pipeline");
        };
        match host.bind_graphics_pipeline(cmd, gfx_id) {
            Ok(()) => {
                self.push_replay_op(ReplayOpRef::BindGraphicsPipeline(gfx_id));
                self.host_active_phase = Some(HostActivePhase::Graphics);
                Ok(())
            }
            Err(e) => {
                let reason = crate::trace::classify_host_pipeline_error(&e);
                self.record_err_for("SetPipelineState", Err(e));
                Err(reason)
            }
        }
    }

    /// Ensure `pso_id` is bound on the active host command list and its active root phase is
    /// [`HostActivePhase::Compute`] before emitting untyped compute `set_root_*` /
    /// `set_descriptor_table` calls.
    pub(in crate::cmdlist) fn ensure_host_compute_active(
        &mut self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        pso_id: gantry_host_api::ComputePipelineId,
    ) -> Result<(), &'static str> {
        if self.host_bound_compute_pso == Some(pso_id)
            && self.host_active_phase == Some(HostActivePhase::Compute)
        {
            return Ok(());
        }
        self.label_compute_pipeline_for_timing(pso_id);
        match host.bind_compute_pipeline(cmd, pso_id) {
            Ok(()) => {
                self.push_replay_op(ReplayOpRef::BindComputePipeline(pso_id));
                self.host_bound_compute_pso = Some(pso_id);
                self.host_active_phase = Some(HostActivePhase::Compute);
                Ok(())
            }
            Err(e) => {
                let reason = crate::trace::classify_host_pipeline_error(&e);
                self.record_err_for("SetPipelineState", Err(e));
                Err(reason)
            }
        }
    }

    fn replay_graphics_state(&mut self, host: &dyn HostGpu, id: CommandListId) {
        if !self.viewports.is_empty() {
            let r = host.set_viewports(id, &self.viewports);
            if r.is_ok() {
                self.push_current_viewports();
            } else {
                self.record_err_for("RSSetViewports", r);
            }
        }
        if !self.scissors.is_empty() {
            let r = self.send_scissors(host, id);
            self.record_err_for("RSSetScissorRects", r);
        }
        self.replay_dynamic_om_state(host, id);
        let mut vb_err = None;
        for (slot, views) in &self.vertex_buffers {
            match host.set_vertex_buffers(id, *slot, views) {
                Ok(()) => {
                    if !self.segments.is_empty() {
                        self.replay_log.push(ReplayOpRef::SetVertexBuffers {
                            first_slot: *slot,
                            views,
                        });
                    }
                }
                Err(e) => {
                    vb_err = Some(e);
                    break;
                }
            }
        }
        if let Some(e) = vb_err {
            self.record_err_for("IASetVertexBuffers", Err(e));
        }
        if let Some(ib) = self.index_buffer {
            let r = host.set_index_buffer(id, ib);
            self.record_op(r, ReplayOpRef::SetIndexBuffer(ib));
        }
    }

    pub(in crate::cmdlist) fn ensure_segment_kind(
        &mut self,
        host: &dyn HostGpu,
        wanted: CommandListKind,
    ) -> Option<CommandListId> {
        if self.closed {
            return None;
        }
        self.ensure_recording_epoch();
        if !self.seal_segment_before_next_work
            && let Some(seg) = self.segments.last()
            && segment_satisfies(seg.kind, wanted)
            && !seg.ended
            && let Some(id) = seg.id
        {
            if wanted == CommandListKind::Compute && self.in_pass {
                self.end_pass_if_active(host);
            }
            return Some(id);
        }
        self.seal_segment_before_next_work = false;
        // End current pass and current segment if switching kind or splitting after BOP/wait.
        if self.in_pass {
            if let Some(seg) = self.segments.last()
                && let Some(seg_id) = seg.id
            {
                let r = host.end_render_pass(seg_id);
                self.record_op(r, ReplayOpRef::EndRenderPass);
            }
            self.in_pass = false;
        }
        if let Some(seg) = self.segments.last_mut() {
            if !seg.ended {
                let seg_id = seg.id;
                let seg_kind = seg.kind;
                if let Some(seg_id) = seg_id {
                    if seg_kind != CommandListKind::Copy {
                        let r = self.restore_shadow_indirect_chunks_to_uav(host, seg_id);
                        self.record_err_for("ShadowRestoreIndirectChunks", r);
                    }
                    if let Some(seg) = self.segments.last_mut() {
                        seg.ended = true;
                    }
                    let r = host.end_command_list(seg_id);
                    self.record_err_for("EndCommandList", r);
                } else {
                    seg.ended = true;
                }
            }
        }
        let open_kind = if self.list_type != crate::types::D3D12_COMMAND_LIST_TYPE_COMPUTE
            && self.list_type != crate::types::D3D12_COMMAND_LIST_TYPE_COPY
            && matches!(
                wanted,
                CommandListKind::Graphics | CommandListKind::Compute | CommandListKind::Direct
            ) {
            CommandListKind::Direct
        } else {
            wanted
        };
        match crate::queue::acquire_pooled_command_list(host, open_kind) {
            Ok(id) => {
                if let Err(e) = host.begin_command_list(id) {
                    self.record_err_for("BeginCommandList", Err(e));
                    crate::queue::destroy_failed_command_list(host, id);
                    return None;
                }
                self.segments.push(Segment {
                    id: Some(id),
                    kind: open_kind,
                    ended: false,
                    dispatch_count: 0,
                    has_recorded_work: false,
                    value_waits: Vec::new(),
                    bop_writes: Vec::new(),
                });
                self.replay_log.begin_segment(open_kind);
                self.bound_graphics_variant = None;
                self.host_bound_compute_pso = None;
                self.host_active_phase = None;
                // Replay retained state onto the newly created segment.
                if !self.descriptor_heaps.is_empty() && host.features().descriptor_heap_roots {
                    let inline = match self.descriptor_heaps.as_slice() {
                        [h0] => Some(([h0.id(), h0.id()], 1usize)),
                        [h0, h1] => Some(([h0.id(), h1.id()], 2usize)),
                        _ => None,
                    };
                    let overflow;
                    let heaps: &[gantry_host_api::DescriptorHeapId] = match inline {
                        Some((ref arr, len)) => &arr[..len],
                        None => {
                            overflow = self.descriptor_heap_ids();
                            &overflow
                        }
                    };
                    let r = host.set_descriptor_heaps(id, heaps);
                    self.record_op_for(
                        "SetDescriptorHeaps",
                        r,
                        ReplayOpRef::SetDescriptorHeaps(heaps),
                    );
                }
                match open_kind {
                    CommandListKind::Direct => {
                        self.segment_bound_descriptor_params.clear();
                        if wanted == CommandListKind::Compute {
                            if let Some(pso) = self.compute_pso.as_ref() {
                                let pso_id = pso.id();
                                self.label_compute_pipeline_for_timing(pso_id);
                                let r = host.bind_compute_pipeline(id, pso_id);
                                if r.is_ok() {
                                    self.host_bound_compute_pso = Some(pso_id);
                                    self.host_active_phase = Some(HostActivePhase::Compute);
                                }
                                self.record_op(r, ReplayOpRef::BindComputePipeline(pso_id));
                            }
                        } else {
                            self.ensure_graphics_variant(host, id);
                        }
                        self.compute_root.mark_all_dirty();
                        self.graphics_root.mark_all_dirty();
                        self.replay_graphics_state(host, id);
                    }
                    CommandListKind::Compute => {
                        self.segment_bound_descriptor_params.clear();
                        if let Some(pso) = self.compute_pso.as_ref() {
                            let pso_id = pso.id();
                            self.label_compute_pipeline_for_timing(pso_id);
                            let r = host.bind_compute_pipeline(id, pso_id);
                            if r.is_ok() {
                                self.host_bound_compute_pso = Some(pso_id);
                                self.host_active_phase = Some(HostActivePhase::Compute);
                            }
                            self.record_op(r, ReplayOpRef::BindComputePipeline(pso_id));
                        }
                        self.compute_root.mark_all_dirty();
                    }
                    CommandListKind::Graphics => {
                        self.ensure_graphics_variant(host, id);
                        self.graphics_root.mark_all_dirty();
                        self.replay_graphics_state(host, id);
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
    /// replaying descriptor heaps and the bound compute PSO and marking `compute_root` all dirty
    /// so the next dispatch flushes root bindings onto the new segment.
    pub(in crate::cmdlist) fn split_compute_segment(
        &mut self,
        host: &dyn HostGpu,
    ) -> Option<CommandListId> {
        self.split_compute_segment_inner(host, true)
    }

    fn split_compute_segment_inner(
        &mut self,
        host: &dyn HostGpu,
        dispatch_budget_split: bool,
    ) -> Option<CommandListId> {
        if self.closed {
            return None;
        }
        if let Some(seg) = self.segments.last_mut()
            && seg.kind.allows_compute()
            && !seg.ended
        {
            if let Some(seg_id) = seg.id {
                let r = self.restore_shadow_indirect_chunks_to_uav(host, seg_id);
                self.record_err_for("ShadowRestoreIndirectChunks", r);
                if let Some(seg) = self.segments.last_mut() {
                    seg.ended = true;
                }
                let r = host.end_command_list(seg_id);
                self.record_err_for("EndCommandList", r);
            } else {
                seg.ended = true;
            }
        }
        let next_id = self.ensure_segment_kind(host, CommandListKind::Compute)?;
        if dispatch_budget_split {
            self.has_split_compute_segments = true;
        }
        Some(next_id)
    }

    /// Ensure an active segment exists for attaching a `PendingValueWait`, splitting onto a fresh
    /// segment of the command list's kind if the active segment already recorded GPU work,
    /// already has BOP writes, or was sealed by a prior BOP write.
    ///
    /// Consecutive waits with no intervening commands naturally coalesce onto the same segment.
    pub(in crate::cmdlist) fn ensure_segment_index_for_value_wait(
        &mut self,
        host: &dyn HostGpu,
    ) -> Option<usize> {
        if self.closed {
            return None;
        }
        self.end_pass_if_active(host);
        let needs_split = match self.segments.last() {
            None => true,
            Some(seg) => {
                seg.ended
                    || self.seal_segment_before_next_work
                    || seg.has_recorded_work
                    || seg.dispatch_count > 0
                    || !seg.bop_writes.is_empty()
            }
        };
        if needs_split {
            let kind = self
                .segments
                .last()
                .map(|s| s.kind)
                .unwrap_or_else(|| crate::cmdlist::default_kind_for_type(self.list_type));
            if let Some(seg) = self.segments.last()
                && !seg.ended
            {
                let seg_id = seg.id;
                let seg_kind = seg.kind;
                if let Some(seg_id) = seg_id {
                    if seg_kind != CommandListKind::Copy {
                        let r = self.restore_shadow_indirect_chunks_to_uav(host, seg_id);
                        self.record_err_for("ShadowRestoreIndirectChunks", r);
                    }
                    if let Some(seg) = self.segments.last_mut() {
                        seg.ended = true;
                    }
                    let r = host.end_command_list(seg_id);
                    self.record_err_for("EndCommandList", r);
                } else if let Some(seg) = self.segments.last_mut() {
                    seg.ended = true;
                }
            }
            self.seal_segment_before_next_work = false;
            self.ensure_segment_kind(host, kind)?;
        }
        self.segments.len().checked_sub(1)
    }

    /// Ensure an active segment exists for attaching a `PendingBottomOfPipeWrite`, coalescing
    /// consecutive BOP writes onto the same segment and marking `seal_segment_before_next_work`
    /// so any subsequent GPU command or wait starts a fresh segment.
    pub(in crate::cmdlist) fn ensure_segment_index_for_bop_write(
        &mut self,
        host: &dyn HostGpu,
    ) -> Option<usize> {
        if self.closed {
            return None;
        }
        if let Some(last) = self.segments.last()
            && !last.ended
        {
            return self.segments.len().checked_sub(1);
        }
        let kind = self
            .segments
            .last()
            .map(|s| s.kind)
            .unwrap_or_else(|| crate::cmdlist::default_kind_for_type(self.list_type));
        self.ensure_segment_kind(host, kind)?;
        self.segments.len().checked_sub(1)
    }

    /// Return the active open `Compute` segment for a dispatch, splitting onto a fresh `Compute`
    /// segment if the current segment reached [`COMPUTE_SEGMENT_MAX_DISPATCHES`] or if any param
    /// in `zero_unbound_params` was previously written on the active segment (guaranteeing an
    /// all-zero host push-constant shadow `[0, 0, 0, 0]` under pinned Gantry `VkHost`, `#1036`).
    ///
    /// Only dispatch-budget overflow sets `has_split_compute_segments`; push-constant reset splits
    /// (`stale_unbound`) open a clean segment without forcing dispatch-budget submission chunking.
    pub(in crate::cmdlist) fn ensure_compute_segment_for_dispatch_with_zero_params(
        &mut self,
        host: &dyn HostGpu,
        zero_unbound_params: &[u32],
    ) -> Option<CommandListId> {
        let stale_unbound = zero_unbound_params
            .iter()
            .any(|p| self.segment_bound_descriptor_params.contains(p));
        let (active_open_compute, over_dispatch_budget) = match self.active_segment() {
            Some(seg) if seg.kind.allows_compute() && !seg.ended => {
                (true, seg.dispatch_count >= COMPUTE_SEGMENT_MAX_DISPATCHES)
            }
            _ => (false, false),
        };
        if over_dispatch_budget || (active_open_compute && stale_unbound) {
            self.split_compute_segment_inner(host, over_dispatch_budget)
        } else {
            self.ensure_segment_kind(host, CommandListKind::Compute)
        }
    }

    /// Increment the recorded dispatch counter on the active segment (saturating).
    #[inline]
    pub(in crate::cmdlist) fn increment_active_segment_dispatch_count(&mut self) {
        if let Some(seg) = self.segments.last_mut() {
            seg.dispatch_count = seg.dispatch_count.saturating_add(1);
        }
    }

    /// Return `true` when `buf_id` is currently tracked as transitioned to
    /// `ResourceState::IndirectArgument` on the active host command-list segment (`#1091`).
    #[inline]
    pub(in crate::cmdlist) fn is_shadow_chunk_in_indirect_state(&self, buf_id: BufferId) -> bool {
        self.shadow_chunks_in_indirect_state.contains(&buf_id)
    }

    /// Record that `buf_id` was transitioned `UnorderedAccess -> IndirectArgument` on the active
    /// host command-list segment (`#1091`).
    #[inline]
    pub(in crate::cmdlist) fn mark_shadow_chunk_indirect_state(&mut self, buf_id: BufferId) {
        if !self.shadow_chunks_in_indirect_state.contains(&buf_id) {
            self.shadow_chunks_in_indirect_state.push(buf_id);
        }
    }

    /// If `buf_id` is currently in `ResourceState::IndirectArgument` on `cmd`, emit a single
    /// `IndirectArgument -> UnorderedAccess` barrier and remove it from the tracking set (`#1091`).
    pub(in crate::cmdlist) fn restore_shadow_chunk_indirect_to_uav(
        &mut self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        buf_id: BufferId,
    ) -> GpuResult<()> {
        let Some(pos) = self
            .shadow_chunks_in_indirect_state
            .iter()
            .position(|&id| id == buf_id)
        else {
            return Ok(());
        };
        let barrier = Barrier::buffer(
            buf_id,
            ResourceState::IndirectArgument,
            ResourceState::UnorderedAccess,
        );
        host.barriers(cmd, &[barrier])?;
        self.shadow_chunks_in_indirect_state.swap_remove(pos);
        Ok(())
    }

    /// Restore every tracked shadow chunk currently in `ResourceState::IndirectArgument` back to
    /// canonical `ResourceState::UnorderedAccess` on `cmd` and clear the tracking set (`#1091`).
    ///
    /// Zero-cost no-op when no shadow chunk is in `IndirectArgument` state.
    pub(in crate::cmdlist) fn restore_shadow_indirect_chunks_to_uav(
        &mut self,
        host: &dyn HostGpu,
        cmd: CommandListId,
    ) -> GpuResult<()> {
        if self.shadow_chunks_in_indirect_state.is_empty() {
            return Ok(());
        }
        let barriers: Vec<Barrier> = self
            .shadow_chunks_in_indirect_state
            .iter()
            .map(|&buf_id| {
                Barrier::buffer(
                    buf_id,
                    ResourceState::IndirectArgument,
                    ResourceState::UnorderedAccess,
                )
            })
            .collect();
        host.barriers(cmd, &barriers)?;
        self.shadow_chunks_in_indirect_state.clear();
        Ok(())
    }

    /// Reset only the current pipeline and binding state on an open recording.
    ///
    /// Called by `ClearState` (keeping already-recorded commands, their submission/replay
    /// bookkeeping, active host-segment state, and retained handles intact) and as the
    /// binding-state portion of `Reset`.
    pub(in crate::cmdlist) fn clear_binding_state(&mut self) {
        self.bound_rtvs.clear();
        self.bound_rtv0_dims = None;
        self.bound_common_area = None;
        self.bound_rtv0_tex_id = None;
        self.bound_dsv = None;
        self.compute_root.clear_all();
        self.graphics_root.clear_all();
        self.compute_pso = None;
        self.compute_pso_template_id = None;
        self.host_bound_compute_pso = None;
        self.compute_workgroup_size = [1, 1, 1];
        self.compute_pso_uses_unrooted_bda = false;
        self.compute_pso_uses_directly_indexed_heap = true;
        self.compute_pso_uses_va_translated_bda = false;
        self.compute_pso_uses_bvh_software_traversal = false;
        self.compute_pso_shader_digest = None;
        self.compute_pso_va_table_root_param = None;
        self.compute_pso_bvh_telemetry_root_param = None;
        self.bound_va_table_state = None;
        self.compute_pso_uses_unguarded_psb_bitcast = false;
        self.compute_pso_uses_guarded_mutating_psb_bitcast = false;
        self.compute_pso_uses_unbounded_psb_bitcast = false;
        self.compute_pso_mutating_root_param_mask = 0;
        self.compute_pso_mutating_unknown_root = true;
        self.compute_pso_mutating_va_translated = false;
        self.compute_pso_mutating_root_const_va_pairs = Arc::from([]);
        self.compute_pso_mutating_root_const_shifted_vas = Arc::from([]);
        self.compute_pso_mutating_indirect_va_descs = Arc::from([]);
        self.graphics_pso = None;
        self.graphics_pso_uses_unrooted_bda = false;
        self.graphics_pso_uses_directly_indexed_heap = true;
        self.graphics_pso_uses_va_translated_bda = false;
        self.graphics_pso_va_table_root_param = None;
        self.graphics_pso_uses_unguarded_psb_bitcast = false;
        self.graphics_pso_uses_guarded_mutating_psb_bitcast = false;
        self.graphics_pso_uses_unbounded_psb_bitcast = false;
        self.graphics_pso_mutating_root_param_mask = 0;
        self.graphics_pso_mutating_unknown_root = true;
        self.graphics_pso_mutating_va_translated = false;
        self.last_shadow_generation = 0;
        self.last_graphics_shadow_generation = 0;
        self.last_ia_shadow_generation = 0;
        self.ia_shadow_redirected = false;
        self.unavailable_compute_pso = None;
        self.unavailable_graphics_pso = None;
        self.skips.compute = None;
        self.skips.graphics = None;
        self.skips.pending_compute = None;
        self.bound_graphics_variant = None;
        self.topology = None;
        self.raw_topology = 0;
        self.descriptor_heaps.clear();
        self.bound_cbv_srv_uav_heap = None;
        self.viewports.clear();
        self.scissors.clear();
        self.stencil_ref = None;
        self.blend_factor = None;
        self.depth_bounds = None;
        self.vertex_buffers.clear();
        self.guest_vertex_buffers.clear();
        self.index_buffer = None;
        self.guest_index_buffer = None;
        self.ext_slot_131 = None;
        self.ext_slot_132 = None;
        self.ext_slot_131_accepted = 0;
        self.ext_slot_132_accepted = 0;
    }

    pub(in crate::cmdlist) fn end_pass_if_active(&mut self, host: &dyn HostGpu) {
        if self.in_pass {
            if let Some(seg) = self.active_segment()
                && let Some(seg_id) = seg.id
            {
                let r = host.end_render_pass(seg_id);
                self.record_op(r, ReplayOpRef::EndRenderPass);
            }
            self.in_pass = false;
        }
    }

    pub(in crate::cmdlist) fn ensure_pass_open(
        &mut self,
        host: &dyn HostGpu,
    ) -> Option<CommandListId> {
        let had_graphics_pso = self.graphics_pso.is_some();
        let cmd = self.ensure_segment_kind(host, CommandListKind::Graphics)?;
        if !self.ensure_graphics_variant(host, cmd)
            || self.unavailable_graphics_pso.is_some()
            || (had_graphics_pso && self.graphics_pso.is_none())
        {
            // Deferred materialization failed (inside `ensure_segment_kind` or above): fail
            // closed before opening a render pass, never draw without or with a stale pipeline.
            return None;
        }
        if !self.in_pass {
            if self.bound_rtvs.is_empty() && self.bound_dsv.is_none() {
                let Some(area) = derive_attachmentless_render_area(&self.scissors, &self.viewports)
                else {
                    self.record_err_for(
                        "BeginRenderPass",
                        Err(GpuError::InvalidArgument(
                            "attachment-less render pass requires a positive scissor or viewport area",
                        )),
                    );
                    return None;
                };
                let desc = RenderPassDesc::color(&[]).in_area(area);
                if let Err(e) = host.begin_render_pass(cmd, &desc) {
                    self.record_err_for("BeginRenderPass", Err(e));
                    return None;
                }
                if let Some(seg) = self.segments.last_mut() {
                    seg.has_recorded_work = true;
                }
                self.push_replay_op(ReplayOpRef::BeginRenderPass {
                    colors: &[],
                    depth: None,
                    area: Some(area),
                });
            } else {
                self.pass_colors_scratch.clear();
                self.pass_colors_scratch
                    .extend(self.bound_rtvs.iter().map(|&v| ColorAttachment::load(v)));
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
                let mut desc = RenderPassDesc::color(&self.pass_colors_scratch);
                if let Some(d) = depth {
                    desc = desc.with_depth(d);
                }
                desc.area = self.bound_common_area;
                if let Err(e) = host.begin_render_pass(cmd, &desc) {
                    self.record_err_for("BeginRenderPass", Err(e));
                    return None;
                }
                if let Some(seg) = self.segments.last_mut() {
                    seg.has_recorded_work = true;
                    self.replay_log.push(ReplayOpRef::BeginRenderPass {
                        colors: &self.pass_colors_scratch,
                        depth,
                        area: self.bound_common_area,
                    });
                }
            }
            self.in_pass = true;
            // Re-apply dynamic viewport/scissor state inside the newly opened render pass.
            if !self.viewports.is_empty() {
                let r = host.set_viewports(cmd, &self.viewports);
                if r.is_ok() {
                    self.push_current_viewports();
                } else {
                    self.record_err_for("RSSetViewports", r);
                }
            }
            if !self.scissors.is_empty() {
                let r = self.send_scissors(host, cmd);
                self.record_err_for("RSSetScissorRects", r);
            }
            self.replay_dynamic_om_state(host, cmd);
        }
        Some(cmd)
    }
}
