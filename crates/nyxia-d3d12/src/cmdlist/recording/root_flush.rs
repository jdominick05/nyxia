//! Lazy graphics/compute root flushing, shadow-arena preparation, VA-table binding, and BVH
//! traversal telemetry hooks on [`Recording`].

use crate::cmdlist::shadow_arena::ExtentSource;
use gantry_host_api::command::{CommandListKind, RootConstants};
use gantry_host_api::{BufferId, CommandListId, HostGpu};
use std::sync::Arc;

use super::{Recording, ReplayOp};

impl Recording {
    /// Promote shadowed graphics root UAVs and `Mixed` CBV/SRVs outside any render pass to a
    /// bounded fixpoint (`descriptors.len() + 1` passes) so a promotion by one root descriptor
    /// also validates and promotes overlapping graphics root descriptors before
    /// `flush_graphics_root_with_shadow` runs inside the render pass (`allow_in_band_promote = false`).
    fn promote_graphics_shadow_root_descriptors(
        &mut self,
        host: &dyn HostGpu,
        sa: &super::super::shadow_arena::ShadowArenaOwner,
        record_write_extents: bool,
    ) -> Result<(), &'static str> {
        let max_passes = self.graphics_root.descriptors.len().saturating_add(1);
        let mut root_promotions: Vec<(BufferId, u64, u64)> = Vec::new();
        let mut restore_indirect_chunks: Vec<BufferId> = Vec::new();
        for pass in 0..max_passes {
            root_promotions.clear();
            restore_indirect_chunks.clear();
            {
                let active_params = self
                    .graphics_root
                    .pso_params
                    .as_deref()
                    .map(Vec::as_slice)
                    .unwrap_or(&self.graphics_root.params);
                for (&param, &(address, size, buf_id_opt, _)) in &self.graphics_root.descriptors {
                    let Some(buf_id) = buf_id_opt else {
                        continue;
                    };
                    let Some(entry) = sa.get(buf_id) else {
                        continue;
                    };
                    let Some(slab_off) = address.checked_sub(entry.slab_host_bda) else {
                        return Err("invalid_shadow_offset");
                    };
                    let is_uav = matches!(
                        active_params.get(param as usize),
                        Some(crate::root_sig::RootParamMeta::Uav { .. })
                    ) || (param < 64
                        && (self.graphics_pso_mutating_root_param_mask & (1u64 << param)) != 0);
                    let end = slab_off.saturating_add(size);
                    let class = entry.classify_range(slab_off, end);
                    let needs_shadow = is_uav
                        || class != super::super::shadow_arena::RangeClassification::AllGuest;
                    if needs_shadow {
                        let chunk_buf = match entry.resolve_range(slab_off, size) {
                            Ok((_, _, chunk_buf)) => chunk_buf,
                            Err(
                                super::super::shadow_arena::ShadowResolveError::CrossesChunkBoundary,
                            ) => {
                                return Err("shadow_chunk_crossing");
                            }
                            Err(_) => return Err("invalid_shadow_offset"),
                        };
                        if is_uav
                            && self.is_shadow_chunk_in_indirect_state(chunk_buf)
                            && !restore_indirect_chunks.contains(&chunk_buf)
                        {
                            restore_indirect_chunks.push(chunk_buf);
                        }
                        if is_uav && pass == 0 && record_write_extents {
                            let unclamped = self
                                .graphics_root
                                .unclamped_uma_descriptors
                                .contains(&param);
                            sa.note_write_extent(
                                ExtentSource::GraphicsRoot,
                                buf_id,
                                slab_off,
                                (!unclamped).then_some(size),
                            );
                        }
                        if class != super::super::shadow_arena::RangeClassification::AllShadow {
                            root_promotions.push((buf_id, slab_off, size));
                        }
                    }
                }
            }

            if root_promotions.is_empty() && restore_indirect_chunks.is_empty() {
                break;
            }
            let has_promotions = !root_promotions.is_empty();
            if has_promotions && pass + 1 == max_passes {
                // Only reached under sustained concurrent CPU invalidations; restore any indirect
                // chunk required by UAVs and exit bounded.
                if !restore_indirect_chunks.is_empty() {
                    self.end_pass_if_active(host);
                    let Some(cmd) = self.ensure_segment_kind(host, CommandListKind::Graphics)
                    else {
                        return Err("ensure_segment_failed");
                    };
                    for &chunk_buf in &restore_indirect_chunks {
                        if let Err(e) =
                            self.restore_shadow_chunk_indirect_to_uav(host, cmd, chunk_buf)
                        {
                            let reason = crate::trace::classify_host_pipeline_error(&e);
                            self.record_err_for("ShadowRestoreIndirectChunks", Err(e));
                            return Err(reason);
                        }
                    }
                }
                break;
            }

            self.end_pass_if_active(host);
            let Some(cmd) = self.ensure_segment_kind(host, CommandListKind::Graphics) else {
                return Err("ensure_segment_failed");
            };
            if has_promotions {
                if let Err(e) = self.restore_shadow_indirect_chunks_to_uav(host, cmd) {
                    let reason = crate::trace::classify_host_pipeline_error(&e);
                    self.record_err_for("ShadowRestoreIndirectChunks", Err(e));
                    return Err(reason);
                }
            } else {
                for &chunk_buf in &restore_indirect_chunks {
                    if let Err(e) = self.restore_shadow_chunk_indirect_to_uav(host, cmd, chunk_buf)
                    {
                        let reason = crate::trace::classify_host_pipeline_error(&e);
                        self.record_err_for("ShadowRestoreIndirectChunks", Err(e));
                        return Err(reason);
                    }
                }
                break;
            }

            let pre_promote_gen = sa.generation();
            let mut any_promoted = false;
            for &(buf_id, slab_off, size) in &root_promotions {
                match sa.promote_range_to_shadow(
                    host,
                    cmd,
                    CommandListKind::Graphics,
                    buf_id,
                    slab_off,
                    size,
                    super::super::shadow_arena::PromoteMode::ReadModifyWrite,
                ) {
                    Ok(promoted) => any_promoted |= promoted,
                    Err(e) => {
                        let reason = crate::trace::classify_host_pipeline_error(&e);
                        self.record_err_for("ShadowPromoteGraphicsRoot", Err(e));
                        return Err(reason);
                    }
                }
            }
            if !any_promoted && sa.generation() == pre_promote_gen {
                break;
            }
        }
        Ok(())
    }

    /// Prepare `ShadowArena` state for a graphics/mesh draw strictly BEFORE opening a render pass
    /// (`#1066`):
    /// - Reconciles coherent zero-copy UMA CPU writes over active `Shadow` 4 KiB pages.
    /// - Promotes any shadowed graphics root UAV or `Mixed` root CBV/SRV gaps in-band outside any
    ///   render pass (ending an active pass only when an in-band copy/barrier is actually needed).
    /// - Reconciles bound graphics descriptor-table / bindless buffer views against
    ///   `SlabOwnershipMap`.
    /// - Resolves bound IA vertex/index buffers through `resolve_read_buffer`, re-binding them to
    ///   shadow chunks (or restoring live guest buffers after CPU invalidation) as needed.
    ///
    /// Zero-cost fast path when `!shadow_mode` or `!sa.has_any()`.
    pub(in crate::cmdlist) fn prepare_graphics_shadow_state(
        &mut self,
        host: &dyn HostGpu,
        shadow_arena: Option<&super::super::shadow_arena::ShadowArenaOwner>,
        shadow_mode: bool,
    ) -> Result<(), &'static str> {
        let Some(sa) = shadow_mode.then_some(shadow_arena).flatten() else {
            return Ok(());
        };
        if !sa.has_any() {
            return Ok(());
        }

        self.promote_graphics_shadow_root_descriptors(host, sa, true)?;

        // Check whether bound IA vertex/index buffers need shadow routing/re-binding using a
        // post-root-promotion, pre-IA-resolve `Acquire` snapshot so both root promotions and
        // concurrent generation bumps are never swallowed.
        let ia_gen = sa.generation();
        let ia_needs_check = self.last_ia_shadow_generation != ia_gen
            && (!self.vertex_buffers.is_empty() || self.index_buffer.is_some());
        let mut ia_needs_copy_outside_pass = false;
        if ia_needs_check {
            for (_, views) in &self.vertex_buffers {
                for vb in views {
                    if let Some(entry) = sa.get(vb.buffer)
                        && entry.classify_range(vb.offset, vb.offset.saturating_add(vb.size))
                            == super::super::shadow_arena::RangeClassification::Mixed
                    {
                        ia_needs_copy_outside_pass = true;
                    }
                }
            }
            if let Some(ib) = self.index_buffer
                && let Some(entry) = sa.get(ib.buffer)
                && entry.classify_range(ib.offset, ib.offset.saturating_add(ib.size))
                    == super::super::shadow_arena::RangeClassification::Mixed
            {
                ia_needs_copy_outside_pass = true;
            }
        }

        let needs_restore_all = ia_needs_copy_outside_pass
            || (!self.in_pass
                && !self.shadow_chunks_in_indirect_state.is_empty()
                && (!self.graphics_root.tables.is_empty()
                    || self.bound_cbv_srv_uav_heap.is_some()));
        if needs_restore_all {
            self.end_pass_if_active(host);
            let Some(cmd) = self.ensure_segment_kind(host, CommandListKind::Graphics) else {
                return Err("ensure_segment_failed");
            };
            if let Err(e) = self.restore_shadow_indirect_chunks_to_uav(host, cmd) {
                let reason = crate::trace::classify_host_pipeline_error(&e);
                self.record_err_for("ShadowRestoreIndirectChunks", Err(e));
                return Err(reason);
            }
        }
        // Descriptor-table and bindless `CBV_SRV_UAV` heap reconciliation for graphics is deferred
        // strictly to submission time (`ExecuteCommandLists`, `#1084`) so live GPU-visible heaps
        // are never mutated via unsynchronized CPU `write_descriptors` during recording and
        // active render passes are never split for heap patching.

        if ia_needs_check
            && let Some(cmd) = self.ensure_segment_kind(host, CommandListKind::Graphics)
        {
            let mut any_ia_shadow = false;
            let mut resolved_vbs: Vec<(u32, Vec<gantry_host_api::command::VertexBufferView>)> =
                Vec::new();
            let mut vb_changed = false;
            for (slot, views) in &self.vertex_buffers {
                let mut new_views = Vec::with_capacity(views.len());
                for vb in views {
                    match sa.resolve_read_buffer(
                        host,
                        cmd,
                        CommandListKind::Graphics,
                        vb.buffer,
                        vb.offset,
                        vb.size,
                    ) {
                        Ok(Some(resolved)) => {
                            any_ia_shadow |= resolved.is_shadow;
                            if resolved.is_shadow || self.ia_shadow_redirected {
                                vb_changed = true;
                            }
                            new_views.push(gantry_host_api::command::VertexBufferView {
                                buffer: resolved.buffer_id,
                                offset: resolved.offset,
                                stride: vb.stride,
                                size: vb.size,
                            });
                        }
                        Ok(None) => new_views.push(*vb),
                        Err(e) => {
                            let reason = crate::trace::classify_host_pipeline_error(&e);
                            self.record_err_for("ShadowResolveVertexBuffer", Err(e));
                            return Err(reason);
                        }
                    }
                }
                resolved_vbs.push((*slot, new_views));
            }
            if vb_changed {
                for (slot, views) in resolved_vbs {
                    if let Err(e) = host.set_vertex_buffers(cmd, slot, &views) {
                        let reason = crate::trace::classify_host_pipeline_error(&e);
                        self.record_err_for("IASetVertexBuffers", Err(e));
                        return Err(reason);
                    }
                }
            }
            if let Some(ib) = self.index_buffer {
                match sa.resolve_read_buffer(
                    host,
                    cmd,
                    CommandListKind::Graphics,
                    ib.buffer,
                    ib.offset,
                    ib.size,
                ) {
                    Ok(Some(resolved)) => {
                        any_ia_shadow |= resolved.is_shadow;
                        if resolved.is_shadow || self.ia_shadow_redirected {
                            let resolved_ib = gantry_host_api::command::IndexBufferView {
                                buffer: resolved.buffer_id,
                                offset: resolved.offset,
                                size: ib.size,
                                format: ib.format,
                            };
                            if let Err(e) = host.set_index_buffer(cmd, resolved_ib) {
                                let reason = crate::trace::classify_host_pipeline_error(&e);
                                self.record_err_for("IASetIndexBuffer", Err(e));
                                return Err(reason);
                            }
                        }
                    }
                    Ok(None) => {}
                    Err(e) => {
                        let reason = crate::trace::classify_host_pipeline_error(&e);
                        self.record_err_for("ShadowResolveIndexBuffer", Err(e));
                        return Err(reason);
                    }
                }
            }
            self.ia_shadow_redirected = any_ia_shadow;
            self.last_ia_shadow_generation = ia_gen;

            // If resolving a `Mixed` VB/IB promoted shadow pages overlapping a graphics root SRV,
            // promote the newly-`Mixed` root SRV outside the render pass before `ensure_pass_open`.
            if sa.generation() != ia_gen && !self.graphics_root.descriptors.is_empty() {
                self.promote_graphics_shadow_root_descriptors(host, sa, false)?;
            }
        }

        if sa.generation() != self.last_graphics_shadow_generation {
            self.graphics_root.mark_all_dirty();
        }
        Ok(())
    }

    #[cfg(test)]
    pub(in crate::cmdlist) fn flush_graphics_root(
        &mut self,
        host: &Arc<dyn HostGpu>,
        cmd: CommandListId,
    ) -> Result<(), &'static str> {
        self.flush_graphics_root_with_shadow(host, cmd, None, false)
    }

    pub(in crate::cmdlist) fn flush_graphics_root_with_shadow(
        &mut self,
        host: &Arc<dyn HostGpu>,
        cmd: CommandListId,
        shadow_arena: Option<&super::super::shadow_arena::ShadowArenaOwner>,
        shadow_mode: bool,
    ) -> Result<(), &'static str> {
        if self.graphics_pso.is_none() {
            return Err("no_graphics_pipeline");
        }
        let active_shadow = if shadow_mode { shadow_arena } else { None };
        let shadow_gen = active_shadow.map_or(0, |sa| sa.generation());
        if shadow_gen != self.last_graphics_shadow_generation {
            self.graphics_root.mark_all_dirty();
        }
        let needs_empty_check = self.graphics_root.has_emptied_slots_since_last_check();
        if !self.graphics_root.is_dirty() && !needs_empty_check {
            return Ok(());
        }
        let dirty = self.graphics_root.dirty;
        let pso_ordinal = if crate::trace::d3d12_trace_enabled() {
            self.bound_graphics_variant
                .and_then(|id| crate::frame_inspect::lookup_graphics_pso_ordinal(host, id))
        } else {
            None
        };
        let empty_epoch = if needs_empty_check {
            match self
                .graphics_root
                .ensure_unchanged_tables_written_if_emptied(&**host, "graphics", pso_ordinal, dirty)
            {
                Ok(epoch) => Some(epoch),
                Err(e) => {
                    let reason = crate::trace::classify_host_pipeline_error(&e);
                    self.record_err_for("FlushGraphicsRoot", Err(e));
                    return Err(reason);
                }
            }
        } else {
            None
        };
        if !self.graphics_root.is_dirty() {
            if let Some(epoch) = empty_epoch {
                self.graphics_root.last_empty_slot_epoch = epoch;
            }
            return Ok(());
        }
        let res = if let Some(seg) = self.segments.last_mut() {
            self.graphics_root.flush_dirty_with_bound_tables(
                &**host,
                cmd,
                CommandListKind::Graphics,
                "graphics",
                &mut seg.replay_ops,
                Some(&mut self.bound_table_ranges),
                pso_ordinal,
                active_shadow,
                0,
                false,
                dirty,
            )
        } else {
            let mut scratch = Vec::new();
            self.graphics_root.flush_dirty_with_bound_tables(
                &**host,
                cmd,
                CommandListKind::Graphics,
                "graphics",
                &mut scratch,
                Some(&mut self.bound_table_ranges),
                pso_ordinal,
                active_shadow,
                0,
                false,
                dirty,
            )
        };
        match res {
            Ok(()) => {
                if let Some(epoch) = empty_epoch {
                    self.graphics_root.last_empty_slot_epoch = epoch;
                }
                // Record the pre-flush `Acquire` snapshot (never a post-flush load) so any
                // concurrent `ShadowArena` generation advance during the flush stays visible to
                // the next draw.
                if self.last_graphics_shadow_generation != shadow_gen {
                    self.last_graphics_shadow_generation = shadow_gen;
                }
                Ok(())
            }
            Err(e) => {
                let reason = crate::trace::classify_host_pipeline_error(&e);
                self.record_err_for("FlushGraphicsRoot", Err(e));
                Err(reason)
            }
        }
    }

    /// Pre-validate and pre-promote shadowed compute root descriptors to a bounded fixpoint
    /// before emitting any host root-argument calls.
    ///
    /// - Any chunk-crossing descriptor in `dirty` fails closed (`Err("shadow_chunk_crossing")`)
    ///   before any promotion or host call runs.
    /// - Any promotion triggered by a dirty mutating/UAV or `Mixed` descriptor (or any concurrent
    ///   generation advance during promotion) expands `dirty` to all parameters and re-validates
    ///   and pre-promotes every live descriptor—including unchanged descriptors skipped by a
    ///   partial flush and descriptors that would have been visited earlier in `HashMap` order—
    ///   until ownership stabilizes (bounded at `descriptors.len() + 1` passes).
    /// - `*shadow_gen` is updated to the `Acquire` snapshot taken strictly BEFORE the final
    ///   host-binding pass so concurrent generation advances during host binding are never
    ///   swallowed.
    fn prepare_compute_shadow_root_descriptors(
        &mut self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        sa: &super::super::shadow_arena::ShadowArenaOwner,
        dirty: &mut super::RootDirtySet,
        shadow_gen: &mut u64,
    ) -> Result<(), &'static str> {
        let max_passes = self.compute_root.descriptors.len().saturating_add(1);
        let mut to_promote: Vec<(BufferId, u64, u64)> = Vec::new();
        for pass in 0..max_passes {
            to_promote.clear();
            {
                let active_params = self
                    .compute_root
                    .pso_params
                    .as_deref()
                    .map(Vec::as_slice)
                    .unwrap_or(&self.compute_root.params);
                for (&param, &(address, size, buf_id_opt, _)) in &self.compute_root.descriptors {
                    if !dirty.contains(param) {
                        continue;
                    }
                    let Some(buf_id) = buf_id_opt else {
                        continue;
                    };
                    let Some(entry) = sa.get(buf_id) else {
                        continue;
                    };
                    let Some(slab_off) = address.checked_sub(entry.slab_host_bda) else {
                        return Err("invalid_shadow_offset");
                    };
                    let is_uav = matches!(
                        active_params.get(param as usize),
                        Some(crate::root_sig::RootParamMeta::Uav { .. })
                    ) || (param < 64
                        && (self.compute_pso_mutating_root_param_mask & (1u64 << param)) != 0);
                    let end = slab_off.saturating_add(size);
                    let class = entry.classify_range(slab_off, end);
                    let needs_shadow = is_uav
                        || class != super::super::shadow_arena::RangeClassification::AllGuest;
                    if needs_shadow {
                        match entry.resolve_range(slab_off, size) {
                            Ok(_) => {}
                            Err(
                                super::super::shadow_arena::ShadowResolveError::CrossesChunkBoundary,
                            ) => {
                                return Err("shadow_chunk_crossing");
                            }
                            Err(_) => return Err("invalid_shadow_offset"),
                        }
                        if class != super::super::shadow_arena::RangeClassification::AllShadow {
                            to_promote.push((buf_id, slab_off, size));
                        }
                    }
                }
            }
            if to_promote.is_empty() || pass + 1 == max_passes {
                break;
            }
            let mut any_promoted = false;
            for &(buf_id, slab_off, size) in &to_promote {
                match sa.promote_range_to_shadow(
                    host,
                    cmd,
                    CommandListKind::Compute,
                    buf_id,
                    slab_off,
                    size,
                    super::super::shadow_arena::PromoteMode::ReadModifyWrite,
                ) {
                    Ok(promoted) => any_promoted |= promoted,
                    Err(e) => {
                        let reason = crate::trace::classify_host_pipeline_error(&e);
                        self.record_err_for("FlushComputeRoot", Err(e));
                        return Err(reason);
                    }
                }
            }
            let post_gen = sa.generation();
            if any_promoted || post_gen != *shadow_gen {
                self.compute_root.mark_all_dirty();
                *dirty = self.compute_root.dirty;
                *shadow_gen = post_gen;
            } else {
                break;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn flush_compute_root_pass(
        &mut self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        pso_ordinal: Option<u64>,
        active_shadow: Option<&super::super::shadow_arena::ShadowArenaOwner>,
        dirty: super::RootDirtySet,
        promoted_out: Option<&mut bool>,
    ) -> gantry_host_api::GpuResult<()> {
        if let Some(seg) = self.segments.last_mut() {
            let ops_start = seg.replay_ops.len();
            let res = self.compute_root.flush_dirty_with_bound_tables_inner(
                host,
                cmd,
                CommandListKind::Compute,
                "compute",
                &mut seg.replay_ops,
                Some(&mut self.bound_table_ranges),
                pso_ordinal,
                active_shadow,
                self.compute_pso_mutating_root_param_mask,
                true,
                dirty,
                promoted_out,
            );
            for op in &seg.replay_ops[ops_start..] {
                if let ReplayOp::SetRootDescriptor(desc)
                | ReplayOp::SetMutatingRootDescriptor(desc) = op
                {
                    self.segment_bound_descriptor_params.insert(desc.parameter);
                }
            }
            res
        } else {
            let mut scratch = Vec::new();
            let res = self.compute_root.flush_dirty_with_bound_tables_inner(
                host,
                cmd,
                CommandListKind::Compute,
                "compute",
                &mut scratch,
                Some(&mut self.bound_table_ranges),
                pso_ordinal,
                active_shadow,
                self.compute_pso_mutating_root_param_mask,
                true,
                dirty,
                promoted_out,
            );
            for op in &scratch {
                if let ReplayOp::SetRootDescriptor(desc)
                | ReplayOp::SetMutatingRootDescriptor(desc) = op
                {
                    self.segment_bound_descriptor_params.insert(desc.parameter);
                }
            }
            res
        }
    }

    pub(in crate::cmdlist) fn flush_compute_root(
        &mut self,
        host: &Arc<dyn HostGpu>,
        cmd: CommandListId,
        shadow_arena: Option<&super::super::shadow_arena::ShadowArenaOwner>,
        shadow_mode: bool,
    ) -> Result<(), &'static str> {
        if self.compute_pso.is_none() {
            return Err("no_compute_pipeline");
        }
        let active_shadow = if shadow_mode { shadow_arena } else { None };
        if let Some(sa) = active_shadow.filter(|sa| sa.has_any()) {
            if let Err(e) = self.restore_shadow_indirect_chunks_to_uav(&**host, cmd) {
                let reason = crate::trace::classify_host_pipeline_error(&e);
                self.record_err_for("ShadowRestoreIndirectChunks", Err(e));
                return Err(reason);
            }
            // Reconcile bound compute descriptor tables and bindless CBV/SRV/UAV heap against
            // live `SlabOwnershipMap` (promoting UAV & Mixed SRV slots in-band outside render pass).
            let mut heap_refs: Vec<Arc<crate::heap::HeapEntry>> = self
                .compute_root
                .tables
                .values()
                .map(|t| Arc::clone(&t.heap))
                .collect();
            if let Some(h) = self.bound_cbv_srv_uav_heap.as_ref() {
                heap_refs.push(Arc::clone(h));
            }
            if !heap_refs.is_empty()
                && let Err(e) = super::super::shadow_arena::reconcile_heaps_for_shadow(
                    &**host,
                    cmd,
                    CommandListKind::Compute,
                    heap_refs.iter().map(Arc::as_ref),
                    sa,
                )
            {
                let reason = crate::trace::classify_host_pipeline_error(&e);
                self.record_err_for("ShadowReconcileComputeTables", Err(e));
                return Err(reason);
            }
        }
        let mut shadow_gen = active_shadow.map_or(0, |sa| sa.generation());
        if shadow_gen != self.last_shadow_generation {
            self.compute_root.mark_all_dirty();
        }
        let needs_empty_check = self.compute_root.has_emptied_slots_since_last_check();
        if !self.compute_root.is_dirty() && !needs_empty_check {
            return Ok(());
        }
        let pso_ordinal = if crate::trace::d3d12_trace_enabled() {
            self.compute_pso
                .as_ref()
                .and_then(|p| crate::frame_inspect::lookup_compute_pso_ordinal(host, p.id()))
        } else {
            None
        };
        if !self.compute_root.is_dirty() {
            let empty_epoch = match self
                .compute_root
                .ensure_unchanged_tables_written_if_emptied(
                    &**host,
                    "compute",
                    pso_ordinal,
                    super::RootDirtySet::default(),
                ) {
                Ok(epoch) => epoch,
                Err(e) => {
                    let reason = crate::trace::classify_host_pipeline_error(&e);
                    self.record_err_for("FlushComputeRoot", Err(e));
                    return Err(reason);
                }
            };
            self.compute_root.last_empty_slot_epoch = empty_epoch;
            return Ok(());
        }

        let mut dirty = self.compute_root.dirty;
        let mut empty_epoch: Option<u64> = None;
        let mut retried = false;
        loop {
            if let Some(sa) = active_shadow.filter(|sa| sa.has_any()) {
                self.prepare_compute_shadow_root_descriptors(
                    &**host,
                    cmd,
                    sa,
                    &mut dirty,
                    &mut shadow_gen,
                )?;
            }
            if !retried && needs_empty_check {
                empty_epoch = match self
                    .compute_root
                    .ensure_unchanged_tables_written_if_emptied(
                        &**host,
                        "compute",
                        pso_ordinal,
                        dirty,
                    ) {
                    Ok(epoch) => Some(epoch),
                    Err(e) => {
                        let reason = crate::trace::classify_host_pipeline_error(&e);
                        self.record_err_for("FlushComputeRoot", Err(e));
                        return Err(reason);
                    }
                };
            }
            let mut promoted_in_flush = false;
            let res = self.flush_compute_root_pass(
                &**host,
                cmd,
                pso_ordinal,
                active_shadow,
                dirty,
                active_shadow.map(|_| &mut promoted_in_flush),
            );
            match res {
                Ok(()) => {
                    if promoted_in_flush {
                        // Only reachable if another thread invalidated a pre-promoted range
                        // between `prepare_compute_shadow_root_descriptors` and binding, forcing
                        // an in-band re-promotion inside `flush_dirty_with_bound_tables_inner`.
                        self.compute_root.mark_all_dirty();
                        if !retried {
                            retried = true;
                            dirty = self.compute_root.dirty;
                            shadow_gen = active_shadow.map_or(0, |sa| sa.generation());
                            continue;
                        }
                        // Bounded retry exhausted under sustained contention: leave `dirty = all`
                        // and keep `last_shadow_generation` at the pre-flush `shadow_gen`
                        // (`< sa.generation()`) so the next dispatch re-flushes.
                    }
                    if let Some(epoch) = empty_epoch {
                        self.compute_root.last_empty_slot_epoch = epoch;
                    }
                    // Record the pre-flush `Acquire` snapshot (never a post-flush load) so any
                    // concurrent `ShadowArena` generation advance during the flush stays visible
                    // to the next dispatch.
                    if self.last_shadow_generation != shadow_gen {
                        self.last_shadow_generation = shadow_gen;
                    }
                    return Ok(());
                }
                Err(e) => {
                    if promoted_in_flush {
                        self.compute_root.mark_all_dirty();
                    }
                    let reason = crate::trace::classify_host_pipeline_error(&e);
                    self.record_err_for("FlushComputeRoot", Err(e));
                    return Err(reason);
                }
            }
        }
    }

    /// Remember that the recorded segments use a VA table built at `shadow_generation`.
    pub(in crate::cmdlist) fn note_va_table_bound(&mut self, shadow_generation: u64) {
        let oldest = self
            .oldest_va_table_shadow_generation
            .map_or(shadow_generation, |g| g.min(shadow_generation));
        self.oldest_va_table_shadow_generation = Some(oldest);
    }

    /// Synchronize `#933`'s device-owned GPU VA->BDA table and bind the 8-dword private
    /// `VaTableHeader` push-constant payload for a `#934` VA-translated compute pipeline.
    ///
    /// When `shadow_safe` is `true` (`#1036`), binds the separately cached shadow-safe VA table
    /// snapshot that retains non-UMA device-local buffers and shadowed UMA slabs while omitting
    /// unshadowed host-imported UMA slabs so out-of-slab writes miss into `sink_sentinel`.
    ///
    /// Returns `Ok(())` immediately when the active compute PSO does not use VA translation.
    /// Fails closed when `va_owner` or `compute_pso_va_table_root_param` is missing or when the
    /// GPU table upload / root-constant push fails.
    pub(in crate::cmdlist) fn sync_and_bind_va_table_for_compute(
        &mut self,
        va_owner: Option<&Arc<super::super::va_table::GpuVaTableOwner>>,
        buffer_addrs: &super::super::uma::BufferAddressRegistry,
        host: &dyn HostGpu,
        cmd: CommandListId,
        shadow_safe: bool,
    ) -> Result<(), &'static str> {
        if !self.compute_pso_uses_va_translated_bda {
            return Ok(());
        }
        let (Some(va_owner), Some(va_param)) = (va_owner, self.compute_pso_va_table_root_param)
        else {
            return Err("missing_va_table_owner");
        };
        let current_gen = buffer_addrs.mutation_generation();
        let current_shadow_gen = va_owner.active_shadow_generation();
        let cached = if shadow_safe {
            self.last_shadow_safe_va_table_binding
        } else {
            self.last_va_table_binding
        };
        let binding = if let Some(last) = cached
            && last.mutation_generation == current_gen
            && last.shadow_generation == current_shadow_gen
        {
            last
        } else {
            let upload_res = if shadow_safe {
                va_owner.sync_shadow_safe_snapshot_with_copy(cmd, CommandListKind::Compute)
            } else {
                va_owner.sync_snapshot_with_copy(cmd, CommandListKind::Compute)
            };
            let upload = match upload_res {
                Ok(upload) => upload,
                Err(e) => {
                    let reason = crate::trace::classify_host_pipeline_error(&e);
                    self.record_err_for("SyncVaTable", Err(e));
                    return Err(reason);
                }
            };
            let binding = upload.binding;
            if upload.uploaded_new_version {
                self.pending_va_table_uploads.push(upload);
            }
            if shadow_safe {
                self.last_shadow_safe_va_table_binding = Some(binding);
            } else {
                self.last_va_table_binding = Some(binding);
            }
            binding
        };
        let state_key = (cmd, va_param, binding.header.version);
        if self.bound_va_table_state != Some(state_key) {
            let dwords = binding.header.to_shader_dwords();
            match host.set_root_constants(cmd, RootConstants::new(va_param, &dwords)) {
                Ok(()) => {
                    self.push_replay_op(ReplayOp::SetVaTableRootConstants {
                        parameter: va_param,
                        shadow_safe,
                    });
                    self.bound_va_table_state = Some(state_key);
                    self.note_va_table_bound(binding.shadow_generation);
                }
                Err(e) => {
                    let reason = crate::trace::classify_host_pipeline_error(&e);
                    self.record_err_for("BindVaTableRootConstants", Err(e));
                    return Err(reason);
                }
            }
        }
        Ok(())
    }

    /// Harvest candidate TLAS root guest VAs bound by an active software BVH traversal compute
    /// dispatch (`NYXIA_RT_DIAG_VALIDATE=1`, `#1067`), bounded at
    /// [`crate::rt_control::MAX_TRAVERSAL_ROOTS`].
    ///
    /// Scans bound compute root SRVs (`RootParamMeta::Srv`) and table-bound RTAS descriptor views
    /// (`Descriptor::Buffer(bv)` with `bv.address != 0 && bv.size == 0`, capped at 512 slots per
    /// dispatch). Strictly no-op when `!self.compute_pso_uses_bvh_software_traversal` or already
    /// at the per-list cap.
    pub(in crate::cmdlist) fn harvest_traversal_roots_for_validate(&mut self) {
        const MAX_TABLE_SLOTS_PER_DISPATCH: usize = 512;

        if !self.compute_pso_uses_bvh_software_traversal
            || self.recorded_traversal_roots.len() >= crate::rt_control::MAX_TRAVERSAL_ROOTS
        {
            return;
        }
        fn push_unique(
            roots: &mut Vec<u64>,
            va: u64,
            origin: crate::rt_control::TraversalRootOrigin,
            digest: Option<[u8; 32]>,
        ) {
            const MAX_CANONICAL_VA: u64 = 0x0001_0000_0000_0000;
            if va != 0
                && va < MAX_CANONICAL_VA
                && roots.len() < crate::rt_control::MAX_TRAVERSAL_ROOTS
                && !roots.contains(&va)
            {
                roots.push(va);
                crate::rt_control::record_traversal_root_origin(va, origin);
                if let Some(digest) = digest {
                    crate::rt_control::record_traversal_root_pso(va, digest);
                }
            }
        }

        let digest = self.compute_pso_shader_digest;

        // 1. Bound compute root SRVs (`RootParamMeta::Srv`).
        let params = self
            .compute_root
            .pso_params
            .as_deref()
            .unwrap_or(&self.compute_root.params);
        for (&param, &guest_va) in &self.compute_root.descriptor_guest_vas {
            if matches!(
                params.get(param as usize),
                Some(crate::root_sig::RootParamMeta::Srv { .. })
            ) {
                push_unique(
                    &mut self.recorded_traversal_roots,
                    guest_va,
                    crate::rt_control::TraversalRootOrigin::RootSrv,
                    digest,
                );
            }
        }

        // 2. Table-bound RTAS descriptor views (`Descriptor::Buffer(bv)` with `address != 0 && size == 0`,
        //    plus `#1066` `buffer_view_meta` entries marked `is_rtas`).
        let mut budget = MAX_TABLE_SLOTS_PER_DISPATCH;
        for bound in self.compute_root.tables.values() {
            if budget == 0
                || self.recorded_traversal_roots.len() >= crate::rt_control::MAX_TRAVERSAL_ROOTS
            {
                break;
            }
            if bound.heap.desc.ty != crate::types::D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV {
                continue;
            }
            {
                let slots = bound.heap.slots.read().unwrap_or_else(|p| p.into_inner());
                let cap = (bound.heap.desc.num_descriptors as usize).min(slots.len());
                for range in &bound.ranges {
                    if budget == 0
                        || self.recorded_traversal_roots.len()
                            >= crate::rt_control::MAX_TRAVERSAL_ROOTS
                    {
                        break;
                    }
                    let start = range.first as usize;
                    let end = start.saturating_add(range.count as usize).min(cap);
                    for slot in &slots[start..end] {
                        if budget == 0
                            || self.recorded_traversal_roots.len()
                                >= crate::rt_control::MAX_TRAVERSAL_ROOTS
                        {
                            break;
                        }
                        budget -= 1;
                        if let crate::heap::CpuDescriptorSlot::Shader(
                            gantry_host_api::descriptor::Descriptor::Buffer(bv),
                        ) = slot
                            && bv.address != 0
                            && bv.size == 0
                        {
                            push_unique(
                                &mut self.recorded_traversal_roots,
                                bv.address,
                                crate::rt_control::TraversalRootOrigin::TableRtas,
                                digest,
                            );
                        }
                    }
                }
            }
            if self.recorded_traversal_roots.len() < crate::rt_control::MAX_TRAVERSAL_ROOTS {
                let meta_map = bound
                    .heap
                    .buffer_view_meta
                    .read()
                    .unwrap_or_else(|p| p.into_inner());
                if !meta_map.is_empty() {
                    let mut rtas_slots: Vec<(u32, u64)> = Vec::new();
                    for range in &bound.ranges {
                        let start = range.first;
                        let end = start.saturating_add(range.count);
                        for (&slot_idx, meta) in meta_map.iter() {
                            if meta.is_rtas
                                && meta.guest_va != 0
                                && slot_idx >= start
                                && slot_idx < end
                            {
                                rtas_slots.push((slot_idx, meta.guest_va));
                            }
                        }
                    }
                    rtas_slots.sort_unstable_by_key(|&(slot_idx, _)| slot_idx);
                    for (_, va) in rtas_slots {
                        push_unique(
                            &mut self.recorded_traversal_roots,
                            va,
                            crate::rt_control::TraversalRootOrigin::TableRtas,
                            digest,
                        );
                    }
                }
            }
        }

        // 3. Bindless RTAS descriptor views recorded in the bound CBV/SRV/UAV heap's sparse
        //    `buffer_view_meta` (`meta.is_rtas == true`, `#1066`).
        if self.recorded_traversal_roots.len() < crate::rt_control::MAX_TRAVERSAL_ROOTS
            && let Some(heap) = self.bound_cbv_srv_uav_heap.as_ref()
            && heap.desc.ty == crate::types::D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        {
            let meta_map = heap
                .buffer_view_meta
                .read()
                .unwrap_or_else(|p| p.into_inner());
            if !meta_map.is_empty() {
                let mut rtas_slots: Vec<(u32, u64)> = meta_map
                    .iter()
                    .filter_map(|(&slot_idx, meta)| {
                        (meta.is_rtas && meta.guest_va != 0).then_some((slot_idx, meta.guest_va))
                    })
                    .collect();
                rtas_slots.sort_unstable_by_key(|&(slot_idx, _)| slot_idx);
                for (_, va) in rtas_slots {
                    push_unique(
                        &mut self.recorded_traversal_roots,
                        va,
                        crate::rt_control::TraversalRootOrigin::BindlessRtas,
                        digest,
                    );
                }
            }
        }
    }

    /// Inject the 64-bit counter-buffer BDA into the trailing 2-dword `#1019` `BvhTelemetry`
    /// root-constant slot for compute PSOs compiled with `BvhTelemetry::CountersAt`.
    ///
    /// Any compile-time vs dispatch-time mismatch or missing/unallocated buffer fails safe to
    /// writing BDA `0` (`[0, 0]`), which upstream Gantry treats as a strict no-op.
    pub(in crate::cmdlist) fn bind_bvh_telemetry_for_compute(
        &mut self,
        rt_control: &crate::rt_control::RtControlState,
        bvh_telemetry: Option<&Arc<crate::rt_control::BvhTelemetryBuffer>>,
        host: &dyn HostGpu,
        cmd: CommandListId,
    ) {
        let Some(telem_param) = self.compute_pso_bvh_telemetry_root_param else {
            return;
        };
        let bda = if rt_control.bvh_telemetry_enabled() {
            bvh_telemetry.map_or(0, |buf| buf.bda_if_allocated())
        } else {
            0
        };
        if bda != 0 {
            crate::rt_control::add_telemetry_shader(
                &mut self.telemetry_shaders,
                crate::rt_control::TelemetryShader {
                    digest: self.compute_pso_shader_digest,
                    bvh: self.compute_pso_uses_bvh_software_traversal,
                    calls: 1,
                },
            );
        }
        let dwords = [bda as u32, (bda >> 32) as u32];
        match host.set_root_constants(cmd, RootConstants::new(telem_param, &dwords)) {
            Ok(()) => {
                self.push_replay_op(ReplayOp::SetRootConstants {
                    parameter: telem_param,
                    data: dwords.to_vec(),
                });
            }
            Err(e) => {
                self.record_err_for("BindBvhTelemetryRootConstants", Err(e));
            }
        }
    }
}
