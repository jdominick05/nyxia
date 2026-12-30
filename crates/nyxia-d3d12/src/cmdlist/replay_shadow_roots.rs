//! Shadow-mode live root-descriptor tracking during command-list replay (`ReplayOp`).
//!
//! Partial root flushing emits `ReplayOp::SetRootDescriptor` / `SetMutatingRootDescriptor` only
//! when a parameter changes during recording. When a closed command list is replayed later under
//! a different `ShadowArena` ownership state (for example after `invalidate_cpu_range` or a
//! submit-time Loop 3 scan), an in-replay promotion (`SetMutatingRootDescriptor`,
//! `SetRootDescriptor` on a `Mixed` range, `FillBuffer`, `CopyBuffer`, `CopyTextureToBuffer`,
//! indirect buffer promotion, or a concurrent mutation) can change ownership of ranges already
//! bound to earlier, unchanged root descriptors on the same replayed segment.
//!
//! [`ReplayShadowRoots`] is instantiated only when `shadow_mode && sa.has_any()`, so non-shadow
//! replay pays zero overhead. Before each draw, dispatch, or `BeginRenderPass`, if
//! `sa.generation()` (`Ordering::Acquire`) differs from the pre-resolve snapshot recorded when
//! live descriptors were last synchronized (or an in-pass promotion was deferred and we are now
//! outside a render pass), it re-resolves every live root descriptor on the segment (promoting
//! outside a render pass to a bounded fixpoint when needed) and re-emits
//! `host.set_root_descriptor` only for parameters whose effective `(address, size)` changed.

use gantry_host_api::command::{CommandListKind, RootDescriptor};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, GpuError, GpuResult, GraphicsPipelineId, HostGpu,
};

use super::replay::restore_replay_indirect_chunk;
use super::shadow_arena::{PromoteMode, RangeClassification, ShadowArenaOwner, ShadowResolveError};

#[derive(Clone, Copy)]
struct LiveRootDesc {
    orig: RootDescriptor,
    is_mutating: bool,
    bound_address: u64,
    bound_size: u64,
}

/// Per-segment live root-descriptor state used by `replay_ops_timed` in `ShadowArena` mode.
pub(super) struct ReplayShadowRoots {
    active_gfx_pipeline: Option<GraphicsPipelineId>,
    active_compute_pipeline: Option<ComputePipelineId>,
    live: Vec<LiveRootDesc>,
    last_gen: u64,
    /// `true` when at least one live descriptor needed promotion while `in_pass == true` and
    /// therefore must be re-checked as soon as replay leaves the render pass.
    needs_out_of_pass_promote: bool,
}

impl ReplayShadowRoots {
    /// Create a tracker initialized to `initial_gen` (loaded with `Ordering::Acquire` at the
    /// start of segment replay).
    #[inline]
    pub(super) fn new(initial_gen: u64) -> Self {
        Self {
            active_gfx_pipeline: None,
            active_compute_pipeline: None,
            live: Vec::new(),
            last_gen: initial_gen,
            needs_out_of_pass_promote: false,
        }
    }

    /// Clear live descriptors when a different graphics pipeline is bound; recording always marks
    /// all root parameters dirty on a pipeline change and re-emits every still-valid binding.
    #[inline]
    pub(super) fn on_bind_graphics_pipeline(&mut self, pipe: GraphicsPipelineId) {
        if self.active_gfx_pipeline != Some(pipe) {
            self.active_gfx_pipeline = Some(pipe);
            self.live.clear();
            self.needs_out_of_pass_promote = false;
        }
    }

    /// Clear live descriptors when a different compute pipeline is bound; recording always marks
    /// all root parameters dirty on a pipeline change and re-emits every still-valid binding.
    #[inline]
    pub(super) fn on_bind_compute_pipeline(&mut self, pipe: ComputePipelineId) {
        if self.active_compute_pipeline != Some(pipe) {
            self.active_compute_pipeline = Some(pipe);
            self.live.clear();
            self.needs_out_of_pass_promote = false;
        }
    }

    /// Record the original descriptor and the effective `(bound_address, bound_size)` emitted to
    /// the host for `orig.parameter`.
    ///
    /// Deliberately leaves `self.last_gen` unadvanced so any promotion performed while binding
    /// this descriptor is observed by [`Self::sync_before_use`] for earlier, unchanged
    /// descriptors before the next draw or dispatch.
    pub(super) fn record_bound(
        &mut self,
        orig: RootDescriptor,
        is_mutating: bool,
        bound_address: u64,
        bound_size: u64,
        deferred_in_pass_promote: bool,
    ) {
        if deferred_in_pass_promote {
            self.needs_out_of_pass_promote = true;
        }
        let entry = LiveRootDesc {
            orig,
            is_mutating,
            bound_address,
            bound_size,
        };
        if let Some(existing) = self
            .live
            .iter_mut()
            .find(|e| e.orig.parameter == orig.parameter)
        {
            *existing = entry;
        } else {
            self.live.push(entry);
        }
    }

    /// Last `ShadowArenaOwner::generation()` snapshot synchronized onto `self.live`.
    #[inline]
    pub(super) fn last_gen(&self) -> u64 {
        self.last_gen
    }

    /// Ensure every live root descriptor on `cmd` agrees with `sa` when `sa.generation()`
    /// (`Ordering::Acquire`) has advanced since `self.last_gen` (or an in-pass promotion was
    /// deferred and replay is now outside a render pass).
    ///
    /// - When `!in_pass`: promotes any mutating (`!= AllShadow`) or `Mixed` live descriptor to a
    ///   bounded fixpoint (`live.len() + 1` passes), restoring any affected `indirect_chunks` to
    ///   `UnorderedAccess` before promotion and checking chunk boundaries before promoting.
    /// - When `in_pass`: never promotes and never emits barriers; only rebinds live descriptors
    ///   whose resolved `(address, size)` changed (never binding unpromoted `S_shadow` VRAM).
    /// - Records the pre-resolve `Acquire` snapshot in `self.last_gen` so concurrent generation
    ///   advances during synchronization remain visible to the next draw/dispatch.
    pub(super) fn sync_before_use(
        &mut self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        kind: CommandListKind,
        sa: &ShadowArenaOwner,
        in_pass: bool,
        indirect_chunks: &mut Vec<BufferId>,
    ) -> GpuResult<()> {
        let mut shadow_gen = sa.generation();
        if self.live.is_empty() {
            self.last_gen = shadow_gen;
            self.needs_out_of_pass_promote = false;
            return Ok(());
        }
        if shadow_gen == self.last_gen && (in_pass || !self.needs_out_of_pass_promote) {
            return Ok(());
        }

        let mut converged = true;
        if !in_pass {
            let max_passes = self.live.len().saturating_add(1);
            let mut to_promote: Vec<(BufferId, u64, u64, BufferId)> = Vec::new();
            for pass in 0..max_passes {
                to_promote.clear();
                for entry in &self.live {
                    let Some((slab_id, slab_off, slab)) = sa.find_by_slab_bda(entry.orig.address)
                    else {
                        continue;
                    };
                    let end = slab_off.saturating_add(entry.orig.size);
                    let class = slab.classify_range(slab_off, end);
                    let needs_promote = (entry.is_mutating
                        && class != RangeClassification::AllShadow)
                        || (!entry.is_mutating && class == RangeClassification::Mixed);
                    if needs_promote {
                        let chunk_buf = match slab.resolve_range(slab_off, entry.orig.size) {
                            Ok((_, _, chunk_buf)) => chunk_buf,
                            Err(ShadowResolveError::CrossesChunkBoundary) => {
                                return Err(GpuError::OutOfRange);
                            }
                            Err(_) => return Err(GpuError::InvalidHandle),
                        };
                        to_promote.push((slab_id, slab_off, entry.orig.size, chunk_buf));
                    }
                }
                if to_promote.is_empty() {
                    break;
                }
                if pass + 1 == max_passes {
                    converged = false;
                    break;
                }
                let mut any_promoted = false;
                for &(slab_id, slab_off, size, chunk_buf) in &to_promote {
                    restore_replay_indirect_chunk(host, cmd, indirect_chunks, chunk_buf)?;
                    any_promoted |= sa.promote_range_to_shadow(
                        host,
                        cmd,
                        kind,
                        slab_id,
                        slab_off,
                        size,
                        PromoteMode::ReadModifyWrite,
                    )?;
                }
                let post_gen = sa.generation();
                if !any_promoted && post_gen == shadow_gen {
                    break;
                }
                shadow_gen = post_gen;
            }
            // Snapshot `Acquire` generation AFTER all out-of-pass promotions and strictly BEFORE
            // resolving the final bindings below so any concurrent mutation during rebinding is
            // preserved for the next draw/dispatch.
            shadow_gen = sa.generation();
        }

        let mut deferred_in_pass = false;
        for entry in &mut self.live {
            let (eff_addr, eff_size, restore_chunk) =
                if let Some((_, slab_off, slab)) = sa.find_by_slab_bda(entry.orig.address) {
                    let end = slab_off.saturating_add(entry.orig.size);
                    let class = slab.classify_range(slab_off, end);
                    if class == RangeClassification::AllShadow {
                        match slab.resolve_range(slab_off, entry.orig.size) {
                            Ok((shadow_bda, _, chunk_buf)) => (
                                shadow_bda,
                                entry.orig.size,
                                (entry.is_mutating && !in_pass).then_some(chunk_buf),
                            ),
                            Err(ShadowResolveError::CrossesChunkBoundary) => {
                                return Err(GpuError::OutOfRange);
                            }
                            Err(_) => return Err(GpuError::InvalidHandle),
                        }
                    } else {
                        if in_pass && (entry.is_mutating || class == RangeClassification::Mixed) {
                            deferred_in_pass = true;
                        }
                        // Never bind unpromoted `S_shadow` VRAM (`#1072`).
                        (entry.orig.address, entry.orig.size, None)
                    }
                } else {
                    (entry.orig.address, entry.orig.size, None)
                };
            if let Some(chunk_buf) = restore_chunk
                && !indirect_chunks.is_empty()
            {
                restore_replay_indirect_chunk(host, cmd, indirect_chunks, chunk_buf)?;
            }
            if eff_addr != entry.bound_address || eff_size != entry.bound_size {
                host.set_root_descriptor(
                    cmd,
                    RootDescriptor {
                        parameter: entry.orig.parameter,
                        address: eff_addr,
                        size: eff_size,
                    },
                )?;
                entry.bound_address = eff_addr;
                entry.bound_size = eff_size;
            }
        }
        if in_pass {
            self.last_gen = shadow_gen;
            if deferred_in_pass {
                self.needs_out_of_pass_promote = true;
            }
        } else if converged {
            self.last_gen = shadow_gen;
            self.needs_out_of_pass_promote = false;
        }
        Ok(())
    }
}
