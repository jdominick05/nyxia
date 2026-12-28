//! Recording state retention, epoch tracking, root flushing, and segment/pass lifecycle.

use crate::cmdlist::shadow_arena::{LateWriteProbe, LateWriteSource, head16_hex, nonzero_bytes};
use crate::host_handle::{OwnedComputePipeline, OwnedDescriptorHeap, OwnedRootSignature};
use crate::pipeline::{GraphicsPipelineTemplate, UnavailablePsoInfo};
use crate::trace::PsoTraceStage;
use gantry_host_api::command::{
    Barrier, ColorAttachment, CommandListKind, DepthAttachment, LoadOp, Rect, RenderPassDesc,
    RootConstants, ScissorRect, StoreOp, Viewport,
};
use gantry_host_api::resource::ResourceState;
use gantry_host_api::{BufferId, CommandListId, DescriptorHeapId, GpuError, GpuResult, HostGpu};
use std::sync::Arc;

use super::{
    BoundGraphicsPso, BoundTable, COMPUTE_SEGMENT_MAX_DISPATCHES, InlineUploadBacking,
    InlineUploadBlock, PhaseRootState, Recording, ReplayOp, Segment,
};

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

/// Shared Xbox-only PSB-bitcast gate predicate (#730, #923).
///
/// Returns `Some(frame_inspect_reason)` when an Xbox draw or dispatch must be skipped:
/// - `uses_unguarded` -> `Some("unbounded_psb_bitcast")` (always fail closed).
/// - `uses_guarded_mutating && phase_root.has_unclamped_uma_root_descriptor()` ->
///   `Some("guarded_mutating_psb_unclamped_uma")` (fail closed while any bound root descriptor
///   exposes an unclamped UMA slab remainder).
/// - Otherwise `None` (admit).
#[inline]
pub(in crate::cmdlist) fn xbox_psb_bitcast_skip_reason(
    is_xbox: bool,
    uses_unguarded: bool,
    uses_guarded_mutating: bool,
    phase_root: &PhaseRootState,
) -> Option<&'static str> {
    if !is_xbox {
        return None;
    }
    if uses_unguarded {
        Some("unbounded_psb_bitcast")
    } else if uses_guarded_mutating && phase_root.has_unclamped_uma_root_descriptor() {
        Some("guarded_mutating_psb_unclamped_uma")
    } else {
        None
    }
}

/// Opt-in sibling diagnostic predicate for `NYXIA_DIAG_PSB_UMA_MODE=verified_extent` (`#1009`).
///
/// Leaves [`xbox_psb_bitcast_skip_reason`] 100% untouched for default [`DiagPsbUmaMode::Off`].
/// Returns `(skip_reason, admitted_via_verified_extent)`:
/// - `mode == Off` -> `(xbox_psb_bitcast_skip_reason(...), false)` (zero extra work).
/// - `!is_xbox` -> `(None, false)`.
/// - `uses_unguarded` -> `(Some("unbounded_psb_bitcast"), false)` (always fail closed).
/// - `uses_guarded_mutating && !phase_root.has_unclamped_uma_root_descriptor()` -> `(None, false)`.
/// - `uses_guarded_mutating && phase_root.has_unclamped_uma_root_descriptor()`:
///   admits (`(None, true)`) ONLY when `!mutating_unknown_root` AND every bit in
///   `mutating_root_param_mask` is bound in `phase_root.descriptors` AND either logically bounded
///   (`!unclamped_uma_descriptors.contains(&p)`) or clamped to a trustworthy logical extent
///   (`verified_bounded_descriptors.contains(&p)`). Any unbound, missing, or coarse param stays
///   fail-closed (`(Some("guarded_mutating_psb_unclamped_uma"), false)`).
#[allow(clippy::too_many_arguments)]
#[inline]
pub(in crate::cmdlist) fn diag_xbox_psb_bitcast_skip_reason(
    mode: crate::rt_control::DiagPsbUmaMode,
    is_xbox: bool,
    uses_unguarded: bool,
    uses_guarded_mutating: bool,
    mutating_root_param_mask: u64,
    mutating_unknown_root: bool,
    mutating_va_translated: bool,
    phase_root: &PhaseRootState,
) -> (Option<&'static str>, bool) {
    if mode == crate::rt_control::DiagPsbUmaMode::Off {
        return (
            xbox_psb_bitcast_skip_reason(
                is_xbox,
                uses_unguarded,
                uses_guarded_mutating,
                phase_root,
            ),
            false,
        );
    }
    if !is_xbox {
        return (None, false);
    }
    if uses_unguarded {
        return (Some("unbounded_psb_bitcast"), false);
    }
    if !uses_guarded_mutating || !phase_root.has_unclamped_uma_root_descriptor() {
        return (None, false);
    }
    // Graphics draws/dispatches stay strictly fail-closed in `shadow_arena` mode because
    // vertex/index paths are separate from the compute root path (`#1015`).
    if mode == crate::rt_control::DiagPsbUmaMode::ShadowArena {
        return (Some("guarded_mutating_psb_unclamped_uma"), false);
    }
    // `VerifiedExtent` stays fail-closed for both unknown and VA-translated mutating sinks.
    if mutating_unknown_root || mutating_va_translated {
        return (Some("guarded_mutating_psb_unclamped_uma"), false);
    }
    let mut rem = mutating_root_param_mask;
    while rem != 0 {
        let param = rem.trailing_zeros();
        rem &= rem - 1;
        if !phase_root.descriptors.contains_key(&param) {
            return (Some("guarded_mutating_psb_unclamped_uma"), false);
        }
        if phase_root.unclamped_uma_descriptors.contains(&param)
            && !phase_root.verified_bounded_descriptors.contains(&param)
        {
            return (Some("guarded_mutating_psb_unclamped_uma"), false);
        }
    }
    (None, true)
}

/// Dispatch-time context for scanning SPIR-V-proven indirect-VA root-descriptor task buffers
/// (`#1060`).
#[derive(Clone, Copy)]
pub(in crate::cmdlist) struct IndirectVaDispatchCtx<'a> {
    pub(in crate::cmdlist) descs: &'a [crate::pipeline::IndirectVaRootDesc],
    pub(in crate::cmdlist) gx: u32,
    pub(in crate::cmdlist) gy: u32,
    pub(in crate::cmdlist) gz: u32,
    pub(in crate::cmdlist) workgroup_size: [u32; 3],
    /// `true` for single-arg `ExecuteIndirect(Dispatch)` where `(gx, gy, gz)` is
    /// `(max_command_count, 0, 0)` and the GPU-supplied thread dimensions are unknown at record
    /// time.
    pub(in crate::cmdlist) is_indirect_dispatch: bool,
    pub(in crate::cmdlist) va_query: Option<&'a crate::exports::VirtualAllocationQueryCallback>,
    pub(in crate::cmdlist) memory_pinner: Option<&'a dyn crate::exports::GuestMemoryPinner>,
    /// The recording command list, absent for bare predicate evaluation (`#1147`).
    pub(in crate::cmdlist) owner: Option<IndirectVaOwner<'a>>,
}

/// Recording command list behind a dispatch (`#1147`). The caller holds its recording lock, which
/// keeps every inline upload chunk alive.
#[derive(Clone, Copy)]
pub(in crate::cmdlist) struct IndirectVaOwner<'a> {
    /// Identity of the command list; compared, never dereferenced.
    pub(in crate::cmdlist) list_key: usize,
    pub(in crate::cmdlist) inline_blocks: &'a [InlineUploadBlock],
}

/// Deferred GPU-written shadow ranges collected during compute admission and promoted in-band
/// (`ReadModifyWrite` gap fill + barrier) BEFORE root flush, VA-table sync, and dispatch (`#1066`).
#[derive(Default)]
pub(in crate::cmdlist) struct PendingShadowWrittenIntervals {
    bounded_host_ranges: Vec<(gantry_host_api::BufferId, u64, u64)>,
    slab_ranges: Vec<(gantry_host_api::BufferId, u64, u64)>,
}

impl PendingShadowWrittenIntervals {
    /// Promote every collected write range in-band onto `cmd` (`PromoteMode::ReadModifyWrite`)
    /// BEFORE `flush_compute_root` and `sync_and_bind_va_table_for_compute` so `F_va` sees
    /// `VA_ENTRY_FLAG_WRITE_PROTECTED` cleared on the promoted ranges and unpromoted `Guest` gaps
    /// are copied into `S_shadow` with a visibility barrier before dispatch (`#1066`).
    pub(in crate::cmdlist) fn promote_in_band(
        &self,
        host: &dyn HostGpu,
        cmd: CommandListId,
        cmd_kind: CommandListKind,
        shadow_arena: Option<&super::super::shadow_arena::ShadowArenaOwner>,
    ) -> GpuResult<()> {
        let Some(sa) = shadow_arena.filter(|sa| sa.has_any()) else {
            return Ok(());
        };
        let _ = sa.reconcile_coherent_cpu_writes();
        for &(slab_id, orig_addr, bound_size) in &self.bounded_host_ranges {
            let _ = sa.promote_host_addr_to_shadow(
                host,
                cmd,
                cmd_kind,
                slab_id,
                orig_addr,
                bound_size,
                super::super::shadow_arena::PromoteMode::ReadModifyWrite,
            )?;
        }
        for &(slab_id, slab_off, len) in &self.slab_ranges {
            let _ = sa.promote_range_to_shadow(
                host,
                cmd,
                cmd_kind,
                slab_id,
                slab_off,
                len,
                super::super::shadow_arena::PromoteMode::ReadModifyWrite,
            )?;
        }
        Ok(())
    }

    /// Compatibility no-op wrapper (ranges are now promoted in-band before dispatch).
    #[inline]
    pub(in crate::cmdlist) fn commit(
        self,
        _shadow_arena: Option<&super::super::shadow_arena::ShadowArenaOwner>,
        _anchors_enabled: bool,
    ) {
    }

    #[cfg(test)]
    pub(in crate::cmdlist) fn slab_ranges(&self) -> &[(gantry_host_api::BufferId, u64, u64)] {
        &self.slab_ranges
    }
}

/// Resolve the tightest trustworthy logical extent for a VA-translated write target
/// (`candidate_va`) strictly from [`super::super::uma::BufferAddressRegistry`] without calling
/// external HLE callbacks under `Recording` (`#1062`, `#1064`, `#1066`):
/// `resolve_placed_remaining` (intersected with `resolve_sparse_alias_remaining` if sparse) ->
/// `resolve_sparse_alias_remaining`.
#[inline]
fn resolve_va_write_logical_extent(
    buffer_addrs: &super::super::uma::BufferAddressRegistry,
    candidate_va: u64,
) -> Option<u64> {
    let placed_rem = buffer_addrs
        .resolve_placed_remaining(candidate_va)
        .filter(|&r| r > 0);
    let sparse_rem = buffer_addrs
        .resolve_sparse_alias_remaining(candidate_va)
        .filter(|&r| r > 0);
    match (placed_rem, sparse_rem) {
        (Some(p), Some(s)) => Some(p.min(s)),
        (Some(p), None) => Some(p),
        (None, Some(s)) => Some(s),
        (None, None) => None,
    }
}

/// Inspect `RootParamMeta::Uav` bindings on already-shadowed UMA slabs (skipping parameters in
/// `skip_param_mask` already handled by Loop 1) and collect their bound host ranges for in-band
/// `ReadModifyWrite` promotion without allocating new shadows (`#1062`, `#1064`, `#1066`).
fn collect_already_shadowed_uav_writes(
    active_params: &[crate::root_sig::RootParamMeta],
    phase_root: &PhaseRootState,
    shadow_arena: Option<&super::super::shadow_arena::ShadowArenaOwner>,
    skip_param_mask: u64,
    ordinary_uav_enabled: bool,
    bounded_host_ranges: &mut Vec<(gantry_host_api::BufferId, u64, u64)>,
) {
    if !ordinary_uav_enabled {
        return;
    }
    let Some(sa) = shadow_arena.filter(|sa| sa.has_any()) else {
        return;
    };
    if phase_root.uma_slab_descriptors.is_empty() {
        return;
    }
    for (idx, meta) in active_params.iter().enumerate() {
        if !matches!(meta, crate::root_sig::RootParamMeta::Uav { .. }) {
            continue;
        }
        let Ok(param) = u32::try_from(idx) else {
            continue;
        };
        if param < 64 && (skip_param_mask & (1u64 << param)) != 0 {
            continue;
        }
        if !phase_root.uma_slab_descriptors.contains(&param) {
            continue;
        }
        let Some(&(host_addr, size, Some(slab_id), _)) = phase_root.descriptors.get(&param) else {
            continue;
        };
        let Some(entry) = sa.get(slab_id) else {
            continue;
        };
        if !sa.has_current_shadow(slab_id) {
            continue;
        }
        let Some(slab_off) = host_addr.checked_sub(entry.slab_host_bda) else {
            continue;
        };
        let eff_len = size.min(entry.chunk_remaining(slab_off));
        if eff_len > 0 {
            bounded_host_ranges.push((slab_id, host_addr, eff_len));
        }
    }
}

/// Pure Phase-1 / Phase-2 admission decision for `NYXIA_DIAG_PSB_UMA_MODE=shadow_arena` compute
/// dispatches (`#1015`, `#1036`, `#1060`, `#1062`).
pub(in crate::cmdlist) enum DiagComputePsbDecision {
    /// Admit immediately (not guarded-mutating, already bounded, or trustworthy `verified_extent`).
    Admit {
        via_diag: bool,
        zero_unbound_params: Vec<u32>,
        use_shadow_safe_va_table: bool,
        pending_written: PendingShadowWrittenIntervals,
    },
    /// Admit via live GPU-only shadow arena; record the listed mutating root subranges for `#1016`
    /// and GPU-written slab intervals/anchors for `#1060`/`#1062`.
    AdmitShadow {
        /// `(slab_id, orig_host_addr, bound_size, is_bounded)` from Loop 1 mutating root descriptors.
        mutating_refs: Vec<(gantry_host_api::BufferId, u64, u64, bool)>,
        /// Deferred GPU-written intervals/anchors from Loop 2/3 and already-shadowed root UAVs.
        pending_written: PendingShadowWrittenIntervals,
        zero_unbound_params: Vec<u32>,
        use_shadow_safe_va_table: bool,
    },
    /// Release `rec`, ensure shadow buffer(s) exist for these slab `BufferId`s, then re-validate.
    NeedsShadows(Vec<gantry_host_api::BufferId>),
    /// Fail closed with the given `frame_inspect` skip reason.
    Skip(&'static str),
}

/// Admitted compute dispatch handle returned by [`admit_compute_psb_two_phase`].
pub(in crate::cmdlist) struct AdmittedComputePsb<'a> {
    pub(in crate::cmdlist) rec: std::sync::MutexGuard<'a, Recording>,
    /// Unbound optional mutating root-descriptor params (`Cbv`/`Srv`/`Uav`) that must see an
    /// all-zero host push-constant slot (`address = 0, size = 0`) before dispatch (`#1036`).
    pub(in crate::cmdlist) zero_unbound_params: Vec<u32>,
    /// When `true` in `ShadowArena` mode, bind the shadow-safe VA table excluding unshadowed
    /// host-imported UMA slabs (`#1036`).
    pub(in crate::cmdlist) use_shadow_safe_va_table: bool,
    /// Pending GPU-written intervals to commit strictly after the dispatch succeeds (`#1060`).
    pub(in crate::cmdlist) pending_written: PendingShadowWrittenIntervals,
    /// `true` when this dispatch was admitted via [`DiagComputePsbDecision::AdmitShadow`] (`#1064`).
    pub(in crate::cmdlist) admitted_via_shadow: bool,
}

/// Evaluate the pure `shadow_arena` compute admission predicate under `rec` without allocating
/// buffers or emitting host commands (`#1015`, `#1036`, `#1058`, `#1060`, `#1062`, `#1064`,
/// `#1075`).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(in crate::cmdlist) fn diag_compute_psb_shadow_decision(
    is_xbox: bool,
    uses_unguarded: bool,
    uses_guarded_mutating: bool,
    mutating_root_param_mask: u64,
    mutating_unknown_root: bool,
    mutating_va_translated: bool,
    mutating_root_const_va_pairs: &[crate::pipeline::RootConstVaPair],
    indirect_ctx: Option<IndirectVaDispatchCtx<'_>>,
    shadow_loop3_enabled: bool,
    shadow_ordinary_uav_enabled: bool,
    phase_root: &PhaseRootState,
    shadow_arena: Option<&super::super::shadow_arena::ShadowArenaOwner>,
) -> DiagComputePsbDecision {
    diag_compute_psb_shadow_decision_with_rebar_and_shifted(
        is_xbox,
        uses_unguarded,
        uses_guarded_mutating,
        mutating_root_param_mask,
        mutating_unknown_root,
        mutating_va_translated,
        mutating_root_const_va_pairs,
        &[],
        indirect_ctx,
        shadow_loop3_enabled,
        shadow_ordinary_uav_enabled,
        phase_root,
        shadow_arena,
    )
    .0
}

/// Same as [`diag_compute_psb_shadow_decision`], also taking proven single-dword shifted 40-bit
/// root-constant VAs (`#1135`).
#[allow(clippy::too_many_arguments)]
pub(in crate::cmdlist) fn diag_compute_psb_shadow_decision_with_shifted(
    is_xbox: bool,
    uses_unguarded: bool,
    uses_guarded_mutating: bool,
    mutating_root_param_mask: u64,
    mutating_unknown_root: bool,
    mutating_va_translated: bool,
    mutating_root_const_va_pairs: &[crate::pipeline::RootConstVaPair],
    mutating_root_const_shifted_vas: &[crate::pipeline::RootConstShiftedVa],
    indirect_ctx: Option<IndirectVaDispatchCtx<'_>>,
    shadow_loop3_enabled: bool,
    shadow_ordinary_uav_enabled: bool,
    phase_root: &PhaseRootState,
    shadow_arena: Option<&super::super::shadow_arena::ShadowArenaOwner>,
) -> DiagComputePsbDecision {
    diag_compute_psb_shadow_decision_with_rebar_and_shifted(
        is_xbox,
        uses_unguarded,
        uses_guarded_mutating,
        mutating_root_param_mask,
        mutating_unknown_root,
        mutating_va_translated,
        mutating_root_const_va_pairs,
        mutating_root_const_shifted_vas,
        indirect_ctx,
        shadow_loop3_enabled,
        shadow_ordinary_uav_enabled,
        phase_root,
        shadow_arena,
    )
    .0
}

/// Same as [`diag_compute_psb_shadow_decision`], also returning the number of ReBAR-coherent
/// `ShadowArena` bypasses observed during admission (`#1075`).
#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(in crate::cmdlist) fn diag_compute_psb_shadow_decision_with_rebar(
    is_xbox: bool,
    uses_unguarded: bool,
    uses_guarded_mutating: bool,
    mutating_root_param_mask: u64,
    mutating_unknown_root: bool,
    mutating_va_translated: bool,
    mutating_root_const_va_pairs: &[crate::pipeline::RootConstVaPair],
    indirect_ctx: Option<IndirectVaDispatchCtx<'_>>,
    shadow_loop3_enabled: bool,
    shadow_ordinary_uav_enabled: bool,
    phase_root: &PhaseRootState,
    shadow_arena: Option<&super::super::shadow_arena::ShadowArenaOwner>,
) -> (DiagComputePsbDecision, u64) {
    diag_compute_psb_shadow_decision_with_rebar_and_shifted(
        is_xbox,
        uses_unguarded,
        uses_guarded_mutating,
        mutating_root_param_mask,
        mutating_unknown_root,
        mutating_va_translated,
        mutating_root_const_va_pairs,
        &[],
        indirect_ctx,
        shadow_loop3_enabled,
        shadow_ordinary_uav_enabled,
        phase_root,
        shadow_arena,
    )
}

/// Same as [`diag_compute_psb_shadow_decision_with_rebar`], also resolving proven single-dword
/// shifted 40-bit root-constant VAs (`#1135`) in Loop 2.
#[allow(clippy::too_many_arguments)]
pub(in crate::cmdlist) fn diag_compute_psb_shadow_decision_with_rebar_and_shifted(
    is_xbox: bool,
    uses_unguarded: bool,
    uses_guarded_mutating: bool,
    mutating_root_param_mask: u64,
    mutating_unknown_root: bool,
    mutating_va_translated: bool,
    mutating_root_const_va_pairs: &[crate::pipeline::RootConstVaPair],
    mutating_root_const_shifted_vas: &[crate::pipeline::RootConstShiftedVa],
    indirect_ctx: Option<IndirectVaDispatchCtx<'_>>,
    shadow_loop3_enabled: bool,
    shadow_ordinary_uav_enabled: bool,
    phase_root: &PhaseRootState,
    shadow_arena: Option<&super::super::shadow_arena::ShadowArenaOwner>,
) -> (DiagComputePsbDecision, u64) {
    const MIN_CANDIDATE_GUEST_VA: u64 = 0x1_0000;
    const MAX_CANDIDATE_GUEST_VA_EXCLUSIVE: u64 = 1u64 << 48;
    const MAX_INDIRECT_VA_TASKS: u64 = 4096;
    const MAX_INDIRECT_VA_SLABS_PER_DISPATCH: usize = 64;
    const MAX_INDIRECT_WRITTEN_RANGES: usize = 4096;

    if !is_xbox {
        return (
            DiagComputePsbDecision::Admit {
                via_diag: false,
                zero_unbound_params: Vec::new(),
                use_shadow_safe_va_table: false,
                pending_written: PendingShadowWrittenIntervals::default(),
            },
            0,
        );
    }
    if uses_unguarded {
        return (DiagComputePsbDecision::Skip("unbounded_psb_bitcast"), 0);
    }
    let active_params = phase_root
        .pso_params
        .as_deref()
        .map(Vec::as_slice)
        .unwrap_or(&phase_root.params);
    let has_unclamped_uma = phase_root.has_unclamped_uma_root_descriptor();
    let has_uma_slab = phase_root.has_uma_slab_root_descriptor();
    let require_shadow_safe_va = mutating_va_translated;
    if !uses_guarded_mutating && !require_shadow_safe_va {
        let mut bounded_host_ranges = Vec::new();
        collect_already_shadowed_uav_writes(
            active_params,
            phase_root,
            shadow_arena,
            0,
            shadow_ordinary_uav_enabled,
            &mut bounded_host_ranges,
        );
        return (
            DiagComputePsbDecision::Admit {
                via_diag: false,
                zero_unbound_params: Vec::new(),
                use_shadow_safe_va_table: false,
                pending_written: PendingShadowWrittenIntervals {
                    bounded_host_ranges,
                    slab_ranges: Vec::new(),
                },
            },
            0,
        );
    }
    if (has_uma_slab || require_shadow_safe_va) && mutating_unknown_root {
        return (
            DiagComputePsbDecision::Skip("guarded_mutating_psb_unclamped_uma"),
            0,
        );
    }
    let mut missing_shadows: Vec<gantry_host_api::BufferId> = Vec::new();
    let mut mutating_refs: Vec<(gantry_host_api::BufferId, u64, u64, bool)> = Vec::new();
    let mut written_slab_ranges: Vec<(gantry_host_api::BufferId, u64, u64)> = Vec::new();
    let mut shadow_only_slabs: Vec<gantry_host_api::BufferId> = Vec::new();
    let mut zero_unbound_params: Vec<u32> = Vec::new();
    let mut rebar_bypasses: u64 = 0;
    // Loop 1: route EVERY mutating UMA-slab root descriptor (`sparse_alias`, `xmem_alloc`,
    // `xmem_mapping`, `virtual_region`, AND `ImportedUmaSlab`-backed placed buffers) into
    // `ShadowArenaOwner` so `ShadowArena` mode never writes directly to live guest memory (`#1050`).
    // ReBAR-coherent descriptors (`is_rebar_coherent == true, is_uma_slab == false`) bypass
    // `ShadowArena` completely while keeping bounds validation intact (`#1075`).
    let mut rem = mutating_root_param_mask;
    while rem != 0 {
        let param = rem.trailing_zeros();
        rem &= rem - 1;
        let Some(&(host_addr, size, buf_id_opt, _)) = phase_root.descriptors.get(&param) else {
            let is_root_desc = active_params.get(param as usize).is_some_and(|p| {
                matches!(
                    p,
                    crate::root_sig::RootParamMeta::Cbv { .. }
                        | crate::root_sig::RootParamMeta::Srv { .. }
                        | crate::root_sig::RootParamMeta::Uav { .. }
                )
            });
            if !is_root_desc {
                return (
                    DiagComputePsbDecision::Skip("guarded_mutating_psb_unclamped_uma"),
                    rebar_bypasses,
                );
            }
            zero_unbound_params.push(param);
            continue;
        };
        if phase_root.rebar_coherent_descriptors.contains(&param) {
            if size == 0 {
                return (
                    DiagComputePsbDecision::Skip("guarded_mutating_psb_unclamped_uma"),
                    rebar_bypasses,
                );
            }
            let Some(buf_id) = buf_id_opt else {
                return (
                    DiagComputePsbDecision::Skip("guarded_mutating_psb_unclamped_uma"),
                    rebar_bypasses,
                );
            };
            let Some(sa) = shadow_arena else {
                return (
                    DiagComputePsbDecision::Skip("guarded_mutating_psb_unclamped_uma"),
                    rebar_bypasses,
                );
            };
            let valid_rebar_bounds =
                sa.buffer_addrs()
                    .lookup_backing_by_id(buf_id)
                    .is_some_and(|raw| {
                        let base_bda = if raw.rebar_gpu_bda != 0 {
                            raw.rebar_gpu_bda
                        } else {
                            sa.host_buffer_address(buf_id).unwrap_or(0)
                        };
                        raw.is_rebar_coherent
                            && base_bda != 0
                            && host_addr >= base_bda
                            && host_addr
                                .checked_sub(base_bda)
                                .and_then(|off| off.checked_add(size))
                                .is_some_and(|end| end <= raw.size)
                    });
            if !valid_rebar_bounds {
                return (
                    DiagComputePsbDecision::Skip("guarded_mutating_psb_unclamped_uma"),
                    rebar_bypasses,
                );
            }
            rebar_bypasses = rebar_bypasses.saturating_add(1);
            continue;
        }
        if phase_root.uma_slab_descriptors.contains(&param) {
            let Some(slab_id) = buf_id_opt else {
                return (
                    DiagComputePsbDecision::Skip("guarded_mutating_psb_unclamped_uma"),
                    rebar_bypasses,
                );
            };
            let Some(sa) = shadow_arena else {
                return (
                    DiagComputePsbDecision::Skip("guarded_mutating_psb_unclamped_uma"),
                    rebar_bypasses,
                );
            };
            if !sa.has_current_shadow(slab_id) {
                if !missing_shadows.contains(&slab_id) {
                    missing_shadows.push(slab_id);
                }
                continue;
            }
            // Only true placed buffers (`!unclamped_uma_descriptors.contains(&param)`) mark a
            // full interval in `written_intervals`; coarse `verified_bounded_descriptors`
            // (`sparse_alias`/`XMem*`) record exact-base anchors instead (`#1064`).
            let is_placed_bounded = !phase_root.unclamped_uma_descriptors.contains(&param);
            match sa.resolve_root_descriptor(slab_id, host_addr, size) {
                Ok(_) => mutating_refs.push((slab_id, host_addr, size, is_placed_bounded)),
                Err(super::super::shadow_arena::ShadowResolveError::CrossesChunkBoundary) => {
                    return (
                        DiagComputePsbDecision::Skip("shadow_chunk_crossing"),
                        rebar_bypasses,
                    );
                }
                Err(_) => {
                    return (
                        DiagComputePsbDecision::Skip("guarded_mutating_psb_unclamped_uma"),
                        rebar_bypasses,
                    );
                }
            }
        }
    }
    // Loop 2 (`#1058`, `#1060`, `#1135`): for verified VA-translated mutating writes
    // (`require_shadow_safe_va`), resolve ONLY the SPIR-V-proven `mutating_root_const_va_pairs`
    // `(lo, hi)` root-constant slots and single-dword shifted 40-bit `mutating_root_const_shifted_vas`
    // (`va >> shift_bits`) as 64-bit guest VAs (`0x1_0000 .. (1 << 48)`) against
    // `BufferAddressRegistry` (resolving `sparse_aliases` too) and shadow any matching live
    // `is_uma_slab` backing buffer so `build_va_table_snapshot_with_overrides` clears
    // `VA_ENTRY_FLAG_WRITE_PROTECTED` on its GPU-only shadow chunks before dispatch. Read-only
    // root-constant VA pairs/shifted VAs (`is_write == false`), adjacent non-pointer scalar pairs,
    // and read-only SRV/CBV UMA root descriptors stay unshadowed and readable under
    // `VA_ENTRY_FLAG_WRITE_PROTECTED` (`#1051`, `#1058`, `#1135`).
    if require_shadow_safe_va
        && (!mutating_root_const_va_pairs.is_empty() || !mutating_root_const_shifted_vas.is_empty())
        && !phase_root.constants.is_empty()
        && let Some(sa) = shadow_arena
    {
        let buffer_addrs = sa.buffer_addrs();
        let mut resolve_candidate_va = |candidate_va: u64| {
            if !(MIN_CANDIDATE_GUEST_VA..MAX_CANDIDATE_GUEST_VA_EXCLUSIVE).contains(&candidate_va) {
                return;
            }
            let Some((slab_id, slab_off)) = buffer_addrs.resolve_uma_slab_for_va(candidate_va)
            else {
                if buffer_addrs.is_rebar_va(candidate_va) {
                    rebar_bypasses = rebar_bypasses.saturating_add(1);
                }
                return;
            };
            if !sa.has_current_shadow(slab_id) {
                if !missing_shadows.contains(&slab_id) {
                    missing_shadows.push(slab_id);
                }
            } else {
                if !shadow_only_slabs.contains(&slab_id) {
                    shadow_only_slabs.push(slab_id);
                }
                if missing_shadows.is_empty()
                    && let Some(entry) = sa.get(slab_id)
                {
                    let chunk_rem = entry.chunk_remaining(slab_off);
                    let bound = resolve_va_write_logical_extent(buffer_addrs, candidate_va)
                        .map_or(chunk_rem, |r| r.min(chunk_rem));
                    if bound > 0 {
                        written_slab_ranges.push((slab_id, slab_off, bound));
                    }
                }
            }
        };
        for pair in mutating_root_const_va_pairs {
            let Some(lo) = phase_root
                .constants
                .get(&pair.lo_param)
                .and_then(|words| words.get(pair.lo_dword as usize))
            else {
                continue;
            };
            let Some(hi) = phase_root
                .constants
                .get(&pair.hi_param)
                .and_then(|words| words.get(pair.hi_dword as usize))
            else {
                continue;
            };
            let candidate_va = u64::from(*lo) | (u64::from(*hi) << 32);
            resolve_candidate_va(candidate_va);
        }
        for entry in mutating_root_const_shifted_vas {
            if !(1..=24).contains(&entry.shift_bits) {
                continue;
            }
            let Some(word) = phase_root
                .constants
                .get(&entry.param)
                .and_then(|words| words.get(entry.dword as usize))
            else {
                continue;
            };
            let Some(candidate_va) = u64::from(*word).checked_shl(u32::from(entry.shift_bits))
            else {
                continue;
            };
            resolve_candidate_va(candidate_va);
        }
    }
    // Loop 3 (`#1060`, `#1062`, `#1145`): for SPIR-V-proven indirect-VA root-descriptor task buffers,
    // safely read up to a bounded task count from each proven root descriptor and shadow any live
    // `is_uma_slab` destination VAs. Sources, newest first (`#1147`): the CPU shadow of a mapped
    // committed `Upload` buffer (newer than its host buffer until submit, and tried first because
    // a host BDA may numerically collide with a committed guest VA); CPU-readable guest memory
    // (pinned when a `GuestMemoryPinner` is wired, committed readability verified before reading
    // any byte); the CPU memory of this list's inline upload chunk; and a live host-visible
    // buffer read.
    // Gated by `NYXIA_DIAG_SHADOW_LOOP3` (default `true`) for clean A/B isolation.
    if require_shadow_safe_va
        && shadow_loop3_enabled
        && let Some(ictx) = indirect_ctx
        && !ictx.descs.is_empty()
        && ictx.gx > 0
        && (ictx.is_indirect_dispatch || (ictx.gy > 0 && ictx.gz > 0))
        && let Some(sa) = shadow_arena
    {
        enum TaskBytes {
            GuestRam {
                base_ptr: usize,
                tasks: u64,
                scan_len: usize,
                guest_base_va: u64,
                _pin: Option<Box<dyn crate::exports::GuestMemoryPin>>,
            },
            Copied {
                source: LateWriteSource,
                bytes: Vec<u8>,
                tasks: u64,
                buf_id: gantry_host_api::BufferId,
            },
        }
        let diag_validate =
            crate::rt_control::rt_diag_validate_env_enabled() || sa.loop3_diag_forced();
        const LOOP3_DIAG_LIMIT: u32 = 24;
        static LOOP3_DIAG_ANOMALY_COUNT: std::sync::atomic::AtomicU32 =
            std::sync::atomic::AtomicU32::new(0);
        static LOOP3_DIAG_SUCCESS_COUNT: std::sync::atomic::AtomicU32 =
            std::sync::atomic::AtomicU32::new(0);
        let claim_loop3_anomaly = || -> Option<u32> {
            if !diag_validate {
                return None;
            }
            if LOOP3_DIAG_ANOMALY_COUNT.load(std::sync::atomic::Ordering::Relaxed)
                >= LOOP3_DIAG_LIMIT
            {
                return None;
            }
            let prev = LOOP3_DIAG_ANOMALY_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            (prev < LOOP3_DIAG_LIMIT).then_some(prev + 1)
        };
        let claim_loop3_success = || -> Option<u32> {
            if !diag_validate {
                return None;
            }
            if LOOP3_DIAG_SUCCESS_COUNT.load(std::sync::atomic::Ordering::Relaxed)
                >= LOOP3_DIAG_LIMIT
            {
                return None;
            }
            let prev = LOOP3_DIAG_SUCCESS_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            (prev < LOOP3_DIAG_LIMIT).then_some(prev + 1)
        };
        let buffer_addrs = sa.buffer_addrs();
        let thread_task_cap = if ictx.is_indirect_dispatch {
            // Single-arg `ExecuteIndirect(Dispatch)` carries `(max_command_count, 0, 0)` because
            // the GPU-written dispatch grid is unknown at record time; scan up to the defensive
            // task cap clamped by `bound_size / stride` and the readable prefix / buffer size.
            MAX_INDIRECT_VA_TASKS
        } else {
            let wg_threads = u64::from(ictx.workgroup_size[0].max(1))
                .saturating_mul(u64::from(ictx.workgroup_size[1].max(1)))
                .saturating_mul(u64::from(ictx.workgroup_size[2].max(1)));
            u64::from(ictx.gx)
                .saturating_mul(u64::from(ictx.gy))
                .saturating_mul(u64::from(ictx.gz))
                .saturating_mul(wg_threads)
                .min(MAX_INDIRECT_VA_TASKS)
        };
        let mut seen_indirect_slabs: Vec<gantry_host_api::BufferId> = Vec::new();
        let mut idx = 0usize;
        while idx < ictx.descs.len() {
            let desc_param = ictx.descs[idx].desc_param;
            let stride_bytes = ictx.descs[idx].stride_bytes;
            let group_start = idx;
            while idx < ictx.descs.len()
                && ictx.descs[idx].desc_param == desc_param
                && ictx.descs[idx].stride_bytes == stride_bytes
            {
                idx += 1;
            }
            let group = &ictx.descs[group_start..idx];
            let stride = u64::from(stride_bytes);
            if stride < 8 {
                continue;
            }
            let Some(&(host_addr, bound_size, buf_id_opt, extent_meta)) =
                phase_root.descriptors.get(&desc_param)
            else {
                if let Some(occ) = claim_loop3_anomaly() {
                    eprintln!(
                        "[nyxia-rt-validate] loop3_diag occ={occ} desc_param={desc_param} stride={stride_bytes} indirect={} bail=missing_desc",
                        ictx.is_indirect_dispatch,
                    );
                }
                continue;
            };
            let max_tasks = thread_task_cap.min(bound_size / stride);
            if max_tasks == 0 {
                if let Some(occ) = claim_loop3_anomaly() {
                    eprintln!(
                        "[nyxia-rt-validate] loop3_diag occ={occ} desc_param={desc_param} stride={stride_bytes} indirect={} bail=zero_tasks bound_size={bound_size} thread_cap={thread_task_cap} gx={} gy={} gz={} wg={}x{}x{}",
                        ictx.is_indirect_dispatch,
                        ictx.gx,
                        ictx.gy,
                        ictx.gz,
                        ictx.workgroup_size[0],
                        ictx.workgroup_size[1],
                        ictx.workgroup_size[2],
                    );
                }
                continue;
            }
            let Some(want_bytes) = max_tasks.checked_mul(stride) else {
                continue;
            };
            let primary_va = phase_root
                .descriptor_guest_vas
                .get(&desc_param)
                .copied()
                .filter(|&va| va != 0)
                .or_else(|| extent_meta.map(|m| m.guest_va).filter(|&va| va != 0));
            let fallback_va = buf_id_opt.and_then(|buf_id| {
                let raw = buffer_addrs.lookup_backing_by_id(buf_id)?;
                let buf_bda = sa.host_buffer_address(buf_id)?;
                let off = host_addr.checked_sub(buf_bda)?;
                raw.base.checked_add(off)
            });
            let mut task_data: Option<TaskBytes> = buf_id_opt.and_then(|buf_id| {
                let len = sa.cpu_shadow_len(buf_id)?;
                let off = host_addr.checked_sub(sa.host_buffer_address(buf_id)?)?;
                let avail = len.checked_sub(off)?.min(bound_size);
                let tasks = (avail / stride).min(max_tasks);
                if tasks == 0 {
                    return None;
                }
                let bytes = sa.read_cpu_shadow_bytes(buf_id, off, tasks.checked_mul(stride)?)?;
                Some(TaskBytes::Copied {
                    source: LateWriteSource::CpuShadow {
                        id: buf_id,
                        offset: off,
                    },
                    bytes,
                    tasks,
                    buf_id,
                })
            });
            let mut guest_pin_denied = false;
            if task_data.is_none()
                && let Some(query) = ictx.va_query
            {
                for cand in [primary_va, fallback_va].into_iter().flatten() {
                    let prefix =
                        crate::resource::committed_readable_prefix_len(query, cand, want_bytes)
                            as u64;
                    let tasks = (prefix / stride).min(max_tasks);
                    if tasks == 0 {
                        continue;
                    }
                    let scan_bytes = tasks * stride;
                    let (Ok(cand_ptr), Ok(scan_len)) =
                        (usize::try_from(cand), usize::try_from(scan_bytes))
                    else {
                        continue;
                    };
                    // Pin before re-verifying committed readability when a `GuestMemoryPinner` is
                    // wired so a concurrent guest `VirtualFree` cannot unmap the task buffer mid-read.
                    let pin = if let Some(pinner) = ictx.memory_pinner {
                        match pinner.pin_readable(cand_ptr, scan_len) {
                            Some(p) => Some(p),
                            None => {
                                guest_pin_denied = true;
                                continue;
                            }
                        }
                    } else {
                        None
                    };
                    if crate::resource::is_committed_readable_guest_range(query, cand, scan_bytes) {
                        task_data = Some(TaskBytes::GuestRam {
                            base_ptr: cand_ptr,
                            tasks,
                            scan_len,
                            guest_base_va: cand,
                            _pin: pin,
                        });
                        break;
                    }
                }
            }
            let inline_block = buf_id_opt.and_then(|buf_id| {
                ictx.owner?
                    .inline_blocks
                    .iter()
                    .find(|block| block.buf_id == buf_id)
            });
            if task_data.is_none()
                && let Some(block) = inline_block
            {
                task_data = (|| {
                    let buf_id = block.buf_id;
                    let off = host_addr.checked_sub(sa.host_buffer_address(buf_id)?)?;
                    let avail = block.usable_size.checked_sub(off)?.min(bound_size);
                    let tasks = (avail / stride).min(max_tasks);
                    if tasks == 0 {
                        return None;
                    }
                    let bytes = block.copy_cpu_bytes(off, tasks.checked_mul(stride)?)?;
                    Some(TaskBytes::Copied {
                        source: LateWriteSource::InlineCpu {
                            id: buf_id,
                            offset: off,
                        },
                        bytes,
                        tasks,
                        buf_id,
                    })
                })();
            }
            if task_data.is_none()
                && let Some(buf_id) = buf_id_opt
                && !(guest_pin_denied
                    && buffer_addrs
                        .lookup_backing_by_id(buf_id)
                        .is_some_and(|raw| raw.is_uma_slab))
            {
                task_data = (|| {
                    let buf_bda = sa.host_buffer_address(buf_id)?;
                    let off = host_addr.checked_sub(buf_bda)?;
                    let avail = sa
                        .host_buffer_size(buf_id)?
                        .checked_sub(off)?
                        .min(bound_size);
                    let tasks = (avail / stride).min(max_tasks);
                    if tasks == 0 {
                        return None;
                    }
                    let scan_bytes = tasks.checked_mul(stride)?;
                    let bytes = sa.read_host_visible_buffer_bytes(buf_id, off, scan_bytes)?;
                    Some(TaskBytes::Copied {
                        source: LateWriteSource::HostBuf {
                            id: buf_id,
                            offset: off,
                        },
                        bytes,
                        tasks,
                        buf_id,
                    })
                })();
            }
            let Some(task_data) = task_data else {
                if let Some(occ) = claim_loop3_anomaly() {
                    eprintln!(
                        "[nyxia-rt-validate] loop3_diag occ={occ} desc_param={desc_param} stride={stride_bytes} indirect={} bail=unreadable has_va_query={} primary_va_nz={} fallback_va_nz={} bound_size={bound_size} max_tasks={max_tasks}",
                        ictx.is_indirect_dispatch,
                        ictx.va_query.is_some(),
                        primary_va.is_some_and(|va| va != 0),
                        fallback_va.is_some_and(|va| va != 0),
                    );
                }
                continue;
            };
            let stride_usize = stride_bytes as usize;
            let (src_label, clamped_tasks, scan_len, shadowed_task_buf) = match &task_data {
                TaskBytes::GuestRam {
                    tasks,
                    scan_len,
                    guest_base_va,
                    ..
                } => {
                    let shadowed = diag_validate
                        && buf_id_opt
                            .filter(|&id| sa.has_current_shadow(id))
                            .or_else(|| {
                                buffer_addrs
                                    .resolve_uma_slab_for_va(*guest_base_va)
                                    .map(|(id, _)| id)
                                    .filter(|&id| sa.has_current_shadow(id))
                            })
                            .is_some();
                    ("guest_ram", *tasks, *scan_len, shadowed)
                }
                TaskBytes::Copied {
                    source,
                    bytes,
                    tasks,
                    buf_id,
                } => (
                    source.label(),
                    *tasks,
                    bytes.len(),
                    diag_validate && sa.has_current_shadow(*buf_id),
                ),
            };
            let task_cap_hit = diag_validate && clamped_tasks >= MAX_INDIRECT_VA_TASKS;
            let mut valid_vas: usize = 0;
            let mut uma_hits: usize = 0;
            let mut rebar_hits: usize = 0;
            let mut promoted_ranges: usize = 0;
            let mut slab_cap_hit = false;
            let mut range_cap_hit = false;
            for task_idx in 0..(clamped_tasks as usize) {
                let task_base = task_idx * stride_usize;
                for desc in group {
                    let field_off = desc.va_field_offset as usize;
                    if field_off.saturating_add(8) > stride_usize
                        || task_base.saturating_add(field_off).saturating_add(8) > scan_len
                    {
                        continue;
                    }
                    let raw_bytes: [u8; 8] = match &task_data {
                        TaskBytes::GuestRam { base_ptr, .. } => {
                            // SAFETY: `is_committed_readable_guest_range` (re-verified under `_pin`
                            // when a `GuestMemoryPinner` is present) confirmed that
                            // `[guest_base_va .. guest_base_va + scan_len)` is committed,
                            // CPU-readable, and bounded by `isize::MAX`, and
                            // `task_base + field_off + 8 <= scan_len`.
                            unsafe {
                                ((base_ptr + task_base + field_off) as *const [u8; 8])
                                    .read_unaligned()
                            }
                        }
                        TaskBytes::Copied { bytes, .. } => {
                            let start = task_base + field_off;
                            let Ok(arr) = <[u8; 8]>::try_from(&bytes[start..start + 8]) else {
                                continue;
                            };
                            arr
                        }
                    };
                    let candidate_va = u64::from_le_bytes(raw_bytes);
                    if !(MIN_CANDIDATE_GUEST_VA..MAX_CANDIDATE_GUEST_VA_EXCLUSIVE)
                        .contains(&candidate_va)
                    {
                        continue;
                    }
                    if diag_validate {
                        valid_vas = valid_vas.saturating_add(1);
                    }
                    let Some((slab_id, slab_off)) =
                        buffer_addrs.resolve_uma_slab_for_va(candidate_va)
                    else {
                        if buffer_addrs.is_rebar_va(candidate_va) {
                            rebar_bypasses = rebar_bypasses.saturating_add(1);
                            if diag_validate {
                                rebar_hits = rebar_hits.saturating_add(1);
                            }
                        }
                        continue;
                    };
                    if diag_validate {
                        uma_hits = uma_hits.saturating_add(1);
                    }
                    if !seen_indirect_slabs.contains(&slab_id) {
                        if seen_indirect_slabs.len() >= MAX_INDIRECT_VA_SLABS_PER_DISPATCH {
                            if diag_validate {
                                slab_cap_hit = true;
                            }
                            continue;
                        }
                        seen_indirect_slabs.push(slab_id);
                    }
                    if !sa.has_current_shadow(slab_id) {
                        if !missing_shadows.contains(&slab_id) {
                            missing_shadows.push(slab_id);
                        }
                    } else {
                        if !shadow_only_slabs.contains(&slab_id) {
                            shadow_only_slabs.push(slab_id);
                        }
                        if missing_shadows.is_empty() {
                            if written_slab_ranges.len() >= MAX_INDIRECT_WRITTEN_RANGES {
                                if diag_validate {
                                    range_cap_hit = true;
                                }
                            } else if let Some(entry) = sa.get(slab_id) {
                                let chunk_rem = entry.chunk_remaining(slab_off);
                                let bound =
                                    resolve_va_write_logical_extent(buffer_addrs, candidate_va)
                                        .map_or(chunk_rem, |r| r.min(chunk_rem));
                                if bound > 0 {
                                    written_slab_ranges.push((slab_id, slab_off, bound));
                                    if diag_validate {
                                        promoted_ranges = promoted_ranges.saturating_add(1);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            // Diagnostics only (`#1147`): show what was scanned when no field held a VA, and
            // queue the range for a submit-time rescan. Neither affects the decision.
            let mut zero_detail = String::new();
            if diag_validate && valid_vas == 0 {
                let (source, scanned) = match &task_data {
                    TaskBytes::GuestRam {
                        base_ptr,
                        scan_len,
                        guest_base_va,
                        ..
                    } => {
                        // SAFETY: the same verified, pinned `[base_ptr .. base_ptr + scan_len)`
                        // range as the field reads above.
                        let bytes = unsafe {
                            std::slice::from_raw_parts(*base_ptr as *const u8, *scan_len)
                        };
                        let source = LateWriteSource::GuestRam { va: *guest_base_va };
                        (source, std::borrow::Cow::Borrowed(bytes))
                    }
                    TaskBytes::Copied { source, bytes, .. } => {
                        (*source, std::borrow::Cow::Borrowed(bytes.as_slice()))
                    }
                };
                zero_detail = format!(
                    " head16={} nz_bytes={}",
                    head16_hex(&scanned),
                    nonzero_bytes(&scanned)
                );
                if let Some(owner) = ictx.owner {
                    sa.queue_late_write_probe(LateWriteProbe {
                        list_key: owner.list_key,
                        source,
                        scan_len: scan_len as u64,
                        stride: stride_usize,
                        field_offsets: group.iter().map(|d| d.va_field_offset as usize).collect(),
                        va_range: (MIN_CANDIDATE_GUEST_VA, MAX_CANDIDATE_GUEST_VA_EXCLUSIVE),
                    });
                }
            }
            let is_anomaly = shadowed_task_buf
                || task_cap_hit
                || slab_cap_hit
                || range_cap_hit
                || valid_vas == 0
                || (uma_hits > 0 && promoted_ranges == 0 && missing_shadows.is_empty());
            let occ_opt = if is_anomaly {
                claim_loop3_anomaly()
            } else {
                claim_loop3_success()
            };
            if let Some(occ) = occ_opt {
                // `inline_*` chunks have a CPU-pointer VA; `gva_eq_bda` marks a D3D12 resource.
                let bind = match inline_block.map(|block| &block.backing) {
                    Some(InlineUploadBacking::Imported { .. }) => "inline_imported",
                    Some(InlineUploadBacking::GuestVaSync { .. }) => "inline_guest_va_sync",
                    Some(InlineUploadBacking::HostUploadFallback { .. }) => "inline_fallback",
                    None if buf_id_opt.is_some_and(|id| sa.cpu_shadows().contains(id)) => {
                        "resource_shadow"
                    }
                    None => "other",
                };
                let gva_eq_bda = primary_va == Some(host_addr);
                eprintln!(
                    "[nyxia-rt-validate] loop3_diag kind={} src={src_label} occ={occ} desc_param={desc_param} stride={stride_bytes} indirect={} tasks={clamped_tasks} bound_size={bound_size} thread_cap={thread_task_cap} valid_vas={valid_vas} uma_hits={uma_hits} rebar_hits={rebar_hits} shadowed_task_buf={shadowed_task_buf} task_cap_hit={task_cap_hit} slab_cap_hit={slab_cap_hit} range_cap_hit={range_cap_hit} slabs={} promoted_ranges={promoted_ranges} ranges={} missing_shadows={} gx={} gy={} gz={} wg={}x{}x{} bind={bind} gva_eq_bda={gva_eq_bda}{zero_detail}",
                    if is_anomaly { "anomaly" } else { "ok" },
                    ictx.is_indirect_dispatch,
                    seen_indirect_slabs.len(),
                    written_slab_ranges.len(),
                    missing_shadows.len(),
                    ictx.gx,
                    ictx.gy,
                    ictx.gz,
                    ictx.workgroup_size[0],
                    ictx.workgroup_size[1],
                    ictx.workgroup_size[2],
                );
            }
        }
    }
    if !missing_shadows.is_empty() {
        return (
            DiagComputePsbDecision::NeedsShadows(missing_shadows),
            rebar_bypasses,
        );
    }
    let mut uav_bounded_host_ranges = Vec::new();
    collect_already_shadowed_uav_writes(
        active_params,
        phase_root,
        shadow_arena,
        mutating_root_param_mask,
        shadow_ordinary_uav_enabled,
        &mut uav_bounded_host_ranges,
    );
    let pending_written = PendingShadowWrittenIntervals {
        bounded_host_ranges: uav_bounded_host_ranges,
        slab_ranges: written_slab_ranges,
    };
    let decision = if mutating_refs.is_empty() && shadow_only_slabs.is_empty() {
        DiagComputePsbDecision::Admit {
            via_diag: has_unclamped_uma,
            zero_unbound_params,
            use_shadow_safe_va_table: require_shadow_safe_va,
            pending_written,
        }
    } else {
        DiagComputePsbDecision::AdmitShadow {
            mutating_refs,
            pending_written,
            zero_unbound_params,
            use_shadow_safe_va_table: require_shadow_safe_va,
        }
    };
    (decision, rebar_bypasses)
}

/// Rescan due Loop 3 late-write probes for the lists about to be submitted and print the
/// results (`#1147`). Diagnostics only; call before upload flushing.
///
/// # Safety
///
/// Every non-null pointer in `command_lists` must be a live `ID3D12GraphicsCommandList`, and the
/// caller must hold no recording lock.
pub(crate) unsafe fn recheck_loop3_late_writes(
    sa: &crate::cmdlist::ShadowArenaOwner,
    command_lists: &[*mut std::ffi::c_void],
) {
    let lists: Vec<&crate::cmdlist::ID3D12GraphicsCommandList> = command_lists
        .iter()
        // SAFETY: Caller guarantees each non-null pointer is a live command list.
        .filter_map(|&ptr| unsafe { crate::cmdlist::ID3D12GraphicsCommandList::from_raw(ptr) })
        .collect();
    let keys: Vec<usize> = lists
        .iter()
        .map(|&list| std::ptr::from_ref(list) as usize)
        .collect();
    let lines = sa.recheck_late_writes(&keys, |key, buf_id, offset, len| {
        let list = lists
            .iter()
            .find(|&&list| std::ptr::from_ref(list) as usize == key)?;
        let rec = list
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        rec.inline_upload_blocks
            .iter()
            .find(|block| block.buf_id == buf_id)?
            .copy_cpu_bytes(offset, len)
    });
    for line in lines {
        eprintln!("{line}");
    }
}

/// Two-phase compute PSB-bitcast admission guard shared by `Dispatch`/`DispatchX` and
/// `ExecuteIndirect(Dispatch)` (`#923`, `#1009`, `#1015`, `#1036`).
///
/// Returns `Some(admitted)` when the dispatch is admitted (holding the recording mutex), or `None`
/// when skipped (counters, trace, and optional `frame_inspect` skip event already recorded).
#[allow(clippy::too_many_arguments)]
pub(in crate::cmdlist) fn admit_compute_psb_two_phase<'a>(
    obj: &'a crate::cmdlist::ID3D12GraphicsCommandList,
    mut rec: std::sync::MutexGuard<'a, Recording>,
    mode: crate::rt_control::DiagPsbUmaMode,
    gx: u32,
    gy: u32,
    gz: u32,
    is_indirect_dispatch: bool,
) -> Option<AdmittedComputePsb<'a>> {
    if mode != crate::rt_control::DiagPsbUmaMode::ShadowArena {
        let Some(reason) = rec.eval_compute_psb_bitcast_skip_reason(mode) else {
            return Some(AdmittedComputePsb {
                rec,
                zero_unbound_params: Vec::new(),
                use_shadow_safe_va_table: false,
                pending_written: PendingShadowWrittenIntervals::default(),
                admitted_via_shadow: false,
            });
        };
        record_compute_psb_skip(obj, rec, reason, gx, gy, gz);
        return None;
    }

    let sa = obj.state.shadow_arena();
    let loop3_enabled = obj.state.rt_control.diag_shadow_loop3_enabled();
    let ordinary_uav_enabled = obj.state.rt_control.diag_shadow_ordinary_uav_enabled();
    let has_indirect = loop3_enabled && !rec.compute_pso_mutating_indirect_va_descs.is_empty();
    let va_query = has_indirect
        .then(|| obj.state.virtual_allocation_query())
        .flatten();
    let memory_pinner = has_indirect.then(|| obj.state.memory_pinner()).flatten();
    let indirect_ctx = has_indirect.then(|| IndirectVaDispatchCtx {
        descs: &rec.compute_pso_mutating_indirect_va_descs,
        gx,
        gy,
        gz,
        workgroup_size: rec.compute_workgroup_size,
        is_indirect_dispatch,
        va_query: va_query.as_ref(),
        memory_pinner: memory_pinner.as_deref(),
        owner: Some(IndirectVaOwner {
            list_key: std::ptr::from_ref(obj) as usize,
            inline_blocks: &rec.inline_upload_blocks,
        }),
    });
    let (decision, rebar_bypasses) = diag_compute_psb_shadow_decision_with_rebar_and_shifted(
        rec.is_xbox,
        rec.compute_pso_uses_unguarded_psb_bitcast,
        rec.compute_pso_uses_guarded_mutating_psb_bitcast,
        rec.compute_pso_mutating_root_param_mask,
        rec.compute_pso_mutating_unknown_root,
        rec.compute_pso_mutating_va_translated,
        &rec.compute_pso_mutating_root_const_va_pairs,
        &rec.compute_pso_mutating_root_const_shifted_vas,
        indirect_ctx,
        loop3_enabled,
        ordinary_uav_enabled,
        &rec.compute_root,
        sa.map(Arc::as_ref),
    );
    // Defer bypass telemetry on `NeedsShadows` so the Phase 1 dry-run and Phase 2 re-validation
    // never double-count the same dispatch.
    if !matches!(decision, DiagComputePsbDecision::NeedsShadows(_))
        && rebar_bypasses > 0
        && let Some(sa) = sa
    {
        sa.rebar_telemetry().record_shadow_bypass(rebar_bypasses);
    }
    match decision {
        DiagComputePsbDecision::Admit {
            via_diag,
            zero_unbound_params,
            use_shadow_safe_va_table,
            pending_written,
        } => {
            if via_diag {
                rec.diag_psb_uma_admitted_in_list = true;
                crate::trace::record_diag_psb_uma_admitted();
            }
            if obj.state.rt_control.diag_validate_enabled()
                && rec.compute_pso_uses_va_translated_bda
                && !rec.compute_pso_uses_bvh_software_traversal
                && let Some(sa) = sa
            {
                record_rt_builder_ranges_on_arena(sa, &[], &pending_written);
            }
            Some(AdmittedComputePsb {
                rec,
                zero_unbound_params,
                use_shadow_safe_va_table,
                pending_written,
                admitted_via_shadow: false,
            })
        }
        DiagComputePsbDecision::AdmitShadow {
            mutating_refs,
            mut pending_written,
            zero_unbound_params,
            use_shadow_safe_va_table,
        } => {
            rec.diag_psb_uma_admitted_in_list = true;
            crate::trace::record_diag_psb_uma_admitted();
            crate::trace::record_diag_shadow_admitted();
            if let Some(sa) = sa {
                let record_per_list = obj.state.rt_control.diag_validate_enabled();
                let is_rt_va_builder = rec.compute_pso_uses_va_translated_bda
                    && !rec.compute_pso_uses_bvh_software_traversal;
                if record_per_list && is_rt_va_builder {
                    record_rt_builder_ranges_on_arena(sa, &mutating_refs, &pending_written);
                }
                for (slab_id, orig_addr, bound_size, _is_bounded) in mutating_refs {
                    pending_written
                        .bounded_host_ranges
                        .push((slab_id, orig_addr, bound_size));
                    if let Some(sub) =
                        sa.record_and_resolve_mutating_subrange(slab_id, orig_addr, bound_size)
                        && record_per_list
                    {
                        record_subrange_on_list(&mut rec, sub);
                    }
                }
            }
            Some(AdmittedComputePsb {
                rec,
                zero_unbound_params,
                use_shadow_safe_va_table,
                pending_written,
                admitted_via_shadow: true,
            })
        }
        DiagComputePsbDecision::Skip(reason) => {
            if matches!(
                reason,
                "guarded_mutating_psb_unclamped_uma" | "shadow_chunk_crossing"
            ) {
                crate::trace::record_diag_psb_uma_rejected_unknown();
            }
            record_compute_psb_skip(obj, rec, reason, gx, gy, gz);
            None
        }
        DiagComputePsbDecision::NeedsShadows(slab_ids) => {
            let Some(sa) = sa else {
                crate::trace::record_diag_psb_uma_rejected_unknown();
                record_compute_psb_skip(obj, rec, "guarded_mutating_psb_unclamped_uma", gx, gy, gz);
                return None;
            };
            // Drop `rec` strictly before allocating shadow buffers, submitting immediate copy
            // fills, and waiting on the copy fence (`#1046`).
            drop(rec);
            for slab_id in slab_ids {
                if sa.ensure_shadow(slab_id).is_err() {
                    let rec = obj
                        .state
                        .recording
                        .lock()
                        .unwrap_or_else(|p| p.into_inner());
                    crate::trace::record_diag_psb_uma_rejected_unknown();
                    record_compute_psb_skip(
                        obj,
                        rec,
                        "guarded_mutating_psb_unclamped_uma",
                        gx,
                        gy,
                        gz,
                    );
                    return None;
                }
            }
            let mut rec = obj
                .state
                .recording
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if rec.closed {
                crate::trace::record_compute_dispatch_rejected();
                crate::trace::trace_cmdlist_dispatch_rejected("closed");
                return None;
            }
            if rec.compute_pso.is_none() {
                crate::trace::record_compute_dispatch_rejected();
                crate::trace::trace_cmdlist_dispatch_rejected("no_compute_pipeline");
                return None;
            }
            let has_indirect_p2 =
                loop3_enabled && !rec.compute_pso_mutating_indirect_va_descs.is_empty();
            let va_query_p2 = va_query.or_else(|| {
                has_indirect_p2
                    .then(|| obj.state.virtual_allocation_query())
                    .flatten()
            });
            let memory_pinner_p2 = memory_pinner
                .or_else(|| has_indirect_p2.then(|| obj.state.memory_pinner()).flatten());
            let indirect_ctx_p2 = has_indirect_p2.then(|| IndirectVaDispatchCtx {
                descs: &rec.compute_pso_mutating_indirect_va_descs,
                gx,
                gy,
                gz,
                workgroup_size: rec.compute_workgroup_size,
                is_indirect_dispatch,
                va_query: va_query_p2.as_ref(),
                memory_pinner: memory_pinner_p2.as_deref(),
                owner: Some(IndirectVaOwner {
                    list_key: std::ptr::from_ref(obj) as usize,
                    inline_blocks: &rec.inline_upload_blocks,
                }),
            });
            // Phase 2: strictly single re-validation (never loops).
            let (p2_decision, p2_rebar_bypasses) =
                diag_compute_psb_shadow_decision_with_rebar_and_shifted(
                    rec.is_xbox,
                    rec.compute_pso_uses_unguarded_psb_bitcast,
                    rec.compute_pso_uses_guarded_mutating_psb_bitcast,
                    rec.compute_pso_mutating_root_param_mask,
                    rec.compute_pso_mutating_unknown_root,
                    rec.compute_pso_mutating_va_translated,
                    &rec.compute_pso_mutating_root_const_va_pairs,
                    &rec.compute_pso_mutating_root_const_shifted_vas,
                    indirect_ctx_p2,
                    loop3_enabled,
                    ordinary_uav_enabled,
                    &rec.compute_root,
                    Some(sa.as_ref()),
                );
            if p2_rebar_bypasses > 0 {
                sa.rebar_telemetry().record_shadow_bypass(p2_rebar_bypasses);
            }
            match p2_decision {
                DiagComputePsbDecision::Admit {
                    via_diag,
                    zero_unbound_params,
                    use_shadow_safe_va_table,
                    pending_written,
                } => {
                    if via_diag {
                        rec.diag_psb_uma_admitted_in_list = true;
                        crate::trace::record_diag_psb_uma_admitted();
                    }
                    if obj.state.rt_control.diag_validate_enabled()
                        && rec.compute_pso_uses_va_translated_bda
                        && !rec.compute_pso_uses_bvh_software_traversal
                    {
                        record_rt_builder_ranges_on_arena(&sa, &[], &pending_written);
                    }
                    Some(AdmittedComputePsb {
                        rec,
                        zero_unbound_params,
                        use_shadow_safe_va_table,
                        pending_written,
                        admitted_via_shadow: false,
                    })
                }
                DiagComputePsbDecision::AdmitShadow {
                    mutating_refs,
                    mut pending_written,
                    zero_unbound_params,
                    use_shadow_safe_va_table,
                } => {
                    rec.diag_psb_uma_admitted_in_list = true;
                    crate::trace::record_diag_psb_uma_admitted();
                    crate::trace::record_diag_shadow_admitted();
                    let record_per_list = obj.state.rt_control.diag_validate_enabled();
                    let is_rt_va_builder = rec.compute_pso_uses_va_translated_bda
                        && !rec.compute_pso_uses_bvh_software_traversal;
                    if record_per_list && is_rt_va_builder {
                        record_rt_builder_ranges_on_arena(&sa, &mutating_refs, &pending_written);
                    }
                    for (slab_id, orig_addr, bound_size, _is_bounded) in mutating_refs {
                        pending_written
                            .bounded_host_ranges
                            .push((slab_id, orig_addr, bound_size));
                        if let Some(sub) =
                            sa.record_and_resolve_mutating_subrange(slab_id, orig_addr, bound_size)
                            && record_per_list
                        {
                            record_subrange_on_list(&mut rec, sub);
                        }
                    }
                    Some(AdmittedComputePsb {
                        rec,
                        zero_unbound_params,
                        use_shadow_safe_va_table,
                        pending_written,
                        admitted_via_shadow: true,
                    })
                }
                DiagComputePsbDecision::NeedsShadows(_) => {
                    crate::trace::record_diag_psb_uma_rejected_unknown();
                    record_compute_psb_skip(
                        obj,
                        rec,
                        "guarded_mutating_psb_unclamped_uma",
                        gx,
                        gy,
                        gz,
                    );
                    None
                }
                DiagComputePsbDecision::Skip(reason) => {
                    if matches!(
                        reason,
                        "guarded_mutating_psb_unclamped_uma" | "shadow_chunk_crossing"
                    ) {
                        crate::trace::record_diag_psb_uma_rejected_unknown();
                    }
                    record_compute_psb_skip(obj, rec, reason, gx, gy, gz);
                    None
                }
            }
        }
    }
}

fn record_rt_builder_ranges_on_arena(
    sa: &super::super::shadow_arena::ShadowArenaOwner,
    mutating_refs: &[(gantry_host_api::BufferId, u64, u64, bool)],
    pending_written: &PendingShadowWrittenIntervals,
) {
    for &(slab_id, orig_addr, bound_size, _is_bounded) in mutating_refs {
        sa.record_rt_builder_host_range(slab_id, orig_addr, bound_size);
    }
    for &(slab_id, orig_addr, bound_size) in &pending_written.bounded_host_ranges {
        sa.record_rt_builder_host_range(slab_id, orig_addr, bound_size);
    }
    for &(slab_id, slab_off, len) in &pending_written.slab_ranges {
        sa.record_rt_builder_slab_range(slab_id, slab_off, len);
    }
}

fn record_subrange_on_list(
    rec: &mut Recording,
    sub: super::super::shadow_arena::MutatingShadowSubrange,
) {
    super::super::shadow_arena::push_or_merge_mutating_subrange(
        &mut rec.recorded_mutating_shadow_subranges,
        sub,
    );
}

fn record_compute_psb_skip(
    obj: &crate::cmdlist::ID3D12GraphicsCommandList,
    mut rec: std::sync::MutexGuard<'_, Recording>,
    reason: &'static str,
    gx: u32,
    gy: u32,
    gz: u32,
) {
    crate::trace::record_unbounded_psb_bitcast_dispatch_skipped();
    crate::trace::trace_unbounded_psb_bitcast_dispatch_skipped(
        gx,
        gy,
        gz,
        u8::try_from(rec.compute_root.descriptors.len()).unwrap_or(u8::MAX),
        u8::try_from(rec.compute_root.constants.len()).unwrap_or(u8::MAX),
    );
    let pending_extents = if crate::frame_inspect::is_capturing() {
        let ord = rec.compute_pso.as_ref().and_then(|p| {
            crate::frame_inspect::lookup_compute_pso_ordinal(&obj.state.host, p.id())
        });
        rec.record_frame_inspect_skip_with_grid(
            "unbounded_psb_bitcast_dispatches",
            ord,
            reason,
            [gx, gy, gz],
        )
    } else {
        None
    };
    drop(rec);
    if let Some((ev_idx, probes)) = pending_extents {
        resolve_and_patch_psb_skip_extents(obj, ev_idx, &probes);
    }
}

/// Resolve unclamped-UMA guest allocation/mapping extents for a guarded PSB skip event
/// strictly outside the `rec` mutex so external callbacks never run while `rec` is held.
///
/// Precedence: `"placed"` (already resolved at capture time) > `"sparse_alias"` > `"xmem_alloc"`
/// > `"xmem_mapping"` > `"virtual_region"` > `"virtual_alloc"` > `"unknown"`.
pub(in crate::cmdlist) fn resolve_and_patch_psb_skip_extents(
    obj: &crate::cmdlist::ID3D12GraphicsCommandList,
    event_index: usize,
    probes: &[(usize, u64)],
) {
    if probes.is_empty() {
        return;
    }
    let logical_query = obj.state.guest_logical_extent_query();
    let query = obj.state.virtual_allocation_query();
    let mut resolved: Vec<(usize, &'static str, Option<u64>)> = Vec::with_capacity(probes.len());
    for &(buf_idx, guest_va) in probes {
        if let Some(rem) = obj
            .state
            .buffer_addrs
            .resolve_sparse_alias_remaining(guest_va)
        {
            resolved.push((buf_idx, "sparse_alias", Some(rem)));
            continue;
        }
        if let Some(lq) = logical_query.as_ref()
            && let Ok(addr) = usize::try_from(guest_va)
            && let Some(ext) = lq(addr)
        {
            resolved.push((buf_idx, ext.source.as_str(), Some(ext.remaining_bytes)));
            continue;
        }
        if let Some(q) = query.as_ref()
            && let Ok(addr) = usize::try_from(guest_va)
            && let Some(alloc) = q(addr)
        {
            if alloc.region_size > 0
                && let Some(region_end) = alloc.region_base.checked_add(alloc.region_size)
                && addr >= alloc.region_base
                && addr < region_end
            {
                resolved.push((buf_idx, "virtual_region", Some((region_end - addr) as u64)));
                continue;
            }
            if alloc.allocation_size > 0
                && let Some(alloc_end) = alloc.allocation_base.checked_add(alloc.allocation_size)
                && addr >= alloc.allocation_base
                && addr < alloc_end
            {
                resolved.push((buf_idx, "virtual_alloc", Some((alloc_end - addr) as u64)));
                continue;
            }
        }
        resolved.push((buf_idx, "unknown", None));
    }
    let mut rec = obj
        .state
        .recording
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if let Some(ev) = rec.local_skip_events.get_mut(event_index) {
        for (buf_idx, src, rem) in resolved {
            if let Some(rb) = ev.bound_root_buffers.get_mut(buf_idx) {
                rb.guest_extent_source = Some(src);
                rb.guest_extent_remaining_bytes = rem;
            }
        }
    }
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
        }
    }

    pub(in crate::cmdlist) fn release_recording_epoch(&mut self) {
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
        if let Some(epoch) = self.recording_epoch.take()
            && let Some(ref timeline) = self.device_timeline
        {
            timeline.transition_epoch_to_submitted(epoch, reaper, ticket);
        }
    }

    pub(in crate::cmdlist) fn active_segment_id_pinned(&mut self) -> Option<CommandListId> {
        if self.closed {
            return None;
        }
        let id = self.segments.last()?.id;
        self.ensure_recording_epoch();
        Some(id)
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

    pub(in crate::cmdlist) fn push_replay_op(&mut self, op: ReplayOp) {
        if let Some(seg) = self.segments.last_mut() {
            seg.replay_ops.push(op);
        }
    }

    pub(in crate::cmdlist) fn replay_op_len(&self) -> usize {
        self.segments.iter().map(|s| s.replay_ops.len()).sum()
    }

    pub(in crate::cmdlist) fn last_replay_op_index(&self) -> Option<u32> {
        self.replay_op_len()
            .checked_sub(1)
            .and_then(|n| u32::try_from(n).ok())
    }

    pub(in crate::cmdlist) fn last_replay_op_is_dispatch(&self) -> bool {
        self.segments
            .iter()
            .rev()
            .find_map(|s| s.replay_ops.last())
            .is_some_and(|op| matches!(op, ReplayOp::Dispatch(_)))
    }

    pub(in crate::cmdlist) fn current_local_pass_index(&self) -> Option<u32> {
        if !self.in_pass {
            return None;
        }
        let pass_count = self
            .segments
            .iter()
            .flat_map(|s| s.replay_ops.iter())
            .filter(|op| matches!(op, ReplayOp::BeginRenderPass { .. }))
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
            let replay_op_index = u32::try_from(
                self.segments
                    .iter()
                    .map(|s| s.replay_ops.len())
                    .sum::<usize>(),
            )
            .unwrap_or(u32::MAX);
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
        op: ReplayOp,
    ) {
        if res.is_ok() {
            self.push_replay_op(op);
        } else {
            self.record_err_for(op_name, res);
        }
    }

    pub(in crate::cmdlist) fn record_op(&mut self, res: GpuResult<()>, op: ReplayOp) {
        let op_name = op.op_name();
        self.record_op_for(op_name, res, op);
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
        let _ = sa.reconcile_coherent_cpu_writes();

        // Check whether any bound graphics root descriptor needs in-band ReadModifyWrite promotion.
        let active_params = self
            .graphics_root
            .pso_params
            .as_deref()
            .map(Vec::as_slice)
            .unwrap_or(&self.graphics_root.params);
        let mut root_promotions: Vec<(gantry_host_api::BufferId, u64, u64)> = Vec::new();
        let mut restore_indirect_chunks: Vec<BufferId> = Vec::new();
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
            let needs_shadow =
                is_uav || class != super::super::shadow_arena::RangeClassification::AllGuest;
            if needs_shadow {
                let chunk_buf = match entry.resolve_range(slab_off, size) {
                    Ok((_, _, chunk_buf)) => chunk_buf,
                    Err(super::super::shadow_arena::ShadowResolveError::CrossesChunkBoundary) => {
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
                if class != super::super::shadow_arena::RangeClassification::AllShadow {
                    root_promotions.push((buf_id, slab_off, size));
                }
            }
        }

        // Check whether bound IA vertex/index buffers need shadow routing/re-binding.
        let cur_gen = sa.generation();
        let ia_needs_check = self.last_ia_shadow_generation != cur_gen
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

        let needs_restore_all = !root_promotions.is_empty()
            || ia_needs_copy_outside_pass
            || (!self.in_pass
                && !self.shadow_chunks_in_indirect_state.is_empty()
                && (!self.graphics_root.tables.is_empty()
                    || self.bound_cbv_srv_uav_heap.is_some()));
        if needs_restore_all || !restore_indirect_chunks.is_empty() {
            self.end_pass_if_active(host);
            let Some(cmd) = self.ensure_segment_kind(host, CommandListKind::Graphics) else {
                return Err("ensure_segment_failed");
            };
            if needs_restore_all {
                if let Err(e) = self.restore_shadow_indirect_chunks_to_uav(host, cmd) {
                    let reason = crate::trace::classify_host_pipeline_error(&e);
                    self.record_err_for("ShadowRestoreIndirectChunks", Err(e));
                    return Err(reason);
                }
            } else {
                for chunk_buf in restore_indirect_chunks {
                    if let Err(e) = self.restore_shadow_chunk_indirect_to_uav(host, cmd, chunk_buf)
                    {
                        let reason = crate::trace::classify_host_pipeline_error(&e);
                        self.record_err_for("ShadowRestoreIndirectChunks", Err(e));
                        return Err(reason);
                    }
                }
            }
            for (buf_id, slab_off, size) in root_promotions {
                if let Err(e) = sa.promote_range_to_shadow(
                    host,
                    cmd,
                    CommandListKind::Graphics,
                    buf_id,
                    slab_off,
                    size,
                    super::super::shadow_arena::PromoteMode::ReadModifyWrite,
                ) {
                    let reason = crate::trace::classify_host_pipeline_error(&e);
                    self.record_err_for("ShadowPromoteGraphicsRoot", Err(e));
                    return Err(reason);
                }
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
            self.last_ia_shadow_generation = sa.generation();
        }

        if sa.generation() != self.last_graphics_shadow_generation {
            self.graphics_root.dirty = true;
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
        let shadow_changed =
            active_shadow.is_some() && shadow_gen != self.last_graphics_shadow_generation;
        if !self.graphics_root.dirty && !shadow_changed {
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
            CommandListKind::Graphics,
            "graphics",
            &mut ops,
            Some(&mut self.bound_table_ranges),
            pso_ordinal,
            active_shadow,
            0,
            false,
        );
        if let Some(seg) = self.segments.last_mut() {
            seg.replay_ops.extend(ops);
        }
        match res {
            Ok(()) => {
                if let Some(sa) = active_shadow {
                    self.last_graphics_shadow_generation = sa.generation();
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
            let _ = sa.reconcile_coherent_cpu_writes();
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
        let shadow_gen = active_shadow.map_or(0, |sa| sa.generation());
        let shadow_changed = active_shadow.is_some() && shadow_gen != self.last_shadow_generation;
        if !self.compute_root.dirty && !shadow_changed {
            return Ok(());
        }
        // Pre-validate bound root descriptors that will route to `S_shadow` (UAV/mutating or
        // non-`AllGuest` CBV/SRV) so a chunk-crossing descriptor fails closed with zero partial
        // root state flushed.
        if let Some(sa) = active_shadow.filter(|sa| sa.has_any()) {
            let active_params = self
                .compute_root
                .pso_params
                .as_deref()
                .map(Vec::as_slice)
                .unwrap_or(&self.compute_root.params);
            for (&param, &(address, size, buf_id_opt, _)) in &self.compute_root.descriptors {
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
                let needs_shadow = is_uav
                    || entry.classify_range(slab_off, slab_off.saturating_add(size))
                        != super::super::shadow_arena::RangeClassification::AllGuest;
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
                }
            }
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
            CommandListKind::Compute,
            "compute",
            &mut ops,
            Some(&mut self.bound_table_ranges),
            pso_ordinal,
            active_shadow,
            self.compute_pso_mutating_root_param_mask,
            true,
        );
        for op in &ops {
            if let ReplayOp::SetRootDescriptor(desc) | ReplayOp::SetMutatingRootDescriptor(desc) =
                op
            {
                self.segment_bound_descriptor_params.insert(desc.parameter);
            }
        }
        if let Some(seg) = self.segments.last_mut() {
            seg.replay_ops.extend(ops);
        }
        match res {
            Ok(()) => {
                if let Some(sa) = active_shadow {
                    self.last_shadow_generation = sa.generation();
                }
                Ok(())
            }
            Err(e) => {
                let reason = crate::trace::classify_host_pipeline_error(&e);
                self.record_err_for("FlushComputeRoot", Err(e));
                Err(reason)
            }
        }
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
        va_owner.reconcile_shadow_before_sync();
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
        ) {
            const MAX_CANONICAL_VA: u64 = 0x0001_0000_0000_0000;
            if va != 0
                && va < MAX_CANONICAL_VA
                && roots.len() < crate::rt_control::MAX_TRAVERSAL_ROOTS
                && !roots.contains(&va)
            {
                roots.push(va);
                crate::rt_control::record_traversal_root_origin(va, origin);
            }
        }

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
                match tmpl.get_or_create(host, wanted_topo) {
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
    pub(in crate::cmdlist) fn fail_deferred_graphics_bind(
        &mut self,
        stage: PsoTraceStage,
        err: GpuError,
    ) {
        if self.is_xbox {
            self.apply_unavailable_pso(UnavailablePsoInfo {
                stage,
                ordinal: None,
                reason: crate::trace::classify_host_pipeline_error(&err),
            });
        } else {
            self.record_err_for("SetPipelineState", Err(err));
            self.graphics_pso = None;
            self.graphics_pso_uses_unrooted_bda = false;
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
                self.compute_workgroup_size = [1, 1, 1];
                self.compute_pso_uses_unrooted_bda = false;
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

    pub(in crate::cmdlist) fn ensure_segment_kind(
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
                let seg_kind = seg.kind;
                if seg_kind != CommandListKind::Copy {
                    let r = self.restore_shadow_indirect_chunks_to_uav(host, seg_id);
                    self.record_err_for("ShadowRestoreIndirectChunks", r);
                }
                if let Some(seg) = self.segments.last_mut() {
                    seg.ended = true;
                }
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
                        self.segment_bound_descriptor_params.clear();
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
    pub(in crate::cmdlist) fn split_compute_segment(
        &mut self,
        host: &dyn HostGpu,
    ) -> Option<CommandListId> {
        if self.closed {
            return None;
        }
        if let Some(seg) = self.segments.last_mut()
            && seg.kind == CommandListKind::Compute
            && !seg.ended
        {
            let seg_id = seg.id;
            let r = self.restore_shadow_indirect_chunks_to_uav(host, seg_id);
            self.record_err_for("ShadowRestoreIndirectChunks", r);
            if let Some(seg) = self.segments.last_mut() {
                seg.ended = true;
            }
            let r = host.end_command_list(seg_id);
            self.record_err_for("EndCommandList", r);
        }
        let next_id = self.ensure_segment_kind(host, CommandListKind::Compute)?;
        self.has_split_compute_segments = true;
        Some(next_id)
    }

    /// Return the active open `Compute` segment for a dispatch, splitting onto a fresh `Compute`
    /// segment if the current segment reached [`COMPUTE_SEGMENT_MAX_DISPATCHES`] or if any param
    /// in `zero_unbound_params` was previously written on the active segment (guaranteeing an
    /// all-zero host push-constant shadow `[0, 0, 0, 0]` under pinned Gantry `VkHost`, `#1036`).
    pub(in crate::cmdlist) fn ensure_compute_segment_for_dispatch_with_zero_params(
        &mut self,
        host: &dyn HostGpu,
        zero_unbound_params: &[u32],
    ) -> Option<CommandListId> {
        let stale_unbound = zero_unbound_params
            .iter()
            .any(|p| self.segment_bound_descriptor_params.contains(p));
        let needs_split = self.active_segment().is_some_and(|seg| {
            seg.kind == CommandListKind::Compute
                && !seg.ended
                && (seg.dispatch_count >= COMPUTE_SEGMENT_MAX_DISPATCHES || stale_unbound)
        });
        if needs_split {
            self.split_compute_segment(host)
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

    pub(in crate::cmdlist) fn end_pass_if_active(&mut self, host: &dyn HostGpu) {
        if self.in_pass {
            if let Some(seg) = self.active_segment() {
                let r = host.end_render_pass(seg.id);
                self.record_op(r, ReplayOp::EndRenderPass);
            }
            self.in_pass = false;
        }
    }

    pub(in crate::cmdlist) fn ensure_pass_open(
        &mut self,
        host: &dyn HostGpu,
    ) -> Option<CommandListId> {
        let cmd = self.ensure_segment_kind(host, CommandListKind::Graphics)?;
        if !self.ensure_graphics_variant(host, cmd) {
            // Deferred materialization failed: fail closed, never draw with a stale pipeline.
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
                self.push_replay_op(ReplayOp::BeginRenderPass {
                    colors: Vec::new(),
                    depth: None,
                    area: Some(area),
                });
            } else {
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
            }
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
}
