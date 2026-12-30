//! Xbox PSB-bitcast gate, indirect-VA shadow admission, and Loop 3 late-write rechecks.

use crate::cmdlist::shadow_arena::deferred_scan::{
    Loop3Scan, MAX_CANDIDATE_GUEST_VA_EXCLUSIVE, MAX_INDIRECT_VA_SLABS_PER_DISPATCH,
    MAX_INDIRECT_VA_TASKS, MAX_INDIRECT_WRITTEN_RANGES, MIN_CANDIDATE_GUEST_VA, TaskBufferRef,
    TaskBytes, descriptor_groups, read_task_buffer, resolve_va_write_logical_extent,
    scans_for_dispatch, thread_task_cap,
};
use crate::cmdlist::shadow_arena::{
    ExtentSource, LateWriteProbe, LateWriteSource, head16_hex, nonzero_bytes,
};
use gantry_host_api::command::CommandListKind;
use gantry_host_api::{CommandListId, GpuResult, HostGpu};
use std::sync::Arc;

use super::{InlineUploadBacking, InlineUploadBlock, PhaseRootState, Recording, SkippedCall};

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
    /// Task buffers to read again at submit (`#1157`).
    scans: Vec<Loop3Scan>,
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

    /// Keep the submit-time scan records of a dispatch that was recorded. Ranges are already
    /// promoted in-band before the dispatch.
    #[inline]
    pub(in crate::cmdlist) fn commit(
        self,
        rec: &mut Recording,
        shadow_arena: Option<&super::super::shadow_arena::ShadowArenaOwner>,
    ) {
        let Some(sa) = shadow_arena else {
            return;
        };
        for scan in self.scans {
            if !rec.loop3_scans.push(scan, sa.submit_scan_list_counter()) {
                crate::trace::record_diag_shadow_submit_scan_dropped();
            }
        }
    }

    #[cfg(test)]
    pub(in crate::cmdlist) fn slab_ranges(&self) -> &[(gantry_host_api::BufferId, u64, u64)] {
        &self.slab_ranges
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
            let unclamped = phase_root.unclamped_uma_descriptors.contains(&param);
            sa.note_write_extent(
                ExtentSource::ComputeRoot,
                slab_id,
                slab_off,
                (!unclamped).then_some(eff_len),
            );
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
                    ..PendingShadowWrittenIntervals::default()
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
                Ok(_) => {
                    if let Some(entry) = sa.get(slab_id)
                        && let Some(slab_off) = host_addr.checked_sub(entry.slab_host_bda)
                    {
                        sa.note_write_extent(
                            ExtentSource::ComputeRoot,
                            slab_id,
                            slab_off,
                            is_placed_bounded.then_some(size),
                        );
                    }
                    mutating_refs.push((slab_id, host_addr, size, is_placed_bounded));
                }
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
                    let known = resolve_va_write_logical_extent(buffer_addrs, candidate_va);
                    sa.note_write_extent(ExtentSource::RootConstant, slab_id, slab_off, known);
                    let bound = known.map_or(chunk_rem, |r| r.min(chunk_rem));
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
        let thread_task_cap = thread_task_cap(
            [ictx.gx, ictx.gy, ictx.gz],
            ictx.workgroup_size,
            ictx.is_indirect_dispatch,
        );
        let mut seen_indirect_slabs: Vec<gantry_host_api::BufferId> = Vec::new();
        for group in descriptor_groups(ictx.descs) {
            let desc_param = group[0].desc_param;
            let stride_bytes = group[0].stride_bytes;
            let stride = u64::from(stride_bytes);
            if stride < 8 {
                continue;
            }
            let Some(buffer) = TaskBufferRef::from_root(phase_root, desc_param) else {
                if let Some(occ) = claim_loop3_anomaly() {
                    eprintln!(
                        "[nyxia-rt-validate] loop3_diag occ={occ} desc_param={desc_param} stride={stride_bytes} indirect={} bail=missing_desc",
                        ictx.is_indirect_dispatch,
                    );
                }
                continue;
            };
            let TaskBufferRef {
                host_addr,
                bound_size,
                buf_id: buf_id_opt,
                primary_va,
            } = buffer;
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
            let inline_block = buf_id_opt.and_then(|buf_id| {
                ictx.owner?
                    .inline_blocks
                    .iter()
                    .find(|block| block.buf_id == buf_id)
            });
            let Some(task_data) = read_task_buffer(
                sa,
                &buffer,
                stride,
                max_tasks,
                ictx.va_query,
                ictx.memory_pinner,
                inline_block,
            ) else {
                if let Some(occ) = claim_loop3_anomaly() {
                    eprintln!(
                        "[nyxia-rt-validate] loop3_diag occ={occ} desc_param={desc_param} stride={stride_bytes} indirect={} bail=unreadable has_va_query={} primary_va_nz={} fallback_va_nz={} bound_size={bound_size} max_tasks={max_tasks}",
                        ictx.is_indirect_dispatch,
                        ictx.va_query.is_some(),
                        primary_va.is_some_and(|va| va != 0),
                        buffer.fallback_va(sa).is_some_and(|va| va != 0),
                    );
                }
                continue;
            };
            let stride_usize = stride_bytes as usize;
            let clamped_tasks = task_data.tasks();
            let scan_len = task_data.len();
            let (src_label, shadowed_task_buf) = match &task_data {
                TaskBytes::GuestRam { guest_base_va, .. } => {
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
                    ("guest_ram", shadowed)
                }
                TaskBytes::Copied { source, buf_id, .. } => (
                    source.label(),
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
            let field_offsets = group.iter().map(|d| d.va_field_offset as usize);
            task_data.for_each_candidate_va(stride_usize, field_offsets, |candidate_va| {
                if diag_validate {
                    valid_vas = valid_vas.saturating_add(1);
                }
                let Some((slab_id, slab_off)) = buffer_addrs.resolve_uma_slab_for_va(candidate_va)
                else {
                    if buffer_addrs.is_rebar_va(candidate_va) {
                        rebar_bypasses = rebar_bypasses.saturating_add(1);
                        if diag_validate {
                            rebar_hits = rebar_hits.saturating_add(1);
                        }
                    }
                    return;
                };
                if diag_validate {
                    uma_hits = uma_hits.saturating_add(1);
                }
                if !seen_indirect_slabs.contains(&slab_id) {
                    if seen_indirect_slabs.len() >= MAX_INDIRECT_VA_SLABS_PER_DISPATCH {
                        if diag_validate {
                            slab_cap_hit = true;
                        }
                        return;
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
                            let known = resolve_va_write_logical_extent(buffer_addrs, candidate_va);
                            sa.note_write_extent(
                                ExtentSource::TaskRecord,
                                slab_id,
                                slab_off,
                                known,
                            );
                            let bound = known.map_or(chunk_rem, |r| r.min(chunk_rem));
                            if bound > 0 {
                                written_slab_ranges.push((slab_id, slab_off, bound));
                                if diag_validate {
                                    promoted_ranges = promoted_ranges.saturating_add(1);
                                }
                            }
                        }
                    }
                }
            });
            // Diagnostics only (`#1147`): show what was scanned when no field held a VA, and
            // queue the range for a submit-time rescan. Neither affects the decision.
            let mut zero_detail = String::new();
            if diag_validate && valid_vas == 0 {
                let source = match &task_data {
                    TaskBytes::GuestRam { guest_base_va, .. } => {
                        LateWriteSource::GuestRam { va: *guest_base_va }
                    }
                    TaskBytes::Copied { source, .. } => *source,
                };
                let scanned = task_data.bytes();
                zero_detail = format!(
                    " head16={} nz_bytes={}",
                    head16_hex(scanned),
                    nonzero_bytes(scanned)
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
        scans: Vec::new(),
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
/// `call` is what the ledger of skipped work shows then.
#[allow(clippy::too_many_arguments)]
pub(in crate::cmdlist) fn admit_compute_psb_two_phase<'a>(
    obj: &'a crate::cmdlist::ID3D12GraphicsCommandList,
    rec: std::sync::MutexGuard<'a, Recording>,
    mode: crate::rt_control::DiagPsbUmaMode,
    gx: u32,
    gy: u32,
    gz: u32,
    call: SkippedCall,
) -> Option<AdmittedComputePsb<'a>> {
    let is_indirect_dispatch = call.indirect();
    // Taken before admission so a submit-time promotion after this point marks the list stale.
    let shadow_generation = obj.state.shadow_arena().map_or(0, |sa| sa.generation());
    let mut admitted = admit_compute_psb_inner(obj, rec, mode, gx, gy, gz, call)?;
    let rec = &admitted.rec;
    // The same gate as the record-time Loop 3 scan.
    if mode == crate::rt_control::DiagPsbUmaMode::ShadowArena
        && obj.state.shadow_arena().is_some()
        && obj.state.rt_control.diag_shadow_loop3_enabled()
        && rec.is_xbox
        && rec.compute_pso_mutating_va_translated
        && !rec.compute_pso_mutating_indirect_va_descs.is_empty()
        && gx > 0
        && (is_indirect_dispatch || (gy > 0 && gz > 0))
    {
        admitted.pending_written.scans = scans_for_dispatch(
            &rec.compute_pso_mutating_indirect_va_descs,
            &rec.compute_root,
            thread_task_cap(
                [gx, gy, gz],
                rec.compute_workgroup_size,
                is_indirect_dispatch,
            ),
            shadow_generation,
        );
    }
    Some(admitted)
}

#[allow(clippy::too_many_arguments)]
fn admit_compute_psb_inner<'a>(
    obj: &'a crate::cmdlist::ID3D12GraphicsCommandList,
    mut rec: std::sync::MutexGuard<'a, Recording>,
    mode: crate::rt_control::DiagPsbUmaMode,
    gx: u32,
    gy: u32,
    gz: u32,
    call: SkippedCall,
) -> Option<AdmittedComputePsb<'a>> {
    let is_indirect_dispatch = call.indirect();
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
        record_compute_psb_skip(obj, rec, reason, [gx, gy, gz], call);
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
            record_compute_psb_skip(obj, rec, reason, [gx, gy, gz], call);
            None
        }
        DiagComputePsbDecision::NeedsShadows(slab_ids) => {
            let Some(sa) = sa else {
                crate::trace::record_diag_psb_uma_rejected_unknown();
                record_compute_psb_skip(
                    obj,
                    rec,
                    "guarded_mutating_psb_unclamped_uma",
                    [gx, gy, gz],
                    call,
                );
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
                        [gx, gy, gz],
                        call,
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
                        [gx, gy, gz],
                        call,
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
                    record_compute_psb_skip(obj, rec, reason, [gx, gy, gz], call);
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
    [gx, gy, gz]: [u32; 3],
    call: SkippedCall,
) {
    crate::trace::record_unbounded_psb_bitcast_dispatch_skipped();
    crate::trace::trace_unbounded_psb_bitcast_dispatch_skipped(
        gx,
        gy,
        gz,
        u8::try_from(rec.compute_root.descriptors.len()).unwrap_or(u8::MAX),
        u8::try_from(rec.compute_root.constants.len()).unwrap_or(u8::MAX),
    );
    rec.note_psb_skip(&obj.state, call, reason);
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
