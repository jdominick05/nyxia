//! Per-stage root-signature views for SM4/5 DXBC and DXIL shader translation.
//!
//! The SM4/5 DXBC translator (`src/dxbc/emit.rs`) indexes resource bindings by `shader_register`
//! alone and the DXIL translator (`src/dxil/emit/descriptors.rs`) indexes them by
//! `(shader_register, register_space)` without consulting `D3D12_SHADER_VISIBILITY`. Both are in
//! `TRANSLATOR_FILES` (`build.rs`) and cannot be modified without invalidating persistent shader
//! caches.
//!
//! When a root signature holds a lawful D3D12 stage-disjoint register duplicate (two entries
//! claiming the same register and space for non-overlapping shader stages), this module constructs
//! a stage-specific view of [`NyrsRootSignature`] before DXBC or DXIL translation:
//!
//! - Parameter count, parameter ordinals, push-constant member types/alignment/offsets, and
//!   static-sampler count and indices stay strictly identical to the host root signature.
//! - Parameters and static samplers visible to `stage` keep their exact guest registers, spaces,
//!   and table ranges.
//! - Parameters and static samplers invisible to `stage` are parked in unused register spaces and
//!   registers (and non-empty invisible descriptor tables are parked as 1-descriptor UAV tables so
//!   DXBC inserts nothing and DXIL inserts only a single out-of-the-way entry even if the original
//!   invisible table was unbounded).
//! - Signatures without a `(class, register, space)` duplicate and non-DXBC/non-DXIL shaders
//!   (including console `NOBC`/`FSSM`, which binds strictly by parameter ordinal) pass through
//!   untouched (`Cow::Borrowed`) so every existing `ShaderCacheKey` remains bit-for-bit identical.
//! - When duplicate registers cannot be disambiguated safely (missing visibility metadata,
//!   same-stage overlap, a DXBC cross-space visible register clash, or exhausted unused
//!   register/space slots), what happens depends on the signature. A table keeps the register of
//!   its first range only, so a legal signature can look as if it overlapped: where the host
//!   accepts the signature and the overlap rests on a later range, it passes through untouched,
//!   as its shaders have always been translated against it. A signature that the host only
//!   accepts after disambiguation, or whose stated registers overlap, is refused before reaching
//!   the translator with one bounded log line.

use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::atomic::{AtomicU32, Ordering};

use gantry_host_api::descriptor::DescriptorKind;
use gantry_host_api::pipeline::{ShaderStage, TableRange};

use crate::root_sig::{NyrsRootSignature, RootParamMeta};
use crate::root_sig_container::D3D12_SHADER_VISIBILITY_MAX;
use crate::shader::{TranslatorBucket, classify_shader_bucket};
use crate::types::D3D12_SHADER_VISIBILITY_ALL;

use super::{
    D3D12_SHADER_VISIBILITY_AMPLIFICATION, D3D12_SHADER_VISIBILITY_MESH,
    D3D12_SHADER_VISIBILITY_PIXEL, D3D12_SHADER_VISIBILITY_VERTEX, EntryId, GuestClaim, RegClass,
    RootSignatureVisibilities, alloc_unused_space_checked, collect_guest_claims, has_host_overlap,
    has_real_guest_overlap, param_space,
};

/// Static deterministic pipeline failure token used when a DXBC or DXIL shader cannot be safely
/// mapped onto a root signature containing duplicate register bindings.
pub(crate) const STAGE_ROOT_OVERLAP_REFUSAL_ERROR: &str = "stage_root_register_overlap_ambiguous";

/// Process-wide cap on always-on refusal log lines emitted by [`prepare_root_sig_for_stage`].
pub(super) const MAX_STAGE_ROOT_REFUSAL_LOG_LINES: u32 = 32;

/// Why a DXBC or DXIL shader could not be given a safe per-stage root-signature view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StageRootRefusal {
    /// The root signature contains duplicate `(class, register, space)` entries, but no
    /// stage-visibility metadata is available to determine which entry belongs to the stage.
    MissingVisibilities,
    /// Two entries visible to this stage overlap on `(class, register, space)` (or on
    /// `(class, register)` across spaces for SM4/5 DXBC, which ignores register spaces).
    ConflictingVisibleEntries,
    /// No unused register space or DXBC register remained to move an invisible entry out of the
    /// way safely.
    NoUnusedSlot,
}

impl StageRootRefusal {
    /// Stable privacy-safe reason token for bounded refusal logging and replay reports.
    #[must_use]
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::MissingVisibilities => "missing_shader_visibilities",
            Self::ConflictingVisibleEntries => "conflicting_visible_registers",
            Self::NoUnusedSlot => "no_unused_register_or_space",
        }
    }
}

fn stage_label(stage: ShaderStage) -> &'static str {
    match stage {
        ShaderStage::Vertex => "vertex",
        ShaderStage::Fragment => "pixel",
        ShaderStage::Compute => "compute",
        ShaderStage::Task => "task",
        ShaderStage::Mesh => "mesh",
        _ => "unknown",
    }
}

/// Format one bounded, privacy-safe refusal log line.
#[must_use]
pub(super) fn format_stage_root_refusal(
    stage: ShaderStage,
    bucket: TranslatorBucket,
    refusal: StageRootRefusal,
    param_count: usize,
    sampler_count: usize,
) -> String {
    format!(
        "[nyxia-d3d12] refused pipeline stage={} format={} reason={} params={param_count} static_samplers={sampler_count}",
        stage_label(stage),
        bucket.as_str(),
        refusal.as_str(),
    )
}

fn take_refusal_log_budget() -> bool {
    static EMITTED: AtomicU32 = AtomicU32::new(0);
    let mut cur = EMITTED.load(Ordering::Relaxed);
    loop {
        if cur >= MAX_STAGE_ROOT_REFUSAL_LOG_LINES {
            return false;
        }
        match EMITTED.compare_exchange_weak(cur, cur + 1, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return true,
            Err(next) => cur = next,
        }
    }
}

fn log_stage_root_refusal(
    stage: ShaderStage,
    bucket: TranslatorBucket,
    refusal: StageRootRefusal,
    param_count: usize,
    sampler_count: usize,
) {
    if !take_refusal_log_budget() {
        return;
    }
    eprintln!(
        "{}",
        format_stage_root_refusal(stage, bucket, refusal, param_count, sampler_count)
    );
}

/// Whether a D3D12 root parameter or static sampler with `vis` (`D3D12_SHADER_VISIBILITY`) is
/// visible to `stage`.
///
/// `ALL` is visible to every stage. Unknown enumerants (`> D3D12_SHADER_VISIBILITY_MAX`) and
/// unknown future `ShaderStage` variants fail closed as visible so stage-disjoint duplicates are
/// refused rather than silently misbound. In D3D12, compute shaders have no stage-specific
/// visibility enumerant and see only `ALL`.
#[must_use]
pub(super) fn visibility_matches_stage(vis: u32, stage: ShaderStage) -> bool {
    if vis == D3D12_SHADER_VISIBILITY_ALL || vis > D3D12_SHADER_VISIBILITY_MAX {
        return true;
    }
    match stage {
        ShaderStage::Vertex => vis == D3D12_SHADER_VISIBILITY_VERTEX,
        ShaderStage::Fragment => vis == D3D12_SHADER_VISIBILITY_PIXEL,
        ShaderStage::Task => vis == D3D12_SHADER_VISIBILITY_AMPLIFICATION,
        ShaderStage::Mesh => vis == D3D12_SHADER_VISIBILITY_MESH,
        ShaderStage::Compute => false,
        _ => true,
    }
}

/// Returns `true` when two distinct entries in `rs` claim an intersecting register range in the
/// same `(RegClass, register_space)` regardless of shader visibility.
fn has_any_guest_register_overlap(rs: &NyrsRootSignature) -> bool {
    let mut claims = collect_guest_claims(rs, None);
    claims.sort_unstable();
    let mut current_group: Option<(RegClass, u32)> = None;
    let mut active: Vec<(u64, EntryId)> = Vec::new();
    for claim in claims {
        let group = (claim.class, claim.space);
        if current_group != Some(group) {
            current_group = Some(group);
            active.clear();
        }
        active.retain(|&(prev_end, _)| prev_end > claim.start);
        if active
            .iter()
            .any(|&(_, prev_entry)| prev_entry != claim.entry)
        {
            return true;
        }
        active.push((claim.end, claim.entry));
    }
    false
}

/// Returns `true` when `rs` holds at least one lawful stage-disjoint register duplicate (two
/// distinct entries claiming intersecting registers in the same `(RegClass, register_space)` with
/// non-conflicting `D3D12_SHADER_VISIBILITY`, and no real same-stage guest overlap).
#[must_use]
pub(crate) fn has_stage_disjoint_duplicate(
    rs: &NyrsRootSignature,
    visibilities: Option<&RootSignatureVisibilities>,
) -> bool {
    let Some(vis) = visibilities.filter(|v| v.has_stage_restriction()) else {
        return false;
    };
    has_any_guest_register_overlap(rs) && !has_real_guest_overlap(rs, Some(vis))
}

fn has_visible_overlap(visible_claims: &[GuestClaim], ignore_space: bool) -> bool {
    let mut intervals: Vec<(RegClass, u32, u64, u64, EntryId)> = visible_claims
        .iter()
        .filter(|c| !ignore_space || c.class != RegClass::U)
        .map(|c| {
            let space = if ignore_space { 0 } else { c.space };
            (c.class, space, c.start, c.end, c.entry)
        })
        .collect();
    intervals.sort_unstable();
    let mut current_group: Option<(RegClass, u32)> = None;
    let mut active: Vec<(u64, EntryId)> = Vec::new();
    for (class, space, start, end, entry) in intervals {
        let group = (class, space);
        if current_group != Some(group) {
            current_group = Some(group);
            active.clear();
        }
        active.retain(|&(prev_end, _)| prev_end > start);
        if active.iter().any(|&(_, prev_entry)| prev_entry != entry) {
            return true;
        }
        active.push((end, entry));
    }
    false
}

/// Allocate the highest `u32` register not covered by any half-open interval `[start, end)` in
/// `occupied`, recording the newly allocated register so subsequent allocations stay distinct.
///
/// Runs in `O(n log n)` over interval counts (never iterating descriptor counts, so unbounded
/// `u32::MAX` ranges are handled in constant time) and returns `None` only when all `2^32`
/// registers `0..=u32::MAX` are covered.
fn alloc_unused_register(occupied: &mut Vec<(u64, u64)>) -> Option<u32> {
    const MAX_REG_END: u64 = (u32::MAX as u64) + 1;
    if occupied.is_empty() {
        occupied.push((u64::from(u32::MAX), MAX_REG_END));
        return Some(u32::MAX);
    }
    occupied.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(occupied.len());
    for &(raw_start, raw_end) in occupied.iter() {
        let start = raw_start.min(MAX_REG_END);
        let end = raw_end.min(MAX_REG_END);
        if start >= end {
            continue;
        }
        if let Some(last) = merged.last_mut()
            && start <= last.1
        {
            last.1 = last.1.max(end);
        } else {
            merged.push((start, end));
        }
    }
    let mut cand = u64::from(u32::MAX);
    for &(start, end) in merged.iter().rev() {
        if cand >= end {
            break;
        }
        if cand >= start {
            if start == 0 {
                return None;
            }
            cand = start - 1;
        }
    }
    let chosen = cand as u32;
    occupied.push((cand, cand + 1));
    Some(chosen)
}

/// Pure core of [`prepare_root_sig_for_stage`] without side-effect logging.
pub(super) fn prepare_for_stage<'a>(
    rs: &'a NyrsRootSignature,
    visibilities: Option<&RootSignatureVisibilities>,
    stage: ShaderStage,
    bucket: TranslatorBucket,
) -> Result<Cow<'a, NyrsRootSignature>, StageRootRefusal> {
    if !matches!(bucket, TranslatorBucket::Dxbc | TranslatorBucket::Dxil) {
        return Ok(Cow::Borrowed(rs));
    }
    if !has_any_guest_register_overlap(rs) {
        return Ok(Cow::Borrowed(rs));
    }
    let is_dxbc = bucket == TranslatorBucket::Dxbc;
    match separate_duplicates(rs, visibilities, stage, is_dxbc) {
        // The host takes this signature as it is and the overlap may only be in how a table's
        // ranges are read, so without a view its shaders are translated against it unchanged.
        Err(_) if !has_host_overlap(rs) && !has_stated_duplicate(rs, is_dxbc) => {
            Ok(Cow::Borrowed(rs))
        }
        view => view,
    }
}

/// Whether two entries claim one register by what the signature states: its root parameters, its
/// static samplers and the first range of each table. The registers of later ranges are read as
/// following the first one, which need not be so. A translator given such a signature unchanged
/// binds one of the two entries for both.
fn has_stated_duplicate(rs: &NyrsRootSignature, ignore_space: bool) -> bool {
    let mut stated = rs.clone();
    for param in &mut stated.parameters {
        if let RootParamMeta::Table { ranges, .. } = param {
            ranges.truncate(1);
        }
    }
    has_visible_overlap(&collect_guest_claims(&stated, None), ignore_space)
}

/// The view of a signature with duplicate registers: entries that `stage` cannot see are moved
/// out of the way.
fn separate_duplicates<'a>(
    rs: &'a NyrsRootSignature,
    visibilities: Option<&RootSignatureVisibilities>,
    stage: ShaderStage,
    is_dxbc: bool,
) -> Result<Cow<'a, NyrsRootSignature>, StageRootRefusal> {
    let Some(vis) = visibilities else {
        return Err(StageRootRefusal::MissingVisibilities);
    };
    if has_real_guest_overlap(rs, Some(vis)) {
        return Err(StageRootRefusal::ConflictingVisibleEntries);
    }

    let all_claims = collect_guest_claims(rs, Some(vis));
    let visible_claims: Vec<GuestClaim> = all_claims
        .into_iter()
        .filter(|c| visibility_matches_stage(c.visibility, stage))
        .collect();
    if has_visible_overlap(&visible_claims, is_dxbc) {
        return Err(StageRootRefusal::ConflictingVisibleEntries);
    }

    let mut used_spaces = HashSet::with_capacity(rs.parameters.len() + rs.static_samplers.len());
    for param in &rs.parameters {
        if let Some(space) = param_space(param) {
            used_spaces.insert(space);
        }
    }
    for sampler in &rs.static_samplers {
        used_spaces.insert(sampler.register_space);
    }
    let mut next_space = u32::MAX;

    let mut occupied_regs: [Vec<(u64, u64)>; 4] = Default::default();
    for claim in &visible_claims {
        occupied_regs[claim.class as usize].push((claim.start, claim.end));
    }

    let mut stage_rs = rs.clone();
    for (idx, param) in stage_rs.parameters.iter_mut().enumerate() {
        if visibility_matches_stage(vis.param(idx), stage) {
            continue;
        }
        match param {
            RootParamMeta::Constants {
                shader_register,
                register_space,
                ..
            } => {
                let new_space = alloc_unused_space_checked(&mut used_spaces, &mut next_space)
                    .ok_or(StageRootRefusal::NoUnusedSlot)?;
                if let Some(reg) = alloc_unused_register(&mut occupied_regs[RegClass::B as usize]) {
                    *shader_register = reg;
                }
                *register_space = new_space;
            }
            RootParamMeta::Cbv {
                shader_register,
                register_space,
            } => {
                let new_space = alloc_unused_space_checked(&mut used_spaces, &mut next_space)
                    .ok_or(StageRootRefusal::NoUnusedSlot)?;
                let new_reg = alloc_unused_register(&mut occupied_regs[RegClass::B as usize]);
                if is_dxbc && new_reg.is_none() {
                    return Err(StageRootRefusal::NoUnusedSlot);
                }
                if let Some(reg) = new_reg {
                    *shader_register = reg;
                }
                *register_space = new_space;
            }
            RootParamMeta::Srv {
                shader_register,
                register_space,
            } => {
                let new_space = alloc_unused_space_checked(&mut used_spaces, &mut next_space)
                    .ok_or(StageRootRefusal::NoUnusedSlot)?;
                if let Some(reg) = alloc_unused_register(&mut occupied_regs[RegClass::T as usize]) {
                    *shader_register = reg;
                }
                *register_space = new_space;
            }
            RootParamMeta::Uav {
                shader_register,
                register_space,
            } => {
                let new_space = alloc_unused_space_checked(&mut used_spaces, &mut next_space)
                    .ok_or(StageRootRefusal::NoUnusedSlot)?;
                if let Some(reg) = alloc_unused_register(&mut occupied_regs[RegClass::U as usize]) {
                    *shader_register = reg;
                }
                *register_space = new_space;
            }
            RootParamMeta::Table {
                shader_register,
                register_space,
                ranges,
            } => {
                let new_space = alloc_unused_space_checked(&mut used_spaces, &mut next_space)
                    .ok_or(StageRootRefusal::NoUnusedSlot)?;
                *register_space = new_space;
                if !ranges.is_empty() {
                    // Keep the single 2-dword push-constant member at this ordinal while ensuring
                    // neither DXBC (which ignores UAV table ranges) nor DXIL (which keys by
                    // `(register, space)`) can resolve a visible binding here, even when the
                    // original invisible table held an unbounded (`u32::MAX`) range.
                    if let Some(reg) =
                        alloc_unused_register(&mut occupied_regs[RegClass::U as usize])
                    {
                        *shader_register = reg;
                    }
                    *ranges = vec![TableRange::new(DescriptorKind::UnorderedAccessView, 1)];
                }
            }
            RootParamMeta::ResourceHeap | RootParamMeta::SamplerHeap => {}
        }
    }

    for (idx, sampler) in stage_rs.static_samplers.iter_mut().enumerate() {
        if visibility_matches_stage(vis.static_sampler(idx), stage) {
            continue;
        }
        let new_space = alloc_unused_space_checked(&mut used_spaces, &mut next_space)
            .ok_or(StageRootRefusal::NoUnusedSlot)?;
        let new_reg = alloc_unused_register(&mut occupied_regs[RegClass::S as usize]);
        if is_dxbc && new_reg.is_none() {
            return Err(StageRootRefusal::NoUnusedSlot);
        }
        if let Some(reg) = new_reg {
            sampler.shader_register = reg;
        }
        sampler.register_space = new_space;
    }

    Ok(Cow::Owned(stage_rs))
}

/// Prepare a stage-specific view of `rs` for translating `shader_bytes` at `stage`.
///
/// Console (`NOBC`/`FSSM`), `NYXS`, raw SPIR-V, and signatures without `(class, register, space)`
/// duplicates return `Ok(Cow::Borrowed(rs))`, as does a signature that no view can separate,
/// that the host accepts unchanged and whose stated registers do not overlap. When
/// disambiguation cannot be performed safely for DXBC or DXIL on any other signature, logs one
/// clear bounded line and returns `Err`.
pub(crate) fn prepare_root_sig_for_stage<'a>(
    shader_bytes: &[u8],
    stage: ShaderStage,
    rs: &'a NyrsRootSignature,
    visibilities: Option<&RootSignatureVisibilities>,
) -> Result<Cow<'a, NyrsRootSignature>, StageRootRefusal> {
    let bucket = classify_shader_bucket(shader_bytes);
    prepare_for_stage(rs, visibilities, stage, bucket).inspect_err(|&refusal| {
        log_stage_root_refusal(
            stage,
            bucket,
            refusal,
            rs.parameters.len(),
            rs.static_samplers.len(),
        );
    })
}
