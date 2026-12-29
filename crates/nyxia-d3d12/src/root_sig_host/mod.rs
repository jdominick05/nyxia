//! Host-only root-signature register-space disambiguation and per-stage translator views.
//!
//! In D3D12, `b`, `t`, `u`, and `s` shader registers occupy separate namespaces, and two
//! parameters (or static samplers) with non-overlapping `D3D12_SHADER_VISIBILITY` stages may
//! lawfully claim the same register in the same space. When Nyxia sends a root signature to
//! Gantry, [`crate::root_sig::coalesce_host_table_ranges`] maps every non-sampler descriptor
//! table range (`CBV`, `SRV`, `UAV`) onto [`DescriptorKind::ShaderResourceView`] so it matches
//! the unified host CBV/SRV/UAV heap, and Gantry's overlap check has no shader-visibility axis.
//!
//! Both Gantry (`vkhost/roots.rs`) and `gfx10-spv` use `shader_register` and `register_space`
//! solely for the host overlap check; push-constant offsets, shader reflection, pipeline layouts,
//! and runtime root bindings index strictly by parameter ordinal. Before creating a host root
//! signature, this module clones only those signatures that have a host-only collision (caused
//! by merged table kinds or disjoint shader visibilities) and assigns each colliding entry a
//! fresh `register_space` unused anywhere else in the signature.
//!
//! For SM4/5 DXBC and DXIL shaders — which resolve bindings by register (and space in DXIL)
//! without stage visibility — [`stage_view`] builds a per-stage view that moves parameters and
//! static samplers invisible to the stage out of the way while keeping parameter ordinals,
//! counts, and push-constant offsets identical. Signatures without stage-disjoint duplicates and
//! console-format (`NOBC`/`FSSM`) shaders always pass through untouched (`Cow::Borrowed`).

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use gantry_host_api::descriptor::DescriptorKind;
use gantry_host_api::{GpuResult, HostGpu, RootSignatureId};

use crate::root_sig::{NyrsRootSignature, RootParamMeta, coalesce_host_table_ranges};
use crate::root_sig_container::D3D12_SHADER_VISIBILITY_MAX;
use crate::shader::InlineStaticSampler;
use crate::types::{
    D3D_ROOT_SIGNATURE_VERSION_1_0, D3D_ROOT_SIGNATURE_VERSION_1_1, D3D12_SHADER_VISIBILITY_ALL,
};

mod stage_view;
#[cfg(test)]
mod stage_view_tests;
#[cfg(test)]
mod tests;

pub(super) const D3D12_SHADER_VISIBILITY_VERTEX: u32 = 1;
pub(super) const D3D12_SHADER_VISIBILITY_PIXEL: u32 = 5;
pub(super) const D3D12_SHADER_VISIBILITY_AMPLIFICATION: u32 = 6;
pub(super) const D3D12_SHADER_VISIBILITY_MESH: u32 = 7;

#[cfg(test)]
pub(super) use stage_view::{
    MAX_STAGE_ROOT_REFUSAL_LOG_LINES, StageRootRefusal, format_stage_root_refusal,
    prepare_for_stage, visibility_matches_stage,
};
pub(crate) use stage_view::{
    STAGE_ROOT_OVERLAP_REFUSAL_ERROR, has_stage_disjoint_duplicate, prepare_root_sig_for_stage,
};

/// Per-parameter and per-static-sampler `D3D12_SHADER_VISIBILITY` values recovered from a
/// serialized root-signature blob (`NYRS`+`NYRM` or `DXBC`+`RTS0`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct RootSignatureVisibilities {
    /// Visibility for each D3D12 root parameter in index order (`0` = `ALL`).
    pub(crate) params: Vec<u32>,
    /// Visibility for each static sampler in index order (`0` = `ALL`).
    pub(crate) static_samplers: Vec<u32>,
}

impl RootSignatureVisibilities {
    /// Visibility of root parameter `index`, defaulting to `D3D12_SHADER_VISIBILITY_ALL`.
    #[must_use]
    pub(crate) fn param(&self, index: usize) -> u32 {
        self.params
            .get(index)
            .copied()
            .unwrap_or(D3D12_SHADER_VISIBILITY_ALL)
    }

    /// Visibility of static sampler `index`, defaulting to `D3D12_SHADER_VISIBILITY_ALL`.
    #[must_use]
    pub(crate) fn static_sampler(&self, index: usize) -> u32 {
        self.static_samplers
            .get(index)
            .copied()
            .unwrap_or(D3D12_SHADER_VISIBILITY_ALL)
    }

    /// Returns `true` if any parameter or static sampler restricts visibility to a specific stage.
    #[must_use]
    pub(crate) fn has_stage_restriction(&self) -> bool {
        self.params
            .iter()
            .chain(self.static_samplers.iter())
            .any(|&v| v != D3D12_SHADER_VISIBILITY_ALL)
    }

    /// Return a normalized copy with exact lengths `param_count` and `static_sampler_count`,
    /// filling omitted trailing entries with `D3D12_SHADER_VISIBILITY_ALL`.
    #[must_use]
    pub(crate) fn normalized_for(&self, param_count: usize, static_sampler_count: usize) -> Self {
        Self {
            params: (0..param_count).map(|i| self.param(i)).collect(),
            static_samplers: (0..static_sampler_count)
                .map(|i| self.static_sampler(i))
                .collect(),
        }
    }
}

/// Exact byte length of `nyrs.encode()` without allocating.
#[must_use]
fn encoded_nyrs_byte_len(nyrs: &NyrsRootSignature) -> usize {
    // 4-byte magic + 4-byte version + 4-byte parameter count.
    let mut len = 12usize;
    for param in &nyrs.parameters {
        len = len.saturating_add(match param {
            // tag (1) + shader_register (4) + register_space (4) + dword_count (4).
            RootParamMeta::Constants { .. } => 13,
            // tag (1) + shader_register (4) + register_space (4).
            RootParamMeta::Cbv { .. }
            | RootParamMeta::Srv { .. }
            | RootParamMeta::Uav { .. }
            | RootParamMeta::ResourceHeap
            | RootParamMeta::SamplerHeap => 9,
            // tag (1) + shader_register (4) + register_space (4) + range_count (4)
            // + 5 bytes per range (kind u8 + count u32).
            RootParamMeta::Table { ranges, .. } => {
                13usize.saturating_add(ranges.len().saturating_mul(5))
            }
        });
    }
    // 4-byte sampler count + 31 bytes per static sampler.
    len.saturating_add(4)
        .saturating_add(nyrs.static_samplers.len().saturating_mul(31))
}

/// Parse per-parameter and per-static-sampler shader visibilities from the optional trailing
/// `NYRM` metadata section of an already-decoded `NYRS` blob.
///
/// Returns an empty [`RootSignatureVisibilities`] (treating every entry as
/// `D3D12_SHADER_VISIBILITY_ALL`) when no valid `NYRM` trailer is present.
#[must_use]
pub(crate) fn parse_nyrm_visibilities(
    bytes: &[u8],
    nyrs: &NyrsRootSignature,
) -> RootSignatureVisibilities {
    let mut pos = encoded_nyrs_byte_len(nyrs);
    let Some(magic_end) = pos.checked_add(4) else {
        return RootSignatureVisibilities::default();
    };
    if bytes.get(pos..magic_end) != Some(b"NYRM") {
        return RootSignatureVisibilities::default();
    }
    pos = magic_end;

    let read_u32 = |pos: &mut usize| -> Option<u32> {
        let end = pos.checked_add(4)?;
        let b = bytes.get(*pos..end)?;
        *pos = end;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };

    let Some(origin_version) = read_u32(&mut pos) else {
        return RootSignatureVisibilities::default();
    };
    if origin_version != D3D_ROOT_SIGNATURE_VERSION_1_0
        && origin_version != D3D_ROOT_SIGNATURE_VERSION_1_1
    {
        return RootSignatureVisibilities::default();
    }
    // Skip flags.
    if read_u32(&mut pos).is_none() {
        return RootSignatureVisibilities::default();
    }

    let Some(pv_len) = read_u32(&mut pos).map(|n| n as usize) else {
        return RootSignatureVisibilities::default();
    };
    let mut params = Vec::with_capacity(pv_len.min(64));
    for _ in 0..pv_len {
        let Some(v) = read_u32(&mut pos) else {
            return RootSignatureVisibilities::default();
        };
        params.push(v);
    }

    // Skip param_descriptor_flags.
    let Some(pdf_len) = read_u32(&mut pos).map(|n| n as usize) else {
        return RootSignatureVisibilities::default();
    };
    let Some(pdf_bytes) = pdf_len.checked_mul(4) else {
        return RootSignatureVisibilities::default();
    };
    let Some(next_pos) = pos.checked_add(pdf_bytes) else {
        return RootSignatureVisibilities::default();
    };
    if next_pos > bytes.len() {
        return RootSignatureVisibilities::default();
    }
    pos = next_pos;

    // Skip table_range_flags.
    let Some(trf_len) = read_u32(&mut pos).map(|n| n as usize) else {
        return RootSignatureVisibilities::default();
    };
    for _ in 0..trf_len {
        let Some(inner_len) = read_u32(&mut pos).map(|n| n as usize) else {
            return RootSignatureVisibilities::default();
        };
        let Some(inner_bytes) = inner_len.checked_mul(4) else {
            return RootSignatureVisibilities::default();
        };
        let Some(after_inner) = pos.checked_add(inner_bytes) else {
            return RootSignatureVisibilities::default();
        };
        if after_inner > bytes.len() {
            return RootSignatureVisibilities::default();
        }
        pos = after_inner;
    }

    let Some(sv_len) = read_u32(&mut pos).map(|n| n as usize) else {
        return RootSignatureVisibilities::default();
    };
    let mut static_samplers = Vec::with_capacity(sv_len.min(64));
    for _ in 0..sv_len {
        let Some(v) = read_u32(&mut pos) else {
            return RootSignatureVisibilities::default();
        };
        static_samplers.push(v);
    }

    RootSignatureVisibilities {
        params,
        static_samplers,
    }
}

/// D3D12 register namespace class (`b`, `t`, `u`, `s`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum RegClass {
    B = 0,
    T = 1,
    U = 2,
    S = 3,
}

fn descriptor_kind_class(kind: DescriptorKind) -> Option<RegClass> {
    match kind {
        DescriptorKind::ConstantBufferView => Some(RegClass::B),
        DescriptorKind::ShaderResourceView => Some(RegClass::T),
        DescriptorKind::UnorderedAccessView => Some(RegClass::U),
        DescriptorKind::Sampler => Some(RegClass::S),
        _ => None,
    }
}

/// Whether two `D3D12_SHADER_VISIBILITY` values can be visible to the same shader stage.
///
/// Unknown enumerants (`> D3D12_SHADER_VISIBILITY_MAX`) are treated fail-closed as `ALL`.
fn visibilities_conflict(a: u32, b: u32) -> bool {
    a == D3D12_SHADER_VISIBILITY_ALL
        || b == D3D12_SHADER_VISIBILITY_ALL
        || a > D3D12_SHADER_VISIBILITY_MAX
        || b > D3D12_SHADER_VISIBILITY_MAX
        || a == b
}

/// Identifies a single register-bearing entry in a [`NyrsRootSignature`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum EntryId {
    Param(usize),
    StaticSampler(usize),
}

/// One half-open register interval `[start, end)` in `(class, space)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct HostInterval {
    class: RegClass,
    space: u32,
    start: u64,
    end: u64,
}

/// One guest-level register claim with its owning entry and shader visibility.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct GuestClaim {
    pub(super) class: RegClass,
    pub(super) space: u32,
    pub(super) start: u64,
    pub(super) end: u64,
    pub(super) entry: EntryId,
    pub(super) visibility: u32,
}

/// Returns `true` when every descriptor table in `rs` is valid for host coalescing (non-empty,
/// non-zero counts, known descriptor kinds, unmixed sampler vs view, and `u32` total count).
///
/// If any table is invalid, the host rejects it in its per-parameter checks before reaching
/// overlap detection, so the signature must pass through untouched.
fn all_tables_coalesceable(rs: &NyrsRootSignature) -> bool {
    for param in &rs.parameters {
        let RootParamMeta::Table {
            shader_register,
            ranges,
            ..
        } = param
        else {
            continue;
        };
        if ranges.is_empty() || ranges.iter().any(|r| r.count == 0) {
            return false;
        }
        let mut saw_sampler = false;
        let mut saw_view = false;
        let mut total = 0u32;
        for r in ranges {
            let Some(class) = descriptor_kind_class(r.kind) else {
                return false;
            };
            if class == RegClass::S {
                saw_sampler = true;
            } else {
                saw_view = true;
            }
            let Some(next) = total.checked_add(r.count) else {
                return false;
            };
            total = next;
        }
        if saw_sampler && saw_view {
            return false;
        }
        let host_end = u64::from(*shader_register) + u64::from(total);
        if host_end - 1 > u64::from(u32::MAX) {
            return false;
        }
    }
    true
}

/// Host register interval for one root parameter after `coalesce_host_table_ranges`.
fn param_host_interval(param: &RootParamMeta) -> Option<HostInterval> {
    match param {
        RootParamMeta::Constants {
            shader_register,
            register_space,
            ..
        }
        | RootParamMeta::Cbv {
            shader_register,
            register_space,
        } => {
            let start = u64::from(*shader_register);
            Some(HostInterval {
                class: RegClass::B,
                space: *register_space,
                start,
                end: start + 1,
            })
        }
        RootParamMeta::Srv {
            shader_register,
            register_space,
        } => {
            let start = u64::from(*shader_register);
            Some(HostInterval {
                class: RegClass::T,
                space: *register_space,
                start,
                end: start + 1,
            })
        }
        RootParamMeta::Uav {
            shader_register,
            register_space,
        } => {
            let start = u64::from(*shader_register);
            Some(HostInterval {
                class: RegClass::U,
                space: *register_space,
                start,
                end: start + 1,
            })
        }
        RootParamMeta::Table {
            shader_register,
            register_space,
            ranges,
        } => {
            let coalesced = coalesce_host_table_ranges(ranges);
            let single = coalesced.first()?;
            let class = descriptor_kind_class(single.kind)?;
            let start = u64::from(*shader_register);
            let end = start.saturating_add(u64::from(single.count));
            Some(HostInterval {
                class,
                space: *register_space,
                start,
                end,
            })
        }
        RootParamMeta::ResourceHeap | RootParamMeta::SamplerHeap => None,
    }
}

/// Whether `param` is a descriptor table whose host kind or host `t`-register span differs from
/// its guest D3D12 declaration because `coalesce_host_table_ranges` maps CBV/UAV ranges to SRV.
fn is_kind_merged_table(param: &RootParamMeta) -> bool {
    matches!(
        param,
        RootParamMeta::Table { ranges, .. }
            if ranges.iter().any(|r| {
                matches!(
                    r.kind,
                    DescriptorKind::ConstantBufferView | DescriptorKind::UnorderedAccessView
                )
            })
    )
}

/// Check whether Gantry's overlap rule (`vkhost/roots.rs::overlaps`) will reject `rs`.
fn has_host_overlap(rs: &NyrsRootSignature) -> bool {
    let mut intervals = Vec::with_capacity(rs.parameters.len() + rs.static_samplers.len());
    for param in &rs.parameters {
        if let Some(iv) = param_host_interval(param) {
            intervals.push(iv);
        }
    }
    for sampler in &rs.static_samplers {
        let start = u64::from(sampler.shader_register);
        intervals.push(HostInterval {
            class: RegClass::S,
            space: sampler.register_space,
            start,
            end: start + 1,
        });
    }
    intervals.sort_unstable();
    intervals.windows(2).any(|pair| {
        pair[0].class == pair[1].class
            && pair[0].space == pair[1].space
            && pair[1].start < pair[0].end
    })
}

/// Collect all non-empty guest-level register claims from `rs` paired with each entry's
/// `D3D12_SHADER_VISIBILITY` (defaulting to `ALL` when `visibilities` is `None`).
pub(super) fn collect_guest_claims(
    rs: &NyrsRootSignature,
    visibilities: Option<&RootSignatureVisibilities>,
) -> Vec<GuestClaim> {
    let mut claims = Vec::with_capacity(rs.parameters.len() + rs.static_samplers.len());
    for (idx, param) in rs.parameters.iter().enumerate() {
        let vis = visibilities.map_or(D3D12_SHADER_VISIBILITY_ALL, |v| v.param(idx));
        let entry = EntryId::Param(idx);
        match param {
            RootParamMeta::Constants {
                shader_register,
                register_space,
                ..
            }
            | RootParamMeta::Cbv {
                shader_register,
                register_space,
            } => {
                let start = u64::from(*shader_register);
                claims.push(GuestClaim {
                    class: RegClass::B,
                    space: *register_space,
                    start,
                    end: start + 1,
                    entry,
                    visibility: vis,
                });
            }
            RootParamMeta::Srv {
                shader_register,
                register_space,
            } => {
                let start = u64::from(*shader_register);
                claims.push(GuestClaim {
                    class: RegClass::T,
                    space: *register_space,
                    start,
                    end: start + 1,
                    entry,
                    visibility: vis,
                });
            }
            RootParamMeta::Uav {
                shader_register,
                register_space,
            } => {
                let start = u64::from(*shader_register);
                claims.push(GuestClaim {
                    class: RegClass::U,
                    space: *register_space,
                    start,
                    end: start + 1,
                    entry,
                    visibility: vis,
                });
            }
            RootParamMeta::Table {
                shader_register,
                register_space,
                ranges,
            } => {
                let mut next = [0u64; 4];
                for range in ranges {
                    let Some(class) = descriptor_kind_class(range.kind) else {
                        continue;
                    };
                    if range.count == 0 {
                        continue;
                    }
                    let start = u64::from(*shader_register).saturating_add(next[class as usize]);
                    let end = start.saturating_add(u64::from(range.count));
                    next[class as usize] =
                        next[class as usize].saturating_add(u64::from(range.count));
                    claims.push(GuestClaim {
                        class,
                        space: *register_space,
                        start,
                        end,
                        entry,
                        visibility: vis,
                    });
                }
            }
            RootParamMeta::ResourceHeap | RootParamMeta::SamplerHeap => {}
        }
    }
    for (idx, sampler) in rs.static_samplers.iter().enumerate() {
        let vis = visibilities.map_or(D3D12_SHADER_VISIBILITY_ALL, |v| v.static_sampler(idx));
        let start = u64::from(sampler.shader_register);
        claims.push(GuestClaim {
            class: RegClass::S,
            space: sampler.register_space,
            start,
            end: start + 1,
            entry: EntryId::StaticSampler(idx),
            visibility: vis,
        });
    }
    claims
}

/// Check whether `rs` has a real D3D12 register overlap (same register class, same space,
/// intersecting register ranges, and conflicting `D3D12_SHADER_VISIBILITY`).
pub(super) fn has_real_guest_overlap(
    rs: &NyrsRootSignature,
    visibilities: Option<&RootSignatureVisibilities>,
) -> bool {
    let mut claims = collect_guest_claims(rs, visibilities);
    claims.sort_unstable();
    // Sweep per `(class, space)` maintaining all active intervals whose `end > claim.start`.
    // Checking the full active set catches non-adjacent conflicts when an intervening
    // stage-disjoint interval sits inside a wider span.
    let mut current_group: Option<(RegClass, u32)> = None;
    let mut active: Vec<(u64, EntryId, u32)> = Vec::new();
    for claim in claims {
        let group = (claim.class, claim.space);
        if current_group != Some(group) {
            current_group = Some(group);
            active.clear();
        }
        active.retain(|&(prev_end, _, _)| prev_end > claim.start);
        if active.iter().any(|&(_, prev_entry, prev_vis)| {
            prev_entry != claim.entry && visibilities_conflict(prev_vis, claim.visibility)
        }) {
            return true;
        }
        active.push((claim.end, claim.entry, claim.visibility));
    }
    false
}

pub(super) fn param_space(param: &RootParamMeta) -> Option<u32> {
    match param {
        RootParamMeta::Constants { register_space, .. }
        | RootParamMeta::Cbv { register_space, .. }
        | RootParamMeta::Srv { register_space, .. }
        | RootParamMeta::Uav { register_space, .. }
        | RootParamMeta::Table { register_space, .. } => Some(*register_space),
        RootParamMeta::ResourceHeap | RootParamMeta::SamplerHeap => None,
    }
}

fn set_param_space(param: &mut RootParamMeta, new_space: u32) {
    match param {
        RootParamMeta::Constants { register_space, .. }
        | RootParamMeta::Cbv { register_space, .. }
        | RootParamMeta::Srv { register_space, .. }
        | RootParamMeta::Uav { register_space, .. }
        | RootParamMeta::Table { register_space, .. } => *register_space = new_space,
        RootParamMeta::ResourceHeap | RootParamMeta::SamplerHeap => {}
    }
}

pub(super) fn alloc_unused_space_checked(
    used_spaces: &mut HashSet<u32>,
    next_space: &mut u32,
) -> Option<u32> {
    let start = *next_space;
    while used_spaces.contains(next_space) {
        *next_space = next_space.wrapping_sub(1);
        if *next_space == start {
            return None;
        }
    }
    let chosen = *next_space;
    used_spaces.insert(chosen);
    *next_space = next_space.wrapping_sub(1);
    Some(chosen)
}

fn alloc_unused_space(used_spaces: &mut HashSet<u32>, next_space: &mut u32) -> u32 {
    alloc_unused_space_checked(used_spaces, next_space)
        .expect("root signature cannot exhaust all 2^32 register spaces")
}

fn collides_with_accepted(
    accepted: &HashMap<(RegClass, u32), Vec<(u64, u64)>>,
    iv: HostInterval,
) -> bool {
    let Some(spans) = accepted.get(&(iv.class, iv.space)) else {
        return false;
    };
    spans
        .iter()
        .any(|&(start, end)| iv.start < end && start < iv.end)
}

/// Prepare a host-facing copy of `rs` with false register-space collisions removed.
///
/// Returns `Cow::Borrowed(rs)` when:
/// - any descriptor table is invalid for coalescing (so the host returns its exact error),
/// - the signature has no host-level register overlap (preserving bit-identical host
///   descriptions for cached pipelines), or
/// - the signature has a real D3D12 register overlap (so the host refuses it).
///
/// Otherwise clones `rs` and moves every entry that collides on the host (only because of
/// kind-merged descriptor tables or stage-disjoint `D3D12_SHADER_VISIBILITY`) into a fresh
/// `register_space` unused anywhere else in the signature.
#[must_use]
pub(crate) fn prepare_for_host<'a>(
    rs: &'a NyrsRootSignature,
    visibilities: Option<&RootSignatureVisibilities>,
) -> Cow<'a, NyrsRootSignature> {
    if !all_tables_coalesceable(rs)
        || !has_host_overlap(rs)
        || has_real_guest_overlap(rs, visibilities)
    {
        return Cow::Borrowed(rs);
    }

    let mut host_rs = rs.clone();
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
    let mut accepted: HashMap<(RegClass, u32), Vec<(u64, u64)>> = HashMap::new();

    // Phase 1: place entries whose host register class/span matches their guest declaration
    // (root constants, root descriptors, pure-SRV / pure-sampler tables, and static samplers).
    // Any collision here comes solely from stage-disjoint shader visibilities.
    for param in &mut host_rs.parameters {
        if is_kind_merged_table(param) {
            continue;
        }
        let Some(mut iv) = param_host_interval(param) else {
            continue;
        };
        if collides_with_accepted(&accepted, iv) {
            let new_space = alloc_unused_space(&mut used_spaces, &mut next_space);
            set_param_space(param, new_space);
            iv.space = new_space;
        }
        accepted
            .entry((iv.class, iv.space))
            .or_default()
            .push((iv.start, iv.end));
    }
    for sampler in &mut host_rs.static_samplers {
        let start = u64::from(sampler.shader_register);
        let mut iv = HostInterval {
            class: RegClass::S,
            space: sampler.register_space,
            start,
            end: start + 1,
        };
        if collides_with_accepted(&accepted, iv) {
            let new_space = alloc_unused_space(&mut used_spaces, &mut next_space);
            sampler.register_space = new_space;
            iv.space = new_space;
        }
        accepted
            .entry((iv.class, iv.space))
            .or_default()
            .push((iv.start, iv.end));
    }

    // Phase 2: place kind-merged view tables (`CBV`/`UAV` mapped onto `SRV`), moving only those
    // that collide with an already-placed host interval.
    for param in &mut host_rs.parameters {
        if !is_kind_merged_table(param) {
            continue;
        }
        let Some(mut iv) = param_host_interval(param) else {
            continue;
        };
        if collides_with_accepted(&accepted, iv) {
            let new_space = alloc_unused_space(&mut used_spaces, &mut next_space);
            set_param_space(param, new_space);
            iv.space = new_space;
        }
        accepted
            .entry((iv.class, iv.space))
            .or_default()
            .push((iv.start, iv.end));
    }

    Cow::Owned(host_rs)
}

/// Create a Gantry [`RootSignatureId`] from `rs`, disambiguating host-only register collisions
/// when every parameter and static sampler has default (`ALL`) visibility.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn create_on_host(
    rs: &NyrsRootSignature,
    host: &dyn HostGpu,
) -> GpuResult<RootSignatureId> {
    create_on_host_with_visibilities(rs, None, host)
}

/// Create a Gantry [`RootSignatureId`] from `rs`, disambiguating host-only register collisions
/// caused by merged table descriptor kinds or stage-disjoint `D3D12_SHADER_VISIBILITY`.
pub(crate) fn create_on_host_with_visibilities(
    rs: &NyrsRootSignature,
    visibilities: Option<&RootSignatureVisibilities>,
    host: &dyn HostGpu,
) -> GpuResult<RootSignatureId> {
    let host_rs = prepare_for_host(rs, visibilities);
    host_rs.create_on_host(host)
}

/// Create an augmented Gantry [`RootSignatureId`] from `rs` and `inline_samplers`,
/// disambiguating host-only register collisions with default (`ALL`) visibility.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn create_augmented_on_host(
    rs: &NyrsRootSignature,
    host: &dyn HostGpu,
    inline_samplers: &[InlineStaticSampler],
) -> GpuResult<RootSignatureId> {
    create_augmented_on_host_with_visibilities(rs, None, host, inline_samplers)
}

/// Create an augmented Gantry [`RootSignatureId`] from `rs` and `inline_samplers`,
/// disambiguating host-only register collisions caused by merged table kinds or
/// stage-disjoint `D3D12_SHADER_VISIBILITY`.
pub(crate) fn create_augmented_on_host_with_visibilities(
    rs: &NyrsRootSignature,
    visibilities: Option<&RootSignatureVisibilities>,
    host: &dyn HostGpu,
    inline_samplers: &[InlineStaticSampler],
) -> GpuResult<RootSignatureId> {
    let host_rs = prepare_for_host(rs, visibilities);
    host_rs.create_augmented_on_host(host, inline_samplers)
}
