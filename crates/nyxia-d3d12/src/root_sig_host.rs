//! Host-only root-signature register-space disambiguation.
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
//! Signatures with no host collision pass through untouched (`Cow::Borrowed`), preserving exact
//! host descriptions for cached pipelines. Signatures with a real D3D12 overlap (or an invalid
//! descriptor table) also pass through untouched so the host refuses them with its exact error.
//! Guest metadata, content digests, deserializers, and shader translation always keep the
//! original guest registers.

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

/// Per-parameter and per-static-sampler `D3D12_SHADER_VISIBILITY` values recovered from a
/// serialized root-signature blob (`NYRS`+`NYRM` or `DXBC`+`RTS0`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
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
enum RegClass {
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
enum EntryId {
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
struct GuestClaim {
    class: RegClass,
    space: u32,
    start: u64,
    end: u64,
    entry: EntryId,
    visibility: u32,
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

/// Check whether `rs` has a real D3D12 register overlap (same register class, same space,
/// intersecting register ranges, and conflicting `D3D12_SHADER_VISIBILITY`).
fn has_real_guest_overlap(
    rs: &NyrsRootSignature,
    visibilities: Option<&RootSignatureVisibilities>,
) -> bool {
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

fn param_space(param: &RootParamMeta) -> Option<u32> {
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

fn alloc_unused_space(used_spaces: &mut HashSet<u32>, next_space: &mut u32) -> u32 {
    while used_spaces.contains(next_space) {
        *next_space = next_space.wrapping_sub(1);
    }
    let chosen = *next_space;
    used_spaces.insert(chosen);
    *next_space = next_space.wrapping_sub(1);
    chosen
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

#[cfg(test)]
mod tests {
    use super::*;

    use std::ffi::c_void;
    use std::sync::{Arc, Mutex};

    use gantry_host_api::command::{
        Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
        DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
        ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
    };
    use gantry_host_api::descriptor::{
        Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange, SamplerDesc, SamplerDescEx,
    };
    use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::pipeline::{
        ComputePipelineDesc, GraphicsPipelineDesc, RootParameter, RootSignatureDesc,
        RootSignatureDescEx, StaticSampler, TableRange,
    };
    use gantry_host_api::resource::{
        BufferDesc, GpuAddress, MappedRange, TextureDesc, TextureViewDesc,
    };
    use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
    use gantry_host_api::{
        BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GpuError,
        GraphicsPipelineId, SwapchainId, TextureId, TextureViewId,
    };

    use crate::com::{E_FAIL, IID_ID3D12ROOT_SIGNATURE, S_OK};
    use crate::compute_translation::{
        InlineSamplerRootSigCache, get_or_create_augmented_root_signature_with_force_in,
    };
    use crate::device::create_device;
    use crate::host_handle::DeferredHostHandleReaper;
    use crate::root_sig::{
        ID3D12RootSignature, create_root_signature_deserializer,
        create_versioned_root_signature_deserializer, serialize_root_signature_desc,
        serialize_versioned_root_signature_desc,
    };
    use crate::root_sig_container::decode_root_signature_blob_with_visibilities;
    use crate::types::{
        D3D12_DESCRIPTOR_RANGE, D3D12_DESCRIPTOR_RANGE_TYPE_SRV, D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
        D3D12_DESCRIPTOR_RANGE1, D3D12_ROOT_DESCRIPTOR, D3D12_ROOT_DESCRIPTOR_TABLE,
        D3D12_ROOT_DESCRIPTOR_TABLE1, D3D12_ROOT_DESCRIPTOR1, D3D12_ROOT_PARAMETER,
        D3D12_ROOT_PARAMETER_TYPE_CBV, D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
        D3D12_ROOT_PARAMETER_UNION, D3D12_ROOT_PARAMETER1, D3D12_ROOT_PARAMETER1_UNION,
        D3D12_ROOT_SIGNATURE_DESC, D3D12_ROOT_SIGNATURE_DESC1, D3D12_ROOT_SIGNATURE_FLAG_NONE,
        D3D12_STATIC_SAMPLER_DESC, D3D12_VERSIONED_ROOT_SIGNATURE_DESC,
        D3D12_VERSIONED_ROOT_SIGNATURE_DESC_UNION,
    };

    const D3D12_SHADER_VISIBILITY_VERTEX: u32 = 1;
    const D3D12_SHADER_VISIBILITY_PIXEL: u32 = 5;

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum CapturedParam {
        Constants {
            shader_register: u32,
            register_space: u32,
            dword_count: u32,
        },
        Cbv {
            shader_register: u32,
            register_space: u32,
        },
        Srv {
            shader_register: u32,
            register_space: u32,
        },
        Uav {
            shader_register: u32,
            register_space: u32,
        },
        Table {
            shader_register: u32,
            register_space: u32,
            ranges: Vec<TableRange>,
        },
        ResourceHeap,
        SamplerHeap,
    }

    #[derive(Clone, Debug, PartialEq)]
    struct CapturedHostRootSig {
        extended: bool,
        parameters: Vec<CapturedParam>,
        static_samplers: Vec<(u32, u32, SamplerDescEx)>,
    }

    /// `MockHost` wrapper enforcing Gantry's `vkhost/roots.rs` validation (including
    /// `"root register overlap"`, table range checks, and push-constant limits) while
    /// capturing the exact host description received.
    struct OverlapCheckingMockHost {
        inner: MockHost,
        features: Features,
        captured: Mutex<Vec<CapturedHostRootSig>>,
    }

    impl OverlapCheckingMockHost {
        fn new() -> Self {
            Self::with_extended_samplers(false)
        }

        fn with_extended_samplers(extended_samplers: bool) -> Self {
            let inner = MockHost::new();
            let mut features = *inner.features();
            features.extended_samplers = extended_samplers;
            Self {
                inner,
                features,
                captured: Mutex::new(Vec::new()),
            }
        }

        fn captured(&self) -> Vec<CapturedHostRootSig> {
            self.captured.lock().unwrap().clone()
        }

        fn last_captured(&self) -> CapturedHostRootSig {
            self.captured
                .lock()
                .unwrap()
                .last()
                .expect("expected at least one captured root signature")
                .clone()
        }

        fn validate_like_vkhost(
            parameters: &[RootParameter<'_>],
            static_samplers: &[(u32, u32)],
        ) -> GpuResult<Vec<CapturedParam>> {
            let mut registers: Vec<(RegClass, u32, u64, u64)> = Vec::new();
            let mut captured = Vec::with_capacity(parameters.len());
            let mut cost = 0u64;
            let mut at = 0u64;

            for parameter in parameters {
                match *parameter {
                    RootParameter::Constants {
                        shader_register,
                        register_space,
                        dword_count,
                    } => {
                        if dword_count == 0 || u64::from(dword_count) > 64 {
                            return Err(GpuError::InvalidArgument("root constants size"));
                        }
                        let start = u64::from(shader_register);
                        registers.push((RegClass::B, register_space, start, start + 1));
                        cost += u64::from(dword_count);
                        at += u64::from(dword_count);
                        captured.push(CapturedParam::Constants {
                            shader_register,
                            register_space,
                            dword_count,
                        });
                    }
                    RootParameter::Cbv {
                        shader_register,
                        register_space,
                    } => {
                        let start = u64::from(shader_register);
                        registers.push((RegClass::B, register_space, start, start + 1));
                        cost += 2;
                        at = at.next_multiple_of(4) + 4;
                        captured.push(CapturedParam::Cbv {
                            shader_register,
                            register_space,
                        });
                    }
                    RootParameter::Srv {
                        shader_register,
                        register_space,
                    } => {
                        let start = u64::from(shader_register);
                        registers.push((RegClass::T, register_space, start, start + 1));
                        cost += 2;
                        at = at.next_multiple_of(4) + 4;
                        captured.push(CapturedParam::Srv {
                            shader_register,
                            register_space,
                        });
                    }
                    RootParameter::Uav {
                        shader_register,
                        register_space,
                    } => {
                        let start = u64::from(shader_register);
                        registers.push((RegClass::U, register_space, start, start + 1));
                        cost += 2;
                        at = at.next_multiple_of(4) + 4;
                        captured.push(CapturedParam::Uav {
                            shader_register,
                            register_space,
                        });
                    }
                    RootParameter::Table {
                        shader_register,
                        register_space,
                        ranges,
                    } => {
                        if ranges.is_empty() || ranges.iter().any(|r| r.count == 0) {
                            return Err(GpuError::InvalidArgument("empty descriptor table"));
                        }
                        let classes = ranges
                            .iter()
                            .map(|r| {
                                descriptor_kind_class(r.kind)
                                    .ok_or(GpuError::Unsupported("descriptor kind"))
                            })
                            .collect::<GpuResult<Vec<_>>>()?;
                        let has_sampler = classes.contains(&RegClass::S);
                        if has_sampler && classes.iter().any(|&c| c != RegClass::S) {
                            return Err(GpuError::Unsupported(
                                "descriptor table mixes samplers and views",
                            ));
                        }
                        let mut next = [0u64; 4];
                        for (range, class) in ranges.iter().zip(classes) {
                            let first = u64::from(shader_register) + next[class as usize];
                            let end = first + u64::from(range.count);
                            if end - 1 > u64::from(u32::MAX) {
                                return Err(GpuError::InvalidArgument("root register range"));
                            }
                            registers.push((class, register_space, first, end));
                            next[class as usize] += u64::from(range.count);
                        }
                        cost += 1;
                        at = at.next_multiple_of(2) + 2 * ranges.len() as u64;
                        captured.push(CapturedParam::Table {
                            shader_register,
                            register_space,
                            ranges: ranges.to_vec(),
                        });
                    }
                    RootParameter::ResourceHeap => {
                        at = at.next_multiple_of(4) + 4;
                        captured.push(CapturedParam::ResourceHeap);
                    }
                    RootParameter::SamplerHeap => {
                        at = at.next_multiple_of(4) + 4;
                        captured.push(CapturedParam::SamplerHeap);
                    }
                    _ => return Err(GpuError::Unsupported("root parameter")),
                }
            }

            RootParameter::check_heap_roots(parameters)?;

            for &(register_space, shader_register) in static_samplers {
                let start = u64::from(shader_register);
                registers.push((RegClass::S, register_space, start, start + 1));
            }

            registers.sort_unstable();
            if registers.windows(2).any(|pair| {
                pair[0].0 == pair[1].0 && pair[0].1 == pair[1].1 && pair[1].2 < pair[0].3
            }) {
                return Err(GpuError::InvalidArgument("root register overlap"));
            }

            if cost > 64 {
                return Err(GpuError::Unsupported("root signature exceeds 64 dwords"));
            }
            if !static_samplers.is_empty() {
                at = at.next_multiple_of(2) + 2;
            }
            if at > 64 {
                return Err(GpuError::Unsupported(
                    "root signature exceeds push constants",
                ));
            }

            Ok(captured)
        }
    }

    impl HostGpu for OverlapCheckingMockHost {
        fn adapter_info(&self) -> &AdapterInfo {
            self.inner.adapter_info()
        }
        fn device_info(&self) -> DeviceInfo {
            self.inner.device_info()
        }
        fn features(&self) -> &Features {
            &self.features
        }
        fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            self.inner.create_buffer(desc)
        }
        fn destroy_buffer(&self, buffer: BufferId) {
            self.inner.destroy_buffer(buffer);
        }
        fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
            self.inner.buffer_desc(buffer)
        }
        fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
            self.inner.buffer_address(buffer)
        }
        fn map_buffer(
            &self,
            buffer: BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<MappedRange<'_>> {
            self.inner.map_buffer(buffer, offset, size)
        }
        fn unmap_buffer(&self, range: MappedRange<'_>) {
            self.inner.unmap_buffer(range);
        }
        fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, texture: TextureId) {
            self.inner.destroy_texture(texture);
        }
        fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
            self.inner.texture_desc(texture)
        }
        fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
            self.inner.create_texture_view(desc)
        }
        fn destroy_texture_view(&self, view: TextureViewId) {
            self.inner.destroy_texture_view(view);
        }
        fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
            self.inner.create_descriptor_heap(desc)
        }
        fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
            self.inner.destroy_descriptor_heap(heap);
        }
        fn write_descriptors(
            &self,
            heap: DescriptorHeapId,
            first: u32,
            descriptors: &[Descriptor],
        ) -> GpuResult<()> {
            self.inner.write_descriptors(heap, first, descriptors)
        }
        fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }
        fn descriptors_written(&self, range: DescriptorRange) {
            self.inner.descriptors_written(range);
        }
        fn create_root_signature(
            &self,
            desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
            let sampler_regs: Vec<(u32, u32)> = desc
                .static_samplers
                .iter()
                .map(|s| (s.register_space, s.shader_register))
                .collect();
            let params = Self::validate_like_vkhost(desc.parameters, &sampler_regs)?;
            let id = if desc
                .parameters
                .iter()
                .any(|p| matches!(p, RootParameter::ResourceHeap | RootParameter::SamplerHeap))
            {
                self.inner
                    .create_root_signature(&RootSignatureDesc::new(&[]))?
            } else {
                self.inner.create_root_signature(desc)?
            };
            let static_samplers = desc
                .static_samplers
                .iter()
                .map(|s| {
                    (
                        s.shader_register,
                        s.register_space,
                        SamplerDescEx::from_legacy(&s.desc),
                    )
                })
                .collect();
            self.captured.lock().unwrap().push(CapturedHostRootSig {
                extended: false,
                parameters: params,
                static_samplers,
            });
            Ok(id)
        }
        fn create_root_signature_ex(
            &self,
            desc: &RootSignatureDescEx<'_>,
        ) -> GpuResult<RootSignatureId> {
            if !self.features.extended_samplers {
                return Err(GpuError::Unsupported("extended samplers"));
            }
            let sampler_regs: Vec<(u32, u32)> = desc
                .static_samplers
                .iter()
                .map(|s| (s.register_space, s.shader_register))
                .collect();
            let params = Self::validate_like_vkhost(desc.parameters, &sampler_regs)?;
            let id = self
                .inner
                .create_root_signature(&RootSignatureDesc::new(&[]))?;
            let static_samplers = desc
                .static_samplers
                .iter()
                .map(|s| (s.shader_register, s.register_space, s.desc))
                .collect();
            self.captured.lock().unwrap().push(CapturedHostRootSig {
                extended: true,
                parameters: params,
                static_samplers,
            });
            Ok(id)
        }
        fn destroy_root_signature(&self, signature: RootSignatureId) {
            self.inner.destroy_root_signature(signature);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &GraphicsPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            self.inner.create_graphics_pipeline(desc)
        }
        fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
            self.inner.destroy_graphics_pipeline(pipeline);
        }
        fn create_compute_pipeline(
            &self,
            desc: &ComputePipelineDesc<'_>,
        ) -> GpuResult<ComputePipelineId> {
            self.inner.create_compute_pipeline(desc)
        }
        fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
            self.inner.destroy_compute_pipeline(pipeline);
        }
        fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
            self.inner.create_command_list(kind)
        }
        fn destroy_command_list(&self, list: CommandListId) {
            self.inner.destroy_command_list(list);
        }
        fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.begin_command_list(list)
        }
        fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.end_command_list(list)
        }
        fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.reset_command_list(list)
        }
        fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
            self.inner.barriers(list, barriers)
        }
        fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
            self.inner.copy_buffer(list, copy)
        }
        fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
            self.inner.copy_texture(list, copy)
        }
        fn copy_buffer_to_texture(
            &self,
            list: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_buffer_to_texture(list, copy)
        }
        fn copy_texture_to_buffer(
            &self,
            list: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_texture_to_buffer(list, copy)
        }
        fn clear_render_target(
            &self,
            list: CommandListId,
            view: TextureViewId,
            color: [f32; 4],
        ) -> GpuResult<()> {
            self.inner.clear_render_target(list, view, color)
        }
        fn clear_depth_stencil(
            &self,
            list: CommandListId,
            view: TextureViewId,
            depth: f32,
            stencil: u8,
        ) -> GpuResult<()> {
            self.inner.clear_depth_stencil(list, view, depth, stencil)
        }
        fn begin_render_pass(
            &self,
            list: CommandListId,
            desc: &RenderPassDesc<'_>,
        ) -> GpuResult<()> {
            self.inner.begin_render_pass(list, desc)
        }
        fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.end_render_pass(list)
        }
        fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
            self.inner.set_viewports(list, viewports)
        }
        fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(list, scissors)
        }
        fn bind_graphics_pipeline(
            &self,
            list: CommandListId,
            pipeline: GraphicsPipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_graphics_pipeline(list, pipeline)
        }
        fn bind_compute_pipeline(
            &self,
            list: CommandListId,
            pipeline: ComputePipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_compute_pipeline(list, pipeline)
        }
        fn set_root_constants(
            &self,
            list: CommandListId,
            constants: RootConstants<'_>,
        ) -> GpuResult<()> {
            self.inner.set_root_constants(list, constants)
        }
        fn set_root_descriptor(
            &self,
            list: CommandListId,
            descriptor: RootDescriptor,
        ) -> GpuResult<()> {
            self.inner.set_root_descriptor(list, descriptor)
        }
        fn set_descriptor_table(
            &self,
            list: CommandListId,
            table: DescriptorTable<'_>,
        ) -> GpuResult<()> {
            self.inner.set_descriptor_table(list, table)
        }
        fn set_vertex_buffers(
            &self,
            list: CommandListId,
            first_slot: u32,
            views: &[VertexBufferView],
        ) -> GpuResult<()> {
            self.inner.set_vertex_buffers(list, first_slot, views)
        }
        fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
            self.inner.set_index_buffer(list, view)
        }
        fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
            self.inner.draw(list, args)
        }
        fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
            self.inner.draw_indexed(list, args)
        }
        fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
            self.inner.dispatch(list, args)
        }
        fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
            self.inner.create_fence(initial_value)
        }
        fn destroy_fence(&self, fence: FenceId) {
            self.inner.destroy_fence(fence);
        }
        fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
            self.inner.fence_value(fence)
        }
        fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
            self.inner.submit(desc)
        }
        fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
            self.inner.wait_fence(fence, value, timeout_ns)
        }
        fn wait_idle(&self) -> GpuResult<()> {
            self.inner.wait_idle()
        }
        fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
            self.inner.create_swapchain(desc)
        }
        fn destroy_swapchain(&self, swapchain: SwapchainId) {
            self.inner.destroy_swapchain(swapchain);
        }
        fn swapchain_info(&self, swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
            self.inner.swapchain_info(swapchain)
        }
        fn acquire_next_image(
            &self,
            swapchain: SwapchainId,
            timeout_ns: Option<u64>,
        ) -> GpuResult<AcquiredImage> {
            self.inner.acquire_next_image(swapchain, timeout_ns)
        }
        fn present(
            &self,
            swapchain: SwapchainId,
            image: AcquiredImage,
        ) -> GpuResult<PresentResult> {
            self.inner.present(swapchain, image)
        }
        fn resize_swapchain(
            &self,
            swapchain: SwapchainId,
            width: u32,
            height: u32,
        ) -> GpuResult<SwapchainInfo> {
            self.inner.resize_swapchain(swapchain, width, height)
        }
    }

    fn reported_signature(uav_first: bool) -> NyrsRootSignature {
        let uav_table = RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![TableRange::new(DescriptorKind::UnorderedAccessView, 13)],
        };
        let srv_table = RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 21)],
        };
        let mut parameters = if uav_first {
            vec![uav_table, srv_table]
        } else {
            vec![srv_table, uav_table]
        };
        for reg in 0..4 {
            parameters.push(RootParamMeta::Cbv {
                shader_register: reg,
                register_space: 0,
            });
        }
        NyrsRootSignature {
            parameters,
            static_samplers: vec![StaticSampler {
                shader_register: 0,
                register_space: 0,
                desc: SamplerDesc::default(),
            }],
        }
    }

    #[test]
    fn uav_and_srv_tables_at_register_zero_succeed_without_mutating_guest_metadata() {
        let host = Arc::new(OverlapCheckingMockHost::new());
        let rs = reported_signature(true);

        // Raw host creation fails with the exact Gantry refusal because both tables map to t0.
        assert_eq!(
            rs.create_on_host(host.as_ref()),
            Err(GpuError::InvalidArgument("root register overlap"))
        );

        let id = create_on_host(&rs, host.as_ref()).expect("disambiguated host signature");
        host.destroy_root_signature(id);

        let captured = host.last_captured();
        assert_eq!(captured.parameters.len(), 6);
        assert_eq!(
            captured.parameters[0],
            CapturedParam::Table {
                shader_register: 0,
                register_space: u32::MAX,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 13)],
            }
        );
        assert_eq!(
            captured.parameters[1],
            CapturedParam::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 21)],
            }
        );
        for reg in 0..4u32 {
            assert_eq!(
                captured.parameters[2 + reg as usize],
                CapturedParam::Cbv {
                    shader_register: reg,
                    register_space: 0,
                }
            );
        }
        assert_eq!(captured.static_samplers.len(), 1);
        assert_eq!(captured.static_samplers[0].0, 0);
        assert_eq!(captured.static_samplers[0].1, 0);

        // End-to-end through ID3D12Device::CreateRootSignature preserves guest registers & digest.
        let orig_bytes = rs.encode();
        let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            ((*dev.vtbl).create_root_signature)(
                dev.as_void_ptr(),
                0,
                orig_bytes.as_ptr().cast(),
                orig_bytes.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            )
        };
        assert_eq!(hr, S_OK);
        assert!(!rs_ptr.is_null());
        let rs_obj = unsafe { &*(rs_ptr as *const ID3D12RootSignature) };
        assert_eq!(rs_obj.state.parameters, rs.parameters);
        assert_eq!(rs_obj.state.static_samplers, rs.static_samplers);
        let deser = create_root_signature_deserializer(&orig_bytes).expect("deserializer");
        let desc = unsafe { &*((*deser.vtbl).get_root_signature_desc)(deser.as_void_ptr()) };
        assert_eq!(desc.num_parameters, 6);
        let d0 = unsafe { &*desc.p_parameters };
        let r0 = unsafe { &*d0.u.descriptor_table.p_descriptor_ranges };
        assert_eq!(r0.range_type, D3D12_DESCRIPTOR_RANGE_TYPE_UAV);
        assert_eq!(r0.base_shader_register, 0);
        assert_eq!(r0.register_space, 0);
        assert_eq!(r0.num_descriptors, 13);
        unsafe { ((*rs_obj.vtbl).unknown.release)(rs_ptr) };
    }

    #[test]
    fn reversed_order_srv_then_uav_tables_succeeds() {
        let host = OverlapCheckingMockHost::new();
        let rs = reported_signature(false);

        assert_eq!(
            rs.create_on_host(&host),
            Err(GpuError::InvalidArgument("root register overlap"))
        );

        let id = create_on_host(&rs, &host).expect("reversed order disambiguated");
        host.destroy_root_signature(id);

        let captured = host.last_captured();
        assert_eq!(
            captured.parameters[0],
            CapturedParam::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 21)],
            }
        );
        assert_eq!(
            captured.parameters[1],
            CapturedParam::Table {
                shader_register: 0,
                register_space: u32::MAX,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 13)],
            }
        );
    }

    #[test]
    fn multi_range_tables_disambiguate_widened_host_spans() {
        let host = OverlapCheckingMockHost::new();

        // Table 0 claims b0..b2, t0..t4, u0..u3 in space 0 (guest t ends at t4),
        // but coalescing merges all 9 descriptors into t0..t9 on the host, colliding with
        // Table 1 (t4..t8) and Root SRV t6.
        let widened = NyrsRootSignature {
            parameters: vec![
                RootParamMeta::Table {
                    shader_register: 0,
                    register_space: 0,
                    ranges: vec![
                        TableRange::new(DescriptorKind::ConstantBufferView, 2),
                        TableRange::new(DescriptorKind::ShaderResourceView, 4),
                        TableRange::new(DescriptorKind::UnorderedAccessView, 3),
                    ],
                },
                RootParamMeta::Table {
                    shader_register: 4,
                    register_space: 0,
                    ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 2)],
                },
                RootParamMeta::Srv {
                    shader_register: 6,
                    register_space: 0,
                },
            ],
            static_samplers: Vec::new(),
        };
        assert_eq!(
            widened.create_on_host(&host),
            Err(GpuError::InvalidArgument("root register overlap"))
        );
        let id = create_on_host(&widened, &host).expect("widened multi-range table succeeds");
        host.destroy_root_signature(id);
        let cap = host.last_captured();
        assert_eq!(
            cap.parameters[0],
            CapturedParam::Table {
                shader_register: 0,
                register_space: u32::MAX,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 9)],
            }
        );
        assert_eq!(
            cap.parameters[1],
            CapturedParam::Table {
                shader_register: 4,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 2)],
            }
        );
        assert_eq!(
            cap.parameters[2],
            CapturedParam::Srv {
                shader_register: 6,
                register_space: 0,
            }
        );

        // Two multi-range tables whose guest ranges are disjoint (`b0..b2, u0..u3` vs
        // `t3..t5, u3..u6`) collide on host (`t0..t5` vs `t3..t8`).
        let two_multi = NyrsRootSignature {
            parameters: vec![
                RootParamMeta::Table {
                    shader_register: 0,
                    register_space: 0,
                    ranges: vec![
                        TableRange::new(DescriptorKind::ConstantBufferView, 2),
                        TableRange::new(DescriptorKind::UnorderedAccessView, 3),
                    ],
                },
                RootParamMeta::Table {
                    shader_register: 3,
                    register_space: 0,
                    ranges: vec![
                        TableRange::new(DescriptorKind::ShaderResourceView, 2),
                        TableRange::new(DescriptorKind::UnorderedAccessView, 3),
                    ],
                },
            ],
            static_samplers: Vec::new(),
        };
        assert_eq!(
            two_multi.create_on_host(&host),
            Err(GpuError::InvalidArgument("root register overlap"))
        );
        let id = create_on_host(&two_multi, &host).expect("two multi-range tables succeed");
        host.destroy_root_signature(id);

        // Three tables at register 0 space 0 covering UAV, CBV, and SRV all get distinct spaces.
        let three_tables = NyrsRootSignature {
            parameters: vec![
                RootParamMeta::Table {
                    shader_register: 0,
                    register_space: 0,
                    ranges: vec![TableRange::new(DescriptorKind::UnorderedAccessView, 4)],
                },
                RootParamMeta::Table {
                    shader_register: 0,
                    register_space: 0,
                    ranges: vec![TableRange::new(DescriptorKind::ConstantBufferView, 4)],
                },
                RootParamMeta::Table {
                    shader_register: 0,
                    register_space: 0,
                    ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 4)],
                },
            ],
            static_samplers: Vec::new(),
        };
        let id = create_on_host(&three_tables, &host).expect("three tables succeed");
        host.destroy_root_signature(id);
        let cap = host.last_captured();
        assert_eq!(
            cap.parameters,
            vec![
                CapturedParam::Table {
                    shader_register: 0,
                    register_space: u32::MAX,
                    ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 4)],
                },
                CapturedParam::Table {
                    shader_register: 0,
                    register_space: u32::MAX - 1,
                    ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 4)],
                },
                CapturedParam::Table {
                    shader_register: 0,
                    register_space: 0,
                    ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 4)],
                },
            ]
        );
    }

    #[test]
    fn real_overlaps_are_still_refused() {
        let host = OverlapCheckingMockHost::new();

        // Two SRV tables overlapping on t2..t4.
        let two_srvs = NyrsRootSignature {
            parameters: vec![
                RootParamMeta::Table {
                    shader_register: 0,
                    register_space: 0,
                    ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 4)],
                },
                RootParamMeta::Table {
                    shader_register: 2,
                    register_space: 0,
                    ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 4)],
                },
            ],
            static_samplers: Vec::new(),
        };
        assert_eq!(
            create_on_host(&two_srvs, &host),
            Err(GpuError::InvalidArgument("root register overlap"))
        );

        // SRV table overlapping a root SRV on t2.
        let table_and_root_srv = NyrsRootSignature {
            parameters: vec![
                RootParamMeta::Table {
                    shader_register: 0,
                    register_space: 0,
                    ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 4)],
                },
                RootParamMeta::Srv {
                    shader_register: 2,
                    register_space: 0,
                },
            ],
            static_samplers: Vec::new(),
        };
        assert_eq!(
            create_on_host(&table_and_root_srv, &host),
            Err(GpuError::InvalidArgument("root register overlap"))
        );

        // Two UAV tables overlapping on u2..u4.
        let two_uavs = NyrsRootSignature {
            parameters: vec![
                RootParamMeta::Table {
                    shader_register: 0,
                    register_space: 0,
                    ranges: vec![TableRange::new(DescriptorKind::UnorderedAccessView, 4)],
                },
                RootParamMeta::Table {
                    shader_register: 2,
                    register_space: 0,
                    ranges: vec![TableRange::new(DescriptorKind::UnorderedAccessView, 4)],
                },
            ],
            static_samplers: Vec::new(),
        };
        assert_eq!(
            create_on_host(&two_uavs, &host),
            Err(GpuError::InvalidArgument("root register overlap"))
        );

        // A false collision (UAV vs SRV at r0) must not hide a real overlap (SRV at r0 vs r2).
        let mixed_with_real_overlap = NyrsRootSignature {
            parameters: vec![
                RootParamMeta::Table {
                    shader_register: 0,
                    register_space: 0,
                    ranges: vec![TableRange::new(DescriptorKind::UnorderedAccessView, 4)],
                },
                RootParamMeta::Table {
                    shader_register: 0,
                    register_space: 0,
                    ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 4)],
                },
                RootParamMeta::Table {
                    shader_register: 2,
                    register_space: 0,
                    ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 4)],
                },
            ],
            static_samplers: Vec::new(),
        };
        assert_eq!(
            create_on_host(&mixed_with_real_overlap, &host),
            Err(GpuError::InvalidArgument("root register overlap"))
        );

        // Same stage (VERTEX + VERTEX) and ALL + PIXEL overlaps must still be refused.
        let same_stage_vis = RootSignatureVisibilities {
            params: vec![
                D3D12_SHADER_VISIBILITY_VERTEX,
                D3D12_SHADER_VISIBILITY_VERTEX,
            ],
            static_samplers: Vec::new(),
        };
        assert_eq!(
            create_on_host_with_visibilities(&two_srvs, Some(&same_stage_vis), &host),
            Err(GpuError::InvalidArgument("root register overlap"))
        );
        let all_and_pixel_vis = RootSignatureVisibilities {
            params: vec![D3D12_SHADER_VISIBILITY_ALL, D3D12_SHADER_VISIBILITY_PIXEL],
            static_samplers: Vec::new(),
        };
        assert_eq!(
            create_on_host_with_visibilities(&two_srvs, Some(&all_and_pixel_vis), &host),
            Err(GpuError::InvalidArgument("root register overlap"))
        );

        // Non-adjacent stage conflict inside a wider span: t0..t10 (VS), t2..t4 (PS), t5..t8 (VS).
        let nested_conflict = NyrsRootSignature {
            parameters: vec![
                RootParamMeta::Table {
                    shader_register: 0,
                    register_space: 0,
                    ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 10)],
                },
                RootParamMeta::Table {
                    shader_register: 2,
                    register_space: 0,
                    ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 2)],
                },
                RootParamMeta::Table {
                    shader_register: 5,
                    register_space: 0,
                    ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 3)],
                },
            ],
            static_samplers: Vec::new(),
        };
        let nested_vis = RootSignatureVisibilities {
            params: vec![
                D3D12_SHADER_VISIBILITY_VERTEX,
                D3D12_SHADER_VISIBILITY_PIXEL,
                D3D12_SHADER_VISIBILITY_VERTEX,
            ],
            static_samplers: Vec::new(),
        };
        assert_eq!(
            create_on_host_with_visibilities(&nested_conflict, Some(&nested_vis), &host),
            Err(GpuError::InvalidArgument("root register overlap"))
        );
    }

    #[test]
    fn disjoint_shader_visibility_registers_succeed_and_preserve_deserializer() {
        let host = Arc::new(OverlapCheckingMockHost::new());

        // Same t0 table, b0 root CBV, and s0 static sampler declared once for VERTEX and once
        // for PIXEL: legal in D3D12.
        let vs_ranges = [D3D12_DESCRIPTOR_RANGE {
            range_type: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            num_descriptors: 4,
            base_shader_register: 0,
            register_space: 0,
            offset_in_descriptors_from_table_start: 0,
        }];
        let ps_ranges = [D3D12_DESCRIPTOR_RANGE {
            range_type: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            num_descriptors: 4,
            base_shader_register: 0,
            register_space: 0,
            offset_in_descriptors_from_table_start: 0,
        }];
        let params = [
            D3D12_ROOT_PARAMETER {
                parameter_type: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                u: D3D12_ROOT_PARAMETER_UNION {
                    descriptor_table: D3D12_ROOT_DESCRIPTOR_TABLE {
                        num_descriptor_ranges: 1,
                        p_descriptor_ranges: vs_ranges.as_ptr(),
                    },
                },
                shader_visibility: D3D12_SHADER_VISIBILITY_VERTEX,
            },
            D3D12_ROOT_PARAMETER {
                parameter_type: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                u: D3D12_ROOT_PARAMETER_UNION {
                    descriptor_table: D3D12_ROOT_DESCRIPTOR_TABLE {
                        num_descriptor_ranges: 1,
                        p_descriptor_ranges: ps_ranges.as_ptr(),
                    },
                },
                shader_visibility: D3D12_SHADER_VISIBILITY_PIXEL,
            },
            D3D12_ROOT_PARAMETER {
                parameter_type: D3D12_ROOT_PARAMETER_TYPE_CBV,
                u: D3D12_ROOT_PARAMETER_UNION {
                    descriptor: D3D12_ROOT_DESCRIPTOR {
                        shader_register: 0,
                        register_space: 0,
                    },
                },
                shader_visibility: D3D12_SHADER_VISIBILITY_VERTEX,
            },
            D3D12_ROOT_PARAMETER {
                parameter_type: D3D12_ROOT_PARAMETER_TYPE_CBV,
                u: D3D12_ROOT_PARAMETER_UNION {
                    descriptor: D3D12_ROOT_DESCRIPTOR {
                        shader_register: 0,
                        register_space: 0,
                    },
                },
                shader_visibility: D3D12_SHADER_VISIBILITY_PIXEL,
            },
        ];
        let samplers = [
            D3D12_STATIC_SAMPLER_DESC {
                shader_register: 0,
                register_space: 0,
                shader_visibility: D3D12_SHADER_VISIBILITY_VERTEX,
                ..D3D12_STATIC_SAMPLER_DESC::default()
            },
            D3D12_STATIC_SAMPLER_DESC {
                shader_register: 0,
                register_space: 0,
                shader_visibility: D3D12_SHADER_VISIBILITY_PIXEL,
                ..D3D12_STATIC_SAMPLER_DESC::default()
            },
        ];
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            num_parameters: params.len() as u32,
            p_parameters: params.as_ptr(),
            num_static_samplers: samplers.len() as u32,
            p_static_samplers: samplers.as_ptr(),
            flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        let blob = unsafe { serialize_root_signature_desc(&desc) }.expect("serialize v1.0");
        let (decoded, vis) =
            decode_root_signature_blob_with_visibilities(&blob).expect("decode with visibilities");
        assert_eq!(
            vis.params,
            vec![
                D3D12_SHADER_VISIBILITY_VERTEX,
                D3D12_SHADER_VISIBILITY_PIXEL,
                D3D12_SHADER_VISIBILITY_VERTEX,
                D3D12_SHADER_VISIBILITY_PIXEL,
            ]
        );
        assert_eq!(
            vis.static_samplers,
            vec![
                D3D12_SHADER_VISIBILITY_VERTEX,
                D3D12_SHADER_VISIBILITY_PIXEL,
            ]
        );

        // Without visibilities, this is refused as a real overlap.
        assert_eq!(
            create_on_host(&decoded, host.as_ref()),
            Err(GpuError::InvalidArgument("root register overlap"))
        );

        // Through ID3D12Device::CreateRootSignature, the NYRM visibilities are used and it passes.
        let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            ((*dev.vtbl).create_root_signature)(
                dev.as_void_ptr(),
                0,
                blob.as_ptr().cast(),
                blob.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            )
        };
        assert_eq!(hr, S_OK);
        let rs_obj = unsafe { &*(rs_ptr as *const ID3D12RootSignature) };
        assert_eq!(rs_obj.state.parameters, decoded.parameters);
        assert_eq!(rs_obj.state.static_samplers, decoded.static_samplers);
        let cap = host.last_captured();
        assert_eq!(
            cap.parameters,
            vec![
                CapturedParam::Table {
                    shader_register: 0,
                    register_space: 0,
                    ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 4)],
                },
                CapturedParam::Table {
                    shader_register: 0,
                    register_space: u32::MAX,
                    ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 4)],
                },
                CapturedParam::Cbv {
                    shader_register: 0,
                    register_space: 0,
                },
                CapturedParam::Cbv {
                    shader_register: 0,
                    register_space: u32::MAX - 1,
                },
            ]
        );
        assert_eq!(cap.static_samplers[0].1, 0);
        assert_eq!(cap.static_samplers[1].1, u32::MAX - 2);
        unsafe { ((*rs_obj.vtbl).unknown.release)(rs_ptr) };

        // Versioned v1.1 serialization and deserializer also keep original registers & visibilities.
        let r1 = [D3D12_DESCRIPTOR_RANGE1 {
            range_type: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            num_descriptors: 2,
            base_shader_register: 0,
            register_space: 0,
            flags: 0,
            offset_in_descriptors_from_table_start: 0,
        }];
        let p1 = [
            D3D12_ROOT_PARAMETER1 {
                parameter_type: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                u: D3D12_ROOT_PARAMETER1_UNION {
                    descriptor_table: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                        num_descriptor_ranges: 1,
                        p_descriptor_ranges: r1.as_ptr(),
                    },
                },
                shader_visibility: D3D12_SHADER_VISIBILITY_VERTEX,
            },
            D3D12_ROOT_PARAMETER1 {
                parameter_type: D3D12_ROOT_PARAMETER_TYPE_CBV,
                u: D3D12_ROOT_PARAMETER1_UNION {
                    descriptor: D3D12_ROOT_DESCRIPTOR1 {
                        shader_register: 0,
                        register_space: 0,
                        flags: 0,
                    },
                },
                shader_visibility: D3D12_SHADER_VISIBILITY_PIXEL,
            },
        ];
        let vdesc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            u: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_UNION {
                desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    num_parameters: p1.len() as u32,
                    p_parameters: p1.as_ptr(),
                    num_static_samplers: 0,
                    p_static_samplers: std::ptr::null(),
                    flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
                },
            },
        };
        let vblob = unsafe { serialize_versioned_root_signature_desc(&vdesc) }.expect("v1.1 blob");
        let vdeser = create_versioned_root_signature_deserializer(&vblob).expect("v1.1 deser");
        let unconv =
            unsafe { &*((*vdeser.vtbl).get_unconverted_root_signature_desc)(vdeser.as_void_ptr()) };
        let d11 = unsafe { unconv.u.desc_1_1 };
        let out_params =
            unsafe { std::slice::from_raw_parts(d11.p_parameters, d11.num_parameters as usize) };
        assert_eq!(
            out_params[0].shader_visibility,
            D3D12_SHADER_VISIBILITY_VERTEX
        );
        assert_eq!(
            out_params[1].shader_visibility,
            D3D12_SHADER_VISIBILITY_PIXEL
        );

        // Real overlap through CreateRootSignature returns E_FAIL.
        let bad_params = [
            D3D12_ROOT_PARAMETER {
                parameter_type: D3D12_ROOT_PARAMETER_TYPE_CBV,
                u: D3D12_ROOT_PARAMETER_UNION {
                    descriptor: D3D12_ROOT_DESCRIPTOR {
                        shader_register: 0,
                        register_space: 0,
                    },
                },
                shader_visibility: D3D12_SHADER_VISIBILITY_PIXEL,
            },
            D3D12_ROOT_PARAMETER {
                parameter_type: D3D12_ROOT_PARAMETER_TYPE_CBV,
                u: D3D12_ROOT_PARAMETER_UNION {
                    descriptor: D3D12_ROOT_DESCRIPTOR {
                        shader_register: 0,
                        register_space: 0,
                    },
                },
                shader_visibility: D3D12_SHADER_VISIBILITY_PIXEL,
            },
        ];
        let bad_desc = D3D12_ROOT_SIGNATURE_DESC {
            num_parameters: bad_params.len() as u32,
            p_parameters: bad_params.as_ptr(),
            num_static_samplers: 0,
            p_static_samplers: std::ptr::null(),
            flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        let bad_blob = unsafe { serialize_root_signature_desc(&bad_desc) }.expect("bad blob");
        let mut bad_ptr: *mut c_void = std::ptr::null_mut();
        let bad_hr = unsafe {
            ((*dev.vtbl).create_root_signature)(
                dev.as_void_ptr(),
                0,
                bad_blob.as_ptr().cast(),
                bad_blob.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut bad_ptr,
            )
        };
        assert_eq!(bad_hr, E_FAIL);
        assert!(bad_ptr.is_null());
    }

    #[test]
    fn non_colliding_signature_reaches_host_identically() {
        let rs = NyrsRootSignature {
            parameters: vec![
                RootParamMeta::Constants {
                    shader_register: 0,
                    register_space: 0,
                    dword_count: 4,
                },
                RootParamMeta::Table {
                    shader_register: 0,
                    register_space: 0,
                    ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 8)],
                },
                RootParamMeta::Table {
                    shader_register: 8,
                    register_space: 0,
                    ranges: vec![TableRange::new(DescriptorKind::UnorderedAccessView, 4)],
                },
                RootParamMeta::Table {
                    shader_register: 0,
                    register_space: 2,
                    ranges: vec![TableRange::new(DescriptorKind::Sampler, 3)],
                },
                RootParamMeta::Cbv {
                    shader_register: 1,
                    register_space: 0,
                },
                RootParamMeta::Uav {
                    shader_register: 0,
                    register_space: 1,
                },
            ],
            static_samplers: vec![StaticSampler {
                shader_register: 0,
                register_space: 0,
                desc: SamplerDesc::default(),
            }],
        };

        assert!(matches!(prepare_for_host(&rs, None), Cow::Borrowed(_)));

        let direct_host = OverlapCheckingMockHost::new();
        let via_module_host = OverlapCheckingMockHost::new();

        let id_direct = rs.create_on_host(&direct_host).expect("direct");
        let id_via_module = create_on_host(&rs, &via_module_host).expect("via module");
        direct_host.destroy_root_signature(id_direct);
        via_module_host.destroy_root_signature(id_via_module);
        assert_eq!(direct_host.captured(), via_module_host.captured());

        // Same guarantee for augmented signatures with inline static samplers.
        let inline_legacy = [InlineStaticSampler {
            words: [0x0000_0092, 0x00F0_0000, 0x0850_0000, 0],
            is_compare: false,
        }];
        let direct_aug = OverlapCheckingMockHost::new();
        let via_module_aug = OverlapCheckingMockHost::new();
        let id_direct_aug = rs
            .create_augmented_on_host(&direct_aug, &inline_legacy)
            .expect("direct aug");
        let id_via_aug =
            create_augmented_on_host(&rs, &via_module_aug, &inline_legacy).expect("via module aug");
        direct_aug.destroy_root_signature(id_direct_aug);
        via_module_aug.destroy_root_signature(id_via_aug);
        assert_eq!(direct_aug.captured(), via_module_aug.captured());
    }

    #[test]
    fn augmented_va_table_telemetry_and_inline_samplers_work_on_colliding_signatures() {
        let host = Arc::new(OverlapCheckingMockHost::with_extended_samplers(true));
        let host_dyn: Arc<dyn HostGpu> = Arc::clone(&host) as Arc<dyn HostGpu>;
        let reaper = Arc::new(DeferredHostHandleReaper::new_detached());
        let cache = InlineSamplerRootSigCache::default();

        let base = reported_signature(true);
        let base_id = create_on_host(&base, host.as_ref()).expect("base");
        let (with_va, _) = base.with_appended_va_table_param();
        let (with_va_and_telem, _) = with_va.with_appended_bvh_telemetry_param();
        let inline_min = [InlineStaticSampler {
            words: [1u32 << 29, 0, 0, 0],
            is_compare: false,
        }];

        let (aug_id, aug_owned) = get_or_create_augmented_root_signature_with_force_in(
            &host_dyn,
            &reaper,
            &cache,
            base_id,
            &with_va_and_telem,
            None,
            &inline_min,
            true,
        )
        .expect("augmented RS with VA table, telemetry, and inline sampler succeeds");
        assert!(aug_owned.is_some());
        assert_ne!(aug_id, base_id);

        // The relocated UAV table must avoid the spaces already taken by VA table (u32::MAX)
        // and BVH telemetry (u32::MAX - 1).
        let cap = host.last_captured();
        assert!(cap.extended);
        assert_eq!(cap.parameters.len(), 8);
        assert_eq!(
            cap.parameters[0],
            CapturedParam::Table {
                shader_register: 0,
                register_space: u32::MAX - 2,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 13)],
            }
        );
        assert_eq!(
            cap.parameters[6],
            CapturedParam::Constants {
                shader_register: 0,
                register_space: u32::MAX,
                dword_count: crate::cmdlist::va_table::VA_TABLE_SHADER_BINDING_DWORDS,
            }
        );
        assert_eq!(
            cap.parameters[7],
            CapturedParam::Constants {
                shader_register: 0,
                register_space: u32::MAX - 1,
                dword_count: crate::rt_control::BVH_TELEMETRY_BINDING_DWORDS,
            }
        );
        assert_eq!(cap.static_samplers.len(), 2);
        assert_eq!(cap.static_samplers[0].1, 0);
        assert_eq!(cap.static_samplers[1].1, u32::MAX);

        // Also verify inline samplers alongside visibility-disjoint static samplers.
        let vis_samplers_rs = NyrsRootSignature {
            parameters: Vec::new(),
            static_samplers: vec![
                StaticSampler {
                    shader_register: 0,
                    register_space: 0,
                    desc: SamplerDesc::default(),
                },
                StaticSampler {
                    shader_register: 0,
                    register_space: 0,
                    desc: SamplerDesc::default(),
                },
            ],
        };
        let vis = RootSignatureVisibilities {
            params: Vec::new(),
            static_samplers: vec![
                D3D12_SHADER_VISIBILITY_VERTEX,
                D3D12_SHADER_VISIBILITY_PIXEL,
            ],
        };
        let aug_vis_id = create_augmented_on_host_with_visibilities(
            &vis_samplers_rs,
            Some(&vis),
            host.as_ref(),
            &inline_min,
        )
        .expect("visibility-disjoint static samplers + inline sampler succeeds");
        let vis_cap = host.last_captured();
        assert_eq!(vis_cap.static_samplers.len(), 3);
        assert_eq!(vis_cap.static_samplers[0].1, 0);
        assert_eq!(vis_cap.static_samplers[1].1, u32::MAX);
        assert_eq!(vis_cap.static_samplers[2].1, u32::MAX - 1);

        host.destroy_root_signature(aug_vis_id);
        drop(aug_owned);
        drop(cache);
        host.destroy_root_signature(base_id);
    }

    #[test]
    fn encoded_len_and_invalid_table_errors_stay_exact() {
        let rich = NyrsRootSignature {
            parameters: vec![
                RootParamMeta::Constants {
                    shader_register: 0,
                    register_space: 0,
                    dword_count: 4,
                },
                RootParamMeta::Cbv {
                    shader_register: 1,
                    register_space: 0,
                },
                RootParamMeta::Srv {
                    shader_register: 0,
                    register_space: 0,
                },
                RootParamMeta::Uav {
                    shader_register: 0,
                    register_space: 0,
                },
                RootParamMeta::Table {
                    shader_register: 2,
                    register_space: 0,
                    ranges: vec![
                        TableRange::new(DescriptorKind::ConstantBufferView, 1),
                        TableRange::new(DescriptorKind::ShaderResourceView, 2),
                        TableRange::new(DescriptorKind::UnorderedAccessView, 3),
                    ],
                },
                RootParamMeta::ResourceHeap,
                RootParamMeta::SamplerHeap,
            ],
            static_samplers: vec![StaticSampler {
                shader_register: 0,
                register_space: 0,
                desc: SamplerDesc::default(),
            }],
        };
        assert_eq!(encoded_nyrs_byte_len(&rich), rich.encode().len());

        let host = OverlapCheckingMockHost::new();
        for (ranges, expected) in [
            (vec![], GpuError::InvalidArgument("empty descriptor table")),
            (
                vec![TableRange::new(DescriptorKind::ShaderResourceView, 0)],
                GpuError::InvalidArgument("empty descriptor table"),
            ),
            (
                vec![
                    TableRange::new(DescriptorKind::ShaderResourceView, 1),
                    TableRange::new(DescriptorKind::Sampler, 1),
                ],
                GpuError::Unsupported("descriptor table mixes samplers and views"),
            ),
            (
                vec![
                    TableRange::new(DescriptorKind::ShaderResourceView, u32::MAX),
                    TableRange::new(DescriptorKind::UnorderedAccessView, 2),
                ],
                GpuError::InvalidArgument("root register range"),
            ),
        ] {
            let invalid = NyrsRootSignature {
                parameters: vec![RootParamMeta::Table {
                    shader_register: 0,
                    register_space: 0,
                    ranges,
                }],
                static_samplers: Vec::new(),
            };
            assert!(matches!(prepare_for_host(&invalid, None), Cow::Borrowed(_)));
            assert_eq!(create_on_host(&invalid, &host), Err(expected));
        }

        // Non-NYRM plain blob parses to empty visibilities without failing.
        assert_eq!(
            parse_nyrm_visibilities(&rich.encode(), &rich),
            RootSignatureVisibilities::default()
        );

        // Unbounded SRV table at t0 + UAV table at u0 succeeds; overflowing t2..t2+u32::MAX
        // passes through untouched so the host rejects it with "root register range".
        let unbounded_with_uav = NyrsRootSignature {
            parameters: vec![
                RootParamMeta::Table {
                    shader_register: 0,
                    register_space: 0,
                    ranges: vec![TableRange::new(
                        DescriptorKind::ShaderResourceView,
                        u32::MAX,
                    )],
                },
                RootParamMeta::Table {
                    shader_register: 0,
                    register_space: 0,
                    ranges: vec![TableRange::new(DescriptorKind::UnorderedAccessView, 13)],
                },
            ],
            static_samplers: Vec::new(),
        };
        let unbounded_id =
            create_on_host(&unbounded_with_uav, &host).expect("unbounded t0 SRV + u0 UAV succeeds");
        host.destroy_root_signature(unbounded_id);

        let overflowing = NyrsRootSignature {
            parameters: vec![
                RootParamMeta::Table {
                    shader_register: 2,
                    register_space: 0,
                    ranges: vec![TableRange::new(
                        DescriptorKind::ShaderResourceView,
                        u32::MAX,
                    )],
                },
                RootParamMeta::Table {
                    shader_register: 0,
                    register_space: 0,
                    ranges: vec![TableRange::new(DescriptorKind::UnorderedAccessView, 4)],
                },
            ],
            static_samplers: Vec::new(),
        };
        assert!(matches!(
            prepare_for_host(&overflowing, None),
            Cow::Borrowed(_)
        ));
        assert_eq!(
            create_on_host(&overflowing, &host),
            Err(GpuError::InvalidArgument("root register range"))
        );
    }

    #[test]
    fn dxbc_rts0_visibility_and_augmented_owner_propagation_succeed() {
        // Minimal DXBC container with one RTS0 v1.0 part declaring two root CBVs at b0 space0:
        // param 0 visible to VERTEX, param 1 visible to PIXEL.
        let mut rts0 = Vec::new();
        rts0.extend_from_slice(&D3D_ROOT_SIGNATURE_VERSION_1_0.to_le_bytes());
        rts0.extend_from_slice(&2u32.to_le_bytes()); // num_parameters
        rts0.extend_from_slice(&24u32.to_le_bytes()); // parameters_offset
        rts0.extend_from_slice(&0u32.to_le_bytes()); // num_static_samplers
        rts0.extend_from_slice(&64u32.to_le_bytes()); // static_samplers_offset
        rts0.extend_from_slice(&D3D12_ROOT_SIGNATURE_FLAG_NONE.to_le_bytes());
        // Param 0 header (12 bytes): CBV, VERTEX, payload at offset 48.
        rts0.extend_from_slice(&D3D12_ROOT_PARAMETER_TYPE_CBV.to_le_bytes());
        rts0.extend_from_slice(&D3D12_SHADER_VISIBILITY_VERTEX.to_le_bytes());
        rts0.extend_from_slice(&48u32.to_le_bytes());
        // Param 1 header (12 bytes): CBV, PIXEL, payload at offset 56.
        rts0.extend_from_slice(&D3D12_ROOT_PARAMETER_TYPE_CBV.to_le_bytes());
        rts0.extend_from_slice(&D3D12_SHADER_VISIBILITY_PIXEL.to_le_bytes());
        rts0.extend_from_slice(&56u32.to_le_bytes());
        // Payloads (8 bytes each): b0 space0, b0 space0.
        rts0.extend_from_slice(&0u32.to_le_bytes());
        rts0.extend_from_slice(&0u32.to_le_bytes());
        rts0.extend_from_slice(&0u32.to_le_bytes());
        rts0.extend_from_slice(&0u32.to_le_bytes());
        assert_eq!(rts0.len(), 64);

        let total_size = (32 + 4 + 8 + rts0.len()) as u32;
        let mut dxbc = Vec::with_capacity(total_size as usize);
        dxbc.extend_from_slice(b"DXBC");
        dxbc.extend_from_slice(&[0u8; 16]);
        dxbc.extend_from_slice(&1u16.to_le_bytes());
        dxbc.extend_from_slice(&0u16.to_le_bytes());
        dxbc.extend_from_slice(&total_size.to_le_bytes());
        dxbc.extend_from_slice(&1u32.to_le_bytes()); // part_count
        dxbc.extend_from_slice(&36u32.to_le_bytes()); // part 0 offset
        dxbc.extend_from_slice(b"RTS0");
        dxbc.extend_from_slice(&(rts0.len() as u32).to_le_bytes());
        dxbc.extend_from_slice(&rts0);

        let (decoded, vis) = decode_root_signature_blob_with_visibilities(&dxbc)
            .expect("decode DXBC+RTS0 with visibilities");
        assert_eq!(
            vis.params,
            vec![
                D3D12_SHADER_VISIBILITY_VERTEX,
                D3D12_SHADER_VISIBILITY_PIXEL,
            ]
        );

        let host = Arc::new(OverlapCheckingMockHost::with_extended_samplers(true));
        let dev = create_device(Arc::clone(&host) as Arc<dyn HostGpu>);
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            ((*dev.vtbl).create_root_signature)(
                dev.as_void_ptr(),
                0,
                dxbc.as_ptr().cast(),
                dxbc.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            )
        };
        assert_eq!(hr, S_OK);
        assert!(!rs_ptr.is_null());

        let rs_obj = unsafe { &*(rs_ptr as *const ID3D12RootSignature) };
        let base_id = rs_obj.state.id;
        assert_eq!(rs_obj.state.parameters, decoded.parameters);

        let owner = dev
            .state
            .root_sig_owners
            .lock()
            .unwrap()
            .get(&base_id)
            .and_then(std::sync::Weak::upgrade)
            .expect("base root signature owner registered");
        assert_eq!(owner.visibilities(), Some(&vis));

        // Propagating `owner.visibilities()` into an augmented root signature (VA table +
        // inline sampler) succeeds on the overlap-checking host.
        let (with_va, _) = decoded.with_appended_va_table_param();
        let inline_min = [InlineStaticSampler {
            words: [1u32 << 29, 0, 0, 0],
            is_compare: false,
        }];
        let (aug_id, aug_owned) = get_or_create_augmented_root_signature_with_force_in(
            &dev.state.host,
            &dev.state.deferred_host_handle_reaper,
            &dev.state.inline_sampler_root_sigs,
            base_id,
            &with_va,
            owner.visibilities(),
            &inline_min,
            true,
        )
        .expect("augmented RS propagates DXBC+RTS0 visibilities");
        assert_ne!(aug_id, base_id);
        assert_eq!(
            aug_owned.as_deref().and_then(|o| o.visibilities()),
            Some(&vis)
        );
        let cap = host.last_captured();
        assert_eq!(
            cap.parameters,
            vec![
                CapturedParam::Cbv {
                    shader_register: 0,
                    register_space: 0,
                },
                CapturedParam::Cbv {
                    shader_register: 0,
                    register_space: u32::MAX - 1,
                },
                CapturedParam::Constants {
                    shader_register: 0,
                    register_space: u32::MAX,
                    dword_count: crate::cmdlist::va_table::VA_TABLE_SHADER_BINDING_DWORDS,
                },
            ]
        );
        assert_eq!(cap.static_samplers.len(), 1);
        assert_eq!(cap.static_samplers[0].1, u32::MAX);

        drop(aug_owned);
        drop(owner);
        unsafe { ((*rs_obj.vtbl).unknown.release)(rs_ptr) };
    }
}
