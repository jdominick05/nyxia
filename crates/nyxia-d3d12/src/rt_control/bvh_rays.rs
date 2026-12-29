//! Sampled software BVH rays (`NYXIA_RT_BVH_TELEMETRY=1`): arming the sample region, reading it
//! back, and saying whether the rays and the node they start at look right.
//!
//! The region follows the counter block in the same buffer and its layout belongs to
//! [`gfx10_spv::spirv::bvh_samples`]. It is armed once when the buffer is created, so the first
//! traversal shaders of the session record their rays. When a frame capture starts it is armed
//! again, with a stride taken from how many invocations asked the first time, and then once more
//! after every sampled traversal batch of the capture, so that several shaders get rays.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, MutexGuard, PoisonError, Weak};

use gantry_host_api::GpuError;
use gantry_host_api::command::{Barrier, BufferCopy, BufferRange, CommandListKind, SubmitDesc};
use gantry_host_api::execution::{GlobalBarrier, MemoryAccess, SyncStages};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass, ResourceState};
use gantry_host_api::{BufferId, CommandListId, HostGpu};
use gfx10_spv::spirv::bvh_samples::{self as layout, Step};

use super::bvh_counter_delta::CAPTURE_SAMPLE_BATCHES;
use super::bvh_telemetry::{BvhTelemetryBuffer, live_bvh_telemetry_buffers};
use super::bvh_validate::{TraversalRootOrigin, known_traversal_roots};
use super::config::DIAG_READBACK_TIMEOUT_NS;
use super::telemetry_layout::BVH_RAY_SAMPLE_OFFSET;

/// Byte offset of the sample region in the telemetry buffer.
pub(crate) const RAY_REGION_OFFSET: u64 = BVH_RAY_SAMPLE_OFFSET as u64;
/// Bytes of the sample region.
pub(crate) const RAY_REGION_BYTES: u64 = layout::REGION_BYTES as u64;
/// Bytes of the whole telemetry buffer: the counter block, then the sample region.
pub(crate) const TELEMETRY_ALLOC_BYTES: u64 = RAY_REGION_OFFSET + RAY_REGION_BYTES;
/// Generation armed when the buffer is created.
pub(crate) const FIRST_GENERATION: u32 = 1;
/// Most rays kept per device: every slot of the session's arming, of the arming at the start of a
/// capture and of the arming after each of its sampled batches. The last of those is read at the
/// end. Later rays are counted and dropped.
pub(crate) const MAX_KEPT_RAYS: usize =
    layout::MAX_RAYS as usize * (CAPTURE_SAMPLE_BATCHES as usize + 2);
/// Furthest a first node can be from the descriptor's base for the shader's pointers to be taken
/// as offsets from that base, which box nodes also hold.
const MAX_RELATIVE_ROOT_BYTES: u64 = 16 * 1024 * 1024;
/// Steps of a ray shown on its log line; the capture JSON holds all of them.
const LINE_STEPS: usize = 8;

/// Traversal modules the address rewrite refused. Their dispatches are refused too.
static UNREWRITTEN_BVH_MODULES: AtomicU64 = AtomicU64::new(0);

/// Count and report a traversal module that could not be rewritten.
pub(crate) fn note_unrewritten_bvh_module(shader_tag: Option<u32>) {
    let count = UNREWRITTEN_BVH_MODULES.fetch_add(1, Ordering::Relaxed) + 1;
    let tag = shader_tag.map_or_else(|| "none".to_string(), |t| format!("{t:08x}"));
    eprintln!(
        "[nyxia-rt-validate] bvh_module_left_unrewritten tag={tag} total={count} (its dispatches are refused)"
    );
}

/// Traversal modules the address rewrite has refused in this process.
#[must_use]
pub fn unrewritten_bvh_modules() -> u64 {
    UNREWRITTEN_BVH_MODULES.load(Ordering::Relaxed)
}

/// Asks between recorded rays that spread the ray slots over `asked` invocations.
pub(crate) const fn stride_for(asked: u32) -> u32 {
    asked.div_ceil(layout::MAX_RAYS)
}

/// The generation after `generation`, and whether the region must be zeroed before it is used
/// because generations are about to repeat.
pub(crate) const fn next_generation(generation: u32) -> (u32, bool) {
    if generation >= layout::MAX_GENERATION {
        (FIRST_GENERATION, true)
    } else {
        (generation + 1, false)
    }
}

/// One copy of an arming: from the header's bytes to the same bytes of the region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ArmCopy {
    /// Offset in the staged bytes.
    pub(crate) from: u64,
    /// Offset in the region.
    pub(crate) to: u64,
    pub(crate) bytes: u64,
}

/// The staged bytes of an arming and the copies that store them. Earlier work may still be
/// running, so the order is: a zero arm word, the stride and the asked count, then the arm word.
pub(crate) fn arm_plan(generation: u32, stride: u32) -> Option<([u8; 16], [ArmCopy; 3])> {
    let header = layout::header(generation, layout::MAX_RAYS, stride)?;
    let mut bytes = [0u8; 16];
    for (chunk, word) in bytes.chunks_exact_mut(4).zip(header) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    const ARM: u64 = 4 * layout::header_word::ARM as u64;
    const STRIDE: u64 = 4 * layout::header_word::STRIDE as u64;
    // The reserved last word of the header is always zero.
    const ZERO: u64 = 12;
    Some((
        bytes,
        [
            ArmCopy {
                from: ZERO,
                to: ARM,
                bytes: 4,
            },
            ArmCopy {
                from: STRIDE,
                to: STRIDE,
                bytes: 8,
            },
            ArmCopy {
                from: ARM,
                to: ARM,
                bytes: 4,
            },
        ],
    ))
}

/// Who holds the bytes of a sampled ray's first node, by the CPU-side tables when it was read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeOwner {
    /// A registered guest buffer whose bytes no shadow owns.
    Guest,
    /// A shadow arena owns them.
    Shadow,
    /// No registered buffer covers the address.
    Unmapped,
    /// The tables could not be asked.
    Unknown,
}

impl NodeOwner {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Guest => "guest",
            Self::Shadow => "shadow",
            Self::Unmapped => "unmapped",
            Self::Unknown => "unknown",
        }
    }
}

/// How a ray's acceleration structure base and first node relate to the traversal roots the CPU
/// has seen. Roots are only recorded with `NYXIA_RT_DIAG_VALIDATE=1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RootRelation {
    /// The descriptor's base is a known root.
    BaseIsRoot(TraversalRootOrigin),
    /// No root is the base. Signed bytes from the root nearest the base to the base and to the
    /// first node's address.
    Nearest {
        base: i64,
        node: i64,
    },
    NoRootsKnown,
}

/// Relate a base and the address of the first node to `roots`.
pub(crate) fn relate_to_roots(
    base: u64,
    node: u64,
    roots: &[(u64, TraversalRootOrigin)],
) -> RootRelation {
    if let Some(&(_, origin)) = roots.iter().find(|(root, _)| *root == base) {
        return RootRelation::BaseIsRoot(origin);
    }
    let Some(&(nearest, _)) = roots
        .iter()
        .min_by_key(|(root, _)| (root.abs_diff(base), *root))
    else {
        return RootRelation::NoRootsKnown;
    };
    // Guest addresses are 48-bit, so their differences fit.
    let from = |address: u64| address.wrapping_sub(nearest).cast_signed();
    RootRelation::Nearest {
        base: from(base),
        node: from(node),
    }
}

impl std::fmt::Display for RootRelation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BaseIsRoot(origin) => write!(f, "base_is_root:{}", origin.as_str()),
            Self::Nearest { base, node } => {
                let signed = |d: i64| {
                    let sign = if d < 0 { '-' } else { '+' };
                    format!("root{sign}0x{:x}", d.unsigned_abs())
                };
                write!(f, "base={},node={}", signed(*base), signed(*node))
            }
            Self::NoRootsKnown => f.write_str("no_roots_known"),
        }
    }
}

/// One sampled ray.
#[derive(Clone, Debug, PartialEq)]
pub struct BvhRayRecord {
    /// `session`, `capture`, `capture_start` or `final`: when the region was read.
    pub phase: &'static str,
    /// Instrumented batch whose completion led to the read.
    pub batch: u64,
    pub generation: u32,
    /// Invocations that had reached an intersection under this arming when it was read.
    pub asked: u32,
    pub stride: u32,
    pub ray: u32,
    /// Complete records in step order.
    pub steps: Vec<Step>,
    /// Steps the shader did not finish, or that two writers shared.
    pub torn: Vec<u32>,
    /// Owner of the first node's bytes.
    pub owner: NodeOwner,
    pub root: RootRelation,
}

impl BvhRayRecord {
    #[must_use]
    pub fn shader_tag(&self) -> u32 {
        self.steps.first().map_or(0, |s| s.shader_tag)
    }
}

fn node_type_name(node_type: u32) -> &'static str {
    match node_type {
        0..=3 => "tri",
        4 => "box16",
        5 => "box32",
        6 => "instance",
        _ => "other",
    }
}

/// Whether a step's node was read, and if so whether it held anything.
fn node_data(step: &Step) -> &'static str {
    match step.node_words {
        None => "unread",
        Some(words) if words.iter().all(|&w| w == 0) => "zero",
        Some(_) => "data",
    }
}

fn bad_direction(step: &Step) -> bool {
    step.direction.iter().any(|d| !d.is_finite()) || step.direction.iter().all(|&d| d == 0.0)
}

fn zero_extent(step: &Step) -> bool {
    step.extent.is_nan() || step.extent <= 0.0
}

/// What a box test returns for a child it missed or that is unused.
const NO_CHILD: u32 = u32::MAX;

/// The child pointers a step's box test returned as hit; none for other node types.
fn hit_children(step: &Step) -> impl Iterator<Item = u32> {
    matches!(step.node_type, 4 | 5)
        .then_some(step.result)
        .into_iter()
        .flatten()
        .filter(|&child| child != NO_CHILD)
}

/// A hit child that a traversal cannot treat as a box or a triangle: tag 6 or 7, or a zero
/// pointer. Gantry's `box_hit_child_other` counts tag 7 and zero pointers together.
const fn is_leaf_child(child: u32) -> bool {
    child == 0 || matches!(child & 7, 6 | 7)
}

/// Add the hit children of `steps` to the counts by raw tag; zero pointers are counted apart.
fn count_hit_children(steps: &[Step], by_tag: &mut [u32; 8], zero: &mut u32) {
    for child in steps.iter().flat_map(hit_children) {
        if child == 0 {
            *zero += 1;
        } else {
            by_tag[(child & 7) as usize] += 1;
        }
    }
}

/// What a ray did after its first box test that hit a leaf child (see [`is_leaf_child`]). Only
/// intersections are recorded, so this is read from the steps that follow, by comparing the
/// pointers they were given with the children that box tests returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AfterLeaf {
    /// This later step was given a leaf child to test.
    Resubmitted(usize),
    /// This later step has another origin, direction or descriptor: the shader went on with a
    /// transformed or a new ray.
    RayChanged(usize),
    /// This later step of the same ray was given a node that no earlier step returned.
    Unlisted(usize),
    /// As `Unlisted`, but the first node is far from the descriptor's base: the shader adds a
    /// base to the pointers it tests, so its steps cannot be matched to child pointers.
    Rebased(usize),
    /// Later steps only tested nodes that box tests had returned: the leaf was passed over.
    PassedOver,
    /// No later step.
    Ended,
    /// Nothing of the above before the end of a record that is full or has torn steps.
    Cut,
}

impl AfterLeaf {
    const fn name(self) -> &'static str {
        match self {
            Self::Resubmitted(_) => "resubmitted",
            Self::RayChanged(_) => "ray_changed",
            Self::Unlisted(_) => "unlisted",
            Self::Rebased(_) => "rebased",
            Self::PassedOver => "passed_over",
            Self::Ended => "ended",
            Self::Cut => "cut",
        }
    }

    const fn next_step(self) -> Option<usize> {
        match self {
            Self::Resubmitted(at)
            | Self::RayChanged(at)
            | Self::Unlisted(at)
            | Self::Rebased(at) => Some(at),
            Self::PassedOver | Self::Ended | Self::Cut => None,
        }
    }
}

fn same_ray(a: &Step, b: &Step) -> bool {
    let bits = |v: [f32; 3]| v.map(f32::to_bits);
    bits(a.origin) == bits(b.origin)
        && bits(a.direction) == bits(b.direction)
        && a.descriptor == b.descriptor
}

/// The index of the first step that hit a leaf child, and what the ray did after it.
pub(crate) fn after_leaf(record: &BvhRayRecord) -> Option<(usize, AfterLeaf)> {
    let steps = &record.steps;
    let at = steps
        .iter()
        .position(|step| hit_children(step).any(is_leaf_child))?;
    let mut listed: BTreeSet<u64> = steps[..=at]
        .iter()
        .flat_map(hit_children)
        .map(u64::from)
        .chain(steps.first().map(|s| s.node_pointer))
        .collect();
    let relative = steps
        .first()
        .is_some_and(|s| s.guest_address.wrapping_sub(s.base_address()) <= MAX_RELATIVE_ROOT_BYTES);
    for (next, step) in steps.iter().enumerate().skip(at + 1) {
        let leaf = u32::try_from(step.node_pointer).is_ok_and(is_leaf_child);
        if leaf && listed.contains(&step.node_pointer) {
            return Some((at, AfterLeaf::Resubmitted(next)));
        }
        if !same_ray(step, &steps[at]) {
            return Some((at, AfterLeaf::RayChanged(next)));
        }
        if !listed.contains(&step.node_pointer) {
            let outcome = if relative {
                AfterLeaf::Unlisted(next)
            } else {
                AfterLeaf::Rebased(next)
            };
            return Some((at, outcome));
        }
        listed.extend(hit_children(step).map(u64::from));
    }
    let outcome = if steps.len() >= layout::MAX_STEPS as usize || !record.torn.is_empty() {
        AfterLeaf::Cut
    } else if steps.len() > at + 1 {
        AfterLeaf::PassedOver
    } else {
        AfterLeaf::Ended
    };
    Some((at, outcome))
}

/// The log line of one ray.
pub(crate) fn format_ray_line(record: &BvhRayRecord) -> String {
    let tag = record.shader_tag();
    let mut line = format!(
        "[nyxia-rt-validate] bvh_ray phase={} batch={} gen={} ray={} tag={tag:08x} pso_hash={} asked={} stride={} steps={} torn={}",
        record.phase,
        record.batch,
        record.generation,
        record.ray,
        super::bvh_telemetry::resolve_shader_tag(tag),
        record.asked,
        record.stride,
        record.steps.len(),
        record.torn.len()
    );
    let Some(first) = record.steps.first() else {
        return line;
    };
    let triple = |v: [f32; 3]| format!("({},{},{})", v[0], v[1], v[2]);
    let (mut by_tag, mut zero) = ([0u32; 8], 0);
    count_hit_children(&record.steps, &mut by_tag, &mut zero);
    let _ = write!(line, " hit_tags={by_tag:?} hit_zero={zero}");
    if let Some((at, outcome)) = after_leaf(record) {
        let _ = write!(
            line,
            " after_leaf=step{}:{}",
            record.steps[at].step,
            outcome.name()
        );
        if let Some(next) = outcome.next_step().map(|n| &record.steps[n]) {
            let _ = write!(
                line,
                "@{}:0x{:x}:flags=0x{:x}",
                next.step, next.node_pointer, next.flags
            );
        }
    }
    let _ = write!(
        line,
        " origin={} dir={} extent={} base=0x{:x} first_node_owner={} root={} path=[",
        triple(first.origin),
        triple(first.direction),
        first.extent,
        first.base_address(),
        record.owner.as_str(),
        record.root
    );
    for (i, step) in record.steps.iter().take(LINE_STEPS).enumerate() {
        let after = step
            .resolved_address
            .map_or_else(|| "none".to_string(), |a| format!("0x{a:x}"));
        let [r0, r1, r2, r3] = step.result;
        let _ = write!(
            line,
            "{}0x{:x}:{}:0x{:x}->{after}:{}:{r0:x},{r1:x},{r2:x},{r3:x}",
            if i == 0 { "" } else { " " },
            step.node_pointer,
            node_type_name(step.node_type),
            step.guest_address,
            node_data(step)
        );
    }
    if record.steps.len() > LINE_STEPS {
        let _ = write!(line, " +{}", record.steps.len() - LINE_STEPS);
    }
    line.push(']');
    line
}

/// What the sampled rays say as a whole.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BvhRaySummary {
    pub rays_sampled: u32,
    /// Rays past the per-device bound, counted and not kept.
    pub rays_dropped: u64,
    pub torn_steps: u32,
    /// Rays whose direction is zero or not finite.
    pub bad_direction: u32,
    /// Rays whose extent is zero, negative or not a number.
    pub zero_extent: u32,
    /// Rays whose first node was not read: rejected, or its address did not translate.
    pub first_node_unread: u32,
    /// Rays whose first node was read and is all zero.
    pub first_node_all_zero: u32,
    pub distinct_first_node_pointers: u32,
    /// The most common first node pointers with their ray counts, at most eight.
    pub first_node_pointers: Vec<(u64, u32)>,
    /// Distinct acceleration structure bases.
    pub distinct_bases: u32,
    /// Rays whose base is a known traversal root.
    pub base_is_known_root: u32,
    pub known_roots: u32,
    pub first_node_owner_guest: u32,
    pub first_node_owner_shadow: u32,
    pub first_node_owner_unmapped: u32,
    /// Recorded steps per ray to the number of rays with that many.
    pub steps_histogram: BTreeMap<u32, u32>,
    /// Hit children returned by the sampled box tests, by the raw tag in the pointer's low bits.
    pub hit_child_tags: [u32; 8],
    /// Hit children whose pointer is zero, not counted in `hit_child_tags`.
    pub hit_child_zero: u32,
    /// What rays did after their first hit on a child that is not a box or a triangle
    /// (`resubmitted`, `ray_changed`, `unlisted`, `rebased`, `passed_over`, `ended` or `cut`), to
    /// the number of rays.
    pub after_leaf: BTreeMap<&'static str, u32>,
    pub unrewritten_bvh_modules: u64,
    /// `no_rays`, `yes`, `some_bad` or `no`.
    pub rays_plausible: &'static str,
    /// `no_rays`, `same_known_root`, `same_root_unconfirmed` or `varies`.
    pub root_check: &'static str,
    /// `no_rays`, `present`, `partly` or `missing`.
    pub node_data: &'static str,
}

/// Summarise `records`.
pub(crate) fn summarize(
    records: &[BvhRayRecord],
    rays_dropped: u64,
    known_roots: usize,
    unrewritten_bvh_modules: u64,
) -> BvhRaySummary {
    let count = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
    let mut s = BvhRaySummary {
        rays_dropped,
        known_roots: count(known_roots),
        unrewritten_bvh_modules,
        ..BvhRaySummary::default()
    };
    let mut pointers = BTreeMap::<u64, u32>::new();
    let mut bases = BTreeSet::new();
    let (mut bad_rays, mut present) = (0u32, 0u32);
    for record in records {
        s.torn_steps += count(record.torn.len());
        // A slot with only torn records says nothing about its ray.
        let Some(first) = record.steps.first() else {
            continue;
        };
        s.rays_sampled += 1;
        *s.steps_histogram
            .entry(count(record.steps.len()))
            .or_default() += 1;
        count_hit_children(&record.steps, &mut s.hit_child_tags, &mut s.hit_child_zero);
        if let Some((_, outcome)) = after_leaf(record) {
            *s.after_leaf.entry(outcome.name()).or_default() += 1;
        }
        s.bad_direction += u32::from(bad_direction(first));
        s.zero_extent += u32::from(zero_extent(first));
        bad_rays += u32::from(bad_direction(first) || zero_extent(first));
        match node_data(first) {
            "unread" => s.first_node_unread += 1,
            "zero" => s.first_node_all_zero += 1,
            _ => present += 1,
        }
        *pointers.entry(first.node_pointer).or_default() += 1;
        bases.insert(first.base_address());
        s.base_is_known_root += u32::from(matches!(record.root, RootRelation::BaseIsRoot(_)));
        match record.owner {
            NodeOwner::Guest => s.first_node_owner_guest += 1,
            NodeOwner::Shadow => s.first_node_owner_shadow += 1,
            NodeOwner::Unmapped => s.first_node_owner_unmapped += 1,
            NodeOwner::Unknown => {}
        }
    }
    s.distinct_first_node_pointers = count(pointers.len());
    s.distinct_bases = count(bases.len());
    let mut common: Vec<(u64, u32)> = pointers.into_iter().collect();
    common.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    common.truncate(8);
    s.first_node_pointers = common;

    let rays = s.rays_sampled;
    let none = rays == 0;
    s.rays_plausible = match bad_rays {
        _ if none => "no_rays",
        0 => "yes",
        n if n == rays => "no",
        _ => "some_bad",
    };
    s.root_check = if none {
        "no_rays"
    } else if s.distinct_first_node_pointers != 1 || s.distinct_bases != 1 {
        "varies"
    } else if s.base_is_known_root == rays {
        "same_known_root"
    } else {
        "same_root_unconfirmed"
    };
    s.node_data = match present {
        _ if none => "no_rays",
        0 => "missing",
        n if n == rays => "present",
        _ => "partly",
    };
    s
}

/// A float as JSON, which has no infinities or NaN.
fn json_float(out: &mut String, value: f32) {
    if value.is_finite() {
        let _ = write!(out, "{value}");
    } else {
        let _ = write!(out, "\"{value}\"");
    }
}

fn json_floats(out: &mut String, name: &str, values: [f32; 3]) {
    let _ = write!(out, ",\"{name}\":[");
    for (i, value) in values.into_iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        json_float(out, value);
    }
    out.push(']');
}

fn json_hex_words(out: &mut String, words: &[u32]) {
    out.push('[');
    for (i, word) in words.iter().enumerate() {
        let comma = if i == 0 { "" } else { "," };
        let _ = write!(out, "{comma}\"{word:08x}\"");
    }
    out.push(']');
}

/// The records as a JSON array, for the capture's `frame_inspect.json`.
pub(crate) fn rays_json(records: &[BvhRayRecord]) -> String {
    let mut out = String::from("[");
    for (i, r) in records.iter().enumerate() {
        let tag = r.shader_tag();
        let _ = write!(
            out,
            "{}\n    {{\"phase\":\"{}\",\"batch\":{},\"generation\":{},\"asked\":{},\"stride\":{},\"ray\":{},\"shader_tag\":\"{tag:08x}\",\"pso_hash\":\"{}\",\"first_node_owner\":\"{}\",\"root\":\"{}\",\"torn_steps\":{:?},\"steps\":[",
            if i == 0 { "" } else { "," },
            r.phase,
            r.batch,
            r.generation,
            r.asked,
            r.stride,
            r.ray,
            super::bvh_telemetry::resolve_shader_tag(tag),
            r.owner.as_str(),
            r.root,
            r.torn
        );
        for (j, step) in r.steps.iter().enumerate() {
            let _ = write!(
                out,
                "{}\n      {{\"step\":{},\"site\":{},\"flags\":{},\"node_type\":{},\"node_pointer\":\"0x{:x}\",\"base\":\"0x{:x}\",\"size\":{},\"guest_address\":\"0x{:x}\",\"resolved_address\":",
                if j == 0 { "" } else { "," },
                step.step,
                step.site,
                step.flags,
                step.node_type,
                step.node_pointer,
                step.base_address(),
                step.size(),
                step.guest_address
            );
            match step.resolved_address {
                Some(a) => {
                    let _ = write!(out, "\"0x{a:x}\"");
                }
                None => out.push_str("null"),
            }
            out.push_str(",\"extent\":");
            json_float(&mut out, step.extent);
            json_floats(&mut out, "origin", step.origin);
            json_floats(&mut out, "direction", step.direction);
            json_floats(&mut out, "inverse_direction", step.inverse_direction);
            out.push_str(",\"result\":");
            json_hex_words(&mut out, &step.result);
            out.push_str(",\"node_words\":");
            match step.node_words {
                Some(words) => json_hex_words(&mut out, &words),
                None => out.push_str("null"),
            }
            out.push('}');
        }
        out.push_str("]}");
    }
    out.push(']');
    out
}

/// What one device has armed and read.
pub(super) struct RayState {
    /// Generation in the region's header.
    generation: u32,
    stride: u32,
    /// Asked count of the last read that had one.
    last_asked: u32,
    /// The rays of `generation` have been kept, so reading it again would repeat them.
    kept: bool,
    records: Vec<BvhRayRecord>,
    dropped: u64,
}

impl Default for RayState {
    fn default() -> Self {
        Self {
            generation: FIRST_GENERATION,
            stride: 0,
            last_asked: 0,
            kept: false,
            records: Vec::new(),
            dropped: 0,
        }
    }
}

impl RayState {
    pub(super) fn kept_rays(&self) -> (Vec<BvhRayRecord>, u64) {
        (self.records.clone(), self.dropped)
    }
}

/// Record with `record`, submit and wait. `Ok(false)`: nothing ran. `Err`: the wait failed, so
/// whatever the list uses may still be in use.
fn run_list(
    host: &dyn HostGpu,
    record: impl FnOnce(CommandListId) -> bool,
) -> Result<bool, GpuError> {
    let Ok(cmd) = host.create_command_list(CommandListKind::Compute) else {
        return Ok(false);
    };
    let Ok(fence) = host.create_fence(0) else {
        host.destroy_command_list(cmd);
        return Ok(false);
    };
    let recorded =
        host.begin_command_list(cmd).is_ok() && record(cmd) && host.end_command_list(cmd).is_ok();
    let mut ran = false;
    if recorded {
        let cmds = [cmd];
        if host
            .submit(&SubmitDesc::new(&cmds).signalling(fence, 1))
            .is_ok()
        {
            host.wait_fence(fence, 1, Some(DIAG_READBACK_TIMEOUT_NS))?;
            ran = true;
        }
    }
    host.destroy_command_list(cmd);
    host.destroy_fence(fence);
    Ok(ran)
}

/// Where a barrier's one side is: shaders, or the copy that reads or writes the buffer.
#[derive(Clone, Copy)]
enum Use {
    Shader,
    CopyFrom,
    CopyTo,
}

fn barrier(
    host: &dyn HostGpu,
    cmd: CommandListId,
    buffer: BufferId,
    before: Use,
    after: Use,
) -> bool {
    let side = |u: Use| match u {
        Use::Shader => (
            SyncStages::COMPUTE_SHADING,
            MemoryAccess::SHADER_READ | MemoryAccess::SHADER_WRITE,
            ResourceState::UnorderedAccess,
        ),
        Use::CopyFrom => (
            SyncStages::COPY,
            MemoryAccess::COPY_READ,
            ResourceState::CopySource,
        ),
        Use::CopyTo => (
            SyncStages::COPY,
            MemoryAccess::COPY_WRITE,
            ResourceState::CopyDest,
        ),
    };
    let ((sync_before, access_before, state_before), (sync_after, access_after, state_after)) =
        (side(before), side(after));
    if host.features().global_barriers {
        host.global_barriers(
            cmd,
            &[GlobalBarrier::new(
                sync_before,
                access_before,
                sync_after,
                access_after,
            )],
        )
    } else {
        host.barriers(cmd, &[Barrier::buffer(buffer, state_before, state_after)])
    }
    .is_ok()
}

/// A readback buffer for the sample region.
fn create_ray_staging(host: &dyn HostGpu) -> Result<BufferId, GpuError> {
    host.create_buffer(
        &BufferDesc::new(
            RAY_REGION_BYTES,
            BufferUsage {
                copy_dest: true,
                ..BufferUsage::default()
            },
        )
        .in_memory(MemoryClass::Readback),
    )
}

fn upload_buffer(host: &dyn HostGpu, bytes: &[u8]) -> Option<BufferId> {
    let len = bytes.len() as u64;
    let desc = BufferDesc::new(
        len,
        BufferUsage {
            copy_source: true,
            ..BufferUsage::default()
        },
    )
    .in_memory(MemoryClass::Upload);
    let buffer = host.create_buffer(&desc).ok()?;
    let written = host.map_buffer(buffer, 0, len).and_then(|mut mapped| {
        let result = mapped.write(0, bytes);
        host.unmap_buffer(mapped);
        result
    });
    if written.is_err() {
        host.destroy_buffer(buffer);
        return None;
    }
    Some(buffer)
}

impl BvhTelemetryBuffer {
    fn ray_state(&self) -> MutexGuard<'_, RayState> {
        self.rays.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Where to ask who holds a sampled node's bytes.
    pub(crate) fn set_address_tables(&self, registry: Weak<crate::cmdlist::BufferAddressRegistry>) {
        let _ = self.addresses.set(registry);
    }

    fn node_owner(&self, va: u64) -> NodeOwner {
        let Some(registry) = self.addresses.get().and_then(Weak::upgrade) else {
            return NodeOwner::Unknown;
        };
        if registry.resolve(va).is_none() {
            return NodeOwner::Unmapped;
        }
        // The smallest node the specification has.
        match crate::cmdlist::shadow_arena::try_query_shadow_owned_va(va, 64) {
            Some(true) => NodeOwner::Shadow,
            Some(false) => NodeOwner::Guest,
            None => NodeOwner::Unknown,
        }
    }

    /// Copy the region out. With `first` false, only when a batch has read it before: a device
    /// that never ran a sampled traversal submits nothing for it.
    fn read_region(&self, first: bool) -> Option<Vec<u8>> {
        self.with_ray_buffers(|host, counter, staging| {
            if staging.is_none() && first {
                *staging = create_ray_staging(host).ok();
            }
            let Some(staging) = *staging else {
                return Ok(None);
            };
            let ran = run_list(host, |cmd| {
                barrier(host, cmd, counter, Use::Shader, Use::CopyFrom)
                    && host
                        .copy_buffer(
                            cmd,
                            &BufferCopy {
                                src: BufferRange::new(counter, RAY_REGION_OFFSET, RAY_REGION_BYTES),
                                dst_buffer: staging,
                                dst_offset: 0,
                            },
                        )
                        .is_ok()
                    && barrier(host, cmd, counter, Use::CopyFrom, Use::Shader)
            })?;
            let mut bytes = vec![0u8; layout::REGION_BYTES as usize];
            let read = ran
                && host
                    .map_buffer(staging, 0, RAY_REGION_BYTES)
                    .and_then(|mut mapped| {
                        let result = mapped.read(0, &mut bytes);
                        host.unmap_buffer(mapped);
                        result
                    })
                    .is_ok();
            Ok(read.then_some(bytes))
        })
    }

    /// Arm the next generation with `stride`.
    fn arm_rays(&self, state: &mut RayState, stride: u32) {
        let (generation, clear) = next_generation(state.generation);
        let Some((header, copies)) = arm_plan(generation, stride) else {
            return;
        };
        let mut staged = header.to_vec();
        if clear {
            staged.resize(staged.len() + layout::REGION_BYTES as usize, 0);
        }
        let armed = self.with_ray_buffers(|host, counter, _| {
            let Some(source) = upload_buffer(host, &staged) else {
                return Ok(None);
            };
            let copy = |cmd, from: u64, to: u64, bytes: u64| {
                host.copy_buffer(
                    cmd,
                    &BufferCopy {
                        src: BufferRange::new(source, from, bytes),
                        dst_buffer: counter,
                        dst_offset: RAY_REGION_OFFSET + to,
                    },
                )
                .is_ok()
            };
            // On a failed wait the source stays allocated: the copies may still read it.
            let ran = run_list(host, |cmd| {
                barrier(host, cmd, counter, Use::Shader, Use::CopyTo)
                    && (!clear
                        || (copy(cmd, header.len() as u64, 0, RAY_REGION_BYTES)
                            && barrier(host, cmd, counter, Use::CopyTo, Use::CopyTo)))
                    && copies.iter().all(|c| {
                        copy(cmd, c.from, c.to, c.bytes)
                            && barrier(host, cmd, counter, Use::CopyTo, Use::CopyTo)
                    })
                    && barrier(host, cmd, counter, Use::CopyTo, Use::Shader)
            })?;
            host.destroy_buffer(source);
            Ok(ran.then_some(()))
        });
        if armed.is_some() {
            state.generation = generation;
            state.stride = stride;
            state.kept = false;
        } else {
            eprintln!(
                "[nyxia-rt-validate] bvh_ray_arm_failed generation={generation} (a capture tries again after its next sampled batch)"
            );
        }
    }

    /// Read the region and keep the rays of the armed generation. Returns their log lines and the
    /// asked count.
    fn keep_rays(
        &self,
        state: &mut RayState,
        phase: &'static str,
        batch: u64,
    ) -> (Vec<String>, u32) {
        if state.kept {
            return (Vec::new(), 0);
        }
        let Some(region) = self.read_region(phase != "final") else {
            return (Vec::new(), 0);
        };
        let asked = layout::asked_count(&region).unwrap_or(0);
        if asked > 0 {
            state.last_asked = asked;
        }
        let rays = layout::decode(&region, state.generation).unwrap_or_default();
        if rays.is_empty() {
            return (Vec::new(), asked);
        }
        state.kept = true;
        let roots = known_traversal_roots();
        let mut lines = Vec::with_capacity(rays.len());
        for ray in rays {
            let first = ray.steps.first();
            let record = BvhRayRecord {
                phase,
                batch,
                generation: state.generation,
                asked,
                stride: state.stride,
                ray: ray.ray,
                owner: first.map_or(NodeOwner::Unknown, |s| self.node_owner(s.guest_address)),
                root: first.map_or(RootRelation::NoRootsKnown, |s| {
                    relate_to_roots(s.base_address(), s.guest_address, &roots)
                }),
                steps: ray.steps,
                torn: ray.torn,
            };
            if state.records.len() < MAX_KEPT_RAYS {
                lines.push(format_ray_line(&record));
                state.records.push(record);
            } else {
                state.dropped += 1;
            }
        }
        (lines, asked)
    }

    /// After a sampled traversal batch completed. In a capture the region is armed again, so the
    /// next batch's shaders get rays too.
    pub(crate) fn sample_rays(&self, phase: &'static str, batch: u64) -> Vec<String> {
        if !self.has_allocated_host_resources() {
            return Vec::new();
        }
        let mut state = self.ray_state();
        if phase == "capture" && state.kept {
            // The last arming did not happen. Without one the rest of the capture has no rays.
            let stride = stride_for(state.last_asked);
            self.arm_rays(&mut state, stride);
            return Vec::new();
        }
        let (lines, asked) = self.keep_rays(&mut state, phase, batch);
        if phase == "capture" && asked > 0 {
            self.arm_rays(&mut state, stride_for(asked));
        }
        lines
    }

    /// At the start of a frame capture: keep what the session armed, then arm the capture's first
    /// generation with a stride that spreads the slots over as many invocations as asked before.
    pub(crate) fn rearm_rays_for_capture(&self, batch: u64) -> Vec<String> {
        if !self.has_allocated_host_resources() {
            return Vec::new();
        }
        let mut state = self.ray_state();
        // An earlier capture's rays are in its own report.
        state.records.retain(|r| r.phase == "session");
        state.dropped = 0;
        let (lines, _) = self.keep_rays(&mut state, "capture_start", batch);
        let stride = stride_for(state.last_asked);
        self.arm_rays(&mut state, stride);
        lines
    }

    /// Read whatever the armed generation holds that no batch read, and return all kept rays.
    pub(super) fn final_rays(&self) -> (Vec<BvhRayRecord>, u64) {
        let mut state = self.ray_state();
        if self.has_allocated_host_resources() {
            for line in self.keep_rays(&mut state, "final", 0).0 {
                eprintln!("{line}");
            }
        }
        state.kept_rays()
    }
}

/// Structures listed by [`sampled_ray_roots`].
const MAX_RAY_ROOTS: usize = 16;

/// One acceleration structure the kept rays walked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RayRoot {
    /// A ray started in it; otherwise a ray moved to it from another one.
    pub(super) top: bool,
    pub(super) base: u64,
    /// The first node a ray visited in it.
    pub(super) node: u64,
}

/// Add the structures `steps` walks, given as `(base, node)`, to `roots`, each base once per level.
fn add_ray_roots(steps: impl Iterator<Item = (u64, u64)>, roots: &mut Vec<RayRoot>) {
    let mut previous = None;
    for (index, (base, node)) in steps.enumerate() {
        if previous == Some(base) {
            continue;
        }
        previous = Some(base);
        let top = index == 0;
        if roots.len() < MAX_RAY_ROOTS && !roots.iter().any(|r| r.base == base && r.top == top) {
            roots.push(RayRoot { top, base, node });
        }
    }
}

/// The structures walked by the rays kept so far on every live device.
pub(super) fn sampled_ray_roots() -> Vec<RayRoot> {
    let mut roots = Vec::new();
    for buffer in live_bvh_telemetry_buffers() {
        let buffer: Arc<BvhTelemetryBuffer> = buffer;
        for record in &buffer.ray_state().records {
            add_ray_roots(
                record
                    .steps
                    .iter()
                    .map(|s| (s.base_address(), s.guest_address)),
                &mut roots,
            );
        }
    }
    roots
}

/// The sampled rays of every device in the session, with their summary.
#[derive(Clone, Debug, PartialEq)]
pub struct BvhRayReport {
    pub rays: Vec<BvhRayRecord>,
    pub summary: BvhRaySummary,
}

/// Collect the sampled rays of live devices and of those already torn down in this session.
/// `None` when no device allocated telemetry and no traversal module was refused.
#[must_use]
pub fn snapshot_global_bvh_rays() -> Option<BvhRayReport> {
    let (mut rays, mut dropped, mut any) = super::bvh_telemetry::retired_bvh_rays();
    for buffer in live_bvh_telemetry_buffers() {
        let buffer: Arc<BvhTelemetryBuffer> = buffer;
        if !buffer.has_allocated_host_resources() {
            continue;
        }
        any = true;
        let (kept, more) = buffer.final_rays();
        rays.extend(kept);
        dropped += more;
    }
    let unrewritten = unrewritten_bvh_modules();
    if !any && unrewritten == 0 {
        return None;
    }
    let summary = summarize(&rays, dropped, known_traversal_roots().len(), unrewritten);
    Some(BvhRayReport { rays, summary })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ray_roots_list_each_structure_once_with_its_first_node() {
        let mut roots = Vec::new();
        let walk = [
            (0x1000, 0x1040),
            (0x1000, 0x1080),
            (0x2000, 0x2040),
            (0x1000, 0x10c0),
        ];
        add_ray_roots(walk.into_iter(), &mut roots);
        add_ray_roots(walk.into_iter(), &mut roots);
        assert_eq!(
            roots,
            [
                RayRoot {
                    top: true,
                    base: 0x1000,
                    node: 0x1040
                },
                RayRoot {
                    top: false,
                    base: 0x2000,
                    node: 0x2040
                },
                // Returned to after the bottom level: the same base, now not as a start.
                RayRoot {
                    top: false,
                    base: 0x1000,
                    node: 0x10c0
                },
            ]
        );
    }

    fn step(pointer: u64, base: u64) -> Step {
        let base_40 = base >> 8;
        Step {
            step: 0,
            shader_tag: 0x0BAD_F00D,
            site: 4,
            flags: 0,
            node_type: 5,
            node_pointer: pointer,
            descriptor: [base_40 as u32, ((base_40 >> 32) as u32) & 0xFF, 15, 8 << 28],
            guest_address: base + 0x80,
            resolved_address: Some(0x20_0000_0080),
            extent: 100.0,
            origin: [0.5, 0.5, 0.0],
            direction: [0.0, 0.0, 1.0],
            inverse_direction: [f32::INFINITY, f32::INFINITY, 1.0],
            result: [1, 2, 3, 4],
            node_words: Some([7; 16]),
        }
    }

    fn record(steps: Vec<Step>, root: RootRelation) -> BvhRayRecord {
        BvhRayRecord {
            phase: "session",
            batch: 1,
            generation: 1,
            asked: 4096,
            stride: 0,
            ray: 0,
            steps,
            torn: Vec::new(),
            owner: NodeOwner::Guest,
            root,
        }
    }

    #[test]
    fn stride_spreads_the_slots_and_generations_wrap_through_a_clear() {
        for (asked, stride) in [(0, 0), (1, 1), (16, 1), (17, 2), (4096, 256), (4097, 257)] {
            assert_eq!(stride_for(asked), stride, "{asked}");
        }
        assert_eq!(next_generation(1), (2, false));
        assert_eq!(next_generation(4094), (4095, false));
        assert_eq!(next_generation(4095), (1, true));
        assert_eq!(TELEMETRY_ALLOC_BYTES, 4096 + 98_320);
    }

    #[test]
    fn an_arming_disarms_first_and_stores_the_arm_word_last() {
        let (bytes, copies) = arm_plan(7, 256).expect("plan");
        let mut header = [0xEEu8; 16];
        for (n, copy) in copies.iter().enumerate() {
            let (from, to, len) = (copy.from as usize, copy.to as usize, copy.bytes as usize);
            header[to..to + len].copy_from_slice(&bytes[from..from + len]);
            let arm = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);
            let expected = if n < 2 {
                0
            } else {
                layout::arm_word(7, 16).expect("arm")
            };
            assert_eq!(arm, expected, "after copy {n}");
        }
        assert_eq!(header[4..8], 256u32.to_le_bytes());
        assert_eq!(header[8..12], [0; 4], "asked count");
        assert!(arm_plan(0, 0).is_none());
        assert!(arm_plan(4096, 0).is_none());
    }

    #[test]
    fn the_summary_answers_whether_rays_root_and_node_data_look_right() {
        let root = 0x9_0000_0000u64;
        let at_root = RootRelation::BaseIsRoot(TraversalRootOrigin::TableRtas);
        let good = record(vec![step(0x15, root), step(0x25, root)], at_root);
        let s = summarize(&[good.clone(), good.clone()], 3, 1, 2);
        assert_eq!(
            (s.rays_plausible, s.root_check, s.node_data),
            ("yes", "same_known_root", "present")
        );
        assert_eq!((s.rays_sampled, s.rays_dropped), (2, 3));
        assert_eq!((s.base_is_known_root, s.first_node_owner_guest), (2, 2));
        assert_eq!(s.first_node_pointers, vec![(0x15, 2)]);
        assert_eq!(s.steps_histogram, BTreeMap::from([(2, 2)]));
        assert_eq!(s.unrewritten_bvh_modules, 2);

        let mut broken = step(0x35, 0x100);
        broken.direction = [0.0; 3];
        broken.extent = 0.0;
        broken.node_words = Some([0; 16]);
        let mut unread = step(0x45, 0x200);
        unread.direction = [f32::NAN, 0.0, 1.0];
        unread.node_words = None;
        unread.resolved_address = None;
        let mut torn = record(Vec::new(), RootRelation::NoRootsKnown);
        torn.torn = vec![0, 1];
        let s = summarize(
            &[
                good,
                record(vec![broken], RootRelation::NoRootsKnown),
                record(vec![unread], RootRelation::NoRootsKnown),
                torn,
            ],
            0,
            0,
            0,
        );
        assert_eq!(
            (s.rays_plausible, s.root_check, s.node_data),
            ("some_bad", "varies", "partly")
        );
        assert_eq!((s.rays_sampled, s.torn_steps), (3, 2));
        assert_eq!((s.bad_direction, s.zero_extent), (2, 1));
        assert_eq!((s.first_node_all_zero, s.first_node_unread), (1, 1));
        assert_eq!((s.distinct_first_node_pointers, s.distinct_bases), (3, 3));

        let empty = summarize(&[], 0, 0, 0);
        assert_eq!(
            (empty.rays_plausible, empty.root_check, empty.node_data),
            ("no_rays", "no_rays", "no_rays")
        );
    }

    #[test]
    fn a_base_is_related_to_the_nearest_root_on_either_side() {
        let roots = [
            (0x1000, TraversalRootOrigin::RootSrv),
            (0x4000, TraversalRootOrigin::TableRtas),
        ];
        assert_eq!(
            relate_to_roots(0x4000, 0x4080, &roots),
            RootRelation::BaseIsRoot(TraversalRootOrigin::TableRtas)
        );
        let below = relate_to_roots(0x800, 0x880, &roots);
        assert_eq!(
            below,
            RootRelation::Nearest {
                base: -0x800,
                node: -0x780
            }
        );
        assert_eq!(below.to_string(), "base=root-0x800,node=root-0x780");
        assert_eq!(
            relate_to_roots(0x4100, 0x4180, &roots).to_string(),
            "base=root+0x100,node=root+0x180"
        );
        assert_eq!(
            relate_to_roots(0x800, 0x880, &[]),
            RootRelation::NoRootsKnown
        );
    }

    /// A ray whose root box returns `children`, followed by tests of `then`.
    fn ray_with_children(children: [u32; 4], then: &[u64]) -> BvhRayRecord {
        let mut root = step(0x5, 0x9_0000_0000);
        root.result = children;
        let mut steps = vec![root];
        for (n, &pointer) in (1u32..).zip(then) {
            let mut next = step(pointer, 0x9_0000_0000);
            next.step = n;
            next.node_type = (pointer & 7) as u32;
            next.result = [NO_CHILD; 4];
            steps.push(next);
        }
        record(steps, RootRelation::NoRootsKnown)
    }

    #[test]
    fn a_ray_tells_what_it_did_after_hitting_a_leaf_child() {
        // A box, a tag 6 and a tag 7 child.
        let children = [0x44, 0x86, 0xC7, NO_CHILD];
        for (then, expected) in [
            (&[][..], AfterLeaf::Ended),
            (&[0xC7], AfterLeaf::Resubmitted(1)),
            (&[0x44, 0x86], AfterLeaf::Resubmitted(2)),
            (&[0x44], AfterLeaf::PassedOver),
            (&[0x44, 0x1005], AfterLeaf::Unlisted(2)),
        ] {
            let ray = ray_with_children(children, then);
            assert_eq!(after_leaf(&ray), Some((0, expected)), "{then:?}");
        }
        let mut transformed = ray_with_children(children, &[0x5]);
        transformed.steps[1].origin = [9.0, 0.0, 0.0];
        assert_eq!(
            after_leaf(&transformed),
            Some((0, AfterLeaf::RayChanged(1)))
        );
        let full = ray_with_children(children, &[0x44; 31]);
        assert_eq!(after_leaf(&full), Some((0, AfterLeaf::Cut)));
        let mut torn = ray_with_children(children, &[]);
        torn.torn = vec![1];
        assert_eq!(after_leaf(&torn), Some((0, AfterLeaf::Cut)));

        let mut rebased = ray_with_children(children, &[0x1_0000_0044]);
        rebased.steps[0].guest_address += MAX_RELATIVE_ROOT_BYTES;
        assert_eq!(after_leaf(&rebased), Some((0, AfterLeaf::Rebased(1))));

        // Boxes, triangles and unused slots are not leaf children, a zero pointer is one, and a
        // triangle's result is not read as child pointers.
        let boxes = ray_with_children([0x44, 0x85, 0xC1, NO_CHILD], &[0x44]);
        assert_eq!(after_leaf(&boxes), None);
        let zeroed = ray_with_children([0, 0, NO_CHILD, NO_CHILD], &[]);
        assert_eq!(after_leaf(&zeroed), Some((0, AfterLeaf::Ended)));
        let mut triangle = ray_with_children([0xC7; 4], &[]);
        triangle.steps[0].node_type = 0;
        assert_eq!(after_leaf(&triangle), None);

        let line = format_ray_line(&ray_with_children(children, &[0xC7]));
        for part in [
            "hit_tags=[0, 0, 0, 0, 1, 0, 1, 1] hit_zero=0",
            "after_leaf=step0:resubmitted@1:0xc7:flags=0x0",
        ] {
            assert!(line.contains(part), "{part} in {line}");
        }
        let s = summarize(&[zeroed, ray_with_children(children, &[])], 0, 0, 0);
        assert_eq!(s.hit_child_tags, [0, 0, 0, 0, 1, 0, 1, 1]);
        assert_eq!(s.hit_child_zero, 2);
        assert_eq!(s.after_leaf, BTreeMap::from([("ended", 2)]));
    }

    #[test]
    fn a_ray_line_and_its_json_hold_the_path() {
        let mut steps: Vec<Step> = (0..10).map(|_| step(0x15, 0x9_0000_0000)).collect();
        steps[1].node_words = None;
        steps[1].resolved_address = None;
        let r = record(steps, RootRelation::NoRootsKnown);
        let line = format_ray_line(&r);
        for part in [
            "tag=0badf00d",
            "asked=4096",
            "steps=10",
            "origin=(0.5,0.5,0)",
            "base=0x900000000",
            "first_node_owner=guest",
            "0x15:box32:0x900000080->0x2000000080:data:1,2,3,4",
            "->none:unread",
            " +2]",
        ] {
            assert!(line.contains(part), "{part} in {line}");
        }
        let json = rays_json(&[r]);
        assert_eq!(json.matches("\"node_pointer\":\"0x15\"").count(), 10);
        assert!(
            json.contains("\"inverse_direction\":[\"inf\",\"inf\",1]"),
            "{json}"
        );
        assert!(json.contains("\"resolved_address\":null"));
        assert!(json.contains("\"node_words\":null"));
        let open = json.matches(['{', '[']).count();
        assert_eq!(open, json.matches(['}', ']']).count());
    }

    use gantry_host_api::mock::MockHost;

    use crate::rt_control::bvh_counter_delta::TelemetryShader;

    /// Store words in the region as a shader would have.
    fn gpu_write(host: &MockHost, buf: &BvhTelemetryBuffer, at: u64, words: &[u32]) {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let counter = buf
            .with_ray_buffers(|_, counter, _| Ok(Some(counter)))
            .expect("allocated");
        let source = upload_buffer(host, &bytes).expect("upload");
        let ran = run_list(host, |cmd| {
            host.copy_buffer(
                cmd,
                &BufferCopy {
                    src: BufferRange::new(source, 0, bytes.len() as u64),
                    dst_buffer: counter,
                    dst_offset: RAY_REGION_OFFSET + at,
                },
            )
            .is_ok()
        });
        assert_eq!(ran, Ok(true));
        host.destroy_buffer(source);
    }

    fn write_record(
        host: &MockHost,
        buf: &BvhTelemetryBuffer,
        generation: u32,
        ray: u32,
        step: u32,
        complete: bool,
    ) {
        use layout::word;
        let mut record = [0u32; layout::RECORD_DWORDS];
        record[word::GENERATION] = generation;
        record[word::SHADER_TAG] = 0x0BAD_F00D;
        record[word::RAY] = ray;
        record[word::STEP] = step;
        record[word::NODE_POINTER] = 0x15;
        record[word::EXTENT] = 100.0f32.to_bits();
        record[word::DIRECTION + 2] = 1.0f32.to_bits();
        record[word::CHECKSUM] = layout::record_checksum(&record) ^ u32::from(!complete);
        let at = layout::record_offset(ray, step).expect("slot");
        gpu_write(host, buf, u64::from(at), &record);
    }

    fn set_asked(host: &MockHost, buf: &BvhTelemetryBuffer, asked: u32) {
        gpu_write(host, buf, 4 * layout::header_word::ASKED as u64, &[asked]);
    }

    /// The arm word, stride and asked count in the region.
    fn header(buf: &BvhTelemetryBuffer) -> [u32; 3] {
        let region = buf.read_region(true).expect("region");
        std::array::from_fn(|i| u32::from_le_bytes(std::array::from_fn(|b| region[i * 4 + b])))
    }

    fn armed(generation: u32, stride: u32) -> [u32; 3] {
        let arm = layout::arm_word(generation, layout::MAX_RAYS).expect("arm");
        [arm, stride, 0]
    }

    #[test]
    fn telemetry_off_allocates_nothing_and_samples_nothing() {
        let host = Arc::new(MockHost::new());
        let buf = BvhTelemetryBuffer::new_isolated(Arc::clone(&host) as Arc<dyn HostGpu>);
        assert_eq!(buf.ensure_bda(false), None);
        assert!(!buf.has_allocated_host_resources());
        assert!(buf.sample_rays("session", 1).is_empty());
        assert!(buf.rearm_rays_for_capture(1).is_empty());
        assert!(buf.final_rays().0.is_empty());
        assert!(!buf.has_allocated_host_resources());
    }

    #[test]
    fn the_session_arms_once_and_a_capture_arms_after_every_sampled_batch() {
        let host = Arc::new(MockHost::new());
        let buf = BvhTelemetryBuffer::new_isolated(Arc::clone(&host) as Arc<dyn HostGpu>);
        assert!(buf.ensure_bda(true).is_some());
        assert_eq!(header(&buf), armed(1, 0), "armed with the allocation");
        // No shader reached a traversal yet: nothing to keep.
        assert!(buf.sample_rays("session", 1).is_empty());

        write_record(&host, &buf, 1, 0, 0, true);
        write_record(&host, &buf, 1, 1, 0, true);
        set_asked(&host, &buf, 4096);
        let lines = buf.sample_rays("session", 2);
        assert_eq!(lines.len(), 2, "{lines:?}");
        assert!(lines[0].contains("phase=session batch=2 gen=1 ray=0 tag=0badf00d"));
        assert!(buf.sample_rays("session", 3).is_empty(), "kept once");

        // The capture spreads its slots over as many invocations as asked before.
        assert!(buf.rearm_rays_for_capture(4).is_empty());
        assert_eq!(header(&buf), armed(2, 256));
        write_record(&host, &buf, 2, 3, 0, true);
        write_record(&host, &buf, 2, 3, 1, false);
        set_asked(&host, &buf, 40);
        assert_eq!(buf.sample_rays("capture", 5).len(), 1);
        assert_eq!(header(&buf), armed(3, 3));
        // A batch no ray reached keeps the arming.
        assert!(buf.sample_rays("capture", 6).is_empty());
        assert_eq!(header(&buf), armed(3, 3));

        let (rays, dropped) = buf.final_rays();
        assert_eq!(dropped, 0);
        let kept: Vec<_> = rays
            .iter()
            .map(|r| (r.phase, r.generation, r.ray))
            .collect();
        assert_eq!(
            kept,
            [("session", 1, 0), ("session", 1, 1), ("capture", 2, 3)]
        );
        assert_eq!(rays[2].torn, [1]);
        assert_eq!(rays[2].steps.len(), 1);
        assert_eq!(summarize(&rays, 0, 0, 0).torn_steps, 1);
        // An arming that did not happen is made after the next sampled batch.
        buf.ray_state().kept = true;
        assert!(buf.sample_rays("capture", 7).is_empty());
        assert_eq!(header(&buf), armed(4, 3));
        // The next capture reports its own rays beside the session's.
        buf.rearm_rays_for_capture(9);
        assert_eq!(buf.final_rays().0.len(), 2);
        // The counter block is read as before.
        assert!(buf.readback().is_some());
    }

    #[test]
    fn every_arming_of_a_capture_keeps_its_rays() {
        let host = Arc::new(MockHost::new());
        let buf = BvhTelemetryBuffer::new_isolated(Arc::clone(&host) as Arc<dyn HostGpu>);
        assert!(buf.ensure_bda(true).is_some());
        let fill = |generation: u32| {
            for ray in 0..layout::MAX_RAYS {
                write_record(&host, &buf, generation, ray, 0, true);
            }
            set_asked(&host, &buf, layout::MAX_RAYS);
        };
        fill(1);
        buf.sample_rays("session", 1);
        buf.rearm_rays_for_capture(1);
        for batch in 0..CAPTURE_SAMPLE_BATCHES {
            fill(batch + 2);
            buf.sample_rays("capture", u64::from(batch) + 2);
        }
        // The rays of the arming after the last batch are read at the end.
        fill(CAPTURE_SAMPLE_BATCHES + 2);
        let (rays, dropped) = buf.final_rays();
        assert_eq!((rays.len(), dropped), (MAX_KEPT_RAYS, 0));
    }

    #[test]
    fn repeating_generations_clears_the_region_first() {
        let host = Arc::new(MockHost::new());
        let buf = BvhTelemetryBuffer::new_isolated(Arc::clone(&host) as Arc<dyn HostGpu>);
        assert!(buf.ensure_bda(true).is_some());
        write_record(&host, &buf, 1, 5, 0, true);
        buf.ray_state().generation = layout::MAX_GENERATION;
        buf.ray_state().kept = true;
        buf.rearm_rays_for_capture(1);
        assert_eq!(header(&buf), armed(1, 0));
        let region = buf.read_region(true).expect("region");
        assert!(layout::decode(&region, 1).expect("decode").is_empty());
    }

    #[test]
    fn a_sampled_traversal_batch_prints_its_rays() {
        let host = Arc::new(MockHost::new());
        let buf = BvhTelemetryBuffer::new_isolated(Arc::clone(&host) as Arc<dyn HostGpu>);
        assert!(buf.ensure_bda(true).is_some());
        write_record(&host, &buf, 1, 0, 0, true);
        let slot = buf.take_sample_slot(true).expect("slot");
        let text = slot.sample(&[TelemetryShader {
            digest: None,
            bvh: true,
            calls: 1,
        }]);
        assert!(text.contains("bvh_counter_delta phase=session"), "{text}");
        assert!(
            text.contains("\n[nyxia-rt-validate] bvh_ray phase=session"),
            "{text}"
        );
    }
}
