//! Opt-in bounded BVH shadow-subrange validator (`NYXIA_RT_DIAG_VALIDATE=1`, `#1016`).
//!
//! When disabled (the default), zero staging buffers are allocated, zero `copy_buffer` commands
//! are recorded, and zero fence waits occur. When enabled alongside
//! `NYXIA_DIAG_PSB_UMA_MODE=shadow_arena`, each submitted batch that admitted a guarded mutating
//! compute dispatch harvests bounded pre/post readbacks of `#1015`'s recorded mutating shadow
//! subranges (capped at 16 × 64 KiB) via the read-only staging-buffer `copy_buffer` + fence
//! pattern from `frame_inspect/finalize.rs`, without ever writing to or overwriting any shadow or
//! guest slab buffer.
//!
//! # Scope & Limitations
//!
//! - `#1015`'s recorded subranges start at the bound UAV's `slab_offset` and are capped at
//!   64 KiB per subrange (up to 16 distinct subranges). This module produces a first-64KiB
//!   granule/pointer sanity summary over mutated shadow subranges and makes **no** claims about
//!   undocumented BVH header layouts.
//! - Uses [`gfx10_spv::BvhSpec::rdna2_public_spec()`], which defines `box16` (tag `4`, 64 B),
//!   `box32` (tag `5`, 128 B), and `triangle` (tags `0..=3`, 64 B) with 64-byte pointer granules
//!   and `empty_child == u32::MAX`. Because `rdna2_public_spec()` has **no** instance node type,
//!   pointer tags `6` and `7` are counted as invalid child pointers.
//! - An acceleration structure base that is not itself a box node is counted as a header and
//!   contributes nothing to box, child-tag or instance statistics. Which node the guest shader
//!   starts at is a runtime value (the node pointer operand of `image_bvh*_intersect_ray`), so
//!   offsets derived from a header are only dumped, labelled as candidates.
//! - Ray/hit/miss traversal counters are intentionally out of scope here (tracked separately in
//!   `#1019`).

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use gantry_host_api::command::{BufferCopy, BufferRange, CommandListKind, SubmitDesc};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass};
use gantry_host_api::{BufferId, HostGpu};
use gfx10_spv::spirv::BvhSpec;

use crate::cmdlist::shadow_arena::RtBuilderSubrange;
use crate::cmdlist::{
    MAX_RECORDED_MUTATING_SHADOW_SUBRANGE_BYTES, MAX_RECORDED_MUTATING_SHADOW_SUBRANGES,
    MutatingShadowSubrange,
};

use super::config::{DIAG_READBACK_TIMEOUT_NS, RtControlState};

/// Plain-data aggregate summary produced by the opt-in BVH shadow-subrange validator (`#1016`).
///
/// Summarizes first-64KiB granule occupancy, byte mutations, and child-pointer tag/bounds checks
/// across mutated shadow subranges using [`BvhSpec::rdna2_public_spec()`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BvhValidationSnapshot {
    /// Number of bounded shadow subranges successfully read back (pre + post) and validated.
    pub subranges_checked: u64,
    /// Number of bounded shadow subranges whose pre or post readback failed cleanly without
    /// guessing or failing the submission.
    pub subranges_unchecked: u64,
    /// Total count of bytes differing between pre- and post-submission readbacks.
    pub mutated_bytes: u64,
    /// Total count of 64-byte granules containing at least one non-zero byte in post-submission
    /// readbacks.
    pub populated_granules: u64,
    /// Total count of non-zero bytes observed across post-submission readbacks.
    pub nonzero_after_bytes: u64,
    /// Total child pointers decoded with `box16` tag (`4`).
    pub box16_child_ptrs: u64,
    /// Total child pointers decoded with `box32` tag (`5`).
    pub box32_child_ptrs: u64,
    /// Total child pointers decoded with `triangle` tags (`0..=3`).
    pub tri_child_ptrs: u64,
    /// Total non-empty child pointers with a known `rdna2_public_spec()` tag (`0..=5`) whose
    /// target node bytes fit completely within the sampled readback slice.
    pub valid_child_ptrs: u64,
    /// Valid in-bounds `box16` child pointers (tag `4`).
    pub valid_box16_child_ptrs: u64,
    /// Valid in-bounds `box32` child pointers (tag `5`).
    pub valid_box32_child_ptrs: u64,
    /// Valid in-bounds `triangle` child pointers (tags `0..=3`).
    pub valid_tri_child_ptrs: u64,
    /// Total non-empty invalid child pointers (exact sum of the four disjoint failure buckets
    /// below).
    pub invalid_child_ptrs: u64,
    /// Non-empty child pointers carrying an unsupported tag (e.g. tags `6` or `7`, since
    /// `rdna2_public_spec()` has no instance node type).
    pub invalid_unsupported_tag: u64,
    /// Supported-tag child pointers whose target node extends past the sampled readback window
    /// (`after.len()`) without arithmetic overflow, while fitting completely within the bound
    /// descriptor's clamped extent inside the shadowed slab (`end <= effective_allocation_len`,
    /// where `allocation_len` is the bound descriptor's clamped extent inside the slab).
    pub invalid_outside_sampled_window: u64,
    /// Supported-tag child pointers whose target byte offset (`gran_idx * granule`) or end
    /// (`off + node_size`) overflowed.
    pub invalid_arithmetic_overflow: u64,
    /// Supported-tag child pointers whose target node did not overflow and extends past the bound
    /// descriptor's clamped extent inside the shadowed slab (`end > effective_allocation_len`,
    /// where `allocation_len` is the bound descriptor's clamped extent inside the slab).
    pub invalid_outside_allocation: u64,
    /// Subranges whose first word refers back to granule 0 with a box or instance tag, which no
    /// node can do: a header. They are not walked.
    pub header_subranges: u64,
}

impl BvhValidationSnapshot {
    /// Returns `true` when zero subranges have been checked or marked unchecked and all counters
    /// are zero.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.subranges_checked == 0
            && self.subranges_unchecked == 0
            && self.mutated_bytes == 0
            && self.populated_granules == 0
            && self.nonzero_after_bytes == 0
            && self.box16_child_ptrs == 0
            && self.box32_child_ptrs == 0
            && self.tri_child_ptrs == 0
            && self.valid_child_ptrs == 0
            && self.valid_box16_child_ptrs == 0
            && self.valid_box32_child_ptrs == 0
            && self.valid_tri_child_ptrs == 0
            && self.invalid_child_ptrs == 0
            && self.invalid_unsupported_tag == 0
            && self.invalid_outside_sampled_window == 0
            && self.invalid_arithmetic_overflow == 0
            && self.invalid_outside_allocation == 0
            && self.header_subranges == 0
    }

    /// Accumulate `other` into `self` with saturating arithmetic.
    pub fn merge(&mut self, other: &Self) {
        self.subranges_checked = self
            .subranges_checked
            .saturating_add(other.subranges_checked);
        self.subranges_unchecked = self
            .subranges_unchecked
            .saturating_add(other.subranges_unchecked);
        self.mutated_bytes = self.mutated_bytes.saturating_add(other.mutated_bytes);
        self.populated_granules = self
            .populated_granules
            .saturating_add(other.populated_granules);
        self.nonzero_after_bytes = self
            .nonzero_after_bytes
            .saturating_add(other.nonzero_after_bytes);
        self.box16_child_ptrs = self.box16_child_ptrs.saturating_add(other.box16_child_ptrs);
        self.box32_child_ptrs = self.box32_child_ptrs.saturating_add(other.box32_child_ptrs);
        self.tri_child_ptrs = self.tri_child_ptrs.saturating_add(other.tri_child_ptrs);
        self.valid_child_ptrs = self.valid_child_ptrs.saturating_add(other.valid_child_ptrs);
        self.valid_box16_child_ptrs = self
            .valid_box16_child_ptrs
            .saturating_add(other.valid_box16_child_ptrs);
        self.valid_box32_child_ptrs = self
            .valid_box32_child_ptrs
            .saturating_add(other.valid_box32_child_ptrs);
        self.valid_tri_child_ptrs = self
            .valid_tri_child_ptrs
            .saturating_add(other.valid_tri_child_ptrs);
        self.invalid_child_ptrs = self
            .invalid_child_ptrs
            .saturating_add(other.invalid_child_ptrs);
        self.invalid_unsupported_tag = self
            .invalid_unsupported_tag
            .saturating_add(other.invalid_unsupported_tag);
        self.invalid_outside_sampled_window = self
            .invalid_outside_sampled_window
            .saturating_add(other.invalid_outside_sampled_window);
        self.invalid_arithmetic_overflow = self
            .invalid_arithmetic_overflow
            .saturating_add(other.invalid_arithmetic_overflow);
        self.invalid_outside_allocation = self
            .invalid_outside_allocation
            .saturating_add(other.invalid_outside_allocation);
        self.header_subranges = self.header_subranges.saturating_add(other.header_subranges);
    }

    /// Component-wise saturating subtraction (`self - baseline`) for capture-window deltas.
    #[must_use]
    pub const fn saturating_sub(&self, baseline: &Self) -> Self {
        Self {
            subranges_checked: self
                .subranges_checked
                .saturating_sub(baseline.subranges_checked),
            subranges_unchecked: self
                .subranges_unchecked
                .saturating_sub(baseline.subranges_unchecked),
            mutated_bytes: self.mutated_bytes.saturating_sub(baseline.mutated_bytes),
            populated_granules: self
                .populated_granules
                .saturating_sub(baseline.populated_granules),
            nonzero_after_bytes: self
                .nonzero_after_bytes
                .saturating_sub(baseline.nonzero_after_bytes),
            box16_child_ptrs: self
                .box16_child_ptrs
                .saturating_sub(baseline.box16_child_ptrs),
            box32_child_ptrs: self
                .box32_child_ptrs
                .saturating_sub(baseline.box32_child_ptrs),
            tri_child_ptrs: self.tri_child_ptrs.saturating_sub(baseline.tri_child_ptrs),
            valid_child_ptrs: self
                .valid_child_ptrs
                .saturating_sub(baseline.valid_child_ptrs),
            valid_box16_child_ptrs: self
                .valid_box16_child_ptrs
                .saturating_sub(baseline.valid_box16_child_ptrs),
            valid_box32_child_ptrs: self
                .valid_box32_child_ptrs
                .saturating_sub(baseline.valid_box32_child_ptrs),
            valid_tri_child_ptrs: self
                .valid_tri_child_ptrs
                .saturating_sub(baseline.valid_tri_child_ptrs),
            invalid_child_ptrs: self
                .invalid_child_ptrs
                .saturating_sub(baseline.invalid_child_ptrs),
            invalid_unsupported_tag: self
                .invalid_unsupported_tag
                .saturating_sub(baseline.invalid_unsupported_tag),
            invalid_outside_sampled_window: self
                .invalid_outside_sampled_window
                .saturating_sub(baseline.invalid_outside_sampled_window),
            invalid_arithmetic_overflow: self
                .invalid_arithmetic_overflow
                .saturating_sub(baseline.invalid_arithmetic_overflow),
            invalid_outside_allocation: self
                .invalid_outside_allocation
                .saturating_sub(baseline.invalid_outside_allocation),
            header_subranges: self
                .header_subranges
                .saturating_sub(baseline.header_subranges),
        }
    }
}

/// Disjoint classification of a supported-tag child pointer's target byte span
/// `[gran_idx * granule, gran_idx * granule + node_size)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChildTargetClassification {
    /// Target fits completely within the sampled readback slice (`end <= sampled_len`).
    Valid { offset: usize },
    /// Target extends past `sampled_len` without overflow and fits completely within
    /// `allocation_len.max(sampled_len)`.
    OutsideSampledWindow,
    /// Target offset or end calculation overflowed `u64` (or `usize` on narrower targets).
    ArithmeticOverflow,
    /// Target did not overflow and extends past `allocation_len.max(sampled_len)`.
    OutsideAllocation,
}

/// Classify a supported-tag child pointer target using exact `u64` checked arithmetic.
///
/// Precedence is fixed so the outcome buckets are mutually exclusive and exhaustive:
/// 1. Arithmetic overflow (`gran_idx * granule` or `off + node_size` overflows `u64`) ->
///    [`ChildTargetClassification::ArithmeticOverflow`].
/// 2. Fits within sampled readback slice (`end <= sampled_len`) ->
///    [`ChildTargetClassification::Valid`].
/// 3. Fits within effective allocation (`end <= allocation_len.max(sampled_len)`) ->
///    [`ChildTargetClassification::OutsideSampledWindow`].
/// 4. Otherwise (`end > allocation_len.max(sampled_len)`) ->
///    [`ChildTargetClassification::OutsideAllocation`].
fn classify_child_pointer_target(
    gran_idx: u64,
    granule: u64,
    node_size: u64,
    sampled_len: u64,
    allocation_len: u64,
) -> ChildTargetClassification {
    let effective_allocation_len = allocation_len.max(sampled_len);
    let Some(off) = gran_idx.checked_mul(granule) else {
        return ChildTargetClassification::ArithmeticOverflow;
    };
    let Some(end) = off.checked_add(node_size) else {
        return ChildTargetClassification::ArithmeticOverflow;
    };
    if end <= sampled_len {
        match usize::try_from(off) {
            Ok(offset) => ChildTargetClassification::Valid { offset },
            Err(_) => ChildTargetClassification::ArithmeticOverflow,
        }
    } else if end <= effective_allocation_len {
        ChildTargetClassification::OutsideSampledWindow
    } else {
        ChildTargetClassification::OutsideAllocation
    }
}

/// Pure validator over a pre/post byte snapshot of one bounded shadow subrange using
/// [`BvhSpec::rdna2_public_spec()`], conservatively assuming the allocation extent equals
/// `after.len()`.
///
/// For allocation-aware validation that distinguishes targets beyond the 64 KiB readback window
/// from genuine out-of-allocation pointers, use [`validate_bvh_subrange_with_extent`].
#[must_use]
pub fn validate_bvh_subrange(before: &[u8], after: &[u8]) -> BvhValidationSnapshot {
    validate_bvh_subrange_with_extent(before, after, after.len() as u64)
}

/// Pure validator over a pre/post byte snapshot of one bounded shadow subrange using
/// [`BvhSpec::rdna2_public_spec()`] and `allocation_len` — the bound descriptor's clamped extent
/// inside the shadowed slab starting at the subrange base.
///
/// Treats granule `0` as a candidate root box node (`box16` / `box32`, both with child pointer
/// offsets `[0, 4, 8, 12]` in `rdna2_public_spec()`) and walks reachable box children via a
/// cycle-safe visited-granule set without recursing into triangle payloads or assuming any
/// undocumented BVH header layout:
///
/// - A granule 0 whose first word names granule 0 with a box or instance tag is a header: it is
///   counted in `header_subranges` and not walked.
/// - Completely zeroed nodes (including an all-zero buffer) and individual `0x0000_0000` padding
///   dwords inside non-zero granules are skipped so zero words are not miscounted as triangle
///   pointers targeting granule `0` (`#1050`).
/// - `empty_child == u32::MAX` is counted as neither valid nor invalid.
/// - Pointer tags `6` and `7` (no instance node type in `rdna2_public_spec()`) are counted under
///   `invalid_unsupported_tag`.
/// - Supported-tag pointers whose `[off, off + node_size)` overflows are counted under
///   `invalid_arithmetic_overflow`.
/// - Supported-tag pointers extending past `after.len()` but within
///   `allocation_len.max(after.len() as u64)` are counted under `invalid_outside_sampled_window`.
/// - Supported-tag pointers extending past `allocation_len.max(after.len() as u64)` are counted
///   under `invalid_outside_allocation`.
#[must_use]
pub fn validate_bvh_subrange_with_extent(
    before: &[u8],
    after: &[u8],
    allocation_len: u64,
) -> BvhValidationSnapshot {
    let spec = BvhSpec::rdna2_public_spec();
    let granule = spec.granule_bytes.unwrap_or(64) as usize;
    let granule_u64 = u64::from(spec.granule_bytes.unwrap_or(64));
    let type_mask = spec.type_mask.unwrap_or(0x7);
    let type_shift = spec.type_shift.unwrap_or(0);
    let box16_type = spec.box16_node_type.unwrap_or(4);
    let box32_type = spec.box_node_type.unwrap_or(5);
    let tri_type = spec.tri_node_type.unwrap_or(0);
    let index_shift = spec.index_shift.unwrap_or(3);
    let empty_child = spec.empty_child.unwrap_or(u32::MAX);
    let box16_size = spec.box16_size.unwrap_or(64) as usize;
    let box32_size = spec.box_size.unwrap_or(128) as usize;
    let box16_size_u64 = u64::from(spec.box16_size.unwrap_or(64));
    let box32_size_u64 = u64::from(spec.box_size.unwrap_or(128));
    let tri_size_u64 = u64::from(spec.tri_size.unwrap_or(64));
    let box16_child_offsets = spec.box16_child_offsets.unwrap_or([0, 4, 8, 12]);
    let box32_child_offsets = spec.box_child_offsets.unwrap_or([0, 4, 8, 12]);
    let sampled_len = after.len() as u64;

    let min_len = before.len().min(after.len());
    let mut mutated_bytes = before[..min_len]
        .iter()
        .zip(&after[..min_len])
        .filter(|(b, a)| b != a)
        .count() as u64;
    mutated_bytes = mutated_bytes.saturating_add(before.len().abs_diff(after.len()) as u64);

    let nonzero_after_bytes = after.iter().filter(|&&b| b != 0).count() as u64;
    let populated_granules = if granule > 0 {
        after
            .chunks(granule)
            .filter(|chunk| chunk.iter().any(|&b| b != 0))
            .count() as u64
    } else {
        0
    };

    let mut snap = BvhValidationSnapshot {
        subranges_checked: 1,
        mutated_bytes,
        populated_granules,
        nonzero_after_bytes,
        ..BvhValidationSnapshot::default()
    };

    // Require at least one full granule and the box child-pointer fields to walk from granule 0.
    if granule == 0 || after.len() < granule {
        return snap;
    }
    let max_granules = after.len() / granule;
    if max_granules == 0 {
        return snap;
    }
    if after.len() >= 4 {
        let word0 = read_u32_le_at(after, 0);
        if word0 != empty_child
            && word0 >> index_shift == 0
            && (word0 >> type_shift) & type_mask >= box16_type
        {
            snap.header_subranges = 1;
            return snap;
        }
    }
    let mut visited = vec![false; max_granules];
    let mut worklist: Vec<(usize, [u32; 4], usize)> = Vec::new();
    // Root granule 0 uses box16_child_offsets (identical to box32_child_offsets in rdna2_public_spec).
    let root_node_size = granule.min(after.len());
    if after[..root_node_size].iter().any(|&b| b != 0) {
        visited[0] = true;
        worklist.push((0, box16_child_offsets, root_node_size));
    }

    while let Some((node_off, child_offsets, node_size)) = worklist.pop() {
        let Some(node_end) = node_off.checked_add(node_size) else {
            continue;
        };
        if node_end > after.len() {
            continue;
        }
        // Never treat an all-zero granule as four triangle pointers to granule 0.
        if !after[node_off..node_end].iter().any(|&b| b != 0) {
            continue;
        }
        for rel_off in child_offsets {
            let Some(ptr_off) = node_off.checked_add(rel_off as usize) else {
                continue;
            };
            let Some(ptr_end) = ptr_off.checked_add(4) else {
                continue;
            };
            if ptr_end > after.len() {
                continue;
            }
            let ptr = u32::from_le_bytes([
                after[ptr_off],
                after[ptr_off + 1],
                after[ptr_off + 2],
                after[ptr_off + 3],
            ]);
            if ptr == empty_child || ptr == 0 {
                continue;
            }
            let tag = (ptr >> type_shift) & type_mask;
            let gran_idx = u64::from(ptr >> index_shift);
            if tag == box16_type {
                snap.box16_child_ptrs = snap.box16_child_ptrs.saturating_add(1);
                match classify_child_pointer_target(
                    gran_idx,
                    granule_u64,
                    box16_size_u64,
                    sampled_len,
                    allocation_len,
                ) {
                    ChildTargetClassification::Valid { offset } => {
                        snap.valid_child_ptrs = snap.valid_child_ptrs.saturating_add(1);
                        snap.valid_box16_child_ptrs = snap.valid_box16_child_ptrs.saturating_add(1);
                        if let Ok(gran_idx_usize) = usize::try_from(gran_idx)
                            && gran_idx_usize < visited.len()
                            && !visited[gran_idx_usize]
                        {
                            visited[gran_idx_usize] = true;
                            worklist.push((offset, box16_child_offsets, box16_size));
                        }
                    }
                    ChildTargetClassification::OutsideSampledWindow => {
                        snap.invalid_child_ptrs = snap.invalid_child_ptrs.saturating_add(1);
                        snap.invalid_outside_sampled_window =
                            snap.invalid_outside_sampled_window.saturating_add(1);
                    }
                    ChildTargetClassification::ArithmeticOverflow => {
                        snap.invalid_child_ptrs = snap.invalid_child_ptrs.saturating_add(1);
                        snap.invalid_arithmetic_overflow =
                            snap.invalid_arithmetic_overflow.saturating_add(1);
                    }
                    ChildTargetClassification::OutsideAllocation => {
                        snap.invalid_child_ptrs = snap.invalid_child_ptrs.saturating_add(1);
                        snap.invalid_outside_allocation =
                            snap.invalid_outside_allocation.saturating_add(1);
                    }
                }
            } else if tag == box32_type {
                snap.box32_child_ptrs = snap.box32_child_ptrs.saturating_add(1);
                match classify_child_pointer_target(
                    gran_idx,
                    granule_u64,
                    box32_size_u64,
                    sampled_len,
                    allocation_len,
                ) {
                    ChildTargetClassification::Valid { offset } => {
                        snap.valid_child_ptrs = snap.valid_child_ptrs.saturating_add(1);
                        snap.valid_box32_child_ptrs = snap.valid_box32_child_ptrs.saturating_add(1);
                        if let Ok(gran_idx_usize) = usize::try_from(gran_idx)
                            && gran_idx_usize < visited.len()
                            && !visited[gran_idx_usize]
                        {
                            visited[gran_idx_usize] = true;
                            worklist.push((offset, box32_child_offsets, box32_size));
                        }
                    }
                    ChildTargetClassification::OutsideSampledWindow => {
                        snap.invalid_child_ptrs = snap.invalid_child_ptrs.saturating_add(1);
                        snap.invalid_outside_sampled_window =
                            snap.invalid_outside_sampled_window.saturating_add(1);
                    }
                    ChildTargetClassification::ArithmeticOverflow => {
                        snap.invalid_child_ptrs = snap.invalid_child_ptrs.saturating_add(1);
                        snap.invalid_arithmetic_overflow =
                            snap.invalid_arithmetic_overflow.saturating_add(1);
                    }
                    ChildTargetClassification::OutsideAllocation => {
                        snap.invalid_child_ptrs = snap.invalid_child_ptrs.saturating_add(1);
                        snap.invalid_outside_allocation =
                            snap.invalid_outside_allocation.saturating_add(1);
                    }
                }
            } else if tag >= tri_type && tag <= tri_type.saturating_add(3) {
                snap.tri_child_ptrs = snap.tri_child_ptrs.saturating_add(1);
                match classify_child_pointer_target(
                    gran_idx,
                    granule_u64,
                    tri_size_u64,
                    sampled_len,
                    allocation_len,
                ) {
                    ChildTargetClassification::Valid { .. } => {
                        snap.valid_child_ptrs = snap.valid_child_ptrs.saturating_add(1);
                        snap.valid_tri_child_ptrs = snap.valid_tri_child_ptrs.saturating_add(1);
                    }
                    ChildTargetClassification::OutsideSampledWindow => {
                        snap.invalid_child_ptrs = snap.invalid_child_ptrs.saturating_add(1);
                        snap.invalid_outside_sampled_window =
                            snap.invalid_outside_sampled_window.saturating_add(1);
                    }
                    ChildTargetClassification::ArithmeticOverflow => {
                        snap.invalid_child_ptrs = snap.invalid_child_ptrs.saturating_add(1);
                        snap.invalid_arithmetic_overflow =
                            snap.invalid_arithmetic_overflow.saturating_add(1);
                    }
                    ChildTargetClassification::OutsideAllocation => {
                        snap.invalid_child_ptrs = snap.invalid_child_ptrs.saturating_add(1);
                        snap.invalid_outside_allocation =
                            snap.invalid_outside_allocation.saturating_add(1);
                    }
                }
            } else {
                // `rdna2_public_spec()` has no instance node type: tags 6/7 (or any other tag)
                // count as unsupported-tag invalid child pointers.
                snap.invalid_child_ptrs = snap.invalid_child_ptrs.saturating_add(1);
                snap.invalid_unsupported_tag = snap.invalid_unsupported_tag.saturating_add(1);
            }
        }
    }

    snap
}

struct GlobalBvhValidationState {
    epoch: u64,
    accum: BvhValidationSnapshot,
}

impl Default for GlobalBvhValidationState {
    fn default() -> Self {
        Self {
            epoch: 1,
            accum: BvhValidationSnapshot::default(),
        }
    }
}

static BVH_VALIDATION_EPOCH: AtomicU64 = AtomicU64::new(1);
static GLOBAL_BVH_VALIDATION: OnceLock<Mutex<GlobalBvhValidationState>> = OnceLock::new();

/// Process-wide test lock serializing unit tests that reset/read the global BVH validation
/// accumulator under parallel `cargo test`.
#[cfg(test)]
pub(crate) static GLOBAL_BVH_VALIDATION_TEST_LOCK: Mutex<()> = Mutex::new(());

fn global_bvh_validation() -> &'static Mutex<GlobalBvhValidationState> {
    GLOBAL_BVH_VALIDATION.get_or_init(|| Mutex::new(GlobalBvhValidationState::default()))
}

/// Reset the process-global BVH validation accumulators (both `#1016` shadow-subrange and
/// `#1067` 4-stage traversal progression) and advance the session epoch at the start of a
/// boot-probe or `--launch` session.
pub fn begin_bvh_validation_session() {
    let mut global = global_bvh_validation()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    global.epoch = global.epoch.wrapping_add(1).max(1);
    BVH_VALIDATION_EPOCH.store(global.epoch, Ordering::Release);
    global.accum = BvhValidationSnapshot::default();
    drop(global);
    let mut trav = global_bvh_traversal_validation()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    *trav = BvhTraversalValidateSnapshot::default();
    TLAS_ROOTS_OVERLAPPING_BUILDER_UAVS.store(0, Ordering::Release);
    TLAS_ROOTS_OUTSIDE_BUILDER_UAVS.store(0, Ordering::Release);
    TLAS_OVERLAP_TRACE_COUNT.store(0, Ordering::Release);
    RECENT_BUILDER_RANGES_DROPPED.store(0, Ordering::Release);
    TLAS_ROOT_HEX_DUMP_EMITTED.store(false, Ordering::Release);
    TLAS_INSTANCE_HEX_DUMP_EMITTED.store(false, Ordering::Release);
    CAPTURE_ROOT_DUMP_ARMED.store(false, Ordering::Release);
    if let Some(psos) = TRAVERSAL_ROOT_PSOS.get() {
        psos.lock().unwrap_or_else(|p| p.into_inner()).clear();
    }
    recent_builder_ranges()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clear();
    traversal_root_origins()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clear();
}

/// Return a snapshot of the process-global BVH validation accumulator (used by
/// `--probe-summary-json`).
#[must_use]
pub fn snapshot_global_bvh_validation() -> BvhValidationSnapshot {
    global_bvh_validation()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .accum
}

pub(crate) fn record_global_bvh_validation(delta: &BvhValidationSnapshot) {
    if delta.is_empty() {
        return;
    }
    let mut global = global_bvh_validation()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    global.accum.merge(delta);
}

/// Baseline guard for a `frame_inspect` per-capture BVH validation delta (`#1016`).
pub(crate) struct BvhValidationCaptureGuard {
    start_epoch: u64,
    baseline: BvhValidationSnapshot,
}

impl BvhValidationCaptureGuard {
    #[must_use]
    pub(crate) fn begin() -> Self {
        let global = global_bvh_validation()
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        Self {
            start_epoch: global.epoch,
            baseline: global.accum,
        }
    }

    #[must_use]
    pub(crate) fn finish(self) -> BvhValidationSnapshot {
        let global = global_bvh_validation()
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if global.epoch == self.start_epoch {
            global.accum.saturating_sub(&self.baseline)
        } else {
            global.accum
        }
    }
}

/// Read back up to [`MAX_RECORDED_MUTATING_SHADOW_SUBRANGES`] bounded shadow subranges whose
/// `(slab_id, entry_id, chunk_buffer_id)` are still live in `shadow_arena`, pinning an active
/// recording epoch on `device_timeline` across liveness checking and the staging copy + fence
/// wait so concurrent `evict_shadow` cannot destroy `chunk_buffer_id` mid-copy (`#1016`, `#1046`).
///
/// Strictly read-only: never writes to or modifies any shadow chunk or guest slab buffer. Any
/// subrange whose shadow entry was evicted or refreshed is skipped with zero `copy_buffer` calls
/// and returned as `None` (counted cleanly as `subranges_unchecked` by
/// [`validate_and_record_subranges`]).
pub(crate) fn read_shadow_subranges(
    host: &dyn HostGpu,
    shadow_arena: &crate::cmdlist::ShadowArenaOwner,
    device_timeline: Option<&crate::resource::DeviceTimeline>,
    subranges: &[MutatingShadowSubrange],
) -> Vec<Option<Vec<u8>>> {
    let mut out: Vec<Option<Vec<u8>>> = vec![None; subranges.len()];
    if subranges.is_empty() {
        return out;
    }
    let effective_timeline =
        device_timeline.or_else(|| shadow_arena.device_timeline().map(std::sync::Arc::as_ref));
    let _epoch_pin = ReadbackEpochPinGuard::pin(effective_timeline);
    let mut live_indices: Vec<usize> = Vec::with_capacity(subranges.len());
    let mut live_subranges: Vec<MutatingShadowSubrange> = Vec::with_capacity(subranges.len());
    for (idx, sub) in subranges.iter().enumerate() {
        if shadow_arena.is_subrange_live(sub) {
            live_indices.push(idx);
            live_subranges.push(*sub);
        }
    }
    if live_subranges.is_empty() {
        return out;
    }
    let reads = read_shadow_subranges_raw(host, &live_subranges);
    for (out_idx, read) in live_indices.into_iter().zip(reads) {
        out[out_idx] = read;
    }
    out
}

fn read_shadow_subranges_raw(
    host: &dyn HostGpu,
    subranges: &[MutatingShadowSubrange],
) -> Vec<Option<Vec<u8>>> {
    let count = subranges.len().min(MAX_RECORDED_MUTATING_SHADOW_SUBRANGES);
    let mut out: Vec<Option<Vec<u8>>> = vec![None; subranges.len()];
    if count == 0 {
        return out;
    }

    struct PlannedSubrange {
        idx: usize,
        src: MutatingShadowSubrange,
        len: u64,
        dst_offset: u64,
    }

    let mut planned = Vec::with_capacity(count);
    let mut total_bytes: u64 = 0;
    for (idx, &src) in subranges.iter().enumerate().take(count) {
        let len = src.len.min(MAX_RECORDED_MUTATING_SHADOW_SUBRANGE_BYTES);
        if len == 0 {
            continue;
        }
        let Some(next_total) = total_bytes.checked_add(len) else {
            continue;
        };
        planned.push(PlannedSubrange {
            idx,
            src,
            len,
            dst_offset: total_bytes,
        });
        total_bytes = next_total;
    }
    if planned.is_empty() || total_bytes == 0 {
        return out;
    }

    let staging_desc = BufferDesc::new(
        total_bytes,
        BufferUsage {
            copy_dest: true,
            ..BufferUsage::NONE
        },
    )
    .in_memory(MemoryClass::Readback);

    let init = (|| {
        let staging = host.create_buffer(&staging_desc)?;
        let cmd = match host.create_command_list(CommandListKind::Copy) {
            Ok(c) => c,
            Err(e) => {
                host.destroy_buffer(staging);
                return Err(e);
            }
        };
        let fence = match host.create_fence(0) {
            Ok(f) => f,
            Err(e) => {
                host.destroy_command_list(cmd);
                host.destroy_buffer(staging);
                return Err(e);
            }
        };
        Ok((staging, cmd, fence))
    })();

    let Ok((staging, cmd, fence)) = init else {
        return out;
    };

    let mut recorded_ok: Vec<&PlannedSubrange> = Vec::with_capacity(planned.len());
    if host.begin_command_list(cmd).is_ok() {
        for p in &planned {
            let copy = BufferCopy {
                src: BufferRange::new(p.src.chunk_buffer_id, p.src.chunk_offset, p.len),
                dst_buffer: staging,
                dst_offset: p.dst_offset,
            };
            if host.copy_buffer(cmd, &copy).is_ok() {
                recorded_ok.push(p);
            }
        }
        let end_ok = host.end_command_list(cmd).is_ok();
        if end_ok && !recorded_ok.is_empty() {
            let cmds = [cmd];
            let submit = SubmitDesc::new(&cmds).signalling(fence, 1);
            if host.submit(&submit).is_ok() {
                if host
                    .wait_fence(fence, 1, Some(DIAG_READBACK_TIMEOUT_NS))
                    .is_err()
                {
                    // The copy may still be in flight: keep its handles.
                    return out;
                }
                if let Ok(mut mapped) = host.map_buffer(staging, 0, total_bytes) {
                    for p in &recorded_ok {
                        let mut bytes = vec![0u8; p.len as usize];
                        if mapped.read(p.dst_offset, &mut bytes).is_ok() {
                            out[p.idx] = Some(bytes);
                        }
                    }
                    host.unmap_buffer(mapped);
                }
            }
        }
    }

    host.destroy_fence(fence);
    host.destroy_command_list(cmd);
    host.destroy_buffer(staging);
    out
}

struct ReadbackEpochPinGuard<'a> {
    timeline: Option<&'a crate::resource::DeviceTimeline>,
    epoch: u64,
}

impl<'a> ReadbackEpochPinGuard<'a> {
    fn pin(timeline: Option<&'a crate::resource::DeviceTimeline>) -> Self {
        let epoch = timeline.map_or(0, crate::resource::DeviceTimeline::pin_recording_epoch);
        Self { timeline, epoch }
    }
}

impl Drop for ReadbackEpochPinGuard<'_> {
    fn drop(&mut self) {
        if let Some(tl) = self.timeline
            && self.epoch != 0
        {
            tl.release_recording_epoch(self.epoch);
        }
    }
}

/// Validate paired pre/post shadow subrange readbacks and record the aggregate result into both
/// `rt_control` and the process-global accumulator.
pub(crate) fn validate_and_record_subranges(
    rt_control: &RtControlState,
    subranges: &[MutatingShadowSubrange],
    before: &[Option<Vec<u8>>],
    after: &[Option<Vec<u8>>],
) -> BvhValidationSnapshot {
    let len = before.len().max(after.len()).max(subranges.len());
    let mut total = BvhValidationSnapshot::default();
    for i in 0..len {
        match (
            before.get(i).and_then(Option::as_deref),
            after.get(i).and_then(Option::as_deref),
        ) {
            (Some(b), Some(a)) => {
                let allocation_len = subranges
                    .get(i)
                    .map_or(a.len() as u64, |s| s.allocation_len);
                let single = validate_bvh_subrange_with_extent(b, a, allocation_len);
                total.merge(&single);
            }
            _ => {
                total.subranges_unchecked = total.subranges_unchecked.saturating_add(1);
            }
        }
    }
    if !total.is_empty() {
        rt_control.record_bvh_validation(&total);
    }
    total
}

// ============================================================================
// 4-Stage RT Traversal Progression Walker (`#1067`, `NYXIA_RT_DIAG_VALIDATE=1`)
// ============================================================================

/// Maximum unique candidate TLAS root guest VAs harvested per submit (`#1067`).
pub const MAX_TRAVERSAL_ROOTS: usize = 16;

/// Maximum internal TLAS `box16`/`box32` nodes visited via bounded BFS per walk (`#1067`).
pub const MAX_TLAS_NODES: usize = 4096;

/// Maximum unique BLAS roots walked across all `InstanceNode`s per walk (`#1067`).
pub const MAX_BLAS_WALKS: usize = 64;

/// Maximum internal BLAS `box16`/`box32` nodes visited via bounded BFS across all BLAS walks
/// (`#1067`).
pub const MAX_BLAS_NODES: usize = 8192;

/// Hard per-submit shadow staging readback byte budget (`2 MiB`) for the 4-stage traversal
/// progression walker (`#1067`).
pub const MAX_VALIDATE_READBACK_BYTES: u64 = 2 * 1024 * 1024;

/// Page size (`64 KiB`) used when caching shadow-chunk readback slices under
/// [`MAX_VALIDATE_READBACK_BYTES`].
const VALIDATE_READBACK_PAGE_BYTES: u64 = 65_536;

/// Maximum canonical 48-bit GPU virtual address allowed for BVH nodes.
const MAX_CANONICAL_VA_EXCLUSIVE: u64 = 1u64 << 48;

/// Plain-data aggregate summary produced by the opt-in 4-stage `TLAS -> InstanceNode -> BLAS ->
/// Triangle` traversal progression walker (`NYXIA_RT_DIAG_VALIDATE=1`, `#1067`).
///
/// Reports exact counts and rejection reasons at every stage transition using public RDNA2
/// `BvhSpec::rdna2_public_spec()` (`box16` tag `4`, `box32` tag `5`, triangle tags `0..=3`) and
/// public `D3D12_RAYTRACING_INSTANCE_DESC`-laid-out `InstanceNode` (tag `6`, 128 B).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BvhTraversalValidateSnapshot {
    // Stage 1: TLAS Root
    /// Candidate TLAS root guest VAs inspected.
    pub tlas_roots_inspected: u64,
    /// Candidate TLAS roots whose initial 128 B could not be read (unmapped / out of budget).
    pub tlas_root_unmapped: u64,
    /// Candidate TLAS roots whose initial 128 B were all zero.
    pub tlas_root_zeroed: u64,
    /// Candidate TLAS root box nodes containing at least one inverted child AABB (`min > max`).
    pub tlas_root_inverted_aabb: u64,
    /// Candidate TLAS roots that are not box nodes themselves (headers). Not walked.
    pub tlas_root_header: u64,
    // Stage 2: TLAS Internal (box16/box32, bounded BFS MAX_TLAS_NODES = 4096)
    /// TLAS `box16` internal nodes walked.
    pub tlas_box16_nodes: u64,
    /// TLAS `box32` internal nodes walked.
    pub tlas_box32_nodes: u64,
    /// TLAS non-empty child slots rejected for an inverted AABB (`min > max` on any axis).
    pub tlas_box_inverted_aabb: u64,
    /// TLAS box child pointers whose target node bytes were unmapped / unreadable.
    pub tlas_child_unmapped: u64,
    /// TLAS box child pointers whose target node bytes were all zero.
    pub tlas_child_zeroed: u64,
    /// Histogram of non-empty TLAS child pointer 3-bit tags (`0..8`).
    pub tlas_child_tag_counts: [u64; 8],
    // Stage 3: InstanceNode (tag 6, 128 B)
    /// Unique `InstanceNode`s (tag `6`) inspected from TLAS children.
    pub instance_nodes_inspected: u64,
    /// `InstanceNode` targets whose 128 B could not be read.
    pub instance_node_unmapped: u64,
    /// `InstanceNode` targets whose 128 B were all zero.
    pub instance_node_zeroed: u64,
    /// `InstanceNode`s rejected for a non-finite or all-zero 3x4 transform at `+0x00..+0x30`.
    pub instance_xform_invalid: u64,
    /// `InstanceNode`s rejected because the 8-bit `InstanceMask` (`+0x30` bits `[24..32]`) was 0.
    pub instance_mask_zero: u64,
    /// `InstanceNode`s rejected because `+0x38` BLAS pointer was a sentinel (`0`, `0x3FFF_FFFF`, or `0xFFFF_FFFF`).
    pub instance_blas_sentinel: u64,
    /// `InstanceNode`s whose non-sentinel BLAS root address was unmapped / unreadable.
    pub instance_blas_unmapped: u64,
    /// `InstanceNode`s whose non-sentinel BLAS root 128 B were all zero.
    pub instance_blas_zeroed: u64,
    // Stage 4: BLAS Root -> Internal -> Triangle Leaves (tags 0..=3, MAX_BLAS_NODES = 8192)
    /// Unique mapped non-zero BLAS roots reached from valid `InstanceNode`s (capped at `64`).
    pub unique_blas_reached: u64,
    /// BLAS root box nodes containing at least one inverted child AABB (`min > max`).
    pub blas_root_inverted_aabb: u64,
    /// BLAS roots that are not box nodes themselves (headers). Not walked.
    pub blas_root_header: u64,
    /// BLAS non-empty child slots rejected for an inverted AABB (`min > max` on any axis).
    pub blas_box_inverted_aabb: u64,
    /// BLAS child pointers (box or triangle) whose target node bytes were unmapped / unreadable.
    pub blas_child_unmapped: u64,
    /// BLAS internal box child pointers whose target node bytes were all zero.
    pub blas_child_zeroed: u64,
    /// Valid, finite, non-zero, non-degenerate triangle leaf nodes (tags `0..=3`) reached.
    pub blas_reachable_tri_nodes: u64,
    /// Triangle leaf targets (tags `0..=3`) whose 64 B payload was all zero.
    pub blas_tri_zeroed: u64,
    /// Non-zero triangle leaf targets whose vertices were non-finite or had zero cross-product area.
    pub blas_tri_degenerate: u64,
}

impl BvhTraversalValidateSnapshot {
    /// Returns `true` when every counter is zero.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.tlas_roots_inspected == 0
            && self.tlas_root_unmapped == 0
            && self.tlas_root_zeroed == 0
            && self.tlas_root_inverted_aabb == 0
            && self.tlas_root_header == 0
            && self.blas_root_header == 0
            && self.tlas_box16_nodes == 0
            && self.tlas_box32_nodes == 0
            && self.tlas_box_inverted_aabb == 0
            && self.tlas_child_unmapped == 0
            && self.tlas_child_zeroed == 0
            && self.tlas_child_tag_counts[0] == 0
            && self.tlas_child_tag_counts[1] == 0
            && self.tlas_child_tag_counts[2] == 0
            && self.tlas_child_tag_counts[3] == 0
            && self.tlas_child_tag_counts[4] == 0
            && self.tlas_child_tag_counts[5] == 0
            && self.tlas_child_tag_counts[6] == 0
            && self.tlas_child_tag_counts[7] == 0
            && self.instance_nodes_inspected == 0
            && self.instance_node_unmapped == 0
            && self.instance_node_zeroed == 0
            && self.instance_xform_invalid == 0
            && self.instance_mask_zero == 0
            && self.instance_blas_sentinel == 0
            && self.instance_blas_unmapped == 0
            && self.instance_blas_zeroed == 0
            && self.unique_blas_reached == 0
            && self.blas_root_inverted_aabb == 0
            && self.blas_box_inverted_aabb == 0
            && self.blas_child_unmapped == 0
            && self.blas_child_zeroed == 0
            && self.blas_reachable_tri_nodes == 0
            && self.blas_tri_zeroed == 0
            && self.blas_tri_degenerate == 0
    }

    /// Accumulate `other` into `self` with saturating arithmetic.
    pub fn merge(&mut self, other: &Self) {
        self.tlas_roots_inspected = self
            .tlas_roots_inspected
            .saturating_add(other.tlas_roots_inspected);
        self.tlas_root_unmapped = self
            .tlas_root_unmapped
            .saturating_add(other.tlas_root_unmapped);
        self.tlas_root_zeroed = self.tlas_root_zeroed.saturating_add(other.tlas_root_zeroed);
        self.tlas_root_inverted_aabb = self
            .tlas_root_inverted_aabb
            .saturating_add(other.tlas_root_inverted_aabb);
        self.tlas_root_header = self.tlas_root_header.saturating_add(other.tlas_root_header);
        self.blas_root_header = self.blas_root_header.saturating_add(other.blas_root_header);
        self.tlas_box16_nodes = self.tlas_box16_nodes.saturating_add(other.tlas_box16_nodes);
        self.tlas_box32_nodes = self.tlas_box32_nodes.saturating_add(other.tlas_box32_nodes);
        self.tlas_box_inverted_aabb = self
            .tlas_box_inverted_aabb
            .saturating_add(other.tlas_box_inverted_aabb);
        self.tlas_child_unmapped = self
            .tlas_child_unmapped
            .saturating_add(other.tlas_child_unmapped);
        self.tlas_child_zeroed = self
            .tlas_child_zeroed
            .saturating_add(other.tlas_child_zeroed);
        for (dst, src) in self
            .tlas_child_tag_counts
            .iter_mut()
            .zip(other.tlas_child_tag_counts)
        {
            *dst = dst.saturating_add(src);
        }
        self.instance_nodes_inspected = self
            .instance_nodes_inspected
            .saturating_add(other.instance_nodes_inspected);
        self.instance_node_unmapped = self
            .instance_node_unmapped
            .saturating_add(other.instance_node_unmapped);
        self.instance_node_zeroed = self
            .instance_node_zeroed
            .saturating_add(other.instance_node_zeroed);
        self.instance_xform_invalid = self
            .instance_xform_invalid
            .saturating_add(other.instance_xform_invalid);
        self.instance_mask_zero = self
            .instance_mask_zero
            .saturating_add(other.instance_mask_zero);
        self.instance_blas_sentinel = self
            .instance_blas_sentinel
            .saturating_add(other.instance_blas_sentinel);
        self.instance_blas_unmapped = self
            .instance_blas_unmapped
            .saturating_add(other.instance_blas_unmapped);
        self.instance_blas_zeroed = self
            .instance_blas_zeroed
            .saturating_add(other.instance_blas_zeroed);
        self.unique_blas_reached = self
            .unique_blas_reached
            .saturating_add(other.unique_blas_reached);
        self.blas_root_inverted_aabb = self
            .blas_root_inverted_aabb
            .saturating_add(other.blas_root_inverted_aabb);
        self.blas_box_inverted_aabb = self
            .blas_box_inverted_aabb
            .saturating_add(other.blas_box_inverted_aabb);
        self.blas_child_unmapped = self
            .blas_child_unmapped
            .saturating_add(other.blas_child_unmapped);
        self.blas_child_zeroed = self
            .blas_child_zeroed
            .saturating_add(other.blas_child_zeroed);
        self.blas_reachable_tri_nodes = self
            .blas_reachable_tri_nodes
            .saturating_add(other.blas_reachable_tri_nodes);
        self.blas_tri_zeroed = self.blas_tri_zeroed.saturating_add(other.blas_tri_zeroed);
        self.blas_tri_degenerate = self
            .blas_tri_degenerate
            .saturating_add(other.blas_tri_degenerate);
    }
}

static GLOBAL_BVH_TRAVERSAL_VALIDATION: OnceLock<Mutex<BvhTraversalValidateSnapshot>> =
    OnceLock::new();

fn global_bvh_traversal_validation() -> &'static Mutex<BvhTraversalValidateSnapshot> {
    GLOBAL_BVH_TRAVERSAL_VALIDATION
        .get_or_init(|| Mutex::new(BvhTraversalValidateSnapshot::default()))
}

/// Return a snapshot of the process-global 4-stage BVH traversal validation accumulator (used by
/// `--probe-summary-json` and `--launch` summary export).
#[must_use]
pub fn snapshot_global_bvh_traversal_validation() -> BvhTraversalValidateSnapshot {
    *global_bvh_traversal_validation()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
}

pub(crate) fn record_global_bvh_traversal_validation(delta: &BvhTraversalValidateSnapshot) {
    if delta.is_empty() {
        return;
    }
    let mut global = global_bvh_traversal_validation()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    global.merge(delta);
}

/// Read-only guest-VA memory reader used by [`walk_tlas_to_triangles`].
pub trait GuestBvhReader {
    /// Read `dst.len()` bytes starting at `guest_va` into `dst`.
    /// Returns `true` when the full `[guest_va, guest_va + dst.len())` span is mapped and
    /// readable; returns `false` on unmapped, out-of-budget, or unreadable addresses.
    fn read_bytes(&mut self, guest_va: u64, dst: &mut [u8]) -> bool;

    /// Called between the statistics walk and the dumps, so that a budgeted reader gives the
    /// dumps their own allowance.
    fn begin_dump_phase(&mut self) {}
}

/// Exact IEEE-754 binary16 -> `f32` conversion for RDNA2 `box16` AABB validation.
#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let val = (mant as f32) * f32::from_bits(0x3380_0000); // 2^-24
            if sign != 0 { -val } else { val }
        }
    } else if exp == 31 {
        if mant == 0 {
            f32::from_bits(sign | 0x7F80_0000)
        } else {
            f32::from_bits(sign | 0x7FC0_0000 | (mant << 13))
        }
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

#[inline]
fn read_u32_le_at(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
fn read_u64_le_at(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

#[inline]
fn read_f32_le_at(buf: &[u8], off: usize) -> f32 {
    f32::from_bits(read_u32_le_at(buf, off))
}

#[inline]
fn read_box16_bounds(node: &[u8], slot: usize) -> [f32; 6] {
    let base = 16 + slot * 12;
    let mut out = [0.0f32; 6];
    for (k, dst) in out.iter_mut().enumerate() {
        let off = base + k * 2;
        *dst = f16_to_f32(u16::from_le_bytes([node[off], node[off + 1]]));
    }
    out
}

#[inline]
fn read_box32_bounds(node: &[u8], slot: usize) -> [f32; 6] {
    let base = 16 + slot * 24;
    let mut out = [0.0f32; 6];
    for (k, dst) in out.iter_mut().enumerate() {
        *dst = read_f32_le_at(node, base + k * 4);
    }
    out
}

/// Returns `true` when any axis has canonical `min > max` (non-NaN; `-0.0` equals `+0.0`).
#[inline]
fn bounds_are_inverted(b: [f32; 6]) -> bool {
    (0..3).any(|a| !b[a].is_nan() && !b[a + 3].is_nan() && b[a] > b[a + 3])
}

/// Returns `true` when `node` structurally resembles an RDNA2 `box32` node (`128` B):
/// child pointers at `[0..16]` are either empty (`u32::MAX` / `0`) or plausible tags (`0..=6`)
/// with plausible granule indices (`< 1 << 24`), and every non-empty child slot carries finite
/// `f32` AABB bounds (including inverted finite AABBs so inverted roots are still classified).
fn looks_like_box32_node(node: &[u8; 128]) -> bool {
    let mut non_empty = 0usize;
    let mut all_empty_sentinel = true;
    for slot in 0..4 {
        let ptr = read_u32_le_at(node, slot * 4);
        if ptr != u32::MAX {
            all_empty_sentinel = false;
        }
        if ptr == 0 || ptr == u32::MAX {
            continue;
        }
        let tag = ptr & 0x7;
        let gran = ptr >> 3;
        if tag > 6 || gran >= (1 << 24) {
            return false;
        }
        let b = read_box32_bounds(node, slot);
        if b.iter()
            .any(|v| !v.is_finite() || (*v != 0.0 && v.is_subnormal()))
        {
            return false;
        }
        non_empty += 1;
    }
    non_empty > 0 || all_empty_sentinel
}

/// Returns `true` when `node` structurally resembles an RDNA2 `box16` node (`64` B).
fn looks_like_box16_node(node: &[u8]) -> bool {
    if node.len() < 64 {
        return false;
    }
    let mut non_empty = 0usize;
    let mut all_empty_sentinel = true;
    for slot in 0..4 {
        let ptr = read_u32_le_at(node, slot * 4);
        if ptr != u32::MAX {
            all_empty_sentinel = false;
        }
        if ptr == 0 || ptr == u32::MAX {
            continue;
        }
        let tag = ptr & 0x7;
        let gran = ptr >> 3;
        if tag > 6 || gran >= (1 << 24) {
            return false;
        }
        let b = read_box16_bounds(node, slot);
        if b.iter()
            .any(|v| !v.is_finite() || (*v != 0.0 && v.abs() < 6.1035156e-5))
        {
            return false;
        }
        non_empty += 1;
    }
    non_empty > 0 || all_empty_sentinel
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BoxNodeKind {
    Box16,
    Box32,
}

impl BoxNodeKind {
    #[inline]
    const fn as_str(self) -> &'static str {
        match self {
            Self::Box16 => "box16",
            Self::Box32 => "box32",
        }
    }
}

/// Classify whether a 128-byte candidate starting at granule `node_gran` (relative to `bvh_base`)
/// is a `box32` node, a `box16` node, or neither (e.g., an acceleration-structure header).
///
/// Uses two structural invariants to disambiguate `box32` vs `box16`:
/// 1. A 128-byte `box32` node occupies granules `node_gran` and `node_gran + 1`, so none of its
///    child pointers can target `node_gran` or `node_gran + 1`. A 64-byte `box16` node occupies
///    only `node_gran`, so `node_gran + 1` is a valid child granule.
/// 2. When both encodings look structurally plausible, prefer the encoding whose child AABBs are
///    not inverted (interpreting `f16` bounds as `f32` or vice versa typically yields inverted
///    bounds).
fn classify_root_box_candidate(buf: &[u8; 128], node_gran: u64) -> Option<BoxNodeKind> {
    let mut b32_ok = looks_like_box32_node(buf);
    if b32_ok {
        for slot in 0..4 {
            let ptr = read_u32_le_at(buf, slot * 4);
            if ptr == 0 || ptr == u32::MAX {
                continue;
            }
            let gran = u64::from(ptr >> 3);
            if gran == node_gran || gran == node_gran.saturating_add(1) {
                b32_ok = false;
                break;
            }
        }
    }
    let mut b16_ok = looks_like_box16_node(&buf[..64]);
    if b16_ok {
        for slot in 0..4 {
            let ptr = read_u32_le_at(buf, slot * 4);
            if ptr == 0 || ptr == u32::MAX {
                continue;
            }
            let gran = u64::from(ptr >> 3);
            if gran == node_gran {
                b16_ok = false;
                break;
            }
        }
    }
    match (b32_ok, b16_ok) {
        (true, false) => Some(BoxNodeKind::Box32),
        (false, true) => Some(BoxNodeKind::Box16),
        (false, false) => None,
        (true, true) => {
            let b32_any_inv = (0..4).any(|s| {
                let ptr = read_u32_le_at(buf, s * 4);
                ptr != 0 && ptr != u32::MAX && bounds_are_inverted(read_box32_bounds(buf, s))
            });
            let b16_any_inv = (0..4).any(|s| {
                let ptr = read_u32_le_at(buf, s * 4);
                ptr != 0 && ptr != u32::MAX && bounds_are_inverted(read_box16_bounds(buf, s))
            });
            if b32_any_inv && !b16_any_inv {
                Some(BoxNodeKind::Box16)
            } else {
                Some(BoxNodeKind::Box32)
            }
        }
    }
}

/// Maximum 64-byte-aligned offset from a BVH base accepted for header-derived candidates.
const MAX_BVH_HEADER_ROOT_OFFSET: u64 = 16 * 1024 * 1024;

/// Maximum candidate root offsets derived from one header.
const MAX_ROOT_CANDIDATES: usize = 8;

/// Decode a tagged RDNA 2 `box16`/`box32` node pointer (`tag = word & 7` in `{4, 5}`,
/// byte offset = `(word >> 3) * 64`) bounded to `64..=MAX_BVH_HEADER_ROOT_OFFSET`.
fn decode_tagged_box_ptr(word: u32) -> Option<(u64, BoxNodeKind)> {
    let kind = match word & 7 {
        4 => BoxNodeKind::Box16,
        5 => BoxNodeKind::Box32,
        _ => return None,
    };
    let off = u64::from(word >> 3).checked_mul(64)?;
    if !(64..=MAX_BVH_HEADER_ROOT_OFFSET).contains(&off) {
        return None;
    }
    Some((off, kind))
}

/// The box node at `bvh_base` itself, or `None` when those bytes are a header (or anything else
/// that is not a box node). Nothing is followed from a header.
fn classify_direct_root(first_128: &[u8; 128]) -> Option<BoxNodeKind> {
    let kind = classify_root_box_candidate(first_128, 0)?;
    // Avoid misclassifying a zero-prefix header whose `w[1]` or `w[12]` holds a tagged
    // box16/box32 root pointer as a direct root box node.
    let zero_w0_w2 = read_u32_le_at(first_128, 0x00) == 0 && read_u32_le_at(first_128, 0x08) == 0;
    let header_like_w1 = zero_w0_w2
        && read_u32_le_at(first_128, 0x0C) == 0
        && matches!(read_u32_le_at(first_128, 0x04) & 7, 4 | 5)
        && match kind {
            BoxNodeKind::Box16 => read_box16_bounds(first_128, 1) == [0.0; 6],
            BoxNodeKind::Box32 => read_box32_bounds(first_128, 1) == [0.0; 6],
        };
    let header_like_w12 =
        zero_w0_w2 && decode_tagged_box_ptr(read_u32_le_at(first_128, 0x30)).is_some();
    (!header_like_w1 && !header_like_w12).then_some(kind)
}

/// Offsets from a header's base where the root node might be, at most [`MAX_ROOT_CANDIDATES`].
/// None of them is confirmed: `+0x80`, tagged node pointers in words 1, 12 and 16, 64-byte
/// aligned values in later header words, and `+0x100`.
fn root_candidates(header: &[u8; 128]) -> Vec<(String, u64)> {
    fn push(out: &mut Vec<(String, u64)>, source: String, off: u64) {
        if out.len() < MAX_ROOT_CANDIDATES && out.iter().all(|&(_, o)| o != off) {
            out.push((source, off));
        }
    }
    let aligned = |v: u64| (64..=MAX_BVH_HEADER_ROOT_OFFSET).contains(&v) && v.is_multiple_of(64);
    let mut out = Vec::new();
    push(&mut out, "base_0x80".to_string(), 0x80);
    for word in [1usize, 12, 16] {
        if let Some((off, _)) = decode_tagged_box_ptr(read_u32_le_at(header, word * 4)) {
            push(&mut out, format!("w{word}_tagged"), off);
        }
    }
    // Word 16 (`+0x40`) first: the traversal shaders read that field.
    for word in std::iter::once(16usize).chain(1..32) {
        let off = u64::from(read_u32_le_at(header, word * 4));
        if aligned(off) {
            push(&mut out, format!("w{word}_offset"), off);
        }
    }
    push(&mut out, "base_0x100".to_string(), 0x100);
    out
}

/// What the walk saw that a later dump needs.
#[derive(Default)]
struct WalkDumps {
    /// Payload and readability of the first tag-6 instance nodes.
    instances: Vec<([u8; 128], bool)>,
    /// First BLAS roots that are headers.
    header_blas: Vec<u64>,
}

/// Pure, bounded 4-stage `TLAS -> InstanceNode -> BLAS -> Triangle` traversal progression walker
/// (`NYXIA_RT_DIAG_VALIDATE=1`, `#1067`).
///
/// Inspects up to [`MAX_TRAVERSAL_ROOTS`] unique candidate TLAS root guest VAs using `reader`:
/// 1. **Stage 1 (TLAS Root):** validates mapping, non-zero payload, header vs direct root box,
///    and inverted root AABBs.
/// 2. **Stage 2 (TLAS Internal `box16`/`box32`):** bounded BFS up to [`MAX_TLAS_NODES`],
///    recording box counts, inverted child AABBs, child tag histograms, and unmapped/zeroed children.
/// 3. **Stage 3 (`InstanceNode`, tag `6`, 128 B):** validates mapping, non-zero payload, finite
///    non-zero 3x4 transform (`+0x00..+0x30`), non-zero 8-bit `InstanceMask` (`+0x30` bits
///    `[24..32]`), non-sentinel BLAS pointer (`+0x38` != `0`, `0x3FFF_FFFF`, `0xFFFF_FFFF`), and
///    deduplicates up to [`MAX_BLAS_WALKS`] unique BLAS roots.
/// 4. **Stage 4 (BLAS Root -> Internal -> Triangle Leaves tags `0..=3`):** bounded BFS up to
///    [`MAX_BLAS_NODES`], recording inverted AABBs, unmapped/zeroed children, zeroed/degenerate
///    triangles, and valid reachable triangle leaves.
#[must_use]
pub fn walk_tlas_to_triangles(
    roots: &[u64],
    reader: &mut dyn GuestBvhReader,
) -> BvhTraversalValidateSnapshot {
    walk_tlas_to_triangles_inner(roots, reader, None)
}

fn walk_tlas_to_triangles_inner(
    roots: &[u64],
    reader: &mut dyn GuestBvhReader,
    mut dumps: Option<&mut WalkDumps>,
) -> BvhTraversalValidateSnapshot {
    let mut snap = BvhTraversalValidateSnapshot::default();
    let mut seen_roots: HashSet<u64> = HashSet::new();
    let mut seen_blas: HashSet<u64> = HashSet::new();
    let mut total_tlas_nodes_walked: usize = 0;
    let mut total_blas_nodes_walked: usize = 0;

    for &root_va in roots {
        if root_va == 0 || root_va >= MAX_CANONICAL_VA_EXCLUSIVE {
            continue;
        }
        if !seen_roots.insert(root_va) {
            continue;
        }
        if seen_roots.len() > MAX_TRAVERSAL_ROOTS {
            break;
        }

        // Stage 1: TLAS Root
        snap.tlas_roots_inspected = snap.tlas_roots_inspected.saturating_add(1);
        let mut first_128 = [0u8; 128];
        if !reader.read_bytes(root_va, &mut first_128) {
            snap.tlas_root_unmapped = snap.tlas_root_unmapped.saturating_add(1);
            continue;
        }
        if !first_128.iter().any(|&b| b != 0) {
            snap.tlas_root_zeroed = snap.tlas_root_zeroed.saturating_add(1);
            continue;
        }

        let Some(root_kind) = classify_direct_root(&first_128) else {
            snap.tlas_root_header = snap.tlas_root_header.saturating_add(1);
            continue;
        };

        // Stage 2: TLAS Internal bounded BFS
        let mut tlas_visited: HashSet<u64> = HashSet::new();
        let mut tlas_instances_seen: HashSet<u64> = HashSet::new();
        let mut tlas_queue: VecDeque<(u64, BoxNodeKind, [u8; 128], bool)> = VecDeque::new();
        tlas_visited.insert(root_va);
        tlas_queue.push_back((root_va, root_kind, first_128, true));

        while let Some((_node_va, kind, node_bytes, is_root)) = tlas_queue.pop_front() {
            if total_tlas_nodes_walked >= MAX_TLAS_NODES {
                break;
            }
            total_tlas_nodes_walked += 1;
            match kind {
                BoxNodeKind::Box16 => {
                    snap.tlas_box16_nodes = snap.tlas_box16_nodes.saturating_add(1);
                }
                BoxNodeKind::Box32 => {
                    snap.tlas_box32_nodes = snap.tlas_box32_nodes.saturating_add(1);
                }
            }

            let mut root_had_inverted = false;
            for slot in 0..4 {
                let ptr = read_u32_le_at(&node_bytes, slot * 4);
                if ptr == 0 || ptr == u32::MAX {
                    continue;
                }
                let tag = (ptr & 0x7) as usize;
                let gran_idx = u64::from(ptr >> 3);
                snap.tlas_child_tag_counts[tag] = snap.tlas_child_tag_counts[tag].saturating_add(1);

                let bounds = match kind {
                    BoxNodeKind::Box16 => read_box16_bounds(&node_bytes, slot),
                    BoxNodeKind::Box32 => read_box32_bounds(&node_bytes, slot),
                };
                if bounds_are_inverted(bounds) {
                    snap.tlas_box_inverted_aabb = snap.tlas_box_inverted_aabb.saturating_add(1);
                    if is_root {
                        root_had_inverted = true;
                    }
                    continue;
                }

                let Some(child_off) = gran_idx.checked_mul(64) else {
                    snap.tlas_child_unmapped = snap.tlas_child_unmapped.saturating_add(1);
                    continue;
                };
                let Some(child_va) = root_va.checked_add(child_off) else {
                    snap.tlas_child_unmapped = snap.tlas_child_unmapped.saturating_add(1);
                    continue;
                };

                match tag {
                    4 => {
                        if !tlas_visited.insert(child_va)
                            || total_tlas_nodes_walked + tlas_queue.len() >= MAX_TLAS_NODES
                        {
                            continue;
                        }
                        let mut buf = [0u8; 128];
                        if !reader.read_bytes(child_va, &mut buf[..64]) {
                            snap.tlas_child_unmapped = snap.tlas_child_unmapped.saturating_add(1);
                            continue;
                        }
                        if !buf[..64].iter().any(|&b| b != 0) {
                            snap.tlas_child_zeroed = snap.tlas_child_zeroed.saturating_add(1);
                            continue;
                        }
                        tlas_queue.push_back((child_va, BoxNodeKind::Box16, buf, false));
                    }
                    5 => {
                        if !tlas_visited.insert(child_va)
                            || total_tlas_nodes_walked + tlas_queue.len() >= MAX_TLAS_NODES
                        {
                            continue;
                        }
                        let mut buf = [0u8; 128];
                        if !reader.read_bytes(child_va, &mut buf) {
                            snap.tlas_child_unmapped = snap.tlas_child_unmapped.saturating_add(1);
                            continue;
                        }
                        if !buf.iter().any(|&b| b != 0) {
                            snap.tlas_child_zeroed = snap.tlas_child_zeroed.saturating_add(1);
                            continue;
                        }
                        tlas_queue.push_back((child_va, BoxNodeKind::Box32, buf, false));
                    }
                    6 => {
                        // Stage 3: InstanceNode (tag 6, 128 B)
                        if !tlas_instances_seen.insert(child_va)
                            || tlas_instances_seen.len() > MAX_TLAS_NODES
                        {
                            continue;
                        }
                        snap.instance_nodes_inspected =
                            snap.instance_nodes_inspected.saturating_add(1);
                        let mut inst_buf = [0u8; 128];
                        let inst_mapped = reader.read_bytes(child_va, &mut inst_buf);
                        if let Some(dumps) = dumps.as_deref_mut()
                            && dumps.instances.len() < MAX_HEX_DUMP_INSTANCES
                        {
                            dumps.instances.push((inst_buf, inst_mapped));
                        }
                        if !inst_mapped {
                            snap.instance_node_unmapped =
                                snap.instance_node_unmapped.saturating_add(1);
                            continue;
                        }
                        if !inst_buf.iter().any(|&b| b != 0) {
                            snap.instance_node_zeroed = snap.instance_node_zeroed.saturating_add(1);
                            continue;
                        }

                        // +0x00..+0x30: 3x4 row-major f32 transform (12 floats).
                        let mut any_non_finite = false;
                        let mut all_zero_xform = true;
                        for f_idx in 0..12 {
                            let v = read_f32_le_at(&inst_buf, f_idx * 4);
                            if !v.is_finite() {
                                any_non_finite = true;
                            }
                            if v != 0.0 {
                                all_zero_xform = false;
                            }
                        }
                        if any_non_finite || all_zero_xform {
                            snap.instance_xform_invalid =
                                snap.instance_xform_invalid.saturating_add(1);
                            continue;
                        }

                        // +0x30: InstanceID:24 | InstanceMask:8 (`D3D12_RAYTRACING_INSTANCE_DESC`).
                        let id_and_mask = read_u32_le_at(&inst_buf, 0x30);
                        let mask = (id_and_mask >> 24) & 0xFF;
                        if mask == 0 {
                            snap.instance_mask_zero = snap.instance_mask_zero.saturating_add(1);
                            continue;
                        }

                        // +0x38: 64-bit BLAS pointer (canonical 48-bit VA; upper bits may carry flags).
                        let raw_blas_ptr = read_u64_le_at(&inst_buf, 0x38);
                        let blas_va = raw_blas_ptr & 0x0000_FFFF_FFFF_FFFF;
                        let is_sentinel = raw_blas_ptr == 0
                            || raw_blas_ptr == 0x3FFF_FFFF
                            || raw_blas_ptr == 0xFFFF_FFFF
                            || raw_blas_ptr == u64::MAX
                            || blas_va == 0
                            || blas_va == 0x3FFF_FFFF
                            || blas_va == 0xFFFF_FFFF;
                        if is_sentinel {
                            snap.instance_blas_sentinel =
                                snap.instance_blas_sentinel.saturating_add(1);
                            continue;
                        }

                        if seen_blas.contains(&blas_va) || seen_blas.len() >= MAX_BLAS_WALKS {
                            continue;
                        }
                        let mut blas_first_128 = [0u8; 128];
                        if !reader.read_bytes(blas_va, &mut blas_first_128) {
                            snap.instance_blas_unmapped =
                                snap.instance_blas_unmapped.saturating_add(1);
                            continue;
                        }
                        if !blas_first_128.iter().any(|&b| b != 0) {
                            snap.instance_blas_zeroed = snap.instance_blas_zeroed.saturating_add(1);
                            continue;
                        }

                        // Stage 4: BLAS Root -> Internal -> Triangle Leaves
                        seen_blas.insert(blas_va);
                        snap.unique_blas_reached = snap.unique_blas_reached.saturating_add(1);
                        if let Some(dumps) = dumps.as_deref_mut()
                            && dumps.header_blas.len() < MAX_HEX_DUMP_BLAS
                            && classify_direct_root(&blas_first_128).is_none()
                        {
                            dumps.header_blas.push(blas_va);
                        }
                        walk_single_blas(
                            blas_va,
                            blas_first_128,
                            reader,
                            &mut total_blas_nodes_walked,
                            &mut snap,
                        );
                    }
                    _ => {}
                }
            }
            if is_root && root_had_inverted {
                snap.tlas_root_inverted_aabb = snap.tlas_root_inverted_aabb.saturating_add(1);
            }
        }
    }

    snap
}

fn walk_single_blas(
    blas_base: u64,
    first_128: [u8; 128],
    reader: &mut dyn GuestBvhReader,
    total_blas_nodes_walked: &mut usize,
    snap: &mut BvhTraversalValidateSnapshot,
) {
    let Some(root_kind) = classify_direct_root(&first_128) else {
        snap.blas_root_header = snap.blas_root_header.saturating_add(1);
        return;
    };

    let mut visited_boxes: HashSet<u64> = HashSet::new();
    let mut visited_tris: HashSet<u64> = HashSet::new();
    let mut queue: VecDeque<(u64, BoxNodeKind, [u8; 128], bool)> = VecDeque::new();
    visited_boxes.insert(blas_base);
    queue.push_back((blas_base, root_kind, first_128, true));

    while let Some((_node_va, kind, node_bytes, is_root)) = queue.pop_front() {
        if *total_blas_nodes_walked >= MAX_BLAS_NODES {
            break;
        }
        *total_blas_nodes_walked += 1;

        let mut root_had_inverted = false;
        for slot in 0..4 {
            let ptr = read_u32_le_at(&node_bytes, slot * 4);
            if ptr == 0 || ptr == u32::MAX {
                continue;
            }
            let tag = ptr & 0x7;
            let gran_idx = u64::from(ptr >> 3);

            let bounds = match kind {
                BoxNodeKind::Box16 => read_box16_bounds(&node_bytes, slot),
                BoxNodeKind::Box32 => read_box32_bounds(&node_bytes, slot),
            };
            if bounds_are_inverted(bounds) {
                snap.blas_box_inverted_aabb = snap.blas_box_inverted_aabb.saturating_add(1);
                if is_root {
                    root_had_inverted = true;
                }
                continue;
            }

            let Some(child_off) = gran_idx.checked_mul(64) else {
                snap.blas_child_unmapped = snap.blas_child_unmapped.saturating_add(1);
                continue;
            };
            let Some(child_va) = blas_base.checked_add(child_off) else {
                snap.blas_child_unmapped = snap.blas_child_unmapped.saturating_add(1);
                continue;
            };

            match tag {
                0..=3 => {
                    // Triangle leaf (64 B): vertices at +0, +12, +24 (`BvhSpec::rdna2_public_spec`).
                    if !visited_tris.insert(child_va) || visited_tris.len() > MAX_BLAS_NODES {
                        continue;
                    }
                    let mut tri_buf = [0u8; 64];
                    if !reader.read_bytes(child_va, &mut tri_buf) {
                        snap.blas_child_unmapped = snap.blas_child_unmapped.saturating_add(1);
                        continue;
                    }
                    if !tri_buf.iter().any(|&b| b != 0) {
                        snap.blas_tri_zeroed = snap.blas_tri_zeroed.saturating_add(1);
                        continue;
                    }
                    let v0 = [
                        read_f32_le_at(&tri_buf, 0),
                        read_f32_le_at(&tri_buf, 4),
                        read_f32_le_at(&tri_buf, 8),
                    ];
                    let v1 = [
                        read_f32_le_at(&tri_buf, 12),
                        read_f32_le_at(&tri_buf, 16),
                        read_f32_le_at(&tri_buf, 20),
                    ];
                    let v2 = [
                        read_f32_le_at(&tri_buf, 24),
                        read_f32_le_at(&tri_buf, 28),
                        read_f32_le_at(&tri_buf, 32),
                    ];
                    let all_finite = v0.iter().chain(&v1).chain(&v2).all(|v| v.is_finite());
                    if !all_finite {
                        snap.blas_tri_degenerate = snap.blas_tri_degenerate.saturating_add(1);
                        continue;
                    }
                    let e1 = [
                        f64::from(v1[0]) - f64::from(v0[0]),
                        f64::from(v1[1]) - f64::from(v0[1]),
                        f64::from(v1[2]) - f64::from(v0[2]),
                    ];
                    let e2 = [
                        f64::from(v2[0]) - f64::from(v0[0]),
                        f64::from(v2[1]) - f64::from(v0[1]),
                        f64::from(v2[2]) - f64::from(v0[2]),
                    ];
                    let cx = e1[1] * e2[2] - e1[2] * e2[1];
                    let cy = e1[2] * e2[0] - e1[0] * e2[2];
                    let cz = e1[0] * e2[1] - e1[1] * e2[0];
                    let area_sq = cx * cx + cy * cy + cz * cz;
                    if !(area_sq > 0.0 && area_sq.is_finite()) {
                        snap.blas_tri_degenerate = snap.blas_tri_degenerate.saturating_add(1);
                        continue;
                    }
                    snap.blas_reachable_tri_nodes = snap.blas_reachable_tri_nodes.saturating_add(1);
                }
                4 => {
                    if !visited_boxes.insert(child_va)
                        || *total_blas_nodes_walked + queue.len() >= MAX_BLAS_NODES
                    {
                        continue;
                    }
                    let mut buf = [0u8; 128];
                    if !reader.read_bytes(child_va, &mut buf[..64]) {
                        snap.blas_child_unmapped = snap.blas_child_unmapped.saturating_add(1);
                        continue;
                    }
                    if !buf[..64].iter().any(|&b| b != 0) {
                        snap.blas_child_zeroed = snap.blas_child_zeroed.saturating_add(1);
                        continue;
                    }
                    queue.push_back((child_va, BoxNodeKind::Box16, buf, false));
                }
                5 => {
                    if !visited_boxes.insert(child_va)
                        || *total_blas_nodes_walked + queue.len() >= MAX_BLAS_NODES
                    {
                        continue;
                    }
                    let mut buf = [0u8; 128];
                    if !reader.read_bytes(child_va, &mut buf) {
                        snap.blas_child_unmapped = snap.blas_child_unmapped.saturating_add(1);
                        continue;
                    }
                    if !buf.iter().any(|&b| b != 0) {
                        snap.blas_child_zeroed = snap.blas_child_zeroed.saturating_add(1);
                        continue;
                    }
                    queue.push_back((child_va, BoxNodeKind::Box32, buf, false));
                }
                _ => {}
            }
        }
        if is_root && root_had_inverted {
            snap.blas_root_inverted_aabb = snap.blas_root_inverted_aabb.saturating_add(1);
        }
    }
}

/// Bounded post-submit [`GuestBvhReader`] reading shadow-backed slabs via cached `64 KiB` staging
/// readbacks (strictly capped at [`MAX_VALIDATE_READBACK_BYTES`] per submit) and unshadowed guest
/// memory via safe readable pinning (`pin_readable`).
struct SubmitBvhGuestReader<'a> {
    host: &'a dyn HostGpu,
    buffer_addrs: &'a crate::cmdlist::BufferAddressRegistry,
    shadow_arena: Option<&'a crate::cmdlist::ShadowArenaOwner>,
    device_timeline: Option<&'a crate::resource::DeviceTimeline>,
    va_query: Option<&'a crate::exports::VirtualAllocationQueryCallback>,
    memory_pinner: Option<&'a dyn crate::exports::GuestMemoryPinner>,
    remaining_readback_budget: u64,
    readback_failed: bool,
    /// Cached `64 KiB` shadow-chunk readback pages keyed by `(chunk_buffer_id, page_offset)`.
    shadow_page_cache: HashMap<(BufferId, u64), Option<Vec<u8>>>,
}

impl<'a> SubmitBvhGuestReader<'a> {
    fn new(
        host: &'a dyn HostGpu,
        buffer_addrs: &'a crate::cmdlist::BufferAddressRegistry,
        shadow_arena: Option<&'a crate::cmdlist::ShadowArenaOwner>,
        device_timeline: Option<&'a crate::resource::DeviceTimeline>,
        va_query: Option<&'a crate::exports::VirtualAllocationQueryCallback>,
        memory_pinner: Option<&'a dyn crate::exports::GuestMemoryPinner>,
    ) -> Self {
        Self {
            host,
            buffer_addrs,
            shadow_arena,
            device_timeline,
            va_query,
            memory_pinner,
            remaining_readback_budget: MAX_VALIDATE_READBACK_BYTES,
            readback_failed: false,
            shadow_page_cache: HashMap::new(),
        }
    }

    fn read_shadow_chunk_page(
        &mut self,
        slab_id: BufferId,
        chunk_buf: BufferId,
        page_off: u64,
        page_len: u64,
    ) -> Option<&[u8]> {
        let key = (chunk_buf, page_off);
        if !self.shadow_page_cache.contains_key(&key) {
            if page_len == 0 || page_len > self.remaining_readback_budget {
                self.shadow_page_cache.insert(key, None);
                return None;
            }
            let effective_timeline = self.device_timeline.or_else(|| {
                self.shadow_arena
                    .and_then(|sa| sa.device_timeline().map(std::sync::Arc::as_ref))
            });
            let _epoch_pin = ReadbackEpochPinGuard::pin(effective_timeline);
            let still_live = self.shadow_arena.is_some_and(|sa| {
                sa.get(slab_id)
                    .is_some_and(|entry| entry.chunks.iter().any(|c| c.buffer_id == chunk_buf))
            });
            let fetched = if still_live {
                self.remaining_readback_budget =
                    self.remaining_readback_budget.saturating_sub(page_len);
                read_single_buffer_range_raw(self.host, chunk_buf, page_off, page_len)
            } else {
                None
            };
            if still_live && fetched.is_none() {
                self.readback_failed = true;
                self.remaining_readback_budget = 0;
            }
            self.shadow_page_cache.insert(key, fetched);
        }
        self.shadow_page_cache.get(&key).and_then(Option::as_deref)
    }

    fn read_guest_ram(&self, guest_va: u64, dst: &mut [u8]) -> bool {
        if dst.is_empty() {
            return true;
        }
        // Guest-owned memory: require explicit readable pin (fail closed if absent).
        let Some(pinner) = self.memory_pinner else {
            return false;
        };
        let len = dst.len() as u64;
        if let Some(query) = self.va_query
            && !crate::resource::is_committed_readable_guest_range(query, guest_va, len)
        {
            return false;
        }
        let Ok(addr_usize) = usize::try_from(guest_va) else {
            return false;
        };
        let Some(_pin) = pinner.pin_readable(addr_usize, dst.len()) else {
            return false;
        };
        if let Some(query) = self.va_query
            && !crate::resource::is_committed_readable_guest_range(query, guest_va, len)
        {
            return false;
        }
        // SAFETY: `pin_readable(addr_usize, dst.len())` succeeded (and `va_query`, when present,
        // re-verified commit/readability under the live pin guard), guaranteeing
        // `[addr_usize, addr_usize + dst.len())` is mapped and readable for the duration of the
        // copy.
        unsafe {
            std::ptr::copy_nonoverlapping(addr_usize as *const u8, dst.as_mut_ptr(), dst.len());
        }
        true
    }

    fn read_shadow_subspan(
        &mut self,
        slab_id: BufferId,
        entry: &crate::cmdlist::ShadowArenaEntry,
        slab_start: u64,
        dst: &mut [u8],
    ) -> bool {
        let mut written = 0usize;
        while written < dst.len() {
            let Some(cur_slab_off) = slab_start.checked_add(written as u64) else {
                return false;
            };
            let Some(chunk) = entry.chunks.iter().find(|c| {
                cur_slab_off >= c.offset
                    && c.offset
                        .checked_add(c.size)
                        .is_some_and(|end| cur_slab_off < end)
            }) else {
                return false;
            };
            let off_in_chunk = cur_slab_off - chunk.offset;
            let chunk_rem = chunk.size.saturating_sub(off_in_chunk);
            let page_off = off_in_chunk & !(VALIDATE_READBACK_PAGE_BYTES - 1);
            let page_len = VALIDATE_READBACK_PAGE_BYTES.min(chunk.size.saturating_sub(page_off));
            let in_page = (off_in_chunk - page_off) as usize;
            let take = (dst.len() - written)
                .min(usize::try_from(chunk_rem).unwrap_or(usize::MAX))
                .min((page_len as usize).saturating_sub(in_page));
            if take == 0 {
                return false;
            }
            let Some(page) =
                self.read_shadow_chunk_page(slab_id, chunk.buffer_id, page_off, page_len)
            else {
                return false;
            };
            if in_page + take > page.len() {
                return false;
            }
            dst[written..written + take].copy_from_slice(&page[in_page..in_page + take]);
            written += take;
        }
        true
    }

    fn try_read_from_shadow_partitioned(&mut self, guest_va: u64, dst: &mut [u8]) -> Option<bool> {
        let sa = self.shadow_arena.filter(|sa| sa.has_any())?;
        let len = dst.len() as u64;
        let (slab_id, slab_off, _rem) = self.buffer_addrs.resolve_covering(guest_va, len)?;
        let entry = sa.get(slab_id)?;
        let Some(slab_end) = slab_off.checked_add(len) else {
            return Some(false);
        };
        if slab_off >= entry.total_bytes {
            return None;
        }
        let clamp_end = slab_end.min(entry.total_bytes);
        let mut spans = entry.partition_range(slab_off, clamp_end);
        if clamp_end < slab_end {
            spans.push((clamp_end, slab_end, crate::cmdlist::RangeOwner::Guest));
        }
        if spans.is_empty() {
            return None;
        }
        for (sub_start, sub_end, owner) in spans {
            let rel_start = (sub_start - slab_off) as usize;
            let rel_end = (sub_end - slab_off) as usize;
            let sub_dst = &mut dst[rel_start..rel_end];
            match owner {
                crate::cmdlist::RangeOwner::Shadow => {
                    if !self.read_shadow_subspan(slab_id, &entry, sub_start, sub_dst) {
                        return Some(false);
                    }
                }
                crate::cmdlist::RangeOwner::Guest => {
                    let Some(sub_guest_va) = guest_va.checked_add(rel_start as u64) else {
                        return Some(false);
                    };
                    if !self.read_guest_ram(sub_guest_va, sub_dst) {
                        return Some(false);
                    }
                }
            }
        }
        Some(true)
    }
}

impl GuestBvhReader for SubmitBvhGuestReader<'_> {
    fn begin_dump_phase(&mut self) {
        // A reader whose readback failed stays out of budget rather than waiting again.
        if !self.readback_failed {
            self.remaining_readback_budget = MAX_VALIDATE_READBACK_BYTES;
            self.shadow_page_cache.retain(|_, page| page.is_some());
        }
    }

    fn read_bytes(&mut self, guest_va: u64, dst: &mut [u8]) -> bool {
        if dst.is_empty() {
            return true;
        }
        if guest_va == 0 || guest_va >= MAX_CANONICAL_VA_EXCLUSIVE {
            return false;
        }
        if let Some(res) = self.try_read_from_shadow_partitioned(guest_va, dst) {
            return res;
        }
        self.read_guest_ram(guest_va, dst)
    }
}

fn read_single_buffer_range_raw(
    host: &dyn HostGpu,
    src_buf: BufferId,
    src_offset: u64,
    len: u64,
) -> Option<Vec<u8>> {
    if len == 0 {
        return Some(Vec::new());
    }
    let staging_desc = BufferDesc::new(
        len,
        BufferUsage {
            copy_dest: true,
            ..BufferUsage::NONE
        },
    )
    .in_memory(MemoryClass::Readback);
    let staging = host.create_buffer(&staging_desc).ok()?;
    let cmd = match host.create_command_list(CommandListKind::Copy) {
        Ok(c) => c,
        Err(_) => {
            host.destroy_buffer(staging);
            return None;
        }
    };
    let fence = match host.create_fence(0) {
        Ok(f) => f,
        Err(_) => {
            host.destroy_command_list(cmd);
            host.destroy_buffer(staging);
            return None;
        }
    };
    let copy = BufferCopy {
        src: BufferRange::new(src_buf, src_offset, len),
        dst_buffer: staging,
        dst_offset: 0,
    };
    let mut out = None;
    if host.begin_command_list(cmd).is_ok()
        && host.copy_buffer(cmd, &copy).is_ok()
        && host.end_command_list(cmd).is_ok()
    {
        let cmds = [cmd];
        let submit = SubmitDesc::new(&cmds).signalling(fence, 1);
        if host.submit(&submit).is_ok() {
            if host
                .wait_fence(fence, 1, Some(DIAG_READBACK_TIMEOUT_NS))
                .is_err()
            {
                // The copy may still be in flight: keep its handles.
                return None;
            }
            if let Ok(mut mapped) = host.map_buffer(staging, 0, len) {
                let mut bytes = vec![0u8; len as usize];
                if mapped.read(0, &mut bytes).is_ok() {
                    out = Some(bytes);
                }
                host.unmap_buffer(mapped);
            }
        }
    }
    host.destroy_fence(fence);
    host.destroy_command_list(cmd);
    host.destroy_buffer(staging);
    out
}

/// Bounded diagnostic snapshot comparing harvested `is_rtas` TLAS root guest VAs against
/// mutating shadow subranges recorded for builder dispatches (`NYXIA_RT_DIAG_VALIDATE=1`, `#1084`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TlasBuilderOverlapSnapshot {
    /// Harvested TLAS root guest VAs falling inside a mutated builder UAV shadow range.
    pub tlas_roots_overlapping_builder_uavs: u64,
    /// Harvested TLAS root guest VAs falling outside all mutated builder UAV shadow ranges.
    pub tlas_roots_outside_builder_uavs: u64,
}

static TLAS_ROOTS_OVERLAPPING_BUILDER_UAVS: AtomicU64 = AtomicU64::new(0);
static TLAS_ROOTS_OUTSIDE_BUILDER_UAVS: AtomicU64 = AtomicU64::new(0);
static TLAS_OVERLAP_TRACE_COUNT: AtomicU64 = AtomicU64::new(0);
static RECENT_BUILDER_RANGES_DROPPED: AtomicU64 = AtomicU64::new(0);
static TLAS_ROOT_HEX_DUMP_EMITTED: AtomicBool = AtomicBool::new(false);
static TLAS_INSTANCE_HEX_DUMP_EMITTED: AtomicBool = AtomicBool::new(false);
const MAX_TLAS_OVERLAP_TRACE_LINES: u64 = 16;
const MAX_RECENT_BUILDER_RANGES: usize = 4096;
const MAX_RECORDED_TRAVERSAL_ROOT_ORIGINS: usize = 4096;
const MAX_HEX_DUMP_ROOTS: usize = 3;
const MAX_HEX_DUMP_INSTANCES: usize = 3;
const MAX_HEX_DUMP_BLAS: usize = 2;

/// Set when a frame capture starts, taken by the next traversal submit.
static CAPTURE_ROOT_DUMP_ARMED: AtomicBool = AtomicBool::new(false);
/// Digest of the first compute PSO that bound each traversal root.
static TRAVERSAL_ROOT_PSOS: OnceLock<Mutex<HashMap<u64, [u8; 32]>>> = OnceLock::new();

/// Ask the next traversal submit to dump the roots again (`phase=capture`).
pub(crate) fn arm_capture_root_dump() {
    CAPTURE_ROOT_DUMP_ARMED.store(true, Ordering::Release);
}

/// Withdraw [`arm_capture_root_dump`]; `true` when no submit had taken it.
pub(crate) fn take_capture_root_dump_request() -> bool {
    CAPTURE_ROOT_DUMP_ARMED.swap(false, Ordering::AcqRel)
}

/// Remember which shader bound a traversal root. Callers must invoke this strictly when
/// `NYXIA_RT_DIAG_VALIDATE=1`.
pub(crate) fn record_traversal_root_pso(va: u64, digest: [u8; 32]) {
    let mut map = TRAVERSAL_ROOT_PSOS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if map.len() < MAX_RECORDED_TRAVERSAL_ROOT_ORIGINS {
        map.entry(va).or_insert(digest);
    }
}

fn traversal_root_pso_hash(va: u64) -> String {
    TRAVERSAL_ROOT_PSOS
        .get()
        .and_then(|m| {
            m.lock()
                .unwrap_or_else(|p| p.into_inner())
                .get(&va)
                .copied()
        })
        .map_or_else(
            || "unknown".to_string(),
            super::config::format_pso_hash_prefix,
        )
}

/// Harvest source for a candidate TLAS root guest VA (`#1118`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraversalRootOrigin {
    /// Bound compute root SRV (`RootParamMeta::Srv`).
    RootSrv,
    /// Table-bound RTAS descriptor view (`Descriptor::Buffer` with `size == 0` or `is_rtas`).
    TableRtas,
    /// Bindless RTAS descriptor view from the bound CBV/SRV/UAV heap's `buffer_view_meta`.
    BindlessRtas,
}

impl TraversalRootOrigin {
    /// Stable static label emitted in `[nyxia-rt-validate] tlas_root_dump` lines.
    #[inline]
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RootSrv => "root_srv",
            Self::TableRtas => "table_rtas",
            Self::BindlessRtas => "bindless_rtas",
        }
    }
}

static TRAVERSAL_ROOT_ORIGINS: OnceLock<Mutex<HashMap<u64, TraversalRootOrigin>>> = OnceLock::new();

fn traversal_root_origins() -> &'static Mutex<HashMap<u64, TraversalRootOrigin>> {
    TRAVERSAL_ROOT_ORIGINS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Record the first observed harvest origin for a candidate TLAS root guest VA (`#1118`).
/// Callers must invoke this strictly when `NYXIA_RT_DIAG_VALIDATE=1`.
pub(crate) fn record_traversal_root_origin(va: u64, origin: TraversalRootOrigin) {
    if va == 0 || va >= MAX_CANONICAL_VA_EXCLUSIVE {
        return;
    }
    let mut map = traversal_root_origins()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    if !map.contains_key(&va) && map.len() < MAX_RECORDED_TRAVERSAL_ROOT_ORIGINS {
        map.insert(va, origin);
    }
}

/// Every candidate TLAS root recorded so far (`NYXIA_RT_DIAG_VALIDATE=1`), with its origin.
pub(super) fn known_traversal_roots() -> Vec<(u64, TraversalRootOrigin)> {
    TRAVERSAL_ROOT_ORIGINS.get().map_or_else(Vec::new, |m| {
        m.lock()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
            .map(|(&va, &origin)| (va, origin))
            .collect()
    })
}

/// Look up the recorded harvest origin for a candidate TLAS root guest VA (`#1118`).
#[must_use]
pub(crate) fn lookup_traversal_root_origin(va: u64) -> Option<TraversalRootOrigin> {
    TRAVERSAL_ROOT_ORIGINS.get().and_then(|m| {
        m.lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(&va)
            .copied()
    })
}

/// Format 128 bytes as 32 lowercase 8-digit little-endian hex words (`0x00000000, ...`).
#[must_use]
fn format_words32_hex(bytes: &[u8; 128]) -> String {
    let mut out = String::with_capacity(32 * 12);
    for i in 0..32 {
        if i > 0 {
            out.push_str(", ");
        }
        let word = read_u32_le_at(bytes, i * 4);
        use std::fmt::Write as _;
        let _ = write!(&mut out, "0x{word:08x}");
    }
    out
}

/// Where and when a root dump was taken.
struct DumpContext {
    /// `first` for the one-shot dump, `capture` for the one a frame capture asks for.
    phase: &'static str,
    traversal_dispatches: u64,
    /// Whether this batch also wrote shadow ranges from mutating (builder) dispatches.
    same_batch_builder_writes: bool,
}

/// Format one clean-room `[nyxia-rt-validate] <level>_root_dump` line (`#1118`).
/// Emits only alignment and low-12-bit offset — never raw guest VAs or raw host pointers.
#[must_use]
#[allow(clippy::too_many_arguments)]
fn format_root_dump_line(
    context: &DumpContext,
    level: &str,
    idx: usize,
    origin: Option<TraversalRootOrigin>,
    root_va: u64,
    overlap: bool,
    mapped: bool,
    shadow: bool,
    bytes: &[u8; 128],
) -> String {
    let origin_str = origin.map_or("unknown", TraversalRootOrigin::as_str);
    let pso_hash = traversal_root_pso_hash(root_va);
    let class = if !mapped {
        "unreadable"
    } else if bytes.iter().all(|&b| b == 0) {
        "zeroed"
    } else {
        classify_direct_root(bytes).map_or("header", BoxNodeKind::as_str)
    };
    let va_aligned64 = root_va.is_multiple_of(64);
    let va_low12 = root_va & 0xFFF;
    let words = format_words32_hex(bytes);
    let DumpContext {
        phase,
        traversal_dispatches,
        same_batch_builder_writes,
    } = context;
    format!(
        "[nyxia-rt-validate] {level}_root_dump phase={phase} traversal_dispatches={traversal_dispatches} same_batch_builder_writes={same_batch_builder_writes} idx={idx} origin={origin_str} pso_hash={pso_hash} class={class} va_aligned64={va_aligned64} va_low12=0x{va_low12:03x} overlap={overlap} mapped={mapped} shadow={shadow} words32=[{words}]"
    )
}

/// One level below a candidate box node, child pointers taken relative to `base`: per slot
/// `empty`, `zero_word`, or `<tag>:<inverted|unreadable|zeroed|nonzero>`. Also returns the first
/// readable tag-6 child.
fn probe_candidate_children(
    base: u64,
    kind: BoxNodeKind,
    node: &[u8; 128],
    reader: &mut dyn GuestBvhReader,
) -> (String, Option<[u8; 128]>) {
    let mut instance = None;
    let slots: Vec<String> = (0..4)
        .map(|slot| {
            let ptr = read_u32_le_at(node, slot * 4);
            if ptr == u32::MAX {
                return "empty".to_string();
            }
            if ptr == 0 {
                return "zero_word".to_string();
            }
            let tag = ptr & 0x7;
            let bounds = match kind {
                BoxNodeKind::Box16 => read_box16_bounds(node, slot),
                BoxNodeKind::Box32 => read_box32_bounds(node, slot),
            };
            if bounds_are_inverted(bounds) {
                return format!("{tag}:inverted");
            }
            let len = if tag == 5 || tag == 6 { 128 } else { 64 };
            let mut buf = [0u8; 128];
            let state = if !base
                .checked_add(u64::from(ptr >> 3) * 64)
                .is_some_and(|va| reader.read_bytes(va, &mut buf[..len]))
            {
                "unreadable"
            } else if buf.iter().all(|&b| b == 0) {
                "zeroed"
            } else {
                if tag == 6 && instance.is_none() {
                    instance = Some(buf);
                }
                "nonzero"
            };
            format!("{tag}:{state}")
        })
        .collect();
    (slots.join(","), instance)
}

/// One `root_candidate` line per offset [`root_candidates`] derives from `header`, plus the first
/// instance node found below any of them. Nothing here enters the statistics.
#[allow(clippy::too_many_arguments)]
fn collect_candidate_lines(
    context: &DumpContext,
    level: &str,
    idx: usize,
    base: u64,
    header: &[u8; 128],
    buffer_addrs: &crate::cmdlist::BufferAddressRegistry,
    shadow_arena: Option<&crate::cmdlist::ShadowArenaOwner>,
    reader: &mut dyn GuestBvhReader,
    lines: &mut Vec<String>,
) {
    let phase = context.phase;
    let mut instance_dumped = false;
    for (source, off) in root_candidates(header) {
        let mut bytes = [0u8; 128];
        let va = base.checked_add(off);
        let mapped = va.is_some_and(|va| reader.read_bytes(va, &mut bytes));
        let shadow = va.is_some_and(|va| is_va_range_shadowed(buffer_addrs, shadow_arena, va, 128));
        let kind = if mapped && bytes.iter().any(|&b| b != 0) {
            classify_root_box_candidate(&bytes, off / 64)
        } else {
            None
        };
        let class = match kind {
            Some(kind) => kind.as_str(),
            None if !mapped => "unreadable",
            None if bytes.iter().all(|&b| b == 0) => "zeroed",
            None => "other",
        };
        let (children, instance) = match kind {
            Some(kind) => probe_candidate_children(base, kind, &bytes, reader),
            None => (String::new(), None),
        };
        let words = format_words32_hex(&bytes);
        lines.push(format!(
            "[nyxia-rt-validate] root_candidate label=candidate phase={phase} level={level} idx={idx} source={source} rel_off=0x{off:x} class={class} mapped={mapped} shadow={shadow} children=[{children}] words32=[{words}]"
        ));
        if let Some(instance) = instance
            && !instance_dumped
        {
            instance_dumped = true;
            let words = format_words32_hex(&instance);
            lines.push(format!(
                "[nyxia-rt-validate] root_candidate_instance label=candidate phase={phase} level={level} idx={idx} source={source} words32=[{words}]"
            ));
        }
    }
}

/// Format one clean-room `[nyxia-rt-validate] tlas_instance_dump` line (`#1118`).
#[must_use]
fn format_tlas_instance_dump_line(
    phase: &str,
    idx: usize,
    mapped: bool,
    bytes: &[u8; 128],
) -> String {
    let words = format_words32_hex(bytes);
    format!(
        "[nyxia-rt-validate] tlas_instance_dump phase={phase} idx={idx} tag=6 mapped={mapped} words32=[{words}]"
    )
}

/// Return `true` when `[guest_va, guest_va + len)` overlaps a live `RangeOwner::Shadow` interval
/// on `shadow_arena`.
fn is_va_range_shadowed(
    buffer_addrs: &crate::cmdlist::BufferAddressRegistry,
    shadow_arena: Option<&crate::cmdlist::ShadowArenaOwner>,
    guest_va: u64,
    len: u64,
) -> bool {
    let Some(sa) = shadow_arena.filter(|sa| sa.has_any()) else {
        return false;
    };
    let Some((slab_id, slab_off, _rem)) = buffer_addrs.resolve_covering(guest_va, 1) else {
        return false;
    };
    let Some(entry) = sa.get(slab_id) else {
        return false;
    };
    let slab_end = slab_off.saturating_add(len).min(entry.total_bytes);
    if slab_end <= slab_off {
        return false;
    }
    !entry
        .overlapping_shadow_ranges(slab_off, slab_end)
        .is_empty()
}

#[derive(Clone)]
struct RecentBuilderRange {
    /// Owning device's `BufferAddressRegistry` so entries are automatically pruned when the
    /// device drops (and never alias across devices) without touching `device/` (`#1091`).
    owner: std::sync::Weak<crate::cmdlist::BufferAddressRegistry>,
    base_va: u64,
    end_va: u64,
}

static RECENT_BUILDER_RANGES: OnceLock<Mutex<std::collections::VecDeque<RecentBuilderRange>>> =
    OnceLock::new();

fn recent_builder_ranges() -> &'static Mutex<std::collections::VecDeque<RecentBuilderRange>> {
    RECENT_BUILDER_RANGES.get_or_init(|| Mutex::new(std::collections::VecDeque::new()))
}

fn insert_recent_builder_va_ranges(
    buffer_addrs: &std::sync::Arc<crate::cmdlist::BufferAddressRegistry>,
    new_ranges: Vec<(u64, u64)>,
) {
    if new_ranges.is_empty() {
        return;
    }
    let owner_weak = std::sync::Arc::downgrade(buffer_addrs);
    let mut ring = recent_builder_ranges()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    ring.retain(|r| r.owner.strong_count() > 0);
    for (mut new_start, mut new_end) in new_ranges {
        if new_end <= new_start {
            continue;
        }
        // Coalesce overlapping or directly adjacent ranges belonging to the same device so large
        // compute submissions do not consume ring slots redundantly (`#1118`).
        let mut i = 0;
        while i < ring.len() {
            if std::sync::Weak::ptr_eq(&ring[i].owner, &owner_weak)
                && ring[i].end_va >= new_start
                && new_end >= ring[i].base_va
            {
                new_start = new_start.min(ring[i].base_va);
                new_end = new_end.max(ring[i].end_va);
                ring.remove(i);
                continue;
            }
            i += 1;
        }
        if ring.len() >= MAX_RECENT_BUILDER_RANGES {
            ring.pop_front();
            RECENT_BUILDER_RANGES_DROPPED.fetch_add(1, Ordering::AcqRel);
        }
        ring.push_back(RecentBuilderRange {
            owner: owner_weak.clone(),
            base_va: new_start,
            end_va: new_end,
        });
    }
}

/// Record builder mutating shadow subranges into the bounded cross-submit `(base_va, end_va)`
/// ring so subsequent submissions tracing TLAS roots still see recent builder UAV ranges (`#1091`).
pub(crate) fn record_recent_builder_subranges(
    buffer_addrs: &std::sync::Arc<crate::cmdlist::BufferAddressRegistry>,
    builder_subranges: &[MutatingShadowSubrange],
) {
    if builder_subranges.is_empty() {
        return;
    }
    let mut new_ranges: Vec<(u64, u64)> = Vec::new();
    for sub in builder_subranges {
        let span = sub.allocation_len.max(sub.len);
        if span == 0 {
            continue;
        }
        let Some(raw) = buffer_addrs.lookup_backing_by_id(sub.slab_id) else {
            continue;
        };
        let base_va = raw.base.saturating_add(sub.slab_offset);
        let end_va = base_va.saturating_add(span);
        if end_va > base_va && !new_ranges.contains(&(base_va, end_va)) {
            new_ranges.push((base_va, end_va));
        }
    }
    insert_recent_builder_va_ranges(buffer_addrs, new_ranges);
}

/// Record coalesced `rt_va_builder` UAV subranges into the cross-submit `(base_va, end_va)` ring
/// (`#1118`).
pub(crate) fn record_recent_builder_subranges_from_rt_builder(
    buffer_addrs: &std::sync::Arc<crate::cmdlist::BufferAddressRegistry>,
    rt_builder_subranges: &[RtBuilderSubrange],
) {
    if rt_builder_subranges.is_empty() {
        return;
    }
    let mut new_ranges: Vec<(u64, u64)> = Vec::new();
    for sub in rt_builder_subranges {
        if sub.len == 0 {
            continue;
        }
        let Some(raw) = buffer_addrs.lookup_backing_by_id(sub.slab_id) else {
            continue;
        };
        let base_va = raw.base.saturating_add(sub.slab_offset);
        let end_va = base_va.saturating_add(sub.len);
        if end_va > base_va && !new_ranges.contains(&(base_va, end_va)) {
            new_ranges.push((base_va, end_va));
        }
    }
    insert_recent_builder_va_ranges(buffer_addrs, new_ranges);
}

/// Return a snapshot of the process-global TLAS-root vs builder-UAV overlap counters (`#1084`).
#[must_use]
pub fn snapshot_tlas_builder_overlap() -> TlasBuilderOverlapSnapshot {
    TlasBuilderOverlapSnapshot {
        tlas_roots_overlapping_builder_uavs: TLAS_ROOTS_OVERLAPPING_BUILDER_UAVS
            .load(Ordering::Acquire),
        tlas_roots_outside_builder_uavs: TLAS_ROOTS_OUTSIDE_BUILDER_UAVS.load(Ordering::Acquire),
    }
}

#[cfg(test)]
pub(crate) fn count_effective_builder_subranges_for_test(
    owner: &std::sync::Arc<crate::cmdlist::BufferAddressRegistry>,
    builder_subranges: &[MutatingShadowSubrange],
) -> usize {
    let owner_weak = std::sync::Arc::downgrade(owner);
    let mut ring = recent_builder_ranges()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    ring.retain(|r| r.owner.strong_count() > 0);
    let mut count = builder_subranges.len();
    for r in ring
        .iter()
        .filter(|r| std::sync::Weak::ptr_eq(&r.owner, &owner_weak))
    {
        let already_in_same_submit = builder_subranges.iter().any(|sub| {
            let span = sub.allocation_len.max(sub.len);
            owner.lookup_backing_by_id(sub.slab_id).is_some_and(|raw| {
                raw.base.saturating_add(sub.slab_offset) == r.base_va
                    && raw
                        .base
                        .saturating_add(sub.slab_offset)
                        .saturating_add(span)
                        == r.end_va
            })
        });
        if !already_in_same_submit {
            count = count.saturating_add(1);
        }
    }
    count
}

fn root_overlaps_builder_ranges(
    buffer_addrs: &crate::cmdlist::BufferAddressRegistry,
    builder_subranges: &[MutatingShadowSubrange],
    rt_builder_subranges: &[RtBuilderSubrange],
    recent_for_owner: &[(u64, u64)],
    root_va: u64,
) -> bool {
    let resolved = buffer_addrs.resolve_covering(root_va, 1);
    let overlaps_same_submit = resolved.is_some_and(|(slab_id, slab_off, _)| {
        builder_subranges.iter().any(|sub| {
            if sub.slab_id != slab_id {
                return false;
            }
            let span = sub.allocation_len.max(sub.len);
            slab_off >= sub.slab_offset && slab_off < sub.slab_offset.saturating_add(span)
        }) || rt_builder_subranges.iter().any(|sub| {
            sub.slab_id == slab_id
                && slab_off >= sub.slab_offset
                && slab_off < sub.slab_offset.saturating_add(sub.len)
        })
    });
    let overlaps_recent = recent_for_owner
        .iter()
        .any(|&(base_va, end_va)| root_va >= base_va && root_va < end_va);
    overlaps_same_submit || overlaps_recent
}

fn recent_builder_va_ranges_for_owner(
    owner: Option<&std::sync::Arc<crate::cmdlist::BufferAddressRegistry>>,
) -> Vec<(u64, u64)> {
    let Some(owner_arc) = owner else {
        return Vec::new();
    };
    let owner_weak = std::sync::Arc::downgrade(owner_arc);
    let mut ring = recent_builder_ranges()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    ring.retain(|r| r.owner.strong_count() > 0);
    ring.iter()
        .filter(|r| std::sync::Weak::ptr_eq(&r.owner, &owner_weak))
        .map(|r| (r.base_va, r.end_va))
        .collect()
}

/// Compare harvested candidate TLAS root guest VAs against the batch's recorded mutating shadow
/// subranges, dedicated `rt_va_builder` UAV subranges, and recent cross-submit builder ranges
/// (`#1084`, `#1091`, `#1118`).
pub(crate) fn record_tlas_builder_overlap_with_rt_builders(
    buffer_addrs: &std::sync::Arc<crate::cmdlist::BufferAddressRegistry>,
    builder_subranges: &[MutatingShadowSubrange],
    rt_builder_subranges: &[RtBuilderSubrange],
    rt_builder_dropped: u64,
    roots: &[u64],
) -> TlasBuilderOverlapSnapshot {
    record_tlas_builder_overlap_inner(
        Some(buffer_addrs),
        buffer_addrs,
        builder_subranges,
        rt_builder_subranges,
        rt_builder_dropped,
        roots,
    )
}

/// Compare harvested candidate TLAS root guest VAs against both the batch's recorded mutating
/// shadow subranges and recent cross-submit builder ranges for `buffer_addrs` (`#1084`, `#1091`).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn record_tlas_builder_overlap_for_device(
    buffer_addrs: &std::sync::Arc<crate::cmdlist::BufferAddressRegistry>,
    builder_subranges: &[MutatingShadowSubrange],
    roots: &[u64],
) -> TlasBuilderOverlapSnapshot {
    record_tlas_builder_overlap_inner(
        Some(buffer_addrs),
        buffer_addrs,
        builder_subranges,
        &[],
        0,
        roots,
    )
}

/// Compare harvested candidate TLAS root guest VAs against the batch's recorded mutating shadow
/// subranges (`#1084`). Only invoked when `NYXIA_RT_DIAG_VALIDATE=1`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn record_tlas_builder_overlap(
    buffer_addrs: &crate::cmdlist::BufferAddressRegistry,
    builder_subranges: &[MutatingShadowSubrange],
    roots: &[u64],
) -> TlasBuilderOverlapSnapshot {
    record_tlas_builder_overlap_inner(None, buffer_addrs, builder_subranges, &[], 0, roots)
}

fn record_tlas_builder_overlap_inner(
    owner: Option<&std::sync::Arc<crate::cmdlist::BufferAddressRegistry>>,
    buffer_addrs: &crate::cmdlist::BufferAddressRegistry,
    builder_subranges: &[MutatingShadowSubrange],
    rt_builder_subranges: &[RtBuilderSubrange],
    rt_builder_dropped: u64,
    roots: &[u64],
) -> TlasBuilderOverlapSnapshot {
    let mut delta = TlasBuilderOverlapSnapshot::default();
    if roots.is_empty() {
        return delta;
    }
    let recent_for_owner = recent_builder_va_ranges_for_owner(owner);
    let mut effective_builder_subranges = builder_subranges.len();
    for rt_sub in rt_builder_subranges {
        let already_in_same_submit = builder_subranges.iter().any(|sub| {
            let span = sub.allocation_len.max(sub.len);
            sub.slab_id == rt_sub.slab_id
                && sub.slab_offset == rt_sub.slab_offset
                && span == rt_sub.len
        });
        if !already_in_same_submit {
            effective_builder_subranges = effective_builder_subranges.saturating_add(1);
        }
    }
    for &(base_va, end_va) in &recent_for_owner {
        let already_in_same_submit = builder_subranges.iter().any(|sub| {
            let span = sub.allocation_len.max(sub.len);
            buffer_addrs
                .lookup_backing_by_id(sub.slab_id)
                .is_some_and(|raw| {
                    raw.base.saturating_add(sub.slab_offset) == base_va
                        && raw
                            .base
                            .saturating_add(sub.slab_offset)
                            .saturating_add(span)
                            == end_va
                })
        }) || rt_builder_subranges.iter().any(|sub| {
            buffer_addrs
                .lookup_backing_by_id(sub.slab_id)
                .is_some_and(|raw| {
                    raw.base.saturating_add(sub.slab_offset) == base_va
                        && raw
                            .base
                            .saturating_add(sub.slab_offset)
                            .saturating_add(sub.len)
                            == end_va
                })
        });
        if !already_in_same_submit {
            effective_builder_subranges = effective_builder_subranges.saturating_add(1);
        }
    }
    let mut seen: HashSet<u64> = HashSet::new();
    for &root_va in roots {
        if root_va == 0 || root_va >= MAX_CANONICAL_VA_EXCLUSIVE || !seen.insert(root_va) {
            continue;
        }
        if seen.len() > MAX_TRAVERSAL_ROOTS {
            break;
        }
        if root_overlaps_builder_ranges(
            buffer_addrs,
            builder_subranges,
            rt_builder_subranges,
            &recent_for_owner,
            root_va,
        ) {
            delta.tlas_roots_overlapping_builder_uavs =
                delta.tlas_roots_overlapping_builder_uavs.saturating_add(1);
        } else {
            delta.tlas_roots_outside_builder_uavs =
                delta.tlas_roots_outside_builder_uavs.saturating_add(1);
        }
    }
    if delta.tlas_roots_overlapping_builder_uavs > 0 {
        TLAS_ROOTS_OVERLAPPING_BUILDER_UAVS
            .fetch_add(delta.tlas_roots_overlapping_builder_uavs, Ordering::AcqRel);
    }
    if delta.tlas_roots_outside_builder_uavs > 0 {
        TLAS_ROOTS_OUTSIDE_BUILDER_UAVS
            .fetch_add(delta.tlas_roots_outside_builder_uavs, Ordering::AcqRel);
    }
    let dropped =
        rt_builder_dropped.saturating_add(RECENT_BUILDER_RANGES_DROPPED.load(Ordering::Acquire));
    if (delta.tlas_roots_overlapping_builder_uavs > 0 || delta.tlas_roots_outside_builder_uavs > 0)
        && TLAS_OVERLAP_TRACE_COUNT.fetch_add(1, Ordering::Relaxed) < MAX_TLAS_OVERLAP_TRACE_LINES
    {
        eprintln!(
            "[nyxia-rt-validate] tlas_builder_overlap overlap={} outside={} builder_subranges={} dropped={}",
            delta.tlas_roots_overlapping_builder_uavs,
            delta.tlas_roots_outside_builder_uavs,
            effective_builder_subranges,
            dropped,
        );
    }
    delta
}

/// The structures the sampled rays walked, as they are when a capture starts: header words 0-23
/// at each base and the first 128 bytes of the node a ray entered it at.
fn format_ray_root_lines(
    context: &DumpContext,
    roots: &[super::bvh_rays::RayRoot],
    reader: &mut dyn GuestBvhReader,
) -> Vec<String> {
    let DumpContext {
        phase,
        traversal_dispatches,
        ..
    } = context;
    let head = format!(
        "[nyxia-rt-validate] ray_root_dump phase={phase} traversal_dispatches={traversal_dispatches}"
    );
    if roots.is_empty() {
        return vec![format!("{head} none=no_sampled_rays")];
    }
    let words = |bytes: &[u8]| {
        bytes
            .chunks_exact(4)
            .map(|w| format!("0x{:08x}", u32::from_le_bytes([w[0], w[1], w[2], w[3]])))
            .collect::<Vec<_>>()
            .join(", ")
    };
    roots
        .iter()
        .enumerate()
        .map(|(idx, root)| {
            let mut header = [0u8; 96];
            let header_mapped = reader.read_bytes(root.base, &mut header);
            let mut node = [0u8; 128];
            let node_mapped = reader.read_bytes(root.node, &mut node);
            format!(
                "{head} idx={idx} level={} base_low12=0x{:03x} header_mapped={header_mapped} words0_23=[{}] node_offset={} node_mapped={node_mapped} words32=[{}]",
                if root.top { "top" } else { "bottom" },
                root.base & 0xFFF,
                words(&header),
                i128::from(root.node) - i128::from(root.base),
                words(&node),
            )
        })
        .collect()
}

/// Walk the roots and collect bounded dump lines: once per session (`phase=first`) and once more
/// when a frame capture has asked for it (`phase=capture`). A dump holds each TLAS root, labelled
/// candidate offsets for roots that are headers, and the first tag-6 `InstanceNode`s (`#1118`).
///
/// The instance dump keeps its own one-shot flag so an early submit without tag-6 instances does
/// not suppress it. No flag is consumed when `!diag_enabled` or when `roots` contains no canonical
/// non-zero guest VAs. The walk reads before the dumps do, so dumps cannot starve its readback
/// budget.
#[allow(clippy::too_many_arguments)]
fn try_collect_tlas_hex_dumps(
    diag_enabled: bool,
    owner: Option<&std::sync::Arc<crate::cmdlist::BufferAddressRegistry>>,
    buffer_addrs: &crate::cmdlist::BufferAddressRegistry,
    shadow_arena: Option<&crate::cmdlist::ShadowArenaOwner>,
    builder_subranges: &[MutatingShadowSubrange],
    rt_builder_subranges: &[RtBuilderSubrange],
    roots: &[u64],
    reader: &mut dyn GuestBvhReader,
) -> (BvhTraversalValidateSnapshot, Vec<String>) {
    let has_canonical_root = roots
        .iter()
        .any(|&va| va != 0 && va < MAX_CANONICAL_VA_EXCLUSIVE);
    if !diag_enabled || !has_canonical_root {
        return (
            walk_tlas_to_triangles_inner(roots, reader, None),
            Vec::new(),
        );
    }
    let capture = take_capture_root_dump_request();
    let first = !TLAS_ROOT_HEX_DUMP_EMITTED.swap(true, Ordering::AcqRel);
    let want_instance_dump = capture || !TLAS_INSTANCE_HEX_DUMP_EMITTED.load(Ordering::Acquire);
    if !(capture || first || want_instance_dump) {
        return (
            walk_tlas_to_triangles_inner(roots, reader, None),
            Vec::new(),
        );
    }

    let mut dumps = WalkDumps::default();
    let snap = walk_tlas_to_triangles_inner(roots, reader, Some(&mut dumps));
    reader.begin_dump_phase();

    let context = DumpContext {
        phase: if capture { "capture" } else { "first" },
        traversal_dispatches: super::config::observed_rt_bvh_traversal_dispatches(),
        same_batch_builder_writes: !builder_subranges.is_empty(),
    };
    let mut lines: Vec<String> = Vec::new();
    if capture {
        lines.extend(format_ray_root_lines(
            &context,
            &super::bvh_rays::sampled_ray_roots(),
            reader,
        ));
    }
    if capture || first {
        let recent_for_owner = recent_builder_va_ranges_for_owner(owner);
        let mut seen_roots: HashSet<u64> = HashSet::new();
        let tlas = roots
            .iter()
            .copied()
            .filter(|&va| va != 0 && va < MAX_CANONICAL_VA_EXCLUSIVE && seen_roots.insert(va))
            .take(MAX_HEX_DUMP_ROOTS)
            .map(|va| ("tlas", va));
        let blas = dumps.header_blas.iter().map(|&va| ("blas", va));
        let targets: Vec<(&str, u64)> = tlas.chain(blas).collect();
        let mut index_in_level: HashMap<&str, usize> = HashMap::new();
        for (level, root_va) in targets {
            let next = index_in_level.entry(level).or_default();
            let idx = *next;
            *next += 1;
            let mut buf = [0u8; 128];
            let mapped = reader.read_bytes(root_va, &mut buf);
            let overlap = root_overlaps_builder_ranges(
                buffer_addrs,
                builder_subranges,
                rt_builder_subranges,
                &recent_for_owner,
                root_va,
            );
            let shadow = is_va_range_shadowed(buffer_addrs, shadow_arena, root_va, 128);
            lines.push(format_root_dump_line(
                &context,
                level,
                idx,
                lookup_traversal_root_origin(root_va),
                root_va,
                overlap,
                mapped,
                shadow,
                &buf,
            ));
            if mapped && buf.iter().any(|&b| b != 0) && classify_direct_root(&buf).is_none() {
                collect_candidate_lines(
                    &context,
                    level,
                    idx,
                    root_va,
                    &buf,
                    buffer_addrs,
                    shadow_arena,
                    reader,
                    &mut lines,
                );
            }
        }
    }

    if !dumps.instances.is_empty()
        && (!TLAS_INSTANCE_HEX_DUMP_EMITTED.swap(true, Ordering::AcqRel) || capture)
    {
        for (idx, (bytes, mapped)) in dumps.instances.iter().enumerate() {
            lines.push(format_tlas_instance_dump_line(
                context.phase,
                idx,
                *mapped,
                bytes,
            ));
        }
    }
    (snap, lines)
}

/// Run the opt-in post-submit 4-stage `TLAS -> InstanceNode -> BLAS -> Triangle` walker over
/// harvested candidate TLAS roots, optionally emitting the one-shot 128 B root and tag-6
/// `InstanceNode` hex dumps (`#1067`, `#1118`), and record the aggregate result into `rt_control`
/// and the process-global accumulator.
#[allow(clippy::too_many_arguments)]
pub(crate) fn validate_and_record_traversal_roots_with_overlap(
    rt_control: &RtControlState,
    host: &dyn HostGpu,
    buffer_addrs: &std::sync::Arc<crate::cmdlist::BufferAddressRegistry>,
    shadow_arena: Option<&crate::cmdlist::ShadowArenaOwner>,
    device_timeline: Option<&crate::resource::DeviceTimeline>,
    va_query: Option<&crate::exports::VirtualAllocationQueryCallback>,
    memory_pinner: Option<&dyn crate::exports::GuestMemoryPinner>,
    builder_subranges: &[MutatingShadowSubrange],
    rt_builder_subranges: &[RtBuilderSubrange],
    roots: &[u64],
) -> BvhTraversalValidateSnapshot {
    if roots.is_empty() {
        return BvhTraversalValidateSnapshot::default();
    }
    let mut reader = SubmitBvhGuestReader::new(
        host,
        buffer_addrs,
        shadow_arena,
        device_timeline,
        va_query,
        memory_pinner,
    );
    let (snap, dump_lines) = try_collect_tlas_hex_dumps(
        rt_control.diag_validate_enabled(),
        Some(buffer_addrs),
        buffer_addrs,
        shadow_arena,
        builder_subranges,
        rt_builder_subranges,
        roots,
        &mut reader,
    );
    for line in dump_lines {
        eprintln!("{line}");
    }
    if !snap.is_empty() {
        rt_control.record_bvh_traversal_validation(&snap);
    }
    snap
}

#[cfg(test)]
mod tests {
    use super::*;

    fn encode_ptr(granule_idx: u32, tag: u32) -> u32 {
        (granule_idx << 3) | (tag & 0x7)
    }

    fn write_u32(buf: &mut [u8], off: usize, val: u32) {
        buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }

    #[test]
    fn validate_bvh_subrange_valid_box16_box32_and_tri_nodes() {
        // 5 granules (320 bytes):
        //   0: root box16 -> child0=box16@1, child1=box32@2, child2=empty, child3=empty
        //   1: box16 -> child0..3 = tri@4 with tags 0, 1, 2, 3
        //   2..3: box32 (128 B) -> child0=tri@4 (tag 0), child1..3=empty
        //   4: triangle leaf (non-zero payload)
        let before = vec![0u8; 320];
        let mut after = vec![0u8; 320];

        // Granule 0 (box16)
        write_u32(&mut after, 0, encode_ptr(1, 4));
        write_u32(&mut after, 4, encode_ptr(2, 5));
        write_u32(&mut after, 8, u32::MAX);
        write_u32(&mut after, 12, u32::MAX);

        // Granule 1 (box16)
        write_u32(&mut after, 64, encode_ptr(4, 0));
        write_u32(&mut after, 68, encode_ptr(4, 1));
        write_u32(&mut after, 72, encode_ptr(4, 2));
        write_u32(&mut after, 76, encode_ptr(4, 3));

        // Granule 2..3 (box32)
        write_u32(&mut after, 128, encode_ptr(4, 0));
        write_u32(&mut after, 132, u32::MAX);
        write_u32(&mut after, 136, u32::MAX);
        write_u32(&mut after, 140, u32::MAX);

        // Granule 4 (triangle leaf; non-zero vertex bytes must NOT be walked as pointers)
        write_u32(&mut after, 256, 0x3F80_0000); // 1.0f
        write_u32(&mut after, 260, encode_ptr(999, 7)); // float/payload bits, not a child ptr!

        let snap = validate_bvh_subrange(&before, &after);
        assert_eq!(snap.subranges_checked, 1);
        assert_eq!(snap.subranges_unchecked, 0);
        assert_eq!(snap.populated_granules, 4); // granules 0, 1, 2, 4 (granule 3 is zeros)
        assert_eq!(snap.box16_child_ptrs, 1);
        assert_eq!(snap.box32_child_ptrs, 1);
        assert_eq!(snap.tri_child_ptrs, 5);
        assert_eq!(snap.valid_child_ptrs, 7);
        assert_eq!(snap.valid_box16_child_ptrs, 1);
        assert_eq!(snap.valid_box32_child_ptrs, 1);
        assert_eq!(snap.valid_tri_child_ptrs, 5);
        assert_eq!(snap.invalid_child_ptrs, 0);
        assert_eq!(snap.invalid_unsupported_tag, 0);
        assert_eq!(snap.invalid_outside_sampled_window, 0);
        assert_eq!(snap.invalid_arithmetic_overflow, 0);
        assert_eq!(snap.invalid_outside_allocation, 0);
        assert!(snap.mutated_bytes > 0);
        assert_eq!(snap.mutated_bytes, snap.nonzero_after_bytes);
    }

    #[test]
    fn validate_bvh_subrange_zeroed_buffer_reports_zero_ptrs() {
        let before = vec![0u8; 256];
        let after = vec![0u8; 256];
        let snap = validate_bvh_subrange(&before, &after);
        assert_eq!(snap.subranges_checked, 1);
        assert_eq!(snap.subranges_unchecked, 0);
        assert_eq!(snap.mutated_bytes, 0);
        assert_eq!(snap.populated_granules, 0);
        assert_eq!(snap.nonzero_after_bytes, 0);
        assert_eq!(snap.box16_child_ptrs, 0);
        assert_eq!(snap.box32_child_ptrs, 0);
        assert_eq!(snap.tri_child_ptrs, 0);
        assert_eq!(snap.valid_child_ptrs, 0);
        assert_eq!(snap.invalid_child_ptrs, 0);
    }

    #[test]
    fn validate_bvh_subrange_skips_zero_padding_words_inside_nonzero_granules() {
        // Case 1: Non-zero granule 0 whose child pointer slots [0, 4, 8, 12] are all 0x0000_0000
        // padding words (with non-zero bytes later in the granule). Zero words MUST be skipped
        // instead of miscounted as triangle pointers targeting granule 0 (`#1050`).
        let before = vec![0u8; 128];
        let mut after_padding_only = vec![0u8; 128];
        write_u32(&mut after_padding_only, 16, 0x3F80_0000);
        write_u32(&mut after_padding_only, 20, 0xDEAD_BEEF);

        let snap_pad = validate_bvh_subrange(&before, &after_padding_only);
        assert_eq!(snap_pad.populated_granules, 1);
        assert_eq!(snap_pad.tri_child_ptrs, 0);
        assert_eq!(snap_pad.valid_tri_child_ptrs, 0);
        assert_eq!(snap_pad.valid_child_ptrs, 0);
        assert_eq!(snap_pad.invalid_child_ptrs, 0);

        // Case 2: Non-zero granule 0 mixing 0x0000_0000 padding with genuine non-zero triangle
        // pointers (gran_idx >= 1 with tag 0, and gran_idx == 0 with tags 1..=3): zero padding is
        // skipped while every non-zero triangle pointer still validates cleanly.
        let mut after_mixed = vec![0u8; 128];
        write_u32(&mut after_mixed, 0, 0x0000_0000); // zero padding -> skipped
        write_u32(&mut after_mixed, 4, encode_ptr(1, 0)); // tri @ granule 1 (tag 0) -> valid
        write_u32(&mut after_mixed, 8, encode_ptr(0, 1)); // tri @ granule 0 (tag 1) -> valid
        write_u32(&mut after_mixed, 12, encode_ptr(0, 3)); // tri @ granule 0 (tag 3) -> valid

        let snap_mixed = validate_bvh_subrange(&before, &after_mixed);
        assert_eq!(snap_mixed.populated_granules, 1);
        assert_eq!(snap_mixed.tri_child_ptrs, 3);
        assert_eq!(snap_mixed.valid_tri_child_ptrs, 3);
        assert_eq!(snap_mixed.valid_child_ptrs, 3);
        assert_eq!(snap_mixed.invalid_child_ptrs, 0);

        // Case 3: tag 2 at granule 0 + u32::MAX empty + two 0x0000_0000 padding words -> 1 valid tri.
        let mut after_tag2 = vec![0u8; 128];
        write_u32(&mut after_tag2, 0, encode_ptr(0, 2));
        write_u32(&mut after_tag2, 4, u32::MAX);
        write_u32(&mut after_tag2, 8, 0x0000_0000);
        write_u32(&mut after_tag2, 12, 0x0000_0000);

        let snap_tag2 = validate_bvh_subrange(&before, &after_tag2);
        assert_eq!(snap_tag2.tri_child_ptrs, 1);
        assert_eq!(snap_tag2.valid_tri_child_ptrs, 1);
        assert_eq!(snap_tag2.valid_child_ptrs, 1);
        assert_eq!(snap_tag2.invalid_child_ptrs, 0);
    }

    #[test]
    fn validate_bvh_subrange_tags_6_7_and_oob_count_as_invalid_and_empty_is_neutral() {
        // 3 granules (192 bytes):
        //   child0: tag 6 (no instance type in rdna2_public_spec -> invalid)
        //   child1: tag 7 (no instance type in rdna2_public_spec -> invalid)
        //   child2: box32 at granule 2 (needs 128 B = offset 128..256 > 192 -> OOB invalid!)
        //   child3: u32::MAX (empty -> neither valid nor invalid)
        let before = vec![0u8; 192];
        let mut after = vec![0u8; 192];
        write_u32(&mut after, 0, encode_ptr(1, 6));
        write_u32(&mut after, 4, encode_ptr(1, 7));
        write_u32(&mut after, 8, encode_ptr(2, 5));
        write_u32(&mut after, 12, u32::MAX);

        let snap = validate_bvh_subrange(&before, &after);
        assert_eq!(snap.box16_child_ptrs, 0);
        assert_eq!(snap.box32_child_ptrs, 1);
        assert_eq!(snap.tri_child_ptrs, 0);
        assert_eq!(snap.valid_child_ptrs, 0);
        assert_eq!(snap.valid_box16_child_ptrs, 0);
        assert_eq!(snap.valid_box32_child_ptrs, 0);
        assert_eq!(snap.valid_tri_child_ptrs, 0);
        assert_eq!(snap.invalid_child_ptrs, 3);
        assert_eq!(snap.invalid_unsupported_tag, 2);
        assert_eq!(snap.invalid_outside_sampled_window, 0);
        assert_eq!(snap.invalid_arithmetic_overflow, 0);
        assert_eq!(snap.invalid_outside_allocation, 1);
        assert_eq!(snap.populated_granules, 1);
    }

    #[test]
    fn validate_bvh_subrange_with_extent_splits_sampled_window_vs_outside_allocation() {
        // Sampled readback window is 3 granules (192 bytes), while the actual remaining allocation
        // is 8 granules (512 bytes):
        //   granule 0 (root box16):
        //     child0: box16 @ granule 1 (offset 64..128 <= 192 -> valid_box16)
        //     child1: box32 @ granule 2 (offset 128..256 > 192, <= 512 -> outside_sampled_window)
        //     child2: tri   @ granule 7 (offset 448..512 > 192, <= 512 -> outside_sampled_window)
        //     child3: box32 @ granule 7 (offset 448..576 > 512 -> outside_allocation!)
        //   granule 1 (visited box16):
        //     child0: tri   @ granule 2 (offset 128..192 <= 192 -> valid_tri)
        //     child1: tag 6 @ granule 1 (-> invalid_unsupported_tag)
        //     child2: box16 @ granule 8 (offset 512..576 > 512 -> outside_allocation!)
        //     child3: u32::MAX (empty -> neutral)
        let before = vec![0u8; 192];
        let mut after = vec![0u8; 192];
        write_u32(&mut after, 0, encode_ptr(1, 4));
        write_u32(&mut after, 4, encode_ptr(2, 5));
        write_u32(&mut after, 8, encode_ptr(7, 0));
        write_u32(&mut after, 12, encode_ptr(7, 5));

        write_u32(&mut after, 64, encode_ptr(2, 2));
        write_u32(&mut after, 68, encode_ptr(1, 6));
        write_u32(&mut after, 72, encode_ptr(8, 4));
        write_u32(&mut after, 76, u32::MAX);

        let snap = validate_bvh_subrange_with_extent(&before, &after, 512);
        assert_eq!(snap.box16_child_ptrs, 2);
        assert_eq!(snap.box32_child_ptrs, 2);
        assert_eq!(snap.tri_child_ptrs, 2);

        assert_eq!(snap.valid_box16_child_ptrs, 1);
        assert_eq!(snap.valid_box32_child_ptrs, 0);
        assert_eq!(snap.valid_tri_child_ptrs, 1);
        assert_eq!(snap.valid_child_ptrs, 2);
        assert_eq!(
            snap.valid_box16_child_ptrs + snap.valid_box32_child_ptrs + snap.valid_tri_child_ptrs,
            snap.valid_child_ptrs
        );

        assert_eq!(snap.invalid_unsupported_tag, 1);
        assert_eq!(snap.invalid_outside_sampled_window, 2);
        assert_eq!(snap.invalid_arithmetic_overflow, 0);
        assert_eq!(snap.invalid_outside_allocation, 2);
        assert_eq!(snap.invalid_child_ptrs, 5);
        assert_eq!(
            snap.invalid_unsupported_tag
                + snap.invalid_outside_sampled_window
                + snap.invalid_arithmetic_overflow
                + snap.invalid_outside_allocation,
            snap.invalid_child_ptrs
        );

        // Conservative wrapper (`allocation_len == after.len()`) reclassifies the 2 sampled-window
        // pointers into `invalid_outside_allocation` and preserves exact sum invariants.
        let conservative = validate_bvh_subrange(&before, &after);
        assert_eq!(conservative.valid_child_ptrs, 2);
        assert_eq!(conservative.invalid_unsupported_tag, 1);
        assert_eq!(conservative.invalid_outside_sampled_window, 0);
        assert_eq!(conservative.invalid_arithmetic_overflow, 0);
        assert_eq!(conservative.invalid_outside_allocation, 4);
        assert_eq!(conservative.invalid_child_ptrs, 5);

        // Allocation length smaller than `after.len()` clamps up to `after.len()` so sampled-valid
        // pointers are never misclassified as outside-allocation.
        let clamped = validate_bvh_subrange_with_extent(&before, &after, 64);
        assert_eq!(clamped, conservative);
    }

    #[test]
    fn classify_child_pointer_target_covers_all_buckets_and_arithmetic_overflow() {
        // Exact boundary fits inside sampled window.
        assert_eq!(
            classify_child_pointer_target(2, 64, 64, 192, 512),
            ChildTargetClassification::Valid { offset: 128 }
        );
        // Past sampled window, exact fit inside allocation.
        assert_eq!(
            classify_child_pointer_target(6, 64, 128, 192, 512),
            ChildTargetClassification::OutsideSampledWindow
        );
        // Past allocation by 1 byte.
        assert_eq!(
            classify_child_pointer_target(7, 64, 65, 192, 512),
            ChildTargetClassification::OutsideAllocation
        );
        // Multiplication overflow (`gran_idx * granule` > u64::MAX).
        assert_eq!(
            classify_child_pointer_target(u64::MAX / 64 + 1, 64, 64, 192, u64::MAX),
            ChildTargetClassification::ArithmeticOverflow
        );
        // Addition overflow (`off + node_size` > u64::MAX).
        assert_eq!(
            classify_child_pointer_target(u64::MAX / 64, 64, 128, 192, u64::MAX),
            ChildTargetClassification::ArithmeticOverflow
        );
        // Clamped allocation_len < sampled_len still honors sampled-valid pointers.
        assert_eq!(
            classify_child_pointer_target(1, 64, 64, 192, 64),
            ChildTargetClassification::Valid { offset: 64 }
        );
    }

    #[test]
    fn bvh_validation_snapshot_is_empty_merge_and_saturating_sub_cover_all_fields() {
        assert!(BvhValidationSnapshot::default().is_empty());

        let base = BvhValidationSnapshot {
            subranges_checked: 1,
            subranges_unchecked: 2,
            mutated_bytes: 3,
            populated_granules: 4,
            nonzero_after_bytes: 5,
            box16_child_ptrs: 6,
            box32_child_ptrs: 7,
            tri_child_ptrs: 8,
            valid_child_ptrs: 15,
            valid_box16_child_ptrs: 4,
            valid_box32_child_ptrs: 5,
            valid_tri_child_ptrs: 6,
            invalid_child_ptrs: 10,
            invalid_unsupported_tag: 1,
            invalid_outside_sampled_window: 2,
            invalid_arithmetic_overflow: 3,
            invalid_outside_allocation: 4,
            header_subranges: 1,
        };
        assert!(!base.is_empty());

        // Each of the 7 new fields alone must make `is_empty()` false.
        let single_field_cases = [
            BvhValidationSnapshot {
                valid_box16_child_ptrs: 1,
                ..Default::default()
            },
            BvhValidationSnapshot {
                valid_box32_child_ptrs: 1,
                ..Default::default()
            },
            BvhValidationSnapshot {
                valid_tri_child_ptrs: 1,
                ..Default::default()
            },
            BvhValidationSnapshot {
                invalid_unsupported_tag: 1,
                ..Default::default()
            },
            BvhValidationSnapshot {
                invalid_outside_sampled_window: 1,
                ..Default::default()
            },
            BvhValidationSnapshot {
                invalid_arithmetic_overflow: 1,
                ..Default::default()
            },
            BvhValidationSnapshot {
                invalid_outside_allocation: 1,
                ..Default::default()
            },
        ];
        for case in single_field_cases {
            assert!(!case.is_empty());
        }

        let delta = BvhValidationSnapshot {
            subranges_checked: 10,
            subranges_unchecked: 11,
            mutated_bytes: 12,
            populated_granules: 13,
            nonzero_after_bytes: 14,
            box16_child_ptrs: 15,
            box32_child_ptrs: 16,
            tri_child_ptrs: 17,
            valid_child_ptrs: 30,
            valid_box16_child_ptrs: 9,
            valid_box32_child_ptrs: 10,
            valid_tri_child_ptrs: 11,
            invalid_child_ptrs: 22,
            invalid_unsupported_tag: 4,
            invalid_outside_sampled_window: 5,
            invalid_arithmetic_overflow: 6,
            invalid_outside_allocation: 7,
            header_subranges: 2,
        };

        let mut merged = base;
        merged.merge(&delta);
        assert_eq!(merged.saturating_sub(&base), delta);
        assert_eq!(merged.saturating_sub(&delta), base);
        assert!(base.saturating_sub(&merged).is_empty());
    }

    #[test]
    fn validate_bvh_subrange_cycles_and_byte_mutation_diff() {
        let mut before = vec![0u8; 128];
        before[20] = 0xAA;
        before[21] = 0xBB;

        let mut after = before.clone();
        // Cycle: granule 0 -> box16@1 -> box16@0
        write_u32(&mut after, 0, encode_ptr(1, 4));
        write_u32(&mut after, 4, u32::MAX);
        write_u32(&mut after, 8, u32::MAX);
        write_u32(&mut after, 12, u32::MAX);
        after[20] = 0xCC; // mutated from 0xAA

        write_u32(&mut after, 64, encode_ptr(0, 4));
        write_u32(&mut after, 68, u32::MAX);
        write_u32(&mut after, 72, u32::MAX);
        write_u32(&mut after, 76, u32::MAX);

        let snap = validate_bvh_subrange(&before, &after);
        assert_eq!(snap.subranges_checked, 1);
        assert_eq!(snap.box16_child_ptrs, 2);
        assert_eq!(snap.valid_child_ptrs, 2);
        assert_eq!(snap.valid_box16_child_ptrs, 2);
        assert_eq!(snap.valid_box32_child_ptrs, 0);
        assert_eq!(snap.valid_tri_child_ptrs, 0);
        assert_eq!(snap.invalid_child_ptrs, 0);
        // 1 byte at 0 + 12 bytes at 4..16 + 1 byte at 20 + 1 byte at 64 + 12 bytes at 68..80 = 27.
        assert_eq!(snap.mutated_bytes, 27);
    }

    #[test]
    fn bvh_validation_capture_guard_tracks_delta_and_resets_across_epoch() {
        let _guard = GLOBAL_BVH_VALIDATION_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        begin_bvh_validation_session();

        let cap = BvhValidationCaptureGuard::begin();
        record_global_bvh_validation(&BvhValidationSnapshot {
            subranges_checked: 2,
            mutated_bytes: 64,
            valid_child_ptrs: 3,
            ..BvhValidationSnapshot::default()
        });
        let delta = cap.finish();
        assert_eq!(delta.subranges_checked, 2);
        assert_eq!(delta.mutated_bytes, 64);
        assert_eq!(delta.valid_child_ptrs, 3);

        // Second capture starts from updated baseline.
        let cap2 = BvhValidationCaptureGuard::begin();
        record_global_bvh_validation(&BvhValidationSnapshot {
            subranges_unchecked: 1,
            ..BvhValidationSnapshot::default()
        });
        let delta2 = cap2.finish();
        assert_eq!(delta2.subranges_checked, 0);
        assert_eq!(delta2.subranges_unchecked, 1);

        let total = snapshot_global_bvh_validation();
        assert_eq!(total.subranges_checked, 2);
        assert_eq!(total.subranges_unchecked, 1);
    }

    // ------------------------------------------------------------------------
    // `#1067` 4-stage `walk_tlas_to_triangles` synthetic unit tests
    // ------------------------------------------------------------------------

    struct MapGuestReader {
        regions: Vec<(u64, Vec<u8>)>,
    }

    impl MapGuestReader {
        fn new() -> Self {
            Self {
                regions: Vec::new(),
            }
        }

        fn insert(&mut self, base: u64, bytes: Vec<u8>) {
            self.regions.push((base, bytes));
        }
    }

    impl GuestBvhReader for MapGuestReader {
        fn read_bytes(&mut self, guest_va: u64, dst: &mut [u8]) -> bool {
            let Some(end) = guest_va.checked_add(dst.len() as u64) else {
                return false;
            };
            for (base, data) in &self.regions {
                let Some(reg_end) = base.checked_add(data.len() as u64) else {
                    continue;
                };
                if guest_va >= *base && end <= reg_end {
                    let off = (guest_va - *base) as usize;
                    dst.copy_from_slice(&data[off..off + dst.len()]);
                    return true;
                }
            }
            false
        }
    }

    fn f32_to_f16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32;
        let mant = bits & 0x007F_FFFF;
        if exp == 0 {
            return sign;
        }
        if exp == 255 {
            return sign | 0x7C00 | if mant != 0 { 1 } else { 0 };
        }
        let new_exp = exp - 127 + 15;
        if new_exp <= 0 {
            sign
        } else if new_exp >= 31 {
            sign | 0x7C00
        } else {
            sign | ((new_exp as u16) << 10) | ((mant >> 13) as u16)
        }
    }

    fn make_box32(children: [(u32, [f32; 6]); 4]) -> [u8; 128] {
        let mut out = [0u8; 128];
        for (slot, (ptr, bounds)) in children.into_iter().enumerate() {
            write_u32(&mut out, slot * 4, ptr);
            for (k, v) in bounds.into_iter().enumerate() {
                write_u32(&mut out, 16 + slot * 24 + k * 4, v.to_bits());
            }
        }
        out
    }

    fn make_box16(children: [(u32, [f32; 6]); 4]) -> [u8; 64] {
        let mut out = [0u8; 64];
        for (slot, (ptr, bounds)) in children.into_iter().enumerate() {
            write_u32(&mut out, slot * 4, ptr);
            for (k, v) in bounds.into_iter().enumerate() {
                let h = f32_to_f16_bits(v).to_le_bytes();
                let off = 16 + slot * 12 + k * 2;
                out[off] = h[0];
                out[off + 1] = h[1];
            }
        }
        out
    }

    fn make_instance_node(xform: [f32; 12], mask: u8, blas_va: u64) -> [u8; 128] {
        let mut out = [0u8; 128];
        for (i, v) in xform.into_iter().enumerate() {
            write_u32(&mut out, i * 4, v.to_bits());
        }
        let id_mask = (u32::from(mask) << 24) | 1;
        write_u32(&mut out, 0x30, id_mask);
        out[0x38..0x40].copy_from_slice(&blas_va.to_le_bytes());
        out
    }

    fn identity_3x4() -> [f32; 12] {
        [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    }

    fn make_triangle_node(v0: [f32; 3], v1: [f32; 3], v2: [f32; 3]) -> [u8; 64] {
        let mut out = [0u8; 64];
        for (i, v) in v0.into_iter().chain(v1).chain(v2).enumerate() {
            write_u32(&mut out, i * 4, v.to_bits());
        }
        out
    }

    #[test]
    fn walk_tlas_to_triangles_rejects_unmapped_zeroed_and_inverted_roots() {
        let mut reader = MapGuestReader::new();
        let va_unmapped = 0x1_0000_0000u64;
        let va_zeroed = 0x2_0000_0000u64;
        let va_inverted = 0x3_0000_0000u64;

        reader.insert(va_zeroed, vec![0u8; 128]);
        let inv_box = make_box32([
            (encode_ptr(2, 6), [10.0, -1.0, -1.0, -10.0, 1.0, 1.0]), // inverted X
            (u32::MAX, [0.0; 6]),
            (u32::MAX, [0.0; 6]),
            (u32::MAX, [0.0; 6]),
        ]);
        reader.insert(va_inverted, inv_box.to_vec());

        // Duplicates and zero VA must be ignored/deduped cleanly.
        let snap = walk_tlas_to_triangles(
            &[0, va_unmapped, va_unmapped, va_zeroed, va_inverted],
            &mut reader,
        );
        assert_eq!(snap.tlas_roots_inspected, 3);
        assert_eq!(snap.tlas_root_unmapped, 1);
        assert_eq!(snap.tlas_root_zeroed, 1);
        assert_eq!(snap.tlas_root_inverted_aabb, 1);
        assert_eq!(snap.tlas_box32_nodes, 1);
        assert_eq!(snap.tlas_box_inverted_aabb, 1);
        assert_eq!(snap.tlas_child_tag_counts[6], 1);
        assert_eq!(snap.instance_nodes_inspected, 0);
        assert_eq!(snap.unique_blas_reached, 0);
        assert_eq!(snap.blas_reachable_tri_nodes, 0);
    }

    #[test]
    fn walk_tlas_to_triangles_rejects_all_instance_and_blas_failure_modes() {
        let mut reader = MapGuestReader::new();
        let tlas_va = 0x4_0000_0000u64;
        let unit = [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0];

        // TLAS root (box32 @ +0) has:
        // - slot 0: box16 @ granule 2 (+128) -> holds 4 bad instances
        // - slot 1: box16 @ granule 3 (+192) -> holds 4 more bad instances
        // - slot 2: box16 @ granule 4 (+256) -> zeroed internal box child
        // - slot 3: box16 @ granule 50 (+3200) -> unmapped internal box child
        let mut tlas = vec![0u8; 2048];
        let root_b32 = make_box32([
            (encode_ptr(2, 4), unit),
            (encode_ptr(3, 4), unit),
            (encode_ptr(4, 4), unit),
            (encode_ptr(50, 4), unit),
        ]);
        tlas[0..128].copy_from_slice(&root_b32);

        // Box16 A (@ +128):
        // - slot 0: InstanceNode @ granule 60 (unmapped)
        // - slot 1: InstanceNode @ granule 6 (+384, zeroed 128B)
        // - slot 2: InstanceNode @ granule 8 (+512, NaN xform)
        // - slot 3: InstanceNode @ granule 10 (+640, all-zero xform)
        let box_a = make_box16([
            (encode_ptr(60, 6), unit),
            (encode_ptr(6, 6), unit),
            (encode_ptr(8, 6), unit),
            (encode_ptr(10, 6), unit),
        ]);
        tlas[128..192].copy_from_slice(&box_a);

        // Box16 B (@ +192):
        // - slot 0: InstanceNode @ granule 12 (+768, mask == 0)
        // - slot 1: InstanceNode @ granule 14 (+896, BLAS sentinel 0x3FFF_FFFF)
        // - slot 2: InstanceNode @ granule 16 (+1024, BLAS unmapped)
        // - slot 3: InstanceNode @ granule 18 (+1152, BLAS zeroed)
        let box_b = make_box16([
            (encode_ptr(12, 6), unit),
            (encode_ptr(14, 6), unit),
            (encode_ptr(16, 6), unit),
            (encode_ptr(18, 6), unit),
        ]);
        tlas[192..256].copy_from_slice(&box_b);

        // granule 8 (+512): NaN xform
        let mut nan_xf = identity_3x4();
        nan_xf[0] = f32::NAN;
        tlas[512..640].copy_from_slice(&make_instance_node(nan_xf, 0xFF, 0x5_0000_0000));
        // granule 10 (+640): all-zero xform (non-zero payload via mask/id)
        tlas[640..768].copy_from_slice(&make_instance_node([0.0; 12], 0xFF, 0x5_0000_0000));
        // granule 12 (+768): mask == 0
        tlas[768..896].copy_from_slice(&make_instance_node(identity_3x4(), 0x00, 0x5_0000_0000));
        // granule 14 (+896): BLAS sentinel 0x3FFF_FFFF
        tlas[896..1024].copy_from_slice(&make_instance_node(identity_3x4(), 0xFF, 0x3FFF_FFFF));
        // granule 16 (+1024): BLAS unmapped
        tlas[1024..1152].copy_from_slice(&make_instance_node(identity_3x4(), 0xFF, 0x6_0000_0000));
        // granule 18 (+1152): BLAS zeroed
        let blas_zero_va = 0x7_0000_0000u64;
        tlas[1152..1280].copy_from_slice(&make_instance_node(identity_3x4(), 0xFF, blas_zero_va));

        reader.insert(tlas_va, tlas);
        reader.insert(blas_zero_va, vec![0u8; 128]);

        let snap = walk_tlas_to_triangles(&[tlas_va], &mut reader);
        assert_eq!(snap.tlas_roots_inspected, 1);
        assert_eq!(snap.tlas_box32_nodes, 1);
        assert_eq!(snap.tlas_box16_nodes, 2);
        assert_eq!(snap.tlas_child_zeroed, 1);
        assert_eq!(snap.tlas_child_unmapped, 1);
        assert_eq!(snap.tlas_child_tag_counts[4], 4);
        assert_eq!(snap.tlas_child_tag_counts[6], 8);
        assert_eq!(snap.instance_nodes_inspected, 8);
        assert_eq!(snap.instance_node_unmapped, 1);
        assert_eq!(snap.instance_node_zeroed, 1);
        assert_eq!(snap.instance_xform_invalid, 2);
        assert_eq!(snap.instance_mask_zero, 1);
        assert_eq!(snap.instance_blas_sentinel, 1);
        assert_eq!(snap.instance_blas_unmapped, 1);
        assert_eq!(snap.instance_blas_zeroed, 1);
        assert_eq!(snap.unique_blas_reached, 0);
        assert_eq!(snap.blas_reachable_tri_nodes, 0);

        // Also verify BLAS-side failures (inverted root AABB, unmapped/zeroed child, zeroed tri,
        // degenerate tri) and remaining BLAS sentinels (0 and 0xFFFF_FFFF).
        let tlas2_va = 0x8_0000_0000u64;
        let blas_bad_va = 0x9_0000_0000u64;
        let mut tlas2 = vec![0u8; 1024];
        tlas2[0..128].copy_from_slice(&make_box32([
            (encode_ptr(2, 6), unit),
            (encode_ptr(4, 6), unit),
            (encode_ptr(6, 6), unit),
            (u32::MAX, [0.0; 6]),
        ]));
        tlas2[128..256].copy_from_slice(&make_instance_node(identity_3x4(), 0xFF, 0));
        tlas2[256..384].copy_from_slice(&make_instance_node(identity_3x4(), 0xFF, 0xFFFF_FFFF));
        tlas2[384..512].copy_from_slice(&make_instance_node(identity_3x4(), 0xFF, blas_bad_va));

        let mut blas_bad = vec![0u8; 512];
        // BLAS root box32 @ +0:
        // - slot 0: inverted AABB
        // - slot 1: box16 @ granule 2 (+128, valid box16 containing zeroed tri, degen tri, unmapped tri, zeroed box16)
        // - slot 2: box16 @ granule 4 (+256, zeroed)
        // - slot 3: box16 @ granule 30 (unmapped)
        blas_bad[0..128].copy_from_slice(&make_box32([
            (encode_ptr(6, 0), [5.0, 0.0, 0.0, -5.0, 1.0, 1.0]), // inverted
            (encode_ptr(2, 4), unit),
            (encode_ptr(4, 4), unit),
            (encode_ptr(30, 4), unit),
        ]));
        blas_bad[128..192].copy_from_slice(&make_box16([
            (encode_ptr(5, 0), unit),  // zeroed tri @ +320
            (encode_ptr(6, 1), unit),  // collinear degenerate tri @ +384
            (encode_ptr(40, 2), unit), // unmapped tri
            (encode_ptr(7, 4), unit),  // zeroed box16 @ +448
        ]));
        blas_bad[384..448].copy_from_slice(&make_triangle_node(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0], // collinear -> area == 0
        ));

        reader.insert(tlas2_va, tlas2);
        reader.insert(blas_bad_va, blas_bad);

        let snap2 = walk_tlas_to_triangles(&[tlas2_va], &mut reader);
        assert_eq!(snap2.instance_blas_sentinel, 2);
        assert_eq!(snap2.unique_blas_reached, 1);
        assert_eq!(snap2.blas_root_inverted_aabb, 1);
        assert_eq!(snap2.blas_box_inverted_aabb, 1);
        assert_eq!(snap2.blas_child_zeroed, 2);
        assert_eq!(snap2.blas_child_unmapped, 2);
        assert_eq!(snap2.blas_tri_zeroed, 1);
        assert_eq!(snap2.blas_tri_degenerate, 1);
        assert_eq!(snap2.blas_reachable_tri_nodes, 0);
    }

    #[test]
    fn walk_tlas_to_triangles_reaches_triangles_from_a_direct_root_and_stops_at_a_header() {
        let mut reader = MapGuestReader::new();
        let unit = [-10.0, -10.0, -10.0, 10.0, 10.0, 10.0];

        // 1. Direct root TLAS `box32` -> `InstanceNode` -> direct BLAS `box16` -> valid triangle!
        let direct_tlas_va = 0xA_0000_0000u64;
        let direct_blas_va = 0xB_0000_0000u64;
        let mut direct_tlas = vec![0u8; 512];
        direct_tlas[0..128].copy_from_slice(&make_box32([
            (encode_ptr(2, 6), unit), // InstanceNode @ +128
            (u32::MAX, [0.0; 6]),
            (u32::MAX, [0.0; 6]),
            (u32::MAX, [0.0; 6]),
        ]));
        direct_tlas[128..256].copy_from_slice(&make_instance_node(
            identity_3x4(),
            0xFF,
            direct_blas_va,
        ));
        let mut direct_blas = vec![0u8; 256];
        direct_blas[0..64].copy_from_slice(&make_box16([
            (encode_ptr(1, 0), unit), // Triangle leaf @ +64
            (u32::MAX, [0.0; 6]),
            (u32::MAX, [0.0; 6]),
            (u32::MAX, [0.0; 6]),
        ]));
        direct_blas[64..128].copy_from_slice(&make_triangle_node(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ));
        reader.insert(direct_tlas_va, direct_tlas);
        reader.insert(direct_blas_va, direct_blas);

        let snap_direct = walk_tlas_to_triangles(&[direct_tlas_va], &mut reader);
        assert_eq!(snap_direct.tlas_roots_inspected, 1);
        assert_eq!(snap_direct.tlas_box32_nodes, 1);
        assert_eq!(snap_direct.instance_nodes_inspected, 1);
        assert_eq!(snap_direct.unique_blas_reached, 1);
        assert_eq!(snap_direct.blas_reachable_tri_nodes, 1);
        assert_eq!(snap_direct.tlas_root_inverted_aabb, 0);
        assert_eq!(snap_direct.blas_tri_degenerate, 0);

        // 2. 128-byte headered TLAS with a plausible root box32 at +128. Which node the shader
        //    starts at is not knowable from the header, so it is counted and not walked.
        let hdr_tlas_va = 0xC_0000_0000u64;
        let mut hdr_tlas = vec![0u8; 512];
        // Synthetic GPURT-style 128-byte header at +0..+128 (integer fields, subnormal as f32).
        write_u32(&mut hdr_tlas, 0x00, 128); // metadata_size
        write_u32(&mut hdr_tlas, 0x04, 512); // file_size
        write_u32(&mut hdr_tlas, 0x10, 1); // num_primitives (subnormal as f32!)
        write_u32(&mut hdr_tlas, 0x28, 128); // internal_nodes_offset = 128
        hdr_tlas[128..256].copy_from_slice(&make_box32([
            (encode_ptr(4, 6), unit), // InstanceNode @ granule 4 (+256)
            (u32::MAX, [0.0; 6]),
            (u32::MAX, [0.0; 6]),
            (u32::MAX, [0.0; 6]),
        ]));
        hdr_tlas[256..384].copy_from_slice(&make_instance_node(
            identity_3x4(),
            0x01,
            direct_blas_va,
        ));
        reader.insert(hdr_tlas_va, hdr_tlas);

        let snap_hdr = walk_tlas_to_triangles(&[hdr_tlas_va], &mut reader);
        assert_eq!(snap_hdr.tlas_roots_inspected, 1);
        assert_eq!(snap_hdr.tlas_root_header, 1);
        assert_eq!(snap_hdr.tlas_box32_nodes, 0);
        assert_eq!(snap_hdr.instance_nodes_inspected, 0);
        assert_eq!(snap_hdr.unique_blas_reached, 0);

        // 3. A direct TLAS whose instance names a headered BLAS counts that header separately.
        //    Upper flag bits on the BLAS pointer are masked off.
        let mut tlas_to_header = vec![0u8; 256];
        tlas_to_header[0..128].copy_from_slice(&make_box32([
            (encode_ptr(2, 6), unit),
            (u32::MAX, [0.0; 6]),
            (u32::MAX, [0.0; 6]),
            (u32::MAX, [0.0; 6]),
        ]));
        tlas_to_header[128..256].copy_from_slice(&make_instance_node(
            identity_3x4(),
            0xFF,
            hdr_tlas_va | (0x0003u64 << 48),
        ));
        reader.insert(0xC_8000_0000, tlas_to_header);
        let snap_blas = walk_tlas_to_triangles(&[0xC_8000_0000], &mut reader);
        assert_eq!(snap_blas.unique_blas_reached, 1);
        assert_eq!(snap_blas.blas_root_header, 1);
        assert_eq!(
            snap_blas.blas_child_unmapped + snap_blas.blas_reachable_tri_nodes,
            0
        );
    }

    #[test]
    fn walk_tlas_to_triangles_enforces_max_tlas_nodes_across_multiple_roots() {
        let mut reader = MapGuestReader::new();
        let unit = [-1.0, -1.0, -1.0, 1.0, 1.0, 1.0];
        let chain_len: usize = 3000;
        let build_chain = || -> Vec<u8> {
            let mut buf = vec![0u8; chain_len * 64];
            for i in 0..chain_len {
                let next_ptr = if i + 1 < chain_len {
                    encode_ptr((i + 1) as u32, 4)
                } else {
                    u32::MAX
                };
                let node = make_box16([
                    (next_ptr, unit),
                    (u32::MAX, [0.0; 6]),
                    (u32::MAX, [0.0; 6]),
                    (u32::MAX, [0.0; 6]),
                ]);
                buf[i * 64..(i + 1) * 64].copy_from_slice(&node);
            }
            buf
        };
        let root1 = 0x1_0000_0000u64;
        let root2 = 0x2_0000_0000u64;
        reader.insert(root1, build_chain());
        reader.insert(root2, build_chain());

        let snap = walk_tlas_to_triangles(&[root1, root2], &mut reader);
        assert_eq!(snap.tlas_roots_inspected, 2);
        assert_eq!(
            snap.tlas_box16_nodes + snap.tlas_box32_nodes,
            MAX_TLAS_NODES as u64,
            "MAX_TLAS_NODES must cap total TLAS nodes walked across all harvested roots"
        );
    }

    #[test]
    fn submit_bvh_guest_reader_partitions_guest_and_shadow_ownership_on_shared_slab() {
        use crate::cmdlist::{BufferAddressRegistry, ShadowArenaOwner};
        use crate::exports::{
            GuestMemoryPin, GuestMemoryPinner, GuestVirtualAllocation,
            VirtualAllocationQueryCallback,
        };
        use crate::resource::{DeferredBufferReaper, DeviceTimeline};
        use gantry_host_api::mock::MockHost;
        use std::sync::Arc;

        struct TestPin;
        impl GuestMemoryPin for TestPin {}

        struct SlicePinner {
            base: usize,
            len: usize,
        }
        impl GuestMemoryPinner for SlicePinner {
            fn pin_readable(&self, address: usize, len: usize) -> Option<Box<dyn GuestMemoryPin>> {
                let end = address.checked_add(len)?;
                if address >= self.base && end <= self.base + self.len {
                    Some(Box::new(TestPin))
                } else {
                    None
                }
            }
            fn pin_writable(&self, address: usize, len: usize) -> Option<Box<dyn GuestMemoryPin>> {
                self.pin_readable(address, len)
            }
        }

        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let buffer_addrs = Arc::new(BufferAddressRegistry::default());
        let timeline = Arc::new(DeviceTimeline::new());
        let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
        let shadow_arena = Arc::new(
            ShadowArenaOwner::new(
                Arc::clone(&host),
                Arc::clone(&buffer_addrs),
                Arc::clone(&reaper),
            )
            .with_device_timeline(Arc::clone(&timeline)),
        );

        // Allocate a 4 KiB live guest slab buffer in process memory:
        // - [0..1024)    is `RangeOwner::Guest` (CPU-written TLAS box32 + InstanceNode + boundary sentinel)
        // - [1024..2048) is `RangeOwner::Shadow` (GPU-written BLAS box16 + valid Triangle leaf; guest RAM left zeroed)
        let mut guest_mem = vec![0u8; 4096];
        let slab_va = guest_mem.as_ptr() as u64;
        let slab_len = guest_mem.len() as u64;
        let unit = [-10.0, -10.0, -10.0, 10.0, 10.0, 10.0];
        let blas_off = 1024u64;
        let blas_va = slab_va + blas_off;

        // Guest-written TLAS at [0..256)
        guest_mem[0..128].copy_from_slice(&make_box32([
            (encode_ptr(2, 6), unit), // InstanceNode @ +128
            (u32::MAX, [0.0; 6]),
            (u32::MAX, [0.0; 6]),
            (u32::MAX, [0.0; 6]),
        ]));
        guest_mem[128..256].copy_from_slice(&make_instance_node(identity_3x4(), 0xFF, blas_va));
        // Distinct sentinel bytes right before the Guest/Shadow boundary [992..1024).
        guest_mem[992..1024].fill(0xA5);

        let slab_buf = host
            .create_buffer(
                &BufferDesc::new(
                    slab_len,
                    BufferUsage {
                        shader_read: true,
                        unordered_access: true,
                        copy_source: true,
                        copy_dest: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Upload),
            )
            .expect("create slab buffer");
        buffer_addrs.insert(slab_va, slab_len, slab_buf);

        // Lazily create shadow entry (starts 100% `RangeOwner::Guest`).
        let outcome = shadow_arena
            .ensure_shadow(slab_buf)
            .expect("ensure shadow entry");
        let chunk_buf = outcome.entry.chunks[0].buffer_id;

        // Populate GPU-only shadow chunk at [1024..1152) with BLAS box16 + valid triangle via Copy.
        let mut blas_bytes = vec![0u8; 128];
        blas_bytes[0..64].copy_from_slice(&make_box16([
            (encode_ptr(1, 0), unit), // Triangle leaf @ +64 relative to blas_va
            (u32::MAX, [0.0; 6]),
            (u32::MAX, [0.0; 6]),
            (u32::MAX, [0.0; 6]),
        ]));
        blas_bytes[64..128].copy_from_slice(&make_triangle_node(
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ));
        let upload = host
            .create_buffer(
                &BufferDesc::new(
                    blas_bytes.len() as u64,
                    BufferUsage {
                        copy_source: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Upload),
            )
            .expect("create upload staging");
        {
            let mut mapped = host
                .map_buffer(upload, 0, blas_bytes.len() as u64)
                .expect("map upload");
            mapped.write(0, &blas_bytes).expect("write upload");
            host.unmap_buffer(mapped);
        }
        let copy_cmd = host
            .create_command_list(CommandListKind::Copy)
            .expect("copy cmd");
        let fence = host.create_fence(0).expect("fence");
        host.begin_command_list(copy_cmd).expect("begin");
        host.copy_buffer(
            copy_cmd,
            &BufferCopy::new(
                BufferRange::new(upload, 0, blas_bytes.len() as u64),
                chunk_buf,
                blas_off,
            ),
        )
        .expect("copy into shadow chunk");
        host.end_command_list(copy_cmd).expect("end");
        let cmds = [copy_cmd];
        host.submit(&SubmitDesc::new(&cmds).signalling(fence, 1))
            .expect("submit shadow fill");
        host.wait_fence(fence, 1, None).expect("wait shadow fill");
        host.destroy_fence(fence);
        host.destroy_command_list(copy_cmd);
        host.destroy_buffer(upload);

        // Promote ONLY [1024..2048) to `RangeOwner::Shadow`; [0..1024) remains `RangeOwner::Guest`.
        shadow_arena.record_gpu_written_range(slab_buf, blas_off, 1024);

        let pinner = SlicePinner {
            base: guest_mem.as_ptr() as usize,
            len: guest_mem.len(),
        };
        let slab_base_usize = guest_mem.as_ptr() as usize;
        let slab_len_usize = guest_mem.len();
        let va_query: VirtualAllocationQueryCallback = Arc::new(move |va: usize| {
            if va >= slab_base_usize && va < slab_base_usize + slab_len_usize {
                Some(GuestVirtualAllocation {
                    allocation_base: slab_base_usize,
                    allocation_size: slab_len_usize,
                    region_base: slab_base_usize,
                    region_size: slab_len_usize,
                    committed: true,
                    protection: 0x04, // PAGE_READWRITE
                    is_physical: false,
                })
            } else {
                None
            }
        });

        let mut reader = SubmitBvhGuestReader::new(
            &*host,
            &buffer_addrs,
            Some(&shadow_arena),
            Some(&timeline),
            Some(&va_query),
            Some(&pinner),
        );

        // 1. Single read straddling the Guest ([992..1024)) / Shadow ([1024..1056)) boundary must
        //    stitch live guest RAM bytes for the Guest sub-span and S_shadow bytes for the Shadow
        //    sub-span.
        let mut mixed = [0u8; 64];
        assert!(reader.read_bytes(slab_va + 992, &mut mixed));
        assert_eq!(&mixed[..32], &[0xA5u8; 32]);
        assert_eq!(&mixed[32..64], &blas_bytes[..32]);

        // 2. Full 4-stage walk starting at Guest-owned TLAS -> Guest-owned InstanceNode ->
        //    Shadow-owned BLAS -> Shadow-owned Triangle leaf on the same shadowed slab!
        let snap = walk_tlas_to_triangles(&[slab_va], &mut reader);
        assert_eq!(snap.tlas_roots_inspected, 1);
        assert_eq!(snap.tlas_root_zeroed, 0);
        assert_eq!(snap.tlas_box32_nodes, 1);
        assert_eq!(snap.instance_nodes_inspected, 1);
        assert_eq!(snap.unique_blas_reached, 1);
        assert_eq!(snap.blas_reachable_tri_nodes, 1);

        // 3. Without a memory pinner, Guest-owned sub-ranges fail closed while Shadow-owned
        //    sub-ranges still read from `S_shadow`.
        let mut no_pinner_reader = SubmitBvhGuestReader::new(
            &*host,
            &buffer_addrs,
            Some(&shadow_arena),
            Some(&timeline),
            Some(&va_query),
            None,
        );
        let mut guest_buf = [0u8; 64];
        assert!(!no_pinner_reader.read_bytes(slab_va, &mut guest_buf));
        let mut shadow_buf = [0u8; 64];
        assert!(no_pinner_reader.read_bytes(blas_va, &mut shadow_buf));
        assert_eq!(&shadow_buf[..], &blas_bytes[..64]);

        buffer_addrs.remove_by_id(slab_buf);
        shadow_arena.retire_all_for_device_drop();
        reaper.drain_live(&*host);
        host.destroy_buffer(slab_buf);
    }

    #[test]
    fn tlas_builder_overlap_counts_overlapping_and_outside_roots() {
        let _guard = GLOBAL_BVH_VALIDATION_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        begin_bvh_validation_session();

        let host = gantry_host_api::mock::MockHost::new();
        let slab_size = 64 * 1024u64;
        let slab_buf = host
            .create_buffer(
                &BufferDesc::new(
                    slab_size,
                    BufferUsage {
                        copy_source: true,
                        copy_dest: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Device),
            )
            .unwrap();
        let chunk_buf = host
            .create_buffer(
                &BufferDesc::new(
                    slab_size,
                    BufferUsage {
                        copy_source: true,
                        copy_dest: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Device),
            )
            .unwrap();
        let buffer_addrs = crate::cmdlist::BufferAddressRegistry::default();
        let slab_va = 0x7_8000_0000u64;
        buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);

        let builder_sub = MutatingShadowSubrange {
            slab_id: slab_buf,
            entry_id: 1,
            chunk_buffer_id: chunk_buf,
            slab_offset: 4096,
            chunk_offset: 4096,
            len: 4096,
            allocation_len: 16 * 1024,
        };
        let roots = [
            slab_va + 8192,  // inside [4096, 20480) via allocation_len
            slab_va + 32768, // outside builder range in same slab
            0x7_9000_0000,   // unmapped VA
            slab_va + 8192,  // duplicate ignored
            0,               // null ignored
        ];

        let delta = record_tlas_builder_overlap(&buffer_addrs, &[builder_sub], &roots);
        assert_eq!(delta.tlas_roots_overlapping_builder_uavs, 1);
        assert_eq!(delta.tlas_roots_outside_builder_uavs, 2);
        assert_eq!(snapshot_tlas_builder_overlap(), delta);

        begin_bvh_validation_session();
        assert_eq!(
            snapshot_tlas_builder_overlap(),
            TlasBuilderOverlapSnapshot::default()
        );
        host.destroy_buffer(chunk_buf);
        host.destroy_buffer(slab_buf);
    }

    #[test]
    fn tlas_builder_overlap_tracks_cross_submit_builder_ranges() {
        let _guard = GLOBAL_BVH_VALIDATION_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        begin_bvh_validation_session();

        let host = gantry_host_api::mock::MockHost::new();
        let slab_size = 64 * 1024u64;
        let slab_buf = host
            .create_buffer(
                &BufferDesc::new(
                    slab_size,
                    BufferUsage {
                        copy_source: true,
                        copy_dest: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Device),
            )
            .unwrap();
        let chunk_buf = host
            .create_buffer(
                &BufferDesc::new(
                    slab_size,
                    BufferUsage {
                        copy_source: true,
                        copy_dest: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Device),
            )
            .unwrap();
        let buffer_addrs = std::sync::Arc::new(crate::cmdlist::BufferAddressRegistry::default());
        let slab_va = 0x7_8100_0000u64;
        buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);

        // Submission 1: builder dispatch writes [4096, 20480), no traversal roots in this submit.
        let builder_sub = MutatingShadowSubrange {
            slab_id: slab_buf,
            entry_id: 1,
            chunk_buffer_id: chunk_buf,
            slab_offset: 4096,
            chunk_offset: 4096,
            len: 4096,
            allocation_len: 16 * 1024,
        };
        record_recent_builder_subranges(&buffer_addrs, &[builder_sub]);
        // Duplicate insert must not inflate count.
        record_recent_builder_subranges(&buffer_addrs, &[builder_sub]);
        assert_eq!(
            count_effective_builder_subranges_for_test(&buffer_addrs, &[]),
            1
        );

        // Submission 2: traversal dispatch has empty same-submit `builder_subs` and checks a root
        // inside submission 1's builder UAV range plus one root outside it.
        let roots = [slab_va + 8192, slab_va + 32768];
        let delta = record_tlas_builder_overlap_for_device(&buffer_addrs, &[], &roots);
        assert_eq!(delta.tlas_roots_overlapping_builder_uavs, 1);
        assert_eq!(delta.tlas_roots_outside_builder_uavs, 1);
        assert_eq!(snapshot_tlas_builder_overlap(), delta);

        // Dropping a second device's BufferAddressRegistry automatically prunes its entries.
        let dropped_addrs = std::sync::Arc::new(crate::cmdlist::BufferAddressRegistry::default());
        dropped_addrs.insert_uma_slab(0x7_8200_0000, slab_size, slab_buf);
        record_recent_builder_subranges(&dropped_addrs, &[builder_sub]);
        assert_eq!(
            count_effective_builder_subranges_for_test(&buffer_addrs, &[]),
            1,
            "second device ranges must never alias into the first device"
        );
        drop(dropped_addrs);
        assert_eq!(
            count_effective_builder_subranges_for_test(&buffer_addrs, &[]),
            1
        );
        assert_eq!(recent_builder_ranges().lock().unwrap().len(), 1);
        assert!(
            recent_builder_ranges()
                .lock()
                .unwrap()
                .iter()
                .all(|r| r.owner.strong_count() > 0)
        );

        begin_bvh_validation_session();
        assert_eq!(
            count_effective_builder_subranges_for_test(&buffer_addrs, &[]),
            0
        );
        assert_eq!(
            snapshot_tlas_builder_overlap(),
            TlasBuilderOverlapSnapshot::default()
        );
        host.destroy_buffer(chunk_buf);
        host.destroy_buffer(slab_buf);
    }

    #[test]
    fn tlas_builder_overlap_retains_over_16_rt_builder_subranges_after_non_rt_subranges() {
        use crate::cmdlist::shadow_arena::push_or_merge_mutating_subrange;
        use crate::cmdlist::{BufferAddressRegistry, ShadowArenaOwner};
        use crate::resource::{DeferredBufferReaper, DeviceTimeline};
        use std::sync::Arc;

        let _milestone_guard = crate::device::tests::GPU_MILESTONE_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let _guard = GLOBAL_BVH_VALIDATION_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        begin_bvh_validation_session();

        let host: Arc<dyn HostGpu> = Arc::new(gantry_host_api::mock::MockHost::new());
        let buffer_addrs = Arc::new(BufferAddressRegistry::default());
        let timeline = Arc::new(DeviceTimeline::new());
        let reaper = Arc::new(DeferredBufferReaper::with_timeline(Arc::clone(&timeline)));
        let shadow_arena = Arc::new(
            ShadowArenaOwner::new(
                Arc::clone(&host),
                Arc::clone(&buffer_addrs),
                Arc::clone(&reaper),
            )
            .with_device_timeline(Arc::clone(&timeline)),
        );

        let slab_size = 512 * 1024u64;
        let slab_buf = host
            .create_buffer(
                &BufferDesc::new(
                    slab_size,
                    BufferUsage {
                        shader_read: true,
                        unordered_access: true,
                        copy_source: true,
                        copy_dest: true,
                        ..BufferUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Upload),
            )
            .expect("create slab");
        let slab_bda = host.buffer_address(slab_buf).expect("slab bda");
        let slab_va = 0x7_9000_0000u64;
        buffer_addrs.insert_uma_slab(slab_va, slab_size, slab_buf);
        shadow_arena.ensure_shadow(slab_buf).expect("ensure shadow");

        // Fill general mutating subrange list with 16 non-RT dispatches (hitting the 16 cap).
        let mut non_rt_subs = Vec::new();
        for i in 0..(MAX_RECORDED_MUTATING_SHADOW_SUBRANGES as u64) {
            if let Some(sub) =
                shadow_arena.record_and_resolve_mutating_subrange(slab_buf, slab_bda + i * 256, 64)
            {
                push_or_merge_mutating_subrange(&mut non_rt_subs, sub);
            }
        }
        assert_eq!(non_rt_subs.len(), MAX_RECORDED_MUTATING_SHADOW_SUBRANGES);

        // Record 40 disjoint `rt_va_builder` subranges well beyond index 16.
        for i in 0..40u64 {
            let off = 16 * 1024 + i * 8192;
            shadow_arena.record_rt_builder_host_range(slab_buf, slab_bda + off, 1024);
        }

        let (rt_subs, rt_dropped) = shadow_arena.snapshot_rt_builder_subranges();
        assert_eq!(rt_subs.len(), 40);
        assert_eq!(rt_dropped, 0);

        // TLAS root inside `rt_va_builder` subrange #35 must report overlap == 1 instead of
        // silently missing due to the 16-entry readback sampling cap!
        let target_root = slab_va + 16 * 1024 + 35 * 8192 + 128;
        record_recent_builder_subranges_from_rt_builder(&buffer_addrs, &rt_subs);
        let delta = record_tlas_builder_overlap_with_rt_builders(
            &buffer_addrs,
            &non_rt_subs,
            &rt_subs,
            rt_dropped,
            &[target_root],
        );
        assert_eq!(delta.tlas_roots_overlapping_builder_uavs, 1);
        assert_eq!(delta.tlas_roots_outside_builder_uavs, 0);

        buffer_addrs.remove_by_id(slab_buf);
        shadow_arena.retire_all_for_device_drop();
        reaper.drain_live(&*host);
        host.destroy_buffer(slab_buf);
    }

    #[test]
    fn tlas_hex_dump_formats_32_words_respects_one_shot_resets_and_skips_when_disabled() {
        let _guard = GLOBAL_BVH_VALIDATION_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        begin_bvh_validation_session();

        let buffer_addrs = std::sync::Arc::new(crate::cmdlist::BufferAddressRegistry::default());
        let mut reader = MapGuestReader::new();
        let unit = [-10.0, -10.0, -10.0, 10.0, 10.0, 10.0];
        let tlas_va = 0xA_1234_5640u64;
        let blas_va = 0xB_0000_0000u64;
        let mut tlas = vec![0u8; 512];
        tlas[0..128].copy_from_slice(&make_box32([
            (encode_ptr(2, 6), unit), // InstanceNode @ +128
            (u32::MAX, [0.0; 6]),
            (u32::MAX, [0.0; 6]),
            (u32::MAX, [0.0; 6]),
        ]));
        tlas[128..256].copy_from_slice(&make_instance_node(identity_3x4(), 0xFF, blas_va));
        reader.insert(tlas_va, tlas);
        record_traversal_root_origin(tlas_va, TraversalRootOrigin::TableRtas);
        // First origin wins.
        record_traversal_root_origin(tlas_va, TraversalRootOrigin::RootSrv);
        assert_eq!(
            lookup_traversal_root_origin(tlas_va),
            Some(TraversalRootOrigin::TableRtas)
        );

        // Disabled -> zero dump lines and must NOT consume the one-shot guard.
        let (_snap_off, lines_off) = try_collect_tlas_hex_dumps(
            false,
            Some(&buffer_addrs),
            &buffer_addrs,
            None,
            &[],
            &[],
            &[tlas_va],
            &mut reader,
        );
        assert!(lines_off.is_empty());

        // First enabled call -> emits 1 root dump + 1 tag-6 instance dump, each with 32 hex words.
        let (_snap_on, lines_on) = try_collect_tlas_hex_dumps(
            true,
            Some(&buffer_addrs),
            &buffer_addrs,
            None,
            &[],
            &[],
            &[tlas_va],
            &mut reader,
        );
        assert_eq!(lines_on.len(), 2);
        assert!(
            lines_on[0].starts_with(
                "[nyxia-rt-validate] tlas_root_dump phase=first traversal_dispatches="
            )
        );
        assert!(lines_on[0].contains(
            " same_batch_builder_writes=false idx=0 origin=table_rtas pso_hash=unknown class=box32 va_aligned64=true va_low12=0x640 overlap=false mapped=true shadow=false words32=["
        ));
        assert!(
            !lines_on[0].contains("a12345640"),
            "must never log raw guest VA"
        );
        assert_eq!(
            lines_on[0].matches("0x").count(),
            33, // 1 for va_low12 + 32 words
        );
        assert!(lines_on[1].starts_with(
            "[nyxia-rt-validate] tlas_instance_dump phase=first idx=0 tag=6 mapped=true words32=["
        ));
        assert_eq!(lines_on[1].matches("0x").count(), 32);

        // Second enabled call -> one-shot guard suppresses further dumps.
        let (_snap_dup, lines_dup) = try_collect_tlas_hex_dumps(
            true,
            Some(&buffer_addrs),
            &buffer_addrs,
            None,
            &[],
            &[],
            &[tlas_va],
            &mut reader,
        );
        assert!(lines_dup.is_empty());

        // Session reset clears both the one-shot guard and recorded origins.
        begin_bvh_validation_session();
        assert_eq!(lookup_traversal_root_origin(tlas_va), None);
        let (_snap_after_reset, lines_after_reset) = try_collect_tlas_hex_dumps(
            true,
            Some(&buffer_addrs),
            &buffer_addrs,
            None,
            &[],
            &[],
            &[tlas_va],
            &mut reader,
        );
        assert_eq!(lines_after_reset.len(), 2);
        assert!(lines_after_reset[0].contains("origin=unknown"));
    }

    #[test]
    fn header_with_word0_six_is_not_read_as_an_instance_parent() {
        // Sampled headers start with 6, which decodes as a tag-6 child at granule 0: read as a
        // box node, the header itself became an instance node.
        let mut header = [0u8; 128];
        write_u32(&mut header, 0x00, 6);
        write_u32(&mut header, 0x04, 3);
        write_u32(&mut header, 0x08, 12);
        for (word, bound) in [-1.0f32, -2.0, -3.0, 1.0, 2.0, 3.0].into_iter().enumerate() {
            write_u32(&mut header, 0x10 + word * 4, bound.to_bits());
        }
        write_u32(&mut header, 0x28, 0x200);
        assert!(classify_direct_root(&header).is_none());

        let va = 0x3_4000_0000u64;
        let mut reader = MapGuestReader::new();
        reader.insert(va, header.to_vec());
        let snap = walk_tlas_to_triangles(&[va], &mut reader);
        assert_eq!(snap.tlas_root_header, 1);
        assert_eq!(snap.tlas_box32_nodes + snap.tlas_box16_nodes, 0);
        assert_eq!(snap.instance_nodes_inspected, 0);
        assert_eq!(snap.tlas_child_tag_counts, [0; 8]);
        assert_eq!(snap.tlas_box_inverted_aabb, 0);

        // The mutated-subrange validator keeps headers out of its pointer counts too.
        let sub = validate_bvh_subrange(&[0u8; 128], &header);
        assert_eq!(sub.header_subranges, 1);
        assert_eq!(
            sub.box16_child_ptrs + sub.box32_child_ptrs + sub.tri_child_ptrs,
            0
        );
        assert_eq!(sub.invalid_child_ptrs, 0);
    }

    #[test]
    fn root_candidates_are_labelled_bounded_and_deduplicated() {
        let mut header = [0u8; 128];
        write_u32(&mut header, 0x00, 6);
        write_u32(&mut header, 0x04, (0x5000u32 >> 3) | 5); // tagged box32 at +0x5000
        write_u32(&mut header, 0x28, 0x200); // aligned offset
        write_u32(&mut header, 0x30, 0x80); // same as base + 0x80
        write_u32(&mut header, 0x40, 0x1000); // the field at +0x40
        let found = root_candidates(&header);
        let named: Vec<(&str, u64)> = found.iter().map(|(s, o)| (s.as_str(), *o)).collect();
        assert_eq!(
            named,
            [
                ("base_0x80", 0x80),
                ("w1_tagged", 0x5000),
                ("w16_offset", 0x1000),
                ("w10_offset", 0x200),
                ("base_0x100", 0x100),
            ]
        );
        for word in 17..32 {
            write_u32(&mut header, word * 4, (word as u32) * 0x400);
        }
        assert_eq!(root_candidates(&header).len(), MAX_ROOT_CANDIDATES);
    }

    #[test]
    fn ray_root_lines_hold_the_header_and_the_entry_node_without_addresses() {
        let mut reader = MapGuestReader::new();
        let base = 0xA_1234_5000u64;
        let mut region = vec![0u8; 0x100];
        write_u32(&mut region, 0x40, 0x0000_0777);
        write_u32(&mut region, 0x80, 0x0000_0abc);
        reader.insert(base, region);
        let context = DumpContext {
            phase: "capture",
            traversal_dispatches: 3,
            same_batch_builder_writes: false,
        };
        let roots = [
            super::super::bvh_rays::RayRoot {
                top: true,
                base,
                node: base + 0x80,
            },
            super::super::bvh_rays::RayRoot {
                top: false,
                base: 0xB_0000_0000,
                node: 0xB_0000_0040,
            },
        ];
        let lines = format_ray_root_lines(&context, &roots, &mut reader);
        assert_eq!(lines.len(), 2);
        assert!(lines[0].starts_with(
            "[nyxia-rt-validate] ray_root_dump phase=capture traversal_dispatches=3 idx=0 level=top base_low12=0x000 header_mapped=true words0_23=[0x00000000, "
        ));
        assert!(lines[0].contains("0x00000777"));
        assert!(lines[0].contains(" node_offset=128 node_mapped=true words32=[0x00000abc, "));
        assert!(lines[1].contains(" level=bottom "));
        assert!(lines[1].contains(" header_mapped=false "));
        assert!(!lines[0].contains("a12345000"));
        let none = format_ray_root_lines(&context, &[], &mut reader);
        assert!(none[0].ends_with(" none=no_sampled_rays"));
    }

    #[test]
    fn header_root_dumps_candidates_once_and_again_when_a_capture_asks() {
        let _guard = GLOBAL_BVH_VALIDATION_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        begin_bvh_validation_session();

        let buffer_addrs = std::sync::Arc::new(crate::cmdlist::BufferAddressRegistry::default());
        let mut reader = MapGuestReader::new();
        let unit = [-10.0, -10.0, -10.0, 10.0, 10.0, 10.0];
        let root_va = 0xA_3456_7840u64;
        // A header, a box32 at +0x80 with an instance child at +0x100 and a zeroed child at +0x180.
        let mut region = vec![0u8; 0x200];
        write_u32(&mut region, 0x00, 6);
        region[0x80..0x100].copy_from_slice(&make_box32([
            (encode_ptr(4, 6), unit),
            (encode_ptr(6, 5), unit),
            (u32::MAX, [0.0; 6]),
            (0, [0.0; 6]),
        ]));
        region[0x100..0x180].copy_from_slice(&make_instance_node(identity_3x4(), 0xFF, 0));
        reader.insert(root_va, region);
        record_traversal_root_origin(root_va, TraversalRootOrigin::RootSrv);
        record_traversal_root_pso(root_va, [0xAB; 32]);

        let collect = |reader: &mut MapGuestReader| {
            try_collect_tlas_hex_dumps(
                true,
                Some(&buffer_addrs),
                &buffer_addrs,
                None,
                &[],
                &[],
                &[root_va],
                reader,
            )
        };
        let (snap, lines) = collect(&mut reader);
        assert_eq!(snap.tlas_root_header, 1);
        assert_eq!(
            snap.instance_nodes_inspected, 0,
            "candidates enter no statistic"
        );
        assert!(
            lines[0].contains(" idx=0 origin=root_srv pso_hash=abababababababab class=header ")
        );
        assert!(lines[0].starts_with("[nyxia-rt-validate] tlas_root_dump phase=first "));
        let candidate = lines
            .iter()
            .find(|l| l.contains("source=base_0x80 "))
            .expect("base + 0x80 is always a candidate");
        assert!(
            candidate.starts_with(
                "[nyxia-rt-validate] root_candidate label=candidate phase=first level=tlas idx=0 source=base_0x80 rel_off=0x80 class=box32 mapped=true shadow=false children=[6:nonzero,5:zeroed,empty,zero_word] words32=["
            ),
            "{candidate}"
        );
        assert_eq!(
            lines
                .iter()
                .filter(|l| l.contains("root_candidate_instance label=candidate"))
                .count(),
            1
        );
        assert!(
            lines
                .iter()
                .any(|l| l.contains("source=base_0x100 rel_off=0x100 "))
        );
        assert!(
            lines
                .iter()
                .all(|l| !l.contains("a34567840") && !l.contains("a345678c0")),
            "dump lines must never log raw guest VAs"
        );

        assert!(collect(&mut reader).1.is_empty(), "one-shot");
        arm_capture_root_dump();
        let (_, captured) = collect(&mut reader);
        let (rays, captured): (Vec<_>, Vec<_>) = captured
            .into_iter()
            .partition(|l| l.contains(" ray_root_dump "));
        assert!(!rays.is_empty(), "a capture says what the rays walked");
        assert_eq!(captured.len(), lines.len());
        assert!(captured.iter().all(|l| l.contains(" phase=capture ")));
        assert!(!take_capture_root_dump_request(), "request was taken");
        assert!(collect(&mut reader).1.is_empty());

        // A request with diagnostics off stays pending for the capture's `not_taken` line.
        arm_capture_root_dump();
        let (_, off) = try_collect_tlas_hex_dumps(
            false,
            Some(&buffer_addrs),
            &buffer_addrs,
            None,
            &[],
            &[],
            &[root_va],
            &mut reader,
        );
        assert!(off.is_empty());
        assert!(take_capture_root_dump_request());
    }

    #[test]
    fn tagged_header_pointers_are_candidates_and_never_followed() {
        let mut header = [0u8; 128];
        let w12_word = ((0x28ec0u32 / 64) << 3) | 5;
        assert!(matches!(
            decode_tagged_box_ptr(w12_word),
            Some((0x28ec0, BoxNodeKind::Box32))
        ));
        assert!(matches!(
            decode_tagged_box_ptr(((0x100u32 / 64) << 3) | 4),
            Some((0x100, BoxNodeKind::Box16))
        ));
        assert!(decode_tagged_box_ptr(0).is_none()); // off == 0 rejected
        assert!(decode_tagged_box_ptr(0x28ec0).is_none()); // tag 0 rejected
        assert!(decode_tagged_box_ptr(((0x28ec0u32 / 64) << 3) | 6).is_none()); // tag 6 rejected
        assert!(
            decode_tagged_box_ptr((((MAX_BVH_HEADER_ROOT_OFFSET + 64) / 64) as u32) << 3 | 5)
                .is_none()
        );

        write_u32(&mut header, 0x30, w12_word);
        assert!(classify_direct_root(&header).is_none());
        assert!(
            root_candidates(&header)
                .iter()
                .any(|(source, off)| source == "w12_tagged" && *off == 0x28ec0)
        );
    }

    #[test]
    fn zeroed_and_unreadable_candidates_are_reported_as_such() {
        let _guard = GLOBAL_BVH_VALIDATION_TEST_LOCK
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        begin_bvh_validation_session();

        let buffer_addrs = std::sync::Arc::new(crate::cmdlist::BufferAddressRegistry::default());
        let mut reader = MapGuestReader::new();
        let tlas_va = 0xA_6000_0040u64;
        let mut tlas = vec![0u8; 0x200];
        write_u32(&mut tlas, 0x00, 6);
        write_u32(&mut tlas, 0x30, ((0x2000u32 / 64) << 3) | 5); // beyond the mapped region
        reader.insert(tlas_va, tlas);

        let (_snap, lines) = try_collect_tlas_hex_dumps(
            true,
            Some(&buffer_addrs),
            &buffer_addrs,
            None,
            &[],
            &[],
            &[tlas_va],
            &mut reader,
        );
        let line = |source: &str| {
            lines
                .iter()
                .find(|l| l.contains(&format!("source={source} ")))
                .unwrap_or_else(|| panic!("missing {source}: {lines:?}"))
        };
        assert!(line("base_0x80").contains(" class=zeroed mapped=true "));
        assert!(line("base_0x80").contains(" children=[] "));
        assert!(line("w12_tagged").contains(" rel_off=0x2000 class=unreadable mapped=false "));
    }

    #[test]
    fn zero_prefix_header_with_a_tagged_w1_is_not_a_direct_root() {
        // Zero w[0], w[2], w[3] with `w[1]` holding a tagged box32 pointer: structurally it could
        // pass for a box16 node, so the header rule has to reject it.
        let mut first_128 = [0u8; 128];
        write_u32(&mut first_128, 0x04, (1u32 << 3) | 5);
        assert!(classify_root_box_candidate(&first_128, 0) == Some(BoxNodeKind::Box16));
        assert!(classify_direct_root(&first_128).is_none());
    }
}
