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
//! - Ray/hit/miss traversal counters are intentionally out of scope here (tracked separately in
//!   `#1019`).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use gantry_host_api::HostGpu;
use gantry_host_api::command::{BufferCopy, BufferRange, CommandListKind, SubmitDesc};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass};
use gfx10_spv::spirv::BvhSpec;

use crate::cmdlist::{
    MAX_RECORDED_MUTATING_SHADOW_SUBRANGE_BYTES, MAX_RECORDED_MUTATING_SHADOW_SUBRANGES,
    MutatingShadowSubrange,
};

use super::config::RtControlState;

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

/// Reset the process-global BVH validation accumulator and advance the session epoch at the start
/// of a boot-probe or `--launch` session.
pub fn begin_bvh_validation_session() {
    let mut global = global_bvh_validation()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    global.epoch = global.epoch.wrapping_add(1).max(1);
    BVH_VALIDATION_EPOCH.store(global.epoch, Ordering::Release);
    global.accum = BvhValidationSnapshot::default();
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
            if host.submit(&submit).is_ok() && host.wait_fence(fence, 1, None).is_ok() {
                if let Ok(mut mapped) = host.map_buffer(staging, 0, total_bytes) {
                    for p in &recorded_ok {
                        let mut bytes = vec![0u8; p.len as usize];
                        if mapped.read(p.dst_offset, &mut bytes).is_ok() {
                            out[p.idx] = Some(bytes);
                        }
                    }
                    host.unmap_buffer(mapped);
                }
            } else {
                // Ensure the submitted copy cmdlist is quiescent before destroying its handles.
                let _ = host.wait_idle();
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
}
