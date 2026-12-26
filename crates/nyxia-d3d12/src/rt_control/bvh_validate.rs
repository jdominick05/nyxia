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
    /// target node bytes fit completely within the readback slice.
    pub valid_child_ptrs: u64,
    /// Total non-empty child pointers that are out of bounds, overflow, or carry an unsupported
    /// tag (`6` or `7`, since `rdna2_public_spec()` has no instance node type).
    pub invalid_child_ptrs: u64,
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
            && self.invalid_child_ptrs == 0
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
        self.invalid_child_ptrs = self
            .invalid_child_ptrs
            .saturating_add(other.invalid_child_ptrs);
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
            invalid_child_ptrs: self
                .invalid_child_ptrs
                .saturating_sub(baseline.invalid_child_ptrs),
        }
    }
}

/// Pure validator over a pre/post byte snapshot of one bounded shadow subrange using
/// [`BvhSpec::rdna2_public_spec()`].
///
/// Treats granule `0` as a candidate root box node (`box16` / `box32`, both with child pointer
/// offsets `[0, 4, 8, 12]` in `rdna2_public_spec()`) and walks reachable box children via a
/// cycle-safe visited-granule set without recursing into triangle payloads or assuming any
/// undocumented BVH header layout:
///
/// - Completely zeroed nodes (including an all-zero buffer) are skipped so `0x0000_0000` words are
///   not miscounted as triangle pointers.
/// - `empty_child == u32::MAX` is counted as neither valid nor invalid.
/// - Pointer tags `6` and `7` (no instance node type in `rdna2_public_spec()`) are counted as
///   `invalid_child_ptrs`.
/// - Pointers whose decoded target node `[byte_offset, byte_offset + node_size)` overflows or
///   extends past `after.len()` are counted as `invalid_child_ptrs`.
#[must_use]
pub fn validate_bvh_subrange(before: &[u8], after: &[u8]) -> BvhValidationSnapshot {
    let spec = BvhSpec::rdna2_public_spec();
    let granule = spec.granule_bytes.unwrap_or(64) as usize;
    let type_mask = spec.type_mask.unwrap_or(0x7);
    let type_shift = spec.type_shift.unwrap_or(0);
    let box16_type = spec.box16_node_type.unwrap_or(4);
    let box32_type = spec.box_node_type.unwrap_or(5);
    let tri_type = spec.tri_node_type.unwrap_or(0);
    let index_shift = spec.index_shift.unwrap_or(3);
    let empty_child = spec.empty_child.unwrap_or(u32::MAX);
    let box16_size = spec.box16_size.unwrap_or(64) as usize;
    let box32_size = spec.box_size.unwrap_or(128) as usize;
    let tri_size = spec.tri_size.unwrap_or(64) as usize;
    let box16_child_offsets = spec.box16_child_offsets.unwrap_or([0, 4, 8, 12]);
    let box32_child_offsets = spec.box_child_offsets.unwrap_or([0, 4, 8, 12]);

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
            if ptr == empty_child {
                continue;
            }
            let tag = (ptr >> type_shift) & type_mask;
            let gran_idx = (ptr >> index_shift) as usize;
            let target_off = gran_idx.checked_mul(granule);
            if tag == box16_type {
                snap.box16_child_ptrs = snap.box16_child_ptrs.saturating_add(1);
                if let Some(off) = target_off
                    && let Some(end) = off.checked_add(box16_size)
                    && end <= after.len()
                {
                    snap.valid_child_ptrs = snap.valid_child_ptrs.saturating_add(1);
                    if gran_idx < visited.len() && !visited[gran_idx] {
                        visited[gran_idx] = true;
                        worklist.push((off, box16_child_offsets, box16_size));
                    }
                } else {
                    snap.invalid_child_ptrs = snap.invalid_child_ptrs.saturating_add(1);
                }
            } else if tag == box32_type {
                snap.box32_child_ptrs = snap.box32_child_ptrs.saturating_add(1);
                if let Some(off) = target_off
                    && let Some(end) = off.checked_add(box32_size)
                    && end <= after.len()
                {
                    snap.valid_child_ptrs = snap.valid_child_ptrs.saturating_add(1);
                    if gran_idx < visited.len() && !visited[gran_idx] {
                        visited[gran_idx] = true;
                        worklist.push((off, box32_child_offsets, box32_size));
                    }
                } else {
                    snap.invalid_child_ptrs = snap.invalid_child_ptrs.saturating_add(1);
                }
            } else if tag >= tri_type && tag <= tri_type.saturating_add(3) {
                snap.tri_child_ptrs = snap.tri_child_ptrs.saturating_add(1);
                if let Some(off) = target_off
                    && let Some(end) = off.checked_add(tri_size)
                    && end <= after.len()
                {
                    snap.valid_child_ptrs = snap.valid_child_ptrs.saturating_add(1);
                } else {
                    snap.invalid_child_ptrs = snap.invalid_child_ptrs.saturating_add(1);
                }
            } else {
                // `rdna2_public_spec()` has no instance node type: tags 6/7 (or any other tag)
                // count as invalid child pointers.
                snap.invalid_child_ptrs = snap.invalid_child_ptrs.saturating_add(1);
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

/// Read back up to [`MAX_RECORDED_MUTATING_SHADOW_SUBRANGES`] bounded shadow subranges via a
/// temporary `MemoryClass::Readback` staging buffer, `copy_buffer`, and fence wait (mirroring
/// `frame_inspect/finalize.rs`).
///
/// Strictly read-only: never writes to or modifies any shadow chunk or guest slab buffer. Returns
/// one `Option<Vec<u8>>` per input subrange (`None` on any readback failure so callers count the
/// subrange as `subranges_unchecked` cleanly without failing or guessing).
pub(crate) fn read_shadow_subranges(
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

/// Validate paired pre/post shadow subrange readbacks and record the aggregate result into both
/// `rt_control` and the process-global accumulator.
pub(crate) fn validate_and_record_subranges(
    rt_control: &RtControlState,
    before: &[Option<Vec<u8>>],
    after: &[Option<Vec<u8>>],
) -> BvhValidationSnapshot {
    let len = before.len().max(after.len());
    let mut total = BvhValidationSnapshot::default();
    for i in 0..len {
        match (
            before.get(i).and_then(Option::as_deref),
            after.get(i).and_then(Option::as_deref),
        ) {
            (Some(b), Some(a)) => {
                let single = validate_bvh_subrange(b, a);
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
        assert_eq!(snap.invalid_child_ptrs, 0);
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
        assert_eq!(snap.invalid_child_ptrs, 3);
        assert_eq!(snap.populated_granules, 1);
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
