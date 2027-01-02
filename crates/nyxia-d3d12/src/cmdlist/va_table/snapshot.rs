//! CPU snapshot builder flattening [`BufferAddressRegistry`] into a sorted, strictly
//! non-overlapping GPU [`VaTableEntry`] array with LIFO priority, placed-extent clamping,
//! `UpdatePageMappingsX` sparse remap splitting, and `max_buffer_bytes` chunk clamping.

use std::collections::{BinaryHeap, HashMap};
use std::time::Instant;

use gantry_host_api::{BufferId, HostGpu};

use super::{
    VA_ENTRY_FLAG_CHUNK_SPLIT, VA_ENTRY_FLAG_PLACED_CLAMPED, VA_ENTRY_FLAG_SPARSE_ALIAS,
    VA_ENTRY_FLAG_UMA_SLAB, VA_ENTRY_FLAG_WRITE_PROTECTED, VA_TABLE_ENTRY_STRIDE_BYTES,
    VaTableEntry, sentinel_load_bda, sentinel_store_bda,
};
use crate::cmdlist::uma::{
    BufferAddressRegistry, BufferAddressRegistryTelemetry, RawBackingEntry, RawPlacedExtent,
    RawSparseAlias,
};
use crate::exports::{BackingAlias, BackingAliasResolver};

/// Xbox `UpdatePageMappingsX` page granularity (64 KiB) used when probing a
/// [`BackingAliasResolver`] across a `NonContiguousOrUnmapped` span.
const SPARSE_PROBE_PAGE_BYTES: u64 = 64 * 1024;

/// Maximum number of 64 KiB pages probed in a single `NonContiguousOrUnmapped` fallback scan so
/// an adversarial giant entry cannot stall CPU snapshot building when `apply_page_mapping_ops`
/// was not used.
const MAX_FALLBACK_RESOLVER_PROBE_PAGES: u64 = 65_536;

/// Result of translating `[guest_va .. guest_va + access_bytes)` against a [`VaTableSnapshot`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VaLookupResult {
    /// Exact hit strictly within one interval (`offset + access_bytes <= entry.byte_len`).
    Hit {
        /// Exact translated host Vulkan `VkDeviceAddress` (`entry.host_bda_start + offset`).
        host_bda: u64,
        /// Remaining valid bytes in this interval starting at `guest_va` (`>= access_bytes`).
        remaining_bytes: u64,
        /// Zero-based index of the matching [`VaTableEntry`].
        entry_index: usize,
        /// Provenance bitmask copied from [`VaTableEntry::flags`].
        flags: u64,
        /// Number of binary-search table probes performed.
        probes: u32,
    },
    /// Miss (empty table, zero VA, unmapped gap, or straddling access exceeding `remaining_bytes`).
    Miss {
        /// Number of binary-search table probes performed.
        probes: u32,
    },
}

/// Snapshot build metrics and promoted fragmentation telemetry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VaTableBuildStats {
    /// Raw live backing entries read from [`BufferAddressRegistry`].
    pub live_input_entries: usize,
    /// Final sorted, non-overlapping GPU [`VaTableEntry`] count emitted.
    pub emitted_entries: usize,
    /// Peak simultaneous LIFO overlap depth observed during sweep-line flattening.
    pub max_overlap_depth: usize,
    /// Input entries whose effective byte span exceeded `host.features().max_buffer_bytes`.
    pub entries_exceeding_max_buffer_bytes: usize,
    /// Emitted entries produced by splitting at `host.features().max_buffer_bytes` boundaries.
    pub chunk_split_count: usize,
    /// Live placed-buffer logical extents read from [`BufferAddressRegistry`].
    pub placed_extent_count: usize,
    /// Emitted entries clamped/marked by a live placed-buffer logical extent.
    pub placed_clamped_entries: usize,
    /// Active coalesced `UpdatePageMappingsX` sparse alias runs read from the registry.
    pub sparse_alias_run_count: usize,
    /// Emitted entries backed by a `UpdatePageMappingsX` / `BackingAliasResolver` sparse alias.
    pub sparse_aliased_entries: usize,
    /// GPU table payload byte size (`max(emitted_entries * 32, 32)`).
    pub table_byte_size: u64,
    /// CPU snapshot build wall time in nanoseconds.
    pub build_time_ns: u64,
    /// Promoted live/churn/remap counters captured from [`BufferAddressRegistry`].
    pub registry_telemetry: BufferAddressRegistryTelemetry,
}

/// Immutable, sorted, strictly non-overlapping CPU snapshot of the GPU VA->BDA table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VaTableSnapshot {
    /// Monotonic snapshot version assigned by the caller / owner.
    pub version: u64,
    /// `BufferAddressRegistry::mutation_generation()` at capture time.
    pub mutation_generation: u64,
    /// Effective `max_buffer_bytes` chunk boundary cap applied to every entry (`0` = unclamped).
    pub chunk_cap_bytes: u64,
    /// Sorted, strictly non-overlapping GPU translation entries.
    pub entries: Vec<VaTableEntry>,
    /// Build latency, overlap depth, chunk-split, sparse-remap, and churn telemetry.
    pub stats: VaTableBuildStats,
}

impl VaTableSnapshot {
    /// Serialize all entries into little-endian bytes for GPU upload.
    ///
    /// Returns a 32-byte zeroed dummy payload when `entries` is empty so GPU upload always creates
    /// a valid non-empty buffer with a non-zero device address.
    #[must_use]
    pub fn to_gpu_bytes(&self) -> Vec<u8> {
        if self.entries.is_empty() {
            return vec![0u8; VA_TABLE_ENTRY_STRIDE_BYTES as usize];
        }
        let mut bytes =
            Vec::with_capacity(self.entries.len() * VA_TABLE_ENTRY_STRIDE_BYTES as usize);
        for &entry in &self.entries {
            bytes.extend_from_slice(&entry.to_le_bytes());
        }
        bytes
    }

    /// Execute the exact GPU binary-search algorithm (upper-bound minus 1) against `self.entries`.
    ///
    /// Guarantees:
    /// - Zero unsafe guest pointer passthrough.
    /// - Overflow-safe straddling check (`offset < byte_len && access_bytes <= byte_len - offset`).
    /// - Deterministic probe count matching the SPIR-V compute lookup loop.
    #[must_use]
    pub fn lookup_guest_va(&self, guest_va: u64, access_bytes: u64) -> VaLookupResult {
        let n = self.entries.len();
        if n == 0 || guest_va == 0 || access_bytes == 0 {
            return VaLookupResult::Miss { probes: 0 };
        }
        let mut lo = 0usize;
        let mut hi = n;
        let mut probes = 0u32;
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            probes = probes.saturating_add(1);
            if self.entries[mid].guest_va_start <= guest_va {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo == 0 {
            return VaLookupResult::Miss { probes };
        }
        let idx = lo - 1;
        let entry = self.entries[idx];
        let offset = guest_va - entry.guest_va_start;
        if offset >= entry.byte_len {
            return VaLookupResult::Miss { probes };
        }
        let remaining_bytes = entry.byte_len - offset;
        if access_bytes > remaining_bytes {
            return VaLookupResult::Miss { probes };
        }
        let Some(host_bda) = entry.host_bda_start.checked_add(offset) else {
            return VaLookupResult::Miss { probes };
        };
        VaLookupResult::Hit {
            host_bda,
            remaining_bytes,
            entry_index: idx,
            flags: entry.flags,
            probes,
        }
    }

    /// Translate `guest_va` for a load or store of `access_bytes`, returning
    /// `(resolved_host_bda, is_hit, probes)` with misses — and writes (`is_write == true`)
    /// targeting a [`VA_ENTRY_FLAG_WRITE_PROTECTED`] entry — routed safely to the dedicated
    /// `zero_sentinel_bda` (loads) or `sink_sentinel_bda` (stores/atomics).
    #[must_use]
    pub fn lookup_or_sentinel(
        &self,
        guest_va: u64,
        access_bytes: u64,
        is_write: bool,
        zero_sentinel_bda: u64,
        sink_sentinel_bda: u64,
    ) -> (u64, bool, u32) {
        match self.lookup_guest_va(guest_va, access_bytes) {
            VaLookupResult::Hit {
                host_bda,
                flags,
                probes,
                ..
            } if !(is_write && (flags & VA_ENTRY_FLAG_WRITE_PROTECTED != 0)) => {
                (host_bda, true, probes)
            }
            VaLookupResult::Hit { probes, .. } | VaLookupResult::Miss { probes } => {
                let bda = if is_write {
                    sentinel_store_bda(sink_sentinel_bda, guest_va)
                } else {
                    sentinel_load_bda(zero_sentinel_bda, guest_va)
                };
                (bda, false, probes)
            }
        }
    }
}

/// Internal resolved interval prior to final chunk splitting.
#[derive(Clone, Copy, Debug)]
struct ResolvedPiece {
    guest_start: u64,
    guest_end: u64,
    host_bda_start: u64,
    flags: u64,
    /// Stable provenance key so adjacent pieces from the same backing/priority/placed-extent
    /// can coalesce without ever merging across distinct backing buffers or placed boundaries.
    coalesce_key: u64,
}

#[derive(Clone, Copy, Debug)]
struct WeightedInterval {
    priority: u64,
    start: u64,
    end: u64,
    host_bda_start: u64,
    flags: u64,
    coalesce_key: u64,
}

/// Flatten potentially overlapping intervals using an `O(N log N)` sweep-line with LIFO max-heap
/// priority (`priority` highest wins). Returns `(flattened_pieces, max_overlap_depth)`.
fn flatten_lifo_intervals(intervals: &[WeightedInterval]) -> (Vec<ResolvedPiece>, usize) {
    if intervals.is_empty() {
        return (Vec::new(), 0);
    }
    let mut coords = Vec::with_capacity(intervals.len() * 2);
    let mut by_start: Vec<(u64, usize)> = Vec::with_capacity(intervals.len());
    let mut by_end: Vec<(u64, usize)> = Vec::with_capacity(intervals.len());
    for (idx, iv) in intervals.iter().enumerate() {
        if iv.start < iv.end {
            coords.push(iv.start);
            coords.push(iv.end);
            by_start.push((iv.start, idx));
            by_end.push((iv.end, idx));
        }
    }
    if coords.len() < 2 {
        return (Vec::new(), 0);
    }
    coords.sort_unstable();
    coords.dedup();
    by_start.sort_unstable_by_key(|&(s, _)| s);
    by_end.sort_unstable_by_key(|&(e, _)| e);

    let mut heap: BinaryHeap<(u64, usize)> = BinaryHeap::with_capacity(by_start.len());
    let mut start_cursor = 0usize;
    let mut end_cursor = 0usize;
    let mut live_count = 0usize;
    let mut max_overlap = 0usize;
    let mut out: Vec<ResolvedPiece> = Vec::with_capacity(intervals.len());

    for win in coords.windows(2) {
        let x0 = win[0];
        let x1 = win[1];
        if x0 >= x1 {
            continue;
        }
        while end_cursor < by_end.len() && by_end[end_cursor].0 <= x0 {
            live_count = live_count.saturating_sub(1);
            end_cursor += 1;
        }
        while start_cursor < by_start.len() && by_start[start_cursor].0 <= x0 {
            let idx = by_start[start_cursor].1;
            heap.push((intervals[idx].priority, idx));
            live_count += 1;
            start_cursor += 1;
        }
        if live_count > max_overlap {
            max_overlap = live_count;
        }
        while let Some(&(_, top_idx)) = heap.peek() {
            if intervals[top_idx].end <= x0 {
                heap.pop();
            } else {
                break;
            }
        }
        let Some(&(_, winner_idx)) = heap.peek() else {
            continue;
        };
        let winner = intervals[winner_idx];
        let delta = x0 - winner.start;
        let Some(host_bda) = winner.host_bda_start.checked_add(delta) else {
            continue;
        };
        let seg_len = x1 - x0;
        if host_bda.checked_add(seg_len).is_none() {
            continue;
        }
        let can_merge = out.last().is_some_and(|prev| {
            prev.guest_end == x0
                && prev.coalesce_key == winner.coalesce_key
                && prev.flags == winner.flags
                && prev
                    .host_bda_start
                    .checked_add(prev.guest_end - prev.guest_start)
                    == Some(host_bda)
        });
        if can_merge {
            if let Some(prev) = out.last_mut() {
                prev.guest_end = x1;
            }
        } else {
            out.push(ResolvedPiece {
                guest_start: x0,
                guest_end: x1,
                host_bda_start: host_bda,
                flags: winner.flags,
                coalesce_key: winner.coalesce_key,
            });
        }
    }

    (out, max_overlap)
}

/// Intersect a single alias mapping `[dest_va .. dest_va + byte_len) -> [backing_va .. +byte_len)`
/// against the sorted, non-overlapping `base_map`, emitting one piece per contiguous backing run.
fn map_alias_run_against_base(
    base_map: &[ResolvedPiece],
    dest_va: u64,
    byte_len: u64,
    backing_va: u64,
    priority_base: u64,
    out: &mut Vec<WeightedInterval>,
) {
    if base_map.is_empty() || dest_va == 0 || backing_va == 0 || byte_len == 0 {
        return;
    }
    let Some(backing_end) = backing_va.checked_add(byte_len) else {
        return;
    };
    if dest_va.checked_add(byte_len).is_none() {
        return;
    }
    // Find first piece in `base_map` with `piece.guest_end > backing_va`.
    let start_idx = base_map.partition_point(|p| p.guest_end <= backing_va);
    for (offset_idx, piece) in base_map[start_idx..].iter().enumerate() {
        if piece.guest_start >= backing_end {
            break;
        }
        let ov_start = backing_va.max(piece.guest_start);
        let ov_end = backing_end.min(piece.guest_end);
        if ov_start >= ov_end {
            continue;
        }
        let dst_start = dest_va + (ov_start - backing_va);
        let dst_end = dest_va + (ov_end - backing_va);
        let Some(host_bda) = piece
            .host_bda_start
            .checked_add(ov_start - piece.guest_start)
        else {
            continue;
        };
        if host_bda.checked_add(dst_end - dst_start).is_none() {
            continue;
        }
        out.push(WeightedInterval {
            priority: priority_base.saturating_add(offset_idx as u64),
            start: dst_start,
            end: dst_end,
            host_bda_start: host_bda,
            flags: piece.flags | VA_ENTRY_FLAG_SPARSE_ALIAS,
            coalesce_key: piece.coalesce_key ^ 0xA5A5_5A5A_0000_0000,
        });
    }
}

/// Probe `resolver` across `[range_start .. range_end)` and emit coalesced contiguous
/// `(dest_va, byte_len, backing_va)` runs. When `NonContiguousOrUnmapped` is returned, steps
/// through 64 KiB page boundaries so non-contiguous sparse remaps split cleanly at their backing
/// runs instead of emitting one bogus contiguous entry.
fn probe_resolver_runs(
    resolver: &BackingAliasResolver,
    range_start: u64,
    range_end: u64,
    out_runs: &mut Vec<(u64, u64, u64)>,
) {
    if range_start == 0 || range_start >= range_end {
        return;
    }
    let total_len = range_end - range_start;
    match resolver(range_start, total_len) {
        BackingAlias::NotAliased => return,
        BackingAlias::ContiguousBacking { backing_va } => {
            if backing_va != 0 && backing_va.checked_add(total_len).is_some() {
                out_runs.push((range_start, total_len, backing_va));
            }
            return;
        }
        BackingAlias::NonContiguousOrUnmapped => {}
    }

    let mut cursor = range_start;
    let mut probed_pages = 0u64;
    while cursor < range_end && probed_pages < MAX_FALLBACK_RESOLVER_PROBE_PAGES {
        let next_page_boundary = cursor
            .checked_add(SPARSE_PROBE_PAGE_BYTES)
            .map(|n| n - (n % SPARSE_PROBE_PAGE_BYTES))
            .unwrap_or(range_end);
        let step_end = next_page_boundary.min(range_end);
        let step_len = step_end - cursor;
        if let BackingAlias::ContiguousBacking { backing_va } = resolver(cursor, step_len)
            && backing_va != 0
            && backing_va.checked_add(step_len).is_some()
        {
            let coalesced = out_runs.last_mut().is_some_and(|last| {
                last.0.checked_add(last.1) == Some(cursor)
                    && last.2.checked_add(last.1) == Some(backing_va)
                    && last.1.checked_add(step_len).is_some()
            });
            if coalesced {
                if let Some(last) = out_runs.last_mut() {
                    last.1 += step_len;
                }
            } else {
                out_runs.push((cursor, step_len, backing_va));
            }
        }
        cursor = step_end;
        probed_pages += 1;
    }
}

/// Flatten placed-buffer logical extents with LIFO `token` priority into sorted, strictly
/// non-overlapping `(start, end, token)` spans.
fn flatten_placed_extents(placed: &[RawPlacedExtent]) -> Vec<(u64, u64, u64)> {
    if placed.is_empty() {
        return Vec::new();
    }
    let mut weighted = Vec::with_capacity(placed.len());
    for p in placed {
        if p.base == 0 || p.logical_size == 0 {
            continue;
        }
        let end = p.base.saturating_add(p.logical_size);
        if p.base < end {
            weighted.push(WeightedInterval {
                priority: p.token,
                start: p.base,
                end,
                host_bda_start: 1, // dummy non-zero base; only `[guest_start, guest_end)` & key used
                flags: 0,
                coalesce_key: p.token,
            });
        }
    }
    let (pieces, _) = flatten_lifo_intervals(&weighted);
    pieces
        .into_iter()
        .map(|p| (p.guest_start, p.guest_end, p.coalesce_key))
        .collect()
}

/// Split `pieces` along flattened placed-extent boundaries so every access starting inside a
/// placed buffer observes `remaining_bytes <= min(backing_rem, placed_logical_rem)`.
fn apply_placed_extent_clamping(
    pieces: Vec<ResolvedPiece>,
    placed_spans: &[(u64, u64, u64)],
) -> Vec<ResolvedPiece> {
    if pieces.is_empty() || placed_spans.is_empty() {
        return pieces;
    }
    let mut out = Vec::with_capacity(pieces.len() + placed_spans.len());
    let mut p_idx = 0usize;
    for piece in pieces {
        let mut cursor = piece.guest_start;
        while p_idx < placed_spans.len() && placed_spans[p_idx].1 <= piece.guest_start {
            p_idx += 1;
        }
        let mut scan = p_idx;
        while scan < placed_spans.len() && placed_spans[scan].0 < piece.guest_end {
            let (ps, pe, ptok) = placed_spans[scan];
            if ps > cursor {
                let sub_end = ps.min(piece.guest_end);
                let host_bda = piece.host_bda_start + (cursor - piece.guest_start);
                out.push(ResolvedPiece {
                    guest_start: cursor,
                    guest_end: sub_end,
                    host_bda_start: host_bda,
                    flags: piece.flags,
                    coalesce_key: piece.coalesce_key,
                });
                cursor = sub_end;
            }
            let ov_start = cursor.max(ps);
            let ov_end = piece.guest_end.min(pe);
            if ov_start < ov_end {
                let host_bda = piece.host_bda_start + (ov_start - piece.guest_start);
                out.push(ResolvedPiece {
                    guest_start: ov_start,
                    guest_end: ov_end,
                    host_bda_start: host_bda,
                    flags: piece.flags | VA_ENTRY_FLAG_PLACED_CLAMPED,
                    coalesce_key: piece.coalesce_key ^ ptok.rotate_left(17),
                });
                cursor = ov_end;
            }
            if pe >= piece.guest_end {
                break;
            }
            scan += 1;
        }
        if cursor < piece.guest_end {
            let host_bda = piece.host_bda_start + (cursor - piece.guest_start);
            out.push(ResolvedPiece {
                guest_start: cursor,
                guest_end: piece.guest_end,
                host_bda_start: host_bda,
                flags: piece.flags,
                coalesce_key: piece.coalesce_key,
            });
        }
    }
    out
}

/// Build an immutable, sorted, strictly non-overlapping GPU [`VaTableSnapshot`] from `registry`,
/// resolving every `BufferId` through `host` and clamping intervals to
/// `host.features().max_buffer_bytes` (never hard-coding 2 GiB).
#[must_use]
pub fn build_va_table_snapshot(
    registry: &BufferAddressRegistry,
    host: &dyn HostGpu,
    version: u64,
) -> VaTableSnapshot {
    build_va_table_snapshot_with_cap(registry, host, version, host.features().max_buffer_bytes)
}

/// Same as [`build_va_table_snapshot`] with an explicit chunk boundary cap (`0` disables chunk
/// splitting), allowing deterministic tests to exercise arbitrary `max_buffer_bytes` limits.
#[must_use]
pub fn build_va_table_snapshot_with_cap(
    registry: &BufferAddressRegistry,
    host: &dyn HostGpu,
    version: u64,
    chunk_cap_bytes: u64,
) -> VaTableSnapshot {
    build_va_table_snapshot_with_overrides(registry, host, version, chunk_cap_bytes, None, false)
}

/// Same as [`build_va_table_snapshot_with_cap`] with optional per-slab shadow-arena BDA overrides
/// (`#1015`) so VA-translated readers (including software BVH traversal) resolve shadowed slabs
/// to their GPU-only shadow chunk BDA(s).
///
/// When `exclude_unshadowed_uma_slabs` is `true` (`#1036` / `#1051`), any `is_uma_slab == true`
/// entry lacking a valid matching `shadow_overrides` entry is retained in the table with
/// [`VA_ENTRY_FLAG_WRITE_PROTECTED`] set (inherited by sparse aliases, placed-extent clamping, and
/// chunk splits): `F_va` allows `is_write == false` loads to read the live host slab (e.g. BVH
/// builders reading vertices, transforms, and child BLAS bounds) while failing closed every
/// `is_write == true` store or atomic into the dedicated GPU-only `sink_sentinel`. Non-UMA
/// device-local buffers and shadowed UMA slabs keep [`VA_ENTRY_FLAG_WRITE_PROTECTED`] cleared so
/// both reads and writes proceed normally.
#[must_use]
pub fn build_va_table_snapshot_with_overrides(
    registry: &BufferAddressRegistry,
    host: &dyn HostGpu,
    version: u64,
    chunk_cap_bytes: u64,
    shadow_overrides: Option<&HashMap<BufferId, crate::cmdlist::shadow_arena::ShadowVaOverride>>,
    exclude_unshadowed_uma_slabs: bool,
) -> VaTableSnapshot {
    let start_time = Instant::now();
    let raw = registry.snapshot_raw_state();
    let live_input_entries = raw.entries.len();
    let placed_extent_count = raw.placed_extents.len();
    let sparse_alias_run_count = raw.sparse_aliases.len();

    // Resolve each distinct `BufferId` once outside registry locks.
    let mut resolved_ids: HashMap<BufferId, Option<(u64, Option<u64>)>> =
        HashMap::with_capacity(raw.telemetry.live_id_count);
    let mut entries_exceeding_max_buffer_bytes = 0usize;
    let extra_shadow_intervals = shadow_overrides.map_or(0, |map| {
        map.values()
            .map(|ov| {
                let range_pieces = ov.shadow_ranges.len().saturating_mul(2).saturating_add(1);
                ov.chunks.len().saturating_mul(range_pieces)
            })
            .sum::<usize>()
    });
    let mut backing_weighted: Vec<WeightedInterval> =
        Vec::with_capacity(raw.entries.len().saturating_add(extra_shadow_intervals));

    for RawBackingEntry {
        seq,
        base,
        size,
        id,
        is_uma_slab,
        is_rebar_coherent,
        rebar_gpu_bda,
    } in &raw.entries
    {
        if *base == 0 || *size == 0 {
            continue;
        }
        let flags = if *is_uma_slab {
            VA_ENTRY_FLAG_UMA_SLAB
        } else {
            0
        };
        // Match overrides strictly when `BufferId`, `(guest_base, slab_size)`, AND
        // `slab_generation` (`RawBackingEntry::seq`) all match so recycled `BufferId`s or stale
        // override snapshots can never misroute a different guest VA range or generation (`#1046`).
        // `UpdatePageMappingsX` sparse aliases pointing at the shadowed slab still redirect via
        // Pass 2 against `base_map`.
        if let Some(ov) = shadow_overrides.and_then(|map| map.get(id)).filter(|ov| {
            ov.slab_generation == *seq && ov.guest_base == *base && ov.slab_size == *size
        }) {
            let multi_chunk = ov.chunks.len() > 1;
            let mut eff_total = 0u64;
            for (chunk_idx, &(chunk_off, chunk_len, shadow_bda)) in ov.chunks.iter().enumerate() {
                if shadow_bda == 0 || chunk_len == 0 || chunk_off >= *size {
                    continue;
                }
                let eff_chunk_end = chunk_off.saturating_add(chunk_len).min(*size);
                if chunk_off >= eff_chunk_end {
                    continue;
                }
                eff_total = eff_total.saturating_add(eff_chunk_end - chunk_off);
                let base_chunk_flags = if multi_chunk {
                    flags | VA_ENTRY_FLAG_CHUNK_SPLIT
                } else {
                    flags
                };
                // Partition `[chunk_off, eff_chunk_end)` by `ov.shadow_ranges` (`#1066`):
                // - `Owner::Guest` sub-intervals -> live guest slab BDA with
                //   `VA_ENTRY_FLAG_WRITE_PROTECTED` set so coherent CPU writes (e.g.
                //   `InstanceDesc[]`, constants) remain immediately readable via `F_va` while
                //   unverified stray writes fail closed to `sink_sentinel`.
                // - `Owner::Shadow` sub-intervals -> `S_shadow` chunk BDA with
                //   `VA_ENTRY_FLAG_WRITE_PROTECTED` cleared (writable & coherent).
                let sr_start_idx = ov.shadow_ranges.partition_point(|&(_, e)| e <= chunk_off);
                let mut cursor = chunk_off;
                let emit_sub = |sub_start: u64,
                                sub_end: u64,
                                is_shadow: bool,
                                out: &mut Vec<WeightedInterval>| {
                    if sub_start >= sub_end {
                        return;
                    }
                    let Some(guest_start) = base.checked_add(sub_start) else {
                        return;
                    };
                    let host_bda = if is_shadow {
                        let Some(bda) = shadow_bda.checked_add(sub_start - chunk_off) else {
                            return;
                        };
                        bda
                    } else {
                        if ov.slab_host_bda == 0 {
                            return;
                        }
                        let Some(bda) = ov.slab_host_bda.checked_add(sub_start) else {
                            return;
                        };
                        bda
                    };
                    let mut eff_len = sub_end - sub_start;
                    let max_guest = u64::MAX - guest_start;
                    let max_host = u64::MAX - host_bda;
                    eff_len = eff_len.min(max_guest).min(max_host);
                    if eff_len == 0 {
                        return;
                    }
                    let sub_flags = if is_shadow {
                        base_chunk_flags
                    } else {
                        base_chunk_flags | VA_ENTRY_FLAG_WRITE_PROTECTED
                    };
                    // Mix `chunk_idx` and owner tag into `coalesce_key` so separate shadow
                    // chunks and `Guest` vs `Shadow` pieces never coalesce together.
                    let owner_salt = if is_shadow {
                        0x2222_0000_0000_0000u64
                    } else {
                        0x1111_0000_0000_0000u64
                    };
                    let coalesce_key =
                        seq.wrapping_add(((chunk_idx as u64) + 1).rotate_left(40)) ^ owner_salt;
                    out.push(WeightedInterval {
                        priority: *seq,
                        start: guest_start,
                        end: guest_start + eff_len,
                        host_bda_start: host_bda,
                        flags: sub_flags,
                        coalesce_key,
                    });
                };
                for &(sr_start, sr_end) in &ov.shadow_ranges[sr_start_idx..] {
                    if sr_start >= eff_chunk_end {
                        break;
                    }
                    if sr_start > cursor {
                        emit_sub(
                            cursor,
                            sr_start.min(eff_chunk_end),
                            false,
                            &mut backing_weighted,
                        );
                    }
                    let sh_start = cursor.max(sr_start);
                    let sh_end = eff_chunk_end.min(sr_end);
                    if sh_start < sh_end {
                        emit_sub(sh_start, sh_end, true, &mut backing_weighted);
                        cursor = sh_end;
                    }
                    if cursor >= eff_chunk_end {
                        break;
                    }
                }
                if cursor < eff_chunk_end {
                    emit_sub(cursor, eff_chunk_end, false, &mut backing_weighted);
                }
            }
            if chunk_cap_bytes > 0 && eff_total > chunk_cap_bytes {
                entries_exceeding_max_buffer_bytes += 1;
            }
            continue;
        }
        let flags = if exclude_unshadowed_uma_slabs && *is_uma_slab {
            // Keep unshadowed host-imported UMA slabs readable under `shadow_safe` VA translation
            // while write-protecting them: `F_va` allows `is_write == false` loads and routes
            // `is_write == true` stores/atomics fail-closed to GPU-only `sink_sentinel` (`#1051`).
            flags | VA_ENTRY_FLAG_WRITE_PROTECTED
        } else {
            flags
        };
        let resolved = *resolved_ids.entry(*id).or_insert_with(|| {
            let host_bda = if *is_rebar_coherent && *rebar_gpu_bda != 0 {
                *rebar_gpu_bda
            } else {
                host.buffer_address(*id).ok().filter(|&b| b != 0)?
            };
            let host_size = host
                .buffer_desc(*id)
                .ok()
                .map(|d| d.size)
                .filter(|&s| s > 0);
            Some((host_bda, host_size))
        });
        let Some((host_bda, host_size)) = resolved else {
            continue;
        };
        let mut eff_size = host_size.map_or(*size, |hs| (*size).min(hs));
        // Clamp against u64 wrap on either guest VA or host BDA.
        let max_guest = u64::MAX - *base;
        let max_host = u64::MAX - host_bda;
        eff_size = eff_size.min(max_guest).min(max_host);
        if eff_size == 0 {
            continue;
        }
        if chunk_cap_bytes > 0 && eff_size > chunk_cap_bytes {
            entries_exceeding_max_buffer_bytes += 1;
        }
        backing_weighted.push(WeightedInterval {
            priority: *seq,
            start: *base,
            end: *base + eff_size,
            host_bda_start: host_bda,
            flags,
            coalesce_key: *seq,
        });
    }

    // Pass 1: Flatten backing entries with LIFO priority (`seq` highest wins).
    let (base_map, max_overlap_depth) = flatten_lifo_intervals(&backing_weighted);

    // Pass 2: Resolve `UpdatePageMappingsX` sparse remaps & `BackingAliasResolver` aliases.
    let mut sparse_weighted: Vec<WeightedInterval> = Vec::with_capacity(raw.sparse_aliases.len());
    let max_backing_seq = backing_weighted
        .iter()
        .map(|w| w.priority)
        .max()
        .unwrap_or(0);
    let mut sparse_priority = max_backing_seq.saturating_add(1);

    // 2a. Explicit tracked sparse runs from `UpdatePageMappingsX`.
    for RawSparseAlias {
        dest_va,
        byte_len,
        backing_va,
    } in &raw.sparse_aliases
    {
        map_alias_run_against_base(
            &base_map,
            *dest_va,
            *byte_len,
            *backing_va,
            sparse_priority,
            &mut sparse_weighted,
        );
        sparse_priority = sparse_priority.saturating_add(1024);
    }

    // 2b. Optional `BackingAliasResolver` probing for direct entries and placed extents when
    // sparse aliases were installed via resolver callback without `apply_page_mapping_ops`.
    if let Some(resolver) = raw.backing_alias_resolver.as_ref() {
        let mut probed_runs: Vec<(u64, u64, u64)> =
            Vec::with_capacity(base_map.len().saturating_add(raw.placed_extents.len()));
        for piece in &base_map {
            probe_resolver_runs(
                resolver,
                piece.guest_start,
                piece.guest_end,
                &mut probed_runs,
            );
        }
        for p in &raw.placed_extents {
            if p.base != 0 && p.logical_size != 0 {
                let p_end = p.base.saturating_add(p.logical_size);
                probe_resolver_runs(resolver, p.base, p_end, &mut probed_runs);
            }
        }
        for (dest_va, byte_len, backing_va) in probed_runs {
            map_alias_run_against_base(
                &base_map,
                dest_va,
                byte_len,
                backing_va,
                sparse_priority,
                &mut sparse_weighted,
            );
            sparse_priority = sparse_priority.saturating_add(1024);
        }
    }

    // Merge base direct pieces and higher-priority sparse-aliased pieces.
    let merged_pieces = if sparse_weighted.is_empty() {
        base_map
    } else {
        let mut combined = Vec::with_capacity(base_map.len() + sparse_weighted.len());
        for (i, piece) in base_map.iter().enumerate() {
            combined.push(WeightedInterval {
                priority: (i as u64).saturating_add(1),
                start: piece.guest_start,
                end: piece.guest_end,
                host_bda_start: piece.host_bda_start,
                flags: piece.flags,
                coalesce_key: piece.coalesce_key,
            });
        }
        let base_top = (base_map.len() as u64).saturating_add(1);
        for mut sp in sparse_weighted {
            sp.priority = sp.priority.saturating_add(base_top);
            combined.push(sp);
        }
        let (flattened, _) = flatten_lifo_intervals(&combined);
        flattened
    };

    // Pass 3: Apply placed-buffer logical extent clamping.
    let placed_spans = flatten_placed_extents(&raw.placed_extents);
    let clamped_pieces = apply_placed_extent_clamping(merged_pieces, &placed_spans);

    // Pass 4: Split intervals at `chunk_cap_bytes` (`host.features().max_buffer_bytes`).
    let extra_chunks = if chunk_cap_bytes > 0 && entries_exceeding_max_buffer_bytes > 0 {
        clamped_pieces
            .iter()
            .map(|p| {
                let len = p.guest_end - p.guest_start;
                if len > chunk_cap_bytes {
                    usize::try_from(len.div_ceil(chunk_cap_bytes))
                        .unwrap_or(1)
                        .saturating_sub(1)
                } else {
                    0
                }
            })
            .sum::<usize>()
    } else {
        0
    };
    let mut entries: Vec<VaTableEntry> =
        Vec::with_capacity(clamped_pieces.len().saturating_add(extra_chunks));
    let mut chunk_split_count = 0usize;
    let mut placed_clamped_entries = 0usize;
    let mut sparse_aliased_entries = 0usize;

    for piece in clamped_pieces {
        let total_len = piece.guest_end - piece.guest_start;
        if total_len == 0 {
            continue;
        }
        if chunk_cap_bytes > 0 && total_len > chunk_cap_bytes {
            let mut offset = 0u64;
            while offset < total_len {
                let chunk_len = (total_len - offset).min(chunk_cap_bytes);
                let flags = piece.flags | VA_ENTRY_FLAG_CHUNK_SPLIT;
                entries.push(VaTableEntry {
                    guest_va_start: piece.guest_start + offset,
                    byte_len: chunk_len,
                    host_bda_start: piece.host_bda_start + offset,
                    flags,
                });
                chunk_split_count += 1;
                if flags & VA_ENTRY_FLAG_PLACED_CLAMPED != 0 {
                    placed_clamped_entries += 1;
                }
                if flags & VA_ENTRY_FLAG_SPARSE_ALIAS != 0 {
                    sparse_aliased_entries += 1;
                }
                offset += chunk_len;
            }
        } else {
            entries.push(VaTableEntry {
                guest_va_start: piece.guest_start,
                byte_len: total_len,
                host_bda_start: piece.host_bda_start,
                flags: piece.flags,
            });
            if piece.flags & VA_ENTRY_FLAG_PLACED_CLAMPED != 0 {
                placed_clamped_entries += 1;
            }
            if piece.flags & VA_ENTRY_FLAG_SPARSE_ALIAS != 0 {
                sparse_aliased_entries += 1;
            }
        }
    }

    debug_assert!(entries.windows(2).all(|w| {
        w[0].guest_va_start > 0
            && w[0].byte_len > 0
            && w[0].host_bda_start > 0
            && w[0].guest_va_end() <= w[1].guest_va_start
    }));

    let emitted_entries = entries.len();
    let table_byte_size = (emitted_entries.max(1) as u64) * u64::from(VA_TABLE_ENTRY_STRIDE_BYTES);
    let build_time_ns = u64::try_from(start_time.elapsed().as_nanos()).unwrap_or(u64::MAX);

    VaTableSnapshot {
        version,
        mutation_generation: raw.mutation_gen,
        chunk_cap_bytes,
        entries,
        stats: VaTableBuildStats {
            live_input_entries,
            emitted_entries,
            max_overlap_depth,
            entries_exceeding_max_buffer_bytes,
            chunk_split_count,
            placed_extent_count,
            placed_clamped_entries,
            sparse_alias_run_count,
            sparse_aliased_entries,
            table_byte_size,
            build_time_ns,
            registry_telemetry: raw.telemetry,
        },
    }
}
