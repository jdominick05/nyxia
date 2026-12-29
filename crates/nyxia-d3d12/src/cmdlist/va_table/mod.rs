//! GPU-readable Guest-VA to Host-BDA translation table, OOB zero/sink sentinels,
//! timeline-deferred snapshot ring owner, and interval vs. 2-level page directory benchmark.
//!
//! # Shared Rust + SPIR-V ABI Contract (`#933` / `#934` / `#935`)
//!
//! Translated shaders chasing guest 64-bit pointers stored in GPU memory perform an unsigned
//! binary search over an immutable, sorted, strictly non-overlapping array of 32-byte
//! [`VaTableEntry`] records:
//!
//! - Entry stride: [`VA_TABLE_ENTRY_STRIDE_BYTES`] (`32` bytes).
//! - `+0x00` (`guest_va_start: u64`): inclusive guest GPU virtual base address (`> 0`).
//! - `+0x08` (`byte_len: u64`): non-zero clamped span (`<= host.features().max_buffer_bytes`).
//! - `+0x10` (`host_bda_start: u64`): verified non-zero host Vulkan `VkDeviceAddress`.
//! - `+0x18` (`flags: u64`): provenance bitmask (`VA_ENTRY_FLAG_*`).
//!
//! ## OOB Sentinel Contract
//!
//! Callers **never** pass through untranslated guest VAs and **never** dereference `0x0`:
//!
//! - Dedicated read-only zero-filled buffer (`zero_sentinel_bda`): [`VA_SENTINEL_ALLOC_BYTES`]
//!   (`68 KiB` = `64 KiB` masked window + `4 KiB` tail slack). OOB / unmapped / straddling loads
//!   route to `zero_sentinel_bda + (guest_va & VA_SENTINEL_OFFSET_MASK_16)` (or `& 0xFFFF` for
//!   byte-granular accesses).
//! - Dedicated separate writable scratch-sink buffer (`sink_sentinel_bda`):
//!   [`VA_SINK_ALLOC_BYTES`] (`80 KiB`). OOB / unmapped / straddling stores and atomics route to
//!   `sink_sentinel_bda + (guest_va & VA_SENTINEL_OFFSET_MASK_16)`, within the first `68 KiB`
//!   (`64 KiB` + `4 KiB` tail slack). The two sentinel buffers are **never** aliased, so
//!   discarded OOB stores cannot pollute subsequent OOB zero reads. Past the discarded bytes the
//!   sink holds the miss record the translate helpers write (`rt_control::VA_MISS_RECORD_OFFSET`).

mod benchmark;
mod gpu_owner;
mod miss_record;
mod snapshot;

#[cfg(test)]
mod tests;

use std::mem::{align_of, offset_of, size_of};

use gantry_host_api::BufferId;

pub use benchmark::{
    L1_CACHE_BYTES, L2_CACHE_BYTES_CONSERVATIVE, L2_CACHE_BYTES_RDNA3, PAGE_DIR_L1_ENTRIES,
    PAGE_DIR_L2_ENTRIES, PAGE_DIR_L2_ENTRY_BYTES, PAGE_DIR_PAGE_BYTES, TwoLevelPageDirectory,
    VaTableBenchProfile, VaTableBenchProfileKind, VaTableBenchReport, VaTableStrategyMetrics,
    format_benchmark_markdown_table, run_va_table_benchmark, run_va_table_benchmark_suite,
};
pub use gpu_owner::{
    GpuVaTableOwner, VaTableUpload, va_table_upload_visibility_barrier,
    va_table_upload_visibility_barrier_for_kind,
};
pub use snapshot::{
    VaLookupResult, VaTableBuildStats, VaTableSnapshot, build_va_table_snapshot,
    build_va_table_snapshot_with_cap, build_va_table_snapshot_with_overrides,
};

/// Exact byte stride of one GPU [`VaTableEntry`] record in both Rust and SPIR-V.
pub const VA_TABLE_ENTRY_STRIDE_BYTES: u32 = 32;
/// Byte offset of [`VaTableEntry::guest_va_start`] (`u64`).
pub const VA_TABLE_ENTRY_OFF_GUEST_VA: u32 = 0;
/// Byte offset of [`VaTableEntry::byte_len`] (`u64`).
pub const VA_TABLE_ENTRY_OFF_BYTE_LEN: u32 = 8;
/// Byte offset of [`VaTableEntry::host_bda_start`] (`u64`).
pub const VA_TABLE_ENTRY_OFF_HOST_BDA: u32 = 16;
/// Byte offset of [`VaTableEntry::flags`] (`u64`).
pub const VA_TABLE_ENTRY_OFF_FLAGS: u32 = 24;

/// Byte offset of [`VaTableHeader::table_bda`] (`u64`) in push constants / header block.
pub const VA_TABLE_HEADER_OFF_TABLE_BDA: u32 = 0;
/// Byte offset of [`VaTableHeader::entry_count`] (`u32`).
pub const VA_TABLE_HEADER_OFF_ENTRY_COUNT: u32 = 8;
/// Byte offset of [`VaTableHeader::flags`] (`u32`).
pub const VA_TABLE_HEADER_OFF_FLAGS: u32 = 12;
/// Byte offset of [`VaTableHeader::zero_sentinel_bda`] (`u64`).
pub const VA_TABLE_HEADER_OFF_ZERO_SENTINEL_BDA: u32 = 16;
/// Byte offset of [`VaTableHeader::sink_sentinel_bda`] (`u64`).
pub const VA_TABLE_HEADER_OFF_SINK_SENTINEL_BDA: u32 = 24;
/// Byte offset of [`VaTableHeader::version`] (`u64`).
pub const VA_TABLE_HEADER_OFF_VERSION: u32 = 32;
/// Number of 32-bit root constant dwords required for a compact shader binding
/// (`table_bda`, `entry_count`, `flags`, `zero_sentinel_bda`, `sink_sentinel_bda`).
pub const VA_TABLE_SHADER_BINDING_DWORDS: u32 = 8;
/// Number of 32-bit root constant dwords for the full [`VaTableHeader`] including `version`.
pub const VA_TABLE_HEADER_DWORDS: u32 = 10;

/// Entry originates from an auto-imported UMA slab (`is_uma_slab == true`).
pub const VA_ENTRY_FLAG_UMA_SLAB: u64 = 1 << 0;
/// Entry span was clamped/split by a live placed-buffer logical extent.
pub const VA_ENTRY_FLAG_PLACED_CLAMPED: u64 = 1 << 1;
/// Entry translates a sparse destination VA mapped by `UpdatePageMappingsX` /
/// `BackingAliasResolver` onto a physical backing run.
pub const VA_ENTRY_FLAG_SPARSE_ALIAS: u64 = 1 << 2;
/// Entry was split at a `host.features().max_buffer_bytes` host `VkBuffer` chunk boundary.
pub const VA_ENTRY_FLAG_CHUNK_SPLIT: u64 = 1 << 3;
/// Entry is read-only under `shadow_safe` VA translation: `is_write == false` reads resolve to
/// `host_bda_start`, while `is_write == true` writes fail closed to `sink_sentinel`.
pub const VA_ENTRY_FLAG_WRITE_PROTECTED: u64 = 1 << 4;

/// Usable masked offset window of both OOB sentinel buffers (`64 KiB`).
pub const VA_SENTINEL_WINDOW_BYTES: u64 = 64 * 1024;
/// Trailing slack appended past [`VA_SENTINEL_WINDOW_BYTES`] (`4 KiB`) so wide vector or
/// speculative loads/stores at the tail of the 64 KiB window never leave the host allocation.
pub const VA_SENTINEL_TAIL_SLACK_BYTES: u64 = 4 * 1024;
/// Total allocation size of each dedicated OOB sentinel buffer (`68 KiB = 69,632` bytes).
pub const VA_SENTINEL_ALLOC_BYTES: u64 = VA_SENTINEL_WINDOW_BYTES + VA_SENTINEL_TAIL_SLACK_BYTES;
/// Allocation size of the write sink: the discarded-store bytes, then the miss record.
pub const VA_SINK_ALLOC_BYTES: u64 = 80 * 1024;
/// Byte-granular offset mask keeping any offset inside `[0, 64 KiB)` (`offset & 0xFFFF`).
pub const VA_SENTINEL_OFFSET_MASK: u64 = 0xFFFF;
/// 16-byte-aligned offset mask keeping any offset inside `[0, 64 KiB)` (`offset & 0xFFF0`) so
/// 1/2/4/8/16-byte aligned `PhysicalStorageBuffer` loads, stores, and atomics never fault on
/// unaligned garbage guest VAs.
pub const VA_SENTINEL_OFFSET_MASK_16: u64 = 0xFFF0;

/// One sorted, strictly non-overlapping GPU interval mapping `[guest_va_start .. +byte_len)`
/// to `[host_bda_start .. +byte_len)`.
///
/// Tightly packed 32-byte little-endian layout shared across Rust and SPIR-V (`#934` / `#935`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VaTableEntry {
    /// Inclusive guest GPU virtual base address (`> 0`).
    pub guest_va_start: u64,
    /// Non-zero byte span clamped to backing size, placed logical extents, sparse runs, and
    /// `host.features().max_buffer_bytes`.
    pub byte_len: u64,
    /// Verified non-zero host Vulkan buffer device address corresponding to `guest_va_start`.
    pub host_bda_start: u64,
    /// Provenance bitmask (`VA_ENTRY_FLAG_*`); reserved upper bits are `0`.
    pub flags: u64,
}

impl VaTableEntry {
    /// Exclusive guest virtual end address (`guest_va_start.saturating_add(byte_len)`).
    #[inline]
    #[must_use]
    pub const fn guest_va_end(self) -> u64 {
        self.guest_va_start.saturating_add(self.byte_len)
    }

    /// Encode this entry into its exact 32-byte little-endian GPU representation.
    #[inline]
    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0..8].copy_from_slice(&self.guest_va_start.to_le_bytes());
        out[8..16].copy_from_slice(&self.byte_len.to_le_bytes());
        out[16..24].copy_from_slice(&self.host_bda_start.to_le_bytes());
        out[24..32].copy_from_slice(&self.flags.to_le_bytes());
        out
    }
}

/// GPU-facing immutable snapshot header describing the active VA->BDA table and OOB sentinels.
///
/// Designed to bind cleanly via appended private root constants without colliding with guest
/// root signatures (`#934` DXIL rewrite, `#935` FSSM rewrite).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VaTableHeader {
    /// Host BDA of the sorted, non-overlapping [`VaTableEntry`] array (always non-zero once
    /// allocated so shaders never form a null physical pointer even when `entry_count == 0`).
    pub table_bda: u64,
    /// Number of valid [`VaTableEntry`] records in the table (`0` for an empty snapshot).
    pub entry_count: u32,
    /// Reserved header flags (`0` in ABI v1).
    pub flags: u32,
    /// Host BDA of the dedicated 68 KiB read-only zero-filled OOB load sentinel buffer.
    pub zero_sentinel_bda: u64,
    /// Host BDA of the dedicated 68 KiB writable OOB store/atomic scratch-sink buffer.
    pub sink_sentinel_bda: u64,
    /// Monotonic published snapshot version (`>= 1`).
    pub version: u64,
}

impl VaTableHeader {
    /// Encode the compact 8-dword (32-byte) shader root-constant payload:
    /// `[table_bda_lo, table_bda_hi, entry_count, flags, zero_lo, zero_hi, sink_lo, sink_hi]`.
    #[inline]
    #[must_use]
    pub const fn to_shader_dwords(self) -> [u32; 8] {
        [
            self.table_bda as u32,
            (self.table_bda >> 32) as u32,
            self.entry_count,
            self.flags,
            self.zero_sentinel_bda as u32,
            (self.zero_sentinel_bda >> 32) as u32,
            self.sink_sentinel_bda as u32,
            (self.sink_sentinel_bda >> 32) as u32,
        ]
    }

    /// Encode the full 10-dword (40-byte) header including monotonic `version`.
    #[inline]
    #[must_use]
    pub const fn to_push_dwords(self) -> [u32; 10] {
        [
            self.table_bda as u32,
            (self.table_bda >> 32) as u32,
            self.entry_count,
            self.flags,
            self.zero_sentinel_bda as u32,
            (self.zero_sentinel_bda >> 32) as u32,
            self.sink_sentinel_bda as u32,
            (self.sink_sentinel_bda >> 32) as u32,
            self.version as u32,
            (self.version >> 32) as u32,
        ]
    }
}

/// Read-only host binding returned by [`GpuVaTableOwner::current_va_table_binding`] for
/// `#934`/`#935` private root-constant binding and barrier/lifetime tracking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VaTableBinding {
    /// GPU-facing header (table BDA, entry count, sentinel BDAs, version).
    pub header: VaTableHeader,
    /// Host `BufferId` backing the immutable snapshot table.
    pub table_buffer: BufferId,
    /// Allocated byte size of `table_buffer` (`max(entry_count * 32, 32)`).
    pub table_byte_size: u64,
    /// Host `BufferId` of the dedicated 68 KiB read-only zero-filled OOB load sentinel.
    pub zero_sentinel_buffer: BufferId,
    /// Host `BufferId` of the dedicated 68 KiB writable OOB store/atomic scratch sink.
    pub sink_sentinel_buffer: BufferId,
    /// `BufferAddressRegistry::mutation_generation()` captured by this snapshot.
    pub mutation_generation: u64,
    /// `ShadowArenaOwner::generation()` captured by this snapshot (`0` when `Off` or unattached).
    pub shadow_generation: u64,
}

/// Compute the safe 16-byte-aligned read-only zero-sentinel address for an OOB/unmapped load.
#[inline]
#[must_use]
pub const fn sentinel_load_bda(zero_sentinel_bda: u64, guest_va: u64) -> u64 {
    zero_sentinel_bda.wrapping_add(guest_va & VA_SENTINEL_OFFSET_MASK_16)
}

/// Compute the safe 16-byte-aligned writable scratch-sink address for an OOB/unmapped store.
#[inline]
#[must_use]
pub const fn sentinel_store_bda(sink_sentinel_bda: u64, guest_va: u64) -> u64 {
    sink_sentinel_bda.wrapping_add(guest_va & VA_SENTINEL_OFFSET_MASK_16)
}

const _: () = {
    assert!(size_of::<VaTableEntry>() == VA_TABLE_ENTRY_STRIDE_BYTES as usize);
    assert!(align_of::<VaTableEntry>() == 8);
    assert!(offset_of!(VaTableEntry, guest_va_start) == VA_TABLE_ENTRY_OFF_GUEST_VA as usize);
    assert!(offset_of!(VaTableEntry, byte_len) == VA_TABLE_ENTRY_OFF_BYTE_LEN as usize);
    assert!(offset_of!(VaTableEntry, host_bda_start) == VA_TABLE_ENTRY_OFF_HOST_BDA as usize);
    assert!(offset_of!(VaTableEntry, flags) == VA_TABLE_ENTRY_OFF_FLAGS as usize);

    assert!(size_of::<VaTableHeader>() == (VA_TABLE_HEADER_DWORDS as usize) * 4);
    assert!(align_of::<VaTableHeader>() == 8);
    assert!(offset_of!(VaTableHeader, table_bda) == VA_TABLE_HEADER_OFF_TABLE_BDA as usize);
    assert!(offset_of!(VaTableHeader, entry_count) == VA_TABLE_HEADER_OFF_ENTRY_COUNT as usize);
    assert!(offset_of!(VaTableHeader, flags) == VA_TABLE_HEADER_OFF_FLAGS as usize);
    assert!(
        offset_of!(VaTableHeader, zero_sentinel_bda)
            == VA_TABLE_HEADER_OFF_ZERO_SENTINEL_BDA as usize
    );
    assert!(
        offset_of!(VaTableHeader, sink_sentinel_bda)
            == VA_TABLE_HEADER_OFF_SINK_SENTINEL_BDA as usize
    );
    assert!(offset_of!(VaTableHeader, version) == VA_TABLE_HEADER_OFF_VERSION as usize);

    assert!(VA_SENTINEL_WINDOW_BYTES == 65_536);
    assert!(VA_SENTINEL_TAIL_SLACK_BYTES == 4_096);
    assert!(VA_SENTINEL_ALLOC_BYTES == 69_632);
    // Discarded stores stay below the miss record, and the sink holds all of it.
    assert!(VA_SENTINEL_ALLOC_BYTES <= crate::rt_control::VA_MISS_RECORD_OFFSET as u64);
    assert!(
        crate::rt_control::VA_MISS_RECORD_OFFSET as u64 + crate::rt_control::VA_MISS_RECORD_BYTES
            <= VA_SINK_ALLOC_BYTES
    );
    assert!(VA_SENTINEL_OFFSET_MASK + 1 == VA_SENTINEL_WINDOW_BYTES);
    assert!(VA_SENTINEL_OFFSET_MASK_16 <= VA_SENTINEL_OFFSET_MASK);
    assert!(VA_SENTINEL_OFFSET_MASK_16.is_multiple_of(16));
    assert!(VA_ENTRY_FLAG_WRITE_PROTECTED <= u32::MAX as u64);
};
