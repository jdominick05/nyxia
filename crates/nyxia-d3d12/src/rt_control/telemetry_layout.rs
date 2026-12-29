//! Every telemetry value that reaches emitted SPIR-V: counter offsets, miss-sample rings, record
//! packing, the shader tag and where the ray sample region starts.
//!
//! `build.rs` hashes this file into the DXIL and FSSM shader cache fingerprints, so a change here
//! rebuilds their cached modules. Keep emitted values here and nowhere else.

/// Number of `u32` counter slots written by upstream Gantry `BvhTelemetry` counters (`[0..16]`).
pub const GANTRY_BVH_TELEMETRY_COUNTER_COUNT: usize = 16;
/// Byte size of upstream Gantry's `u32[16]` counter prefix (`64` bytes, offsets `{0..=60}` step 4).
pub const GANTRY_BVH_TELEMETRY_BUFFER_BYTES: u64 = (GANTRY_BVH_TELEMETRY_COUNTER_COUNT * 4) as u64;
/// Total number of `u32` counter slots in Nyxia's telemetry prefix (`16` Gantry + `4` Nyxia `F_va`).
pub const BVH_TELEMETRY_COUNTER_COUNT: usize = 20;
/// Number of 32-bit root-constant dwords holding the 64-bit counter-buffer BDA (`[lo, hi]`).
pub const BVH_TELEMETRY_BINDING_DWORDS: u32 = 2;

/// Byte offset (`+64`, slot `[16]`) for `F_va` total read misses (`is_write == false`).
pub const FVA_TELEMETRY_OFFSET_ALL_READ_MISSES: u64 = 64;
/// Byte offset (`+68`, slot `[17]`) for `F_va` writes dropped by `VA_ENTRY_FLAG_WRITE_PROTECTED`.
pub const FVA_TELEMETRY_OFFSET_WP_DROPPED_WRITES: u64 = 68;
/// Byte offset (`+72`, slot `[18]`) for `F_va` unmapped write misses (`is_write == true`).
pub const FVA_TELEMETRY_OFFSET_WRITE_MISSES_UNMAPPED: u64 = 72;
/// Byte offset (`+76`, slot `[19]`) for `F_va` null-pointer read misses (`guest_va == 0`,
/// `is_write == false`, subset of `fva_all_read_misses`, `#1140`).
pub const FVA_TELEMETRY_OFFSET_NULL_READ_MISSES: u64 = 76;

/// Shader buckets per translation path. A shader's miss samples go to the rings of bucket
/// `tag % FVA_SAMPLE_BUCKETS`, so one shader cannot fill every slot; two shaders can share one.
pub const FVA_SAMPLE_BUCKETS: usize = 16;
/// Missed-VA sample slots in each ring (one read ring and one write ring per bucket and path).
pub const FVA_TELEMETRY_SUBRING_COUNT: usize = 2;
/// Byte stride of each missed-VA sample entry (`[va_lo, va_hi, kind_site_access, shader_tag]`).
pub const FVA_TELEMETRY_SAMPLE_STRIDE: u64 = 16;
/// Read and write rings of one path.
const RINGS_PER_PATH: usize = 2 * FVA_SAMPLE_BUCKETS;
/// Byte offset of the ring cursors, one `u32` atomic per ring: DXIL's read buckets, then its write
/// buckets, then the same for FSSM. A cursor counts every non-zero miss of its bucket.
pub const FVA_TELEMETRY_OFFSET_SAMPLE_CURSORS: u64 = 96;
/// Byte offset of the first sample slot; the rings follow in cursor order.
pub const FVA_TELEMETRY_OFFSET_SAMPLES_BASE: u64 =
    FVA_TELEMETRY_OFFSET_SAMPLE_CURSORS + 4 * 2 * RINGS_PER_PATH as u64;
/// Maximum total number of missed-VA samples retained across all rings.
pub const FVA_TELEMETRY_SAMPLE_COUNT: usize = 2 * RINGS_PER_PATH * FVA_TELEMETRY_SUBRING_COUNT;
/// Byte size of the counter block: counters, cursors and sample rings.
pub const BVH_TELEMETRY_BUFFER_BYTES: u64 = FVA_TELEMETRY_OFFSET_SAMPLES_BASE
    + FVA_TELEMETRY_SAMPLE_COUNT as u64 * FVA_TELEMETRY_SAMPLE_STRIDE;

/// Byte offset of Gantry's ray sample region from the counter block's address. Past the block
/// with room to spare, so added counters do not move the region.
pub const BVH_RAY_SAMPLE_OFFSET: u32 = 4096;
const _: () = assert!(BVH_TELEMETRY_BUFFER_BYTES <= BVH_RAY_SAMPLE_OFFSET as u64);

/// Sample kind tag (`1`): non-zero unmapped `F_va` read miss (`is_write == false`).
pub const FVA_MISS_KIND_NONZERO_READ_MISS: u8 = 1;
/// Sample kind tag (`2`): `F_va` write dropped by `VA_ENTRY_FLAG_WRITE_PROTECTED`.
pub const FVA_MISS_KIND_WP_DROPPED_WRITE: u8 = 2;
/// Sample kind tag (`3`): unmapped `F_va` write miss (`is_write == true`).
pub const FVA_MISS_KIND_UNMAPPED_WRITE_MISS: u8 = 3;

/// A sample's `+8` word is `kind(31..28) | site(27..12) | access_bytes(11..0)`; `+12` holds the
/// shader tag.
pub(crate) const FVA_SAMPLE_SITE_SHIFT: u32 = 12;
/// Access widths are at most 64 bytes, so twelve bits hold them.
pub(crate) const FVA_SAMPLE_ACCESS_MASK: u32 = (1 << FVA_SAMPLE_SITE_SHIFT) - 1;
/// Largest recordable site index; a module with more sites reports this for the rest.
pub(crate) const FVA_SAMPLE_SITE_MAX: u32 = 0xFFFF;

/// Which translator's shader recorded a miss sample. It follows from the ring the sample is in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FvaSamplePath {
    /// A shader translated from DXIL.
    #[default]
    Dxil,
    /// A compute shader rewritten by the FSSM VA pass, including the software BVH traversal.
    Fssm,
}

/// Where one bucket's cursors and rings sit in the counter block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FvaSampleRings {
    pub(crate) read_cursor: u64,
    pub(crate) write_cursor: u64,
    pub(crate) read_base: u64,
    pub(crate) write_base: u64,
}

impl FvaSamplePath {
    /// Both paths, in the order their samples are decoded.
    pub const ALL: [Self; 2] = [Self::Dxil, Self::Fssm];

    /// Stable label for diagnostics and JSON.
    #[inline]
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Dxil => "dxil",
            Self::Fssm => "fssm",
        }
    }

    /// The rings of bucket `bucket` (`< FVA_SAMPLE_BUCKETS`) of this path.
    pub(crate) const fn rings(self, bucket: usize) -> FvaSampleRings {
        let read = self as usize * RINGS_PER_PATH + bucket;
        let write = read + FVA_SAMPLE_BUCKETS;
        let ring_bytes = FVA_TELEMETRY_SUBRING_COUNT as u64 * FVA_TELEMETRY_SAMPLE_STRIDE;
        FvaSampleRings {
            read_cursor: FVA_TELEMETRY_OFFSET_SAMPLE_CURSORS + 4 * read as u64,
            write_cursor: FVA_TELEMETRY_OFFSET_SAMPLE_CURSORS + 4 * write as u64,
            read_base: FVA_TELEMETRY_OFFSET_SAMPLES_BASE + ring_bytes * read as u64,
            write_base: FVA_TELEMETRY_OFFSET_SAMPLES_BASE + ring_bytes * write as u64,
        }
    }
}

/// The bucket a shader's samples go to.
pub(crate) const fn fva_sample_bucket(shader_tag: u32) -> usize {
    shader_tag as usize % FVA_SAMPLE_BUCKETS
}

/// The 32-bit tag a shader's samples carry: the first four bytes of the BLAKE3 digest of its
/// guest bytecode, so `{:08x}` of the tag starts the `pso_hash` the logs print.
#[must_use]
pub(crate) fn shader_sample_tag(bytecode: &[u8]) -> u32 {
    tag_of_digest(&crate::compute_translation::raw_bytecode_digest(bytecode))
}

pub(crate) fn tag_of_digest(digest: &[u8; 32]) -> u32 {
    u32::from_be_bytes([digest[0], digest[1], digest[2], digest[3]])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The values below are compiled into shaders, so the cache fingerprint must see them.
    #[test]
    fn emitted_telemetry_values_live_in_a_fingerprinted_file() {
        let build = include_str!("../../build.rs").replace("\r\n", "\n");
        assert!(build.contains(
            "(\n        \"src/rt_control/telemetry_layout.rs\",\n        SourceBucket::DxilHeader,\n    )"
        ));
        let cpu_side = include_str!("bvh_telemetry.rs");
        for emitted in [
            "const FVA_",
            "const BVH_TELEMETRY",
            "const BVH_RAY",
            "const GANTRY_",
            "fn shader_sample_tag",
            "fn tag_of_digest",
            "fn rings",
        ] {
            assert!(!cpu_side.contains(emitted), "{emitted} belongs here");
        }
    }

    #[test]
    fn every_ring_has_its_own_cursor_and_slots_inside_the_block() {
        let mut cursors = std::collections::BTreeSet::new();
        let mut bases = std::collections::BTreeSet::new();
        let ring_bytes = FVA_TELEMETRY_SUBRING_COUNT as u64 * FVA_TELEMETRY_SAMPLE_STRIDE;
        for path in FvaSamplePath::ALL {
            for bucket in 0..FVA_SAMPLE_BUCKETS {
                let rings = path.rings(bucket);
                for cursor in [rings.read_cursor, rings.write_cursor] {
                    assert!(cursor >= FVA_TELEMETRY_OFFSET_SAMPLE_CURSORS);
                    assert!(cursor + 4 <= FVA_TELEMETRY_OFFSET_SAMPLES_BASE);
                    assert!(cursors.insert(cursor));
                }
                for base in [rings.read_base, rings.write_base] {
                    assert!(base >= FVA_TELEMETRY_OFFSET_SAMPLES_BASE);
                    assert!(base + ring_bytes <= BVH_TELEMETRY_BUFFER_BYTES);
                    assert!(bases.insert(base));
                }
            }
        }
        let rings = bases.iter().copied().collect::<Vec<_>>();
        assert!(rings.windows(2).all(|w| w[1] - w[0] == ring_bytes));
        assert_eq!(fva_sample_bucket(0x0BAD_F00D), 13);
    }
}

// The miss record: what the VA translate helpers count in the write sink, always, for every
// access of a non-null address that did not translate. It lies past the bytes a discarded store
// can reach, as `[read_misses, write_misses, 0, 0, read_granules[], write_granules[]]` in `u32`.

/// Byte offset of the record from the sink sentinel.
pub const VA_MISS_RECORD_OFFSET: u32 = 0x1_1000;
/// Slots of each missed-region array. A missed address is stored in slot
/// `(va >> VA_MISS_GRANULE_SHIFT) % VA_MISS_SLOTS`, so this has to be a power of two.
pub const VA_MISS_SLOTS: u32 = 1024;
/// Address bits below a recorded region.
pub const VA_MISS_GRANULE_SHIFT: u32 = 16;
/// Byte offset of the write-miss counter; the read-miss counter is at 0.
pub const VA_MISS_WRITE_COUNT_OFFSET: u32 = 4;
/// Byte offset of the regions missed by reads.
pub const VA_MISS_READ_SLOTS_OFFSET: u32 = 16;
/// Byte offset of the regions missed by writes.
pub const VA_MISS_WRITE_SLOTS_OFFSET: u32 = VA_MISS_READ_SLOTS_OFFSET + 4 * VA_MISS_SLOTS;
/// Bytes of the whole record.
pub const VA_MISS_RECORD_BYTES: u64 = (VA_MISS_WRITE_SLOTS_OFFSET + 4 * VA_MISS_SLOTS) as u64;
