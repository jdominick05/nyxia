//! Opt-in device-scoped `u32[96]` (`384` B) GPU counter and bounded miss-sample buffer for
//! Gantry software BVH telemetry (`BvhTelemetry::CountersAt`, `u32[16]` at `[0..16]`) plus Nyxia
//! `F_va` VA-table translation miss/write-protect telemetry (`[16..20]`) and missed-VA sample
//! rings for DXIL and FSSM shaders (`[20..88]`, `NYXIA_RT_BVH_TELEMETRY=1`, `#1019`, `#1067`,
//! `#1140`).
//!
//! Counters are **cumulative `u32` device-scope relaxed atomics since device creation** (they may
//! wrap on very long runs). Zero host buffers are allocated unless `bvh_telemetry_enabled` is true.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use gantry_host_api::GpuError;
use gantry_host_api::command::{Barrier, BufferCopy, BufferRange, CommandListKind, SubmitDesc};
use gantry_host_api::execution::{GlobalBarrier, MemoryAccess, SyncStages};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass, ResourceState};
use gantry_host_api::{BufferId, CommandListId, HostGpu};

use super::config::DIAG_READBACK_TIMEOUT_NS;

/// Number of `u32` counter slots written by upstream Gantry `BvhTelemetry::CountersAt` (`[0..16]`).
pub const GANTRY_BVH_TELEMETRY_COUNTER_COUNT: usize = 16;
/// Byte size of upstream Gantry's `u32[16]` counter prefix (`64` bytes, offsets `{0..=60}` step 4).
pub const GANTRY_BVH_TELEMETRY_BUFFER_BYTES: u64 = (GANTRY_BVH_TELEMETRY_COUNTER_COUNT * 4) as u64;
/// Total number of `u32` counter slots in Nyxia's telemetry prefix (`16` Gantry + `4` Nyxia `F_va`).
pub const BVH_TELEMETRY_COUNTER_COUNT: usize = 20;
/// Byte size of the `u32[96]` counter block (`80` B counters + cursors + 16 x `16` B samples + pad).
pub const BVH_TELEMETRY_BUFFER_BYTES: u64 = 384;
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
/// Byte offset (`+80`, slot `[20]`) for the atomic `u32` cursor counting non-zero `F_va` read
/// misses (only the first [`FVA_TELEMETRY_SUBRING_COUNT`] entries are written into slots `0..4`,
/// `#1140`, `#1143`).
pub const FVA_TELEMETRY_OFFSET_READ_SAMPLE_CURSOR: u64 = 80;
/// Backwards-compatible alias for [`FVA_TELEMETRY_OFFSET_READ_SAMPLE_CURSOR`] (`+80`).
pub const FVA_TELEMETRY_OFFSET_SAMPLE_CURSOR: u64 = FVA_TELEMETRY_OFFSET_READ_SAMPLE_CURSOR;
/// Byte offset (`+84`, slot `[21]`) for the atomic `u32` cursor counting non-zero `F_va` write
/// misses and write-protected drops (only the first [`FVA_TELEMETRY_SUBRING_COUNT`] entries are
/// written into slots `4..8`, `#1143`).
pub const FVA_TELEMETRY_OFFSET_WRITE_SAMPLE_CURSOR: u64 = 84;
/// Number of missed-VA sample slots in each independent read/write sub-ring (`4` read + `4` write).
pub const FVA_TELEMETRY_SUBRING_COUNT: usize = 4;
/// Byte stride of each missed-VA sample entry (`[va_lo, va_hi, kind_site_access, shader_tag]`).
pub const FVA_TELEMETRY_SAMPLE_STRIDE: u64 = 16;
/// Byte offset (`+96`, slot `[24]`) of the first read `16`-byte [`FvaMissSample`] slot
/// (`+96..+160`, `#1140`, `#1143`).
pub const FVA_TELEMETRY_OFFSET_SAMPLES_BASE: u64 = 96;
/// Byte offset (`+160`, slot `[40]`) of the first write `16`-byte [`FvaMissSample`] slot
/// (`+160..+224`, `#1143`).
pub const FVA_TELEMETRY_OFFSET_WRITE_SAMPLES_BASE: u64 = FVA_TELEMETRY_OFFSET_SAMPLES_BASE
    + (FVA_TELEMETRY_SUBRING_COUNT as u64) * FVA_TELEMETRY_SAMPLE_STRIDE;
/// Byte offset (`+88`) of the read-miss cursor of FSSM-rewritten shaders, which have rings of their
/// own so that neither translation path can fill the other's samples.
pub const FVA_TELEMETRY_OFFSET_FSSM_READ_SAMPLE_CURSOR: u64 = 88;
/// Byte offset (`+92`) of the FSSM write-miss/drop cursor.
pub const FVA_TELEMETRY_OFFSET_FSSM_WRITE_SAMPLE_CURSOR: u64 = 92;
/// Byte offset (`+224`) of the first FSSM read sample slot (`+224..+288`).
pub const FVA_TELEMETRY_OFFSET_FSSM_SAMPLES_BASE: u64 = 224;
/// Byte offset (`+288`) of the first FSSM write sample slot (`+288..+352`).
pub const FVA_TELEMETRY_OFFSET_FSSM_WRITE_SAMPLES_BASE: u64 = FVA_TELEMETRY_OFFSET_FSSM_SAMPLES_BASE
    + (FVA_TELEMETRY_SUBRING_COUNT as u64) * FVA_TELEMETRY_SAMPLE_STRIDE;
/// Maximum total number of missed-VA samples retained across the four rings (`#1140`).
pub const FVA_TELEMETRY_SAMPLE_COUNT: usize = FVA_TELEMETRY_SUBRING_COUNT * 4;

/// Which translator's shader recorded a miss sample. It follows from the ring the sample is in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FvaSamplePath {
    /// A shader translated from DXIL.
    #[default]
    Dxil,
    /// A compute shader rewritten by the FSSM VA pass, including the software BVH traversal.
    Fssm,
}

/// Where one path's cursors and rings sit in the counter block.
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

    pub(crate) const fn rings(self) -> FvaSampleRings {
        match self {
            Self::Dxil => FvaSampleRings {
                read_cursor: FVA_TELEMETRY_OFFSET_READ_SAMPLE_CURSOR,
                write_cursor: FVA_TELEMETRY_OFFSET_WRITE_SAMPLE_CURSOR,
                read_base: FVA_TELEMETRY_OFFSET_SAMPLES_BASE,
                write_base: FVA_TELEMETRY_OFFSET_WRITE_SAMPLES_BASE,
            },
            Self::Fssm => FvaSampleRings {
                read_cursor: FVA_TELEMETRY_OFFSET_FSSM_READ_SAMPLE_CURSOR,
                write_cursor: FVA_TELEMETRY_OFFSET_FSSM_WRITE_SAMPLE_CURSOR,
                read_base: FVA_TELEMETRY_OFFSET_FSSM_SAMPLES_BASE,
                write_base: FVA_TELEMETRY_OFFSET_FSSM_WRITE_SAMPLES_BASE,
            },
        }
    }
}

/// Non-zero `F_va` misses per translation path since the sample rings were last emptied. These are
/// the ring cursors, which count every such miss whether or not a slot was left for it. Writes
/// include dropped write-protected ones.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FvaPathMisses {
    /// DXIL read misses.
    pub dxil_read: u32,
    /// DXIL write misses and drops.
    pub dxil_write: u32,
    /// FSSM read misses.
    pub fssm_read: u32,
    /// FSSM write misses and drops.
    pub fssm_write: u32,
}

/// Sample kind tag (`1`): non-zero unmapped `F_va` read miss (`is_write == false`).
pub const FVA_MISS_KIND_NONZERO_READ_MISS: u8 = 1;
/// Sample kind tag (`2`): `F_va` write dropped by `VA_ENTRY_FLAG_WRITE_PROTECTED`.
pub const FVA_MISS_KIND_WP_DROPPED_WRITE: u8 = 2;
/// Sample kind tag (`3`): unmapped `F_va` write miss (`is_write == true`).
pub const FVA_MISS_KIND_UNMAPPED_WRITE_MISS: u8 = 3;

/// A sample's `+8` word is `kind(31..28) | site(27..12) | access_bytes(11..0)`; `+12` holds the
/// shader tag. `+352..384` is unused, and later regions go past the counter block.
pub(crate) const FVA_SAMPLE_SITE_SHIFT: u32 = 12;
/// Access widths are at most 64 bytes, so twelve bits hold them.
pub(crate) const FVA_SAMPLE_ACCESS_MASK: u32 = (1 << FVA_SAMPLE_SITE_SHIFT) - 1;
/// Largest recordable site index; a module with more sites reports this for the rest.
pub(crate) const FVA_SAMPLE_SITE_MAX: u32 = 0xFFFF;

/// The 32-bit tag a shader's samples carry: the first four bytes of the BLAKE3 digest of its
/// guest bytecode, so `{:08x}` of the tag starts the `pso_hash` the logs print.
///
/// The value is compiled into telemetry shaders, but this file is not part of the shader cache's
/// translator hash: a change to the derivation has to come with a translator change.
#[must_use]
pub(crate) fn shader_sample_tag(bytecode: &[u8]) -> u32 {
    tag_of_digest(&crate::compute_translation::raw_bytecode_digest(bytecode))
}

fn tag_of_digest(digest: &[u8; 32]) -> u32 {
    u32::from_be_bytes([digest[0], digest[1], digest[2], digest[3]])
}

/// Most shader tags remembered per process.
const MAX_SHADER_TAGS: usize = 4096;

/// Digest per tag; `None` once two different shaders have used the same tag.
static SHADER_TAGS: OnceLock<Mutex<HashMap<u32, Option<[u8; 32]>>>> = OnceLock::new();

/// Remember a dispatched instrumented shader so its samples can be named.
pub(crate) fn register_shader_tag(digest: [u8; 32]) {
    let mut tags = SHADER_TAGS
        .get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let tag = tag_of_digest(&digest);
    match tags.get(&tag) {
        Some(Some(seen)) if *seen != digest => {
            tags.insert(tag, None);
        }
        Some(_) => {}
        None if tags.len() < MAX_SHADER_TAGS => {
            tags.insert(tag, Some(digest));
        }
        None => {}
    }
}

/// The `pso_hash` prefix a sample tag stands for, or `unknown` / `ambiguous`.
#[must_use]
pub fn resolve_shader_tag(tag: u32) -> String {
    let tags = SHADER_TAGS
        .get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    match tags.get(&tag) {
        Some(Some(digest)) => super::config::format_pso_hash_prefix(*digest),
        Some(None) => "ambiguous".to_string(),
        None => "unknown".to_string(),
    }
}

/// One bounded non-zero `F_va` miss sample recorded by the opt-in telemetry buffer (`#1140`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FvaMissSample {
    /// Which translator's shader recorded it.
    pub path: FvaSamplePath,
    /// Offending 64-bit guest virtual address (always non-zero when populated by the GPU).
    pub guest_va: u64,
    /// Sample kind tag (`1 = NonzeroReadMiss`, `2 = WpDroppedWrite`, `3 = UnmappedWriteMiss`).
    pub kind: u8,
    /// Requested memory access width in bytes (`0..=0xfff`).
    pub access_bytes: u32,
    /// Which VA-translated access of the shader made it: the site number on the `va_sites` line
    /// printed when the module was translated.
    pub site: u32,
    /// First four digest bytes of the shader that made it; see [`resolve_shader_tag`].
    pub shader_tag: u32,
}

impl FvaMissSample {
    /// Pack `(kind, site, access_bytes)` into the sample's `+8` `u32` word.
    #[inline]
    #[must_use]
    pub const fn pack_kind_site_access(kind: u8, site: u32, access_bytes: u32) -> u32 {
        ((kind as u32) << 28)
            | ((site & FVA_SAMPLE_SITE_MAX) << FVA_SAMPLE_SITE_SHIFT)
            | (access_bytes & FVA_SAMPLE_ACCESS_MASK)
    }

    /// Unpack `(kind, site, access_bytes)` from the sample's `+8` `u32` word.
    #[inline]
    #[must_use]
    pub const fn unpack_kind_site_access(packed: u32) -> (u8, u32, u32) {
        (
            (packed >> 28) as u8,
            (packed >> FVA_SAMPLE_SITE_SHIFT) & FVA_SAMPLE_SITE_MAX,
            packed & FVA_SAMPLE_ACCESS_MASK,
        )
    }

    /// Stable `snake_case` label for diagnostics and JSON serialization.
    #[inline]
    #[must_use]
    pub const fn kind_name(self) -> &'static str {
        match self.kind {
            FVA_MISS_KIND_NONZERO_READ_MISS => "nonzero_read_miss",
            FVA_MISS_KIND_WP_DROPPED_WRITE => "wp_dropped_write",
            FVA_MISS_KIND_UNMAPPED_WRITE_MISS => "unmapped_write_miss",
            _ => "unknown",
        }
    }
}

/// Maximum canonical 48-bit GPU virtual address allowed by Gantry.
const MAX_BDA_EXCLUSIVE: u64 = 1u64 << 48;

/// Decoded `u32[96]` (`384` B) software BVH + `F_va` telemetry block (`#1019`, `#1067`, `#1140`).
///
/// Slots `[0..16]` match upstream `gfx10-spv` `BvhTelemetry::CountersAt` (`gantry#236`);
/// slots `[16..20]` hold Nyxia's `F_va` translation counters (`[19]` = null read misses);
/// slots `[20..24]` hold the DXIL and FSSM read and write sample cursors, `[24..56]` holds up to
/// 4 read and 4 write non-zero DXIL missed-VA samples, and `[56..88]` the same for FSSM.
/// Per-device counters are cumulative `u32` device-scope atomics since device creation and may wrap
/// on very long runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BvhTelemetrySnapshot {
    /// Non-empty `box16` child slab tests (empty `u32::MAX` slots skipped, slot `[0]`, `+0`).
    pub box16_tests: u32,
    /// Non-empty `box32` child slab tests (empty `u32::MAX` slots skipped, slot `[1]`, `+4`).
    pub box32_tests: u32,
    /// Triangle node tests entered (including bad-ray entries, slot `[2]`, `+8`).
    pub tri_tests: u32,
    /// Triangle node tests where `hit` is true (slot `[3]`, `+12`).
    pub tri_hits: u32,
    /// Non-empty box child slab tests that hit (slot `[4]`, `+16`).
    pub box_hits: u32,
    /// Active lanes reaching `invalid_blk` or `GuestVaHook` returning `0` (slot `[5]`, `+20`).
    pub invalid_nodes: u32,
    /// Active lanes in `tri_tests` where T1/T2 input guards failed or `t_denom == 0.0` (slot `[6]`, `+24`).
    pub tri_bad_or_degenerate: u32,
    /// Active lanes where `BvhAddressMode::GuestVaHook` returned `0`, a subset of `invalid_nodes` (slot `[7]`, `+28`).
    pub translate_invalid_nodes: u32,
    /// Non-empty box child tests with valid ray and non-NaN bounds where canonical `min > max` on
    /// at least one axis (slot `[8]`, `+32`).
    pub box_inverted_bounds_rejected: u32,
    /// `box_hits` whose child pointer tag matches `box16` or `box32` (slot `[9]`, `+36`).
    pub box_hit_child_box: u32,
    /// `box_hits` whose child pointer tag lies in triangle tags `0..=3` (slot `[10]`, `+40`).
    pub box_hit_child_tri: u32,
    /// `box_hits` whose child pointer tag is `6` (`InstanceNode`, slot `[11]`, `+44`).
    pub box_hit_child_instance: u32,
    /// `box_hits` with any other child pointer tag (e.g. tag `7`, slot `[12]`, `+48`).
    pub box_hit_child_other: u32,
    /// Non-empty box child tests with valid ray where at least one bound is NaN (slot `[13]`, `+52`).
    pub box_nan_bounds_rejected: u32,
    /// Non-empty box child tests where the ray failed R1 input guards (slot `[14]`, `+56`).
    pub box_ray_bad_rejected: u32,
    /// Non-empty box child tests with valid ray and valid non-inverted bounds that missed the slab
    /// test (slot `[15]`, `+60`).
    pub box_miss_slab: u32,
    /// Total `F_va(..., is_write = false)` unmapped read misses across BVH and non-BVH shaders
    /// (slot `[16]`, `+64`).
    pub fva_all_read_misses: u32,
    /// `F_va(..., is_write = true)` hits on mapped entries with `VA_ENTRY_FLAG_WRITE_PROTECTED`
    /// set (dropped to `sink_sentinel`, slot `[17]`, `+68`).
    pub fva_wp_dropped_writes: u32,
    /// `F_va(..., is_write = true)` unmapped write misses (slot `[18]`, `+72`).
    pub fva_write_misses_unmapped: u32,
    /// `F_va(0, is_write = false)` null-pointer read misses (slot `[19]`, `+76`, subset of
    /// `fva_all_read_misses`, `#1140`).
    pub fva_null_read_misses: u32,
    /// Number of valid entries in [`Self::fva_miss_samples`] (`0..=FVA_TELEMETRY_SAMPLE_COUNT`).
    pub fva_miss_sample_count: u32,
    /// Bounded rings of the first non-zero `F_va` misses of each path (`+96..+352`, `#1140`).
    pub fva_miss_samples: [FvaMissSample; FVA_TELEMETRY_SAMPLE_COUNT],
    /// Non-zero misses per path since the rings were last emptied.
    pub fva_path_misses: FvaPathMisses,
}

impl BvhTelemetrySnapshot {
    /// Derived non-BVH `F_va` read misses (`fva_all_read_misses.saturating_sub(translate_invalid_nodes)`).
    #[inline]
    #[must_use]
    pub const fn fva_read_misses_non_bvh(self) -> u32 {
        self.fva_all_read_misses
            .saturating_sub(self.translate_invalid_nodes)
    }

    /// Derived non-zero `F_va` read misses (`fva_all_read_misses.saturating_sub(fva_null_read_misses)`).
    #[inline]
    #[must_use]
    pub const fn fva_nonzero_read_misses(self) -> u32 {
        self.fva_all_read_misses
            .saturating_sub(self.fva_null_read_misses)
    }

    /// Slice of populated missed-VA samples (`0..=FVA_TELEMETRY_SAMPLE_COUNT`).
    #[inline]
    #[must_use]
    pub fn fva_miss_samples_slice(&self) -> &[FvaMissSample] {
        let n = (self.fva_miss_sample_count as usize).min(FVA_TELEMETRY_SAMPLE_COUNT);
        &self.fva_miss_samples[..n]
    }

    /// Decode from 20 `u32` words in fixed Gantry (`[0..16]`) + Nyxia `F_va` (`[16..20]`) order.
    #[inline]
    #[must_use]
    pub const fn from_words(words: [u32; BVH_TELEMETRY_COUNTER_COUNT]) -> Self {
        Self {
            box16_tests: words[0],
            box32_tests: words[1],
            tri_tests: words[2],
            tri_hits: words[3],
            box_hits: words[4],
            invalid_nodes: words[5],
            tri_bad_or_degenerate: words[6],
            translate_invalid_nodes: words[7],
            box_inverted_bounds_rejected: words[8],
            box_hit_child_box: words[9],
            box_hit_child_tri: words[10],
            box_hit_child_instance: words[11],
            box_hit_child_other: words[12],
            box_nan_bounds_rejected: words[13],
            box_ray_bad_rejected: words[14],
            box_miss_slab: words[15],
            fva_all_read_misses: words[16],
            fva_wp_dropped_writes: words[17],
            fva_write_misses_unmapped: words[18],
            fva_null_read_misses: words[19],
            fva_miss_sample_count: 0,
            fva_path_misses: FvaPathMisses {
                dxil_read: 0,
                dxil_write: 0,
                fssm_read: 0,
                fssm_write: 0,
            },
            fva_miss_samples: [FvaMissSample {
                path: FvaSamplePath::Dxil,
                guest_va: 0,
                kind: 0,
                access_bytes: 0,
                site: 0,
                shader_tag: 0,
            }; FVA_TELEMETRY_SAMPLE_COUNT],
        }
    }

    /// Decode from 384 little-endian bytes read back from the GPU telemetry buffer.
    #[inline]
    #[must_use]
    pub fn from_le_bytes(bytes: &[u8; BVH_TELEMETRY_BUFFER_BYTES as usize]) -> Self {
        let mut words = [0u32; BVH_TELEMETRY_COUNTER_COUNT];
        for (i, word) in words.iter_mut().enumerate() {
            let off = i * 4;
            *word =
                u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
        }
        let mut snap = Self::from_words(words);
        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };
        let decode_sample = |path: FvaSamplePath, base: usize| -> FvaMissSample {
            let va_lo = read_u32(base);
            let va_hi = read_u32(base + 4);
            let (kind, site, access_bytes) =
                FvaMissSample::unpack_kind_site_access(read_u32(base + 8));
            FvaMissSample {
                path,
                guest_va: u64::from(va_lo) | (u64::from(va_hi) << 32),
                kind,
                access_bytes,
                site,
                shader_tag: read_u32(base + 12),
            }
        };
        let mut out_idx = 0usize;
        let mut cursors = [[0u32; 2]; 2];
        for (path_idx, path) in FvaSamplePath::ALL.into_iter().enumerate() {
            let rings = path.rings();
            for (class, (cursor_off, ring_off)) in [
                (rings.read_cursor, rings.read_base),
                (rings.write_cursor, rings.write_base),
            ]
            .into_iter()
            .enumerate()
            {
                let cursor = read_u32(cursor_off as usize);
                cursors[path_idx][class] = cursor;
                for i in 0..(cursor as usize).min(FVA_TELEMETRY_SUBRING_COUNT) {
                    let base = (ring_off + (i as u64) * FVA_TELEMETRY_SAMPLE_STRIDE) as usize;
                    snap.fva_miss_samples[out_idx] = decode_sample(path, base);
                    out_idx += 1;
                }
            }
        }
        snap.fva_path_misses = FvaPathMisses {
            dxil_read: cursors[0][0],
            dxil_write: cursors[0][1],
            fssm_read: cursors[1][0],
            fssm_write: cursors[1][1],
        };
        snap.fva_miss_sample_count = out_idx as u32;
        snap
    }

    /// Encode the 20 counter slots back to `u32[20]` in fixed counter order.
    #[inline]
    #[must_use]
    pub const fn to_words(self) -> [u32; BVH_TELEMETRY_COUNTER_COUNT] {
        [
            self.box16_tests,
            self.box32_tests,
            self.tri_tests,
            self.tri_hits,
            self.box_hits,
            self.invalid_nodes,
            self.tri_bad_or_degenerate,
            self.translate_invalid_nodes,
            self.box_inverted_bounds_rejected,
            self.box_hit_child_box,
            self.box_hit_child_tri,
            self.box_hit_child_instance,
            self.box_hit_child_other,
            self.box_nan_bounds_rejected,
            self.box_ray_bad_rejected,
            self.box_miss_slab,
            self.fva_all_read_misses,
            self.fva_wp_dropped_writes,
            self.fva_write_misses_unmapped,
            self.fva_null_read_misses,
        ]
    }

    /// Accumulate two snapshots with saturating `u32` addition (for multi-device aggregation),
    /// preserving up to [`FVA_TELEMETRY_SAMPLE_COUNT`] missed-VA samples in order.
    #[inline]
    #[must_use]
    pub const fn saturating_add(self, other: Self) -> Self {
        let mut merged = [FvaMissSample {
            path: FvaSamplePath::Dxil,
            guest_va: 0,
            kind: 0,
            access_bytes: 0,
            site: 0,
            shader_tag: 0,
        }; FVA_TELEMETRY_SAMPLE_COUNT];
        let self_n = if (self.fva_miss_sample_count as usize) < FVA_TELEMETRY_SAMPLE_COUNT {
            self.fva_miss_sample_count as usize
        } else {
            FVA_TELEMETRY_SAMPLE_COUNT
        };
        let other_n = if (other.fva_miss_sample_count as usize) < FVA_TELEMETRY_SAMPLE_COUNT {
            other.fva_miss_sample_count as usize
        } else {
            FVA_TELEMETRY_SAMPLE_COUNT
        };
        // Each path keeps its own 4-read + 4-write capacity across multi-device merges, so one
        // ring's samples cannot starve another's.
        let mut out_n = 0usize;
        let mut group = 0usize;
        while group < 4 {
            let path = FvaSamplePath::ALL[group / 2];
            let reads = group % 2 == 0;
            let mut taken = 0usize;
            let mut i = 0usize;
            while i < self_n + other_n && taken < FVA_TELEMETRY_SUBRING_COUNT {
                let sample = if i < self_n {
                    self.fva_miss_samples[i]
                } else {
                    other.fva_miss_samples[i - self_n]
                };
                if sample.path as u8 == path as u8
                    && (sample.kind == FVA_MISS_KIND_NONZERO_READ_MISS) == reads
                {
                    merged[out_n] = sample;
                    out_n += 1;
                    taken += 1;
                }
                i += 1;
            }
            group += 1;
        }
        Self {
            box16_tests: self.box16_tests.saturating_add(other.box16_tests),
            box32_tests: self.box32_tests.saturating_add(other.box32_tests),
            tri_tests: self.tri_tests.saturating_add(other.tri_tests),
            tri_hits: self.tri_hits.saturating_add(other.tri_hits),
            box_hits: self.box_hits.saturating_add(other.box_hits),
            invalid_nodes: self.invalid_nodes.saturating_add(other.invalid_nodes),
            tri_bad_or_degenerate: self
                .tri_bad_or_degenerate
                .saturating_add(other.tri_bad_or_degenerate),
            translate_invalid_nodes: self
                .translate_invalid_nodes
                .saturating_add(other.translate_invalid_nodes),
            box_inverted_bounds_rejected: self
                .box_inverted_bounds_rejected
                .saturating_add(other.box_inverted_bounds_rejected),
            box_hit_child_box: self
                .box_hit_child_box
                .saturating_add(other.box_hit_child_box),
            box_hit_child_tri: self
                .box_hit_child_tri
                .saturating_add(other.box_hit_child_tri),
            box_hit_child_instance: self
                .box_hit_child_instance
                .saturating_add(other.box_hit_child_instance),
            box_hit_child_other: self
                .box_hit_child_other
                .saturating_add(other.box_hit_child_other),
            box_nan_bounds_rejected: self
                .box_nan_bounds_rejected
                .saturating_add(other.box_nan_bounds_rejected),
            box_ray_bad_rejected: self
                .box_ray_bad_rejected
                .saturating_add(other.box_ray_bad_rejected),
            box_miss_slab: self.box_miss_slab.saturating_add(other.box_miss_slab),
            fva_all_read_misses: self
                .fva_all_read_misses
                .saturating_add(other.fva_all_read_misses),
            fva_wp_dropped_writes: self
                .fva_wp_dropped_writes
                .saturating_add(other.fva_wp_dropped_writes),
            fva_write_misses_unmapped: self
                .fva_write_misses_unmapped
                .saturating_add(other.fva_write_misses_unmapped),
            fva_null_read_misses: self
                .fva_null_read_misses
                .saturating_add(other.fva_null_read_misses),
            fva_miss_sample_count: out_n as u32,
            fva_miss_samples: merged,
            fva_path_misses: FvaPathMisses {
                dxil_read: self
                    .fva_path_misses
                    .dxil_read
                    .saturating_add(other.fva_path_misses.dxil_read),
                dxil_write: self
                    .fva_path_misses
                    .dxil_write
                    .saturating_add(other.fva_path_misses.dxil_write),
                fssm_read: self
                    .fva_path_misses
                    .fssm_read
                    .saturating_add(other.fva_path_misses.fssm_read),
                fssm_write: self
                    .fva_path_misses
                    .fssm_write
                    .saturating_add(other.fva_path_misses.fssm_write),
            },
        }
    }

    /// Return `true` when every counter slot and the sample count are zero.
    #[inline]
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.box16_tests == 0
            && self.box32_tests == 0
            && self.tri_tests == 0
            && self.tri_hits == 0
            && self.box_hits == 0
            && self.invalid_nodes == 0
            && self.tri_bad_or_degenerate == 0
            && self.translate_invalid_nodes == 0
            && self.box_inverted_bounds_rejected == 0
            && self.box_hit_child_box == 0
            && self.box_hit_child_tri == 0
            && self.box_hit_child_instance == 0
            && self.box_hit_child_other == 0
            && self.box_nan_bounds_rejected == 0
            && self.box_ray_bad_rejected == 0
            && self.box_miss_slab == 0
            && self.fva_all_read_misses == 0
            && self.fva_wp_dropped_writes == 0
            && self.fva_write_misses_unmapped == 0
            && self.fva_null_read_misses == 0
            && self.fva_miss_sample_count == 0
    }
}

struct AllocatedBuffers {
    counter_buf: BufferId,
    staging_buf: BufferId,
    bda: u64,
}

/// Fence waits one owner may give up on before it stops submitting. Each one leaves the handles of
/// its unfinished copy allocated, so this bounds what a slow device can make the owner leak.
pub(crate) const MAX_TIMED_OUT_WAITS: u32 = 4;

struct BufferInner {
    buffers: Option<AllocatedBuffers>,
    init_failed: bool,
    readback_wait_failed: bool,
    timed_out_waits: u32,
    destroyed: bool,
    session_epoch: u64,
}

struct ReadbackOutcome {
    snapshot: Option<BvhTelemetrySnapshot>,
    /// The copy was submitted and its wait failed, so it may still be in flight.
    wait_error: Option<GpuError>,
}

/// Why [`allocate_zeroed_buffers`] produced no buffers.
enum InitFailure {
    /// The wait for the zeroing copy timed out; a later attempt may succeed.
    TimedOut,
    Lasting,
}

/// Global session tracking state (mirrors `GLOBAL_RT_TIMESTAMPS`).
#[derive(Default)]
struct GlobalBvhTelemetryState {
    epoch: u64,
    /// Cumulative snapshot folded from devices already torn down during the current session.
    retired: Option<BvhTelemetrySnapshot>,
}

static BVH_TELEMETRY_SESSION_EPOCH: AtomicU64 = AtomicU64::new(0);
static GLOBAL_BVH_TELEMETRY: OnceLock<Mutex<GlobalBvhTelemetryState>> = OnceLock::new();
static LIVE_BVH_TELEMETRY: OnceLock<Mutex<Vec<Weak<BvhTelemetryBuffer>>>> = OnceLock::new();

fn global_bvh_telemetry() -> &'static Mutex<GlobalBvhTelemetryState> {
    GLOBAL_BVH_TELEMETRY.get_or_init(|| Mutex::new(GlobalBvhTelemetryState::default()))
}

fn live_bvh_telemetry() -> &'static Mutex<Vec<Weak<BvhTelemetryBuffer>>> {
    LIVE_BVH_TELEMETRY.get_or_init(|| Mutex::new(Vec::new()))
}

/// Every registered telemetry buffer that is still alive.
pub(super) fn live_bvh_telemetry_buffers() -> Vec<Arc<BvhTelemetryBuffer>> {
    live_bvh_telemetry()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .iter()
        .filter_map(Weak::upgrade)
        .collect()
}

fn register_live_buffer(buf: &Arc<BvhTelemetryBuffer>) {
    let mut reg = live_bvh_telemetry()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    reg.retain(|w| w.strong_count() > 0);
    reg.push(Arc::downgrade(buf));
}

/// Reset the process-global BVH telemetry accumulator and advance the session epoch at the start
/// of a boot-probe session so snapshots from prior sessions cannot leak across boundaries.
pub fn begin_bvh_telemetry_session() {
    let mut global = global_bvh_telemetry()
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    global.epoch = global.epoch.wrapping_add(1).max(1);
    BVH_TELEMETRY_SESSION_EPOCH.store(global.epoch, Ordering::Release);
    global.retired = None;
}

/// Read back and aggregate cumulative BVH telemetry counters across all live allocated device
/// buffers plus any devices already quiesced during the current session.
///
/// Returns `None` when no counter buffer was allocated (or all readbacks failed). Never panics or
/// fails the probe.
#[must_use]
pub fn snapshot_global_bvh_telemetry() -> Option<BvhTelemetrySnapshot> {
    let live: Vec<Arc<BvhTelemetryBuffer>> = {
        let mut reg = live_bvh_telemetry()
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let mut out = Vec::with_capacity(reg.len());
        reg.retain(|w| match w.upgrade() {
            Some(arc) => {
                out.push(arc);
                true
            }
            None => false,
        });
        out
    };
    let mut combined: Option<BvhTelemetrySnapshot> = global_bvh_telemetry()
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .retired;
    for buf in live {
        if let Some(snap) = buf.readback() {
            combined = Some(match combined {
                Some(cur) => cur.saturating_add(snap),
                None => snap,
            });
        }
    }
    combined
}

/// Device-scoped lazy owner for the 256-byte (`u32[64]`) software BVH + `F_va` telemetry buffer.
///
/// Allocates **zero** host buffers when `bvh_telemetry_enabled` is false (default).
type MissSampleLogger = Box<dyn Fn(&BvhTelemetrySnapshot) -> bool + Send + Sync>;

pub struct BvhTelemetryBuffer {
    host: Arc<dyn HostGpu>,
    has_buffers: AtomicBool,
    cached_bda: AtomicU64,
    miss_samples_logged: AtomicBool,
    miss_sample_logger: OnceLock<MissSampleLogger>,
    inner: Mutex<BufferInner>,
    /// Position of the per-submit counter deltas.
    pub(super) sampler: Mutex<super::bvh_counter_delta::CounterSampler>,
}

impl BvhTelemetryBuffer {
    /// Construct a lazy, zero-allocation telemetry buffer owner registered for global snapshots.
    #[must_use]
    pub fn new(host: Arc<dyn HostGpu>) -> Arc<Self> {
        let arc = Self::new_with_registration(host, true);
        arc
    }

    /// Construct a standalone telemetry buffer owner (for unit tests without global registry noise).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn new_isolated(host: Arc<dyn HostGpu>) -> Arc<Self> {
        Self::new_with_registration(host, false)
    }

    fn new_with_registration(host: Arc<dyn HostGpu>, register: bool) -> Arc<Self> {
        let arc = Arc::new(Self {
            host,
            has_buffers: AtomicBool::new(false),
            cached_bda: AtomicU64::new(0),
            miss_samples_logged: AtomicBool::new(false),
            miss_sample_logger: OnceLock::new(),
            sampler: Mutex::default(),
            inner: Mutex::new(BufferInner {
                buffers: None,
                init_failed: false,
                readback_wait_failed: false,
                timed_out_waits: 0,
                destroyed: false,
                session_epoch: BVH_TELEMETRY_SESSION_EPOCH.load(Ordering::Acquire),
            }),
        });
        if register {
            register_live_buffer(&arc);
        }
        arc
    }

    /// Register a one-shot callback invoked on readback when non-zero `F_va` miss samples are
    /// observed (`#1140`), ensuring both direct and `snapshot_global_bvh_telemetry()` readbacks
    /// emit classified diagnostics without retaining strong device cycles.
    ///
    /// The callback returns `true` when it actually emitted diagnostics (consuming the one-shot
    /// token), or `false` when suppressed (e.g. `NYXIA_RT_DIAG_VALIDATE` disabled) so the token
    /// is not burned by a non-diagnostic readback (`#1143`).
    pub fn set_miss_sample_logger<F>(&self, logger: F)
    where
        F: Fn(&BvhTelemetrySnapshot) -> bool + Send + Sync + 'static,
    {
        let _ = self.miss_sample_logger.set(Box::new(logger));
    }

    fn maybe_log_miss_samples(&self, snap: &BvhTelemetrySnapshot) {
        if snap.fva_miss_sample_count > 0
            && !self.miss_samples_logged.load(Ordering::Acquire)
            && let Some(logger) = self.miss_sample_logger.get()
            && self.claim_miss_sample_log_once()
            && !logger(snap)
        {
            self.miss_samples_logged.store(false, Ordering::Release);
        }
    }

    /// Return `true` if host counter + staging buffers have been allocated.
    #[inline]
    #[must_use]
    pub fn has_allocated_host_resources(&self) -> bool {
        self.has_buffers.load(Ordering::Acquire)
    }

    /// Fast lock-free read of the counter-buffer BDA (`0` if unallocated, disabled, or destroyed).
    #[inline]
    #[must_use]
    pub fn bda_if_allocated(&self) -> u64 {
        self.cached_bda.load(Ordering::Acquire)
    }

    /// Ensure the zero-initialized `u32[20]` counter buffer is allocated and return its canonical
    /// non-zero 48-bit BDA. Returns `None` (zero allocation) when `enabled` is `false`, or when
    /// the host lacks `buffer_device_address` or initialization fails.
    pub fn ensure_bda(&self, enabled: bool) -> Option<u64> {
        if !enabled {
            return None;
        }
        let fast = self.cached_bda.load(Ordering::Acquire);
        if fast != 0 {
            return Some(fast);
        }
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(ref b) = inner.buffers {
            return Some(b.bda);
        }
        if inner.init_failed || inner.destroyed {
            return None;
        }
        match allocate_zeroed_buffers(&*self.host) {
            Ok(bufs) => {
                let bda = bufs.bda;
                inner.buffers = Some(bufs);
                inner.session_epoch = BVH_TELEMETRY_SESSION_EPOCH.load(Ordering::Acquire);
                self.cached_bda.store(bda, Ordering::Release);
                self.has_buffers.store(true, Ordering::Release);
                Some(bda)
            }
            Err(InitFailure::TimedOut) => {
                inner.timed_out_waits += 1;
                inner.init_failed = inner.timed_out_waits >= MAX_TIMED_OUT_WAITS;
                None
            }
            Err(InitFailure::Lasting) => {
                inner.init_failed = true;
                None
            }
        }
    }

    /// Claim the one-shot diagnostic log token for printing non-zero `F_va` miss samples once
    /// per device buffer under `NYXIA_RT_DIAG_VALIDATE=1` (`#1140`).
    #[inline]
    #[must_use]
    pub(crate) fn claim_miss_sample_log_once(&self) -> bool {
        !self.miss_samples_logged.swap(true, Ordering::AcqRel)
    }

    /// Read back the cumulative `u32[64]` counter and miss-sample block via a staging copy and fence wait.
    ///
    /// Returns `None` if unallocated, destroyed, or any host operation fails (never fails a probe
    /// or `frame_inspect` capture).
    #[must_use]
    pub fn readback(&self) -> Option<BvhTelemetrySnapshot> {
        self.readback_with(false)
    }

    /// [`Self::readback`], then empty the miss-sample rings in the same submission so they fill
    /// again. The returned snapshot holds the samples from before.
    pub(super) fn readback_and_rearm(&self) -> Option<BvhTelemetrySnapshot> {
        self.readback_with(true)
    }

    fn readback_with(&self, rearm: bool) -> Option<BvhTelemetrySnapshot> {
        if !self.has_allocated_host_resources() {
            return None;
        }
        let snap = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if inner.destroyed || inner.readback_wait_failed {
                return None;
            }
            let bufs = inner.buffers.as_ref()?;
            let outcome = readback_buffers(&*self.host, bufs, rearm);
            if let Some(error) = outcome.wait_error {
                self.retire_unfinished_readback(&mut inner, error);
            }
            outcome.snapshot
        };
        if let Some(ref s) = snap {
            self.maybe_log_miss_samples(s);
            if rearm {
                // The refilled rings are new samples and get their own log lines.
                self.miss_samples_logged.store(false, Ordering::Release);
            }
        }
        snap
    }

    /// After a readback wait failed: a timeout is temporary, so leave the staging buffer the copy
    /// may still write and take a new one. Anything else, or too many timeouts, ends readback.
    fn retire_unfinished_readback(&self, inner: &mut BufferInner, error: GpuError) {
        if error == GpuError::Timeout {
            inner.timed_out_waits += 1;
            if inner.timed_out_waits < MAX_TIMED_OUT_WAITS
                && let Some(bufs) = inner.buffers.as_mut()
                && let Ok(staging_buf) = self.host.create_buffer(&staging_buffer_desc())
            {
                bufs.staging_buf = staging_buf;
                return;
            }
        }
        inner.readback_wait_failed = true;
    }

    /// Capture the final cumulative snapshot (when matching the current session epoch) and destroy
    /// host buffers after the owning device has quiesced via `wait_idle()`.
    pub fn destroy_after_quiesce(&self) {
        let (final_snap, epoch, to_destroy) = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if inner.destroyed {
                return;
            }
            inner.destroyed = true;
            self.cached_bda.store(0, Ordering::Release);
            let outcome = if inner.readback_wait_failed {
                ReadbackOutcome {
                    snapshot: None,
                    wait_error: Some(GpuError::DeviceLost),
                }
            } else {
                inner.buffers.as_ref().map_or(
                    ReadbackOutcome {
                        snapshot: None,
                        wait_error: None,
                    },
                    |bufs| readback_buffers(&*self.host, bufs, false),
                )
            };
            if outcome.wait_error.is_some() {
                inner.readback_wait_failed = true;
            }
            let bufs = inner.buffers.take();
            self.has_buffers.store(false, Ordering::Release);
            if outcome.wait_error.is_some() {
                // Fail closed: readback submission did not confirm completion; do not destroy
                // `counter_buf` or `staging_buf` while the GPU may still touch them.
                (None, inner.session_epoch, None)
            } else {
                (outcome.snapshot, inner.session_epoch, bufs)
            }
        };
        if let Some(snap) = final_snap {
            self.maybe_log_miss_samples(&snap);
            let mut global = global_bvh_telemetry()
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            if global.epoch == epoch {
                global.retired = Some(match global.retired {
                    Some(cur) => cur.saturating_add(snap),
                    None => snap,
                });
            }
        }
        if let Some(bufs) = to_destroy {
            self.host.destroy_buffer(bufs.counter_buf);
            self.host.destroy_buffer(bufs.staging_buf);
        }
    }

    /// Mark host buffers leaked/unusable when device `wait_idle()` failed during teardown.
    pub fn fail_closed_on_quiesce_failure(&self) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.destroyed = true;
        inner.buffers = None;
        self.cached_bda.store(0, Ordering::Release);
        self.has_buffers.store(false, Ordering::Release);
    }
}

impl Drop for BvhTelemetryBuffer {
    fn drop(&mut self) {
        if !self.has_allocated_host_resources() {
            return;
        }
        if self.host.wait_idle().is_ok() {
            self.destroy_after_quiesce();
        } else {
            self.fail_closed_on_quiesce_failure();
        }
    }
}

fn staging_buffer_desc() -> BufferDesc {
    BufferDesc::new(
        BVH_TELEMETRY_BUFFER_BYTES,
        BufferUsage {
            copy_dest: true,
            ..BufferUsage::default()
        },
    )
    .in_memory(MemoryClass::Readback)
}

fn allocate_zeroed_buffers(host: &dyn HostGpu) -> Result<AllocatedBuffers, InitFailure> {
    let counter_desc = BufferDesc::new(
        BVH_TELEMETRY_BUFFER_BYTES,
        BufferUsage {
            unordered_access: true,
            copy_source: true,
            copy_dest: true,
            ..BufferUsage::default()
        },
    )
    .in_memory(MemoryClass::Device);
    let counter_buf = host
        .create_buffer(&counter_desc)
        .map_err(|_| InitFailure::Lasting)?;
    let bda = match host.buffer_address(counter_buf) {
        Ok(addr) if addr != 0 && addr < MAX_BDA_EXCLUSIVE => addr,
        _ => {
            host.destroy_buffer(counter_buf);
            return Err(InitFailure::Lasting);
        }
    };

    let staging_buf = match host.create_buffer(&staging_buffer_desc()) {
        Ok(id) => id,
        Err(_) => {
            host.destroy_buffer(counter_buf);
            return Err(InitFailure::Lasting);
        }
    };

    // Zero-initialize via an Upload staging copy + fence wait so both `VkHost` and `MockHost`
    // start from `[0u32; 20]` regardless of `transfer_clears_and_resolve`.
    let zero_desc = BufferDesc::new(
        BVH_TELEMETRY_BUFFER_BYTES,
        BufferUsage {
            copy_source: true,
            ..BufferUsage::default()
        },
    )
    .in_memory(MemoryClass::Upload);
    let zero_buf = match host.create_buffer(&zero_desc) {
        Ok(id) => id,
        Err(_) => {
            host.destroy_buffer(staging_buf);
            host.destroy_buffer(counter_buf);
            return Err(InitFailure::Lasting);
        }
    };
    let zero_written = host
        .map_buffer(zero_buf, 0, BVH_TELEMETRY_BUFFER_BYTES)
        .and_then(|mut mapped| {
            let zeros = [0u8; BVH_TELEMETRY_BUFFER_BYTES as usize];
            let r = mapped.write(0, &zeros);
            host.unmap_buffer(mapped);
            r
        })
        .is_ok();

    let mut submitted_ok = false;
    let mut wait_ok = false;
    let mut timed_out = false;
    let init_ok = zero_written && {
        match (
            host.create_command_list(CommandListKind::Compute),
            host.create_fence(0),
        ) {
            (Ok(cmd), Ok(fence)) => {
                let copy = BufferCopy {
                    src: BufferRange::new(zero_buf, 0, BVH_TELEMETRY_BUFFER_BYTES),
                    dst_buffer: counter_buf,
                    dst_offset: 0,
                };
                let recorded = host.begin_command_list(cmd).is_ok()
                    && host.copy_buffer(cmd, &copy).is_ok()
                    && if host.features().global_barriers {
                        let barrier = [GlobalBarrier::new(
                            SyncStages::COPY,
                            MemoryAccess::COPY_WRITE,
                            SyncStages::COMPUTE_SHADING,
                            MemoryAccess::SHADER_READ | MemoryAccess::SHADER_WRITE,
                        )];
                        host.global_barriers(cmd, &barrier).is_ok()
                    } else {
                        let barrier = [Barrier::buffer(
                            counter_buf,
                            ResourceState::CopyDest,
                            ResourceState::UnorderedAccess,
                        )];
                        host.barriers(cmd, &barrier).is_ok()
                    }
                    && host.end_command_list(cmd).is_ok();
                if recorded {
                    let cmds = [cmd];
                    let submit = SubmitDesc::new(&cmds).signalling(fence, 1);
                    if host.submit(&submit).is_ok() {
                        submitted_ok = true;
                        let waited = host.wait_fence(fence, 1, Some(DIAG_READBACK_TIMEOUT_NS));
                        wait_ok = waited.is_ok();
                        timed_out = waited == Err(GpuError::Timeout);
                    }
                }
                if submitted_ok && !wait_ok {
                    // Fail closed: copy may still be in flight; do not destroy cmd or fence.
                    false
                } else {
                    host.destroy_command_list(cmd);
                    host.destroy_fence(fence);
                    submitted_ok && wait_ok
                }
            }
            (cmd_res, fence_res) => {
                if let Ok(cmd) = cmd_res {
                    host.destroy_command_list(cmd);
                }
                if let Ok(fence) = fence_res {
                    host.destroy_fence(fence);
                }
                false
            }
        }
    };
    if submitted_ok && !wait_ok {
        // Fail closed: do NOT destroy zero_buf, staging_buf, or counter_buf while the
        // submitted init copy may still be in flight on the GPU.
        return Err(if timed_out {
            InitFailure::TimedOut
        } else {
            InitFailure::Lasting
        });
    }
    host.destroy_buffer(zero_buf);

    if !init_ok {
        host.destroy_buffer(staging_buf);
        host.destroy_buffer(counter_buf);
        return Err(InitFailure::Lasting);
    }

    Ok(AllocatedBuffers {
        counter_buf,
        staging_buf,
        bda,
    })
}

/// Bytes the re-arm zeroes: every sample cursor and ring.
const REARM_OFFSET: u64 = FVA_TELEMETRY_OFFSET_READ_SAMPLE_CURSOR;
const REARM_BYTES: u64 = FVA_TELEMETRY_OFFSET_FSSM_WRITE_SAMPLES_BASE
    + (FVA_TELEMETRY_SUBRING_COUNT as u64) * FVA_TELEMETRY_SAMPLE_STRIDE
    - REARM_OFFSET;

/// A zero-filled upload buffer for the re-arm copy, or `None` if the host cannot provide one.
fn create_rearm_source(host: &dyn HostGpu) -> Option<BufferId> {
    let desc = BufferDesc::new(
        REARM_BYTES,
        BufferUsage {
            copy_source: true,
            ..BufferUsage::default()
        },
    )
    .in_memory(MemoryClass::Upload);
    let buffer = host.create_buffer(&desc).ok()?;
    let written = host
        .map_buffer(buffer, 0, REARM_BYTES)
        .and_then(|mut mapped| {
            let result = mapped.write(0, &[0u8; REARM_BYTES as usize]);
            host.unmap_buffer(mapped);
            result
        });
    if written.is_err() {
        host.destroy_buffer(buffer);
        return None;
    }
    Some(buffer)
}

/// Record the zeroing of the sample rings, after the copy that read them.
fn record_rearm(
    host: &dyn HostGpu,
    cmd: CommandListId,
    counter_buf: BufferId,
    zeros: BufferId,
) -> bool {
    let barrier = |before: ResourceState,
                   after: ResourceState,
                   sync: [SyncStages; 2],
                   access: [MemoryAccess; 2]| {
        if host.features().global_barriers {
            host.global_barriers(
                cmd,
                &[GlobalBarrier::new(sync[0], access[0], sync[1], access[1])],
            )
        } else {
            host.barriers(cmd, &[Barrier::buffer(counter_buf, before, after)])
        }
        .is_ok()
    };
    barrier(
        ResourceState::CopySource,
        ResourceState::CopyDest,
        [SyncStages::COPY, SyncStages::COPY],
        [MemoryAccess::COPY_READ, MemoryAccess::COPY_WRITE],
    ) && host
        .copy_buffer(
            cmd,
            &BufferCopy {
                src: BufferRange::new(zeros, 0, REARM_BYTES),
                dst_buffer: counter_buf,
                dst_offset: REARM_OFFSET,
            },
        )
        .is_ok()
        && barrier(
            ResourceState::CopyDest,
            ResourceState::UnorderedAccess,
            [SyncStages::COPY, SyncStages::COMPUTE_SHADING],
            [
                MemoryAccess::COPY_WRITE,
                MemoryAccess::SHADER_READ | MemoryAccess::SHADER_WRITE,
            ],
        )
}

fn readback_buffers(host: &dyn HostGpu, bufs: &AllocatedBuffers, rearm: bool) -> ReadbackOutcome {
    let Ok(cmd) = host.create_command_list(CommandListKind::Compute) else {
        return ReadbackOutcome {
            snapshot: None,
            wait_error: None,
        };
    };
    let fence = match host.create_fence(0) {
        Ok(f) => f,
        Err(_) => {
            host.destroy_command_list(cmd);
            return ReadbackOutcome {
                snapshot: None,
                wait_error: None,
            };
        }
    };
    let copy = BufferCopy {
        src: BufferRange::new(bufs.counter_buf, 0, BVH_TELEMETRY_BUFFER_BYTES),
        dst_buffer: bufs.staging_buf,
        dst_offset: 0,
    };
    // Without a zero source the read still happens; the rings just keep their old samples.
    let zeros = if rearm {
        create_rearm_source(host)
    } else {
        None
    };
    let recorded = host.begin_command_list(cmd).is_ok()
        && if host.features().global_barriers {
            let barrier = [GlobalBarrier::new(
                SyncStages::COMPUTE_SHADING,
                MemoryAccess::SHADER_WRITE,
                SyncStages::COPY,
                MemoryAccess::COPY_READ,
            )];
            host.global_barriers(cmd, &barrier).is_ok()
        } else {
            let barrier = [Barrier::buffer(
                bufs.counter_buf,
                ResourceState::UnorderedAccess,
                ResourceState::CopySource,
            )];
            host.barriers(cmd, &barrier).is_ok()
        }
        && host.copy_buffer(cmd, &copy).is_ok()
        && zeros.is_none_or(|zeros| record_rearm(host, cmd, bufs.counter_buf, zeros))
        && host.end_command_list(cmd).is_ok();
    let mut submitted_ok = false;
    let mut wait_error = None;
    if recorded {
        let cmds = [cmd];
        let submit = SubmitDesc::new(&cmds).signalling(fence, 1);
        if host.submit(&submit).is_ok() {
            submitted_ok = true;
            wait_error = host
                .wait_fence(fence, 1, Some(DIAG_READBACK_TIMEOUT_NS))
                .err();
        }
    }
    if wait_error.is_some() {
        // Fail closed: readback submission did not confirm completion; do not destroy cmd or fence.
        return ReadbackOutcome {
            snapshot: None,
            wait_error,
        };
    }
    host.destroy_command_list(cmd);
    host.destroy_fence(fence);
    // Kept above when the wait failed: the copy may still be reading it.
    if let Some(zeros) = zeros {
        host.destroy_buffer(zeros);
    }
    if !submitted_ok {
        return ReadbackOutcome {
            snapshot: None,
            wait_error: None,
        };
    }
    let mut raw = [0u8; BVH_TELEMETRY_BUFFER_BYTES as usize];
    let read_ok = host
        .map_buffer(bufs.staging_buf, 0, BVH_TELEMETRY_BUFFER_BYTES)
        .and_then(|mut mapped| {
            let r = mapped.read(0, &mut raw);
            host.unmap_buffer(mapped);
            r
        })
        .is_ok();
    ReadbackOutcome {
        snapshot: read_ok.then(|| BvhTelemetrySnapshot::from_le_bytes(&raw)),
        wait_error: None,
    }
}
