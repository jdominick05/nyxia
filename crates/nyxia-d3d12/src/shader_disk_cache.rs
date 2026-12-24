//! Versioned, chunked zstd-compressed, checksummed, atomic disk persistence and append-only WAL
//! checkpoints for [`ShaderCache`].
//!
//! Binary format v4 (little-endian):
//! - Header (76 bytes):
//!   - `magic: [u8; 8]` = `b"NYXSPVC\0"`
//!   - `format_version: u32` = `4`
//!   - `translator_fingerprint: [u8; 32]` (build-time fingerprint over translator sources & lockfile)
//!   - `base_generation: u64` (unique non-zero id linking the base file to its `.wal` sibling)
//!   - `entry_count: u32`
//!   - `chunk_count: u32`
//!   - `compressed_len: u64` (sum of all chunks' `compressed_len`)
//!   - `uncompressed_len: u64` (sum of all chunks' `uncompressed_len`)
//! - Chunk directory (`chunk_count` records, 52 bytes each):
//!   - `compressed_len: u64`
//!   - `uncompressed_len: u64`
//!   - `entry_count: u32`
//!   - `chunk_blake3: [u8; 32]` (BLAKE3 over the chunk's compressed frame bytes)
//! - Chunk payloads (`compressed_len` bytes total):
//!   Sequence of `chunk_count` independent zstd level-1 compressed frames (~3 MiB uncompressed
//!   target each), decompressed and parsed in parallel across `std::thread::scope` workers.
//!   Entries are ordered by priority tier (Tier 0: `ExceededBudget` and `Failed`, Tier 1:
//!   `Compiled`; deterministic key order within each tier) across chunk boundaries.
//! - Entry layout inside each v4/WAL chunk:
//!   - `digest: [u8; 32]`
//!   - `stage: u8`
//!   - `tag: u8`:
//!     - `0` (`Compiled`): `has_subgroup: u8`, `subgroup_size: u32`, `inline_sampler_count: u32`,
//!       `inline_samplers: [([u32; 4], u8); inline_sampler_count]`, `has_param_widths: u8`
//!       (`0` = `None`, `1` = `Some(spec)` followed by `present_mask: u32` + `rows: [u8; 32]`),
//!       `word_count: u32`, `words: [u32; word_count]`
//!     - `1` (`ExceededBudget`): `word_count: u64`
//!     - `2` (`Failed`): `error_kind: u8`, `message_len: u32`, `message: [u8; message_len]`
//!
//! Legacy v3 files (single 96-byte header + single zstd frame, without `ParamWidthsSpec`) are
//! automatically read-migrated on load and upgraded to v4 on the next save.
//!
//! Incremental WAL format (`<path>.wal`):
//! Sequence of self-contained checksummed chunks, each with a 104-byte header:
//! - `magic: [u8; 8]` = `b"NYXSPVW\0"`
//! - `format_version: u32` = `4`
//! - `translator_fingerprint: [u8; 32]`
//! - `base_generation: u64`
//! - `entry_count: u32`
//! - `compressed_len: u64`
//! - `uncompressed_len: u64`
//! - `chunk_blake3: [u8; 32]`
//! followed by a single zstd level-1 frame of v4-encoded entries.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::shader::{
    CachedGfx10Error, CachedShaderEntry, CachedShaderErrorKind, InlineStaticSampler,
    ParamWidthsSpec, ShaderCache, ShaderCacheKey, WalFileState,
};

include!(concat!(env!("OUT_DIR"), "/shader_cache_fingerprint.rs"));

/// Persistent shader cache binary magic (`"NYXSPVC\0"`).
pub const SHADER_CACHE_MAGIC: [u8; 8] = *b"NYXSPVC\0";

/// Incremental shader cache WAL binary magic (`"NYXSPVW\0"`).
pub const SHADER_CACHE_WAL_MAGIC: [u8; 8] = *b"NYXSPVW\0";

/// Current persistent shader cache binary format version.
pub const SHADER_CACHE_FORMAT_VERSION: u32 = 4;

/// Legacy v3 format version retained for seamless read-migration.
const SHADER_CACHE_FORMAT_VERSION_V3: u32 = 3;

/// Fixed byte length of the little-endian v4 file header.
pub const SHADER_CACHE_HEADER_LEN: usize = 8 + 4 + 32 + 8 + 4 + 4 + 8 + 8;

/// Fixed byte length of the little-endian v3 file header.
const SHADER_CACHE_HEADER_LEN_V3: usize = 8 + 4 + 32 + 4 + 8 + 8 + 32;

/// Fixed byte length of one v4 chunk directory record.
const V4_CHUNK_DIR_ENTRY_LEN: usize = 8 + 8 + 4 + 32;

/// Fixed byte length of one WAL chunk header.
const WAL_CHUNK_HEADER_LEN: usize = 8 + 4 + 32 + 8 + 4 + 8 + 8 + 32;

/// Target uncompressed byte budget per independent v4 chunk (~3 MiB).
const V4_TARGET_CHUNK_UNCOMPRESSED_BYTES: usize = 3 * 1024 * 1024;

/// Default WAL file size threshold at which checkpoints compact into a fresh v4 base (64 MiB).
pub const SHADER_CACHE_WAL_COMPACT_THRESHOLD_BYTES: u64 = 64 * 1024 * 1024;

const MAX_SHADER_CACHE_BYTES_U64: u64 = 2 * 1024 * 1024 * 1024;
const MAX_SHADER_CACHE_UNCOMPRESSED_BYTES_U64: u64 = 8 * 1024 * 1024 * 1024;

const fn clamp_u64_to_usize(value: u64) -> usize {
    if value > usize::MAX as u64 {
        usize::MAX
    } else {
        value as usize
    }
}

/// Maximum serialized (compressed) persistent shader cache size in bytes (2 GiB on 64-bit).
pub const MAX_SHADER_CACHE_BYTES: usize = clamp_u64_to_usize(MAX_SHADER_CACHE_BYTES_U64);

/// Maximum decoded entry-stream size in bytes (8 GiB on 64-bit).
pub const MAX_SHADER_CACHE_UNCOMPRESSED_BYTES: usize =
    clamp_u64_to_usize(MAX_SHADER_CACHE_UNCOMPRESSED_BYTES_U64);

/// Zstd compression level used for v3, v4, and WAL entry streams.
const ZSTD_COMPRESSION_LEVEL: i32 = 1;

/// Scratch buffer size used when streaming decompressed payload bytes.
const DECOMPRESS_SCRATCH_BYTES: usize = 64 * 1024;

/// Maximum cached error message length stored per `Failed` entry.
const MAX_CACHED_ERROR_MSG_BYTES: usize = 4096;

/// Maximum distinct recovered failure labels interned process-wide (bounds leaks from
/// tampered cache files; upstream literal sets are in the hundreds).
const MAX_INTERNED_FAILURE_LABELS: usize = 512;

/// Maximum byte length of one recoverable failure label.
const MAX_FAILURE_LABEL_BYTES: usize = 256;

/// Maximum hex digits accepted for the `GFX10 code at 0x<hex>` offset prefix.
const MAX_GFX10_OFFSET_HEX_DIGITS: usize = 16;

/// Maximum inline static samplers stored per `Compiled` entry.
const MAX_INLINE_STATIC_SAMPLERS: usize = 4096;

/// Serialized byte length of one [`InlineStaticSampler`] record (`4 * u32 + u8`).
const INLINE_SAMPLER_RECORD_BYTES: usize = 17;

/// Serialized byte length of a present [`ParamWidthsSpec`] (`present_mask: u32 + rows: [u8; 32]`).
const PARAM_WIDTHS_BODY_BYTES: usize = 4 + 32;

/// Entry discriminant tags in the serialized payload.
const TAG_COMPILED: u8 = 0;
const TAG_EXCEEDED_BUDGET: u8 = 1;
const TAG_FAILED: u8 = 2;

/// Derive the sibling `<pipeline-cache>.spvcache` path for a `--pipeline-cache` file.
#[must_use]
pub fn sibling_shader_cache_path(pipeline_cache_path: &Path) -> PathBuf {
    let mut name = pipeline_cache_path.as_os_str().to_os_string();
    name.push(".spvcache");
    PathBuf::from(name)
}

/// Derive the sibling `<shader-cache>.wal` path for an incremental WAL file.
#[must_use]
pub fn sibling_shader_cache_wal_path(shader_cache_path: &Path) -> PathBuf {
    let mut name = shader_cache_path.as_os_str().to_os_string();
    name.push(".wal");
    PathBuf::from(name)
}

/// Privacy-safe outcome of loading a persistent shader cache from disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaderDiskCacheLoadStatus {
    /// File was valid and entries were loaded.
    Loaded,
    /// File did not exist yet (normal first run).
    Missing,
    /// File was corrupt, truncated, or had an invalid magic, zstd stream, or entry payload.
    Corrupt,
    /// File format version did not match a supported version (v4 or migrated v3).
    VersionMismatch,
    /// Translator fingerprint did not match the current build.
    FingerprintMismatch,
    /// Compressed payload BLAKE3 checksum did not match the header.
    ChecksumMismatch,
    /// File exceeded [`MAX_SHADER_CACHE_BYTES`] or [`MAX_SHADER_CACHE_UNCOMPRESSED_BYTES`].
    Oversize,
    /// Path was invalid, a directory, or failed I/O.
    ReadFailed,
}

impl ShaderDiskCacheLoadStatus {
    /// Stable `snake_case` token for diagnostics and summary JSON.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Loaded => "loaded",
            Self::Missing => "missing",
            Self::Corrupt => "corrupt",
            Self::VersionMismatch => "version_mismatch",
            Self::FingerprintMismatch => "fingerprint_mismatch",
            Self::ChecksumMismatch => "checksum_mismatch",
            Self::Oversize => "oversize",
            Self::ReadFailed => "read_failed",
        }
    }
}

/// Result of attempting to load a persistent [`ShaderCache`] from disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaderDiskCacheLoadOutcome {
    /// Privacy-safe load status token.
    pub status: ShaderDiskCacheLoadStatus,
    /// Number of compiled SPIR-V entries loaded.
    pub loaded_compiled: u64,
    /// Number of budget-exceeded negative entries loaded.
    pub loaded_exceeded_budget: u64,
    /// Number of compilation-failure negative entries loaded.
    pub loaded_failed: u64,
    /// Raw base file size in bytes (0 when missing or unreadable).
    pub file_bytes: u64,
}

impl ShaderDiskCacheLoadOutcome {
    const fn empty(status: ShaderDiskCacheLoadStatus) -> Self {
        Self {
            status,
            loaded_compiled: 0,
            loaded_exceeded_budget: 0,
            loaded_failed: 0,
            file_bytes: 0,
        }
    }
}

/// Result of attempting to atomically save or checkpoint a [`ShaderCache`] to disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaderDiskCacheSaveOutcome {
    /// `true` if data was written to disk; `false` if skipped (clean/empty).
    pub saved: bool,
    /// Number of entries serialized into the saved base file or appended WAL batch.
    pub saved_entries: u64,
    /// Total bytes written (full base file size on save/compaction, or WAL batch size on append).
    pub saved_bytes: u64,
    /// `true` if serialization stopped early to stay within the max size cap.
    pub truncated_at_cap: bool,
}

/// Lightweight header-only inspection of a persistent shader cache file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaderCacheHeaderInfo {
    /// File length in bytes.
    pub file_bytes: u64,
    /// Entry count recorded in the header.
    pub entry_count: u32,
    /// Whether the header's format version and translator fingerprint match this build.
    pub matches_current_build: bool,
}

/// Parsed v4 file header.
struct ParsedHeaderV4 {
    format_version: u32,
    fingerprint: [u8; 32],
    base_generation: u64,
    entry_count: u32,
    chunk_count: u32,
    compressed_len: u64,
    uncompressed_len: u64,
}

/// Parsed v4 chunk directory record.
#[derive(Clone, Copy)]
struct ChunkDirEntry {
    compressed_len: u64,
    uncompressed_len: u64,
    entry_count: u32,
    chunk_blake3: [u8; 32],
}

/// Parsed legacy v3 file header.
struct ParsedHeaderV3 {
    format_version: u32,
    fingerprint: [u8; 32],
    entry_count: u32,
    compressed_len: u64,
    uncompressed_len: u64,
    payload_blake3: [u8; 32],
}

/// Parsed WAL chunk header.
struct ParsedWalHeader {
    format_version: u32,
    fingerprint: [u8; 32],
    base_generation: u64,
    entry_count: u32,
    compressed_len: u64,
    uncompressed_len: u64,
    chunk_blake3: [u8; 32],
}

fn parse_header_v4(bytes: &[u8]) -> Result<ParsedHeaderV4, ShaderDiskCacheLoadStatus> {
    if bytes.len() < SHADER_CACHE_HEADER_LEN {
        return Err(ShaderDiskCacheLoadStatus::Corrupt);
    }
    if bytes[0..8] != SHADER_CACHE_MAGIC {
        return Err(ShaderDiskCacheLoadStatus::Corrupt);
    }
    let format_version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let mut fingerprint = [0u8; 32];
    fingerprint.copy_from_slice(&bytes[12..44]);
    let base_generation = u64::from_le_bytes(bytes[44..52].try_into().unwrap());
    let entry_count = u32::from_le_bytes(bytes[52..56].try_into().unwrap());
    let chunk_count = u32::from_le_bytes(bytes[56..60].try_into().unwrap());
    let compressed_len = u64::from_le_bytes(bytes[60..68].try_into().unwrap());
    let uncompressed_len = u64::from_le_bytes(bytes[68..76].try_into().unwrap());
    Ok(ParsedHeaderV4 {
        format_version,
        fingerprint,
        base_generation,
        entry_count,
        chunk_count,
        compressed_len,
        uncompressed_len,
    })
}

fn format_header_v4(
    fingerprint: [u8; 32],
    base_generation: u64,
    entry_count: u32,
    chunk_count: u32,
    compressed_len: u64,
    uncompressed_len: u64,
) -> [u8; SHADER_CACHE_HEADER_LEN] {
    let mut hdr = [0u8; SHADER_CACHE_HEADER_LEN];
    hdr[0..8].copy_from_slice(&SHADER_CACHE_MAGIC);
    hdr[8..12].copy_from_slice(&SHADER_CACHE_FORMAT_VERSION.to_le_bytes());
    hdr[12..44].copy_from_slice(&fingerprint);
    hdr[44..52].copy_from_slice(&base_generation.to_le_bytes());
    hdr[52..56].copy_from_slice(&entry_count.to_le_bytes());
    hdr[56..60].copy_from_slice(&chunk_count.to_le_bytes());
    hdr[60..68].copy_from_slice(&compressed_len.to_le_bytes());
    hdr[68..76].copy_from_slice(&uncompressed_len.to_le_bytes());
    hdr
}

fn parse_chunk_dir_entry(bytes: &[u8]) -> ChunkDirEntry {
    let compressed_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap());
    let uncompressed_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    let entry_count = u32::from_le_bytes(bytes[16..20].try_into().unwrap());
    let mut chunk_blake3 = [0u8; 32];
    chunk_blake3.copy_from_slice(&bytes[20..52]);
    ChunkDirEntry {
        compressed_len,
        uncompressed_len,
        entry_count,
        chunk_blake3,
    }
}

fn write_chunk_dir_entry(out: &mut [u8], entry: &ChunkDirEntry) {
    out[0..8].copy_from_slice(&entry.compressed_len.to_le_bytes());
    out[8..16].copy_from_slice(&entry.uncompressed_len.to_le_bytes());
    out[16..20].copy_from_slice(&entry.entry_count.to_le_bytes());
    out[20..52].copy_from_slice(&entry.chunk_blake3);
}

fn parse_header_v3(bytes: &[u8]) -> Result<ParsedHeaderV3, ShaderDiskCacheLoadStatus> {
    if bytes.len() < SHADER_CACHE_HEADER_LEN_V3 {
        return Err(ShaderDiskCacheLoadStatus::Corrupt);
    }
    if bytes[0..8] != SHADER_CACHE_MAGIC {
        return Err(ShaderDiskCacheLoadStatus::Corrupt);
    }
    let format_version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let mut fingerprint = [0u8; 32];
    fingerprint.copy_from_slice(&bytes[12..44]);
    let entry_count = u32::from_le_bytes(bytes[44..48].try_into().unwrap());
    let compressed_len = u64::from_le_bytes(bytes[48..56].try_into().unwrap());
    let uncompressed_len = u64::from_le_bytes(bytes[56..64].try_into().unwrap());
    let mut payload_blake3 = [0u8; 32];
    payload_blake3.copy_from_slice(&bytes[64..96]);
    Ok(ParsedHeaderV3 {
        format_version,
        fingerprint,
        entry_count,
        compressed_len,
        uncompressed_len,
        payload_blake3,
    })
}

#[cfg(test)]
fn format_header_v3(
    fingerprint: [u8; 32],
    entry_count: u32,
    compressed_len: u64,
    uncompressed_len: u64,
    payload_blake3: &[u8; 32],
) -> [u8; SHADER_CACHE_HEADER_LEN_V3] {
    let mut hdr = [0u8; SHADER_CACHE_HEADER_LEN_V3];
    hdr[0..8].copy_from_slice(&SHADER_CACHE_MAGIC);
    hdr[8..12].copy_from_slice(&SHADER_CACHE_FORMAT_VERSION_V3.to_le_bytes());
    hdr[12..44].copy_from_slice(&fingerprint);
    hdr[44..48].copy_from_slice(&entry_count.to_le_bytes());
    hdr[48..56].copy_from_slice(&compressed_len.to_le_bytes());
    hdr[56..64].copy_from_slice(&uncompressed_len.to_le_bytes());
    hdr[64..96].copy_from_slice(payload_blake3);
    hdr
}

fn parse_wal_header(bytes: &[u8]) -> Option<ParsedWalHeader> {
    if bytes.len() < WAL_CHUNK_HEADER_LEN || bytes[0..8] != SHADER_CACHE_WAL_MAGIC {
        return None;
    }
    let format_version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    let mut fingerprint = [0u8; 32];
    fingerprint.copy_from_slice(&bytes[12..44]);
    let base_generation = u64::from_le_bytes(bytes[44..52].try_into().unwrap());
    let entry_count = u32::from_le_bytes(bytes[52..56].try_into().unwrap());
    let compressed_len = u64::from_le_bytes(bytes[56..64].try_into().unwrap());
    let uncompressed_len = u64::from_le_bytes(bytes[64..72].try_into().unwrap());
    let mut chunk_blake3 = [0u8; 32];
    chunk_blake3.copy_from_slice(&bytes[72..104]);
    Some(ParsedWalHeader {
        format_version,
        fingerprint,
        base_generation,
        entry_count,
        compressed_len,
        uncompressed_len,
        chunk_blake3,
    })
}

fn format_wal_header(
    fingerprint: [u8; 32],
    base_generation: u64,
    entry_count: u32,
    compressed_len: u64,
    uncompressed_len: u64,
    chunk_blake3: &[u8; 32],
) -> [u8; WAL_CHUNK_HEADER_LEN] {
    let mut hdr = [0u8; WAL_CHUNK_HEADER_LEN];
    hdr[0..8].copy_from_slice(&SHADER_CACHE_WAL_MAGIC);
    hdr[8..12].copy_from_slice(&SHADER_CACHE_FORMAT_VERSION.to_le_bytes());
    hdr[12..44].copy_from_slice(&fingerprint);
    hdr[44..52].copy_from_slice(&base_generation.to_le_bytes());
    hdr[52..56].copy_from_slice(&entry_count.to_le_bytes());
    hdr[56..64].copy_from_slice(&compressed_len.to_le_bytes());
    hdr[64..72].copy_from_slice(&uncompressed_len.to_le_bytes());
    hdr[72..104].copy_from_slice(chunk_blake3);
    hdr
}

fn next_base_generation(prev: u64) -> u64 {
    static NEXT_GEN_SEQ: AtomicU64 = AtomicU64::new(1);
    let seq = NEXT_GEN_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0u64, |d| {
            let n = d.as_nanos();
            (n as u64) ^ ((n >> 64) as u64)
        });
    let pid = u64::from(std::process::id());
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"nyxia-spvcache-gen-v4\0");
    hasher.update(&prev.to_le_bytes());
    hasher.update(&seq.to_le_bytes());
    hasher.update(&nanos.to_le_bytes());
    hasher.update(&pid.to_le_bytes());
    let digest = hasher.finalize();
    let mut val = u64::from_le_bytes(digest.as_bytes()[0..8].try_into().unwrap());
    if val == 0 || val == prev {
        val = prev.wrapping_add(1).max(1);
    }
    val
}

/// Inspect a persistent shader cache file by reading only its header.
///
/// Supports both v4 (76-byte) and legacy v3 (96-byte) headers with zero decompression.
/// Returns `None` if the file is missing, unreadable, shorter than the header, or has an
/// invalid magic.
#[must_use]
pub fn inspect_shader_cache_header(path: &Path) -> Option<ShaderCacheHeaderInfo> {
    let mut file = File::open(path).ok()?;
    let meta = file.metadata().ok()?;
    if meta.is_dir() || meta.len() < SHADER_CACHE_HEADER_LEN as u64 {
        return None;
    }
    let mut buf = [0u8; SHADER_CACHE_HEADER_LEN_V3];
    let to_read = usize::try_from(meta.len())
        .unwrap_or(SHADER_CACHE_HEADER_LEN_V3)
        .min(SHADER_CACHE_HEADER_LEN_V3);
    file.read_exact(&mut buf[..to_read]).ok()?;
    if buf[0..8] != SHADER_CACHE_MAGIC {
        return None;
    }
    let version = u32::from_le_bytes(buf[8..12].try_into().unwrap());
    match version {
        SHADER_CACHE_FORMAT_VERSION => {
            let header = parse_header_v4(&buf[..SHADER_CACHE_HEADER_LEN]).ok()?;
            Some(ShaderCacheHeaderInfo {
                file_bytes: meta.len(),
                entry_count: header.entry_count,
                matches_current_build: header.fingerprint == SHADER_CACHE_TRANSLATOR_FINGERPRINT,
            })
        }
        SHADER_CACHE_FORMAT_VERSION_V3 => {
            if to_read < SHADER_CACHE_HEADER_LEN_V3 {
                return None;
            }
            let header = parse_header_v3(&buf[..SHADER_CACHE_HEADER_LEN_V3]).ok()?;
            Some(ShaderCacheHeaderInfo {
                file_bytes: meta.len(),
                entry_count: header.entry_count,
                matches_current_build: header.fingerprint == SHADER_CACHE_TRANSLATOR_FINGERPRINT,
            })
        }
        _ => {
            // Preserve legacy header inspection semantics for unsupported versions >= 96 bytes.
            if to_read < SHADER_CACHE_HEADER_LEN_V3 {
                return None;
            }
            let header = parse_header_v3(&buf[..SHADER_CACHE_HEADER_LEN_V3]).ok()?;
            Some(ShaderCacheHeaderInfo {
                file_bytes: meta.len(),
                entry_count: header.entry_count,
                matches_current_build: false,
            })
        }
    }
}

fn ends_with_path_separator(path: &Path) -> bool {
    let s = path.as_os_str().as_encoded_bytes();
    matches!(s.last(), Some(b'/' | b'\\'))
}

fn is_valid_cache_file_path(path: &Path) -> bool {
    !path.as_os_str().is_empty()
        && !ends_with_path_separator(path)
        && path.file_name().is_some_and(|n| !n.is_empty())
}

fn base_header_matches(path: &Path, expected_generation: u64, expected_fp: [u8; 32]) -> bool {
    if expected_generation == 0 {
        return false;
    }
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut buf = [0u8; SHADER_CACHE_HEADER_LEN];
    if file.read_exact(&mut buf).is_err() {
        return false;
    }
    let Ok(hdr) = parse_header_v4(&buf) else {
        return false;
    };
    hdr.format_version == SHADER_CACHE_FORMAT_VERSION
        && hdr.base_generation == expected_generation
        && hdr.fingerprint == expected_fp
}

/// Load a persistent [`ShaderCache`] from `path` (plus any valid sibling `<path>.wal`),
/// falling back cleanly to an empty cache on any missing, corrupt, truncated,
/// version-mismatched, fingerprint-mismatched, checksum-mismatched, or oversize base file.
#[must_use]
pub fn load_shader_cache_from_path(path: &Path) -> (ShaderCache, ShaderDiskCacheLoadOutcome) {
    load_shader_cache_from_path_with_caps_and_fp(
        path,
        MAX_SHADER_CACHE_BYTES,
        MAX_SHADER_CACHE_UNCOMPRESSED_BYTES,
        SHADER_CACHE_TRANSLATOR_FINGERPRINT,
    )
}

#[cfg(test)]
pub(crate) fn load_shader_cache_from_path_with_cap_and_fp(
    path: &Path,
    max_bytes: usize,
    expected_fingerprint: [u8; 32],
) -> (ShaderCache, ShaderDiskCacheLoadOutcome) {
    load_shader_cache_from_path_with_caps_and_fp(
        path,
        max_bytes,
        MAX_SHADER_CACHE_UNCOMPRESSED_BYTES,
        expected_fingerprint,
    )
}

pub(crate) fn load_shader_cache_from_path_with_caps_and_fp(
    path: &Path,
    max_bytes: usize,
    max_uncompressed_bytes: usize,
    expected_fingerprint: [u8; 32],
) -> (ShaderCache, ShaderDiskCacheLoadOutcome) {
    if !is_valid_cache_file_path(path) {
        return (
            ShaderCache::new(),
            ShaderDiskCacheLoadOutcome::empty(ShaderDiskCacheLoadStatus::ReadFailed),
        );
    }
    let meta = match fs::metadata(path) {
        Ok(m) => m,
        Err(err) if err.kind() == ErrorKind::NotFound => {
            return (
                ShaderCache::new(),
                ShaderDiskCacheLoadOutcome::empty(ShaderDiskCacheLoadStatus::Missing),
            );
        }
        Err(_) => {
            return (
                ShaderCache::new(),
                ShaderDiskCacheLoadOutcome::empty(ShaderDiskCacheLoadStatus::ReadFailed),
            );
        }
    };
    if meta.is_dir() {
        return (
            ShaderCache::new(),
            ShaderDiskCacheLoadOutcome::empty(ShaderDiskCacheLoadStatus::ReadFailed),
        );
    }
    let file_len = meta.len();
    if file_len > max_bytes as u64 {
        let mut outcome = ShaderDiskCacheLoadOutcome::empty(ShaderDiskCacheLoadStatus::Oversize);
        outcome.file_bytes = file_len;
        return (ShaderCache::new(), outcome);
    }
    let mut file = match File::open(path) {
        Ok(f) => f,
        Err(err) if err.kind() == ErrorKind::NotFound => {
            return (
                ShaderCache::new(),
                ShaderDiskCacheLoadOutcome::empty(ShaderDiskCacheLoadStatus::Missing),
            );
        }
        Err(_) => {
            return (
                ShaderCache::new(),
                ShaderDiskCacheLoadOutcome::empty(ShaderDiskCacheLoadStatus::ReadFailed),
            );
        }
    };
    let mut bytes = Vec::new();
    let expected_cap = usize::try_from(file_len).unwrap_or(0).min(max_bytes);
    if bytes.try_reserve_exact(expected_cap).is_err() {
        return (
            ShaderCache::new(),
            ShaderDiskCacheLoadOutcome::empty(ShaderDiskCacheLoadStatus::ReadFailed),
        );
    }
    if std::io::Read::by_ref(&mut file)
        .take((max_bytes as u64).saturating_add(1))
        .read_to_end(&mut bytes)
        .is_err()
    {
        return (
            ShaderCache::new(),
            ShaderDiskCacheLoadOutcome::empty(ShaderDiskCacheLoadStatus::ReadFailed),
        );
    }
    if bytes.len() > max_bytes {
        let mut outcome = ShaderDiskCacheLoadOutcome::empty(ShaderDiskCacheLoadStatus::Oversize);
        outcome.file_bytes = bytes.len() as u64;
        return (ShaderCache::new(), outcome);
    }

    let (mut map, mut counts, base_generation, outcome) = match decode_base_bytes_with_caps(
        &bytes,
        expected_fingerprint,
        max_bytes,
        max_uncompressed_bytes,
    ) {
        Ok(ok) => ok,
        Err((status, file_bytes)) => return status_outcome(status, file_bytes),
    };

    // Only replay a sibling `.wal` when the base file is a valid v4 file with a non-zero
    // `base_generation`. Legacy v3 migrations keep `base_generation == 0` and ignore any WAL.
    let mut wal_state = WalFileState {
        base_generation,
        wal_valid_len: 0,
        wal_needs_truncate: false,
    };
    if base_generation != 0 {
        let wal_path = sibling_shader_cache_wal_path(path);
        let replay = replay_wal_file(
            &wal_path,
            base_generation,
            expected_fingerprint,
            max_uncompressed_bytes,
            &mut map,
            &mut counts,
        );
        wal_state.wal_valid_len = replay.valid_len;
        wal_state.wal_needs_truncate = replay.needs_truncate;
    }

    let cache = ShaderCache::from_loaded_entries_with_wal(
        map,
        counts.compiled,
        counts.exceeded_budget,
        counts.failed,
        wal_state,
    );
    (
        cache,
        ShaderDiskCacheLoadOutcome {
            status: ShaderDiskCacheLoadStatus::Loaded,
            loaded_compiled: counts.compiled,
            loaded_exceeded_budget: counts.exceeded_budget,
            loaded_failed: counts.failed,
            file_bytes: outcome,
        },
    )
}

#[derive(Clone, Copy, Default)]
struct EntryCounts {
    compiled: u64,
    exceeded_budget: u64,
    failed: u64,
}

impl EntryCounts {
    fn add_entry(&mut self, entry: &CachedShaderEntry) {
        match entry {
            CachedShaderEntry::Compiled { .. } => self.compiled = self.compiled.saturating_add(1),
            CachedShaderEntry::ExceededBudget { .. } => {
                self.exceeded_budget = self.exceeded_budget.saturating_add(1)
            }
            CachedShaderEntry::Failed { .. } => self.failed = self.failed.saturating_add(1),
        }
    }

    fn sub_entry(&mut self, entry: &CachedShaderEntry) {
        match entry {
            CachedShaderEntry::Compiled { .. } => self.compiled = self.compiled.saturating_sub(1),
            CachedShaderEntry::ExceededBudget { .. } => {
                self.exceeded_budget = self.exceeded_budget.saturating_sub(1)
            }
            CachedShaderEntry::Failed { .. } => self.failed = self.failed.saturating_sub(1),
        }
    }
}

fn insert_counting(
    map: &mut HashMap<ShaderCacheKey, CachedShaderEntry>,
    counts: &mut EntryCounts,
    key: ShaderCacheKey,
    entry: CachedShaderEntry,
) {
    counts.add_entry(&entry);
    if let Some(prev) = map.insert(key, entry) {
        counts.sub_entry(&prev);
    }
}

struct WalReplayResult {
    valid_len: u64,
    needs_truncate: bool,
}

fn replay_wal_file(
    wal_path: &Path,
    expected_generation: u64,
    expected_fingerprint: [u8; 32],
    max_uncompressed_bytes: usize,
    map: &mut HashMap<ShaderCacheKey, CachedShaderEntry>,
    counts: &mut EntryCounts,
) -> WalReplayResult {
    let mut file = match File::open(wal_path) {
        Ok(f) => f,
        Err(_) => {
            return WalReplayResult {
                valid_len: 0,
                needs_truncate: false,
            };
        }
    };
    let meta = match file.metadata() {
        Ok(m) if m.is_file() => m,
        _ => {
            return WalReplayResult {
                valid_len: 0,
                needs_truncate: false,
            };
        }
    };
    let wal_len = meta.len();
    let mut offset = 0u64;
    let mut total_uncomp = 0u64;
    let mut hdr_buf = [0u8; WAL_CHUNK_HEADER_LEN];

    while offset < wal_len {
        let remaining = wal_len - offset;
        if remaining < WAL_CHUNK_HEADER_LEN as u64 {
            return WalReplayResult {
                valid_len: offset,
                needs_truncate: true,
            };
        }
        if file.read_exact(&mut hdr_buf).is_err() {
            return WalReplayResult {
                valid_len: offset,
                needs_truncate: true,
            };
        }
        let Some(hdr) = parse_wal_header(&hdr_buf) else {
            return WalReplayResult {
                valid_len: offset,
                needs_truncate: true,
            };
        };
        if hdr.format_version != SHADER_CACHE_FORMAT_VERSION
            || hdr.fingerprint != expected_fingerprint
            || hdr.base_generation != expected_generation
        {
            return WalReplayResult {
                valid_len: offset,
                needs_truncate: true,
            };
        }
        let Some(payload_end) = offset
            .checked_add(WAL_CHUNK_HEADER_LEN as u64)
            .and_then(|v| v.checked_add(hdr.compressed_len))
        else {
            return WalReplayResult {
                valid_len: offset,
                needs_truncate: true,
            };
        };
        if payload_end > wal_len {
            return WalReplayResult {
                valid_len: offset,
                needs_truncate: true,
            };
        }
        let Some(next_total_uncomp) = total_uncomp.checked_add(hdr.uncompressed_len) else {
            return WalReplayResult {
                valid_len: offset,
                needs_truncate: true,
            };
        };
        if next_total_uncomp > max_uncompressed_bytes as u64 {
            return WalReplayResult {
                valid_len: offset,
                needs_truncate: true,
            };
        }
        let Ok(comp_len) = usize::try_from(hdr.compressed_len) else {
            return WalReplayResult {
                valid_len: offset,
                needs_truncate: true,
            };
        };
        let Ok(expected_uncomp) = usize::try_from(hdr.uncompressed_len) else {
            return WalReplayResult {
                valid_len: offset,
                needs_truncate: true,
            };
        };
        let mut compressed = Vec::new();
        if compressed.try_reserve_exact(comp_len).is_err() {
            return WalReplayResult {
                valid_len: offset,
                needs_truncate: true,
            };
        }
        compressed.resize(comp_len, 0);
        if file.read_exact(&mut compressed).is_err() {
            return WalReplayResult {
                valid_len: offset,
                needs_truncate: true,
            };
        }
        let actual_hash = *blake3::hash(&compressed).as_bytes();
        if actual_hash != hdr.chunk_blake3 {
            return WalReplayResult {
                valid_len: offset,
                needs_truncate: true,
            };
        }
        let Ok(entries) = decode_chunk_entries(
            &compressed,
            hdr.uncompressed_len,
            expected_uncomp,
            hdr.entry_count,
            max_uncompressed_bytes,
            true,
        ) else {
            return WalReplayResult {
                valid_len: offset,
                needs_truncate: true,
            };
        };
        for (key, entry) in entries {
            insert_counting(map, counts, key, entry);
        }
        total_uncomp = next_total_uncomp;
        offset = payload_end;
    }

    WalReplayResult {
        valid_len: offset,
        needs_truncate: false,
    }
}

#[cfg(test)]
pub(crate) fn decode_shader_cache_bytes(
    bytes: &[u8],
    expected_fingerprint: [u8; 32],
) -> (ShaderCache, ShaderDiskCacheLoadOutcome) {
    decode_shader_cache_bytes_with_caps(
        bytes,
        expected_fingerprint,
        MAX_SHADER_CACHE_BYTES,
        MAX_SHADER_CACHE_UNCOMPRESSED_BYTES,
    )
}

#[cfg(test)]
pub(crate) fn decode_shader_cache_bytes_with_caps(
    bytes: &[u8],
    expected_fingerprint: [u8; 32],
    max_bytes: usize,
    max_uncompressed_bytes: usize,
) -> (ShaderCache, ShaderDiskCacheLoadOutcome) {
    match decode_base_bytes_with_caps(
        bytes,
        expected_fingerprint,
        max_bytes,
        max_uncompressed_bytes,
    ) {
        Ok((map, counts, base_generation, file_bytes)) => {
            let wal_state = WalFileState {
                base_generation,
                wal_valid_len: 0,
                wal_needs_truncate: false,
            };
            let cache = ShaderCache::from_loaded_entries_with_wal(
                map,
                counts.compiled,
                counts.exceeded_budget,
                counts.failed,
                wal_state,
            );
            (
                cache,
                ShaderDiskCacheLoadOutcome {
                    status: ShaderDiskCacheLoadStatus::Loaded,
                    loaded_compiled: counts.compiled,
                    loaded_exceeded_budget: counts.exceeded_budget,
                    loaded_failed: counts.failed,
                    file_bytes,
                },
            )
        }
        Err((status, file_bytes)) => status_outcome(status, file_bytes),
    }
}

type DecodedBase = (
    HashMap<ShaderCacheKey, CachedShaderEntry>,
    EntryCounts,
    u64,
    u64,
);

fn decode_base_bytes_with_caps(
    bytes: &[u8],
    expected_fingerprint: [u8; 32],
    max_bytes: usize,
    max_uncompressed_bytes: usize,
) -> Result<DecodedBase, (ShaderDiskCacheLoadStatus, u64)> {
    let file_bytes = bytes.len() as u64;
    if bytes.len() > max_bytes {
        return Err((ShaderDiskCacheLoadStatus::Oversize, file_bytes));
    }
    if bytes.len() < 12 {
        return Err((ShaderDiskCacheLoadStatus::Corrupt, file_bytes));
    }
    if bytes[0..8] != SHADER_CACHE_MAGIC {
        return Err((ShaderDiskCacheLoadStatus::Corrupt, file_bytes));
    }
    let format_version = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
    match format_version {
        SHADER_CACHE_FORMAT_VERSION => {
            decode_v4_bytes_with_caps(bytes, expected_fingerprint, max_uncompressed_bytes)
                .map_err(|status| (status, file_bytes))
        }
        SHADER_CACHE_FORMAT_VERSION_V3 => {
            decode_v3_bytes_with_caps(bytes, expected_fingerprint, max_uncompressed_bytes)
                .map_err(|status| (status, file_bytes))
        }
        _ => Err((ShaderDiskCacheLoadStatus::VersionMismatch, file_bytes)),
    }
}

fn decode_v4_bytes_with_caps(
    bytes: &[u8],
    expected_fingerprint: [u8; 32],
    max_uncompressed_bytes: usize,
) -> Result<DecodedBase, ShaderDiskCacheLoadStatus> {
    let file_bytes = bytes.len() as u64;
    let header = parse_header_v4(bytes)?;
    if header.format_version != SHADER_CACHE_FORMAT_VERSION {
        return Err(ShaderDiskCacheLoadStatus::VersionMismatch);
    }
    if header.fingerprint != expected_fingerprint {
        return Err(ShaderDiskCacheLoadStatus::FingerprintMismatch);
    }
    if header.base_generation == 0 {
        return Err(ShaderDiskCacheLoadStatus::Corrupt);
    }

    let chunk_count = header.chunk_count as usize;
    let dir_bytes = chunk_count
        .checked_mul(V4_CHUNK_DIR_ENTRY_LEN)
        .ok_or(ShaderDiskCacheLoadStatus::Corrupt)?;
    let payloads_start = SHADER_CACHE_HEADER_LEN
        .checked_add(dir_bytes)
        .ok_or(ShaderDiskCacheLoadStatus::Corrupt)?;
    if payloads_start > bytes.len() {
        return Err(ShaderDiskCacheLoadStatus::Corrupt);
    }

    let mut dirs = Vec::new();
    if dirs.try_reserve_exact(chunk_count).is_err() {
        return Err(ShaderDiskCacheLoadStatus::Corrupt);
    }
    let mut sum_compressed = 0u64;
    let mut sum_uncompressed = 0u64;
    let mut sum_entries = 0u64;
    for i in 0..chunk_count {
        let start = SHADER_CACHE_HEADER_LEN + i * V4_CHUNK_DIR_ENTRY_LEN;
        let entry = parse_chunk_dir_entry(&bytes[start..start + V4_CHUNK_DIR_ENTRY_LEN]);
        sum_compressed = sum_compressed
            .checked_add(entry.compressed_len)
            .ok_or(ShaderDiskCacheLoadStatus::Corrupt)?;
        sum_uncompressed = sum_uncompressed
            .checked_add(entry.uncompressed_len)
            .ok_or(ShaderDiskCacheLoadStatus::Corrupt)?;
        sum_entries = sum_entries
            .checked_add(u64::from(entry.entry_count))
            .ok_or(ShaderDiskCacheLoadStatus::Corrupt)?;
        dirs.push(entry);
    }

    if sum_compressed != header.compressed_len
        || sum_uncompressed != header.uncompressed_len
        || sum_entries != u64::from(header.entry_count)
    {
        return Err(ShaderDiskCacheLoadStatus::Corrupt);
    }
    let compressed_len =
        usize::try_from(header.compressed_len).map_err(|_| ShaderDiskCacheLoadStatus::Corrupt)?;
    let expected_total = payloads_start
        .checked_add(compressed_len)
        .ok_or(ShaderDiskCacheLoadStatus::Corrupt)?;
    if bytes.len() != expected_total {
        return Err(ShaderDiskCacheLoadStatus::Corrupt);
    }

    // Validate summed uncompressed length BEFORE spawning worker threads.
    if header.uncompressed_len > max_uncompressed_bytes as u64 {
        return Err(ShaderDiskCacheLoadStatus::Oversize);
    }
    let _ = usize::try_from(header.uncompressed_len)
        .map_err(|_| ShaderDiskCacheLoadStatus::Oversize)?;

    if chunk_count == 0 {
        if header.entry_count != 0 || header.compressed_len != 0 || header.uncompressed_len != 0 {
            return Err(ShaderDiskCacheLoadStatus::Corrupt);
        }
        return Ok((
            HashMap::new(),
            EntryCounts::default(),
            header.base_generation,
            file_bytes,
        ));
    }

    // Slice compressed byte ranges for each chunk.
    let mut chunk_slices: Vec<(&[u8], ChunkDirEntry)> = Vec::with_capacity(chunk_count);
    let mut cursor = payloads_start;
    for dir in dirs {
        let len =
            usize::try_from(dir.compressed_len).map_err(|_| ShaderDiskCacheLoadStatus::Corrupt)?;
        let end = cursor
            .checked_add(len)
            .ok_or(ShaderDiskCacheLoadStatus::Corrupt)?;
        chunk_slices.push((&bytes[cursor..end], dir));
        cursor = end;
    }

    let worker_count = if chunk_slices.len() <= 1 {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(chunk_slices.len())
    };

    let mut chunk_results: Vec<
        Result<Vec<(ShaderCacheKey, CachedShaderEntry)>, ShaderDiskCacheLoadStatus>,
    > = Vec::with_capacity(chunk_slices.len());
    if worker_count == 1 {
        for (slice, dir) in &chunk_slices {
            chunk_results.push(verify_and_decode_v4_chunk(
                slice,
                dir,
                max_uncompressed_bytes,
            ));
        }
    } else {
        let next_idx = AtomicUsize::new(0);
        let slices_ref = &chunk_slices;
        let next_ref = &next_idx;
        let slots: Vec<
            std::sync::Mutex<
                Option<Result<Vec<(ShaderCacheKey, CachedShaderEntry)>, ShaderDiskCacheLoadStatus>>,
            >,
        > = (0..chunk_slices.len())
            .map(|_| std::sync::Mutex::new(None))
            .collect();
        let slots_ref = &slots;
        std::thread::scope(|s| {
            for _ in 0..worker_count {
                s.spawn(move || {
                    loop {
                        let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= slices_ref.len() {
                            break;
                        }
                        let (slice, dir) = &slices_ref[idx];
                        let res = verify_and_decode_v4_chunk(slice, dir, max_uncompressed_bytes);
                        *slots_ref[idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
                    }
                });
            }
        });
        for slot in slots {
            let res = slot
                .into_inner()
                .unwrap_or_else(|e| e.into_inner())
                .unwrap_or(Err(ShaderDiskCacheLoadStatus::Corrupt));
            chunk_results.push(res);
        }
    }

    // Fail-closed: reject the whole file if any chunk failed, reporting the first error in order.
    let mut map: HashMap<ShaderCacheKey, CachedShaderEntry> = HashMap::new();
    let mut counts = EntryCounts::default();
    let initial_cap = (header.entry_count as usize).min(4096);
    if initial_cap > 0 && map.try_reserve(initial_cap).is_err() {
        return Err(ShaderDiskCacheLoadStatus::Corrupt);
    }
    for res in chunk_results {
        let entries = res?;
        for (key, entry) in entries {
            if map.try_reserve(1).is_err() {
                return Err(ShaderDiskCacheLoadStatus::Corrupt);
            }
            insert_counting(&mut map, &mut counts, key, entry);
        }
    }

    Ok((map, counts, header.base_generation, file_bytes))
}

fn verify_and_decode_v4_chunk(
    compressed: &[u8],
    dir: &ChunkDirEntry,
    max_uncompressed_bytes: usize,
) -> Result<Vec<(ShaderCacheKey, CachedShaderEntry)>, ShaderDiskCacheLoadStatus> {
    if dir.uncompressed_len > max_uncompressed_bytes as u64 {
        return Err(ShaderDiskCacheLoadStatus::Oversize);
    }
    let expected_uncomp =
        usize::try_from(dir.uncompressed_len).map_err(|_| ShaderDiskCacheLoadStatus::Oversize)?;
    let actual_hash = *blake3::hash(compressed).as_bytes();
    if actual_hash != dir.chunk_blake3 {
        return Err(ShaderDiskCacheLoadStatus::ChecksumMismatch);
    }
    decode_chunk_entries(
        compressed,
        dir.uncompressed_len,
        expected_uncomp,
        dir.entry_count,
        max_uncompressed_bytes,
        true,
    )
}

fn decode_v3_bytes_with_caps(
    bytes: &[u8],
    expected_fingerprint: [u8; 32],
    max_uncompressed_bytes: usize,
) -> Result<DecodedBase, ShaderDiskCacheLoadStatus> {
    let file_bytes = bytes.len() as u64;
    let header = parse_header_v3(bytes)?;
    if header.format_version != SHADER_CACHE_FORMAT_VERSION_V3 {
        return Err(ShaderDiskCacheLoadStatus::VersionMismatch);
    }
    if header.fingerprint != expected_fingerprint {
        return Err(ShaderDiskCacheLoadStatus::FingerprintMismatch);
    }
    let compressed_len =
        usize::try_from(header.compressed_len).map_err(|_| ShaderDiskCacheLoadStatus::Corrupt)?;
    let expected_total = SHADER_CACHE_HEADER_LEN_V3
        .checked_add(compressed_len)
        .ok_or(ShaderDiskCacheLoadStatus::Corrupt)?;
    if bytes.len() != expected_total {
        return Err(ShaderDiskCacheLoadStatus::Corrupt);
    }
    if header.uncompressed_len > max_uncompressed_bytes as u64 {
        return Err(ShaderDiskCacheLoadStatus::Oversize);
    }
    let expected_uncompressed = usize::try_from(header.uncompressed_len)
        .map_err(|_| ShaderDiskCacheLoadStatus::Oversize)?;

    // Verify BLAKE3 over the compressed payload BEFORE touching zstd.
    let compressed = &bytes[SHADER_CACHE_HEADER_LEN_V3..expected_total];
    let actual_hash = *blake3::hash(compressed).as_bytes();
    if actual_hash != header.payload_blake3 {
        return Err(ShaderDiskCacheLoadStatus::ChecksumMismatch);
    }

    let entries = decode_chunk_entries(
        compressed,
        header.uncompressed_len,
        expected_uncompressed,
        header.entry_count,
        max_uncompressed_bytes,
        false,
    )?;

    let mut map: HashMap<ShaderCacheKey, CachedShaderEntry> = HashMap::new();
    let mut counts = EntryCounts::default();
    let initial_cap = entries.len().min(4096);
    if initial_cap > 0 && map.try_reserve(initial_cap).is_err() {
        return Err(ShaderDiskCacheLoadStatus::Corrupt);
    }
    for (key, entry) in entries {
        if map.try_reserve(1).is_err() {
            return Err(ShaderDiskCacheLoadStatus::Corrupt);
        }
        insert_counting(&mut map, &mut counts, key, entry);
    }

    // Legacy v3 migration sets base_generation = 0 so the next save upgrades the base to v4.
    Ok((map, counts, 0, file_bytes))
}

fn decode_chunk_entries(
    compressed: &[u8],
    uncompressed_len_u64: u64,
    expected_uncompressed: usize,
    entry_count: u32,
    max_uncompressed_bytes: usize,
    has_param_widths_field: bool,
) -> Result<Vec<(ShaderCacheKey, CachedShaderEntry)>, ShaderDiskCacheLoadStatus> {
    let payload = decompress_bounded(
        compressed,
        uncompressed_len_u64,
        expected_uncompressed,
        max_uncompressed_bytes,
    )?;

    let mut cur = PayloadCursor {
        bytes: &payload,
        pos: 0,
    };
    const INITIAL_VEC_RESERVE_CAP: usize = 4096;
    let initial_cap = (entry_count as usize)
        .min(payload.len() / 34)
        .min(INITIAL_VEC_RESERVE_CAP);
    let mut entries: Vec<(ShaderCacheKey, CachedShaderEntry)> = Vec::new();
    if initial_cap > 0 && entries.try_reserve(initial_cap).is_err() {
        return Err(ShaderDiskCacheLoadStatus::Corrupt);
    }

    for _ in 0..entry_count {
        let Ok(digest_slice) = cur.read_bytes(32) else {
            return Err(ShaderDiskCacheLoadStatus::Corrupt);
        };
        let mut digest = [0u8; 32];
        digest.copy_from_slice(digest_slice);
        let Ok(stage) = cur.read_u8() else {
            return Err(ShaderDiskCacheLoadStatus::Corrupt);
        };
        let Ok(tag) = cur.read_u8() else {
            return Err(ShaderDiskCacheLoadStatus::Corrupt);
        };
        let entry = match tag {
            TAG_COMPILED => {
                let Ok(has_subgroup) = cur.read_u8() else {
                    return Err(ShaderDiskCacheLoadStatus::Corrupt);
                };
                if has_subgroup > 1 {
                    return Err(ShaderDiskCacheLoadStatus::Corrupt);
                }
                let Ok(subgroup_raw) = cur.read_u32() else {
                    return Err(ShaderDiskCacheLoadStatus::Corrupt);
                };
                let required_subgroup_size = (has_subgroup == 1).then_some(subgroup_raw);
                let Ok(inline_count) = cur.read_u32() else {
                    return Err(ShaderDiskCacheLoadStatus::Corrupt);
                };
                let inline_count = inline_count as usize;
                if inline_count > MAX_INLINE_STATIC_SAMPLERS {
                    return Err(ShaderDiskCacheLoadStatus::Corrupt);
                }
                let mut inline_static_samplers = Vec::new();
                if inline_static_samplers
                    .try_reserve_exact(inline_count)
                    .is_err()
                {
                    return Err(ShaderDiskCacheLoadStatus::Corrupt);
                }
                for _ in 0..inline_count {
                    let Ok(rec) = cur.read_bytes(INLINE_SAMPLER_RECORD_BYTES) else {
                        return Err(ShaderDiskCacheLoadStatus::Corrupt);
                    };
                    let is_compare = rec[16];
                    if is_compare > 1 {
                        return Err(ShaderDiskCacheLoadStatus::Corrupt);
                    }
                    let words = [
                        u32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]),
                        u32::from_le_bytes([rec[4], rec[5], rec[6], rec[7]]),
                        u32::from_le_bytes([rec[8], rec[9], rec[10], rec[11]]),
                        u32::from_le_bytes([rec[12], rec[13], rec[14], rec[15]]),
                    ];
                    inline_static_samplers.push(InlineStaticSampler {
                        words,
                        is_compare: is_compare == 1,
                    });
                }
                let param_widths = if has_param_widths_field {
                    let Ok(has_pw) = cur.read_u8() else {
                        return Err(ShaderDiskCacheLoadStatus::Corrupt);
                    };
                    match has_pw {
                        0 => None,
                        1 => {
                            let Ok(present_mask) = cur.read_u32() else {
                                return Err(ShaderDiskCacheLoadStatus::Corrupt);
                            };
                            let Ok(rows_slice) = cur.read_bytes(32) else {
                                return Err(ShaderDiskCacheLoadStatus::Corrupt);
                            };
                            let mut rows = [0u8; 32];
                            rows.copy_from_slice(rows_slice);
                            Some(ParamWidthsSpec { present_mask, rows }.canonicalized())
                        }
                        _ => return Err(ShaderDiskCacheLoadStatus::Corrupt),
                    }
                } else {
                    None
                };
                let Ok(word_count) = cur.read_u32() else {
                    return Err(ShaderDiskCacheLoadStatus::Corrupt);
                };
                let word_count = word_count as usize;
                let Some(byte_len) = word_count.checked_mul(4) else {
                    return Err(ShaderDiskCacheLoadStatus::Corrupt);
                };
                let Ok(word_bytes) = cur.read_bytes(byte_len) else {
                    return Err(ShaderDiskCacheLoadStatus::Corrupt);
                };
                let mut words = Vec::new();
                if words.try_reserve_exact(word_count).is_err() {
                    return Err(ShaderDiskCacheLoadStatus::Corrupt);
                }
                copy_le_bytes_to_u32_vec(word_bytes, word_count, &mut words);
                CachedShaderEntry::Compiled {
                    words: Arc::new(words),
                    required_subgroup_size,
                    inline_static_samplers: Arc::new(inline_static_samplers),
                    param_widths: CachedShaderEntry::new_param_widths_slot(param_widths),
                }
            }
            TAG_EXCEEDED_BUDGET => {
                let Ok(word_count_u64) = cur.read_u64() else {
                    return Err(ShaderDiskCacheLoadStatus::Corrupt);
                };
                let Ok(word_count) = usize::try_from(word_count_u64) else {
                    return Err(ShaderDiskCacheLoadStatus::Corrupt);
                };
                CachedShaderEntry::ExceededBudget { word_count }
            }
            TAG_FAILED => {
                let Ok(kind_raw) = cur.read_u8() else {
                    return Err(ShaderDiskCacheLoadStatus::Corrupt);
                };
                let Some(kind) = CachedShaderErrorKind::from_u8(kind_raw) else {
                    return Err(ShaderDiskCacheLoadStatus::Corrupt);
                };
                let Ok(msg_len) = cur.read_u32() else {
                    return Err(ShaderDiskCacheLoadStatus::Corrupt);
                };
                let msg_len = msg_len as usize;
                if msg_len > MAX_CACHED_ERROR_MSG_BYTES {
                    return Err(ShaderDiskCacheLoadStatus::Corrupt);
                }
                let Ok(msg_bytes) = cur.read_bytes(msg_len) else {
                    return Err(ShaderDiskCacheLoadStatus::Corrupt);
                };
                let Ok(message) = std::str::from_utf8(msg_bytes) else {
                    return Err(ShaderDiskCacheLoadStatus::Corrupt);
                };
                recover_failed_entry(kind, message)
            }
            _ => return Err(ShaderDiskCacheLoadStatus::Corrupt),
        };
        if entries.try_reserve(1).is_err() {
            return Err(ShaderDiskCacheLoadStatus::Corrupt);
        }
        entries.push(((digest, stage), entry));
    }

    if cur.pos != cur.bytes.len() {
        return Err(ShaderDiskCacheLoadStatus::Corrupt);
    }

    Ok(entries)
}

/// Process-wide registry of recovered failure labels.
fn failure_label_registry() -> &'static Mutex<HashSet<&'static str>> {
    static REGISTRY: OnceLock<Mutex<HashSet<&'static str>>> = OnceLock::new();
    REGISTRY.get_or_init(|| Mutex::new(HashSet::new()))
}

/// Intern `label` into `set`, returning the `'static` copy.
///
/// Rejects empty, oversized, or control-character-bearing labels and refuses new distinct
/// labels once `cap` entries exist, so a tampered cache cannot grow the leak unboundedly.
fn intern_label_in(
    set: &mut HashSet<&'static str>,
    label: &str,
    cap: usize,
) -> Option<&'static str> {
    if label.is_empty()
        || label.len() > MAX_FAILURE_LABEL_BYTES
        || label.chars().any(char::is_control)
    {
        return None;
    }
    if let Some(existing) = set.get(label) {
        return Some(*existing);
    }
    if set.len() >= cap {
        return None;
    }
    let leaked: &'static str = Box::leak(label.to_owned().into_boxed_str());
    set.insert(leaked);
    Some(leaked)
}

fn intern_failure_label(label: &str) -> Option<&'static str> {
    let mut guard = failure_label_registry()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    intern_label_in(&mut guard, label, MAX_INTERNED_FAILURE_LABELS)
}

/// Recover a [`CachedGfx10Error`] from the pinned `gfx10_spv::ShaderError` `Display` text.
///
/// The offset is discarded (`0`); unrecognized shapes return `None`.
fn parse_gfx10_display(
    message: &str,
    intern: &mut dyn FnMut(&str) -> Option<&'static str>,
) -> Option<CachedGfx10Error> {
    if message == "not a DXBC container" {
        return Some(CachedGfx10Error::NotDxbc);
    }
    if let Some(rest) = message.strip_prefix("malformed shader: ") {
        return intern(rest).map(CachedGfx10Error::Malformed);
    }
    let rest = message.strip_prefix("GFX10 code at 0x")?;
    let (digits, rest) = rest.split_once(": ")?;
    if digits.is_empty()
        || digits.len() > MAX_GFX10_OFFSET_HEX_DIGITS
        || !digits.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return None;
    }
    if let Some(what) = rest.strip_suffix(" is not supported") {
        return intern(what).map(|what| CachedGfx10Error::Unsupported { offset: 0, what });
    }
    intern(rest).map(|reason| CachedGfx10Error::Isa { offset: 0, reason })
}

/// Rebuild a disk-loaded `Failed` entry, recovering the exact static label when the stored
/// message has a recognized shape and falling back to the generic cached labels otherwise.
fn recover_failed_entry(kind: CachedShaderErrorKind, message: &str) -> CachedShaderEntry {
    match kind {
        CachedShaderErrorKind::Malformed
        | CachedShaderErrorKind::Unsupported
        | CachedShaderErrorKind::UnsupportedDxil => {
            if let Some(label) = intern_failure_label(message) {
                return CachedShaderEntry::Failed {
                    kind,
                    message: message.to_owned(),
                    static_label: Some(label),
                    gfx10_error: None,
                };
            }
        }
        CachedShaderErrorKind::Gfx10Spv => {
            if let Some(err) = parse_gfx10_display(message, &mut intern_failure_label) {
                return CachedShaderEntry::Failed {
                    kind,
                    message: message.to_owned(),
                    static_label: None,
                    gfx10_error: Some(err),
                };
            }
        }
    }
    CachedShaderEntry::from_disk_failure(kind, message.to_owned())
}

fn copy_le_bytes_to_u32_vec(word_bytes: &[u8], word_count: usize, out: &mut Vec<u32>) {
    debug_assert_eq!(word_bytes.len(), word_count * 4);
    #[cfg(target_endian = "little")]
    {
        out.resize(word_count, 0);
        // SAFETY: `out` has `word_count * 4` initialized writable bytes, `word_bytes` has
        // `word_count * 4` readable bytes, and the regions do not overlap.
        unsafe {
            std::ptr::copy_nonoverlapping(
                word_bytes.as_ptr(),
                out.as_mut_ptr().cast::<u8>(),
                word_bytes.len(),
            );
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        for chunk in word_bytes.chunks_exact(4) {
            out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
    }
}

fn push_u32_slice_le(out: &mut Vec<u8>, words: &[u32]) {
    #[cfg(target_endian = "little")]
    {
        let byte_len = words.len() * 4;
        let base = out.len();
        out.reserve(byte_len);
        // SAFETY: `words` is valid for `byte_len` bytes, destination has reserved capacity
        // for `byte_len` bytes, regions do not overlap, and `set_len` runs after full copy.
        unsafe {
            std::ptr::copy_nonoverlapping(
                words.as_ptr().cast::<u8>(),
                out.as_mut_ptr().add(base),
                byte_len,
            );
            out.set_len(base + byte_len);
        }
    }
    #[cfg(not(target_endian = "little"))]
    {
        for &w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
    }
}

fn decompress_bounded(
    compressed: &[u8],
    uncompressed_len_u64: u64,
    expected_uncompressed: usize,
    max_uncompressed_bytes: usize,
) -> Result<Vec<u8>, ShaderDiskCacheLoadStatus> {
    if compressed.is_empty() {
        return Err(ShaderDiskCacheLoadStatus::Corrupt);
    }
    let mut decoder = zstd::stream::read::Decoder::with_buffer(compressed)
        .map_err(|_| ShaderDiskCacheLoadStatus::Corrupt)?
        .single_frame();

    // Avoid blindly reserving multi-GiB upfront for a tiny forged frame whose declared
    // uncompressed_len is still below max_uncompressed_bytes.
    let initial_reserve = expected_uncompressed
        .min(compressed.len().saturating_mul(8).max(4096))
        .min(max_uncompressed_bytes);
    let mut payload = Vec::new();
    if initial_reserve > 0 && payload.try_reserve_exact(initial_reserve).is_err() {
        return Err(ShaderDiskCacheLoadStatus::Corrupt);
    }

    let mut scratch = [0u8; DECOMPRESS_SCRATCH_BYTES];
    {
        let mut limited = decoder
            .by_ref()
            .take(uncompressed_len_u64.saturating_add(1));
        loop {
            let n = limited
                .read(&mut scratch)
                .map_err(|_| ShaderDiskCacheLoadStatus::Corrupt)?;
            if n == 0 {
                break;
            }
            let new_len = payload
                .len()
                .checked_add(n)
                .ok_or(ShaderDiskCacheLoadStatus::Corrupt)?;
            if new_len > expected_uncompressed {
                return Err(ShaderDiskCacheLoadStatus::Corrupt);
            }
            if payload.capacity() - payload.len() < n {
                let remaining = expected_uncompressed - payload.len();
                let grow = payload.len().max(n).min(remaining);
                if payload.try_reserve(grow).is_err() && payload.try_reserve_exact(n).is_err() {
                    return Err(ShaderDiskCacheLoadStatus::Corrupt);
                }
            }
            payload.extend_from_slice(&scratch[..n]);
        }
    }

    if payload.len() != expected_uncompressed {
        return Err(ShaderDiskCacheLoadStatus::Corrupt);
    }
    // Reject trailing bytes (garbage or extra concatenated frames).
    if !decoder.finish().is_empty() {
        return Err(ShaderDiskCacheLoadStatus::Corrupt);
    }
    Ok(payload)
}

fn status_outcome(
    status: ShaderDiskCacheLoadStatus,
    file_bytes: u64,
) -> (ShaderCache, ShaderDiskCacheLoadOutcome) {
    let mut outcome = ShaderDiskCacheLoadOutcome::empty(status);
    outcome.file_bytes = file_bytes;
    (ShaderCache::new(), outcome)
}

struct PayloadCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> PayloadCursor<'a> {
    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8], ()> {
        let end = self.pos.checked_add(len).ok_or(())?;
        if end > self.bytes.len() {
            return Err(());
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, ()> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u32(&mut self) -> Result<u32, ()> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, ()> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
}

/// Priority tier for deterministic serialization:
/// - Tier 0: tiny negative entries (`ExceededBudget`, `Failed`)
/// - Tier 1: large `Compiled` SPIR-V entries
const fn entry_priority_tier(entry: &CachedShaderEntry) -> u8 {
    match entry {
        CachedShaderEntry::ExceededBudget { .. } | CachedShaderEntry::Failed { .. } => 0,
        CachedShaderEntry::Compiled { .. } => 1,
    }
}

fn write_encoded_entry(
    out: &mut Vec<u8>,
    (digest, stage): &ShaderCacheKey,
    entry: &CachedShaderEntry,
    include_param_widths: bool,
) {
    out.clear();
    out.extend_from_slice(digest);
    out.push(*stage);
    match entry {
        CachedShaderEntry::Compiled {
            words,
            required_subgroup_size,
            inline_static_samplers,
            param_widths,
        } => {
            out.push(TAG_COMPILED);
            match required_subgroup_size {
                Some(sz) => {
                    out.push(1);
                    out.extend_from_slice(&sz.to_le_bytes());
                }
                None => {
                    out.push(0);
                    out.extend_from_slice(&0u32.to_le_bytes());
                }
            }
            let inline_count =
                u32::try_from(inline_static_samplers.len().min(MAX_INLINE_STATIC_SAMPLERS))
                    .unwrap_or(0);
            out.extend_from_slice(&inline_count.to_le_bytes());
            for s in inline_static_samplers.iter().take(inline_count as usize) {
                for w in s.words {
                    out.extend_from_slice(&w.to_le_bytes());
                }
                out.push(u8::from(s.is_compare));
            }
            if include_param_widths {
                match param_widths.get().copied() {
                    Some(spec) => {
                        let canon = spec.canonicalized();
                        out.push(1);
                        out.extend_from_slice(&canon.present_mask.to_le_bytes());
                        out.extend_from_slice(&canon.rows);
                    }
                    None => {
                        out.push(0);
                    }
                }
            }
            let word_count = u32::try_from(words.len()).unwrap_or(u32::MAX);
            out.extend_from_slice(&word_count.to_le_bytes());
            push_u32_slice_le(out, words);
        }
        CachedShaderEntry::ExceededBudget { word_count } => {
            out.push(TAG_EXCEEDED_BUDGET);
            out.extend_from_slice(&(*word_count as u64).to_le_bytes());
        }
        CachedShaderEntry::Failed { kind, message, .. } => {
            out.push(TAG_FAILED);
            out.push(*kind as u8);
            let msg_bytes = truncate_utf8_bytes(message.as_bytes(), MAX_CACHED_ERROR_MSG_BYTES);
            out.extend_from_slice(&(msg_bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(msg_bytes);
        }
    }
}

struct BoundedVecWriter {
    buf: Vec<u8>,
    cap: usize,
}

impl BoundedVecWriter {
    fn new(cap: usize) -> Self {
        Self {
            buf: Vec::new(),
            cap,
        }
    }

    fn into_inner(self) -> Vec<u8> {
        self.buf
    }
}

impl Write for BoundedVecWriter {
    fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
        let remaining = self.cap.saturating_sub(self.buf.len());
        if data.len() > remaining {
            return Err(std::io::Error::new(
                ErrorKind::WriteZero,
                "compressed shader cache exceeded max_bytes cap",
            ));
        }
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn compress_entries_bounded(
    entries: &[&(ShaderCacheKey, CachedShaderEntry)],
    max_compressed_bytes: usize,
    include_param_widths: bool,
) -> std::io::Result<Option<(Vec<u8>, u64)>> {
    let mut encoder = zstd::stream::write::Encoder::new(
        BoundedVecWriter::new(max_compressed_bytes),
        ZSTD_COMPRESSION_LEVEL,
    )?;
    let mut entry_buf = Vec::new();
    let mut uncompressed_len = 0u64;
    for (key, entry) in entries {
        write_encoded_entry(&mut entry_buf, key, entry, include_param_widths);
        match encoder.write_all(&entry_buf) {
            Ok(()) => {}
            Err(err) if err.kind() == ErrorKind::WriteZero => return Ok(None),
            Err(err) => return Err(err),
        }
        uncompressed_len = uncompressed_len.saturating_add(entry_buf.len() as u64);
    }
    match encoder.finish() {
        Ok(writer) => Ok(Some((writer.into_inner(), uncompressed_len))),
        Err(err) if err.kind() == ErrorKind::WriteZero => Ok(None),
        Err(err) => Err(err),
    }
}

fn partition_into_chunks<'a>(
    entries: &'a [&'a (ShaderCacheKey, CachedShaderEntry)],
    target_chunk_bytes: usize,
) -> Vec<&'a [&'a (ShaderCacheKey, CachedShaderEntry)]> {
    if entries.is_empty() {
        return Vec::new();
    }
    let mut chunks = Vec::new();
    let mut start = 0usize;
    let mut chunk_bytes = 0usize;
    for (i, item) in entries.iter().enumerate() {
        let len = encoded_entry_len(&item.1, true).unwrap_or(0);
        if i > start && chunk_bytes.saturating_add(len) > target_chunk_bytes {
            chunks.push(&entries[start..i]);
            start = i;
            chunk_bytes = 0;
        }
        chunk_bytes = chunk_bytes.saturating_add(len);
    }
    if start < entries.len() {
        chunks.push(&entries[start..]);
    }
    chunks
}

struct EncodedV4Bundle {
    header: [u8; SHADER_CACHE_HEADER_LEN],
    dir_bytes: Vec<u8>,
    chunks: Vec<Vec<u8>>,
    base_generation: u64,
    outcome: ShaderDiskCacheSaveOutcome,
}

fn encode_v4_chunks_bounded(
    entries: &[&(ShaderCacheKey, CachedShaderEntry)],
    max_bytes: usize,
    target_chunk_bytes: usize,
) -> std::io::Result<Option<(Vec<ChunkDirEntry>, Vec<Vec<u8>>, u64, u64)>> {
    let chunk_slices = partition_into_chunks(entries, target_chunk_bytes);
    let dir_total = chunk_slices.len().saturating_mul(V4_CHUNK_DIR_ENTRY_LEN);
    let Some(fixed_overhead) = SHADER_CACHE_HEADER_LEN.checked_add(dir_total) else {
        return Ok(None);
    };
    if fixed_overhead > max_bytes {
        return Ok(None);
    }
    let max_payload = max_bytes - fixed_overhead;

    let worker_count = if chunk_slices.len() <= 1 {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(chunk_slices.len())
    };

    let compressed_chunks: Vec<std::io::Result<Option<(Vec<u8>, u64)>>> = if worker_count == 1 {
        chunk_slices
            .iter()
            .map(|slice| compress_entries_bounded(slice, max_payload, true))
            .collect()
    } else {
        let next_idx = AtomicUsize::new(0);
        let slices_ref = &chunk_slices;
        let next_ref = &next_idx;
        let slots: Vec<std::sync::Mutex<Option<std::io::Result<Option<(Vec<u8>, u64)>>>>> = (0
            ..chunk_slices.len())
            .map(|_| std::sync::Mutex::new(None))
            .collect();
        let slots_ref = &slots;
        std::thread::scope(|s| {
            for _ in 0..worker_count {
                s.spawn(move || {
                    loop {
                        let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                        if idx >= slices_ref.len() {
                            break;
                        }
                        let res = compress_entries_bounded(slices_ref[idx], max_payload, true);
                        *slots_ref[idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(res);
                    }
                });
            }
        });
        slots
            .into_iter()
            .map(|slot| {
                slot.into_inner()
                    .unwrap_or_else(|e| e.into_inner())
                    .unwrap_or(Ok(None))
            })
            .collect()
    };

    let mut dirs = Vec::with_capacity(chunk_slices.len());
    let mut payloads = Vec::with_capacity(chunk_slices.len());
    let mut total_compressed = 0usize;
    let mut total_uncompressed = 0u64;
    for (slice, res) in chunk_slices.iter().zip(compressed_chunks) {
        let Some((comp, uncomp)) = res? else {
            return Ok(None);
        };
        let Some(next_comp) = total_compressed.checked_add(comp.len()) else {
            return Ok(None);
        };
        if next_comp > max_payload {
            return Ok(None);
        }
        let hash = *blake3::hash(&comp).as_bytes();
        dirs.push(ChunkDirEntry {
            compressed_len: comp.len() as u64,
            uncompressed_len: uncomp,
            entry_count: slice.len() as u32,
            chunk_blake3: hash,
        });
        payloads.push(comp);
        total_compressed = next_comp;
        total_uncompressed = total_uncompressed.saturating_add(uncomp);
    }

    Ok(Some((
        dirs,
        payloads,
        total_compressed as u64,
        total_uncompressed,
    )))
}

fn encode_v4_bundle(
    entries: &[(ShaderCacheKey, CachedShaderEntry)],
    fingerprint: [u8; 32],
    prev_base_generation: u64,
    max_bytes: usize,
    max_uncompressed_bytes: usize,
    target_chunk_bytes: usize,
) -> std::io::Result<EncodedV4Bundle> {
    let mut ordered: Vec<&(ShaderCacheKey, CachedShaderEntry)> = entries.iter().collect();
    ordered.sort_unstable_by_key(|(k, entry)| (entry_priority_tier(entry), *k));

    let mut encodable: Vec<&(ShaderCacheKey, CachedShaderEntry)> =
        Vec::with_capacity(ordered.len());
    let mut uncomp_so_far = 0usize;
    let mut truncated_at_cap = false;
    for item in ordered {
        let Some(entry_len) = encoded_entry_len(&item.1, true) else {
            truncated_at_cap = true;
            continue;
        };
        if encodable.len() == u32::MAX as usize {
            truncated_at_cap = true;
            break;
        }
        let Some(next_len) = uncomp_so_far.checked_add(entry_len) else {
            truncated_at_cap = true;
            break;
        };
        if next_len > max_uncompressed_bytes {
            truncated_at_cap = true;
            break;
        }
        uncomp_so_far = next_len;
        encodable.push(item);
    }

    let (saved_count, dirs, chunks, compressed_len, uncompressed_len) =
        match encode_v4_chunks_bounded(&encodable, max_bytes, target_chunk_bytes)? {
            Some((dirs, chunks, comp_len, uncomp_len)) => {
                (encodable.len(), dirs, chunks, comp_len, uncomp_len)
            }
            None => {
                truncated_at_cap = true;
                if max_bytes < SHADER_CACHE_HEADER_LEN {
                    return Err(std::io::Error::new(
                        ErrorKind::InvalidInput,
                        "shader cache max_bytes cap is too small for v4 header",
                    ));
                }
                let mut best = (0usize, Vec::new(), Vec::new(), 0u64, 0u64);
                let mut lo = 1usize;
                let mut hi = encodable.len().saturating_sub(1);
                while lo <= hi {
                    let mid = lo + (hi - lo) / 2;
                    match encode_v4_chunks_bounded(
                        &encodable[..mid],
                        max_bytes,
                        target_chunk_bytes,
                    )? {
                        Some((dirs, chunks, comp_len, uncomp_len)) => {
                            best = (mid, dirs, chunks, comp_len, uncomp_len);
                            lo = mid.saturating_add(1);
                        }
                        None => {
                            if mid == 0 {
                                break;
                            }
                            hi = mid - 1;
                        }
                    }
                }
                best
            }
        };

    let base_generation = next_base_generation(prev_base_generation);
    let mut dir_bytes = vec![0u8; dirs.len() * V4_CHUNK_DIR_ENTRY_LEN];
    for (i, d) in dirs.iter().enumerate() {
        let start = i * V4_CHUNK_DIR_ENTRY_LEN;
        write_chunk_dir_entry(&mut dir_bytes[start..start + V4_CHUNK_DIR_ENTRY_LEN], d);
    }
    let header = format_header_v4(
        fingerprint,
        base_generation,
        saved_count as u32,
        dirs.len() as u32,
        compressed_len,
        uncompressed_len,
    );
    let saved_bytes = (SHADER_CACHE_HEADER_LEN + dir_bytes.len()) as u64 + compressed_len;
    Ok(EncodedV4Bundle {
        header,
        dir_bytes,
        chunks,
        base_generation,
        outcome: ShaderDiskCacheSaveOutcome {
            saved: true,
            saved_entries: saved_count as u64,
            saved_bytes,
            truncated_at_cap,
        },
    })
}

/// Encode `entries` into the v4 persistent binary format, ordering Tier-0 negative entries before
/// Tier-1 compiled entries and stopping cleanly if exceeding `max_bytes`.
#[cfg(test)]
pub(crate) fn encode_shader_cache_entries(
    entries: &[(ShaderCacheKey, CachedShaderEntry)],
    fingerprint: [u8; 32],
    max_bytes: usize,
) -> std::io::Result<(Vec<u8>, ShaderDiskCacheSaveOutcome)> {
    let bundle = encode_v4_bundle(
        entries,
        fingerprint,
        0,
        max_bytes,
        MAX_SHADER_CACHE_UNCOMPRESSED_BYTES,
        V4_TARGET_CHUNK_UNCOMPRESSED_BYTES,
    )?;
    let mut out = Vec::with_capacity(bundle.outcome.saved_bytes as usize);
    out.extend_from_slice(&bundle.header);
    out.extend_from_slice(&bundle.dir_bytes);
    for chunk in &bundle.chunks {
        out.extend_from_slice(chunk);
    }
    Ok((out, bundle.outcome))
}

#[cfg(test)]
pub(crate) fn encode_shader_cache_entries_with_chunk_target(
    entries: &[(ShaderCacheKey, CachedShaderEntry)],
    fingerprint: [u8; 32],
    max_bytes: usize,
    target_chunk_bytes: usize,
) -> std::io::Result<(Vec<u8>, ShaderDiskCacheSaveOutcome)> {
    let bundle = encode_v4_bundle(
        entries,
        fingerprint,
        0,
        max_bytes,
        MAX_SHADER_CACHE_UNCOMPRESSED_BYTES,
        target_chunk_bytes,
    )?;
    let mut out = Vec::with_capacity(bundle.outcome.saved_bytes as usize);
    out.extend_from_slice(&bundle.header);
    out.extend_from_slice(&bundle.dir_bytes);
    for chunk in &bundle.chunks {
        out.extend_from_slice(chunk);
    }
    Ok((out, bundle.outcome))
}

fn encoded_entry_len(entry: &CachedShaderEntry, include_param_widths: bool) -> Option<usize> {
    // digest (32) + stage (1) + tag (1)
    let base = 34usize;
    match entry {
        CachedShaderEntry::Compiled {
            words,
            inline_static_samplers,
            param_widths,
            ..
        } => {
            if u32::try_from(words.len()).is_err()
                || inline_static_samplers.len() > MAX_INLINE_STATIC_SAMPLERS
            {
                return None;
            }
            let inline_bytes = inline_static_samplers
                .len()
                .checked_mul(INLINE_SAMPLER_RECORD_BYTES)?;
            let pw_bytes = if include_param_widths {
                if param_widths.get().is_some() {
                    1 + PARAM_WIDTHS_BODY_BYTES
                } else {
                    1
                }
            } else {
                0
            };
            let word_bytes = words.len().checked_mul(4)?;
            base.checked_add(1 + 4 + 4 + 4)?
                .checked_add(inline_bytes)?
                .checked_add(pw_bytes)?
                .checked_add(word_bytes)
        }
        CachedShaderEntry::ExceededBudget { .. } => base.checked_add(8),
        CachedShaderEntry::Failed { message, .. } => {
            let msg_len = truncate_utf8_bytes(message.as_bytes(), MAX_CACHED_ERROR_MSG_BYTES).len();
            base.checked_add(1 + 4)?.checked_add(msg_len)
        }
    }
}

fn truncate_utf8_bytes(bytes: &[u8], max_len: usize) -> &[u8] {
    if bytes.len() <= max_len {
        return bytes;
    }
    let mut end = max_len;
    while end > 0 && (bytes[end] & 0xC0) == 0x80 {
        end -= 1;
    }
    &bytes[..end]
}

/// Save `cache` atomically as a full chunked v4 base file at `path` if dirty.
///
/// Writes to `<path>.tmp.<pid>.<seq>`, syncs to disk, verifies file length, renames atomically
/// over `path`, and removes any stale sibling `.wal` best-effort. Returns `saved = false` without
/// touching the filesystem when no new entries were added since load.
pub fn save_shader_cache_to_path(
    cache: &ShaderCache,
    path: &Path,
) -> std::io::Result<ShaderDiskCacheSaveOutcome> {
    save_shader_cache_to_path_with_caps_and_fp(
        cache,
        path,
        MAX_SHADER_CACHE_BYTES,
        MAX_SHADER_CACHE_UNCOMPRESSED_BYTES,
        SHADER_CACHE_TRANSLATOR_FINGERPRINT,
        V4_TARGET_CHUNK_UNCOMPRESSED_BYTES,
    )
}

#[cfg(test)]
pub(crate) fn save_shader_cache_to_path_with_cap_and_fp(
    cache: &ShaderCache,
    path: &Path,
    max_bytes: usize,
    fingerprint: [u8; 32],
) -> std::io::Result<ShaderDiskCacheSaveOutcome> {
    save_shader_cache_to_path_with_caps_and_fp(
        cache,
        path,
        max_bytes,
        MAX_SHADER_CACHE_UNCOMPRESSED_BYTES,
        fingerprint,
        V4_TARGET_CHUNK_UNCOMPRESSED_BYTES,
    )
}

pub(crate) fn save_shader_cache_to_path_with_caps_and_fp(
    cache: &ShaderCache,
    path: &Path,
    max_bytes: usize,
    max_uncompressed_bytes: usize,
    fingerprint: [u8; 32],
    target_chunk_bytes: usize,
) -> std::io::Result<ShaderDiskCacheSaveOutcome> {
    if !cache.is_dirty() {
        return Ok(ShaderDiskCacheSaveOutcome {
            saved: false,
            saved_entries: 0,
            saved_bytes: 0,
            truncated_at_cap: false,
        });
    }
    if !is_valid_cache_file_path(path) {
        return Err(std::io::Error::new(
            ErrorKind::InvalidInput,
            "shader cache path must name a file",
        ));
    }
    if matches!(fs::metadata(path), Ok(meta) if meta.is_dir()) {
        return Err(std::io::Error::new(
            ErrorKind::IsADirectory,
            "shader cache path is a directory",
        ));
    }
    let (generation, snapshot) = cache.snapshot_entries_with_gen();
    if snapshot.is_empty() {
        cache.drain_deltas_up_to(generation);
        cache.mark_saved(generation);
        return Ok(ShaderDiskCacheSaveOutcome {
            saved: false,
            saved_entries: 0,
            saved_bytes: 0,
            truncated_at_cap: false,
        });
    }

    let prev_gen = cache.wal_state().base_generation;
    let bundle = encode_v4_bundle(
        &snapshot,
        fingerprint,
        prev_gen,
        max_bytes,
        max_uncompressed_bytes,
        target_chunk_bytes,
    )?;
    write_v4_bundle_atomic(path, &bundle)?;

    // Remove any stale WAL after the new base is safely renamed into place.
    // Even if removal fails, the new `base_generation` ensures the old WAL is ignored on load.
    let wal_path = sibling_shader_cache_wal_path(path);
    match fs::remove_file(&wal_path) {
        Ok(()) => {}
        Err(err) if err.kind() == ErrorKind::NotFound => {}
        Err(_) => {}
    }

    cache.set_wal_state(WalFileState {
        base_generation: bundle.base_generation,
        wal_valid_len: 0,
        wal_needs_truncate: false,
    });
    cache.drain_deltas_up_to(generation);
    cache.mark_saved(generation);
    Ok(bundle.outcome)
}

/// Incrementally persist newly inserted cache entries to `<path>.wal`, compacting into a fresh
/// chunked v4 base file only when no matching v4 base exists or the WAL reaches
/// [`SHADER_CACHE_WAL_COMPACT_THRESHOLD_BYTES`].
pub fn checkpoint_shader_cache_to_path(
    cache: &ShaderCache,
    path: &Path,
) -> std::io::Result<ShaderDiskCacheSaveOutcome> {
    checkpoint_shader_cache_to_path_with_threshold(
        cache,
        path,
        MAX_SHADER_CACHE_BYTES,
        MAX_SHADER_CACHE_UNCOMPRESSED_BYTES,
        SHADER_CACHE_TRANSLATOR_FINGERPRINT,
        SHADER_CACHE_WAL_COMPACT_THRESHOLD_BYTES,
        V4_TARGET_CHUNK_UNCOMPRESSED_BYTES,
    )
}

pub(crate) fn checkpoint_shader_cache_to_path_with_threshold(
    cache: &ShaderCache,
    path: &Path,
    max_bytes: usize,
    max_uncompressed_bytes: usize,
    fingerprint: [u8; 32],
    wal_compact_threshold: u64,
    target_chunk_bytes: usize,
) -> std::io::Result<ShaderDiskCacheSaveOutcome> {
    if !cache.is_dirty() {
        return Ok(ShaderDiskCacheSaveOutcome {
            saved: false,
            saved_entries: 0,
            saved_bytes: 0,
            truncated_at_cap: false,
        });
    }
    if !is_valid_cache_file_path(path) {
        return Err(std::io::Error::new(
            ErrorKind::InvalidInput,
            "shader cache path must name a file",
        ));
    }
    if matches!(fs::metadata(path), Ok(meta) if meta.is_dir()) {
        return Err(std::io::Error::new(
            ErrorKind::IsADirectory,
            "shader cache path is a directory",
        ));
    }

    let wal_state = cache.wal_state();
    let wal_path = sibling_shader_cache_wal_path(path);
    let wal_disk_len = fs::metadata(&wal_path)
        .ok()
        .filter(|m| m.is_file())
        .map_or(0, |m| m.len());
    let effective_wal_len = if wal_state.wal_needs_truncate {
        wal_state.wal_valid_len.min(wal_disk_len)
    } else {
        wal_disk_len
    };

    if wal_state.base_generation == 0
        || !base_header_matches(path, wal_state.base_generation, fingerprint)
        || effective_wal_len >= wal_compact_threshold
    {
        return save_shader_cache_to_path_with_caps_and_fp(
            cache,
            path,
            max_bytes,
            max_uncompressed_bytes,
            fingerprint,
            target_chunk_bytes,
        );
    }

    let (max_gen, raw_deltas) = cache.snapshot_deltas();
    if raw_deltas.is_empty() {
        return Ok(ShaderDiskCacheSaveOutcome {
            saved: false,
            saved_entries: 0,
            saved_bytes: 0,
            truncated_at_cap: false,
        });
    }

    // Deduplicate by key keeping the latest entry while preserving deterministic ordering.
    let mut latest_by_key: HashMap<ShaderCacheKey, CachedShaderEntry> =
        HashMap::with_capacity(raw_deltas.len());
    for (k, e) in raw_deltas {
        latest_by_key.insert(k, e);
    }
    let deltas: Vec<(ShaderCacheKey, CachedShaderEntry)> = latest_by_key.into_iter().collect();
    let mut ordered: Vec<&(ShaderCacheKey, CachedShaderEntry)> = deltas.iter().collect();
    ordered.sort_unstable_by_key(|(k, entry)| (entry_priority_tier(entry), *k));

    let max_wal_payload = max_bytes.saturating_sub(WAL_CHUNK_HEADER_LEN);
    let Some((compressed, uncompressed_len)) =
        compress_entries_bounded(&ordered, max_wal_payload, true)?
    else {
        return save_shader_cache_to_path_with_caps_and_fp(
            cache,
            path,
            max_bytes,
            max_uncompressed_bytes,
            fingerprint,
            target_chunk_bytes,
        );
    };

    let batch_total_bytes = (WAL_CHUNK_HEADER_LEN + compressed.len()) as u64;
    if effective_wal_len.saturating_add(batch_total_bytes) >= wal_compact_threshold
        && (effective_wal_len > 0 || batch_total_bytes >= wal_compact_threshold)
    {
        return save_shader_cache_to_path_with_caps_and_fp(
            cache,
            path,
            max_bytes,
            max_uncompressed_bytes,
            fingerprint,
            target_chunk_bytes,
        );
    }

    let chunk_blake3 = *blake3::hash(&compressed).as_bytes();
    let wal_hdr = format_wal_header(
        fingerprint,
        wal_state.base_generation,
        ordered.len() as u32,
        compressed.len() as u64,
        uncompressed_len,
        &chunk_blake3,
    );

    if let Some(parent) = wal_path.parent()
        && !parent.as_os_str().is_empty()
        && !parent.exists()
    {
        fs::create_dir_all(parent)?;
    }

    let mut file = OpenOptions::new()
        .create(true)
        .read(true)
        .write(true)
        .open(&wal_path)?;
    let current_len = file.metadata()?.len();
    let write_offset = if wal_state.wal_needs_truncate {
        let target = wal_state.wal_valid_len.min(current_len);
        file.set_len(target)?;
        target
    } else {
        current_len
    };
    file.seek(SeekFrom::Start(write_offset))?;

    let write_res = file
        .write_all(&wal_hdr)
        .and_then(|()| file.write_all(&compressed))
        .and_then(|()| file.sync_all());
    if let Err(err) = write_res {
        // Keep delta_queue intact and mark the tail as needing truncation before the next retry.
        cache.set_wal_state(WalFileState {
            base_generation: wal_state.base_generation,
            wal_valid_len: write_offset,
            wal_needs_truncate: true,
        });
        return Err(err);
    }

    let new_wal_len = write_offset.saturating_add(batch_total_bytes);
    cache.set_wal_state(WalFileState {
        base_generation: wal_state.base_generation,
        wal_valid_len: new_wal_len,
        wal_needs_truncate: false,
    });
    // Drain delta queue ONLY after WAL append + sync_all() succeeded.
    cache.drain_deltas_up_to(max_gen);
    cache.mark_saved(max_gen);

    Ok(ShaderDiskCacheSaveOutcome {
        saved: true,
        saved_entries: ordered.len() as u64,
        saved_bytes: batch_total_bytes,
        truncated_at_cap: false,
    })
}

fn write_v4_bundle_atomic(path: &Path, bundle: &EncodedV4Bundle) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && !parent.exists()
    {
        fs::create_dir_all(parent)?;
    }
    let (mut tmp_file, tmp_path) = open_temp_sibling(path)?;
    let write_res = (|| -> std::io::Result<()> {
        tmp_file.write_all(&bundle.header)?;
        tmp_file.write_all(&bundle.dir_bytes)?;
        for chunk in &bundle.chunks {
            tmp_file.write_all(chunk)?;
        }
        tmp_file.sync_all()
    })();
    if let Err(err) = write_res {
        drop(tmp_file);
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    let actual_len = match tmp_file.metadata() {
        Ok(m) => m.len(),
        Err(err) => {
            drop(tmp_file);
            let _ = fs::remove_file(&tmp_path);
            return Err(err);
        }
    };
    if actual_len != bundle.outcome.saved_bytes {
        drop(tmp_file);
        let _ = fs::remove_file(&tmp_path);
        return Err(std::io::Error::new(
            ErrorKind::WriteZero,
            "shader cache temp file size mismatch",
        ));
    }
    drop(tmp_file);
    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

fn open_temp_sibling(path: &Path) -> std::io::Result<(File, PathBuf)> {
    static NEXT_TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let pid = std::process::id();
    let base = path.as_os_str();
    for _ in 0..16u32 {
        let seq = NEXT_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let mut tmp_os = base.to_os_string();
        tmp_os.push(format!(".tmp.{pid}.{seq}"));
        let tmp_path = PathBuf::from(tmp_os);
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(file) => return Ok((file, tmp_path)),
            Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
            Err(err) => return Err(err),
        }
    }
    Err(std::io::Error::new(
        ErrorKind::AlreadyExists,
        "could not create unique temp file for shader cache",
    ))
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use gantry_host_api::pipeline::ShaderStage;

    use super::*;
    use crate::shader::{SPIRV_MAGIC, ShaderBridgeError};

    fn unique_temp_dir(label: &str) -> PathBuf {
        static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-shader-disk-cache-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn spirv_bytes(word_count: usize) -> Vec<u8> {
        let mut words = vec![SPIRV_MAGIC, 0x0001_0600, 0, 1, 0];
        while words.len() < word_count {
            words.push(words.len() as u32);
        }
        let mut out = Vec::with_capacity(words.len() * 4);
        for w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    fn repetitive_spirv_bytes(word_count: usize, tag: u32) -> Vec<u8> {
        let mut words = vec![SPIRV_MAGIC, 0x0001_0600, tag, 1, 0];
        while words.len() < word_count {
            let pattern = [0x0004_0015u32, 0x0001_0000, 0x0002_0020, 0x0000_0042];
            words.push(pattern[words.len() % pattern.len()]);
        }
        let mut out = Vec::with_capacity(words.len() * 4);
        for w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    fn pseudo_random_spirv_bytes(word_count: usize, seed: u32) -> Vec<u8> {
        let mut words = vec![SPIRV_MAGIC, 0x0001_0600, 0, 1, 0];
        let mut state = seed.wrapping_add(0x9E37_79B9);
        while words.len() < word_count {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            words.push(state);
        }
        let mut out = Vec::with_capacity(words.len() * 4);
        for w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    fn make_v3_file_bytes(
        fingerprint: [u8; 32],
        entry_count: u32,
        compressed: &[u8],
        uncompressed_len: u64,
    ) -> Vec<u8> {
        let hash = *blake3::hash(compressed).as_bytes();
        let header = format_header_v3(
            fingerprint,
            entry_count,
            compressed.len() as u64,
            uncompressed_len,
            &hash,
        );
        let mut out = Vec::with_capacity(SHADER_CACHE_HEADER_LEN_V3 + compressed.len());
        out.extend_from_slice(&header);
        out.extend_from_slice(compressed);
        out
    }

    fn encode_v3_file(
        entries: &[(ShaderCacheKey, CachedShaderEntry)],
        fingerprint: [u8; 32],
    ) -> Vec<u8> {
        let mut ordered: Vec<&(ShaderCacheKey, CachedShaderEntry)> = entries.iter().collect();
        ordered.sort_unstable_by_key(|(k, entry)| (entry_priority_tier(entry), *k));
        let (compressed, uncompressed_len) =
            compress_entries_bounded(&ordered, MAX_SHADER_CACHE_BYTES, false)
                .expect("compress v3")
                .expect("fits cap");
        make_v3_file_bytes(
            fingerprint,
            ordered.len() as u32,
            &compressed,
            uncompressed_len,
        )
    }

    #[test]
    fn gfx10_shader_error_display_shapes_are_pinned() {
        // Disk recovery parses these exact `Display` shapes; a pinned Gantry bump that changes
        // them must fail here instead of silently degrading to generic cached labels.
        assert_eq!(
            gfx10_spv::ShaderError::NotDxbc.to_string(),
            "not a DXBC container"
        );
        assert_eq!(
            gfx10_spv::ShaderError::Malformed("pinned malformed msg").to_string(),
            "malformed shader: pinned malformed msg"
        );
        assert_eq!(
            gfx10_spv::ShaderError::Isa {
                offset: 0xDEAD_BEEF,
                reason: "pinned isa reason",
            }
            .to_string(),
            "GFX10 code at 0xdeadbeef: pinned isa reason"
        );
        assert_eq!(
            gfx10_spv::ShaderError::Unsupported {
                offset: 0xDEAD_BEEF,
                what: "pinned feature",
            }
            .to_string(),
            "GFX10 code at 0xdeadbeef: pinned feature is not supported"
        );
    }

    #[test]
    fn intern_label_in_rejects_bad_labels_and_enforces_cap() {
        let mut set = HashSet::new();
        assert_eq!(intern_label_in(&mut set, "", 4), None);
        assert_eq!(intern_label_in(&mut set, "bad\nlabel", 4), None);
        assert_eq!(intern_label_in(&mut set, "bad\u{7f}label", 4), None);
        let oversized = "x".repeat(MAX_FAILURE_LABEL_BYTES + 1);
        assert_eq!(intern_label_in(&mut set, &oversized, 4), None);
        let max_ok = "y".repeat(MAX_FAILURE_LABEL_BYTES);
        assert_eq!(intern_label_in(&mut set, &max_ok, 4), Some(max_ok.as_str()));
        assert!(set.len() == 1);

        let first = intern_label_in(&mut set, "label one", 4).expect("interned");
        let again = intern_label_in(&mut set, "label one", 4).expect("existing");
        assert!(std::ptr::eq(first, again), "re-interning reuses the leak");
        intern_label_in(&mut set, "label two", 4).expect("interned");
        intern_label_in(&mut set, "label three", 4).expect("interned");
        assert_eq!(set.len(), 4);
        assert_eq!(intern_label_in(&mut set, "label four", 4), None);
        // Existing labels still resolve once the cap is reached.
        assert!(intern_label_in(&mut set, "label two", 4).is_some());
        assert_eq!(set.len(), 4);
    }

    fn failed_parts(entry: &CachedShaderEntry) -> (Option<&'static str>, Option<CachedGfx10Error>) {
        match entry {
            CachedShaderEntry::Failed {
                static_label,
                gfx10_error,
                ..
            } => (*static_label, gfx10_error.clone()),
            _ => panic!("expected Failed entry"),
        }
    }

    #[test]
    fn recover_failed_entry_parses_gfx10_display_shapes() {
        let kind = CachedShaderErrorKind::Gfx10Spv;
        let recovered = |msg: &str| failed_parts(&recover_failed_entry(kind, msg)).1;
        assert_eq!(
            recovered("not a DXBC container"),
            Some(CachedGfx10Error::NotDxbc)
        );
        match recovered("malformed shader: recover malformed one") {
            Some(CachedGfx10Error::Malformed(msg)) => assert_eq!(msg, "recover malformed one"),
            other => panic!("unexpected {other:?}"),
        }
        match recovered("GFX10 code at 0xdeadbeef: recover isa reason") {
            Some(CachedGfx10Error::Isa { offset, reason }) => {
                assert_eq!(offset, 0);
                assert_eq!(reason, "recover isa reason");
            }
            other => panic!("unexpected {other:?}"),
        }
        match recovered("GFX10 code at 0x0: recover feature is not supported") {
            Some(CachedGfx10Error::Unsupported { offset, what }) => {
                assert_eq!(offset, 0);
                assert_eq!(what, "recover feature");
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn recover_failed_entry_falls_back_to_generic_for_unrecognized_messages() {
        let gfx10_bad = [
            "",
            "gfx10_spv_error",
            "not a DXBC container ",
            "malformed shader: ",
            "malformed shader: bad\nline",
            "GFX10 code at 0x: no digits",
            "GFX10 code at 0xzz: not hex",
            "GFX10 code at 1234: missing 0x",
            "GFX10 code at 0x1ffffffffffffffff: too many digits",
            "GFX10 code at 0xab: ",
            "GFX10 code at 0xab:  is not supported",
            "GFX10 code at 0xab: ctl\u{1b}char",
            "GFX10 code at 0xab no separator",
        ];
        for msg in gfx10_bad {
            let entry = recover_failed_entry(CachedShaderErrorKind::Gfx10Spv, msg);
            assert_eq!(failed_parts(&entry), (None, None), "msg={msg:?}");
            // Original message is preserved verbatim for the generic fallback.
            match &entry {
                CachedShaderEntry::Failed { message, .. } => assert_eq!(message, msg),
                _ => unreachable!(),
            }
        }
        let oversized = "z".repeat(MAX_FAILURE_LABEL_BYTES + 1);
        for kind in [
            CachedShaderErrorKind::Malformed,
            CachedShaderErrorKind::Unsupported,
            CachedShaderErrorKind::UnsupportedDxil,
        ] {
            for msg in ["", "tab\there", "nl\nhere", oversized.as_str()] {
                let entry = recover_failed_entry(kind, msg);
                assert_eq!(failed_parts(&entry), (None, None), "msg={msg:?}");
            }
        }
        let oversized_gfx10 = format!("malformed shader: {oversized}");
        let entry = recover_failed_entry(CachedShaderErrorKind::Gfx10Spv, &oversized_gfx10);
        assert_eq!(failed_parts(&entry), (None, None));
    }

    #[test]
    fn failed_entries_round_trip_exact_static_labels_through_disk() {
        use crate::shader::{ShaderCompileOptions, ShaderCompileResult};
        use crate::trace::{PsoFailureCategory, PsoTraceStage, classify_shader_bridge_error};

        let cases: Vec<(ShaderBridgeError, PsoFailureCategory, &'static str)> = vec![
            (
                ShaderBridgeError::Malformed("rt malformed label"),
                PsoFailureCategory::MalformedShader,
                "rt malformed label",
            ),
            (
                ShaderBridgeError::Unsupported("rt unsupported label"),
                PsoFailureCategory::UnsupportedShader,
                "rt unsupported label",
            ),
            (
                ShaderBridgeError::UnsupportedDxil("rt unsupported dxil label"),
                PsoFailureCategory::UnsupportedDxil,
                "rt unsupported dxil label",
            ),
            (
                ShaderBridgeError::Gfx10Spv(gfx10_spv::ShaderError::NotDxbc),
                PsoFailureCategory::Gfx10SpvError,
                "not a DXBC container",
            ),
            (
                ShaderBridgeError::Gfx10Spv(gfx10_spv::ShaderError::Malformed(
                    "rt gfx10 malformed",
                )),
                PsoFailureCategory::Gfx10SpvError,
                "rt gfx10 malformed",
            ),
            (
                ShaderBridgeError::Gfx10Spv(gfx10_spv::ShaderError::Isa {
                    offset: 0xDEAD_BEEF,
                    reason: "rt gfx10 isa reason",
                }),
                PsoFailureCategory::Gfx10SpvError,
                "rt gfx10 isa reason",
            ),
            (
                ShaderBridgeError::Gfx10Spv(gfx10_spv::ShaderError::Unsupported {
                    offset: 0xDEAD_BEEF,
                    what: "rt gfx10 feature",
                }),
                PsoFailureCategory::Gfx10SpvError,
                "rt gfx10 feature",
            ),
        ];

        let dir = unique_temp_dir("failed-label-roundtrip");
        let path = dir.join("shaders.spvcache");
        let blob = |i: usize| vec![0xA0 + i as u8, 0x11, 0x22, 0x33, 0x44, 0x55];
        let translate_with = |cache: &ShaderCache, i: usize, err: Option<ShaderBridgeError>| {
            cache.get_or_compile_with_translator(
                &blob(i),
                ShaderStage::Compute,
                None,
                ShaderCompileOptions::default(),
                1024,
                |_| match err {
                    Some(e) => Err(e),
                    None => panic!("reloaded failure must be served from cache"),
                },
            )
        };

        let cache = ShaderCache::new();
        let mut fresh_labels = Vec::new();
        for (i, (err, cat, label)) in cases.into_iter().enumerate() {
            let res: Result<ShaderCompileResult, ShaderBridgeError> =
                translate_with(&cache, i, Some(err));
            let err = res.err().expect("fresh failure");
            assert_eq!(classify_shader_bridge_error(&err), (cat, label));
            fresh_labels.push((cat, label));
        }
        cache.save_to_path(&path).expect("save cache");

        let (reloaded, outcome) = ShaderCache::load_from_path(&path);
        assert_eq!(outcome.status, ShaderDiskCacheLoadStatus::Loaded);
        assert_eq!(outcome.loaded_failed as usize, fresh_labels.len());
        for (i, (cat, label)) in fresh_labels.into_iter().enumerate() {
            let err = translate_with(&reloaded, i, None)
                .err()
                .expect("cached failure");
            assert_eq!(classify_shader_bridge_error(&err), (cat, label), "case {i}");
            let (_, reason) = classify_shader_bridge_error(&err);
            let info = crate::pipeline::UnavailablePsoInfo {
                stage: PsoTraceStage::Compute,
                ordinal: Some(1),
                reason,
            };
            assert_eq!(info.reason, label, "case {i}");
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tampered_failed_labels_round_trip_to_generic_cached_labels() {
        use crate::shader::ShaderCompileOptions;
        use crate::trace::classify_shader_bridge_error;

        let oversized: &'static str = "q".repeat(MAX_FAILURE_LABEL_BYTES + 1).leak();
        let bad_labels: [&'static str; 3] = ["bad\nlabel", "ctl\u{1b}[0mlabel", oversized];
        let dir = unique_temp_dir("failed-label-tamper");
        let path = dir.join("shaders.spvcache");
        let cache = ShaderCache::new();
        for (i, label) in bad_labels.iter().enumerate() {
            let blob = vec![0xB0 + i as u8, 0x01, 0x02, 0x03, 0x04];
            let res = cache.get_or_compile_with_translator(
                &blob,
                ShaderStage::Compute,
                None,
                ShaderCompileOptions::default(),
                1024,
                |_| Err(ShaderBridgeError::Malformed(label)),
            );
            assert!(res.is_err());
        }
        cache.save_to_path(&path).expect("save cache");
        let (reloaded, outcome) = ShaderCache::load_from_path(&path);
        assert_eq!(outcome.status, ShaderDiskCacheLoadStatus::Loaded);
        for i in 0..bad_labels.len() {
            let blob = vec![0xB0 + i as u8, 0x01, 0x02, 0x03, 0x04];
            let err = reloaded
                .get_or_compile_with_translator(
                    &blob,
                    ShaderStage::Compute,
                    None,
                    ShaderCompileOptions::default(),
                    1024,
                    |_| panic!("reloaded failure must be served from cache"),
                )
                .err()
                .expect("cached failure");
            assert_eq!(
                classify_shader_bridge_error(&err).1,
                "cached malformed shader error",
                "case {i}"
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn round_trip_compiled_budget_and_failed_entries_with_compression() {
        let dir = unique_temp_dir("roundtrip");
        let path = dir.join("nested").join("shaders.spvcache");

        let ok_blob = repetitive_spirv_bytes(1024, 1);
        let big_blob = spirv_bytes(1025);
        let bad_blob = [0xDE, 0xAD, 0xBE, 0xEF];

        let cache = ShaderCache::new();
        assert!(!cache.is_dirty());

        let compiled = cache
            .get_or_compile_with_root_info_and_budget(&ok_blob, ShaderStage::Compute, None, 1024)
            .expect("ok compile");
        assert!(!compiled.cache_hit);
        assert_eq!(compiled.words.len(), 1024);

        for i in 2..10u32 {
            let blob = repetitive_spirv_bytes(1024, i);
            cache
                .get_or_compile_with_root_info_and_budget(&blob, ShaderStage::Compute, None, 1024)
                .expect("compiled entry");
        }

        let over = cache
            .get_or_compile_with_root_info_and_budget(&big_blob, ShaderStage::Vertex, None, 1024)
            .expect("over budget");
        assert!(!over.cache_hit);
        assert!(over.words.is_empty());
        assert_eq!(over.exceeded_budget_words, Some(1025));

        let err = cache.get_or_compile_with_root_info(&bad_blob, ShaderStage::Fragment, None);
        assert!(matches!(err, Err(ShaderBridgeError::Unsupported(_))));

        assert!(cache.is_dirty());
        let saved = cache.save_to_path(&path).expect("save cache");
        assert!(saved.saved);
        assert_eq!(saved.saved_entries, 11);
        assert!(saved.saved_bytes > SHADER_CACHE_HEADER_LEN as u64);
        assert!(!saved.truncated_at_cap);
        assert!(!cache.is_dirty());

        // Verify v4 header fields and >3x compression ratio against uncompressed payload.
        let raw = fs::read(&path).expect("read saved file");
        let parsed = parse_header_v4(&raw).expect("parse v4 header");
        assert_eq!(parsed.format_version, 4);
        assert_ne!(parsed.base_generation, 0);
        assert_eq!(parsed.entry_count, 11);
        assert!(parsed.chunk_count >= 1);
        assert!(
            parsed.uncompressed_len > parsed.compressed_len.saturating_mul(3),
            "expected >3x zstd compression ratio: uncompressed={} compressed={}",
            parsed.uncompressed_len,
            parsed.compressed_len
        );
        assert!(
            saved.saved_bytes * 3 < parsed.uncompressed_len,
            "expected total file bytes < 1/3 of uncompressed payload: file={} uncompressed={}",
            saved.saved_bytes,
            parsed.uncompressed_len
        );

        let saved_clean = cache.save_to_path(&path).expect("clean save");
        assert!(!saved_clean.saved);
        assert_eq!(saved_clean.saved_bytes, 0);

        let info = inspect_shader_cache_header(&path).expect("header info");
        assert_eq!(info.entry_count, 11);
        assert_eq!(info.file_bytes, saved.saved_bytes);
        assert!(info.matches_current_build);

        let (reloaded, outcome) = ShaderCache::load_from_path(&path);
        assert_eq!(outcome.status, ShaderDiskCacheLoadStatus::Loaded);
        assert_eq!(outcome.loaded_compiled, 9);
        assert_eq!(outcome.loaded_exceeded_budget, 1);
        assert_eq!(outcome.loaded_failed, 1);
        assert!(!reloaded.is_dirty());
        assert_eq!(reloaded.len(), 11);

        let ok_hit = reloaded
            .get_or_compile_with_root_info_and_budget(&ok_blob, ShaderStage::Compute, None, 1024)
            .expect("reloaded compiled hit");
        assert!(ok_hit.cache_hit);
        assert_eq!(ok_hit.words, compiled.words);
        assert_eq!(ok_hit.exceeded_budget_words, None);

        let big_hit = reloaded
            .get_or_compile_with_root_info_and_budget(&big_blob, ShaderStage::Vertex, None, 1024)
            .expect("reloaded budget hit");
        assert!(big_hit.cache_hit);
        assert!(big_hit.words.is_empty());
        assert_eq!(big_hit.exceeded_budget_words, Some(1025));

        let bad_hit =
            reloaded.get_or_compile_with_root_info(&bad_blob, ShaderStage::Fragment, None);
        assert!(matches!(bad_hit, Err(ShaderBridgeError::Unsupported(_))));
        assert_eq!(reloaded.negative_hits(), 1);
        assert_eq!(reloaded.budget_hits(), 1);
        assert_eq!(reloaded.hits(), 3);
        assert_eq!(reloaded.misses(), 0);

        let big_raised = reloaded
            .get_or_compile_with_root_info_and_budget(&big_blob, ShaderStage::Vertex, None, 1025)
            .expect("raised budget recompiles");
        assert!(!big_raised.cache_hit);
        assert_eq!(big_raised.exceeded_budget_words, None);
        assert_eq!(big_raised.words.len(), 1025);
        assert!(reloaded.is_dirty());
        assert_eq!(reloaded.misses(), 1);

        let entries: Vec<_> = fs::read_dir(path.parent().unwrap())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["shaders.spvcache"]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn param_widths_presence_fidelity_none_vs_empty_vs_half() {
        let dir = unique_temp_dir("param-widths");
        let path = dir.join("pw.spvcache");

        let half_spec = ParamWidthsSpec::from_rows([(0, 0b0011, 0b0111), (3, 0b0001, 0b0001)])
            .expect("valid half spec");
        let k_none: ShaderCacheKey = ([0x10; 32], 1);
        let k_empty: ShaderCacheKey = ([0x20; 32], 1);
        let k_half: ShaderCacheKey = ([0x30; 32], 1);
        let k_memo: ShaderCacheKey = ([0x40; 32], 1);

        let memo_slot = CachedShaderEntry::new_param_widths_slot(None);
        // Simulate lazy memoization via OnceLock::set after initial insertion (as #746 does).
        memo_slot.set(half_spec).expect("memoize");

        let entries = vec![
            (
                k_none,
                CachedShaderEntry::Compiled {
                    words: Arc::new(vec![SPIRV_MAGIC, 0x0001_0600, 0, 1, 0]),
                    required_subgroup_size: None,
                    inline_static_samplers: Arc::new(Vec::new()),
                    param_widths: CachedShaderEntry::new_param_widths_slot(None),
                },
            ),
            (
                k_empty,
                CachedShaderEntry::Compiled {
                    words: Arc::new(vec![SPIRV_MAGIC, 0x0001_0600, 0, 2, 0]),
                    required_subgroup_size: None,
                    inline_static_samplers: Arc::new(Vec::new()),
                    param_widths: CachedShaderEntry::new_param_widths_slot(Some(
                        ParamWidthsSpec::EMPTY,
                    )),
                },
            ),
            (
                k_half,
                CachedShaderEntry::Compiled {
                    words: Arc::new(vec![SPIRV_MAGIC, 0x0001_0600, 0, 3, 0]),
                    required_subgroup_size: Some(32),
                    inline_static_samplers: Arc::new(Vec::new()),
                    param_widths: CachedShaderEntry::new_param_widths_slot(Some(half_spec)),
                },
            ),
            (
                k_memo,
                CachedShaderEntry::Compiled {
                    words: Arc::new(vec![SPIRV_MAGIC, 0x0001_0600, 0, 4, 0]),
                    required_subgroup_size: None,
                    inline_static_samplers: Arc::new(Vec::new()),
                    param_widths: memo_slot,
                },
            ),
        ];

        let (encoded, save_outcome) = encode_shader_cache_entries(
            &entries,
            SHADER_CACHE_TRANSLATOR_FINGERPRINT,
            MAX_SHADER_CACHE_BYTES,
        )
        .expect("encode v4");
        assert!(save_outcome.saved);
        assert_eq!(save_outcome.saved_entries, 4);
        fs::write(&path, &encoded).expect("write v4");

        let (reloaded, load_outcome) = ShaderCache::load_from_path(&path);
        assert_eq!(load_outcome.status, ShaderDiskCacheLoadStatus::Loaded);
        let (_, got) = reloaded.snapshot_entries_with_gen();
        let by_key: HashMap<_, _> = got.into_iter().collect();

        let pw_of = |key: &ShaderCacheKey| match by_key.get(key).expect("present") {
            CachedShaderEntry::Compiled { param_widths, .. } => param_widths.get().copied(),
            _ => panic!("expected Compiled"),
        };

        assert_eq!(pw_of(&k_none), None);
        assert_eq!(pw_of(&k_empty), Some(ParamWidthsSpec::EMPTY));
        assert_eq!(pw_of(&k_half), Some(half_spec));
        assert_eq!(pw_of(&k_memo), Some(half_spec));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn v3_read_migration_loads_seamlessly_and_upgrades_to_v4_on_checkpoint() {
        let dir = unique_temp_dir("v3-migrate");
        let path = dir.join("warm.spvcache");

        let inline_samplers = vec![InlineStaticSampler {
            words: [0x0000_0092, 0x00F0_0000, 0x0850_0000, 0x4000_0000],
            is_compare: true,
        }];
        let k1: ShaderCacheKey = ([0xAA; 32], 1);
        let words1 = vec![SPIRV_MAGIC, 0x0001_0600, 0, 1, 0, 42];
        let v3_entries = vec![(
            k1,
            CachedShaderEntry::Compiled {
                words: Arc::new(words1.clone()),
                required_subgroup_size: Some(64),
                inline_static_samplers: Arc::new(inline_samplers.clone()),
                param_widths: CachedShaderEntry::new_param_widths_slot(None),
            },
        )];
        let v3_bytes = encode_v3_file(&v3_entries, SHADER_CACHE_TRANSLATOR_FINGERPRINT);
        fs::write(&path, &v3_bytes).expect("write legacy v3");

        // Header-only inspection recognizes v3 with matching fingerprint.
        let info = inspect_shader_cache_header(&path).expect("inspect v3");
        assert_eq!(info.entry_count, 1);
        assert!(info.matches_current_build);

        // Load migrates v3 seamlessly without forcing recompilation.
        let (reloaded, outcome) = ShaderCache::load_from_path(&path);
        assert_eq!(outcome.status, ShaderDiskCacheLoadStatus::Loaded);
        assert_eq!(outcome.loaded_compiled, 1);
        assert_eq!(reloaded.len(), 1);
        assert_eq!(reloaded.wal_state().base_generation, 0);

        let (_, got) = reloaded.snapshot_entries_with_gen();
        match &got[0].1 {
            CachedShaderEntry::Compiled {
                words,
                required_subgroup_size,
                inline_static_samplers: got_samplers,
                param_widths,
            } => {
                assert_eq!(words.as_slice(), words1.as_slice());
                assert_eq!(*required_subgroup_size, Some(64));
                assert_eq!(got_samplers.as_slice(), inline_samplers.as_slice());
                assert_eq!(param_widths.get().copied(), None);
            }
            _ => panic!("expected Compiled"),
        }

        // Inserting a new entry and checkpointing upgrades base file to v4 (no orphan WAL).
        let blob2 = spirv_bytes(8);
        reloaded
            .get_or_compile_with_root_info(&blob2, ShaderStage::Compute, None)
            .expect("compile blob2");
        let saved = reloaded.checkpoint_to_path(&path).expect("upgrade to v4");
        assert!(saved.saved);
        assert_eq!(saved.saved_entries, 2);
        assert!(!sibling_shader_cache_wal_path(&path).exists());
        let raw_v4 = fs::read(&path).expect("read upgraded v4");
        let hdr_v4 = parse_header_v4(&raw_v4).expect("parse v4 header");
        assert_eq!(hdr_v4.format_version, 4);
        assert_ne!(hdr_v4.base_generation, 0);

        // Reload upgraded v4 -> both entries preserved.
        let (reloaded2, outcome2) = ShaderCache::load_from_path(&path);
        assert_eq!(outcome2.status, ShaderDiskCacheLoadStatus::Loaded);
        assert_eq!(reloaded2.len(), 2);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn multi_chunk_parallel_round_trip_and_corrupt_chunk_fail_closed() {
        let dir = unique_temp_dir("multichunk");
        let path = dir.join("chunks.spvcache");

        let mut entries = Vec::new();
        for i in 0..16u32 {
            let mut key = [0u8; 32];
            key[0..4].copy_from_slice(&i.to_le_bytes());
            let mut words = vec![SPIRV_MAGIC, 0x0001_0600, i, 1, 0];
            words.resize(128, i.wrapping_mul(0x0101_0101));
            entries.push((
                (key, 2u8),
                CachedShaderEntry::Compiled {
                    words: Arc::new(words),
                    required_subgroup_size: None,
                    inline_static_samplers: Arc::new(Vec::new()),
                    param_widths: CachedShaderEntry::new_param_widths_slot(Some(
                        ParamWidthsSpec::EMPTY,
                    )),
                },
            ));
        }

        // Force multiple small chunks (~400 B each -> 8+ chunks).
        let (encoded, save_outcome) = encode_shader_cache_entries_with_chunk_target(
            &entries,
            SHADER_CACHE_TRANSLATOR_FINGERPRINT,
            MAX_SHADER_CACHE_BYTES,
            400,
        )
        .expect("encode multi-chunk");
        assert!(save_outcome.saved);
        let hdr = parse_header_v4(&encoded).expect("header");
        assert!(
            hdr.chunk_count >= 4,
            "expected multi-chunk file, got {} chunks",
            hdr.chunk_count
        );

        let (decoded, dec_outcome) =
            decode_shader_cache_bytes(&encoded, SHADER_CACHE_TRANSLATOR_FINGERPRINT);
        assert_eq!(dec_outcome.status, ShaderDiskCacheLoadStatus::Loaded);
        assert_eq!(dec_outcome.loaded_compiled, 16);
        assert_eq!(decoded.len(), 16);

        let (_, got) = decoded.snapshot_entries_with_gen();
        let got_map: HashMap<_, _> = got.into_iter().collect();
        for (k, orig) in &entries {
            let (orig_words, orig_pw) = match orig {
                CachedShaderEntry::Compiled {
                    words,
                    param_widths,
                    ..
                } => (words, param_widths.get().copied()),
                _ => unreachable!(),
            };
            let (got_words, got_pw) = match got_map.get(k).expect("key present") {
                CachedShaderEntry::Compiled {
                    words,
                    param_widths,
                    ..
                } => (words, param_widths.get().copied()),
                _ => unreachable!(),
            };
            assert_eq!(got_words.as_slice(), orig_words.as_slice());
            assert_eq!(got_pw, orig_pw);
        }

        // Flip a byte in the final chunk payload -> ChecksumMismatch (fail-closed whole file).
        let mut corrupt_chunk = encoded.clone();
        let last = corrupt_chunk.len() - 1;
        corrupt_chunk[last] ^= 0x40;
        let (bad_cache, bad_outcome) =
            decode_shader_cache_bytes(&corrupt_chunk, SHADER_CACHE_TRANSLATOR_FINGERPRINT);
        assert_eq!(
            bad_outcome.status,
            ShaderDiskCacheLoadStatus::ChecksumMismatch
        );
        assert!(bad_cache.is_empty());

        // Over-declared summed uncompressed_len -> Oversize BEFORE spawning workers.
        let mut oversize = encoded.clone();
        oversize[68..76]
            .copy_from_slice(&((MAX_SHADER_CACHE_UNCOMPRESSED_BYTES as u64) + 1).to_le_bytes());
        let (ov_cache, ov_outcome) =
            decode_shader_cache_bytes(&oversize, SHADER_CACHE_TRANSLATOR_FINGERPRINT);
        assert_eq!(ov_outcome.status, ShaderDiskCacheLoadStatus::Corrupt);
        assert!(ov_cache.is_empty());

        fs::write(&path, &encoded).expect("write multi-chunk");
        let (reloaded, ro) = ShaderCache::load_from_path(&path);
        assert_eq!(ro.status, ShaderDiskCacheLoadStatus::Loaded);
        assert_eq!(reloaded.len(), 16);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn wal_incremental_append_tail_recovery_stale_gen_and_compaction() {
        let dir = unique_temp_dir("wal");
        let path = dir.join("cache.spvcache");
        let wal_path = sibling_shader_cache_wal_path(&path);

        // 1. Seed initial v4 base with 1 entry.
        let cache = ShaderCache::new();
        let b0 = repetitive_spirv_bytes(64, 0);
        cache
            .get_or_compile_with_root_info(&b0, ShaderStage::Compute, None)
            .expect("b0");
        let base_save = cache.checkpoint_to_path(&path).expect("initial v4 base");
        assert!(base_save.saved);
        assert!(path.exists());
        assert!(!wal_path.exists());
        let base_gen_1 = parse_header_v4(&fs::read(&path).unwrap())
            .unwrap()
            .base_generation;

        // 2. Append two incremental WAL batches without rewriting the base file.
        let b1 = repetitive_spirv_bytes(64, 1);
        cache
            .get_or_compile_with_root_info(&b1, ShaderStage::Vertex, None)
            .expect("b1");
        let wal1 = cache.checkpoint_to_path(&path).expect("wal1");
        assert!(wal1.saved);
        assert_eq!(wal1.saved_entries, 1);
        assert!(wal_path.exists());
        assert_eq!(
            parse_header_v4(&fs::read(&path).unwrap())
                .unwrap()
                .base_generation,
            base_gen_1
        );

        let b2 = repetitive_spirv_bytes(64, 2);
        cache
            .get_or_compile_with_root_info(&b2, ShaderStage::Fragment, None)
            .expect("b2");
        let wal2 = cache.checkpoint_to_path(&path).expect("wal2");
        assert!(wal2.saved);
        assert_eq!(wal2.saved_entries, 1);

        // 3. Reload recovers base + both WAL batches (3 entries total).
        let (reloaded, outcome) = ShaderCache::load_from_path(&path);
        assert_eq!(outcome.status, ShaderDiskCacheLoadStatus::Loaded);
        assert_eq!(outcome.loaded_compiled, 3);
        assert_eq!(reloaded.len(), 3);

        // 4. Corrupt/truncated tail on WAL stops replay cleanly and is truncated on next append.
        let good_wal_len = fs::metadata(&wal_path).unwrap().len();
        let mut f = OpenOptions::new().append(true).open(&wal_path).unwrap();
        f.write_all(b"partial-tail-junk").unwrap();
        drop(f);

        let (rec, rec_outcome) = ShaderCache::load_from_path(&path);
        assert_eq!(rec_outcome.status, ShaderDiskCacheLoadStatus::Loaded);
        assert_eq!(rec.len(), 3);
        assert!(rec.wal_state().wal_needs_truncate);
        assert_eq!(rec.wal_state().wal_valid_len, good_wal_len);

        let b3 = repetitive_spirv_bytes(64, 3);
        rec.get_or_compile_with_root_info(&b3, ShaderStage::Compute, None)
            .expect("b3");
        let wal3 = rec.checkpoint_to_path(&path).expect("wal3 after truncate");
        assert!(wal3.saved);
        assert_eq!(wal3.saved_entries, 1);

        let (rec2, rec2_outcome) = ShaderCache::load_from_path(&path);
        assert_eq!(rec2_outcome.status, ShaderDiskCacheLoadStatus::Loaded);
        assert_eq!(rec2.len(), 4);

        // 5. Compaction threshold rewrites base with a new generation and removes `.wal`.
        let b4 = repetitive_spirv_bytes(64, 4);
        rec2.get_or_compile_with_root_info(&b4, ShaderStage::Compute, None)
            .expect("b4");
        let compacted = checkpoint_shader_cache_to_path_with_threshold(
            &rec2,
            &path,
            MAX_SHADER_CACHE_BYTES,
            MAX_SHADER_CACHE_UNCOMPRESSED_BYTES,
            SHADER_CACHE_TRANSLATOR_FINGERPRINT,
            1, // force compaction
            V4_TARGET_CHUNK_UNCOMPRESSED_BYTES,
        )
        .expect("compact");
        assert!(compacted.saved);
        assert_eq!(compacted.saved_entries, 5);
        assert!(!wal_path.exists());
        let base_gen_2 = parse_header_v4(&fs::read(&path).unwrap())
            .unwrap()
            .base_generation;
        assert_ne!(base_gen_2, base_gen_1);

        // 6. Stale-generation WAL left behind (crash window between rename and unlink) is ignored.
        let b_stale = repetitive_spirv_bytes(64, 99);
        let stale_key = (*blake3::hash(&b_stale).as_bytes(), 2u8);
        let stale_entry = CachedShaderEntry::Compiled {
            words: Arc::new(vec![SPIRV_MAGIC, 0x0001_0600, 99, 1, 0]),
            required_subgroup_size: None,
            inline_static_samplers: Arc::new(Vec::new()),
            param_widths: CachedShaderEntry::new_param_widths_slot(None),
        };
        let stale_items = vec![(stale_key, stale_entry)];
        let stale_refs: Vec<_> = stale_items.iter().collect();
        let (stale_comp, stale_uncomp) =
            compress_entries_bounded(&stale_refs, MAX_SHADER_CACHE_BYTES, true)
                .unwrap()
                .unwrap();
        let stale_hash = *blake3::hash(&stale_comp).as_bytes();
        let stale_hdr = format_wal_header(
            SHADER_CACHE_TRANSLATOR_FINGERPRINT,
            base_gen_1, // stale!
            1,
            stale_comp.len() as u64,
            stale_uncomp,
            &stale_hash,
        );
        let mut stale_bytes = Vec::new();
        stale_bytes.extend_from_slice(&stale_hdr);
        stale_bytes.extend_from_slice(&stale_comp);
        fs::write(&wal_path, &stale_bytes).expect("write stale wal");

        let (after_stale, after_stale_outcome) = ShaderCache::load_from_path(&path);
        assert_eq!(
            after_stale_outcome.status,
            ShaderDiskCacheLoadStatus::Loaded
        );
        assert_eq!(after_stale.len(), 5);

        // 7. Mismatched-fingerprint WAL is also ignored.
        let mut bad_fp = SHADER_CACHE_TRANSLATOR_FINGERPRINT;
        bad_fp[0] ^= 0xFF;
        let bad_fp_hdr = format_wal_header(
            bad_fp,
            base_gen_2,
            1,
            stale_comp.len() as u64,
            stale_uncomp,
            &stale_hash,
        );
        let mut bad_fp_bytes = Vec::new();
        bad_fp_bytes.extend_from_slice(&bad_fp_hdr);
        bad_fp_bytes.extend_from_slice(&stale_comp);
        fs::write(&wal_path, &bad_fp_bytes).expect("write bad fp wal");

        let (after_bad_fp, after_bad_fp_outcome) = ShaderCache::load_from_path(&path);
        assert_eq!(
            after_bad_fp_outcome.status,
            ShaderDiskCacheLoadStatus::Loaded
        );
        assert_eq!(after_bad_fp.len(), 5);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn priority_truncation_preserves_negative_and_budget_entries_before_compiled() {
        let dir = unique_temp_dir("priority-cap");
        let path = dir.join("priority.spvcache");
        let cache = ShaderCache::new();

        for seed in 0..6u32 {
            let blob = pseudo_random_spirv_bytes(256, seed);
            cache
                .get_or_compile_with_root_info_and_budget(&blob, ShaderStage::Compute, None, 256)
                .expect("compile pseudo-random spirv");
        }

        let mut budget_blobs = Vec::new();
        for i in 0..4usize {
            let blob = spirv_bytes(300 + i);
            let res = cache
                .get_or_compile_with_root_info_and_budget(&blob, ShaderStage::Vertex, None, 256)
                .expect("over budget");
            assert_eq!(res.exceeded_budget_words, Some(300 + i));
            budget_blobs.push(blob);
        }

        let mut failed_blobs = Vec::new();
        for i in 0..3u8 {
            let blob = [0xDE, 0xAD, 0xBE, i];
            let err = cache.get_or_compile_with_root_info(&blob, ShaderStage::Fragment, None);
            assert!(matches!(err, Err(ShaderBridgeError::Unsupported(_))));
            failed_blobs.push(blob);
        }

        let tight_cap = 2200usize;
        let outcome = save_shader_cache_to_path_with_cap_and_fp(
            &cache,
            &path,
            tight_cap,
            SHADER_CACHE_TRANSLATOR_FINGERPRINT,
        )
        .expect("priority bounded save");
        assert!(outcome.saved);
        assert!(outcome.truncated_at_cap);
        assert!(outcome.saved_bytes <= tight_cap as u64);
        assert!(outcome.saved_entries >= 7);
        assert!(outcome.saved_entries < 13);

        let (reloaded, load_outcome) = ShaderCache::load_from_path(&path);
        assert_eq!(load_outcome.status, ShaderDiskCacheLoadStatus::Loaded);
        assert_eq!(load_outcome.loaded_exceeded_budget, 4);
        assert_eq!(load_outcome.loaded_failed, 3);
        assert!(load_outcome.loaded_compiled < 6);
        assert_eq!(reloaded.len() as u64, outcome.saved_entries);

        for (i, blob) in budget_blobs.iter().enumerate() {
            let hit = reloaded
                .get_or_compile_with_root_info_and_budget(blob, ShaderStage::Vertex, None, 256)
                .expect("budget entry preserved");
            assert!(hit.cache_hit);
            assert_eq!(hit.exceeded_budget_words, Some(300 + i));
        }
        for blob in &failed_blobs {
            let err = reloaded.get_or_compile_with_root_info(blob, ShaderStage::Fragment, None);
            assert!(matches!(err, Err(ShaderBridgeError::Unsupported(_))));
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fail_closed_legacy_v1_v2_corrupt_zstd_trailing_and_decompression_bomb() {
        let dir = unique_temp_dir("fail-closed");
        let path = dir.join("cache.spvcache");

        let (missing_cache, missing_outcome) = ShaderCache::load_from_path(&path);
        assert_eq!(missing_outcome.status, ShaderDiskCacheLoadStatus::Missing);
        assert!(missing_cache.is_empty());

        // Legacy v1 header -> VersionMismatch.
        let mut legacy_v1_short = vec![0u8; 88];
        legacy_v1_short[0..8].copy_from_slice(&SHADER_CACHE_MAGIC);
        legacy_v1_short[8..12].copy_from_slice(&1u32.to_le_bytes());
        legacy_v1_short[12..44].copy_from_slice(&SHADER_CACHE_TRANSLATOR_FINGERPRINT);
        fs::write(&path, &legacy_v1_short).unwrap();
        let (c, o) = ShaderCache::load_from_path(&path);
        assert_eq!(o.status, ShaderDiskCacheLoadStatus::VersionMismatch);
        assert!(c.is_empty());
        assert!(inspect_shader_cache_header(&path).is_none());

        // Legacy v2 header -> VersionMismatch.
        let mut legacy_v2 = vec![0u8; 128];
        legacy_v2[0..8].copy_from_slice(&SHADER_CACHE_MAGIC);
        legacy_v2[8..12].copy_from_slice(&2u32.to_le_bytes());
        legacy_v2[12..44].copy_from_slice(&SHADER_CACHE_TRANSLATOR_FINGERPRINT);
        fs::write(&path, &legacy_v2).unwrap();
        let (c, o) = ShaderCache::load_from_path(&path);
        assert_eq!(o.status, ShaderDiskCacheLoadStatus::VersionMismatch);
        assert!(c.is_empty());
        assert!(
            !inspect_shader_cache_header(&path)
                .unwrap()
                .matches_current_build
        );

        let blob = spirv_bytes(6);
        let cache = ShaderCache::new();
        cache
            .get_or_compile_with_root_info(&blob, ShaderStage::Compute, None)
            .expect("compile");
        let saved = cache.save_to_path(&path).expect("save");
        assert!(saved.saved);
        let valid = fs::read(&path).expect("read valid");

        // Bad magic.
        let mut bad_magic = valid.clone();
        bad_magic[0] ^= 0xFF;
        fs::write(&path, &bad_magic).unwrap();
        let (c, o) = ShaderCache::load_from_path(&path);
        assert_eq!(o.status, ShaderDiskCacheLoadStatus::Corrupt);
        assert!(c.is_empty());

        // Bad version.
        let mut bad_ver = valid.clone();
        bad_ver[8..12].copy_from_slice(&(SHADER_CACHE_FORMAT_VERSION + 1).to_le_bytes());
        fs::write(&path, &bad_ver).unwrap();
        let (c, o) = ShaderCache::load_from_path(&path);
        assert_eq!(o.status, ShaderDiskCacheLoadStatus::VersionMismatch);
        assert!(c.is_empty());

        // Mismatched fingerprint.
        let mut bad_fp = valid.clone();
        bad_fp[12] ^= 0x01;
        fs::write(&path, &bad_fp).unwrap();
        let (c, o) = ShaderCache::load_from_path(&path);
        assert_eq!(o.status, ShaderDiskCacheLoadStatus::FingerprintMismatch);
        assert!(c.is_empty());
        assert!(
            !inspect_shader_cache_header(&path)
                .unwrap()
                .matches_current_build
        );

        // Truncated file.
        fs::write(&path, &valid[..10]).unwrap();
        let (c, o) = ShaderCache::load_from_path(&path);
        assert_eq!(o.status, ShaderDiskCacheLoadStatus::Corrupt);
        assert!(c.is_empty());

        fs::write(&path, &valid[..valid.len() - 1]).unwrap();
        let (c, o) = ShaderCache::load_from_path(&path);
        assert_eq!(o.status, ShaderDiskCacheLoadStatus::Corrupt);
        assert!(c.is_empty());

        // Trailing garbage byte.
        let mut trailing = valid.clone();
        trailing.push(0xAA);
        fs::write(&path, &trailing).unwrap();
        let (c, o) = ShaderCache::load_from_path(&path);
        assert_eq!(o.status, ShaderDiskCacheLoadStatus::Corrupt);
        assert!(c.is_empty());

        // Flipped payload bit -> ChecksumMismatch.
        let mut flipped = valid.clone();
        let last = flipped.len() - 1;
        flipped[last] ^= 0x80;
        fs::write(&path, &flipped).unwrap();
        let (c, o) = ShaderCache::load_from_path(&path);
        assert_eq!(o.status, ShaderDiskCacheLoadStatus::ChecksumMismatch);
        assert!(c.is_empty());

        // Valid v3 checksum wrapping corrupt zstd bytes -> Corrupt.
        let corrupt_zstd = b"not-a-valid-zstd-frame";
        let corrupt_zstd_file =
            make_v3_file_bytes(SHADER_CACHE_TRANSLATOR_FINGERPRINT, 0, corrupt_zstd, 0);
        fs::write(&path, &corrupt_zstd_file).unwrap();
        let (c, o) = ShaderCache::load_from_path(&path);
        assert_eq!(o.status, ShaderDiskCacheLoadStatus::Corrupt);
        assert!(c.is_empty());

        // Decompression bomb under-declared -> Corrupt.
        let bomb_raw = vec![0u8; 256 * 1024];
        let bomb_compressed = zstd::bulk::compress(&bomb_raw, ZSTD_COMPRESSION_LEVEL).unwrap();
        let bomb_underdeclared = make_v3_file_bytes(
            SHADER_CACHE_TRANSLATOR_FINGERPRINT,
            0,
            &bomb_compressed,
            1024,
        );
        fs::write(&path, &bomb_underdeclared).unwrap();
        let (c, o) = ShaderCache::load_from_path(&path);
        assert_eq!(o.status, ShaderDiskCacheLoadStatus::Corrupt);
        assert!(c.is_empty());

        // Decompression bomb exceeding cap -> Oversize.
        let bomb_capped = make_v3_file_bytes(
            SHADER_CACHE_TRANSLATOR_FINGERPRINT,
            0,
            &bomb_compressed,
            bomb_raw.len() as u64,
        );
        fs::write(&path, &bomb_capped).unwrap();
        let (c, o) = load_shader_cache_from_path_with_caps_and_fp(
            &path,
            MAX_SHADER_CACHE_BYTES,
            64 * 1024,
            SHADER_CACHE_TRANSLATOR_FINGERPRINT,
        );
        assert_eq!(o.status, ShaderDiskCacheLoadStatus::Oversize);
        assert!(c.is_empty());

        // Forged huge entry_count with valid checksum -> Corrupt (no unbounded allocation).
        let forged_count_file = make_v3_file_bytes(
            SHADER_CACHE_TRANSLATOR_FINGERPRINT,
            u32::MAX,
            &bomb_compressed,
            bomb_raw.len() as u64,
        );
        fs::write(&path, &forged_count_file).unwrap();
        let (c, o) = ShaderCache::load_from_path(&path);
        assert_eq!(o.status, ShaderDiskCacheLoadStatus::Corrupt);
        assert!(c.is_empty());

        // Oversize compressed file cap -> Oversize.
        fs::write(&path, &valid).unwrap();
        let (c, o) = load_shader_cache_from_path_with_cap_and_fp(
            &path,
            valid.len() - 1,
            SHADER_CACHE_TRANSLATOR_FINGERPRINT,
        );
        assert_eq!(o.status, ShaderDiskCacheLoadStatus::Oversize);
        assert!(c.is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_respects_max_bytes_cap_and_sibling_path_helper() {
        let dir = unique_temp_dir("cap");
        let path = dir.join("bounded.spvcache");

        let cache = ShaderCache::new();
        for i in 0..8u32 {
            let blob = pseudo_random_spirv_bytes(64, 100 + i);
            cache
                .get_or_compile_with_root_info(&blob, ShaderStage::Compute, None)
                .expect("compile");
        }
        let outcome = save_shader_cache_to_path_with_cap_and_fp(
            &cache,
            &path,
            1024,
            SHADER_CACHE_TRANSLATOR_FINGERPRINT,
        )
        .expect("bounded save");
        assert!(outcome.saved);
        assert!(outcome.truncated_at_cap);
        assert!(outcome.saved_bytes <= 1024);
        assert!(outcome.saved_entries < 8);
        assert!(outcome.saved_entries > 0);

        let (reloaded, load_outcome) = ShaderCache::load_from_path(&path);
        assert_eq!(load_outcome.status, ShaderDiskCacheLoadStatus::Loaded);
        assert_eq!(reloaded.len() as u64, outcome.saved_entries);

        let (_, entries) = cache.snapshot_entries_with_gen();
        let (encoded, enc_outcome) =
            encode_shader_cache_entries(&entries, SHADER_CACHE_TRANSLATOR_FINGERPRINT, 1024)
                .expect("encode");
        assert!(enc_outcome.truncated_at_cap);
        assert_eq!(encoded.len() as u64, enc_outcome.saved_bytes);
        let (decoded, dec_outcome) =
            decode_shader_cache_bytes(&encoded, SHADER_CACHE_TRANSLATOR_FINGERPRINT);
        assert_eq!(dec_outcome.status, ShaderDiskCacheLoadStatus::Loaded);
        assert_eq!(decoded.len() as u64, enc_outcome.saved_entries);

        let pc = Path::new("vk_pipeline_cache.bin");
        assert_eq!(
            sibling_shader_cache_path(pc),
            PathBuf::from("vk_pipeline_cache.bin.spvcache")
        );
        assert_eq!(
            sibling_shader_cache_wal_path(&sibling_shader_cache_path(pc)),
            PathBuf::from("vk_pipeline_cache.bin.spvcache.wal")
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn generation_dirty_tracking_preserves_concurrent_inserts() {
        let dir = unique_temp_dir("gen-dirty");
        let path = dir.join("gen.spvcache");

        let cache = ShaderCache::new();
        assert!(!cache.is_dirty());

        let blob1 = spirv_bytes(6);
        let blob2 = spirv_bytes(7);
        cache
            .get_or_compile_with_root_info(&blob1, ShaderStage::Compute, None)
            .expect("compile blob1");
        assert!(cache.is_dirty());

        let (gen1, entries1) = cache.snapshot_entries_with_gen();
        assert_eq!(entries1.len(), 1);

        cache
            .get_or_compile_with_root_info(&blob2, ShaderStage::Vertex, None)
            .expect("compile blob2");

        cache.mark_saved(gen1);
        assert!(cache.is_dirty());

        let outcome = cache.save_to_path(&path).expect("save both entries");
        assert!(outcome.saved);
        assert_eq!(outcome.saved_entries, 2);
        assert!(!cache.is_dirty());

        let (reloaded, load_outcome) = ShaderCache::load_from_path(&path);
        assert_eq!(load_outcome.status, ShaderDiskCacheLoadStatus::Loaded);
        assert_eq!(reloaded.len(), 2);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn constants_match_v4_limits() {
        assert_eq!(SHADER_CACHE_FORMAT_VERSION, 4);
        assert_eq!(SHADER_CACHE_HEADER_LEN, 76);
        assert_eq!(V4_CHUNK_DIR_ENTRY_LEN, 52);
        assert_eq!(WAL_CHUNK_HEADER_LEN, 104);
        assert_eq!(SHADER_CACHE_WAL_COMPACT_THRESHOLD_BYTES, 64 * 1024 * 1024);
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(MAX_SHADER_CACHE_BYTES, 2 * 1024 * 1024 * 1024);
            assert_eq!(MAX_SHADER_CACHE_UNCOMPRESSED_BYTES, 8 * 1024 * 1024 * 1024);
        }
    }
}

#[cfg(test)]
mod runtime_wiring_tests {
    use std::sync::Arc;

    use gantry_host_api::pipeline::ShaderStage;

    use crate::device::ID3D12Device;
    use crate::dxgi::FrameSink;
    use crate::exports::{D3D12RuntimeContext, win64_d3d12_create_device};
    use crate::shader::{SPIRV_MAGIC, ShaderCache};

    #[test]
    fn d3d12_runtime_context_with_shader_cache_shares_arc_with_device() {
        let host = Arc::new(gantry_host_api::mock::MockHost::new());
        let cache = Arc::new(ShaderCache::new());
        let words: [u32; 5] = [SPIRV_MAGIC, 0x0001_0600, 0, 1, 0];
        let mut blob = Vec::new();
        for w in words {
            blob.extend_from_slice(&w.to_le_bytes());
        }
        cache
            .get_or_compile_with_root_info(&blob, ShaderStage::Compute, None)
            .expect("prime cache");
        assert_eq!(cache.len(), 1);

        let ctx = D3D12RuntimeContext::new(host, Arc::new(FrameSink::new()), None)
            .with_shader_cache(Arc::clone(&cache));
        let _guard = ctx.enter();
        let mut raw_dev: *mut std::ffi::c_void = std::ptr::null_mut();
        let hr = unsafe {
            win64_d3d12_create_device(std::ptr::null_mut(), 0, std::ptr::null(), &mut raw_dev)
        };
        assert_eq!(hr, crate::com::S_OK);
        assert!(!raw_dev.is_null());

        let dev = unsafe { ID3D12Device::from_raw(raw_dev) }.expect("valid device");
        assert!(Arc::ptr_eq(&dev.state.shader_cache, &cache));
        assert_eq!(dev.state.shader_cache.len(), 1);
        let hit = dev
            .state
            .shader_cache
            .get_or_compile_with_root_info(&blob, ShaderStage::Compute, None)
            .expect("hit primed shared cache");
        assert!(hit.cache_hit);
        assert_eq!(cache.hits(), 1);

        let _ = unsafe { crate::com::ComPtr::from_raw_owned(raw_dev.cast::<ID3D12Device>()) };
    }
}
