use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(doc)]
use crate::shader::{InlineStaticSampler, ParamWidthsSpec, ShaderCache};

use super::SHADER_CACHE_TRANSLATOR_FINGERPRINT;

/// Persistent shader cache binary magic (`"NYXSPVC\0"`).
pub const SHADER_CACHE_MAGIC: [u8; 8] = *b"NYXSPVC\0";

/// Incremental shader cache WAL binary magic (`"NYXSPVW\0"`).
pub const SHADER_CACHE_WAL_MAGIC: [u8; 8] = *b"NYXSPVW\0";

/// Current persistent shader cache binary format version.
pub const SHADER_CACHE_FORMAT_VERSION: u32 = 4;

/// Legacy v3 format version retained for seamless read-migration.
pub(super) const SHADER_CACHE_FORMAT_VERSION_V3: u32 = 3;

/// Fixed byte length of the little-endian v4 file header.
pub const SHADER_CACHE_HEADER_LEN: usize = 8 + 4 + 32 + 8 + 4 + 4 + 8 + 8;

/// Fixed byte length of the little-endian v3 file header.
pub(super) const SHADER_CACHE_HEADER_LEN_V3: usize = 8 + 4 + 32 + 4 + 8 + 8 + 32;

/// Fixed byte length of one v4 chunk directory record.
pub(super) const V4_CHUNK_DIR_ENTRY_LEN: usize = 8 + 8 + 4 + 32;

/// Fixed byte length of one WAL chunk header.
pub(super) const WAL_CHUNK_HEADER_LEN: usize = 8 + 4 + 32 + 8 + 4 + 8 + 8 + 32;

/// Target uncompressed byte budget per independent v4 chunk (~3 MiB).
pub(super) const V4_TARGET_CHUNK_UNCOMPRESSED_BYTES: usize = 3 * 1024 * 1024;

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
pub(super) const ZSTD_COMPRESSION_LEVEL: i32 = 1;

/// Scratch buffer size used when streaming decompressed payload bytes.
pub(super) const DECOMPRESS_SCRATCH_BYTES: usize = 64 * 1024;

/// Maximum cached error message length stored per `Failed` entry.
pub(super) const MAX_CACHED_ERROR_MSG_BYTES: usize = 4096;

/// Maximum distinct recovered failure labels interned process-wide (bounds leaks from
/// tampered cache files; upstream literal sets are in the hundreds).
pub(super) const MAX_INTERNED_FAILURE_LABELS: usize = 512;

/// Maximum byte length of one recoverable failure label.
pub(super) const MAX_FAILURE_LABEL_BYTES: usize = 256;

/// Maximum hex digits accepted for the `GFX10 code at 0x<hex>` offset prefix.
pub(super) const MAX_GFX10_OFFSET_HEX_DIGITS: usize = 16;

/// Maximum inline static samplers stored per `Compiled` entry.
pub(super) const MAX_INLINE_STATIC_SAMPLERS: usize = 4096;

/// Serialized byte length of one [`InlineStaticSampler`] record (`4 * u32 + u8`).
pub(super) const INLINE_SAMPLER_RECORD_BYTES: usize = 17;

/// Serialized byte length of a present [`ParamWidthsSpec`] (`present_mask: u32 + rows: [u8; 32]`).
pub(super) const PARAM_WIDTHS_BODY_BYTES: usize = 4 + 32;

/// Entry discriminant tags in the serialized payload.
pub(super) const TAG_COMPILED: u8 = 0;
pub(super) const TAG_EXCEEDED_BUDGET: u8 = 1;
pub(super) const TAG_FAILED: u8 = 2;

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
    pub(super) const fn empty(status: ShaderDiskCacheLoadStatus) -> Self {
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
pub(super) struct ParsedHeaderV4 {
    pub(super) format_version: u32,
    pub(super) fingerprint: [u8; 32],
    pub(super) base_generation: u64,
    pub(super) entry_count: u32,
    pub(super) chunk_count: u32,
    pub(super) compressed_len: u64,
    pub(super) uncompressed_len: u64,
}

/// Parsed v4 chunk directory record.
#[derive(Clone, Copy)]
pub(super) struct ChunkDirEntry {
    pub(super) compressed_len: u64,
    pub(super) uncompressed_len: u64,
    pub(super) entry_count: u32,
    pub(super) chunk_blake3: [u8; 32],
}

/// Parsed legacy v3 file header.
pub(super) struct ParsedHeaderV3 {
    pub(super) format_version: u32,
    pub(super) fingerprint: [u8; 32],
    pub(super) entry_count: u32,
    pub(super) compressed_len: u64,
    pub(super) uncompressed_len: u64,
    pub(super) payload_blake3: [u8; 32],
}

/// Parsed WAL chunk header.
pub(super) struct ParsedWalHeader {
    pub(super) format_version: u32,
    pub(super) fingerprint: [u8; 32],
    pub(super) base_generation: u64,
    pub(super) entry_count: u32,
    pub(super) compressed_len: u64,
    pub(super) uncompressed_len: u64,
    pub(super) chunk_blake3: [u8; 32],
}

pub(super) fn parse_header_v4(bytes: &[u8]) -> Result<ParsedHeaderV4, ShaderDiskCacheLoadStatus> {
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

pub(super) fn format_header_v4(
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

pub(super) fn parse_chunk_dir_entry(bytes: &[u8]) -> ChunkDirEntry {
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

pub(super) fn write_chunk_dir_entry(out: &mut [u8], entry: &ChunkDirEntry) {
    out[0..8].copy_from_slice(&entry.compressed_len.to_le_bytes());
    out[8..16].copy_from_slice(&entry.uncompressed_len.to_le_bytes());
    out[16..20].copy_from_slice(&entry.entry_count.to_le_bytes());
    out[20..52].copy_from_slice(&entry.chunk_blake3);
}

pub(super) fn parse_header_v3(bytes: &[u8]) -> Result<ParsedHeaderV3, ShaderDiskCacheLoadStatus> {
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
pub(super) fn format_header_v3(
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

pub(super) fn parse_wal_header(bytes: &[u8]) -> Option<ParsedWalHeader> {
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

pub(super) fn format_wal_header(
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

pub(super) fn next_base_generation(prev: u64) -> u64 {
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

pub(super) fn is_valid_cache_file_path(path: &Path) -> bool {
    !path.as_os_str().is_empty()
        && !ends_with_path_separator(path)
        && path.file_name().is_some_and(|n| !n.is_empty())
}

pub(super) fn base_header_matches(
    path: &Path,
    expected_generation: u64,
    expected_fp: [u8; 32],
) -> bool {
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
