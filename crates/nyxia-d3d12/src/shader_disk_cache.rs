//! Versioned, zstd-compressed, checksummed, atomic disk persistence for [`ShaderCache`].
//!
//! Binary format v3 (little-endian):
//! - Header (96 bytes):
//!   - `magic: [u8; 8]` = `b"NYXSPVC\0"`
//!   - `format_version: u32` = `3`
//!   - `translator_fingerprint: [u8; 32]` (build-time fingerprint over translator sources & lockfile)
//!   - `entry_count: u32`
//!   - `compressed_len: u64`
//!   - `uncompressed_len: u64`
//!   - `payload_blake3: [u8; 32]` (BLAKE3 over the compressed payload bytes)
//! - Payload (`compressed_len` bytes, covered by `payload_blake3`):
//!   Single zstd frame (compression level 1) decoding to exactly `uncompressed_len` bytes,
//!   containing `entry_count` entries ordered by priority tier (Tier 0: `ExceededBudget` and
//!   `Failed`, Tier 1: `Compiled`; deterministic key order within each tier):
//!   - `digest: [u8; 32]`
//!   - `stage: u8`
//!   - `tag: u8`:
//!     - `0` (`Compiled`): `has_subgroup: u8`, `subgroup_size: u32`, `inline_sampler_count: u32`,
//!       `inline_samplers: [([u32; 4], u8); inline_sampler_count]`, `word_count: u32`,
//!       `words: [u32; word_count]`
//!     - `1` (`ExceededBudget`): `word_count: u64`
//!     - `2` (`Failed`): `error_kind: u8`, `message_len: u32`, `message: [u8; message_len]`

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::shader::{
    CachedShaderEntry, CachedShaderErrorKind, InlineStaticSampler, ShaderCache, ShaderCacheKey,
};

include!(concat!(env!("OUT_DIR"), "/shader_cache_fingerprint.rs"));

/// Persistent shader cache binary magic (`"NYXSPVC\0"`).
pub const SHADER_CACHE_MAGIC: [u8; 8] = *b"NYXSPVC\0";

/// Current persistent shader cache binary format version.
pub const SHADER_CACHE_FORMAT_VERSION: u32 = 3;

/// Fixed byte length of the little-endian v3 file header.
pub const SHADER_CACHE_HEADER_LEN: usize = 8 + 4 + 32 + 4 + 8 + 8 + 32;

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

/// Zstd compression level used for the v2 entry stream.
const ZSTD_COMPRESSION_LEVEL: i32 = 1;

/// Scratch buffer size used when streaming decompressed payload bytes.
const DECOMPRESS_SCRATCH_BYTES: usize = 64 * 1024;

/// Maximum cached error message length stored per `Failed` entry.
const MAX_CACHED_ERROR_MSG_BYTES: usize = 4096;

/// Maximum inline static samplers stored per `Compiled` entry.
const MAX_INLINE_STATIC_SAMPLERS: usize = 4096;

/// Serialized byte length of one [`InlineStaticSampler`] record (`4 * u32 + u8`).
const INLINE_SAMPLER_RECORD_BYTES: usize = 17;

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

/// Privacy-safe outcome of loading a persistent shader cache from disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShaderDiskCacheLoadStatus {
    /// File was valid and entries were loaded.
    Loaded,
    /// File did not exist yet (normal first run).
    Missing,
    /// File was corrupt, truncated, or had an invalid magic, zstd stream, or entry payload.
    Corrupt,
    /// File format version did not match [`SHADER_CACHE_FORMAT_VERSION`].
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
    /// Raw file size in bytes (0 when missing or unreadable).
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

/// Result of attempting to atomically save a [`ShaderCache`] to disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShaderDiskCacheSaveOutcome {
    /// `true` if a new file was written and renamed into place; `false` if skipped (clean/empty).
    pub saved: bool,
    /// Number of entries serialized into the saved file.
    pub saved_entries: u64,
    /// Total file size in bytes (header + compressed payload) written.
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

/// Parsed v2 file header.
struct ParsedHeader {
    format_version: u32,
    fingerprint: [u8; 32],
    entry_count: u32,
    compressed_len: u64,
    uncompressed_len: u64,
    payload_blake3: [u8; 32],
}

fn parse_header(bytes: &[u8]) -> Result<ParsedHeader, ShaderDiskCacheLoadStatus> {
    if bytes.len() < SHADER_CACHE_HEADER_LEN {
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
    Ok(ParsedHeader {
        format_version,
        fingerprint,
        entry_count,
        compressed_len,
        uncompressed_len,
        payload_blake3,
    })
}

fn format_header(
    fingerprint: [u8; 32],
    entry_count: u32,
    compressed_len: u64,
    uncompressed_len: u64,
    payload_blake3: &[u8; 32],
) -> [u8; SHADER_CACHE_HEADER_LEN] {
    let mut hdr = [0u8; SHADER_CACHE_HEADER_LEN];
    hdr[0..8].copy_from_slice(&SHADER_CACHE_MAGIC);
    hdr[8..12].copy_from_slice(&SHADER_CACHE_FORMAT_VERSION.to_le_bytes());
    hdr[12..44].copy_from_slice(&fingerprint);
    hdr[44..48].copy_from_slice(&entry_count.to_le_bytes());
    hdr[48..56].copy_from_slice(&compressed_len.to_le_bytes());
    hdr[56..64].copy_from_slice(&uncompressed_len.to_le_bytes());
    hdr[64..96].copy_from_slice(payload_blake3);
    hdr
}

/// Inspect a persistent shader cache file by reading only its 96-byte header.
///
/// Performs zero decompression. Returns `None` if the file is missing, unreadable,
/// shorter than the header, or has an invalid magic.
#[must_use]
pub fn inspect_shader_cache_header(path: &Path) -> Option<ShaderCacheHeaderInfo> {
    let mut file = File::open(path).ok()?;
    let meta = file.metadata().ok()?;
    if meta.is_dir() || meta.len() < SHADER_CACHE_HEADER_LEN as u64 {
        return None;
    }
    let mut buf = [0u8; SHADER_CACHE_HEADER_LEN];
    file.read_exact(&mut buf).ok()?;
    let header = parse_header(&buf).ok()?;
    let matches_current_build = header.format_version == SHADER_CACHE_FORMAT_VERSION
        && header.fingerprint == SHADER_CACHE_TRANSLATOR_FINGERPRINT;
    Some(ShaderCacheHeaderInfo {
        file_bytes: meta.len(),
        entry_count: header.entry_count,
        matches_current_build,
    })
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

/// Load a persistent [`ShaderCache`] from `path`, falling back cleanly to an empty cache
/// on any missing, corrupt, truncated, version-mismatched, fingerprint-mismatched,
/// checksum-mismatched, or oversize file.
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
    decode_shader_cache_bytes_with_caps(
        &bytes,
        expected_fingerprint,
        max_bytes,
        max_uncompressed_bytes,
    )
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

pub(crate) fn decode_shader_cache_bytes_with_caps(
    bytes: &[u8],
    expected_fingerprint: [u8; 32],
    max_bytes: usize,
    max_uncompressed_bytes: usize,
) -> (ShaderCache, ShaderDiskCacheLoadOutcome) {
    let file_bytes = bytes.len() as u64;
    if bytes.len() > max_bytes {
        return status_outcome(ShaderDiskCacheLoadStatus::Oversize, file_bytes);
    }
    let header = match parse_header(bytes) {
        Ok(h) => h,
        Err(status) => {
            // Recognize short legacy headers (e.g., 88-byte v1 files with 0 entries) as VersionMismatch.
            let effective_status = if status == ShaderDiskCacheLoadStatus::Corrupt
                && bytes.len() >= 12
                && bytes[0..8] == SHADER_CACHE_MAGIC
                && u32::from_le_bytes(bytes[8..12].try_into().unwrap())
                    != SHADER_CACHE_FORMAT_VERSION
            {
                ShaderDiskCacheLoadStatus::VersionMismatch
            } else {
                status
            };
            return status_outcome(effective_status, file_bytes);
        }
    };
    if header.format_version != SHADER_CACHE_FORMAT_VERSION {
        return status_outcome(ShaderDiskCacheLoadStatus::VersionMismatch, file_bytes);
    }
    if header.fingerprint != expected_fingerprint {
        return status_outcome(ShaderDiskCacheLoadStatus::FingerprintMismatch, file_bytes);
    }
    let compressed_len = match usize::try_from(header.compressed_len) {
        Ok(n) => n,
        Err(_) => return corrupt_outcome(file_bytes),
    };
    let Some(expected_total) = SHADER_CACHE_HEADER_LEN.checked_add(compressed_len) else {
        return corrupt_outcome(file_bytes);
    };
    if bytes.len() != expected_total {
        return corrupt_outcome(file_bytes);
    }
    if header.uncompressed_len > max_uncompressed_bytes as u64 {
        return status_outcome(ShaderDiskCacheLoadStatus::Oversize, file_bytes);
    }
    let Ok(expected_uncompressed) = usize::try_from(header.uncompressed_len) else {
        return status_outcome(ShaderDiskCacheLoadStatus::Oversize, file_bytes);
    };

    // Verify BLAKE3 over the compressed payload BEFORE touching zstd.
    let compressed = &bytes[SHADER_CACHE_HEADER_LEN..expected_total];
    let actual_hash = *blake3::hash(compressed).as_bytes();
    if actual_hash != header.payload_blake3 {
        return status_outcome(ShaderDiskCacheLoadStatus::ChecksumMismatch, file_bytes);
    }

    let payload = match decompress_bounded(
        compressed,
        header.uncompressed_len,
        expected_uncompressed,
        max_uncompressed_bytes,
    ) {
        Ok(buf) => buf,
        Err(status) => return status_outcome(status, file_bytes),
    };

    let mut cur = PayloadCursor {
        bytes: &payload,
        pos: 0,
    };
    const INITIAL_MAP_RESERVE_CAP: usize = 4096;
    let initial_map_cap = (header.entry_count as usize)
        .min(payload.len() / 34)
        .min(INITIAL_MAP_RESERVE_CAP);
    let mut map: HashMap<ShaderCacheKey, CachedShaderEntry> = HashMap::new();
    if initial_map_cap > 0 && map.try_reserve(initial_map_cap).is_err() {
        return corrupt_outcome(file_bytes);
    }
    let mut loaded_compiled = 0u64;
    let mut loaded_exceeded_budget = 0u64;
    let mut loaded_failed = 0u64;

    for _ in 0..header.entry_count {
        let Ok(digest_slice) = cur.read_bytes(32) else {
            return corrupt_outcome(file_bytes);
        };
        let mut digest = [0u8; 32];
        digest.copy_from_slice(digest_slice);
        let Ok(stage) = cur.read_u8() else {
            return corrupt_outcome(file_bytes);
        };
        let Ok(tag) = cur.read_u8() else {
            return corrupt_outcome(file_bytes);
        };
        let entry = match tag {
            TAG_COMPILED => {
                let Ok(has_subgroup) = cur.read_u8() else {
                    return corrupt_outcome(file_bytes);
                };
                if has_subgroup > 1 {
                    return corrupt_outcome(file_bytes);
                }
                let Ok(subgroup_raw) = cur.read_u32() else {
                    return corrupt_outcome(file_bytes);
                };
                let required_subgroup_size = (has_subgroup == 1).then_some(subgroup_raw);
                let Ok(inline_count) = cur.read_u32() else {
                    return corrupt_outcome(file_bytes);
                };
                let inline_count = inline_count as usize;
                if inline_count > MAX_INLINE_STATIC_SAMPLERS {
                    return corrupt_outcome(file_bytes);
                }
                let mut inline_static_samplers = Vec::new();
                if inline_static_samplers
                    .try_reserve_exact(inline_count)
                    .is_err()
                {
                    return corrupt_outcome(file_bytes);
                }
                for _ in 0..inline_count {
                    let Ok(rec) = cur.read_bytes(INLINE_SAMPLER_RECORD_BYTES) else {
                        return corrupt_outcome(file_bytes);
                    };
                    let is_compare = rec[16];
                    if is_compare > 1 {
                        return corrupt_outcome(file_bytes);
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
                let Ok(word_count) = cur.read_u32() else {
                    return corrupt_outcome(file_bytes);
                };
                let word_count = word_count as usize;
                let Some(byte_len) = word_count.checked_mul(4) else {
                    return corrupt_outcome(file_bytes);
                };
                let Ok(word_bytes) = cur.read_bytes(byte_len) else {
                    return corrupt_outcome(file_bytes);
                };
                let mut words = Vec::new();
                if words.try_reserve_exact(word_count).is_err() {
                    return corrupt_outcome(file_bytes);
                }
                for chunk in word_bytes.chunks_exact(4) {
                    words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                loaded_compiled = loaded_compiled.saturating_add(1);
                CachedShaderEntry::Compiled {
                    words: Arc::new(words),
                    required_subgroup_size,
                    inline_static_samplers: Arc::new(inline_static_samplers),
                    param_widths: CachedShaderEntry::new_param_widths_slot(None),
                }
            }
            TAG_EXCEEDED_BUDGET => {
                let Ok(word_count_u64) = cur.read_u64() else {
                    return corrupt_outcome(file_bytes);
                };
                let Ok(word_count) = usize::try_from(word_count_u64) else {
                    return corrupt_outcome(file_bytes);
                };
                loaded_exceeded_budget = loaded_exceeded_budget.saturating_add(1);
                CachedShaderEntry::ExceededBudget { word_count }
            }
            TAG_FAILED => {
                let Ok(kind_raw) = cur.read_u8() else {
                    return corrupt_outcome(file_bytes);
                };
                let Some(kind) = CachedShaderErrorKind::from_u8(kind_raw) else {
                    return corrupt_outcome(file_bytes);
                };
                let Ok(msg_len) = cur.read_u32() else {
                    return corrupt_outcome(file_bytes);
                };
                let msg_len = msg_len as usize;
                if msg_len > MAX_CACHED_ERROR_MSG_BYTES {
                    return corrupt_outcome(file_bytes);
                }
                let Ok(msg_bytes) = cur.read_bytes(msg_len) else {
                    return corrupt_outcome(file_bytes);
                };
                let Ok(message) = std::str::from_utf8(msg_bytes) else {
                    return corrupt_outcome(file_bytes);
                };
                loaded_failed = loaded_failed.saturating_add(1);
                CachedShaderEntry::from_disk_failure(kind, message.to_owned())
            }
            _ => return corrupt_outcome(file_bytes),
        };
        if map.try_reserve(1).is_err() {
            return corrupt_outcome(file_bytes);
        }
        map.insert((digest, stage), entry);
    }

    if cur.pos != cur.bytes.len() {
        return corrupt_outcome(file_bytes);
    }

    let cache = ShaderCache::from_loaded_entries(
        map,
        loaded_compiled,
        loaded_exceeded_budget,
        loaded_failed,
    );
    (
        cache,
        ShaderDiskCacheLoadOutcome {
            status: ShaderDiskCacheLoadStatus::Loaded,
            loaded_compiled,
            loaded_exceeded_budget,
            loaded_failed,
            file_bytes,
        },
    )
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

fn corrupt_outcome(file_bytes: u64) -> (ShaderCache, ShaderDiskCacheLoadOutcome) {
    status_outcome(ShaderDiskCacheLoadStatus::Corrupt, file_bytes)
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

/// Priority tier for deterministic v2 serialization:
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
) {
    out.clear();
    out.extend_from_slice(digest);
    out.push(*stage);
    match entry {
        CachedShaderEntry::Compiled {
            words,
            required_subgroup_size,
            inline_static_samplers,
            ..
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
            let word_count = u32::try_from(words.len()).unwrap_or(u32::MAX);
            out.extend_from_slice(&word_count.to_le_bytes());
            for w in words.iter() {
                out.extend_from_slice(&w.to_le_bytes());
            }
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
) -> std::io::Result<Option<(Vec<u8>, u64)>> {
    let mut encoder = zstd::stream::write::Encoder::new(
        BoundedVecWriter::new(max_compressed_bytes),
        ZSTD_COMPRESSION_LEVEL,
    )?;
    let mut entry_buf = Vec::new();
    let mut uncompressed_len = 0u64;
    for (key, entry) in entries {
        write_encoded_entry(&mut entry_buf, key, entry);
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

fn encode_shader_cache_parts(
    entries: &[(ShaderCacheKey, CachedShaderEntry)],
    fingerprint: [u8; 32],
    max_bytes: usize,
    max_uncompressed_bytes: usize,
) -> std::io::Result<(
    [u8; SHADER_CACHE_HEADER_LEN],
    Vec<u8>,
    ShaderDiskCacheSaveOutcome,
)> {
    let max_compressed_payload = max_bytes.saturating_sub(SHADER_CACHE_HEADER_LEN);

    let mut ordered: Vec<&(ShaderCacheKey, CachedShaderEntry)> = entries.iter().collect();
    ordered.sort_unstable_by_key(|(k, entry)| (entry_priority_tier(entry), *k));

    let mut encodable: Vec<&(ShaderCacheKey, CachedShaderEntry)> =
        Vec::with_capacity(ordered.len());
    let mut uncomp_so_far = 0usize;
    let mut truncated_at_cap = false;
    for item in ordered {
        let Some(entry_len) = encoded_entry_len(&item.1) else {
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

    let (saved_count, compressed, uncompressed_len) = match compress_entries_bounded(
        &encodable,
        max_compressed_payload,
    )? {
        Some((full_compressed, full_uncompressed_len)) => {
            (encodable.len(), full_compressed, full_uncompressed_len)
        }
        None => {
            truncated_at_cap = true;
            // Tight compressed cap: binary-search a priority-ordered prefix that fits within
            // the cap (libzstd output size is not strictly monotonic in prefix length, so keep
            // the best fit seen).
            let Some((empty_compressed, empty_uncompressed_len)) =
                compress_entries_bounded(&[], max_compressed_payload)?
            else {
                return Err(std::io::Error::new(
                    ErrorKind::InvalidInput,
                    "shader cache max_bytes cap is too small for v2 header and empty zstd frame",
                ));
            };
            let mut best = (0usize, empty_compressed, empty_uncompressed_len);
            let mut lo = 1usize;
            let mut hi = encodable.len().saturating_sub(1);
            while lo <= hi {
                let mid = lo + (hi - lo) / 2;
                match compress_entries_bounded(&encodable[..mid], max_compressed_payload)? {
                    Some((cand_compressed, cand_uncompressed_len)) => {
                        best = (mid, cand_compressed, cand_uncompressed_len);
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

    let payload_blake3 = *blake3::hash(&compressed).as_bytes();
    let header = format_header(
        fingerprint,
        saved_count as u32,
        compressed.len() as u64,
        uncompressed_len,
        &payload_blake3,
    );
    let saved_bytes = (SHADER_CACHE_HEADER_LEN + compressed.len()) as u64;
    Ok((
        header,
        compressed,
        ShaderDiskCacheSaveOutcome {
            saved: true,
            saved_entries: saved_count as u64,
            saved_bytes,
            truncated_at_cap,
        },
    ))
}

/// Encode `entries` into the v2 persistent binary format, ordering Tier-0 negative entries before
/// Tier-1 compiled entries and stopping cleanly if exceeding `max_bytes`.
#[cfg(test)]
pub(crate) fn encode_shader_cache_entries(
    entries: &[(ShaderCacheKey, CachedShaderEntry)],
    fingerprint: [u8; 32],
    max_bytes: usize,
) -> std::io::Result<(Vec<u8>, ShaderDiskCacheSaveOutcome)> {
    let (header, compressed, outcome) = encode_shader_cache_parts(
        entries,
        fingerprint,
        max_bytes,
        MAX_SHADER_CACHE_UNCOMPRESSED_BYTES,
    )?;
    let mut out = Vec::with_capacity(SHADER_CACHE_HEADER_LEN + compressed.len());
    out.extend_from_slice(&header);
    out.extend_from_slice(&compressed);
    Ok((out, outcome))
}

fn encoded_entry_len(entry: &CachedShaderEntry) -> Option<usize> {
    // digest (32) + stage (1) + tag (1)
    let base = 34usize;
    match entry {
        CachedShaderEntry::Compiled {
            words,
            inline_static_samplers,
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
            let word_bytes = words.len().checked_mul(4)?;
            base.checked_add(1 + 4 + 4 + 4)?
                .checked_add(inline_bytes)?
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

/// Save `cache` atomically to `path` if dirty.
///
/// Writes to `<path>.tmp.<pid>.<seq>`, syncs to disk, verifies file length, and renames atomically
/// over `path`. Returns `saved = false` without touching the filesystem when no new entries were
/// added since load.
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
    )
}

pub(crate) fn save_shader_cache_to_path_with_caps_and_fp(
    cache: &ShaderCache,
    path: &Path,
    max_bytes: usize,
    max_uncompressed_bytes: usize,
    fingerprint: [u8; 32],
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
        cache.mark_saved(generation);
        return Ok(ShaderDiskCacheSaveOutcome {
            saved: false,
            saved_entries: 0,
            saved_bytes: 0,
            truncated_at_cap: false,
        });
    }

    let (header, compressed, outcome) =
        encode_shader_cache_parts(&snapshot, fingerprint, max_bytes, max_uncompressed_bytes)?;
    write_header_and_payload_atomic(path, &header, &compressed)?;
    cache.mark_saved(generation);
    Ok(outcome)
}

fn write_header_and_payload_atomic(
    path: &Path,
    header: &[u8; SHADER_CACHE_HEADER_LEN],
    payload: &[u8],
) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && !parent.exists()
    {
        fs::create_dir_all(parent)?;
    }
    let (mut tmp_file, tmp_path) = open_temp_sibling(path)?;
    if let Err(err) = tmp_file
        .write_all(header)
        .and_then(|()| tmp_file.write_all(payload))
    {
        drop(tmp_file);
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    if let Err(err) = tmp_file.sync_all() {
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
    let expected_len = (header.len() + payload.len()) as u64;
    if actual_len != expected_len {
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
            // Repeating structured opcode-like words representative of real SPIR-V modules.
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

    fn make_v2_file_bytes(
        fingerprint: [u8; 32],
        entry_count: u32,
        compressed: &[u8],
        uncompressed_len: u64,
    ) -> Vec<u8> {
        let hash = *blake3::hash(compressed).as_bytes();
        let header = format_header(
            fingerprint,
            entry_count,
            compressed.len() as u64,
            uncompressed_len,
            &hash,
        );
        let mut out = Vec::with_capacity(SHADER_CACHE_HEADER_LEN + compressed.len());
        out.extend_from_slice(&header);
        out.extend_from_slice(compressed);
        out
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

        // Compiled entries with realistic repetitive SPIR-V words compress strongly.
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

        // Budget-exceeded entry.
        let over = cache
            .get_or_compile_with_root_info_and_budget(&big_blob, ShaderStage::Vertex, None, 1024)
            .expect("over budget");
        assert!(!over.cache_hit);
        assert!(over.words.is_empty());
        assert_eq!(over.exceeded_budget_words, Some(1025));

        // Deterministic failure entry.
        let err = cache.get_or_compile_with_root_info(&bad_blob, ShaderStage::Fragment, None);
        assert!(matches!(err, Err(ShaderBridgeError::Unsupported(_))));

        assert!(cache.is_dirty());
        let saved = cache.save_to_path(&path).expect("save cache");
        assert!(saved.saved);
        assert_eq!(saved.saved_entries, 11);
        assert!(saved.saved_bytes > SHADER_CACHE_HEADER_LEN as u64);
        assert!(!saved.truncated_at_cap);
        assert!(!cache.is_dirty());

        // Verify v3 header fields and >3x compression ratio against uncompressed payload.
        let raw = fs::read(&path).expect("read saved file");
        let parsed = parse_header(&raw).expect("parse v3 header");
        assert_eq!(parsed.format_version, 3);
        assert_eq!(parsed.entry_count, 11);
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

        // Saving again when clean must be a no-op.
        let saved_clean = cache.save_to_path(&path).expect("clean save");
        assert!(!saved_clean.saved);
        assert_eq!(saved_clean.saved_bytes, 0);

        // Header-only inspection matches current build and entry count.
        let info = inspect_shader_cache_header(&path).expect("header info");
        assert_eq!(info.entry_count, 11);
        assert_eq!(info.file_bytes, saved.saved_bytes);
        assert!(info.matches_current_build);

        // Reload into a brand-new ShaderCache instance.
        let (reloaded, outcome) = ShaderCache::load_from_path(&path);
        assert_eq!(outcome.status, ShaderDiskCacheLoadStatus::Loaded);
        assert_eq!(outcome.loaded_compiled, 9);
        assert_eq!(outcome.loaded_exceeded_budget, 1);
        assert_eq!(outcome.loaded_failed, 1);
        assert!(!reloaded.is_dirty());
        assert_eq!(reloaded.len(), 11);

        // Compiled hit.
        let ok_hit = reloaded
            .get_or_compile_with_root_info_and_budget(&ok_blob, ShaderStage::Compute, None, 1024)
            .expect("reloaded compiled hit");
        assert!(ok_hit.cache_hit);
        assert_eq!(ok_hit.words, compiled.words);
        assert_eq!(ok_hit.exceeded_budget_words, None);

        // Budget-exceeded hit while budget stays tight.
        let big_hit = reloaded
            .get_or_compile_with_root_info_and_budget(&big_blob, ShaderStage::Vertex, None, 1024)
            .expect("reloaded budget hit");
        assert!(big_hit.cache_hit);
        assert!(big_hit.words.is_empty());
        assert_eq!(big_hit.exceeded_budget_words, Some(1025));

        // Failed hit returns exact variant without recompiling.
        let bad_hit =
            reloaded.get_or_compile_with_root_info(&bad_blob, ShaderStage::Fragment, None);
        assert!(matches!(bad_hit, Err(ShaderBridgeError::Unsupported(_))));
        assert_eq!(reloaded.negative_hits(), 1);
        assert_eq!(reloaded.budget_hits(), 1);
        assert_eq!(reloaded.hits(), 3);
        assert_eq!(reloaded.misses(), 0);

        // Raising max_words bypasses cached ExceededBudget entry and compiles.
        let big_raised = reloaded
            .get_or_compile_with_root_info_and_budget(&big_blob, ShaderStage::Vertex, None, 1025)
            .expect("raised budget recompiles");
        assert!(!big_raised.cache_hit);
        assert_eq!(big_raised.exceeded_budget_words, None);
        assert_eq!(big_raised.words.len(), 1025);
        assert!(reloaded.is_dirty());
        assert_eq!(reloaded.misses(), 1);

        // Setting max_words = 0 also bypasses a fresh ExceededBudget entry.
        let another_big = spirv_bytes(1030);
        let over2 = reloaded
            .get_or_compile_with_root_info_and_budget(
                &another_big,
                ShaderStage::Compute,
                None,
                1024,
            )
            .expect("over budget 2");
        assert_eq!(over2.exceeded_budget_words, Some(1030));
        let unlimited = reloaded
            .get_or_compile_with_root_info_and_budget(&another_big, ShaderStage::Compute, None, 0)
            .expect("unlimited budget recompiles");
        assert!(!unlimited.cache_hit);
        assert_eq!(unlimited.words.len(), 1030);

        // Atomic save leaves no temp files behind.
        let entries: Vec<_> = fs::read_dir(path.parent().unwrap())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["shaders.spvcache"]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn priority_truncation_preserves_negative_and_budget_entries_before_compiled() {
        let dir = unique_temp_dir("priority-cap");
        let path = dir.join("priority.spvcache");
        let cache = ShaderCache::new();

        // Add several large incompressible Compiled entries.
        let mut compiled_blobs = Vec::new();
        for seed in 0..6u32 {
            let blob = pseudo_random_spirv_bytes(256, seed);
            cache
                .get_or_compile_with_root_info_and_budget(&blob, ShaderStage::Compute, None, 256)
                .expect("compile pseudo-random spirv");
            compiled_blobs.push(blob);
        }

        // Add several ExceededBudget entries.
        let mut budget_blobs = Vec::new();
        for i in 0..4usize {
            let blob = spirv_bytes(300 + i);
            let res = cache
                .get_or_compile_with_root_info_and_budget(&blob, ShaderStage::Vertex, None, 256)
                .expect("over budget");
            assert_eq!(res.exceeded_budget_words, Some(300 + i));
            budget_blobs.push(blob);
        }

        // Add several Failed entries.
        let mut failed_blobs = Vec::new();
        for i in 0..3u8 {
            let blob = [0xDE, 0xAD, 0xBE, i];
            let err = cache.get_or_compile_with_root_info(&blob, ShaderStage::Fragment, None);
            assert!(matches!(err, Err(ShaderBridgeError::Unsupported(_))));
            failed_blobs.push(blob);
        }

        // Choose a tight cap that fits all 7 Tier-0 entries plus ~1-2 Compiled entries,
        // forcing truncation before the remaining Compiled entries.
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

        // Verify every ExceededBudget and Failed entry survived truncation.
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
        assert_eq!(reloaded.budget_hits(), 4);
        assert_eq!(reloaded.negative_hits(), 3);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn fail_closed_legacy_v1_corrupt_zstd_trailing_and_decompression_bomb() {
        let dir = unique_temp_dir("fail-closed");
        let path = dir.join("cache.spvcache");

        // Missing file -> Missing status, empty cache.
        let (missing_cache, missing_outcome) = ShaderCache::load_from_path(&path);
        assert_eq!(missing_outcome.status, ShaderDiskCacheLoadStatus::Missing);
        assert!(missing_cache.is_empty());

        // Legacy v1 header (both exact 88 bytes and >= 96 bytes with version = 1) -> VersionMismatch.
        let mut legacy_v1_short = vec![0u8; 88];
        legacy_v1_short[0..8].copy_from_slice(&SHADER_CACHE_MAGIC);
        legacy_v1_short[8..12].copy_from_slice(&1u32.to_le_bytes());
        legacy_v1_short[12..44].copy_from_slice(&SHADER_CACHE_TRANSLATOR_FINGERPRINT);
        fs::write(&path, &legacy_v1_short).unwrap();
        let (c, o) = ShaderCache::load_from_path(&path);
        assert_eq!(o.status, ShaderDiskCacheLoadStatus::VersionMismatch);
        assert!(c.is_empty());
        assert!(inspect_shader_cache_header(&path).is_none());

        let mut legacy_v1_long = vec![0u8; 128];
        legacy_v1_long[0..8].copy_from_slice(&SHADER_CACHE_MAGIC);
        legacy_v1_long[8..12].copy_from_slice(&1u32.to_le_bytes());
        legacy_v1_long[12..44].copy_from_slice(&SHADER_CACHE_TRANSLATOR_FINGERPRINT);
        fs::write(&path, &legacy_v1_long).unwrap();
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
        assert!(
            !inspect_shader_cache_header(&path)
                .unwrap()
                .matches_current_build
        );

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

        // Truncated file (both header-truncated and payload-truncated).
        fs::write(&path, &valid[..10]).unwrap();
        let (c, o) = ShaderCache::load_from_path(&path);
        assert_eq!(o.status, ShaderDiskCacheLoadStatus::Corrupt);
        assert!(c.is_empty());

        fs::write(&path, &valid[..valid.len() - 1]).unwrap();
        let (c, o) = ShaderCache::load_from_path(&path);
        assert_eq!(o.status, ShaderDiskCacheLoadStatus::Corrupt);
        assert!(c.is_empty());

        // Trailing garbage byte past compressed_len.
        let mut trailing = valid.clone();
        trailing.push(0xAA);
        fs::write(&path, &trailing).unwrap();
        let (c, o) = ShaderCache::load_from_path(&path);
        assert_eq!(o.status, ShaderDiskCacheLoadStatus::Corrupt);
        assert!(c.is_empty());

        // Flipped compressed payload bit -> BLAKE3 ChecksumMismatch (rejected before zstd).
        let mut flipped = valid.clone();
        let last = flipped.len() - 1;
        flipped[last] ^= 0x80;
        fs::write(&path, &flipped).unwrap();
        let (c, o) = ShaderCache::load_from_path(&path);
        assert_eq!(o.status, ShaderDiskCacheLoadStatus::ChecksumMismatch);
        assert!(c.is_empty());

        // Valid BLAKE3 checksum wrapping corrupt zstd bytes -> Corrupt.
        let corrupt_zstd = b"not-a-valid-zstd-frame";
        let corrupt_zstd_file =
            make_v2_file_bytes(SHADER_CACHE_TRANSLATOR_FINGERPRINT, 0, corrupt_zstd, 0);
        fs::write(&path, &corrupt_zstd_file).unwrap();
        let (c, o) = ShaderCache::load_from_path(&path);
        assert_eq!(o.status, ShaderDiskCacheLoadStatus::Corrupt);
        assert!(c.is_empty());

        // Valid zstd frame followed by trailing garbage byte with valid checksum -> Corrupt.
        let mut trailing_inside_zstd = valid[SHADER_CACHE_HEADER_LEN..].to_vec();
        trailing_inside_zstd.push(0x55);
        let orig_hdr = parse_header(&valid).unwrap();
        let trailing_zstd_file = make_v2_file_bytes(
            SHADER_CACHE_TRANSLATOR_FINGERPRINT,
            orig_hdr.entry_count,
            &trailing_inside_zstd,
            orig_hdr.uncompressed_len,
        );
        fs::write(&path, &trailing_zstd_file).unwrap();
        let (c, o) = ShaderCache::load_from_path(&path);
        assert_eq!(o.status, ShaderDiskCacheLoadStatus::Corrupt);
        assert!(c.is_empty());

        // Concatenated second empty zstd frame with valid checksum -> Corrupt.
        let empty_frame = zstd::bulk::compress(&[], ZSTD_COMPRESSION_LEVEL).unwrap();
        let mut double_frame = valid[SHADER_CACHE_HEADER_LEN..].to_vec();
        double_frame.extend_from_slice(&empty_frame);
        let double_frame_file = make_v2_file_bytes(
            SHADER_CACHE_TRANSLATOR_FINGERPRINT,
            orig_hdr.entry_count,
            &double_frame,
            orig_hdr.uncompressed_len,
        );
        fs::write(&path, &double_frame_file).unwrap();
        let (c, o) = ShaderCache::load_from_path(&path);
        assert_eq!(o.status, ShaderDiskCacheLoadStatus::Corrupt);
        assert!(c.is_empty());

        // Declared uncompressed_len exceeding cap -> Oversize (rejected before zstd).
        let huge_declared = make_v2_file_bytes(
            SHADER_CACHE_TRANSLATOR_FINGERPRINT,
            0,
            &empty_frame,
            (MAX_SHADER_CACHE_UNCOMPRESSED_BYTES as u64).saturating_add(1),
        );
        fs::write(&path, &huge_declared).unwrap();
        let (c, o) = ShaderCache::load_from_path(&path);
        assert_eq!(o.status, ShaderDiskCacheLoadStatus::Oversize);
        assert!(c.is_empty());

        // Actual decompressed payload larger than declared uncompressed_len (decompression bomb)
        // -> Corrupt without panicking or OOM.
        let bomb_raw = vec![0u8; 256 * 1024];
        let bomb_compressed = zstd::bulk::compress(&bomb_raw, ZSTD_COMPRESSION_LEVEL).unwrap();
        let bomb_underdeclared = make_v2_file_bytes(
            SHADER_CACHE_TRANSLATOR_FINGERPRINT,
            0,
            &bomb_compressed,
            1024,
        );
        fs::write(&path, &bomb_underdeclared).unwrap();
        let (c, o) = ShaderCache::load_from_path(&path);
        assert_eq!(o.status, ShaderDiskCacheLoadStatus::Corrupt);
        assert!(c.is_empty());

        // Decompression bomb exceeding explicit max_uncompressed_bytes cap -> Oversize.
        let bomb_capped = make_v2_file_bytes(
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

        // Valid-checksum zstd zeros payload with forged entry_count = u32::MAX must not trigger
        // an unbounded HashMap::with_capacity allocation and must fail closed to Corrupt + empty.
        let forged_count_file = make_v2_file_bytes(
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

        // Verify encode_shader_cache_entries also enforces format v2 and priority ordering.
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

        // Simulate snapshot captured before a concurrent insert.
        let (gen1, entries1) = cache.snapshot_entries_with_gen();
        assert_eq!(entries1.len(), 1);

        // Concurrent insert bumps dirty_gen past gen1.
        cache
            .get_or_compile_with_root_info(&blob2, ShaderStage::Vertex, None)
            .expect("compile blob2");

        // Marking gen1 saved must NOT clear dirty because blob2 is unsaved.
        cache.mark_saved(gen1);
        assert!(cache.is_dirty());

        // Subsequent save persists both entries and clears dirty.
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
    fn constants_match_v3_limits() {
        assert_eq!(SHADER_CACHE_FORMAT_VERSION, 3);
        assert_eq!(SHADER_CACHE_HEADER_LEN, 96);
        #[cfg(target_pointer_width = "64")]
        {
            assert_eq!(MAX_SHADER_CACHE_BYTES, 2 * 1024 * 1024 * 1024);
            assert_eq!(MAX_SHADER_CACHE_UNCOMPRESSED_BYTES, 8 * 1024 * 1024 * 1024);
        }
    }

    #[test]
    fn v3_roundtrip_preserves_inline_static_samplers_and_rejects_legacy_v2() {
        let dir = unique_temp_dir("v3-inline-samplers");
        let path = dir.join("cache.spvcache");
        let inline_samplers = vec![
            InlineStaticSampler {
                words: [0x0000_0092, 0x00F0_0000, 0x0850_0000, 0x4000_0000],
                is_compare: false,
            },
            InlineStaticSampler {
                words: [0x0000_3092, 0x0000_0000, 0x0010_0000, 0x8000_0000],
                is_compare: true,
            },
        ];
        let key: ShaderCacheKey = ([0x42; 32], 1);
        let entries = vec![(
            key,
            CachedShaderEntry::Compiled {
                words: Arc::new(vec![0x0723_0203, 0x0001_0600, 0, 1, 0]),
                required_subgroup_size: Some(32),
                inline_static_samplers: Arc::new(inline_samplers.clone()),
                param_widths: CachedShaderEntry::new_param_widths_slot(None),
            },
        )];
        let (hdr, payload, save_outcome) = encode_shader_cache_parts(
            &entries,
            SHADER_CACHE_TRANSLATOR_FINGERPRINT,
            MAX_SHADER_CACHE_BYTES,
            MAX_SHADER_CACHE_UNCOMPRESSED_BYTES,
        )
        .expect("encode v3 cache");
        assert!(save_outcome.saved);
        assert_eq!(save_outcome.saved_entries, 1);
        let mut bytes = Vec::with_capacity(hdr.len() + payload.len());
        bytes.extend_from_slice(&hdr);
        bytes.extend_from_slice(&payload);
        fs::write(&path, &bytes).expect("write v3 cache");

        let (reloaded, outcome) = ShaderCache::load_from_path(&path);
        assert_eq!(outcome.status, ShaderDiskCacheLoadStatus::Loaded);
        assert_eq!(outcome.loaded_compiled, 1);
        let (_, entries) = reloaded.snapshot_entries_with_gen();
        assert_eq!(entries.len(), 1);
        match &entries[0].1 {
            CachedShaderEntry::Compiled {
                required_subgroup_size,
                inline_static_samplers: got,
                ..
            } => {
                assert_eq!(*required_subgroup_size, Some(32));
                assert_eq!(got.as_slice(), inline_samplers.as_slice());
            }
            _ => panic!("expected Compiled entry"),
        }

        // Legacy v2 header version is rejected cleanly with VersionMismatch.
        let mut legacy = fs::read(&path).expect("read saved v3 cache");
        legacy[8..12].copy_from_slice(&2u32.to_le_bytes());
        let legacy_path = dir.join("legacy_v2.spvcache");
        fs::write(&legacy_path, &legacy).unwrap();
        let (_, legacy_outcome) = ShaderCache::load_from_path(&legacy_path);
        assert_eq!(
            legacy_outcome.status,
            ShaderDiskCacheLoadStatus::VersionMismatch
        );

        let _ = fs::remove_dir_all(&dir);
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
