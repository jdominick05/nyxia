//! Versioned, checksummed, atomic disk persistence for [`ShaderCache`].
//!
//! Binary format (little-endian):
//! - Header (88 bytes):
//!   - `magic: [u8; 8]` = `b"NYXSPVC\0"`
//!   - `format_version: u32` = `1`
//!   - `translator_fingerprint: [u8; 32]` (build-time fingerprint over translator sources & lockfile)
//!   - `entry_count: u32`
//!   - `payload_len: u64`
//!   - `payload_blake3: [u8; 32]`
//! - Payload (`payload_len` bytes, covered by `payload_blake3`):
//!   Repeated `entry_count` times:
//!   - `digest: [u8; 32]`
//!   - `stage: u8`
//!   - `tag: u8`:
//!     - `0` (`Compiled`): `has_subgroup: u8`, `subgroup_size: u32`, `word_count: u32`, `words: [u32; word_count]`
//!     - `1` (`ExceededBudget`): `word_count: u64`
//!     - `2` (`Failed`): `error_kind: u8`, `message_len: u32`, `message: [u8; message_len]`

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::shader::{CachedShaderEntry, CachedShaderErrorKind, ShaderCache, ShaderCacheKey};

include!(concat!(env!("OUT_DIR"), "/shader_cache_fingerprint.rs"));

/// Persistent shader cache binary magic (`"NYXSPVC\0"`).
pub const SHADER_CACHE_MAGIC: [u8; 8] = *b"NYXSPVC\0";

/// Current persistent shader cache binary format version.
pub const SHADER_CACHE_FORMAT_VERSION: u32 = 1;

/// Fixed byte length of the little-endian file header.
pub const SHADER_CACHE_HEADER_LEN: usize = 8 + 4 + 32 + 4 + 8 + 32;

/// Maximum serialized persistent shader cache size in bytes (1 GiB).
pub const MAX_SHADER_CACHE_BYTES: usize = 1024 * 1024 * 1024;

/// Maximum cached error message length stored per `Failed` entry.
const MAX_CACHED_ERROR_MSG_BYTES: usize = 4096;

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
    /// File was corrupt, truncated, or had an invalid magic / entry payload.
    Corrupt,
    /// File format version did not match [`SHADER_CACHE_FORMAT_VERSION`].
    VersionMismatch,
    /// Translator fingerprint did not match the current build.
    FingerprintMismatch,
    /// Payload BLAKE3 checksum did not match the header.
    ChecksumMismatch,
    /// File exceeded [`MAX_SHADER_CACHE_BYTES`].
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
    /// Total file size in bytes (header + payload) written.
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

/// Parsed file header.
struct ParsedHeader {
    format_version: u32,
    fingerprint: [u8; 32],
    entry_count: u32,
    payload_len: u64,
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
    let payload_len = u64::from_le_bytes(bytes[48..56].try_into().unwrap());
    let mut payload_blake3 = [0u8; 32];
    payload_blake3.copy_from_slice(&bytes[56..88]);
    Ok(ParsedHeader {
        format_version,
        fingerprint,
        entry_count,
        payload_len,
        payload_blake3,
    })
}

/// Inspect a persistent shader cache file by reading only its 88-byte header.
///
/// Returns `None` if the file is missing, unreadable, or has an invalid magic/header.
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
    load_shader_cache_from_path_with_cap_and_fp(
        path,
        MAX_SHADER_CACHE_BYTES,
        SHADER_CACHE_TRANSLATOR_FINGERPRINT,
    )
}

pub(crate) fn load_shader_cache_from_path_with_cap_and_fp(
    path: &Path,
    max_bytes: usize,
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
    decode_shader_cache_bytes(&bytes, expected_fingerprint)
}

pub(crate) fn decode_shader_cache_bytes(
    bytes: &[u8],
    expected_fingerprint: [u8; 32],
) -> (ShaderCache, ShaderDiskCacheLoadOutcome) {
    let header = match parse_header(bytes) {
        Ok(h) => h,
        Err(status) => {
            let mut outcome = ShaderDiskCacheLoadOutcome::empty(status);
            outcome.file_bytes = bytes.len() as u64;
            return (ShaderCache::new(), outcome);
        }
    };
    if header.format_version != SHADER_CACHE_FORMAT_VERSION {
        let mut outcome =
            ShaderDiskCacheLoadOutcome::empty(ShaderDiskCacheLoadStatus::VersionMismatch);
        outcome.file_bytes = bytes.len() as u64;
        return (ShaderCache::new(), outcome);
    }
    if header.fingerprint != expected_fingerprint {
        let mut outcome =
            ShaderDiskCacheLoadOutcome::empty(ShaderDiskCacheLoadStatus::FingerprintMismatch);
        outcome.file_bytes = bytes.len() as u64;
        return (ShaderCache::new(), outcome);
    }
    let payload_len = match usize::try_from(header.payload_len) {
        Ok(n) => n,
        Err(_) => {
            let mut outcome = ShaderDiskCacheLoadOutcome::empty(ShaderDiskCacheLoadStatus::Corrupt);
            outcome.file_bytes = bytes.len() as u64;
            return (ShaderCache::new(), outcome);
        }
    };
    let Some(expected_total) = SHADER_CACHE_HEADER_LEN.checked_add(payload_len) else {
        let mut outcome = ShaderDiskCacheLoadOutcome::empty(ShaderDiskCacheLoadStatus::Corrupt);
        outcome.file_bytes = bytes.len() as u64;
        return (ShaderCache::new(), outcome);
    };
    if bytes.len() != expected_total {
        let mut outcome = ShaderDiskCacheLoadOutcome::empty(ShaderDiskCacheLoadStatus::Corrupt);
        outcome.file_bytes = bytes.len() as u64;
        return (ShaderCache::new(), outcome);
    }
    let payload = &bytes[SHADER_CACHE_HEADER_LEN..expected_total];
    let actual_hash = *blake3::hash(payload).as_bytes();
    if actual_hash != header.payload_blake3 {
        let mut outcome =
            ShaderDiskCacheLoadOutcome::empty(ShaderDiskCacheLoadStatus::ChecksumMismatch);
        outcome.file_bytes = bytes.len() as u64;
        return (ShaderCache::new(), outcome);
    }

    let mut cur = PayloadCursor {
        bytes: payload,
        pos: 0,
    };
    let cap = (header.entry_count as usize).min(payload.len() / 34);
    let mut map: HashMap<ShaderCacheKey, CachedShaderEntry> = HashMap::with_capacity(cap);
    let mut loaded_compiled = 0u64;
    let mut loaded_exceeded_budget = 0u64;
    let mut loaded_failed = 0u64;

    for _ in 0..header.entry_count {
        let Ok(digest_slice) = cur.read_bytes(32) else {
            return corrupt_outcome(bytes.len() as u64);
        };
        let mut digest = [0u8; 32];
        digest.copy_from_slice(digest_slice);
        let Ok(stage) = cur.read_u8() else {
            return corrupt_outcome(bytes.len() as u64);
        };
        let Ok(tag) = cur.read_u8() else {
            return corrupt_outcome(bytes.len() as u64);
        };
        let entry = match tag {
            TAG_COMPILED => {
                let Ok(has_subgroup) = cur.read_u8() else {
                    return corrupt_outcome(bytes.len() as u64);
                };
                if has_subgroup > 1 {
                    return corrupt_outcome(bytes.len() as u64);
                }
                let Ok(subgroup_raw) = cur.read_u32() else {
                    return corrupt_outcome(bytes.len() as u64);
                };
                let required_subgroup_size = (has_subgroup == 1).then_some(subgroup_raw);
                let Ok(word_count) = cur.read_u32() else {
                    return corrupt_outcome(bytes.len() as u64);
                };
                let word_count = word_count as usize;
                let Some(byte_len) = word_count.checked_mul(4) else {
                    return corrupt_outcome(bytes.len() as u64);
                };
                let Ok(word_bytes) = cur.read_bytes(byte_len) else {
                    return corrupt_outcome(bytes.len() as u64);
                };
                let mut words = Vec::new();
                if words.try_reserve_exact(word_count).is_err() {
                    return corrupt_outcome(bytes.len() as u64);
                }
                for chunk in word_bytes.chunks_exact(4) {
                    words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
                loaded_compiled = loaded_compiled.saturating_add(1);
                CachedShaderEntry::Compiled {
                    words: Arc::new(words),
                    required_subgroup_size,
                }
            }
            TAG_EXCEEDED_BUDGET => {
                let Ok(word_count_u64) = cur.read_u64() else {
                    return corrupt_outcome(bytes.len() as u64);
                };
                let Ok(word_count) = usize::try_from(word_count_u64) else {
                    return corrupt_outcome(bytes.len() as u64);
                };
                loaded_exceeded_budget = loaded_exceeded_budget.saturating_add(1);
                CachedShaderEntry::ExceededBudget { word_count }
            }
            TAG_FAILED => {
                let Ok(kind_raw) = cur.read_u8() else {
                    return corrupt_outcome(bytes.len() as u64);
                };
                let Some(kind) = CachedShaderErrorKind::from_u8(kind_raw) else {
                    return corrupt_outcome(bytes.len() as u64);
                };
                let Ok(msg_len) = cur.read_u32() else {
                    return corrupt_outcome(bytes.len() as u64);
                };
                let msg_len = msg_len as usize;
                if msg_len > MAX_CACHED_ERROR_MSG_BYTES {
                    return corrupt_outcome(bytes.len() as u64);
                }
                let Ok(msg_bytes) = cur.read_bytes(msg_len) else {
                    return corrupt_outcome(bytes.len() as u64);
                };
                let Ok(message) = std::str::from_utf8(msg_bytes) else {
                    return corrupt_outcome(bytes.len() as u64);
                };
                loaded_failed = loaded_failed.saturating_add(1);
                CachedShaderEntry::from_disk_failure(kind, message.to_owned())
            }
            _ => return corrupt_outcome(bytes.len() as u64),
        };
        map.insert((digest, stage), entry);
    }

    if cur.pos != cur.bytes.len() {
        return corrupt_outcome(bytes.len() as u64);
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
            file_bytes: bytes.len() as u64,
        },
    )
}

fn corrupt_outcome(file_bytes: u64) -> (ShaderCache, ShaderDiskCacheLoadOutcome) {
    let mut outcome = ShaderDiskCacheLoadOutcome::empty(ShaderDiskCacheLoadStatus::Corrupt);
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

/// Encode `entries` into the persistent binary format, stopping cleanly if adding the next entry
/// would exceed `max_bytes`.
pub(crate) fn encode_shader_cache_entries(
    entries: &[(ShaderCacheKey, CachedShaderEntry)],
    fingerprint: [u8; 32],
    max_bytes: usize,
) -> (Vec<u8>, ShaderDiskCacheSaveOutcome) {
    let max_payload = max_bytes.saturating_sub(SHADER_CACHE_HEADER_LEN);
    let mut payload = Vec::new();
    let mut saved_entries: u32 = 0;
    let mut truncated_at_cap = false;

    for ((digest, stage), entry) in entries {
        let entry_len = match encoded_entry_len(entry) {
            Some(n) => n,
            None => {
                truncated_at_cap = true;
                continue;
            }
        };
        if payload.len().saturating_add(entry_len) > max_payload {
            truncated_at_cap = true;
            break;
        }
        if saved_entries == u32::MAX {
            truncated_at_cap = true;
            break;
        }
        payload.extend_from_slice(digest);
        payload.push(*stage);
        match entry {
            CachedShaderEntry::Compiled {
                words,
                required_subgroup_size,
            } => {
                payload.push(TAG_COMPILED);
                match required_subgroup_size {
                    Some(sz) => {
                        payload.push(1);
                        payload.extend_from_slice(&sz.to_le_bytes());
                    }
                    None => {
                        payload.push(0);
                        payload.extend_from_slice(&0u32.to_le_bytes());
                    }
                }
                let word_count = u32::try_from(words.len()).unwrap_or(u32::MAX);
                payload.extend_from_slice(&word_count.to_le_bytes());
                for w in words.iter() {
                    payload.extend_from_slice(&w.to_le_bytes());
                }
            }
            CachedShaderEntry::ExceededBudget { word_count } => {
                payload.push(TAG_EXCEEDED_BUDGET);
                payload.extend_from_slice(&(*word_count as u64).to_le_bytes());
            }
            CachedShaderEntry::Failed { kind, message, .. } => {
                payload.push(TAG_FAILED);
                payload.push(*kind as u8);
                let msg_bytes = truncate_utf8_bytes(message.as_bytes(), MAX_CACHED_ERROR_MSG_BYTES);
                payload.extend_from_slice(&(msg_bytes.len() as u32).to_le_bytes());
                payload.extend_from_slice(msg_bytes);
            }
        }
        saved_entries += 1;
    }

    let payload_blake3 = *blake3::hash(&payload).as_bytes();
    let total_len = SHADER_CACHE_HEADER_LEN + payload.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&SHADER_CACHE_MAGIC);
    out.extend_from_slice(&SHADER_CACHE_FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&fingerprint);
    out.extend_from_slice(&saved_entries.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    out.extend_from_slice(&payload_blake3);
    out.extend_from_slice(&payload);

    let saved_bytes = out.len() as u64;
    (
        out,
        ShaderDiskCacheSaveOutcome {
            saved: true,
            saved_entries: u64::from(saved_entries),
            saved_bytes,
            truncated_at_cap,
        },
    )
}

fn encoded_entry_len(entry: &CachedShaderEntry) -> Option<usize> {
    // digest (32) + stage (1) + tag (1)
    let base = 34usize;
    match entry {
        CachedShaderEntry::Compiled { words, .. } => {
            if u32::try_from(words.len()).is_err() {
                return None;
            }
            let word_bytes = words.len().checked_mul(4)?;
            base.checked_add(1 + 4 + 4)?.checked_add(word_bytes)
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
/// Writes to `<path>.tmp.<pid>` (adding a numeric suffix if a collision exists), syncs to disk,
/// verifies file length, and renames atomically over `path`. Returns `saved = false` without
/// touching the filesystem when no new entries were added since load.
pub fn save_shader_cache_to_path(
    cache: &ShaderCache,
    path: &Path,
) -> std::io::Result<ShaderDiskCacheSaveOutcome> {
    save_shader_cache_to_path_with_cap_and_fp(
        cache,
        path,
        MAX_SHADER_CACHE_BYTES,
        SHADER_CACHE_TRANSLATOR_FINGERPRINT,
    )
}

pub(crate) fn save_shader_cache_to_path_with_cap_and_fp(
    cache: &ShaderCache,
    path: &Path,
    max_bytes: usize,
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
    let (generation, mut snapshot) = cache.snapshot_entries_with_gen();
    snapshot.sort_unstable_by_key(|(k, _)| *k);
    if snapshot.is_empty() {
        cache.mark_saved(generation);
        return Ok(ShaderDiskCacheSaveOutcome {
            saved: false,
            saved_entries: 0,
            saved_bytes: 0,
            truncated_at_cap: false,
        });
    }

    let (bytes, outcome) = encode_shader_cache_entries(&snapshot, fingerprint, max_bytes);
    write_file_atomic(path, &bytes)?;
    cache.mark_saved(generation);
    Ok(outcome)
}

fn write_file_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
        && !parent.exists()
    {
        fs::create_dir_all(parent)?;
    }
    let (mut tmp_file, tmp_path) = open_temp_sibling(path)?;
    if let Err(err) = tmp_file.write_all(bytes) {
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
    if actual_len != bytes.len() as u64 {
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

    #[test]
    fn round_trip_compiled_budget_and_failed_entries() {
        let dir = unique_temp_dir("roundtrip");
        let path = dir.join("nested").join("shaders.spvcache");

        let ok_blob = spirv_bytes(6);
        let big_blob = spirv_bytes(9);
        let bad_blob = [0xDE, 0xAD, 0xBE, 0xEF];

        let cache = ShaderCache::new();
        assert!(!cache.is_dirty());

        // Compiled entry.
        let compiled = cache
            .get_or_compile_with_root_info_and_budget(&ok_blob, ShaderStage::Compute, None, 8)
            .expect("ok compile");
        assert!(!compiled.cache_hit);
        assert_eq!(compiled.words.len(), 6);

        // Budget-exceeded entry.
        let over = cache
            .get_or_compile_with_root_info_and_budget(&big_blob, ShaderStage::Vertex, None, 8)
            .expect("over budget");
        assert!(!over.cache_hit);
        assert!(over.words.is_empty());
        assert_eq!(over.exceeded_budget_words, Some(9));

        // Deterministic failure entry.
        let err = cache.get_or_compile_with_root_info(&bad_blob, ShaderStage::Fragment, None);
        assert!(matches!(err, Err(ShaderBridgeError::Unsupported(_))));

        assert!(cache.is_dirty());
        let saved = cache.save_to_path(&path).expect("save cache");
        assert!(saved.saved);
        assert_eq!(saved.saved_entries, 3);
        assert!(saved.saved_bytes > SHADER_CACHE_HEADER_LEN as u64);
        assert!(!saved.truncated_at_cap);
        assert!(!cache.is_dirty());

        // Saving again when clean must be a no-op.
        let saved_clean = cache.save_to_path(&path).expect("clean save");
        assert!(!saved_clean.saved);
        assert_eq!(saved_clean.saved_bytes, 0);

        // Header-only inspection matches current build and entry count.
        let info = inspect_shader_cache_header(&path).expect("header info");
        assert_eq!(info.entry_count, 3);
        assert_eq!(info.file_bytes, saved.saved_bytes);
        assert!(info.matches_current_build);

        // Reload into a brand-new ShaderCache instance.
        let (reloaded, outcome) = ShaderCache::load_from_path(&path);
        assert_eq!(outcome.status, ShaderDiskCacheLoadStatus::Loaded);
        assert_eq!(outcome.loaded_compiled, 1);
        assert_eq!(outcome.loaded_exceeded_budget, 1);
        assert_eq!(outcome.loaded_failed, 1);
        assert!(!reloaded.is_dirty());
        assert_eq!(reloaded.len(), 3);

        // Compiled hit.
        let ok_hit = reloaded
            .get_or_compile_with_root_info_and_budget(&ok_blob, ShaderStage::Compute, None, 8)
            .expect("reloaded compiled hit");
        assert!(ok_hit.cache_hit);
        assert_eq!(ok_hit.words, compiled.words);
        assert_eq!(ok_hit.exceeded_budget_words, None);

        // Budget-exceeded hit while budget stays tight.
        let big_hit = reloaded
            .get_or_compile_with_root_info_and_budget(&big_blob, ShaderStage::Vertex, None, 8)
            .expect("reloaded budget hit");
        assert!(big_hit.cache_hit);
        assert!(big_hit.words.is_empty());
        assert_eq!(big_hit.exceeded_budget_words, Some(9));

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
            .get_or_compile_with_root_info_and_budget(&big_blob, ShaderStage::Vertex, None, 9)
            .expect("raised budget recompiles");
        assert!(!big_raised.cache_hit);
        assert_eq!(big_raised.exceeded_budget_words, None);
        assert_eq!(big_raised.words.len(), 9);
        assert!(reloaded.is_dirty());
        assert_eq!(reloaded.misses(), 1);

        // Setting max_words = 0 also bypasses a fresh ExceededBudget entry.
        let another_big = spirv_bytes(10);
        let over2 = reloaded
            .get_or_compile_with_root_info_and_budget(&another_big, ShaderStage::Compute, None, 8)
            .expect("over budget 2");
        assert_eq!(over2.exceeded_budget_words, Some(10));
        let unlimited = reloaded
            .get_or_compile_with_root_info_and_budget(&another_big, ShaderStage::Compute, None, 0)
            .expect("unlimited budget recompiles");
        assert!(!unlimited.cache_hit);
        assert_eq!(unlimited.words.len(), 10);

        // Atomic save leaves no temp files behind.
        let entries: Vec<_> = fs::read_dir(path.parent().unwrap())
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["shaders.spvcache"]);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupt_version_fingerprint_truncated_and_checksum_mismatch_fallback_empty() {
        let dir = unique_temp_dir("corrupt");
        let path = dir.join("cache.spvcache");

        // Missing file -> Missing status, empty cache.
        let (missing_cache, missing_outcome) = ShaderCache::load_from_path(&path);
        assert_eq!(missing_outcome.status, ShaderDiskCacheLoadStatus::Missing);
        assert!(missing_cache.is_empty());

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

        // Trailing garbage byte.
        let mut trailing = valid.clone();
        trailing.push(0xAA);
        fs::write(&path, &trailing).unwrap();
        let (c, o) = ShaderCache::load_from_path(&path);
        assert_eq!(o.status, ShaderDiskCacheLoadStatus::Corrupt);
        assert!(c.is_empty());

        // Flipped payload bit -> BLAKE3 mismatch.
        let mut flipped = valid.clone();
        let last = flipped.len() - 1;
        flipped[last] ^= 0x80;
        fs::write(&path, &flipped).unwrap();
        let (c, o) = ShaderCache::load_from_path(&path);
        assert_eq!(o.status, ShaderDiskCacheLoadStatus::ChecksumMismatch);
        assert!(c.is_empty());

        // Oversize file cap.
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
        for i in 0..8usize {
            let blob = spirv_bytes(8 + i);
            cache
                .get_or_compile_with_root_info(&blob, ShaderStage::Compute, None)
                .expect("compile");
        }
        let outcome = save_shader_cache_to_path_with_cap_and_fp(
            &cache,
            &path,
            260,
            SHADER_CACHE_TRANSLATOR_FINGERPRINT,
        )
        .expect("bounded save");
        assert!(outcome.saved);
        assert!(outcome.truncated_at_cap);
        assert!(outcome.saved_bytes <= 260);
        assert!(outcome.saved_entries < 8);
        assert!(outcome.saved_entries > 0);

        let (reloaded, load_outcome) = ShaderCache::load_from_path(&path);
        assert_eq!(load_outcome.status, ShaderDiskCacheLoadStatus::Loaded);
        assert_eq!(reloaded.len() as u64, outcome.saved_entries);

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
