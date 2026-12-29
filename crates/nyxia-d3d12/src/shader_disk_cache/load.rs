use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{ErrorKind, Read};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::shader::{
    CachedGfx10Error, CachedShaderEntry, CachedShaderErrorKind, InlineStaticSampler,
    ParamWidthsSpec, ShaderCache, ShaderCacheKey, TRANSLATOR_BUCKET_COUNT, TranslatorBucket,
    WalFileState,
};
use crate::shader_word_store::SpirvWordStore;

use super::SHADER_CACHE_BUCKET_FINGERPRINTS;
use super::format::{
    BUCKET_FLAG_BVH, BUCKET_INDEX_MASK, ChunkDirEntry, DECOMPRESS_SCRATCH_BYTES,
    INLINE_SAMPLER_RECORD_BYTES, MAX_CACHED_ERROR_MSG_BYTES, MAX_FAILURE_LABEL_BYTES,
    MAX_GFX10_OFFSET_HEX_DIGITS, MAX_INLINE_STATIC_SAMPLERS, MAX_INTERNED_FAILURE_LABELS,
    MAX_SHADER_CACHE_BYTES, MAX_SHADER_CACHE_UNCOMPRESSED_BYTES, REFUSAL_IDENTITY_BYTES,
    SHADER_CACHE_FORMAT_VERSION, SHADER_CACHE_HEADER_LEN, SHADER_CACHE_MAGIC,
    ShaderDiskCacheLoadOutcome, ShaderDiskCacheLoadStatus, TAG_COMPILED, TAG_EXCEEDED_BUDGET,
    TAG_EXCEEDED_BUDGET_BY, TAG_FAILED, TAG_FAILED_BY, V5_CHUNK_DIR_ENTRY_LEN,
    WAL_CHUNK_HEADER_LEN, is_valid_cache_file_path, parse_chunk_dir_entry, parse_header_v5,
    parse_wal_header, refusal_identity, sibling_shader_cache_wal_path,
};

/// Opt-in diagnostic environment variable that skips loading persisted `TAG_FAILED`
/// negative-cache entries from both the base `.spvcache` file and its sibling `.wal` replay.
pub(super) const DIAG_RETRY_NEGATIVE_SHADERS_ENV: &str = "NYXIA_DIAG_RETRY_NEGATIVE_SHADERS";

/// Parse `NYXIA_DIAG_RETRY_NEGATIVE_SHADERS` using the crate's standard truthy rule.
///
/// Only `"1"`, `"true"`, `"yes"`, or `"on"` (whitespace-trimmed, ASCII case-insensitive) enable
/// retry mode; unset or any other value defaults to `false`.
pub(super) fn parse_retry_negative_shaders(raw: Option<&str>) -> bool {
    raw.is_some_and(|text| {
        matches!(
            text.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

fn retry_negative_shaders_from_env() -> bool {
    parse_retry_negative_shaders(
        std::env::var(DIAG_RETRY_NEGATIVE_SHADERS_ENV)
            .ok()
            .as_deref(),
    )
}

/// Load a persistent [`ShaderCache`] from `path` (plus any valid sibling `<path>.wal`),
/// keeping entries from buckets whose v6 fingerprint matches the current build (and dropping
/// BVH-flagged entries only when `bvh_epoch` mismatches `gfx10_spv::SPIRV_BVH_EPOCH`).
///
/// When `NYXIA_DIAG_RETRY_NEGATIVE_SHADERS=1` (or truthy) is set, persisted `TAG_FAILED` entries
/// are still validated normally (so corrupt files still fail closed) but skipped from both the
/// base cache and `.wal` replay while preserving all `TAG_COMPILED` and `TAG_EXCEEDED_BUDGET`
/// entries.
///
/// Falls back cleanly to an empty cache on any missing, corrupt, truncated,
/// version-mismatched (including v1..=v5), all-buckets-mismatched, checksum-mismatched,
/// or oversize base file.
#[must_use]
pub fn load_shader_cache_from_path(path: &Path) -> (ShaderCache, ShaderDiskCacheLoadOutcome) {
    load_shader_cache_from_path_with_caps_and_fps(
        path,
        MAX_SHADER_CACHE_BYTES,
        MAX_SHADER_CACHE_UNCOMPRESSED_BYTES,
        SHADER_CACHE_BUCKET_FINGERPRINTS,
    )
}

#[cfg(test)]
pub(crate) fn load_shader_cache_from_path_with_cap_and_fps(
    path: &Path,
    max_bytes: usize,
    expected_bucket_fps: [[u8; 32]; TRANSLATOR_BUCKET_COUNT],
) -> (ShaderCache, ShaderDiskCacheLoadOutcome) {
    load_shader_cache_from_path_with_caps_and_fps_and_bvh_epoch(
        path,
        max_bytes,
        MAX_SHADER_CACHE_UNCOMPRESSED_BYTES,
        expected_bucket_fps,
        gfx10_spv::SPIRV_BVH_EPOCH,
    )
}

pub(crate) fn load_shader_cache_from_path_with_caps_and_fps(
    path: &Path,
    max_bytes: usize,
    max_uncompressed_bytes: usize,
    expected_bucket_fps: [[u8; 32]; TRANSLATOR_BUCKET_COUNT],
) -> (ShaderCache, ShaderDiskCacheLoadOutcome) {
    load_shader_cache_from_path_with_caps_and_fps_and_bvh_epoch_and_retry(
        path,
        max_bytes,
        max_uncompressed_bytes,
        expected_bucket_fps,
        gfx10_spv::SPIRV_BVH_EPOCH,
        retry_negative_shaders_from_env(),
    )
}

pub(crate) fn load_shader_cache_from_path_with_caps_and_fps_and_bvh_epoch(
    path: &Path,
    max_bytes: usize,
    max_uncompressed_bytes: usize,
    expected_bucket_fps: [[u8; 32]; TRANSLATOR_BUCKET_COUNT],
    expected_bvh_epoch: u32,
) -> (ShaderCache, ShaderDiskCacheLoadOutcome) {
    load_shader_cache_from_path_with_caps_and_fps_and_bvh_epoch_and_retry(
        path,
        max_bytes,
        max_uncompressed_bytes,
        expected_bucket_fps,
        expected_bvh_epoch,
        false,
    )
}

pub(super) fn load_shader_cache_from_path_with_caps_and_fps_and_bvh_epoch_and_retry(
    path: &Path,
    max_bytes: usize,
    max_uncompressed_bytes: usize,
    expected_bucket_fps: [[u8; 32]; TRANSLATOR_BUCKET_COUNT],
    expected_bvh_epoch: u32,
    retry_negative: bool,
) -> (ShaderCache, ShaderDiskCacheLoadOutcome) {
    struct SpvCacheLoadTimerGuard(std::time::Instant);
    impl Drop for SpvCacheLoadTimerGuard {
        fn drop(&mut self) {
            let ns = u64::try_from(self.0.elapsed().as_nanos()).unwrap_or(u64::MAX);
            crate::trace::record_spvcache_load_ns(ns);
        }
    }
    let _spvcache_timer = SpvCacheLoadTimerGuard(std::time::Instant::now());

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

    let (mut map, mut counts, base_generation, all_matched, file_bytes) =
        match decode_base_bytes_with_caps(
            &bytes,
            &expected_bucket_fps,
            expected_bvh_epoch,
            max_bytes,
            max_uncompressed_bytes,
            retry_negative,
        ) {
            Ok(ok) => ok,
            Err((status, file_bytes)) => return status_outcome(status, file_bytes),
        };

    // Replay a sibling `.wal` matching the base file's `base_generation`.
    // When any base bucket or `bvh_epoch` mismatched (or a WAL chunk had a stale `bvh_epoch`),
    // force `wal_state.base_generation = 0` after replay so the next save/checkpoint compacts
    // into a fresh v6 base carrying the current build's full bucket fingerprints and `bvh_epoch`.
    let mut needs_compact = !all_matched;
    let mut wal_state = WalFileState {
        base_generation: if needs_compact { 0 } else { base_generation },
        wal_valid_len: 0,
        wal_needs_truncate: false,
    };
    if base_generation != 0 {
        let wal_path = sibling_shader_cache_wal_path(path);
        let replay = replay_wal_file(
            &wal_path,
            base_generation,
            &expected_bucket_fps,
            expected_bvh_epoch,
            max_uncompressed_bytes,
            retry_negative,
            &mut map,
            &mut counts,
        );
        if replay.needs_compact {
            needs_compact = true;
        }
        if needs_compact {
            wal_state.base_generation = 0;
        } else {
            wal_state.wal_valid_len = replay.valid_len;
            wal_state.wal_needs_truncate = replay.needs_truncate;
        }
    }

    if counts.stale_refusals > 0 {
        eprintln!(
            "[nyxia-spvcache] dropped refusals of another translator build: {}",
            counts.stale_refusals
        );
    }

    if retry_negative && counts.skipped_failed > 0 {
        eprintln!(
            "[nyxia-spvcache] {DIAG_RETRY_NEGATIVE_SHADERS_ENV}=1 skipped_failed={}",
            counts.skipped_failed
        );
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
            loaded_by_bucket: counts.loaded_by_bucket,
            dropped_by_bucket: counts.dropped_by_bucket,
            file_bytes,
        },
    )
}

#[derive(Clone, Copy, Default)]
struct EntryCounts {
    compiled: u64,
    exceeded_budget: u64,
    failed: u64,
    skipped_failed: usize,
    stale_refusals: u64,
    loaded_by_bucket: [u64; TRANSLATOR_BUCKET_COUNT],
    dropped_by_bucket: [u64; TRANSLATOR_BUCKET_COUNT],
}

impl EntryCounts {
    fn add_entry(&mut self, entry: &CachedShaderEntry) {
        let b = entry.bucket().as_usize();
        self.loaded_by_bucket[b] = self.loaded_by_bucket[b].saturating_add(1);
        match entry {
            CachedShaderEntry::Compiled { .. } => self.compiled = self.compiled.saturating_add(1),
            CachedShaderEntry::ExceededBudget { .. } => {
                self.exceeded_budget = self.exceeded_budget.saturating_add(1)
            }
            CachedShaderEntry::Failed { .. } => self.failed = self.failed.saturating_add(1),
        }
    }

    fn sub_entry(&mut self, entry: &CachedShaderEntry) {
        let b = entry.bucket().as_usize();
        self.loaded_by_bucket[b] = self.loaded_by_bucket[b].saturating_sub(1);
        match entry {
            CachedShaderEntry::Compiled { .. } => self.compiled = self.compiled.saturating_sub(1),
            CachedShaderEntry::ExceededBudget { .. } => {
                self.exceeded_budget = self.exceeded_budget.saturating_sub(1)
            }
            CachedShaderEntry::Failed { .. } => self.failed = self.failed.saturating_sub(1),
        }
    }

    fn drop_entry(&mut self, bucket: TranslatorBucket) {
        let b = bucket.as_usize();
        self.dropped_by_bucket[b] = self.dropped_by_bucket[b].saturating_add(1);
    }

    fn drop_stale(&mut self, bucket: TranslatorBucket) {
        self.stale_refusals = self.stale_refusals.saturating_add(1);
        self.drop_entry(bucket);
    }

    fn skip_failed(&mut self) {
        self.skipped_failed = self.skipped_failed.saturating_add(1);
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

fn matching_buckets_mask(
    stored: &[[u8; 32]; TRANSLATOR_BUCKET_COUNT],
    expected: &[[u8; 32]; TRANSLATOR_BUCKET_COUNT],
) -> [bool; TRANSLATOR_BUCKET_COUNT] {
    let mut matches = [false; TRANSLATOR_BUCKET_COUNT];
    for i in 0..TRANSLATOR_BUCKET_COUNT {
        matches[i] = stored[i] == expected[i];
    }
    matches
}

struct WalReplayResult {
    valid_len: u64,
    needs_truncate: bool,
    needs_compact: bool,
}

fn replay_wal_file(
    wal_path: &Path,
    expected_generation: u64,
    expected_bucket_fps: &[[u8; 32]; TRANSLATOR_BUCKET_COUNT],
    expected_bvh_epoch: u32,
    max_uncompressed_bytes: usize,
    retry_negative: bool,
    map: &mut HashMap<ShaderCacheKey, CachedShaderEntry>,
    counts: &mut EntryCounts,
) -> WalReplayResult {
    let mut needs_compact = false;
    let mut file = match File::open(wal_path) {
        Ok(f) => f,
        Err(_) => {
            return WalReplayResult {
                valid_len: 0,
                needs_truncate: false,
                needs_compact,
            };
        }
    };
    let meta = match file.metadata() {
        Ok(m) if m.is_file() => m,
        _ => {
            return WalReplayResult {
                valid_len: 0,
                needs_truncate: false,
                needs_compact,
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
                needs_compact,
            };
        }
        if file.read_exact(&mut hdr_buf).is_err() {
            return WalReplayResult {
                valid_len: offset,
                needs_truncate: true,
                needs_compact,
            };
        }
        let Some(hdr) = parse_wal_header(&hdr_buf) else {
            return WalReplayResult {
                valid_len: offset,
                needs_truncate: true,
                needs_compact,
            };
        };
        if hdr.format_version != SHADER_CACHE_FORMAT_VERSION
            || hdr.base_generation != expected_generation
        {
            return WalReplayResult {
                valid_len: offset,
                needs_truncate: true,
                needs_compact,
            };
        }
        let wal_matches = matching_buckets_mask(&hdr.bucket_fingerprints, expected_bucket_fps);
        if !wal_matches.iter().any(|&m| m) {
            return WalReplayResult {
                valid_len: offset,
                needs_truncate: true,
                needs_compact,
            };
        }
        let wal_bvh_epoch_matches = hdr.bvh_epoch == expected_bvh_epoch;
        if !wal_bvh_epoch_matches || !wal_matches.iter().all(|&m| m) {
            needs_compact = true;
        }
        let Some(payload_end) = offset
            .checked_add(WAL_CHUNK_HEADER_LEN as u64)
            .and_then(|v| v.checked_add(hdr.compressed_len))
        else {
            return WalReplayResult {
                valid_len: offset,
                needs_truncate: true,
                needs_compact,
            };
        };
        if payload_end > wal_len {
            return WalReplayResult {
                valid_len: offset,
                needs_truncate: true,
                needs_compact,
            };
        }
        let Some(next_total_uncomp) = total_uncomp.checked_add(hdr.uncompressed_len) else {
            return WalReplayResult {
                valid_len: offset,
                needs_truncate: true,
                needs_compact,
            };
        };
        if next_total_uncomp > max_uncompressed_bytes as u64 {
            return WalReplayResult {
                valid_len: offset,
                needs_truncate: true,
                needs_compact,
            };
        }
        let Ok(comp_len) = usize::try_from(hdr.compressed_len) else {
            return WalReplayResult {
                valid_len: offset,
                needs_truncate: true,
                needs_compact,
            };
        };
        let Ok(expected_uncomp) = usize::try_from(hdr.uncompressed_len) else {
            return WalReplayResult {
                valid_len: offset,
                needs_truncate: true,
                needs_compact,
            };
        };
        let mut compressed = Vec::new();
        if compressed.try_reserve_exact(comp_len).is_err() {
            return WalReplayResult {
                valid_len: offset,
                needs_truncate: true,
                needs_compact,
            };
        }
        compressed.resize(comp_len, 0);
        if file.read_exact(&mut compressed).is_err() {
            return WalReplayResult {
                valid_len: offset,
                needs_truncate: true,
                needs_compact,
            };
        }
        let actual_hash = *blake3::hash(&compressed).as_bytes();
        if actual_hash != hdr.chunk_blake3 {
            return WalReplayResult {
                valid_len: offset,
                needs_truncate: true,
                needs_compact,
            };
        }
        let Ok(entries) = decode_chunk_entries(
            &compressed,
            hdr.uncompressed_len,
            expected_uncomp,
            hdr.entry_count,
            max_uncompressed_bytes,
            &wal_matches,
            wal_bvh_epoch_matches,
            retry_negative,
        ) else {
            return WalReplayResult {
                valid_len: offset,
                needs_truncate: true,
                needs_compact,
            };
        };
        for (key, entry) in entries {
            match entry {
                DecodedEntry::Keep(e) => insert_counting(map, counts, key, e),
                DecodedEntry::Drop(bucket) => counts.drop_entry(bucket),
                DecodedEntry::Stale(bucket) => counts.drop_stale(bucket),
                // Skipping a WAL `TAG_FAILED` entry preserves any base `Compiled` or
                // `ExceededBudget` entry for the same key.
                DecodedEntry::SkipFailed => counts.skip_failed(),
            }
        }
        total_uncomp = next_total_uncomp;
        offset = payload_end;
    }

    WalReplayResult {
        valid_len: offset,
        needs_truncate: false,
        needs_compact,
    }
}

#[cfg(test)]
pub(crate) fn decode_shader_cache_bytes(
    bytes: &[u8],
    expected_bucket_fps: [[u8; 32]; TRANSLATOR_BUCKET_COUNT],
) -> (ShaderCache, ShaderDiskCacheLoadOutcome) {
    decode_shader_cache_bytes_with_caps(
        bytes,
        expected_bucket_fps,
        MAX_SHADER_CACHE_BYTES,
        MAX_SHADER_CACHE_UNCOMPRESSED_BYTES,
    )
}

#[cfg(test)]
pub(crate) fn decode_shader_cache_bytes_with_caps(
    bytes: &[u8],
    expected_bucket_fps: [[u8; 32]; TRANSLATOR_BUCKET_COUNT],
    max_bytes: usize,
    max_uncompressed_bytes: usize,
) -> (ShaderCache, ShaderDiskCacheLoadOutcome) {
    decode_shader_cache_bytes_with_caps_and_bvh_epoch(
        bytes,
        expected_bucket_fps,
        gfx10_spv::SPIRV_BVH_EPOCH,
        max_bytes,
        max_uncompressed_bytes,
    )
}

#[cfg(test)]
fn decode_shader_cache_bytes_with_caps_and_bvh_epoch(
    bytes: &[u8],
    expected_bucket_fps: [[u8; 32]; TRANSLATOR_BUCKET_COUNT],
    expected_bvh_epoch: u32,
    max_bytes: usize,
    max_uncompressed_bytes: usize,
) -> (ShaderCache, ShaderDiskCacheLoadOutcome) {
    match decode_base_bytes_with_caps(
        bytes,
        &expected_bucket_fps,
        expected_bvh_epoch,
        max_bytes,
        max_uncompressed_bytes,
        false,
    ) {
        Ok((map, counts, base_generation, all_matched, file_bytes)) => {
            let wal_state = WalFileState {
                base_generation: if all_matched { base_generation } else { 0 },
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
                    loaded_by_bucket: counts.loaded_by_bucket,
                    dropped_by_bucket: counts.dropped_by_bucket,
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
    bool,
    u64,
);

enum DecodedEntry {
    Keep(CachedShaderEntry),
    Drop(TranslatorBucket),
    /// A refusal that another build made.
    Stale(TranslatorBucket),
    SkipFailed,
}

fn decode_base_bytes_with_caps(
    bytes: &[u8],
    expected_bucket_fps: &[[u8; 32]; TRANSLATOR_BUCKET_COUNT],
    expected_bvh_epoch: u32,
    max_bytes: usize,
    max_uncompressed_bytes: usize,
    retry_negative: bool,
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
    if format_version != SHADER_CACHE_FORMAT_VERSION {
        return Err((ShaderDiskCacheLoadStatus::VersionMismatch, file_bytes));
    }
    decode_v5_bytes_with_caps(
        bytes,
        expected_bucket_fps,
        expected_bvh_epoch,
        max_uncompressed_bytes,
        retry_negative,
    )
    .map_err(|status| (status, file_bytes))
}

fn decode_v5_bytes_with_caps(
    bytes: &[u8],
    expected_bucket_fps: &[[u8; 32]; TRANSLATOR_BUCKET_COUNT],
    expected_bvh_epoch: u32,
    max_uncompressed_bytes: usize,
    retry_negative: bool,
) -> Result<DecodedBase, ShaderDiskCacheLoadStatus> {
    let file_bytes = bytes.len() as u64;
    let header = parse_header_v5(bytes)?;
    if header.format_version != SHADER_CACHE_FORMAT_VERSION {
        return Err(ShaderDiskCacheLoadStatus::VersionMismatch);
    }
    let bucket_matches = matching_buckets_mask(&header.bucket_fingerprints, expected_bucket_fps);
    if !bucket_matches.iter().any(|&m| m) {
        return Err(ShaderDiskCacheLoadStatus::FingerprintMismatch);
    }
    let bvh_epoch_matches = header.bvh_epoch == expected_bvh_epoch;
    let all_matched = bucket_matches.iter().all(|&m| m) && bvh_epoch_matches;
    if header.base_generation == 0 {
        return Err(ShaderDiskCacheLoadStatus::Corrupt);
    }

    let chunk_count = header.chunk_count as usize;
    let dir_bytes = chunk_count
        .checked_mul(V5_CHUNK_DIR_ENTRY_LEN)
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
        let start = SHADER_CACHE_HEADER_LEN + i * V5_CHUNK_DIR_ENTRY_LEN;
        let entry = parse_chunk_dir_entry(&bytes[start..start + V5_CHUNK_DIR_ENTRY_LEN]);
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
            all_matched,
            file_bytes,
        ));
    }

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
        Result<Vec<(ShaderCacheKey, DecodedEntry)>, ShaderDiskCacheLoadStatus>,
    > = Vec::with_capacity(chunk_slices.len());
    if worker_count == 1 {
        for (slice, dir) in &chunk_slices {
            chunk_results.push(verify_and_decode_v5_chunk(
                slice,
                dir,
                max_uncompressed_bytes,
                &bucket_matches,
                bvh_epoch_matches,
                retry_negative,
            ));
        }
    } else {
        let next_idx = AtomicUsize::new(0);
        let slices_ref = &chunk_slices;
        let next_ref = &next_idx;
        let matches_ref = &bucket_matches;
        let slots: Vec<
            std::sync::Mutex<
                Option<Result<Vec<(ShaderCacheKey, DecodedEntry)>, ShaderDiskCacheLoadStatus>>,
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
                        let res = verify_and_decode_v5_chunk(
                            slice,
                            dir,
                            max_uncompressed_bytes,
                            matches_ref,
                            bvh_epoch_matches,
                            retry_negative,
                        );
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
        for (key, decoded) in entries {
            match decoded {
                DecodedEntry::Keep(entry) => {
                    if map.try_reserve(1).is_err() {
                        return Err(ShaderDiskCacheLoadStatus::Corrupt);
                    }
                    insert_counting(&mut map, &mut counts, key, entry);
                }
                DecodedEntry::Drop(bucket) => counts.drop_entry(bucket),
                DecodedEntry::Stale(bucket) => counts.drop_stale(bucket),
                DecodedEntry::SkipFailed => counts.skip_failed(),
            }
        }
    }

    Ok((map, counts, header.base_generation, all_matched, file_bytes))
}

fn verify_and_decode_v5_chunk(
    compressed: &[u8],
    dir: &ChunkDirEntry,
    max_uncompressed_bytes: usize,
    bucket_matches: &[bool; TRANSLATOR_BUCKET_COUNT],
    bvh_epoch_matches: bool,
    retry_negative: bool,
) -> Result<Vec<(ShaderCacheKey, DecodedEntry)>, ShaderDiskCacheLoadStatus> {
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
        bucket_matches,
        bvh_epoch_matches,
        retry_negative,
    )
}

fn decode_chunk_entries(
    compressed: &[u8],
    uncompressed_len_u64: u64,
    expected_uncompressed: usize,
    entry_count: u32,
    max_uncompressed_bytes: usize,
    bucket_matches: &[bool; TRANSLATOR_BUCKET_COUNT],
    bvh_epoch_matches: bool,
    retry_negative: bool,
) -> Result<Vec<(ShaderCacheKey, DecodedEntry)>, ShaderDiskCacheLoadStatus> {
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
        .min(payload.len() / 35)
        .min(INITIAL_VEC_RESERVE_CAP);
    let mut entries: Vec<(ShaderCacheKey, DecodedEntry)> = Vec::new();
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
        let Ok(bucket_raw) = cur.read_u8() else {
            return Err(ShaderDiskCacheLoadStatus::Corrupt);
        };
        let is_bvh = (bucket_raw & BUCKET_FLAG_BVH) != 0;
        let Some(bucket) = TranslatorBucket::from_u8(bucket_raw & BUCKET_INDEX_MASK) else {
            return Err(ShaderDiskCacheLoadStatus::Corrupt);
        };
        let keep = bucket_matches[bucket.as_usize()] && (!is_bvh || bvh_epoch_matches);
        let Ok(tag) = cur.read_u8() else {
            return Err(ShaderDiskCacheLoadStatus::Corrupt);
        };
        let decoded = match tag {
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
                if keep
                    && inline_static_samplers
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
                    if keep {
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
                }
                let Ok(has_pw) = cur.read_u8() else {
                    return Err(ShaderDiskCacheLoadStatus::Corrupt);
                };
                let param_widths = match has_pw {
                    0 => None,
                    1 => {
                        let Ok(present_mask) = cur.read_u32() else {
                            return Err(ShaderDiskCacheLoadStatus::Corrupt);
                        };
                        let Ok(rows_slice) = cur.read_bytes(32) else {
                            return Err(ShaderDiskCacheLoadStatus::Corrupt);
                        };
                        if keep {
                            let mut rows = [0u8; 32];
                            rows.copy_from_slice(rows_slice);
                            Some(ParamWidthsSpec { present_mask, rows }.canonicalized())
                        } else {
                            None
                        }
                    }
                    _ => return Err(ShaderDiskCacheLoadStatus::Corrupt),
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
                if keep {
                    let mut words = Vec::new();
                    if words.try_reserve_exact(word_count).is_err() {
                        return Err(ShaderDiskCacheLoadStatus::Corrupt);
                    }
                    copy_le_bytes_to_u32_vec(word_bytes, word_count, &mut words);
                    DecodedEntry::Keep(CachedShaderEntry::Compiled {
                        bucket,
                        is_bvh,
                        words: SpirvWordStore::from_words(Arc::new(words)),
                        required_subgroup_size,
                        inline_static_samplers: Arc::new(inline_static_samplers),
                        param_widths: CachedShaderEntry::new_param_widths_slot(param_widths),
                    })
                } else {
                    DecodedEntry::Drop(bucket)
                }
            }
            TAG_EXCEEDED_BUDGET | TAG_EXCEEDED_BUDGET_BY => {
                let current = tag == TAG_EXCEEDED_BUDGET_BY && {
                    let Ok(identity) = cur.read_bytes(REFUSAL_IDENTITY_BYTES) else {
                        return Err(ShaderDiskCacheLoadStatus::Corrupt);
                    };
                    identity == refusal_identity(bucket)
                };
                let Ok(word_count_u64) = cur.read_u64() else {
                    return Err(ShaderDiskCacheLoadStatus::Corrupt);
                };
                let Ok(word_count) = usize::try_from(word_count_u64) else {
                    return Err(ShaderDiskCacheLoadStatus::Corrupt);
                };
                if !keep {
                    DecodedEntry::Drop(bucket)
                } else if !current {
                    DecodedEntry::Stale(bucket)
                } else {
                    DecodedEntry::Keep(CachedShaderEntry::ExceededBudget {
                        bucket,
                        is_bvh,
                        word_count,
                    })
                }
            }
            TAG_FAILED | TAG_FAILED_BY => {
                let current = tag == TAG_FAILED_BY && {
                    let Ok(identity) = cur.read_bytes(REFUSAL_IDENTITY_BYTES) else {
                        return Err(ShaderDiskCacheLoadStatus::Corrupt);
                    };
                    identity == refusal_identity(bucket)
                };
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
                if !keep {
                    DecodedEntry::Drop(bucket)
                } else if !current {
                    DecodedEntry::Stale(bucket)
                } else if retry_negative {
                    DecodedEntry::SkipFailed
                } else {
                    DecodedEntry::Keep(recover_failed_entry(bucket, is_bvh, kind, message))
                }
            }
            _ => return Err(ShaderDiskCacheLoadStatus::Corrupt),
        };
        if entries.try_reserve(1).is_err() {
            return Err(ShaderDiskCacheLoadStatus::Corrupt);
        }
        entries.push(((digest, stage), decoded));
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
pub(super) fn intern_label_in(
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
pub(super) fn recover_failed_entry(
    bucket: TranslatorBucket,
    is_bvh: bool,
    kind: CachedShaderErrorKind,
    message: &str,
) -> CachedShaderEntry {
    match kind {
        CachedShaderErrorKind::Malformed
        | CachedShaderErrorKind::Unsupported
        | CachedShaderErrorKind::UnsupportedDxil => {
            if let Some(label) = intern_failure_label(message) {
                return CachedShaderEntry::Failed {
                    bucket,
                    is_bvh,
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
                    bucket,
                    is_bvh,
                    kind,
                    message: message.to_owned(),
                    static_label: None,
                    gfx10_error: Some(err),
                };
            }
        }
    }
    CachedShaderEntry::from_disk_failure(bucket, is_bvh, kind, message.to_owned())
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
