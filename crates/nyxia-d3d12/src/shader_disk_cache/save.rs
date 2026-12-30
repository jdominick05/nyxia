use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use crate::shader::{
    CachedShaderEntry, ShaderCache, ShaderCacheKey, TRANSLATOR_BUCKET_COUNT, WalFileState,
};

use super::SHADER_CACHE_BUCKET_FINGERPRINTS;
use super::format::{
    BUCKET_FLAG_BVH, ChunkDirEntry, INLINE_SAMPLER_RECORD_BYTES, MAX_CACHED_ERROR_MSG_BYTES,
    MAX_INLINE_STATIC_SAMPLERS, MAX_SHADER_CACHE_BYTES, MAX_SHADER_CACHE_UNCOMPRESSED_BYTES,
    PARAM_WIDTHS_BODY_BYTES, SHADER_CACHE_HEADER_LEN, SHADER_CACHE_WAL_COMPACT_THRESHOLD_BYTES,
    ShaderDiskCacheSaveOutcome, TAG_COMPILED, TAG_EXCEEDED_BUDGET, TAG_FAILED,
    V5_CHUNK_DIR_ENTRY_LEN, V5_TARGET_CHUNK_UNCOMPRESSED_BYTES, WAL_CHUNK_HEADER_LEN,
    ZSTD_COMPRESSION_LEVEL, base_header_matches, format_header_v5, format_wal_header,
    is_valid_cache_file_path, next_base_generation, sibling_shader_cache_wal_path,
    write_chunk_dir_entry,
};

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

/// Priority tier for deterministic serialization:
/// - Tier 0: tiny negative entries (`ExceededBudget`, `Failed`)
/// - Tier 1: large `Compiled` SPIR-V entries
pub(super) const fn entry_priority_tier(entry: &CachedShaderEntry) -> u8 {
    match entry {
        CachedShaderEntry::ExceededBudget { .. } | CachedShaderEntry::Failed { .. } => 0,
        CachedShaderEntry::Compiled { .. } => 1,
    }
}

fn write_encoded_entry(
    out: &mut Vec<u8>,
    (digest, stage): &ShaderCacheKey,
    entry: &CachedShaderEntry,
) -> std::io::Result<()> {
    out.clear();
    out.extend_from_slice(digest);
    out.push(*stage);
    let bucket_byte = (entry.bucket() as u8) | if entry.is_bvh() { BUCKET_FLAG_BVH } else { 0 };
    out.push(bucket_byte);
    match entry {
        CachedShaderEntry::Compiled {
            words,
            required_subgroup_size,
            inline_static_samplers,
            param_widths,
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
            let materialized = words
                .materialize()
                .map_err(|reason| std::io::Error::new(ErrorKind::InvalidData, reason))?;
            let word_count = u32::try_from(materialized.len()).unwrap_or(u32::MAX);
            out.extend_from_slice(&word_count.to_le_bytes());
            push_u32_slice_le(out, &materialized);
        }
        CachedShaderEntry::ExceededBudget { word_count, .. } => {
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
    Ok(())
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

pub(super) fn compress_entries_bounded(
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
        write_encoded_entry(&mut entry_buf, key, entry)?;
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
        let len = encoded_entry_len(&item.1).unwrap_or(0);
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

struct EncodedV5Bundle<'a> {
    /// The entries the file holds: all of them unless a cap cut it short.
    held: Vec<&'a (ShaderCacheKey, CachedShaderEntry)>,
    header: [u8; SHADER_CACHE_HEADER_LEN],
    dir_bytes: Vec<u8>,
    chunks: Vec<Vec<u8>>,
    base_generation: u64,
    outcome: ShaderDiskCacheSaveOutcome,
}

fn encode_v5_chunks_bounded(
    entries: &[&(ShaderCacheKey, CachedShaderEntry)],
    max_bytes: usize,
    target_chunk_bytes: usize,
) -> std::io::Result<Option<(Vec<ChunkDirEntry>, Vec<Vec<u8>>, u64, u64)>> {
    let chunk_slices = partition_into_chunks(entries, target_chunk_bytes);
    let dir_total = chunk_slices.len().saturating_mul(V5_CHUNK_DIR_ENTRY_LEN);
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
            .map(|slice| compress_entries_bounded(slice, max_payload))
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
                        let res = compress_entries_bounded(slices_ref[idx], max_payload);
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

fn encode_v5_bundle<'a>(
    entries: &'a [(ShaderCacheKey, CachedShaderEntry)],
    bucket_fps: &[[u8; 32]; TRANSLATOR_BUCKET_COUNT],
    bvh_epoch: u32,
    prev_base_generation: u64,
    max_bytes: usize,
    max_uncompressed_bytes: usize,
    target_chunk_bytes: usize,
) -> std::io::Result<EncodedV5Bundle<'a>> {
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

    let (saved_count, dirs, chunks, compressed_len, uncompressed_len) =
        match encode_v5_chunks_bounded(&encodable, max_bytes, target_chunk_bytes)? {
            Some((dirs, chunks, comp_len, uncomp_len)) => {
                (encodable.len(), dirs, chunks, comp_len, uncomp_len)
            }
            None => {
                truncated_at_cap = true;
                if max_bytes < SHADER_CACHE_HEADER_LEN {
                    return Err(std::io::Error::new(
                        ErrorKind::InvalidInput,
                        "shader cache max_bytes cap is too small for v5 header",
                    ));
                }
                let mut best = (0usize, Vec::new(), Vec::new(), 0u64, 0u64);
                let mut lo = 1usize;
                let mut hi = encodable.len().saturating_sub(1);
                while lo <= hi {
                    let mid = lo + (hi - lo) / 2;
                    match encode_v5_chunks_bounded(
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
    let mut dir_bytes = vec![0u8; dirs.len() * V5_CHUNK_DIR_ENTRY_LEN];
    for (i, d) in dirs.iter().enumerate() {
        let start = i * V5_CHUNK_DIR_ENTRY_LEN;
        write_chunk_dir_entry(&mut dir_bytes[start..start + V5_CHUNK_DIR_ENTRY_LEN], d);
    }
    let header = format_header_v5(
        bucket_fps,
        bvh_epoch,
        base_generation,
        saved_count as u32,
        dirs.len() as u32,
        compressed_len,
        uncompressed_len,
    );
    let saved_bytes = (SHADER_CACHE_HEADER_LEN + dir_bytes.len()) as u64 + compressed_len;
    encodable.truncate(saved_count);
    Ok(EncodedV5Bundle {
        held: encodable,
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

/// Encode `entries` into the v6 persistent binary format, ordering Tier-0 negative entries before
/// Tier-1 compiled entries and stopping cleanly if exceeding `max_bytes`.
#[cfg(test)]
pub(crate) fn encode_shader_cache_entries(
    entries: &[(ShaderCacheKey, CachedShaderEntry)],
    bucket_fps: [[u8; 32]; TRANSLATOR_BUCKET_COUNT],
    max_bytes: usize,
) -> std::io::Result<(Vec<u8>, ShaderDiskCacheSaveOutcome)> {
    encode_shader_cache_entries_with_bvh_epoch(
        entries,
        bucket_fps,
        gfx10_spv::SPIRV_BVH_EPOCH,
        max_bytes,
    )
}

#[cfg(test)]
pub(crate) fn encode_shader_cache_entries_with_bvh_epoch(
    entries: &[(ShaderCacheKey, CachedShaderEntry)],
    bucket_fps: [[u8; 32]; TRANSLATOR_BUCKET_COUNT],
    bvh_epoch: u32,
    max_bytes: usize,
) -> std::io::Result<(Vec<u8>, ShaderDiskCacheSaveOutcome)> {
    let bundle = encode_v5_bundle(
        entries,
        &bucket_fps,
        bvh_epoch,
        0,
        max_bytes,
        MAX_SHADER_CACHE_UNCOMPRESSED_BYTES,
        V5_TARGET_CHUNK_UNCOMPRESSED_BYTES,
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
    bucket_fps: [[u8; 32]; TRANSLATOR_BUCKET_COUNT],
    max_bytes: usize,
    target_chunk_bytes: usize,
) -> std::io::Result<(Vec<u8>, ShaderDiskCacheSaveOutcome)> {
    let bundle = encode_v5_bundle(
        entries,
        &bucket_fps,
        gfx10_spv::SPIRV_BVH_EPOCH,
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

fn encoded_entry_len(entry: &CachedShaderEntry) -> Option<usize> {
    // digest (32) + stage (1) + bucket (1) + tag (1)
    let base = 35usize;
    match entry {
        CachedShaderEntry::Compiled {
            words,
            inline_static_samplers,
            param_widths,
            ..
        } => {
            let word_count = words.word_count();
            if u32::try_from(word_count).is_err()
                || inline_static_samplers.len() > MAX_INLINE_STATIC_SAMPLERS
            {
                return None;
            }
            let inline_bytes = inline_static_samplers
                .len()
                .checked_mul(INLINE_SAMPLER_RECORD_BYTES)?;
            let pw_bytes = if param_widths.get().is_some() {
                1 + PARAM_WIDTHS_BODY_BYTES
            } else {
                1
            };
            let word_bytes = word_count.checked_mul(4)?;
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

/// Save `cache` atomically as a full chunked v5 base file at `path` if dirty.
///
/// Writes to `<path>.tmp.<pid>.<seq>`, syncs to disk, verifies file length, renames atomically
/// over `path`, and removes any stale sibling `.wal` best-effort. Returns `saved = false` without
/// touching the filesystem when no new entries were added since load.
pub fn save_shader_cache_to_path(
    cache: &ShaderCache,
    path: &Path,
) -> std::io::Result<ShaderDiskCacheSaveOutcome> {
    save_shader_cache_to_path_with_caps_and_fps(
        cache,
        path,
        MAX_SHADER_CACHE_BYTES,
        MAX_SHADER_CACHE_UNCOMPRESSED_BYTES,
        SHADER_CACHE_BUCKET_FINGERPRINTS,
        V5_TARGET_CHUNK_UNCOMPRESSED_BYTES,
    )
}

/// A save cut at `max_uncompressed_bytes`, otherwise as the process saves.
#[cfg(test)]
pub(crate) fn save_shader_cache_to_path_with_uncompressed_cap(
    cache: &ShaderCache,
    path: &Path,
    max_uncompressed_bytes: usize,
) -> std::io::Result<ShaderDiskCacheSaveOutcome> {
    save_shader_cache_to_path_with_caps_and_fps(
        cache,
        path,
        MAX_SHADER_CACHE_BYTES,
        max_uncompressed_bytes,
        SHADER_CACHE_BUCKET_FINGERPRINTS,
        V5_TARGET_CHUNK_UNCOMPRESSED_BYTES,
    )
}

#[cfg(test)]
pub(crate) fn save_shader_cache_to_path_with_cap_and_fps(
    cache: &ShaderCache,
    path: &Path,
    max_bytes: usize,
    bucket_fps: [[u8; 32]; TRANSLATOR_BUCKET_COUNT],
) -> std::io::Result<ShaderDiskCacheSaveOutcome> {
    save_shader_cache_to_path_with_caps_and_fps(
        cache,
        path,
        max_bytes,
        MAX_SHADER_CACHE_UNCOMPRESSED_BYTES,
        bucket_fps,
        V5_TARGET_CHUNK_UNCOMPRESSED_BYTES,
    )
}

pub(crate) fn save_shader_cache_to_path_with_caps_and_fps(
    cache: &ShaderCache,
    path: &Path,
    max_bytes: usize,
    max_uncompressed_bytes: usize,
    bucket_fps: [[u8; 32]; TRANSLATOR_BUCKET_COUNT],
    target_chunk_bytes: usize,
) -> std::io::Result<ShaderDiskCacheSaveOutcome> {
    save_shader_cache_to_path_with_caps_fps_and_bvh_epoch(
        cache,
        path,
        max_bytes,
        max_uncompressed_bytes,
        bucket_fps,
        gfx10_spv::SPIRV_BVH_EPOCH,
        target_chunk_bytes,
    )
}

pub(crate) fn save_shader_cache_to_path_with_caps_fps_and_bvh_epoch(
    cache: &ShaderCache,
    path: &Path,
    max_bytes: usize,
    max_uncompressed_bytes: usize,
    bucket_fps: [[u8; 32]; TRANSLATOR_BUCKET_COUNT],
    bvh_epoch: u32,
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
    let (generation, mut snapshot) = cache.snapshot_entries_with_gen();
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
    let bundle = loop {
        let encoded = encode_v5_bundle(
            &snapshot,
            &bucket_fps,
            bvh_epoch,
            prev_gen,
            max_bytes,
            max_uncompressed_bytes,
            target_chunk_bytes,
        );
        match encoded {
            Ok(bundle) => break bundle,
            Err(error) => {
                // Words that left memory can be lost with their scratch file. A module that
                // lost them must not keep the others from being saved.
                let lost = cache.drop_unreadable(&mut snapshot);
                if lost == 0 {
                    return Err(error);
                }
                eprintln!(
                    "[nyxia-spvcache] warning: {lost} modules could not be read back from the \
                     scratch file; they are left out of the save and translated again when used"
                );
            }
        }
    };
    write_v5_bundle_atomic(path, &bundle)?;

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
    // Only what the new file holds counts: a cap may have cut some that the last one held.
    crate::shader_cold_blocks::set_saved(snapshot.iter().map(|(_, entry)| entry), false);
    crate::shader_cold_blocks::set_saved(bundle.held.iter().map(|(_, entry)| entry), true);
    cache.drain_deltas_up_to(generation);
    cache.mark_saved(generation);
    Ok(bundle.outcome)
}

/// Incrementally persist newly inserted cache entries to `<path>.wal`, compacting into a fresh
/// chunked v5 base file only when no matching full-fingerprint v5 base exists or the WAL reaches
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
        SHADER_CACHE_BUCKET_FINGERPRINTS,
        SHADER_CACHE_WAL_COMPACT_THRESHOLD_BYTES,
        V5_TARGET_CHUNK_UNCOMPRESSED_BYTES,
    )
}

pub(crate) fn checkpoint_shader_cache_to_path_with_threshold(
    cache: &ShaderCache,
    path: &Path,
    max_bytes: usize,
    max_uncompressed_bytes: usize,
    bucket_fps: [[u8; 32]; TRANSLATOR_BUCKET_COUNT],
    wal_compact_threshold: u64,
    target_chunk_bytes: usize,
) -> std::io::Result<ShaderDiskCacheSaveOutcome> {
    checkpoint_shader_cache_to_path_with_threshold_and_bvh_epoch(
        cache,
        path,
        max_bytes,
        max_uncompressed_bytes,
        bucket_fps,
        gfx10_spv::SPIRV_BVH_EPOCH,
        wal_compact_threshold,
        target_chunk_bytes,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn checkpoint_shader_cache_to_path_with_threshold_and_bvh_epoch(
    cache: &ShaderCache,
    path: &Path,
    max_bytes: usize,
    max_uncompressed_bytes: usize,
    bucket_fps: [[u8; 32]; TRANSLATOR_BUCKET_COUNT],
    bvh_epoch: u32,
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
        || !base_header_matches(path, wal_state.base_generation, &bucket_fps, bvh_epoch)
        || effective_wal_len >= wal_compact_threshold
    {
        return save_shader_cache_to_path_with_caps_fps_and_bvh_epoch(
            cache,
            path,
            max_bytes,
            max_uncompressed_bytes,
            bucket_fps,
            bvh_epoch,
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
    let Some((compressed, uncompressed_len)) = compress_entries_bounded(&ordered, max_wal_payload)?
    else {
        return save_shader_cache_to_path_with_caps_fps_and_bvh_epoch(
            cache,
            path,
            max_bytes,
            max_uncompressed_bytes,
            bucket_fps,
            bvh_epoch,
            target_chunk_bytes,
        );
    };

    let batch_total_bytes = (WAL_CHUNK_HEADER_LEN + compressed.len()) as u64;
    if effective_wal_len.saturating_add(batch_total_bytes) >= wal_compact_threshold
        && (effective_wal_len > 0 || batch_total_bytes >= wal_compact_threshold)
    {
        return save_shader_cache_to_path_with_caps_fps_and_bvh_epoch(
            cache,
            path,
            max_bytes,
            max_uncompressed_bytes,
            bucket_fps,
            bvh_epoch,
            target_chunk_bytes,
        );
    }

    let chunk_blake3 = *blake3::hash(&compressed).as_bytes();
    let wal_hdr = format_wal_header(
        &bucket_fps,
        bvh_epoch,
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
    crate::shader_cold_blocks::set_saved(deltas.iter().map(|(_, entry)| entry), true);
    cache.drain_deltas_up_to(max_gen);
    cache.mark_saved(max_gen);

    Ok(ShaderDiskCacheSaveOutcome {
        saved: true,
        saved_entries: ordered.len() as u64,
        saved_bytes: batch_total_bytes,
        truncated_at_cap: false,
    })
}

fn write_v5_bundle_atomic(path: &Path, bundle: &EncodedV5Bundle) -> std::io::Result<()> {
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
