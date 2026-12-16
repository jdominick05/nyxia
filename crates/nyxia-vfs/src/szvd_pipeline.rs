//! Bounded-memory streaming multi-threaded packer and verifier for `.szvd` v1.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, RwLock, mpsc};

use crate::error::{VfsError, VfsResult};
use crate::path::normalize_path;
use crate::progress::{CancelToken, ProgressPhase, ProgressSnapshot};
use crate::szvd::{
    ChunkEntry, ChunkKind, FLAG_ALIGN_4K, FLAG_DELTA_LAYER, FLAG_HAS_MERKLE, FOOTER_SIZE,
    HEADER_SIZE, MAX_THREADS, ManifestEntry, ManifestKind, ParsedFooter, RAW_THRESHOLD_PCT,
    SzvdInfo, SzvdOptions, SzvdReader, build_info, encode_chunk_table, encode_footer,
    encode_header, encode_manifest, encode_merkle_section, write_zeros,
};
use crate::vfs::{TitleVfs, VfsNodeKind, pread_exact};

const WRITER_BUF_CAPACITY: usize = 4 * 1024 * 1024;
const VERIFY_STRIDE: usize = 8;

pub(crate) struct CollectedInput {
    pub(crate) norm_path: String,
    pub(crate) host_path: PathBuf,
    pub(crate) kind: VfsNodeKind,
    pub(crate) attributes: u32,
    pub(crate) size: u64,
}

#[inline]
pub(crate) fn is_cancelled(cancel: Option<&CancelToken>) -> bool {
    cancel.is_some_and(CancelToken::is_cancelled)
}

pub(crate) fn resolve_threads(threads: Option<usize>) -> VfsResult<usize> {
    match threads {
        Some(n) if (1..=MAX_THREADS).contains(&n) => Ok(n),
        Some(n) => Err(VfsError::InvalidFormat(format!(
            "unsupported thread count {n} (expected 1..={MAX_THREADS})"
        ))),
        None => Ok(std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
            .clamp(1, MAX_THREADS)),
    }
}

#[inline]
pub(crate) fn is_all_zero(buf: &[u8]) -> bool {
    let (chunks, remainder) = buf.as_chunks::<8>();
    chunks.iter().all(|c| u64::from_ne_bytes(*c) == 0) && remainder.iter().all(|&b| b == 0)
}

fn read_chunk_slice(
    file: &mut File,
    buf: &mut Vec<u8>,
    chunk_size: usize,
) -> std::io::Result<usize> {
    buf.resize(chunk_size, 0);
    let mut filled = 0usize;
    while filled < chunk_size {
        match file.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    buf.truncate(filled);
    Ok(filled)
}

fn temp_output_path(output_path: &Path) -> PathBuf {
    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);
    let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let file_name = output_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("archive.szvd");
    let temp_name = format!(".{file_name}.part.{pid}.{id}");
    match output_path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(temp_name),
        _ => PathBuf::from(temp_name),
    }
}

struct TempFileGuard {
    path: PathBuf,
    active: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, active: true }
    }

    fn disarm(&mut self) {
        self.active = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.active {
            let _ = fs::remove_file(&self.path);
        }
    }
}

pub(crate) fn collect_input_tree(
    root: &Path,
    cancel: Option<&CancelToken>,
) -> VfsResult<Vec<CollectedInput>> {
    let mut out = Vec::new();
    collect_input_rec(root, "", &mut out, cancel)?;
    out.sort_by(|a, b| a.norm_path.cmp(&b.norm_path));
    Ok(out)
}

fn collect_input_rec(
    dir: &Path,
    prefix: &str,
    out: &mut Vec<CollectedInput>,
    cancel: Option<&CancelToken>,
) -> VfsResult<()> {
    if is_cancelled(cancel) {
        return Err(VfsError::Cancelled);
    }
    let mut entries = Vec::new();
    for res in fs::read_dir(dir)? {
        if is_cancelled(cancel) {
            return Err(VfsError::Cancelled);
        }
        let entry = res?;
        let name = entry
            .file_name()
            .into_string()
            .map_err(|_| VfsError::InvalidPath("non-UTF-8 filename in input dir".to_string()))?;
        let host_path = entry.path();
        let meta = fs::metadata(&host_path)?;
        entries.push((name, host_path, meta));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    for (name, host_path, meta) in entries {
        let norm_path = if prefix.is_empty() {
            name
        } else {
            format!("{prefix}/{name}")
        };
        let norm_path = normalize_path(&norm_path)?;
        let attributes = u32::from(meta.permissions().readonly());
        if meta.is_dir() {
            out.push(CollectedInput {
                norm_path: norm_path.clone(),
                host_path: host_path.clone(),
                kind: VfsNodeKind::Directory,
                attributes,
                size: 0,
            });
            collect_input_rec(&host_path, &norm_path, out, cancel)?;
        } else if meta.is_file() {
            out.push(CollectedInput {
                norm_path,
                host_path,
                kind: VfsNodeKind::File,
                attributes,
                size: meta.len(),
            });
        }
    }
    Ok(())
}

enum PreparedPayload {
    Zero,
    MatchesExpectedBase,
    ParentRef,
    KnownDuplicate {
        raw_buf: Vec<u8>,
    },
    Raw(Vec<u8>),
    Zstd {
        compressed: Vec<u8>,
        raw_buf: Vec<u8>,
    },
}

struct PreparedChunk {
    seq_id: u64,
    raw_len: u32,
    blake3: [u8; 32],
    payload: PreparedPayload,
}

impl PreparedChunk {
    fn take_recycled_buf(&mut self) -> Option<Vec<u8>> {
        match &mut self.payload {
            PreparedPayload::KnownDuplicate { raw_buf }
            | PreparedPayload::Zstd { raw_buf, .. }
            | PreparedPayload::Raw(raw_buf) => Some(std::mem::take(raw_buf)),
            _ => None,
        }
    }
}

fn prepare_chunk<K>(
    seq_id: u64,
    data: Vec<u8>,
    expected_base_hash: Option<[u8; 32]>,
    base: Option<&SzvdReader>,
    is_known_payload: K,
    compressor: &mut zstd::bulk::Compressor<'static>,
    compress_scratch: &mut Vec<u8>,
) -> VfsResult<PreparedChunk>
where
    K: Fn(u32, &[u8; 32]) -> bool,
{
    let raw_len = u32::try_from(data.len())
        .map_err(|_| VfsError::InvalidFormat("chunk length exceeds u32".into()))?;
    let is_zero = is_all_zero(&data);
    let blake3 = *blake3::hash(&data).as_bytes();

    if is_zero {
        return Ok(PreparedChunk {
            seq_id,
            raw_len,
            blake3,
            payload: PreparedPayload::Zero,
        });
    }

    if expected_base_hash == Some(blake3) {
        return Ok(PreparedChunk {
            seq_id,
            raw_len,
            blake3,
            payload: PreparedPayload::MatchesExpectedBase,
        });
    }

    if base.is_some_and(|b| b.has_chunk_hash(&blake3, raw_len)) {
        return Ok(PreparedChunk {
            seq_id,
            raw_len,
            blake3,
            payload: PreparedPayload::ParentRef,
        });
    }

    if is_known_payload(raw_len, &blake3) {
        return Ok(PreparedChunk {
            seq_id,
            raw_len,
            blake3,
            payload: PreparedPayload::KnownDuplicate { raw_buf: data },
        });
    }

    compress_scratch.clear();
    let bound = zstd::zstd_safe::compress_bound(data.len());
    if compress_scratch.capacity() < bound {
        compress_scratch.reserve(bound - compress_scratch.capacity());
    }
    compressor
        .compress_to_buffer(&data, compress_scratch)
        .map_err(|e| VfsError::InvalidFormat(format!("zstd compress failed: {e}")))?;

    if compress_scratch.len() * 100 >= data.len() * RAW_THRESHOLD_PCT {
        Ok(PreparedChunk {
            seq_id,
            raw_len,
            blake3,
            payload: PreparedPayload::Raw(data),
        })
    } else {
        Ok(PreparedChunk {
            seq_id,
            raw_len,
            blake3,
            payload: PreparedPayload::Zstd {
                compressed: compress_scratch.clone(),
                raw_buf: data,
            },
        })
    }
}

enum DeltaFileCandidate {
    /// File cannot match a base entry (or base entry contains `ParentRef`s and needs a hash precheck).
    PackNormal,
    /// File metadata matches `base_entry_idx` and has no `ParentRef`s in `base`.
    StreamMatch { base_entry_idx: usize },
}

fn classify_delta_file(
    base: Option<&SzvdReader>,
    item: &CollectedInput,
    chunk_size: usize,
    cancel: Option<&CancelToken>,
) -> VfsResult<(bool, DeltaFileCandidate)> {
    let Some(base_reader) = base else {
        return Ok((false, DeltaFileCandidate::PackNormal));
    };
    let Some((_, &entry_idx)) = base_reader.active_index.get(&item.norm_path) else {
        return Ok((false, DeltaFileCandidate::PackNormal));
    };
    let base_entry = &base_reader.manifest[entry_idx];
    let expected_chunks = item.size.div_ceil(chunk_size as u64) as usize;
    if base_entry.kind != ManifestKind::File
        || base_entry.path != item.norm_path
        || base_entry.size != item.size
        || base_entry.attributes != item.attributes
        || base_entry.chunk_indices.len() != expected_chunks
    {
        return Ok((false, DeltaFileCandidate::PackNormal));
    }

    if expected_chunks == 0 {
        return Ok((true, DeltaFileCandidate::PackNormal));
    }

    let has_parent_ref = base_entry.chunk_indices.iter().any(|&ci| {
        base_reader
            .chunk_table
            .get(ci as usize)
            .is_some_and(|c| c.kind == ChunkKind::ParentRef)
    });

    if !has_parent_ref {
        return Ok((
            false,
            DeltaFileCandidate::StreamMatch {
                base_entry_idx: entry_idx,
            },
        ));
    }

    // Rare case: `base` itself is a delta container containing `ParentRef` chunks.
    // Perform a bounded-RAM streaming BLAKE3 pre-check without Zstd compression.
    let mut file = File::open(&item.host_path)?;
    let mut buf = Vec::with_capacity(chunk_size);
    let mut chunk_idx = 0usize;
    let mut unchanged = true;
    loop {
        if is_cancelled(cancel) {
            return Err(VfsError::Cancelled);
        }
        let n = read_chunk_slice(&mut file, &mut buf, chunk_size)?;
        if n == 0 {
            break;
        }
        let Some(&base_ci) = base_entry.chunk_indices.get(chunk_idx) else {
            unchanged = false;
            break;
        };
        let Some(base_chunk) = base_reader.chunk_table.get(base_ci as usize) else {
            unchanged = false;
            break;
        };
        let hash = *blake3::hash(&buf).as_bytes();
        if base_chunk.raw_len as usize != n || base_chunk.blake3 != hash {
            unchanged = false;
            break;
        }
        chunk_idx += 1;
    }
    if chunk_idx != base_entry.chunk_indices.len() {
        unchanged = false;
    }
    Ok((unchanged, DeltaFileCandidate::PackNormal))
}

enum FileMatchState {
    UnchangedCandidate {
        base_entry_idx: usize,
        matched_count: usize,
    },
    Modified {
        chunk_indices: Vec<u32>,
    },
}

struct ActiveOutputFile {
    norm_path: String,
    attributes: u32,
    actual_size: u64,
    first_seq_id: u64,
    end_seq_id: Option<u64>,
    match_state: FileMatchState,
}

struct PackWriterState<'a> {
    writer: BufWriter<File>,
    cursor: u64,
    align_4k: bool,
    base: Option<&'a SzvdReader>,
    chunk_table: Vec<ChunkEntry>,
    zero_dedup: HashMap<(u32, [u8; 32]), u32>,
    parent_dedup: HashMap<(u32, [u8; 32]), u32>,
    payload_dedup: HashMap<(u32, [u8; 32]), u32>,
    manifest: Vec<ManifestEntry>,
    progress: ProgressSnapshot,
}

impl<'a> PackWriterState<'a> {
    fn new(
        writer: BufWriter<File>,
        cursor: u64,
        align_4k: bool,
        base: Option<&'a SzvdReader>,
        progress: ProgressSnapshot,
    ) -> Self {
        Self {
            writer,
            cursor,
            align_4k,
            base,
            chunk_table: Vec::new(),
            zero_dedup: HashMap::new(),
            parent_dedup: HashMap::new(),
            payload_dedup: HashMap::new(),
            manifest: Vec::new(),
            progress,
        }
    }

    fn emit_zero(&mut self, raw_len: u32, blake3: [u8; 32]) -> VfsResult<u32> {
        self.progress.zero_chunks += 1;
        if let Some(&existing) = self.zero_dedup.get(&(raw_len, blake3)) {
            self.progress.dedup_chunks += 1;
            return Ok(existing);
        }
        let idx = u32::try_from(self.chunk_table.len())
            .map_err(|_| VfsError::InvalidFormat("chunk count exceeds u32".into()))?;
        self.chunk_table.push(ChunkEntry {
            phys_offset: 0,
            phys_len: 0,
            raw_len,
            kind: ChunkKind::Zero,
            blake3,
        });
        self.zero_dedup.insert((raw_len, blake3), idx);
        Ok(idx)
    }

    fn emit_parent_ref(&mut self, raw_len: u32, blake3: [u8; 32]) -> VfsResult<u32> {
        self.progress.parent_ref_chunks += 1;
        if let Some(&existing) = self.parent_dedup.get(&(raw_len, blake3)) {
            self.progress.dedup_chunks += 1;
            return Ok(existing);
        }
        let idx = u32::try_from(self.chunk_table.len())
            .map_err(|_| VfsError::InvalidFormat("chunk count exceeds u32".into()))?;
        self.chunk_table.push(ChunkEntry {
            phys_offset: 0,
            phys_len: 0,
            raw_len,
            kind: ChunkKind::ParentRef,
            blake3,
        });
        self.parent_dedup.insert((raw_len, blake3), idx);
        Ok(idx)
    }

    fn emit_payload(
        &mut self,
        raw_len: u32,
        blake3: [u8; 32],
        kind: ChunkKind,
        payload_slice: &[u8],
    ) -> VfsResult<u32> {
        if let Some(&existing) = self.payload_dedup.get(&(raw_len, blake3)) {
            self.progress.dedup_chunks += 1;
            return Ok(existing);
        }
        if self.align_4k {
            let pad_len = (4096 - (self.cursor % 4096)) % 4096;
            if pad_len > 0 {
                write_zeros(&mut self.writer, pad_len)?;
                self.cursor += pad_len;
            }
        }
        let phys_offset = self.cursor;
        let phys_len = u32::try_from(payload_slice.len())
            .map_err(|_| VfsError::InvalidFormat("chunk payload exceeds u32".into()))?;
        self.writer.write_all(payload_slice)?;
        self.cursor += u64::from(phys_len);

        let idx = u32::try_from(self.chunk_table.len())
            .map_err(|_| VfsError::InvalidFormat("chunk count exceeds u32".into()))?;
        self.chunk_table.push(ChunkEntry {
            phys_offset,
            phys_len,
            raw_len,
            kind,
            blake3,
        });
        self.payload_dedup.insert((raw_len, blake3), idx);
        Ok(idx)
    }

    fn emit_prepared_chunk(
        &mut self,
        chunk: &PreparedChunk,
        known_payloads: Option<&RwLock<HashSet<(u32, [u8; 32])>>>,
    ) -> VfsResult<u32> {
        match &chunk.payload {
            PreparedPayload::Zero => self.emit_zero(chunk.raw_len, chunk.blake3),
            PreparedPayload::MatchesExpectedBase | PreparedPayload::ParentRef => {
                self.emit_parent_ref(chunk.raw_len, chunk.blake3)
            }
            PreparedPayload::KnownDuplicate { .. } => {
                if let Some(&existing) = self.payload_dedup.get(&(chunk.raw_len, chunk.blake3)) {
                    self.progress.dedup_chunks += 1;
                    Ok(existing)
                } else {
                    Err(VfsError::InvalidFormat(
                        "known duplicate payload missing from dedup table".into(),
                    ))
                }
            }
            PreparedPayload::Raw(bytes) => {
                let is_new = !self
                    .payload_dedup
                    .contains_key(&(chunk.raw_len, chunk.blake3));
                let idx = self.emit_payload(chunk.raw_len, chunk.blake3, ChunkKind::Raw, bytes)?;
                if is_new && let Some(known) = known_payloads {
                    known.write().unwrap().insert((chunk.raw_len, chunk.blake3));
                }
                Ok(idx)
            }
            PreparedPayload::Zstd { compressed, .. } => {
                let is_new = !self
                    .payload_dedup
                    .contains_key(&(chunk.raw_len, chunk.blake3));
                let idx =
                    self.emit_payload(chunk.raw_len, chunk.blake3, ChunkKind::Zstd, compressed)?;
                if is_new && let Some(known) = known_payloads {
                    known.write().unwrap().insert((chunk.raw_len, chunk.blake3));
                }
                Ok(idx)
            }
        }
    }

    fn flush_matched_prefix(
        &mut self,
        base_entry_idx: usize,
        matched_count: usize,
    ) -> VfsResult<Vec<u32>> {
        let base_reader = self
            .base
            .expect("base reader must be present for matched prefix");
        let base_entry = &base_reader.manifest[base_entry_idx];
        let mut indices = Vec::with_capacity(base_entry.chunk_indices.len());
        for &ci in &base_entry.chunk_indices[..matched_count] {
            let base_chunk = base_reader.chunk_table[ci as usize];
            let idx = if base_chunk.kind == ChunkKind::Zero {
                self.emit_zero(base_chunk.raw_len, base_chunk.blake3)?
            } else {
                self.emit_parent_ref(base_chunk.raw_len, base_chunk.blake3)?
            };
            indices.push(idx);
        }
        Ok(indices)
    }

    fn process_file_chunk(
        &mut self,
        active: &mut ActiveOutputFile,
        chunk: &PreparedChunk,
        known_payloads: Option<&RwLock<HashSet<(u32, [u8; 32])>>>,
    ) -> VfsResult<()> {
        active.actual_size += u64::from(chunk.raw_len);
        self.progress.bytes_done += u64::from(chunk.raw_len);
        self.progress.chunks_done += 1;

        match &mut active.match_state {
            FileMatchState::UnchangedCandidate {
                base_entry_idx,
                matched_count,
            } => {
                let base_idx = *base_entry_idx;
                let count = *matched_count;
                let base_reader = self.base.expect("base reader present");
                let base_entry = &base_reader.manifest[base_idx];
                let matches = base_entry
                    .chunk_indices
                    .get(count)
                    .and_then(|&ci| base_reader.chunk_table.get(ci as usize))
                    .is_some_and(|bc| bc.raw_len == chunk.raw_len && bc.blake3 == chunk.blake3);

                if matches {
                    *matched_count = count + 1;
                } else {
                    let mut chunk_indices = self.flush_matched_prefix(base_idx, count)?;
                    let idx = self.emit_prepared_chunk(chunk, known_payloads)?;
                    chunk_indices.push(idx);
                    active.match_state = FileMatchState::Modified { chunk_indices };
                }
            }
            FileMatchState::Modified { chunk_indices } => {
                let idx = self.emit_prepared_chunk(chunk, known_payloads)?;
                chunk_indices.push(idx);
            }
        }
        self.progress.written_bytes = self.cursor;
        Ok(())
    }

    fn finish_file(&mut self, active: ActiveOutputFile) -> VfsResult<()> {
        self.progress.files_done += 1;
        match active.match_state {
            FileMatchState::UnchangedCandidate {
                base_entry_idx,
                matched_count,
            } => {
                let base_reader = self.base.expect("base reader present");
                let base_entry = &base_reader.manifest[base_entry_idx];
                if matched_count == base_entry.chunk_indices.len()
                    && active.actual_size == base_entry.size
                {
                    return Ok(());
                }
                let chunk_indices = self.flush_matched_prefix(base_entry_idx, matched_count)?;
                self.manifest.push(ManifestEntry {
                    kind: ManifestKind::File,
                    attributes: active.attributes,
                    size: active.actual_size,
                    path: active.norm_path,
                    chunk_indices,
                });
            }
            FileMatchState::Modified { chunk_indices } => {
                self.manifest.push(ManifestEntry {
                    kind: ManifestKind::File,
                    attributes: active.attributes,
                    size: active.actual_size,
                    path: active.norm_path,
                    chunk_indices,
                });
            }
        }
        self.progress.written_bytes = self.cursor;
        Ok(())
    }
}

struct ChunkTask {
    seq_id: u64,
    data: Vec<u8>,
    expected_base_hash: Option<[u8; 32]>,
}

struct WorkQueue {
    tasks: VecDeque<ChunkTask>,
    closed: bool,
}

enum WriterMsg {
    FileStart {
        norm_path: String,
        attributes: u32,
        first_seq_id: u64,
        candidate_base_entry: Option<usize>,
    },
    FileEnd {
        end_seq_id: u64,
    },
    ArchiveEnd,
    Chunk(PreparedChunk),
    WorkerOrReaderError,
}

#[allow(clippy::too_many_arguments)]
fn run_single_threaded_pack<F>(
    files: &[CollectedInput],
    chunk_size: usize,
    options: SzvdOptions,
    base: Option<&SzvdReader>,
    cancel: Option<&CancelToken>,
    state: &mut PackWriterState<'_>,
    on_progress: &mut F,
) -> VfsResult<()>
where
    F: FnMut(&ProgressSnapshot),
{
    let mut compressor = zstd::bulk::Compressor::new(options.zstd_level)
        .map_err(|e| VfsError::InvalidFormat(format!("zstd compressor init failed: {e}")))?;
    let mut compress_scratch = Vec::with_capacity(zstd::zstd_safe::compress_bound(chunk_size));
    let mut raw_buf = Vec::with_capacity(chunk_size);
    let mut seq_id = 0u64;

    for item in files {
        if is_cancelled(cancel) {
            return Err(VfsError::Cancelled);
        }

        let (unchanged_precheck, candidate) = classify_delta_file(base, item, chunk_size, cancel)?;
        if unchanged_precheck {
            let skipped_chunks = item.size.div_ceil(chunk_size as u64);
            state.progress.files_done += 1;
            state.progress.bytes_done += item.size;
            state.progress.chunks_done += skipped_chunks;
            on_progress(&state.progress);
            continue;
        }

        let match_state = match candidate {
            DeltaFileCandidate::PackNormal => FileMatchState::Modified {
                chunk_indices: Vec::with_capacity(item.size.div_ceil(chunk_size as u64) as usize),
            },
            DeltaFileCandidate::StreamMatch { base_entry_idx } => {
                FileMatchState::UnchangedCandidate {
                    base_entry_idx,
                    matched_count: 0,
                }
            }
        };

        let mut active = ActiveOutputFile {
            norm_path: item.norm_path.clone(),
            attributes: item.attributes,
            actual_size: 0,
            first_seq_id: seq_id,
            end_seq_id: None,
            match_state,
        };

        let base_entry_chunks = match &active.match_state {
            FileMatchState::UnchangedCandidate { base_entry_idx, .. } => {
                Some(&base.expect("base present").manifest[*base_entry_idx].chunk_indices)
            }
            FileMatchState::Modified { .. } => None,
        };

        let mut file = File::open(&item.host_path)?;
        let mut local_chunk_idx = 0usize;
        loop {
            if is_cancelled(cancel) {
                return Err(VfsError::Cancelled);
            }
            let n = read_chunk_slice(&mut file, &mut raw_buf, chunk_size)?;
            if n == 0 {
                break;
            }
            let expected_base_hash = base_entry_chunks
                .and_then(|indices| indices.get(local_chunk_idx))
                .and_then(|&ci| base.expect("base present").chunk_table.get(ci as usize))
                .filter(|bc| bc.raw_len as usize == n)
                .map(|bc| bc.blake3);

            let chunk_vec = std::mem::take(&mut raw_buf);
            let mut prepared = prepare_chunk(
                seq_id,
                chunk_vec,
                expected_base_hash,
                base,
                |len, hash| state.payload_dedup.contains_key(&(len, *hash)),
                &mut compressor,
                &mut compress_scratch,
            )?;
            state.process_file_chunk(&mut active, &prepared, None)?;
            if let Some(recycled) = prepared.take_recycled_buf() {
                raw_buf = recycled;
            }
            seq_id += 1;
            local_chunk_idx += 1;
            on_progress(&state.progress);
        }

        active.end_seq_id = Some(seq_id);
        state.finish_file(active)?;
        on_progress(&state.progress);
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_multi_threaded_pack<F>(
    files: &[CollectedInput],
    chunk_size: usize,
    options: SzvdOptions,
    threads: usize,
    base: Option<&SzvdReader>,
    cancel: Option<&CancelToken>,
    state: &mut PackWriterState<'_>,
    on_progress: &mut F,
) -> VfsResult<()>
where
    F: FnMut(&ProgressSnapshot),
{
    let max_in_flight = (threads * 4).clamp(4, 64);
    let abort = AtomicBool::new(false);
    let first_err: Mutex<Option<VfsError>> = Mutex::new(None);
    let known_payloads: RwLock<HashSet<(u32, [u8; 32])>> = RwLock::new(HashSet::new());
    let queue_pair = (
        Mutex::new(WorkQueue {
            tasks: VecDeque::with_capacity(max_in_flight),
            closed: false,
        }),
        Condvar::new(),
    );

    let (writer_tx, writer_rx) = mpsc::channel::<WriterMsg>();
    let (free_buf_tx, free_buf_rx) = mpsc::channel::<Vec<u8>>();
    for _ in 0..max_in_flight {
        let _ = free_buf_tx.send(Vec::new());
    }

    let record_error = |err: VfsError| {
        let mut guard = first_err.lock().unwrap();
        if guard.is_none() {
            *guard = Some(err);
        }
        abort.store(true, Ordering::Release);
        {
            let mut q = queue_pair.0.lock().unwrap();
            q.closed = true;
            queue_pair.1.notify_all();
        }
        let _ = writer_tx.send(WriterMsg::WorkerOrReaderError);
    };

    let reader_skipped_stats = Mutex::new((0u64, 0u64, 0u64));

    std::thread::scope(|scope| {
        // Spawn persistent workers once for the entire pack operation.
        for _ in 0..threads {
            let q_pair = &queue_pair;
            let abort_ref = &abort;
            let known_ref = &known_payloads;
            let w_tx = writer_tx.clone();
            let err_fn = &record_error;
            scope.spawn(move || {
                let mut compressor = match zstd::bulk::Compressor::new(options.zstd_level) {
                    Ok(c) => c,
                    Err(e) => {
                        err_fn(VfsError::InvalidFormat(format!(
                            "zstd compressor init failed: {e}"
                        )));
                        return;
                    }
                };
                let mut compress_scratch =
                    Vec::with_capacity(zstd::zstd_safe::compress_bound(chunk_size));

                loop {
                    if abort_ref.load(Ordering::Acquire) || is_cancelled(cancel) {
                        if is_cancelled(cancel) {
                            err_fn(VfsError::Cancelled);
                        }
                        return;
                    }

                    let task = {
                        let (lock, cvar) = q_pair;
                        let mut q = lock.lock().unwrap();
                        while q.tasks.is_empty() && !q.closed && !abort_ref.load(Ordering::Acquire)
                        {
                            q = cvar.wait(q).unwrap();
                        }
                        if abort_ref.load(Ordering::Acquire) {
                            return;
                        }
                        match q.tasks.pop_front() {
                            Some(t) => t,
                            None => return,
                        }
                    };

                    match prepare_chunk(
                        task.seq_id,
                        task.data,
                        task.expected_base_hash,
                        base,
                        |len, hash| known_ref.read().unwrap().contains(&(len, *hash)),
                        &mut compressor,
                        &mut compress_scratch,
                    ) {
                        Ok(prepared) => {
                            if w_tx.send(WriterMsg::Chunk(prepared)).is_err() {
                                return;
                            }
                        }
                        Err(e) => {
                            err_fn(e);
                            return;
                        }
                    }
                }
            });
        }

        // Spawn reader thread.
        {
            let q_pair = &queue_pair;
            let abort_ref = &abort;
            let w_tx = writer_tx.clone();
            let err_fn = &record_error;
            let skipped_ref = &reader_skipped_stats;
            scope.spawn(move || {
                let mut seq_id = 0u64;
                let mut pending_buf: Option<Vec<u8>> = None;

                for item in files {
                    if abort_ref.load(Ordering::Acquire) || is_cancelled(cancel) {
                        if is_cancelled(cancel) {
                            err_fn(VfsError::Cancelled);
                        }
                        return;
                    }

                    let (unchanged_precheck, candidate) =
                        match classify_delta_file(base, item, chunk_size, cancel) {
                            Ok(res) => res,
                            Err(e) => {
                                err_fn(e);
                                return;
                            }
                        };

                    if unchanged_precheck {
                        let skipped_chunks = item.size.div_ceil(chunk_size as u64);
                        let mut s = skipped_ref.lock().unwrap();
                        s.0 += 1;
                        s.1 += item.size;
                        s.2 += skipped_chunks;
                        continue;
                    }

                    let candidate_base_entry = match candidate {
                        DeltaFileCandidate::PackNormal => None,
                        DeltaFileCandidate::StreamMatch { base_entry_idx } => Some(base_entry_idx),
                    };

                    if w_tx
                        .send(WriterMsg::FileStart {
                            norm_path: item.norm_path.clone(),
                            attributes: item.attributes,
                            first_seq_id: seq_id,
                            candidate_base_entry,
                        })
                        .is_err()
                    {
                        return;
                    }

                    let base_entry_chunks = candidate_base_entry
                        .map(|idx| &base.expect("base present").manifest[idx].chunk_indices);

                    let mut file = match File::open(&item.host_path) {
                        Ok(f) => f,
                        Err(e) => {
                            err_fn(VfsError::Io(e));
                            return;
                        }
                    };
                    let mut local_chunk_idx = 0usize;

                    loop {
                        if abort_ref.load(Ordering::Acquire) || is_cancelled(cancel) {
                            if is_cancelled(cancel) {
                                err_fn(VfsError::Cancelled);
                            }
                            return;
                        }

                        let mut buf = match pending_buf.take() {
                            Some(b) => b,
                            None => match free_buf_rx.recv() {
                                Ok(b) => b,
                                Err(_) => return,
                            },
                        };

                        let n = match read_chunk_slice(&mut file, &mut buf, chunk_size) {
                            Ok(n) => n,
                            Err(e) => {
                                err_fn(VfsError::Io(e));
                                return;
                            }
                        };

                        if n == 0 {
                            pending_buf = Some(buf);
                            break;
                        }

                        let expected_base_hash = base_entry_chunks
                            .and_then(|indices| indices.get(local_chunk_idx))
                            .and_then(|&ci| {
                                base.expect("base present").chunk_table.get(ci as usize)
                            })
                            .filter(|bc| bc.raw_len as usize == n)
                            .map(|bc| bc.blake3);

                        {
                            let (lock, cvar) = q_pair;
                            let mut q = lock.lock().unwrap();
                            if q.closed || abort_ref.load(Ordering::Acquire) {
                                return;
                            }
                            q.tasks.push_back(ChunkTask {
                                seq_id,
                                data: buf,
                                expected_base_hash,
                            });
                            cvar.notify_one();
                        }

                        seq_id += 1;
                        local_chunk_idx += 1;
                    }

                    if w_tx
                        .send(WriterMsg::FileEnd { end_seq_id: seq_id })
                        .is_err()
                    {
                        return;
                    }
                }

                {
                    let (lock, cvar) = q_pair;
                    let mut q = lock.lock().unwrap();
                    q.closed = true;
                    cvar.notify_all();
                }
                let _ = w_tx.send(WriterMsg::ArchiveEnd);
            });
        }

        // Reader & workers hold clones of writer_tx; record_error sends WorkerOrReaderError.

        let mut pending_files: VecDeque<ActiveOutputFile> = VecDeque::new();
        let mut active_file: Option<ActiveOutputFile> = None;
        let mut pending_chunks: BTreeMap<u64, PreparedChunk> = BTreeMap::new();
        let mut next_seq_id = 0u64;
        let mut archive_end = false;

        'writer_loop: loop {
            if is_cancelled(cancel) {
                abort.store(true, Ordering::Release);
                let mut q = queue_pair.0.lock().unwrap();
                q.closed = true;
                queue_pair.1.notify_all();
                break 'writer_loop;
            }
            if abort.load(Ordering::Acquire) {
                break 'writer_loop;
            }

            if active_file.is_none() {
                active_file = pending_files.pop_front();
            }

            if let Some(ref mut active) = active_file {
                let mut progressed = false;
                while active.end_seq_id.is_none_or(|end| next_seq_id < end) {
                    let Some(mut chunk) = pending_chunks.remove(&next_seq_id) else {
                        break;
                    };
                    if let Err(e) = state.process_file_chunk(active, &chunk, Some(&known_payloads))
                    {
                        let mut guard = first_err.lock().unwrap();
                        if guard.is_none() {
                            *guard = Some(e);
                        }
                        abort.store(true, Ordering::Release);
                        let mut q = queue_pair.0.lock().unwrap();
                        q.closed = true;
                        queue_pair.1.notify_all();
                        break 'writer_loop;
                    }
                    let recycled = chunk.take_recycled_buf().unwrap_or_default();
                    let _ = free_buf_tx.send(recycled);
                    next_seq_id += 1;
                    progressed = true;
                }
                if progressed {
                    on_progress(&state.progress);
                }

                if active.end_seq_id == Some(next_seq_id) {
                    let finished = active_file.take().unwrap();
                    if let Err(e) = state.finish_file(finished) {
                        let mut guard = first_err.lock().unwrap();
                        if guard.is_none() {
                            *guard = Some(e);
                        }
                        abort.store(true, Ordering::Release);
                        let mut q = queue_pair.0.lock().unwrap();
                        q.closed = true;
                        queue_pair.1.notify_all();
                        break 'writer_loop;
                    }
                    on_progress(&state.progress);
                    continue 'writer_loop;
                }
            }

            if active_file.is_none() && pending_files.is_empty() && archive_end {
                break 'writer_loop;
            }

            match writer_rx.recv() {
                Ok(WriterMsg::FileStart {
                    norm_path,
                    attributes,
                    first_seq_id,
                    candidate_base_entry,
                }) => {
                    let match_state = match candidate_base_entry {
                        Some(base_entry_idx) => FileMatchState::UnchangedCandidate {
                            base_entry_idx,
                            matched_count: 0,
                        },
                        None => FileMatchState::Modified {
                            chunk_indices: Vec::new(),
                        },
                    };
                    pending_files.push_back(ActiveOutputFile {
                        norm_path,
                        attributes,
                        actual_size: 0,
                        first_seq_id,
                        end_seq_id: None,
                        match_state,
                    });
                }
                Ok(WriterMsg::FileEnd { end_seq_id }) => {
                    if let Some(active) = active_file.as_mut()
                        && active.end_seq_id.is_none()
                    {
                        debug_assert!(end_seq_id >= active.first_seq_id);
                        active.end_seq_id = Some(end_seq_id);
                    } else if let Some(back) = pending_files.back_mut() {
                        debug_assert!(end_seq_id >= back.first_seq_id);
                        back.end_seq_id = Some(end_seq_id);
                    }
                }
                Ok(WriterMsg::ArchiveEnd) => {
                    archive_end = true;
                }
                Ok(WriterMsg::Chunk(res)) => {
                    pending_chunks.insert(res.seq_id, res);
                }
                Ok(WriterMsg::WorkerOrReaderError) | Err(_) => {
                    break 'writer_loop;
                }
            }
        }

        // Drop free_buf_tx so reader unblocks immediately if aborted.
        drop(free_buf_tx);
    });

    if is_cancelled(cancel) {
        return Err(VfsError::Cancelled);
    }
    if let Some(err) = first_err.into_inner().unwrap() {
        return Err(err);
    }

    let (skipped_files, skipped_bytes, skipped_chunks) = *reader_skipped_stats.lock().unwrap();
    if skipped_files > 0 {
        state.progress.files_done += skipped_files;
        state.progress.bytes_done += skipped_bytes;
        state.progress.chunks_done += skipped_chunks;
        on_progress(&state.progress);
    }

    Ok(())
}

pub(crate) fn write_container_with_progress<F>(
    input_dir: &Path,
    output_path: &Path,
    options: SzvdOptions,
    base: Option<&SzvdReader>,
    cancel: Option<&CancelToken>,
    mut on_progress: F,
) -> VfsResult<SzvdInfo>
where
    F: FnMut(&ProgressSnapshot),
{
    options.validate()?;
    let threads = resolve_threads(options.threads)?;
    if is_cancelled(cancel) {
        return Err(VfsError::Cancelled);
    }

    let meta = fs::metadata(input_dir)?;
    if !meta.is_dir() {
        return Err(VfsError::KindMismatch {
            path: input_dir.display().to_string(),
            expected: "directory",
        });
    }

    if let Some(parent) = output_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    on_progress(&ProgressSnapshot {
        phase: ProgressPhase::Scanning,
        ..ProgressSnapshot::default()
    });

    let collected = collect_input_tree(input_dir, cancel)?;
    let chunk_size = options.chunk_size();

    let mut files_total = 0u64;
    let mut bytes_total = 0u64;
    let mut chunks_total = 0u64;
    for item in &collected {
        if item.kind == VfsNodeKind::File {
            files_total += 1;
            bytes_total += item.size;
            chunks_total += item.size.div_ceil(chunk_size as u64);
        }
    }

    let mut flags = 0u16;
    if options.has_merkle {
        flags |= FLAG_HAS_MERKLE;
    }
    if options.align_4k {
        flags |= FLAG_ALIGN_4K;
    }
    let parent_root_hash = if let Some(base_reader) = base {
        flags |= FLAG_DELTA_LAYER;
        base_reader.footer.root_hash
    } else {
        [0u8; 32]
    };

    // Track visited normalized paths (exact and lowercase) for delta whiteouts,
    // and partition directories vs files cleanly.
    let mut present_paths: BTreeSet<String> = BTreeSet::new();
    let mut present_lower: BTreeSet<String> = BTreeSet::new();
    let mut files: Vec<CollectedInput> = Vec::new();
    let mut initial_manifest: Vec<ManifestEntry> = Vec::new();

    for item in collected {
        present_paths.insert(item.norm_path.clone());
        present_lower.insert(item.norm_path.to_lowercase());
        match item.kind {
            VfsNodeKind::Directory => {
                if let Some(base_reader) = base
                    && let Ok(base_meta) = base_reader.stat(&item.norm_path)
                    && base_meta.kind == VfsNodeKind::Directory
                    && base_meta.attributes == item.attributes
                {
                    continue;
                }
                initial_manifest.push(ManifestEntry {
                    kind: ManifestKind::Directory,
                    attributes: item.attributes,
                    size: 0,
                    path: item.norm_path,
                    chunk_indices: Vec::new(),
                });
            }
            VfsNodeKind::File => files.push(item),
        }
    }

    // Declare `tmp_guard` BEFORE `file`/`writer` so the OS file handle is closed before cleanup.
    let tmp_path = temp_output_path(output_path);
    let mut tmp_guard = TempFileGuard::new(tmp_path.clone());

    let file = File::create(&tmp_path)?;
    let mut writer = BufWriter::with_capacity(WRITER_BUF_CAPACITY, file);

    let header_bytes = encode_header(flags, options.chunk_shift, parent_root_hash);
    writer.write_all(&header_bytes)?;
    let mut cursor: u64 = HEADER_SIZE as u64;
    if options.align_4k {
        let pad_len = (4096 - (cursor % 4096)) % 4096;
        if pad_len > 0 {
            write_zeros(&mut writer, pad_len)?;
            cursor += pad_len;
        }
    }

    let initial_progress = ProgressSnapshot {
        phase: ProgressPhase::Packing,
        files_done: 0,
        files_total,
        bytes_done: 0,
        bytes_total,
        chunks_done: 0,
        chunks_total,
        written_bytes: cursor,
        zero_chunks: 0,
        dedup_chunks: 0,
        parent_ref_chunks: 0,
    };
    on_progress(&initial_progress);

    let mut state = PackWriterState::new(writer, cursor, options.align_4k, base, initial_progress);
    state.manifest = initial_manifest;

    if threads <= 1 || files.is_empty() {
        run_single_threaded_pack(
            &files,
            chunk_size,
            options,
            base,
            cancel,
            &mut state,
            &mut on_progress,
        )?;
    } else {
        run_multi_threaded_pack(
            &files,
            chunk_size,
            options,
            threads,
            base,
            cancel,
            &mut state,
            &mut on_progress,
        )?;
    }

    if is_cancelled(cancel) {
        return Err(VfsError::Cancelled);
    }

    state.progress.phase = ProgressPhase::Finalizing;
    on_progress(&state.progress);

    if let Some(base_reader) = base {
        for entry in &base_reader.manifest {
            if entry.kind == ManifestKind::Whiteout {
                continue;
            }
            let lower = entry.path.to_lowercase();
            if !present_paths.contains(&entry.path) && !present_lower.contains(&lower) {
                state.manifest.push(ManifestEntry {
                    kind: ManifestKind::Whiteout,
                    attributes: 0,
                    size: 0,
                    path: entry.path.clone(),
                    chunk_indices: Vec::new(),
                });
            }
        }
    }

    state.manifest.sort_by(|a, b| {
        a.path
            .cmp(&b.path)
            .then_with(|| (a.kind as u8).cmp(&(b.kind as u8)))
    });

    let chunk_table_raw = encode_chunk_table(&state.chunk_table)?;
    let chunk_table_bytes = zstd::bulk::compress(&chunk_table_raw, options.zstd_level)
        .map_err(|e| VfsError::InvalidFormat(format!("zstd chunk table failed: {e}")))?;

    let manifest_raw = encode_manifest(&state.manifest)?;
    let manifest_bytes = zstd::bulk::compress(&manifest_raw, options.zstd_level)
        .map_err(|e| VfsError::InvalidFormat(format!("zstd manifest failed: {e}")))?;

    let merkle_bytes = if options.has_merkle {
        encode_merkle_section(&state.chunk_table)
    } else {
        Vec::new()
    };

    let chunk_table_offset = state.cursor;
    let chunk_table_len = chunk_table_bytes.len() as u64;
    state.writer.write_all(&chunk_table_bytes)?;
    state.cursor += chunk_table_len;

    let manifest_offset = state.cursor;
    let manifest_len = manifest_bytes.len() as u64;
    state.writer.write_all(&manifest_bytes)?;
    state.cursor += manifest_len;

    let (merkle_offset, merkle_len) = if options.has_merkle {
        let off = state.cursor;
        let len = merkle_bytes.len() as u64;
        state.writer.write_all(&merkle_bytes)?;
        state.cursor += len;
        (off, len)
    } else {
        (0, 0)
    };

    let mut root_hasher = blake3::Hasher::new();
    root_hasher.update(&chunk_table_bytes);
    root_hasher.update(&manifest_bytes);
    root_hasher.update(&merkle_bytes);
    let root_hash = *root_hasher.finalize().as_bytes();

    let footer_bytes = encode_footer(&ParsedFooter {
        manifest_offset,
        manifest_len,
        chunk_table_offset,
        chunk_table_len,
        merkle_offset,
        merkle_len,
        root_hash,
    });
    state.writer.write_all(&footer_bytes)?;
    state.cursor += FOOTER_SIZE as u64;
    state.writer.flush()?;

    let out_file = state.writer.into_inner().map_err(|e| e.into_error())?;
    out_file.sync_all()?;
    drop(out_file);

    if is_cancelled(cancel) {
        return Err(VfsError::Cancelled);
    }

    if output_path.exists() {
        let _ = fs::remove_file(output_path);
    }
    fs::rename(&tmp_path, output_path)?;
    tmp_guard.disarm();

    state.progress.files_done = state.progress.files_total;
    state.progress.bytes_done = state.progress.bytes_total;
    state.progress.chunks_done = state.progress.chunks_total;
    state.progress.written_bytes = state.cursor;
    on_progress(&state.progress);

    Ok(build_info(
        flags,
        options.chunk_shift,
        parent_root_hash,
        root_hash,
        &state.chunk_table,
        &state.manifest,
        state.cursor,
    ))
}

fn verify_one_chunk(
    reader: &SzvdReader,
    chunk: &ChunkEntry,
    base: Option<&SzvdReader>,
    decompressor: &mut zstd::bulk::Decompressor<'static>,
    compressed_buf: &mut Vec<u8>,
    raw_buf: &mut Vec<u8>,
) -> VfsResult<()> {
    match chunk.kind {
        ChunkKind::ParentRef => {
            let base_reader = base.ok_or_else(|| {
                VfsError::InvalidFormat("delta verification requires --base container".into())
            })?;
            if !base_reader.has_chunk_hash(&chunk.blake3, chunk.raw_len) {
                return Err(VfsError::IntegrityMismatch(
                    "ParentRef chunk missing from base container".into(),
                ));
            }
            Ok(())
        }
        ChunkKind::Zero => {
            raw_buf.resize(chunk.raw_len as usize, 0);
            raw_buf.fill(0);
            let digest = *blake3::hash(raw_buf).as_bytes();
            if digest != chunk.blake3 {
                return Err(VfsError::IntegrityMismatch(
                    "zero chunk BLAKE3 digest mismatch".into(),
                ));
            }
            Ok(())
        }
        ChunkKind::Raw => {
            raw_buf.resize(chunk.raw_len as usize, 0);
            pread_exact(&reader.file, chunk.phys_offset, raw_buf)?;
            let digest = *blake3::hash(raw_buf).as_bytes();
            if digest != chunk.blake3 {
                return Err(VfsError::IntegrityMismatch(format!(
                    "raw chunk BLAKE3 mismatch at offset {:#x}",
                    chunk.phys_offset
                )));
            }
            Ok(())
        }
        ChunkKind::Zstd => {
            compressed_buf.resize(chunk.phys_len as usize, 0);
            pread_exact(&reader.file, chunk.phys_offset, compressed_buf)?;
            raw_buf.resize(chunk.raw_len as usize, 0);
            let decompressed_len = decompressor
                .decompress_to_buffer(compressed_buf, &mut raw_buf[..])
                .map_err(|e| {
                    VfsError::IntegrityMismatch(format!(
                        "corrupt zstd chunk at offset {:#x}: {e}",
                        chunk.phys_offset
                    ))
                })?;
            if decompressed_len != chunk.raw_len as usize {
                return Err(VfsError::IntegrityMismatch(format!(
                    "zstd chunk length mismatch at offset {:#x}: got {decompressed_len}, expected {}",
                    chunk.phys_offset, chunk.raw_len
                )));
            }
            let digest = *blake3::hash(&raw_buf[..decompressed_len]).as_bytes();
            if digest != chunk.blake3 {
                return Err(VfsError::IntegrityMismatch(format!(
                    "zstd chunk BLAKE3 mismatch at offset {:#x}",
                    chunk.phys_offset
                )));
            }
            Ok(())
        }
    }
}

pub(crate) fn verify_chunks_parallel<F>(
    reader: &SzvdReader,
    base: Option<&SzvdReader>,
    threads: usize,
    cancel: Option<&CancelToken>,
    initial: ProgressSnapshot,
    mut on_progress: F,
) -> VfsResult<()>
where
    F: FnMut(&ProgressSnapshot),
{
    let total_chunks = reader.chunk_table.len();
    let chunk_size = 1usize << reader.header.chunk_shift;
    let mut progress = initial;
    on_progress(&progress);

    if total_chunks == 0 {
        return Ok(());
    }

    if threads <= 1 || total_chunks <= 1 {
        let mut decompressor = zstd::bulk::Decompressor::new()
            .map_err(|e| VfsError::InvalidFormat(format!("zstd decompressor init failed: {e}")))?;
        let mut compressed_buf = Vec::with_capacity(chunk_size);
        let mut raw_buf = Vec::with_capacity(chunk_size);

        for (i, chunk) in reader.chunk_table.iter().enumerate() {
            if is_cancelled(cancel) {
                return Err(VfsError::Cancelled);
            }
            verify_one_chunk(
                reader,
                chunk,
                base,
                &mut decompressor,
                &mut compressed_buf,
                &mut raw_buf,
            )?;
            progress.chunks_done += 1;
            progress.bytes_done += u64::from(chunk.raw_len);
            if i % VERIFY_STRIDE == VERIFY_STRIDE - 1 || i + 1 == total_chunks {
                on_progress(&progress);
            }
        }
        return Ok(());
    }

    let worker_count = threads.min(total_chunks);
    let next_idx = AtomicUsize::new(0);
    let abort = AtomicBool::new(false);
    let first_err: Mutex<Option<VfsError>> = Mutex::new(None);
    let (tx, rx) = mpsc::channel::<(u64, u64)>();

    std::thread::scope(|scope| {
        for _ in 0..worker_count {
            let next_ref = &next_idx;
            let abort_ref = &abort;
            let err_ref = &first_err;
            let worker_tx = tx.clone();
            scope.spawn(move || {
                let mut decompressor = match zstd::bulk::Decompressor::new() {
                    Ok(d) => d,
                    Err(e) => {
                        let mut g = err_ref.lock().unwrap();
                        if g.is_none() {
                            *g = Some(VfsError::InvalidFormat(format!(
                                "zstd decompressor init failed: {e}"
                            )));
                        }
                        abort_ref.store(true, Ordering::Release);
                        return;
                    }
                };
                let mut compressed_buf = Vec::with_capacity(chunk_size);
                let mut raw_buf = Vec::with_capacity(chunk_size);

                loop {
                    if abort_ref.load(Ordering::Acquire) || is_cancelled(cancel) {
                        if is_cancelled(cancel) {
                            let mut g = err_ref.lock().unwrap();
                            if g.is_none() {
                                *g = Some(VfsError::Cancelled);
                            }
                            abort_ref.store(true, Ordering::Release);
                        }
                        return;
                    }

                    let start = next_ref.fetch_add(VERIFY_STRIDE, Ordering::Relaxed);
                    if start >= total_chunks {
                        return;
                    }
                    let end = (start + VERIFY_STRIDE).min(total_chunks);
                    let mut stride_chunks = 0u64;
                    let mut stride_bytes = 0u64;

                    for chunk in &reader.chunk_table[start..end] {
                        if abort_ref.load(Ordering::Acquire) || is_cancelled(cancel) {
                            if is_cancelled(cancel) {
                                let mut g = err_ref.lock().unwrap();
                                if g.is_none() {
                                    *g = Some(VfsError::Cancelled);
                                }
                                abort_ref.store(true, Ordering::Release);
                            }
                            return;
                        }

                        if let Err(e) = verify_one_chunk(
                            reader,
                            chunk,
                            base,
                            &mut decompressor,
                            &mut compressed_buf,
                            &mut raw_buf,
                        ) {
                            let mut g = err_ref.lock().unwrap();
                            if g.is_none() {
                                *g = Some(e);
                            }
                            abort_ref.store(true, Ordering::Release);
                            return;
                        }
                        stride_chunks += 1;
                        stride_bytes += u64::from(chunk.raw_len);
                    }

                    if worker_tx.send((stride_chunks, stride_bytes)).is_err() {
                        return;
                    }
                }
            });
        }

        drop(tx);
        while let Ok((dc, db)) = rx.recv() {
            if is_cancelled(cancel) {
                abort.store(true, Ordering::Release);
                break;
            }
            progress.chunks_done += dc;
            progress.bytes_done += db;
            on_progress(&progress);
        }
    });

    if is_cancelled(cancel) {
        return Err(VfsError::Cancelled);
    }
    if let Some(err) = first_err.into_inner().unwrap() {
        return Err(err);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepare_chunk_skips_zstd_when_payload_already_known() {
        let mut compressor = zstd::bulk::Compressor::new(3).unwrap();
        let mut scratch = Vec::new();
        let data = vec![0x5Au8; 64 * 1024];

        // Pass 1: unknown -> runs Zstd compression.
        let first = prepare_chunk(
            0,
            data.clone(),
            None,
            None,
            |_, _| false,
            &mut compressor,
            &mut scratch,
        )
        .unwrap();
        assert!(matches!(first.payload, PreparedPayload::Zstd { .. }));

        // Pass 2: known -> skips Zstd compression completely and preserves buffer for recycling.
        scratch.clear();
        let mut second = prepare_chunk(
            1,
            data,
            None,
            None,
            |len, hash| len == first.raw_len && *hash == first.blake3,
            &mut compressor,
            &mut scratch,
        )
        .unwrap();
        assert!(matches!(
            second.payload,
            PreparedPayload::KnownDuplicate { .. }
        ));
        assert!(
            scratch.is_empty(),
            "known duplicate must not run Zstd compression"
        );
        assert_eq!(second.take_recycled_buf().unwrap().len(), 64 * 1024);
    }

    #[test]
    fn resolve_threads_rejects_zero_and_above_max() {
        assert!(matches!(
            resolve_threads(Some(0)),
            Err(VfsError::InvalidFormat(_))
        ));
        assert!(matches!(
            resolve_threads(Some(MAX_THREADS + 1)),
            Err(VfsError::InvalidFormat(_))
        ));
        assert!(matches!(
            resolve_threads(Some(999_999)),
            Err(VfsError::InvalidFormat(_))
        ));
        assert_eq!(resolve_threads(Some(1)).unwrap(), 1);
        assert_eq!(resolve_threads(Some(MAX_THREADS)).unwrap(), MAX_THREADS);
    }
}
