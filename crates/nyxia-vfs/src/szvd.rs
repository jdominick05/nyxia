//! `.szvd` v1 seekable Zstd virtual disk reader, writer, and integrity verifier.

use std::collections::BTreeMap;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::Arc;

use crate::chunk_cache::{ChunkCache, ChunkCacheStats, default_chunk_cache_bytes};
use crate::crc32c::crc32c;
use crate::error::{VfsError, VfsResult};
use crate::path::{CaseIndex, ancestors, normalize_path, split_parent};
use crate::progress::{CancelToken, ProgressPhase, ProgressSnapshot};
use crate::szvd_pipeline::{
    is_cancelled, resolve_threads, verify_chunks_parallel, write_container_with_progress,
};
use crate::vfs::{
    TitleVfs, VerifyReport, VfsDirEntry, VfsFileHandle, VfsMetadata, VfsNodeKind, next_vfs_id,
    pread_exact,
};

/// 8-byte `.szvd` header magic (`SZVD\0\x01\0\0`).
pub const HEADER_MAGIC: [u8; 8] = *b"SZVD\x00\x01\x00\x00";
/// 8-byte `.szvd` footer magic (`DVZS\0\x01\0\0`).
pub const FOOTER_MAGIC: [u8; 8] = *b"DVZS\x00\x01\x00\x00";
/// Container format version supported by this crate.
pub const FORMAT_VERSION: u16 = 1;
/// Fixed header size in bytes.
pub const HEADER_SIZE: usize = 64;
/// Fixed footer size in bytes.
pub const FOOTER_SIZE: usize = 96;

/// Header flag: BLAKE3 Merkle internal node tree is present.
pub const FLAG_HAS_MERKLE: u16 = 0x0001;
/// Header flag: physical chunk payloads are aligned to 4096-byte boundaries.
pub const FLAG_ALIGN_4K: u16 = 0x0002;
/// Header flag: container is a delta layer referencing a parent `.szvd`.
pub const FLAG_DELTA_LAYER: u16 = 0x0004;
const KNOWN_FLAGS_MASK: u16 = FLAG_HAS_MERKLE | FLAG_ALIGN_4K | FLAG_DELTA_LAYER;

const DEFAULT_CHUNK_SHIFT: u8 = 17; // 128 KiB
const DEFAULT_ZSTD_LEVEL: i32 = 3;
pub(crate) const RAW_THRESHOLD_PCT: usize = 98;
/// Maximum allowed worker thread count for `.szvd` pack and verify operations.
pub const MAX_THREADS: usize = 256;
const MAX_METADATA_BYTES: u64 = 512 * 1024 * 1024;
const MAX_ENTRY_COUNT: usize = 16 * 1024 * 1024;
const MAX_CHUNK_COUNT: usize = 64 * 1024 * 1024;

/// Configuration options for [`SzvdWriter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SzvdOptions {
    /// Power-of-two chunk size shift (`16` = 64 KiB, `17` = 128 KiB, `18` = 256 KiB).
    pub chunk_shift: u8,
    /// Zstd compression level (`1..=19`).
    pub zstd_level: i32,
    /// Emit optional BLAKE3 Merkle internal nodes (`FLAG_HAS_MERKLE`).
    pub has_merkle: bool,
    /// Align physical chunk offsets to 4096 bytes (`FLAG_ALIGN_4K`).
    pub align_4k: bool,
    /// Worker thread count for chunk hashing and compression (`None` = auto, `1..=256`).
    pub threads: Option<usize>,
}

impl Default for SzvdOptions {
    fn default() -> Self {
        Self {
            chunk_shift: DEFAULT_CHUNK_SHIFT,
            zstd_level: DEFAULT_ZSTD_LEVEL,
            has_merkle: true,
            align_4k: false,
            threads: None,
        }
    }
}

impl SzvdOptions {
    /// Create options for a KiB chunk size (`64`, `128`, or `256`).
    pub fn with_chunk_kib(mut self, kib: u32) -> VfsResult<Self> {
        self.chunk_shift = match kib {
            64 => 16,
            128 => 17,
            256 => 18,
            _ => {
                return Err(VfsError::InvalidFormat(format!(
                    "unsupported chunk size {kib} KiB (expected 64, 128, or 256)"
                )));
            }
        };
        Ok(self)
    }

    /// Set the worker thread count (`None` uses available parallelism).
    #[must_use]
    pub const fn with_threads(mut self, threads: Option<usize>) -> Self {
        self.threads = threads;
        self
    }

    pub(crate) fn validate(self) -> VfsResult<()> {
        if !(16..=18).contains(&self.chunk_shift) {
            return Err(VfsError::InvalidFormat(format!(
                "unsupported chunk_shift {} (expected 16, 17, or 18)",
                self.chunk_shift
            )));
        }
        if !(1..=22).contains(&self.zstd_level) {
            return Err(VfsError::InvalidFormat(format!(
                "unsupported zstd level {} (expected 1..=22)",
                self.zstd_level
            )));
        }
        if let Some(threads) = self.threads
            && !(1..=MAX_THREADS).contains(&threads)
        {
            return Err(VfsError::InvalidFormat(format!(
                "unsupported thread count {threads} (expected 1..={MAX_THREADS})"
            )));
        }
        Ok(())
    }

    pub(crate) const fn chunk_size(self) -> usize {
        1usize << self.chunk_shift
    }
}

/// Storage kind of a physical or virtual chunk in the `.szvd` chunk table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ChunkKind {
    /// All-zero chunk storing zero payload bytes.
    Zero = 0,
    /// Uncompressed chunk payload stored verbatim.
    Raw = 1,
    /// Independent Zstd-compressed chunk frame.
    Zstd = 2,
    /// Delta reference to an identical chunk in the parent container (0 payload bytes).
    ParentRef = 3,
}

impl ChunkKind {
    fn from_u8(v: u8) -> VfsResult<Self> {
        match v {
            0 => Ok(Self::Zero),
            1 => Ok(Self::Raw),
            2 => Ok(Self::Zstd),
            3 => Ok(Self::ParentRef),
            _ => Err(VfsError::InvalidFormat(format!("unknown chunk kind {v}"))),
        }
    }
}

/// One entry in the `.szvd` chunk table (49 bytes packed on disk).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ChunkEntry {
    /// Absolute file offset of the chunk payload (`0` for `Zero` / `ParentRef`).
    pub phys_offset: u64,
    /// On-disk payload length (`0` for `Zero` / `ParentRef`).
    pub phys_len: u32,
    /// Uncompressed byte length of this chunk (`1..=chunk_size`).
    pub raw_len: u32,
    /// Chunk storage kind.
    pub kind: ChunkKind,
    /// BLAKE3 digest of the `raw_len` uncompressed bytes.
    pub blake3: [u8; 32],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum ManifestKind {
    File = 0,
    Directory = 1,
    Whiteout = 2,
}

impl ManifestKind {
    fn from_u8(v: u8) -> VfsResult<Self> {
        match v {
            0 => Ok(Self::File),
            1 => Ok(Self::Directory),
            2 => Ok(Self::Whiteout),
            _ => Err(VfsError::InvalidFormat(format!(
                "unknown manifest entry kind {v}"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ManifestEntry {
    pub(crate) kind: ManifestKind,
    pub(crate) attributes: u32,
    pub(crate) size: u64,
    pub(crate) path: String,
    pub(crate) chunk_indices: Vec<u32>,
}

/// Summary metadata for an `.szvd` container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SzvdInfo {
    /// Container format version (`1`).
    pub version: u16,
    /// Header flags bitmask.
    pub flags: u16,
    /// Logical chunk size in bytes (`65536`, `131072`, or `262144`).
    pub chunk_size: u32,
    /// Total number of active files in the manifest.
    pub file_count: u64,
    /// Total number of active directories in the manifest.
    pub dir_count: u64,
    /// Total number of whiteout tombstones in the manifest.
    pub whiteout_count: u64,
    /// Total unique entries in the chunk table.
    pub chunk_count: u64,
    /// Uncompressed sum of file bytes referenced by the manifest.
    pub uncompressed_bytes: u64,
    /// Total on-disk payload bytes across stored `Raw` + `Zstd` chunks.
    pub compressed_payload_bytes: u64,
    /// Total `.szvd` file length on disk.
    pub container_bytes: u64,
    /// Number of `Zero` chunks.
    pub zero_chunks: u64,
    /// Number of `Raw` chunks.
    pub raw_chunks: u64,
    /// Number of `Zstd` chunks.
    pub zstd_chunks: u64,
    /// Number of `ParentRef` chunks.
    pub parent_ref_chunks: u64,
    /// Root BLAKE3 hash recorded in the footer.
    pub root_hash: [u8; 32],
    /// Parent root BLAKE3 hash recorded in the header (zeros for base layers).
    pub parent_root_hash: [u8; 32],
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ParsedHeader {
    pub(crate) flags: u16,
    pub(crate) chunk_shift: u8,
    pub(crate) parent_root_hash: [u8; 32],
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ParsedFooter {
    pub(crate) manifest_offset: u64,
    pub(crate) manifest_len: u64,
    pub(crate) chunk_table_offset: u64,
    pub(crate) chunk_table_len: u64,
    pub(crate) merkle_offset: u64,
    pub(crate) merkle_len: u64,
    pub(crate) root_hash: [u8; 32],
}

/// Builder/writer for `.szvd` v1 base and delta containers.
pub struct SzvdWriter;

impl SzvdWriter {
    /// Pack a host directory tree into a base `.szvd` v1 container.
    pub fn pack_dir(
        input_dir: impl AsRef<Path>,
        output_path: impl AsRef<Path>,
        options: SzvdOptions,
    ) -> VfsResult<SzvdInfo> {
        Self::pack_dir_with_progress(input_dir, output_path, options, None, |_| {})
    }

    /// Pack a host directory tree into a base `.szvd` v1 container with
    /// streaming progress updates and optional cancellation.
    pub fn pack_dir_with_progress<F>(
        input_dir: impl AsRef<Path>,
        output_path: impl AsRef<Path>,
        options: SzvdOptions,
        cancel: Option<&CancelToken>,
        on_progress: F,
    ) -> VfsResult<SzvdInfo>
    where
        F: FnMut(&ProgressSnapshot),
    {
        write_container_with_progress(
            input_dir.as_ref(),
            output_path.as_ref(),
            options,
            None,
            cancel,
            on_progress,
        )
    }

    /// Pack `updated_dir` as a delta `.szvd` layer against `base`.
    ///
    /// Unchanged chunks emit zero-payload [`ChunkKind::ParentRef`] entries,
    /// unchanged files are omitted from the overlay manifest, and paths present
    /// in `base` but missing from `updated_dir` emit whiteout tombstones.
    pub fn pack_delta(
        base: &SzvdReader,
        updated_dir: impl AsRef<Path>,
        output_path: impl AsRef<Path>,
        options: SzvdOptions,
    ) -> VfsResult<SzvdInfo> {
        Self::pack_delta_with_progress(base, updated_dir, output_path, options, None, |_| {})
    }

    /// Pack `updated_dir` as a delta `.szvd` layer against `base` with
    /// streaming progress updates and optional cancellation.
    pub fn pack_delta_with_progress<F>(
        base: &SzvdReader,
        updated_dir: impl AsRef<Path>,
        output_path: impl AsRef<Path>,
        options: SzvdOptions,
        cancel: Option<&CancelToken>,
        on_progress: F,
    ) -> VfsResult<SzvdInfo>
    where
        F: FnMut(&ProgressSnapshot),
    {
        write_container_with_progress(
            updated_dir.as_ref(),
            output_path.as_ref(),
            options,
            Some(base),
            cancel,
            on_progress,
        )
    }
}

/// Read-only, thread-safe `.szvd` v1 container reader with a bounded,
/// single-flight decompressed chunk cache.
pub struct SzvdReader {
    vfs_id: u64,
    pub(crate) file: File,
    file_len: u64,
    pub(crate) header: ParsedHeader,
    pub(crate) footer: ParsedFooter,
    pub(crate) chunk_table: Vec<ChunkEntry>,
    pub(crate) manifest: Vec<ManifestEntry>,
    pub(crate) active_index: CaseIndex<usize>,
    whiteout_index: CaseIndex<()>,
    children: BTreeMap<String, Vec<usize>>,
    chunk_by_hash: HashMap<([u8; 32], u32), usize>,
    parent: Option<Arc<SzvdReader>>,
    chunk_cache: ChunkCache,
    skip_chunk_hash_check: bool,
}

impl std::fmt::Debug for SzvdReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SzvdReader")
            .field("vfs_id", &self.vfs_id)
            .field("file_len", &self.file_len)
            .field("files", &self.active_index_count())
            .field("chunks", &self.chunk_table.len())
            .finish()
    }
}

impl SzvdReader {
    /// Open a standalone or base `.szvd` v1 container with the default per-reader
    /// chunk cache budget (`NYXIA_VFS_CHUNK_CACHE_MB` in MiB, or
    /// [`DEFAULT_CHUNK_CACHE_BYTES`](crate::DEFAULT_CHUNK_CACHE_BYTES) when unset
    /// or malformed).
    ///
    /// The budget applies per reader instance, so simultaneous base and delta
    /// readers each maintain their own cap.
    pub fn open(path: impl AsRef<Path>) -> VfsResult<Self> {
        Self::open_internal(path.as_ref(), None, default_chunk_cache_bytes(), false)
    }

    /// Open a standalone or base `.szvd` v1 container with opt-in fast-read
    /// mode enabled, using the default per-reader chunk cache budget.
    ///
    /// # Integrity Trade-Off
    ///
    /// Fast-read mode skips per-chunk BLAKE3 digest re-hashing on cache-miss
    /// reads (`read_at`). Header/footer CRC-32C, `root_hash`, metadata Zstd
    /// checks on open, and Zstd frame/length validation on read still run, and
    /// [`TitleVfs::verify`] / [`Self::verify_with_progress`] /
    /// [`Self::verify_with_base`] **always** perform full BLAKE3 verification of
    /// every chunk. Only use this on trusted live runtime mounts; if a chunk
    /// payload is corrupted on disk while remaining valid Zstd framing of the
    /// expected length, `read_at` may return silently corrupted bytes instead
    /// of [`VfsError::IntegrityMismatch`].
    pub fn open_fast_read(path: impl AsRef<Path>) -> VfsResult<Self> {
        Self::open_internal(path.as_ref(), None, default_chunk_cache_bytes(), true)
    }

    /// Open a standalone or base `.szvd` v1 container with an explicit chunk cache byte budget.
    ///
    /// Passing `0` disables caching and performs direct uncached decompression
    /// on every read while preserving BLAKE3 integrity verification.
    pub fn open_with_cache_bytes(
        path: impl AsRef<Path>,
        max_cache_bytes: usize,
    ) -> VfsResult<Self> {
        Self::open_internal(path.as_ref(), None, max_cache_bytes, false)
    }

    /// Open a standalone or base `.szvd` v1 container with explicit cache budget
    /// and fast-read (skip per-chunk BLAKE3 re-hashing on cache-miss reads)
    /// settings.
    ///
    /// When `skip_chunk_hash_check` is `true`, see [`Self::open_fast_read`] for
    /// the integrity trade-off. Explicit verification methods always hash every
    /// chunk regardless of this flag.
    pub fn open_with_options(
        path: impl AsRef<Path>,
        max_cache_bytes: usize,
        skip_chunk_hash_check: bool,
    ) -> VfsResult<Self> {
        Self::open_internal(path.as_ref(), None, max_cache_bytes, skip_chunk_hash_check)
    }

    /// Open a delta `.szvd` v1 container backed by `base` for `ParentRef` chunks,
    /// using the default per-reader chunk cache budget (`NYXIA_VFS_CHUNK_CACHE_MB`
    /// in MiB, or [`DEFAULT_CHUNK_CACHE_BYTES`](crate::DEFAULT_CHUNK_CACHE_BYTES)
    /// when unset or malformed).
    ///
    /// The budget applies per reader instance, so the delta reader and its `base`
    /// reader each maintain their own cap.
    pub fn open_delta(path: impl AsRef<Path>, base: Arc<SzvdReader>) -> VfsResult<Self> {
        Self::open_internal(
            path.as_ref(),
            Some(base),
            default_chunk_cache_bytes(),
            false,
        )
    }

    /// Open a delta `.szvd` v1 container backed by `base` with opt-in fast-read
    /// mode enabled. See [`Self::open_fast_read`] for the integrity trade-off.
    pub fn open_delta_fast_read(path: impl AsRef<Path>, base: Arc<SzvdReader>) -> VfsResult<Self> {
        Self::open_internal(path.as_ref(), Some(base), default_chunk_cache_bytes(), true)
    }

    /// Open a delta `.szvd` v1 container backed by `base` with an explicit chunk cache byte budget.
    pub fn open_delta_with_cache_bytes(
        path: impl AsRef<Path>,
        base: Arc<SzvdReader>,
        max_cache_bytes: usize,
    ) -> VfsResult<Self> {
        Self::open_internal(path.as_ref(), Some(base), max_cache_bytes, false)
    }

    /// Open a delta `.szvd` v1 container backed by `base` with explicit cache
    /// budget and fast-read settings. See [`Self::open_fast_read`] for the
    /// integrity trade-off.
    pub fn open_delta_with_options(
        path: impl AsRef<Path>,
        base: Arc<SzvdReader>,
        max_cache_bytes: usize,
        skip_chunk_hash_check: bool,
    ) -> VfsResult<Self> {
        Self::open_internal(
            path.as_ref(),
            Some(base),
            max_cache_bytes,
            skip_chunk_hash_check,
        )
    }

    /// Return whether cache-miss reads skip per-chunk BLAKE3 digest checks.
    #[must_use]
    pub const fn fast_read_enabled(&self) -> bool {
        self.skip_chunk_hash_check
    }

    /// Return a snapshot of this reader's decompressed chunk cache statistics.
    #[must_use]
    pub fn cache_stats(&self) -> ChunkCacheStats {
        self.chunk_cache.stats()
    }

    /// Evict all currently cached decompressed chunks from memory.
    pub fn clear_cache(&self) {
        self.chunk_cache.clear();
    }

    fn open_internal(
        path: &Path,
        parent: Option<Arc<SzvdReader>>,
        max_cache_bytes: usize,
        skip_chunk_hash_check: bool,
    ) -> VfsResult<Self> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let min_len = (HEADER_SIZE + FOOTER_SIZE) as u64;
        if file_len < min_len {
            return Err(VfsError::InvalidFormat(format!(
                "file too small ({file_len} bytes, minimum {min_len})"
            )));
        }

        let mut header_buf = [0u8; HEADER_SIZE];
        pread_exact(&file, 0, &mut header_buf)?;
        let header = decode_header(&header_buf)?;

        let footer_offset = file_len - FOOTER_SIZE as u64;
        let mut footer_buf = [0u8; FOOTER_SIZE];
        pread_exact(&file, footer_offset, &mut footer_buf)?;
        let footer = decode_footer(&footer_buf)?;

        if let Some(ref base) = parent {
            if header.flags & FLAG_DELTA_LAYER == 0 {
                return Err(VfsError::InvalidFormat(
                    "open_delta called on non-delta .szvd container".into(),
                ));
            }
            if header.parent_root_hash != base.footer.root_hash {
                return Err(VfsError::IntegrityMismatch(
                    "delta parent_root_hash does not match base container root_hash".into(),
                ));
            }
        }

        validate_section_bounds(
            footer.chunk_table_offset,
            footer.chunk_table_len,
            footer_offset,
            "chunk_table",
        )?;
        validate_section_bounds(
            footer.manifest_offset,
            footer.manifest_len,
            footer_offset,
            "manifest",
        )?;
        if header.flags & FLAG_HAS_MERKLE != 0 {
            validate_section_bounds(
                footer.merkle_offset,
                footer.merkle_len,
                footer_offset,
                "merkle",
            )?;
        }

        let chunk_table_bytes = read_section(
            &file,
            footer.chunk_table_offset,
            footer.chunk_table_len,
            "chunk_table",
        )?;
        let manifest_bytes = read_section(
            &file,
            footer.manifest_offset,
            footer.manifest_len,
            "manifest",
        )?;
        let merkle_bytes = if header.flags & FLAG_HAS_MERKLE != 0 {
            read_section(&file, footer.merkle_offset, footer.merkle_len, "merkle")?
        } else {
            Vec::new()
        };

        let mut root_hasher = blake3::Hasher::new();
        root_hasher.update(&chunk_table_bytes);
        root_hasher.update(&manifest_bytes);
        root_hasher.update(&merkle_bytes);
        let computed_root = *root_hasher.finalize().as_bytes();
        if computed_root != footer.root_hash {
            return Err(VfsError::IntegrityMismatch(
                "footer root_hash mismatch".into(),
            ));
        }

        let chunk_table_raw =
            zstd::bulk::decompress(&chunk_table_bytes, MAX_METADATA_BYTES as usize).map_err(
                |e| VfsError::IntegrityMismatch(format!("corrupt chunk table zstd stream: {e}")),
            )?;
        let chunk_table = decode_chunk_table(
            &chunk_table_raw,
            header.flags,
            header.chunk_shift,
            footer_offset,
        )?;

        let manifest_raw = zstd::bulk::decompress(&manifest_bytes, MAX_METADATA_BYTES as usize)
            .map_err(|e| {
                VfsError::IntegrityMismatch(format!("corrupt manifest zstd stream: {e}"))
            })?;
        let manifest = decode_manifest(&manifest_raw, &chunk_table, 1usize << header.chunk_shift)?;

        let mut active_index = CaseIndex::default();
        let mut whiteout_index = CaseIndex::default();
        let mut children: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        children.insert(String::new(), Vec::new());

        for (idx, entry) in manifest.iter().enumerate() {
            match entry.kind {
                ManifestKind::Whiteout => {
                    whiteout_index.insert(entry.path.clone(), ());
                }
                ManifestKind::File | ManifestKind::Directory => {
                    active_index.insert(entry.path.clone(), idx);
                    if entry.kind == ManifestKind::Directory {
                        children.entry(entry.path.clone()).or_default();
                    }
                    let parent_dir = split_parent(&entry.path).map_or("", |(p, _)| p).to_string();
                    children.entry(parent_dir).or_default().push(idx);
                }
            }
        }

        let mut chunk_by_hash = HashMap::with_capacity(chunk_table.len());
        for (idx, chunk) in chunk_table.iter().enumerate() {
            if chunk.kind != ChunkKind::ParentRef {
                chunk_by_hash.insert((chunk.blake3, chunk.raw_len), idx);
            }
        }

        Ok(Self {
            vfs_id: next_vfs_id(),
            file,
            file_len,
            header,
            footer,
            chunk_table,
            manifest,
            active_index,
            whiteout_index,
            children,
            chunk_by_hash,
            parent,
            chunk_cache: ChunkCache::new(max_cache_bytes),
            skip_chunk_hash_check,
        })
    }

    fn active_index_count(&self) -> usize {
        self.manifest
            .iter()
            .filter(|e| e.kind != ManifestKind::Whiteout)
            .count()
    }

    /// Return metadata summary for this `.szvd` container.
    #[must_use]
    pub fn info(&self) -> SzvdInfo {
        build_info(
            self.header.flags,
            self.header.chunk_shift,
            self.header.parent_root_hash,
            self.footer.root_hash,
            &self.chunk_table,
            &self.manifest,
            self.file_len,
        )
    }

    /// Return the chunk entries backing `path` (for inspection/testing).
    pub fn file_chunks(&self, path: &str) -> VfsResult<Vec<ChunkEntry>> {
        let norm = normalize_path(path)?;
        if self.has_whiteout_or_ancestor(&norm) {
            return Err(VfsError::NotFound(norm));
        }
        let (_, &idx) = self
            .active_index
            .get(&norm)
            .ok_or_else(|| VfsError::NotFound(norm.clone()))?;
        let entry = &self.manifest[idx];
        if entry.kind != ManifestKind::File {
            return Err(VfsError::KindMismatch {
                path: entry.path.clone(),
                expected: "file",
            });
        }
        Ok(entry
            .chunk_indices
            .iter()
            .map(|&ci| self.chunk_table[ci as usize])
            .collect())
    }

    /// Verify container integrity with multi-threaded chunk verification,
    /// streaming progress callbacks, and optional cancellation.
    pub fn verify_with_progress<F>(
        &self,
        threads: Option<usize>,
        cancel: Option<&CancelToken>,
        mut on_progress: F,
    ) -> VfsResult<VerifyReport>
    where
        F: FnMut(&ProgressSnapshot),
    {
        self.verify_internal(None, threads, cancel, &mut on_progress)
    }

    /// Verify a delta `.szvd` against an explicit `base` container.
    pub fn verify_with_base(&self, base: &SzvdReader) -> VfsResult<VerifyReport> {
        self.verify_with_base_progress(base, None, None, |_| {})
    }

    /// Verify a delta `.szvd` against an explicit `base` container with
    /// multi-threaded chunk verification, streaming progress callbacks, and
    /// optional cancellation.
    pub fn verify_with_base_progress<F>(
        &self,
        base: &SzvdReader,
        threads: Option<usize>,
        cancel: Option<&CancelToken>,
        mut on_progress: F,
    ) -> VfsResult<VerifyReport>
    where
        F: FnMut(&ProgressSnapshot),
    {
        if self.header.flags & FLAG_DELTA_LAYER == 0 {
            return Err(VfsError::InvalidFormat(
                "container is not a delta layer".into(),
            ));
        }
        if self.header.parent_root_hash != base.footer.root_hash {
            return Err(VfsError::IntegrityMismatch(
                "delta parent_root_hash does not match base root_hash".into(),
            ));
        }

        let base_files = base.file_entry_count();
        let self_files = self.file_entry_count();
        let base_chunks = base.chunk_table.len() as u64;
        let self_chunks = self.chunk_table.len() as u64;
        let base_chunk_bytes = base.total_chunk_raw_bytes();
        let self_chunk_bytes = self.total_chunk_raw_bytes();

        let total_files = base_files + self_files;
        let total_chunks = base_chunks + self_chunks;
        let total_bytes = base_chunk_bytes + self_chunk_bytes;

        let base_report = base.verify_internal(None, threads, cancel, &mut |snap| {
            let mut combined = *snap;
            combined.files_total = total_files;
            combined.chunks_total = total_chunks;
            combined.bytes_total = total_bytes;
            on_progress(&combined);
        })?;

        let self_report = self.verify_internal(Some(base), threads, cancel, &mut |snap| {
            let mut combined = *snap;
            combined.files_done = base_files + snap.files_done;
            combined.files_total = total_files;
            combined.chunks_done = base_chunks + snap.chunks_done;
            combined.chunks_total = total_chunks;
            combined.bytes_done = base_chunk_bytes + snap.bytes_done;
            combined.bytes_total = total_bytes;
            on_progress(&combined);
        })?;

        Ok(VerifyReport {
            files_verified: base_report.files_verified + self_report.files_verified,
            chunks_verified: base_report.chunks_verified + self_report.chunks_verified,
            bytes_verified: base_report.bytes_verified + self_report.bytes_verified,
            root_hash: self_report.root_hash,
            merkle_verified: base_report.merkle_verified && self_report.merkle_verified,
        })
    }

    fn file_entry_count(&self) -> u64 {
        self.manifest
            .iter()
            .filter(|e| e.kind == ManifestKind::File)
            .count() as u64
    }

    fn total_chunk_raw_bytes(&self) -> u64 {
        self.chunk_table.iter().map(|c| u64::from(c.raw_len)).sum()
    }

    pub(crate) fn has_chunk_hash(&self, blake3: &[u8; 32], raw_len: u32) -> bool {
        self.chunk_by_hash.contains_key(&(*blake3, raw_len))
    }

    pub(crate) fn is_delta(&self) -> bool {
        self.header.flags & FLAG_DELTA_LAYER != 0
    }

    pub(crate) fn parent_root_hash(&self) -> [u8; 32] {
        self.header.parent_root_hash
    }

    pub(crate) fn root_hash(&self) -> [u8; 32] {
        self.footer.root_hash
    }

    pub(crate) fn has_whiteout_or_ancestor(&self, norm: &str) -> bool {
        if norm.is_empty() {
            return false;
        }
        if self.whiteout_index.contains_exact_or_ci(norm)
            && !self.active_index.contains_exact_or_ci(norm)
        {
            return true;
        }
        for anc in ancestors(norm) {
            if self.whiteout_index.contains_exact_or_ci(anc)
                && !self.active_index.contains_exact_or_ci(anc)
            {
                return true;
            }
        }
        false
    }

    pub(crate) fn whiteouts(&self) -> impl Iterator<Item = &str> {
        self.manifest
            .iter()
            .filter(|e| e.kind == ManifestKind::Whiteout)
            .map(|e| e.path.as_str())
    }

    pub(crate) fn read_chunk_by_hash(
        &self,
        blake3: &[u8; 32],
        raw_len: u32,
    ) -> VfsResult<Option<Arc<[u8]>>> {
        let Some(&chunk_idx) = self.chunk_by_hash.get(&(*blake3, raw_len)) else {
            return Ok(None);
        };
        let data = self.read_cached_chunk(chunk_idx)?;
        Ok(Some(data))
    }

    pub(crate) fn read_at_with_resolver<F>(
        &self,
        handle: &VfsFileHandle,
        offset: u64,
        buf: &mut [u8],
        resolve_parent: F,
    ) -> VfsResult<usize>
    where
        F: Fn(&[u8; 32], u32) -> VfsResult<Arc<[u8]>>,
    {
        if handle.vfs_id != self.vfs_id {
            return Err(VfsError::InvalidHandle);
        }
        let entry = self
            .manifest
            .get(handle.entry_id as usize)
            .ok_or(VfsError::InvalidHandle)?;
        if entry.kind != ManifestKind::File {
            return Err(VfsError::InvalidHandle);
        }
        if buf.is_empty() || offset >= entry.size {
            return Ok(0);
        }

        let chunk_size = 1u64 << self.header.chunk_shift;
        let to_read = (entry.size - offset).min(buf.len() as u64) as usize;
        let mut written = 0usize;
        let mut cur_off = offset;

        while written < to_read {
            let chunk_pos = (cur_off / chunk_size) as usize;
            let in_chunk = (cur_off % chunk_size) as usize;
            let chunk_idx = *entry
                .chunk_indices
                .get(chunk_pos)
                .ok_or_else(|| VfsError::InvalidFormat("chunk index out of range".into()))?;
            let chunk = &self.chunk_table[chunk_idx as usize];
            let chunk_data = match chunk.kind {
                ChunkKind::ParentRef => resolve_parent(&chunk.blake3, chunk.raw_len)?,
                _ => self.read_cached_chunk(chunk_idx as usize)?,
            };

            let avail = chunk_data.len().saturating_sub(in_chunk);
            let take = avail.min(to_read - written);
            if take == 0 {
                break;
            }
            buf[written..written + take].copy_from_slice(&chunk_data[in_chunk..in_chunk + take]);
            written += take;
            cur_off += take as u64;
        }

        Ok(written)
    }

    fn read_cached_chunk(&self, chunk_idx: usize) -> VfsResult<Arc<[u8]>> {
        let chunk = &self.chunk_table[chunk_idx];
        if chunk.kind == ChunkKind::ParentRef {
            return Err(VfsError::InvalidFormat(
                "ParentRef chunk cannot be read directly without base layer".into(),
            ));
        }
        self.chunk_cache
            .get_or_load(chunk_idx, chunk.kind == ChunkKind::Zstd, || {
                self.read_local_chunk(chunk).map(Arc::<[u8]>::from)
            })
    }

    fn read_local_chunk(&self, chunk: &ChunkEntry) -> VfsResult<Vec<u8>> {
        match chunk.kind {
            ChunkKind::Zero => {
                let data = vec![0u8; chunk.raw_len as usize];
                if !self.skip_chunk_hash_check {
                    let digest = *blake3::hash(&data).as_bytes();
                    if digest != chunk.blake3 {
                        return Err(VfsError::IntegrityMismatch(
                            "zero chunk BLAKE3 digest mismatch".into(),
                        ));
                    }
                }
                Ok(data)
            }
            ChunkKind::Raw => {
                let mut data = vec![0u8; chunk.raw_len as usize];
                pread_exact(&self.file, chunk.phys_offset, &mut data)?;
                if !self.skip_chunk_hash_check {
                    let digest = *blake3::hash(&data).as_bytes();
                    if digest != chunk.blake3 {
                        return Err(VfsError::IntegrityMismatch(format!(
                            "raw chunk BLAKE3 mismatch at offset {:#x}",
                            chunk.phys_offset
                        )));
                    }
                }
                Ok(data)
            }
            ChunkKind::Zstd => {
                let mut compressed = vec![0u8; chunk.phys_len as usize];
                pread_exact(&self.file, chunk.phys_offset, &mut compressed)?;
                let data =
                    zstd::bulk::decompress(&compressed, chunk.raw_len as usize).map_err(|e| {
                        VfsError::IntegrityMismatch(format!(
                            "corrupt zstd chunk at offset {:#x}: {e}",
                            chunk.phys_offset
                        ))
                    })?;
                if data.len() != chunk.raw_len as usize {
                    return Err(VfsError::IntegrityMismatch(format!(
                        "zstd chunk length mismatch at offset {:#x}: got {}, expected {}",
                        chunk.phys_offset,
                        data.len(),
                        chunk.raw_len
                    )));
                }
                if !self.skip_chunk_hash_check {
                    let digest = *blake3::hash(&data).as_bytes();
                    if digest != chunk.blake3 {
                        return Err(VfsError::IntegrityMismatch(format!(
                            "zstd chunk BLAKE3 mismatch at offset {:#x}",
                            chunk.phys_offset
                        )));
                    }
                }
                Ok(data)
            }
            ChunkKind::ParentRef => Err(VfsError::InvalidFormat(
                "ParentRef chunk cannot be read directly without base layer".into(),
            )),
        }
    }

    fn verify_internal<F>(
        &self,
        base_override: Option<&SzvdReader>,
        threads: Option<usize>,
        cancel: Option<&CancelToken>,
        on_progress: &mut F,
    ) -> VfsResult<VerifyReport>
    where
        F: FnMut(&ProgressSnapshot),
    {
        if is_cancelled(cancel) {
            return Err(VfsError::Cancelled);
        }
        let threads = resolve_threads(threads)?;
        let base = base_override.or(self.parent.as_deref());
        let footer_offset = self.file_len - FOOTER_SIZE as u64;

        let mut header_buf = [0u8; HEADER_SIZE];
        pread_exact(&self.file, 0, &mut header_buf)?;
        let _ = decode_header(&header_buf)?;

        let mut footer_buf = [0u8; FOOTER_SIZE];
        pread_exact(&self.file, footer_offset, &mut footer_buf)?;
        let _ = decode_footer(&footer_buf)?;

        let chunk_table_bytes = read_section(
            &self.file,
            self.footer.chunk_table_offset,
            self.footer.chunk_table_len,
            "chunk_table",
        )?;
        let manifest_bytes = read_section(
            &self.file,
            self.footer.manifest_offset,
            self.footer.manifest_len,
            "manifest",
        )?;
        let merkle_bytes = if self.header.flags & FLAG_HAS_MERKLE != 0 {
            read_section(
                &self.file,
                self.footer.merkle_offset,
                self.footer.merkle_len,
                "merkle",
            )?
        } else {
            Vec::new()
        };

        let mut root_hasher = blake3::Hasher::new();
        root_hasher.update(&chunk_table_bytes);
        root_hasher.update(&manifest_bytes);
        root_hasher.update(&merkle_bytes);
        if *root_hasher.finalize().as_bytes() != self.footer.root_hash {
            return Err(VfsError::IntegrityMismatch(
                "footer root_hash mismatch during verification".into(),
            ));
        }

        let merkle_verified = if self.header.flags & FLAG_HAS_MERKLE != 0 {
            let expected = encode_merkle_section(&self.chunk_table);
            if merkle_bytes != expected {
                return Err(VfsError::IntegrityMismatch(
                    "Merkle internal nodes do not match chunk table".into(),
                ));
            }
            true
        } else {
            false
        };

        if is_cancelled(cancel) {
            return Err(VfsError::Cancelled);
        }

        let mut files_verified = 0u64;
        let mut bytes_verified = 0u64;
        for entry in &self.manifest {
            if entry.kind == ManifestKind::File {
                files_verified += 1;
                bytes_verified += entry.size;
            }
        }
        let chunk_bytes_total = self.total_chunk_raw_bytes();
        let chunks_total = self.chunk_table.len() as u64;

        let initial = ProgressSnapshot {
            phase: ProgressPhase::Verifying,
            files_done: 0,
            files_total: files_verified,
            bytes_done: 0,
            bytes_total: chunk_bytes_total,
            chunks_done: 0,
            chunks_total,
            written_bytes: 0,
            zero_chunks: 0,
            dedup_chunks: 0,
            parent_ref_chunks: 0,
        };

        verify_chunks_parallel(self, base, threads, cancel, initial, |snap| {
            on_progress(snap);
        })?;

        on_progress(&ProgressSnapshot {
            phase: ProgressPhase::Verifying,
            files_done: files_verified,
            files_total: files_verified,
            bytes_done: chunk_bytes_total,
            bytes_total: chunk_bytes_total,
            chunks_done: chunks_total,
            chunks_total,
            written_bytes: 0,
            zero_chunks: 0,
            dedup_chunks: 0,
            parent_ref_chunks: 0,
        });

        Ok(VerifyReport {
            files_verified,
            chunks_verified: chunks_total,
            bytes_verified,
            root_hash: self.footer.root_hash,
            merkle_verified,
        })
    }
}

impl TitleVfs for SzvdReader {
    fn open(&self, path: &str) -> VfsResult<VfsFileHandle> {
        let norm = normalize_path(path)?;
        if self.has_whiteout_or_ancestor(&norm) {
            return Err(VfsError::NotFound(norm));
        }
        let (_, &idx) = self
            .active_index
            .get(&norm)
            .ok_or_else(|| VfsError::NotFound(norm.clone()))?;
        let entry = &self.manifest[idx];
        if entry.kind != ManifestKind::File {
            return Err(VfsError::KindMismatch {
                path: entry.path.clone(),
                expected: "file",
            });
        }
        Ok(VfsFileHandle {
            vfs_id: self.vfs_id,
            entry_id: idx as u64,
            size: entry.size,
        })
    }

    fn read_at(&self, handle: &VfsFileHandle, offset: u64, buf: &mut [u8]) -> VfsResult<usize> {
        self.read_at_with_resolver(handle, offset, buf, |hash, raw_len| {
            let parent = self.parent.as_deref().ok_or_else(|| {
                VfsError::InvalidFormat("delta ParentRef chunk requires base layer".into())
            })?;
            parent
                .read_chunk_by_hash(hash, raw_len)?
                .ok_or_else(|| VfsError::IntegrityMismatch("ParentRef missing in base".into()))
        })
    }

    fn stat(&self, path: &str) -> VfsResult<VfsMetadata> {
        let norm = normalize_path(path)?;
        if norm.is_empty() {
            return Ok(VfsMetadata {
                size: 0,
                kind: VfsNodeKind::Directory,
                attributes: 0,
            });
        }
        if self.has_whiteout_or_ancestor(&norm) {
            return Err(VfsError::NotFound(norm));
        }
        let (_, &idx) = self
            .active_index
            .get(&norm)
            .ok_or_else(|| VfsError::NotFound(norm))?;
        let entry = &self.manifest[idx];
        let kind = match entry.kind {
            ManifestKind::File => VfsNodeKind::File,
            ManifestKind::Directory => VfsNodeKind::Directory,
            ManifestKind::Whiteout => return Err(VfsError::NotFound(entry.path.clone())),
        };
        Ok(VfsMetadata {
            size: entry.size,
            kind,
            attributes: entry.attributes,
        })
    }

    fn read_dir(&self, path: &str) -> VfsResult<Vec<VfsDirEntry>> {
        let norm = normalize_path(path)?;
        let dir_key = if norm.is_empty() {
            String::new()
        } else {
            if self.has_whiteout_or_ancestor(&norm) {
                return Err(VfsError::NotFound(norm));
            }
            let (_, &idx) = self
                .active_index
                .get(&norm)
                .ok_or_else(|| VfsError::NotFound(norm.clone()))?;
            let entry = &self.manifest[idx];
            if entry.kind != ManifestKind::Directory {
                return Err(VfsError::KindMismatch {
                    path: entry.path.clone(),
                    expected: "directory",
                });
            }
            entry.path.clone()
        };

        let mut out = Vec::new();
        if let Some(child_ids) = self.children.get(&dir_key) {
            for &idx in child_ids {
                let entry = &self.manifest[idx];
                let kind = match entry.kind {
                    ManifestKind::File => VfsNodeKind::File,
                    ManifestKind::Directory => VfsNodeKind::Directory,
                    ManifestKind::Whiteout => continue,
                };
                let name = split_parent(&entry.path)
                    .map_or(entry.path.as_str(), |(_, n)| n)
                    .to_string();
                out.push(VfsDirEntry {
                    name,
                    path: entry.path.clone(),
                    kind,
                    size: entry.size,
                    attributes: entry.attributes,
                });
            }
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(out)
    }

    fn verify(&self) -> VfsResult<VerifyReport> {
        self.verify_with_progress(None, None, |_| {})
    }

    fn as_szvd(&self) -> Option<&SzvdReader> {
        Some(self)
    }
}

/// Extract all files from any [`TitleVfs`] (such as an `.szvd` or [`LayeredVfs`](crate::LayeredVfs))
/// into `out_dir`, returning the number of files written.
pub fn szvd_extract(vfs: &dyn TitleVfs, out_dir: impl AsRef<Path>) -> VfsResult<u64> {
    let out_dir = out_dir.as_ref();
    fs::create_dir_all(out_dir)?;
    extract_dir_rec(vfs, "", out_dir)
}

fn extract_dir_rec(vfs: &dyn TitleVfs, vfs_dir: &str, host_dir: &Path) -> VfsResult<u64> {
    let mut count = 0u64;
    for entry in vfs.read_dir(vfs_dir)? {
        let target = host_dir.join(&entry.name);
        match entry.kind {
            VfsNodeKind::Directory => {
                fs::create_dir_all(&target)?;
                count += extract_dir_rec(vfs, &entry.path, &target)?;
            }
            VfsNodeKind::File => {
                let handle = vfs.open(&entry.path)?;
                let mut out_file = BufWriter::new(File::create(&target)?);
                let mut offset = 0u64;
                let mut buf = vec![0u8; 128 * 1024];
                while offset < handle.size() {
                    let n = vfs.read_at(&handle, offset, &mut buf)?;
                    if n == 0 {
                        return Err(VfsError::InvalidFormat(format!(
                            "short read extracting {}",
                            entry.path
                        )));
                    }
                    out_file.write_all(&buf[..n])?;
                    offset += n as u64;
                }
                out_file.flush()?;
                count += 1;
            }
        }
    }
    Ok(count)
}

pub(crate) fn write_zeros(writer: &mut BufWriter<File>, mut count: u64) -> VfsResult<()> {
    const ZEROS: [u8; 4096] = [0u8; 4096];
    while count > 0 {
        let take = (count as usize).min(ZEROS.len());
        writer.write_all(&ZEROS[..take])?;
        count -= take as u64;
    }
    Ok(())
}

pub(crate) fn encode_header(
    flags: u16,
    chunk_shift: u8,
    parent_root_hash: [u8; 32],
) -> [u8; HEADER_SIZE] {
    let mut buf = [0u8; HEADER_SIZE];
    buf[0..8].copy_from_slice(&HEADER_MAGIC);
    buf[8..10].copy_from_slice(&FORMAT_VERSION.to_le_bytes());
    buf[10..12].copy_from_slice(&flags.to_le_bytes());
    buf[12] = chunk_shift;
    buf[16..48].copy_from_slice(&parent_root_hash);
    let crc = crc32c(&buf[0..48]);
    buf[48..52].copy_from_slice(&crc.to_le_bytes());
    buf
}

fn decode_header(buf: &[u8; HEADER_SIZE]) -> VfsResult<ParsedHeader> {
    if buf[0..8] != HEADER_MAGIC {
        return Err(VfsError::InvalidFormat("bad .szvd header magic".into()));
    }
    let stored_crc = u32::from_le_bytes([buf[48], buf[49], buf[50], buf[51]]);
    let computed_crc = crc32c(&buf[0..48]);
    if stored_crc != computed_crc {
        return Err(VfsError::IntegrityMismatch(
            "header CRC-32C mismatch".into(),
        ));
    }
    let version = u16::from_le_bytes([buf[8], buf[9]]);
    if version != FORMAT_VERSION {
        return Err(VfsError::InvalidFormat(format!(
            "unsupported .szvd version {version}"
        )));
    }
    let flags = u16::from_le_bytes([buf[10], buf[11]]);
    if flags & !KNOWN_FLAGS_MASK != 0 {
        return Err(VfsError::InvalidFormat(format!(
            "unknown .szvd header flags {flags:#x}"
        )));
    }
    let chunk_shift = buf[12];
    if !(16..=18).contains(&chunk_shift) {
        return Err(VfsError::InvalidFormat(format!(
            "invalid chunk_shift {chunk_shift}"
        )));
    }
    if buf[13..16] != [0, 0, 0] {
        return Err(VfsError::InvalidFormat(
            "non-zero reserved bytes in header".into(),
        ));
    }
    let mut parent_root_hash = [0u8; 32];
    parent_root_hash.copy_from_slice(&buf[16..48]);
    Ok(ParsedHeader {
        flags,
        chunk_shift,
        parent_root_hash,
    })
}

pub(crate) fn encode_footer(footer: &ParsedFooter) -> [u8; FOOTER_SIZE] {
    let mut buf = [0u8; FOOTER_SIZE];
    buf[0..8].copy_from_slice(&footer.manifest_offset.to_le_bytes());
    buf[8..16].copy_from_slice(&footer.manifest_len.to_le_bytes());
    buf[16..24].copy_from_slice(&footer.chunk_table_offset.to_le_bytes());
    buf[24..32].copy_from_slice(&footer.chunk_table_len.to_le_bytes());
    buf[32..40].copy_from_slice(&footer.merkle_offset.to_le_bytes());
    buf[40..48].copy_from_slice(&footer.merkle_len.to_le_bytes());
    buf[48..80].copy_from_slice(&footer.root_hash);
    let crc = crc32c(&buf[0..80]);
    buf[80..84].copy_from_slice(&crc.to_le_bytes());
    buf[88..96].copy_from_slice(&FOOTER_MAGIC);
    buf
}

fn decode_footer(buf: &[u8; FOOTER_SIZE]) -> VfsResult<ParsedFooter> {
    if buf[88..96] != FOOTER_MAGIC {
        return Err(VfsError::InvalidFormat("bad .szvd footer magic".into()));
    }
    let stored_crc = u32::from_le_bytes([buf[80], buf[81], buf[82], buf[83]]);
    let computed_crc = crc32c(&buf[0..80]);
    if stored_crc != computed_crc {
        return Err(VfsError::IntegrityMismatch(
            "footer CRC-32C mismatch".into(),
        ));
    }
    if buf[84..88] != [0, 0, 0, 0] {
        return Err(VfsError::InvalidFormat(
            "non-zero reserved bytes in footer".into(),
        ));
    }
    let mut root_hash = [0u8; 32];
    root_hash.copy_from_slice(&buf[48..80]);
    Ok(ParsedFooter {
        manifest_offset: u64::from_le_bytes(buf[0..8].try_into().unwrap()),
        manifest_len: u64::from_le_bytes(buf[8..16].try_into().unwrap()),
        chunk_table_offset: u64::from_le_bytes(buf[16..24].try_into().unwrap()),
        chunk_table_len: u64::from_le_bytes(buf[24..32].try_into().unwrap()),
        merkle_offset: u64::from_le_bytes(buf[32..40].try_into().unwrap()),
        merkle_len: u64::from_le_bytes(buf[40..48].try_into().unwrap()),
        root_hash,
    })
}

fn validate_section_bounds(
    offset: u64,
    len: u64,
    footer_offset: u64,
    name: &'static str,
) -> VfsResult<()> {
    if len > MAX_METADATA_BYTES {
        return Err(VfsError::InvalidFormat(format!(
            "{name} section exceeds max size"
        )));
    }
    let end = offset
        .checked_add(len)
        .ok_or_else(|| VfsError::InvalidFormat(format!("{name} offset overflow")))?;
    if offset < HEADER_SIZE as u64 || end > footer_offset {
        return Err(VfsError::InvalidFormat(format!(
            "{name} section [{offset}..{end}) out of bounds"
        )));
    }
    Ok(())
}

fn read_section(file: &File, offset: u64, len: u64, name: &'static str) -> VfsResult<Vec<u8>> {
    let len_usize = usize::try_from(len)
        .map_err(|_| VfsError::InvalidFormat(format!("{name} length overflows usize")))?;
    let mut buf = vec![0u8; len_usize];
    pread_exact(file, offset, &mut buf)?;
    Ok(buf)
}

pub(crate) fn encode_chunk_table(entries: &[ChunkEntry]) -> VfsResult<Vec<u8>> {
    let mut out = Vec::with_capacity(8 + entries.len() * 49);
    out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    for e in entries {
        out.extend_from_slice(&e.phys_offset.to_le_bytes());
        out.extend_from_slice(&e.phys_len.to_le_bytes());
        out.extend_from_slice(&e.raw_len.to_le_bytes());
        out.push(e.kind as u8);
        out.extend_from_slice(&e.blake3);
    }
    Ok(out)
}

fn decode_chunk_table(
    raw: &[u8],
    flags: u16,
    chunk_shift: u8,
    data_end: u64,
) -> VfsResult<Vec<ChunkEntry>> {
    if raw.len() < 8 {
        return Err(VfsError::InvalidFormat("truncated chunk table".into()));
    }
    let count = usize::try_from(u64::from_le_bytes(raw[0..8].try_into().unwrap()))
        .map_err(|_| VfsError::InvalidFormat("chunk_count overflows usize".into()))?;
    if count > MAX_CHUNK_COUNT {
        return Err(VfsError::InvalidFormat("chunk_count exceeds limit".into()));
    }
    let expected = 8 + count * 49;
    if raw.len() != expected {
        return Err(VfsError::InvalidFormat(format!(
            "chunk table length mismatch: got {}, expected {expected}",
            raw.len()
        )));
    }

    let max_chunk_len = 1u32 << chunk_shift;
    let is_delta = flags & FLAG_DELTA_LAYER != 0;
    let mut entries = Vec::with_capacity(count);
    let mut pos = 8;
    for _ in 0..count {
        let phys_offset = u64::from_le_bytes(raw[pos..pos + 8].try_into().unwrap());
        let phys_len = u32::from_le_bytes(raw[pos + 8..pos + 12].try_into().unwrap());
        let raw_len = u32::from_le_bytes(raw[pos + 12..pos + 16].try_into().unwrap());
        let kind = ChunkKind::from_u8(raw[pos + 16])?;
        let mut blake3 = [0u8; 32];
        blake3.copy_from_slice(&raw[pos + 17..pos + 49]);
        pos += 49;

        if raw_len == 0 || raw_len > max_chunk_len {
            return Err(VfsError::InvalidFormat(format!(
                "invalid chunk raw_len {raw_len}"
            )));
        }
        match kind {
            ChunkKind::Zero => {
                if phys_offset != 0 || phys_len != 0 {
                    return Err(VfsError::InvalidFormat(
                        "Zero chunk must have zero offset and length".into(),
                    ));
                }
            }
            ChunkKind::ParentRef => {
                if !is_delta {
                    return Err(VfsError::InvalidFormat(
                        "ParentRef chunk present in non-delta container".into(),
                    ));
                }
                if phys_offset != 0 || phys_len != 0 {
                    return Err(VfsError::InvalidFormat(
                        "ParentRef chunk must have zero offset and length".into(),
                    ));
                }
            }
            ChunkKind::Raw | ChunkKind::Zstd => {
                let end = phys_offset
                    .checked_add(u64::from(phys_len))
                    .ok_or_else(|| VfsError::InvalidFormat("chunk offset overflow".into()))?;
                if phys_offset < HEADER_SIZE as u64 || end > data_end {
                    return Err(VfsError::InvalidFormat(
                        "chunk payload bounds exceed file".into(),
                    ));
                }
                if kind == ChunkKind::Raw && phys_len != raw_len {
                    return Err(VfsError::InvalidFormat(
                        "Raw chunk phys_len != raw_len".into(),
                    ));
                }
            }
        }

        entries.push(ChunkEntry {
            phys_offset,
            phys_len,
            raw_len,
            kind,
            blake3,
        });
    }
    Ok(entries)
}

pub(crate) fn encode_manifest(entries: &[ManifestEntry]) -> VfsResult<Vec<u8>> {
    let mut out = Vec::new();
    out.extend_from_slice(&(entries.len() as u64).to_le_bytes());
    for e in entries {
        let path_bytes = e.path.as_bytes();
        let path_len = u32::try_from(path_bytes.len())
            .map_err(|_| VfsError::InvalidFormat("path exceeds u32".into()))?;
        let chunk_count = u32::try_from(e.chunk_indices.len())
            .map_err(|_| VfsError::InvalidFormat("chunk_ref_count exceeds u32".into()))?;
        out.push(e.kind as u8);
        out.extend_from_slice(&e.attributes.to_le_bytes());
        out.extend_from_slice(&e.size.to_le_bytes());
        out.extend_from_slice(&path_len.to_le_bytes());
        out.extend_from_slice(path_bytes);
        out.extend_from_slice(&chunk_count.to_le_bytes());
        for &ci in &e.chunk_indices {
            out.extend_from_slice(&ci.to_le_bytes());
        }
    }
    Ok(out)
}

fn decode_manifest(
    raw: &[u8],
    chunk_table: &[ChunkEntry],
    chunk_size: usize,
) -> VfsResult<Vec<ManifestEntry>> {
    if raw.len() < 8 {
        return Err(VfsError::InvalidFormat("truncated manifest".into()));
    }
    let entry_count = usize::try_from(u64::from_le_bytes(raw[0..8].try_into().unwrap()))
        .map_err(|_| VfsError::InvalidFormat("entry_count overflows usize".into()))?;
    if entry_count > MAX_ENTRY_COUNT {
        return Err(VfsError::InvalidFormat("entry_count exceeds limit".into()));
    }

    let mut pos = 8usize;
    let mut entries = Vec::with_capacity(entry_count);
    for _ in 0..entry_count {
        if pos + 1 + 4 + 8 + 4 > raw.len() {
            return Err(VfsError::InvalidFormat("truncated manifest entry".into()));
        }
        let kind = ManifestKind::from_u8(raw[pos])?;
        let attributes = u32::from_le_bytes(raw[pos + 1..pos + 5].try_into().unwrap());
        let size = u64::from_le_bytes(raw[pos + 5..pos + 13].try_into().unwrap());
        let path_len = u32::from_le_bytes(raw[pos + 13..pos + 17].try_into().unwrap()) as usize;
        pos += 17;

        if pos + path_len + 4 > raw.len() {
            return Err(VfsError::InvalidFormat("truncated manifest path".into()));
        }
        let path_str = std::str::from_utf8(&raw[pos..pos + path_len])
            .map_err(|_| VfsError::InvalidFormat("non-UTF-8 manifest path".into()))?;
        let path = normalize_path(path_str)?;
        if path.is_empty() || path != path_str {
            return Err(VfsError::InvalidFormat(format!(
                "unnormalized manifest path '{path_str}'"
            )));
        }
        pos += path_len;

        let chunk_count = u32::from_le_bytes(raw[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        let bytes_needed = chunk_count
            .checked_mul(4)
            .ok_or_else(|| VfsError::InvalidFormat("chunk_ref_count overflow".into()))?;
        if pos + bytes_needed > raw.len() {
            return Err(VfsError::InvalidFormat(
                "truncated manifest chunk indices".into(),
            ));
        }

        let mut chunk_indices = Vec::with_capacity(chunk_count);
        let mut sum_bytes = 0u64;
        for i in 0..chunk_count {
            let ci = u32::from_le_bytes(raw[pos + i * 4..pos + i * 4 + 4].try_into().unwrap());
            let chunk = chunk_table.get(ci as usize).ok_or_else(|| {
                VfsError::InvalidFormat(format!("manifest chunk index {ci} out of bounds"))
            })?;
            if i + 1 < chunk_count && chunk.raw_len as usize != chunk_size {
                return Err(VfsError::InvalidFormat(
                    "non-trailing chunk is smaller than chunk_size".into(),
                ));
            }
            sum_bytes += u64::from(chunk.raw_len);
            chunk_indices.push(ci);
        }
        pos += bytes_needed;

        if kind == ManifestKind::File {
            if sum_bytes != size {
                return Err(VfsError::InvalidFormat(format!(
                    "file '{path}' size {size} does not match chunk sum {sum_bytes}"
                )));
            }
        } else if size != 0 || !chunk_indices.is_empty() {
            return Err(VfsError::InvalidFormat(format!(
                "non-file entry '{path}' has non-zero size or chunks"
            )));
        }

        entries.push(ManifestEntry {
            kind,
            attributes,
            size,
            path,
            chunk_indices,
        });
    }

    if pos != raw.len() {
        return Err(VfsError::InvalidFormat("trailing bytes in manifest".into()));
    }
    Ok(entries)
}

pub(crate) fn encode_merkle_section(chunk_table: &[ChunkEntry]) -> Vec<u8> {
    let leaf_count = chunk_table.len() as u64;
    let mut level: Vec<[u8; 32]> = if chunk_table.is_empty() {
        let mut h = blake3::Hasher::new();
        h.update(&[0x00]);
        vec![*h.finalize().as_bytes()]
    } else {
        chunk_table
            .iter()
            .map(|c| {
                let mut h = blake3::Hasher::new();
                h.update(&[0x00]);
                h.update(&c.blake3);
                *h.finalize().as_bytes()
            })
            .collect()
    };

    let mut internal_nodes: Vec<[u8; 32]> = Vec::new();
    if level.len() == 1 {
        internal_nodes.push(level[0]);
    } else {
        while level.len() > 1 {
            let mut next = Vec::with_capacity(level.len().div_ceil(2));
            for pair in level.chunks(2) {
                if pair.len() == 2 {
                    let mut h = blake3::Hasher::new();
                    h.update(&[0x01]);
                    h.update(&pair[0]);
                    h.update(&pair[1]);
                    let node = *h.finalize().as_bytes();
                    internal_nodes.push(node);
                    next.push(node);
                } else {
                    next.push(pair[0]);
                }
            }
            level = next;
        }
    }

    let mut out = Vec::with_capacity(16 + internal_nodes.len() * 32);
    out.extend_from_slice(&leaf_count.to_le_bytes());
    out.extend_from_slice(&(internal_nodes.len() as u64).to_le_bytes());
    for node in internal_nodes {
        out.extend_from_slice(&node);
    }
    out
}

pub(crate) fn build_info(
    flags: u16,
    chunk_shift: u8,
    parent_root_hash: [u8; 32],
    root_hash: [u8; 32],
    chunk_table: &[ChunkEntry],
    manifest: &[ManifestEntry],
    container_bytes: u64,
) -> SzvdInfo {
    let mut file_count = 0u64;
    let mut dir_count = 0u64;
    let mut whiteout_count = 0u64;
    let mut uncompressed_bytes = 0u64;
    for entry in manifest {
        match entry.kind {
            ManifestKind::File => {
                file_count += 1;
                uncompressed_bytes += entry.size;
            }
            ManifestKind::Directory => dir_count += 1,
            ManifestKind::Whiteout => whiteout_count += 1,
        }
    }

    let mut zero_chunks = 0u64;
    let mut raw_chunks = 0u64;
    let mut zstd_chunks = 0u64;
    let mut parent_ref_chunks = 0u64;
    let mut compressed_payload_bytes = 0u64;
    for c in chunk_table {
        match c.kind {
            ChunkKind::Zero => zero_chunks += 1,
            ChunkKind::Raw => {
                raw_chunks += 1;
                compressed_payload_bytes += u64::from(c.phys_len);
            }
            ChunkKind::Zstd => {
                zstd_chunks += 1;
                compressed_payload_bytes += u64::from(c.phys_len);
            }
            ChunkKind::ParentRef => parent_ref_chunks += 1,
        }
    }

    SzvdInfo {
        version: FORMAT_VERSION,
        flags,
        chunk_size: 1u32 << chunk_shift,
        file_count,
        dir_count,
        whiteout_count,
        chunk_count: chunk_table.len() as u64,
        uncompressed_bytes,
        compressed_payload_bytes,
        container_bytes,
        zero_chunks,
        raw_chunks,
        zstd_chunks,
        parent_ref_chunks,
        root_hash,
        parent_root_hash,
    }
}
