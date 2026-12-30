//! Compressed SPIR-V blocks of the shader cache that leave private memory for a scratch file.
//!
//! Only a block the saved shader cache also holds may leave. A pass first writes its blocks and
//! reads each back, and only then drops their memory. Every later read is checked against the
//! block's digest. A wrong read ends the moving for this cache and brings the blocks back from
//! the saved cache by key; a write that fails only ends the moving. A process reloads the saved
//! cache for this at most [`MAX_CACHE_RELOADS`] times.
//!
//! The scratch file sits beside the shader cache. It is closed once no block is in it and none
//! may join, and its system removes it with the process at the latest.

use std::collections::HashMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock, Weak};

use nyxia_os::scratch::{HostScratch, NativeScratch, ScratchFile};

use crate::shader::{CachedShaderEntry, ShaderCache, ShaderCacheKey};
use crate::shader_word_store::SpirvWordStore;

/// The most one scratch file holds.
const SCRATCH_LIMIT: u64 = 2 << 30;
/// Free space the volume must have for a scratch file to be made.
const DISK_KEPT_FREE: u64 = 4 << 30;
/// Blocks below this stay: a file read would cost more than they hold.
const MIN_BLOCK: usize = 4096;
/// Reloads of a saved cache after a wrong read, over all caches of the process. A reload holds
/// the whole cache a second time for seconds; a disk that keeps giving wrong reads must not
/// cause one after another.
pub(crate) const MAX_CACHE_RELOADS: u32 = 1;
/// The wrong reads that have asked for a reload.
static CACHE_RELOADS: AtomicU32 = AtomicU32::new(0);

fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The compressed bytes of one module, in memory or in the scratch file. Clones are the same
/// block.
#[derive(Clone, Debug)]
pub(crate) struct ColdBytes(Arc<Block>);

#[derive(Debug)]
struct Block {
    len: usize,
    /// The saved shader cache holds these bytes' module.
    saved: AtomicBool,
    /// Atomic mirror of `matches!(at, At::Memory(_))` updated with `Ordering::Release` under
    /// `self.at` and read lock-free with `Ordering::Acquire` by [`ColdBytes::in_memory`].
    in_memory: AtomicBool,
    at: Mutex<At>,
}

#[derive(Debug)]
enum At {
    Memory(Arc<[u8]>),
    File {
        scratch: Arc<Scratch>,
        offset: u64,
        digest: [u8; 32],
    },
}

impl From<Arc<[u8]>> for ColdBytes {
    fn from(bytes: Arc<[u8]>) -> Self {
        Self(Arc::new(Block {
            len: bytes.len(),
            saved: AtomicBool::new(false),
            in_memory: AtomicBool::new(true),
            at: Mutex::new(At::Memory(bytes)),
        }))
    }
}

impl From<&[u8]> for ColdBytes {
    fn from(bytes: &[u8]) -> Self {
        Self::from(Arc::<[u8]>::from(bytes))
    }
}

impl ColdBytes {
    pub(crate) fn len(&self) -> usize {
        self.0.len
    }

    /// The bytes held in memory: all of them, or none once the block has left (lock-free).
    pub(crate) fn in_memory(&self) -> usize {
        if self.0.in_memory.load(Ordering::Acquire) {
            self.0.len
        } else {
            0
        }
    }

    pub(crate) fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    fn set_saved(&self, saved: bool) {
        self.0.saved.store(saved, Ordering::Release);
    }

    /// The bytes, read from the scratch file when the block has left.
    pub(crate) fn read(&self) -> Result<Arc<[u8]>, &'static str> {
        let (scratch, offset, digest) = match &*locked(&self.0.at) {
            At::Memory(bytes) => return Ok(Arc::clone(bytes)),
            At::File {
                scratch,
                offset,
                digest,
            } => (Arc::clone(scratch), *offset, *digest),
        };
        scratch.reads.fetch_add(1, Ordering::Relaxed);
        if let Ok(bytes) = scratch.read_at(offset, self.0.len)
            && *blake3::hash(&bytes).as_bytes() == digest
        {
            return Ok(bytes.into());
        }
        scratch.give_up();
        match &*locked(&self.0.at) {
            At::Memory(bytes) => Ok(Arc::clone(bytes)),
            At::File { .. } => Err("SPIR-V block could not be read back from the scratch file"),
        }
    }
}

/// The scratch file of one shader cache.
#[derive(Debug)]
pub(crate) struct Scratch {
    /// The saved cache, the second source of every block that left.
    cache_path: PathBuf,
    /// `None` once no block is in it and none may join.
    file: RwLock<Option<Box<dyn ScratchFile>>>,
    /// Where the next block goes.
    end: Mutex<u64>,
    /// Counts the reloads of saved caches.
    reloads: &'static AtomicU32,
    /// Set by the first wrong read; the blocks come back.
    failed: AtomicBool,
    /// Set when nothing more may leave.
    closed: AtomicBool,
    out: Mutex<Vec<(ShaderCacheKey, Weak<Block>)>>,
    reads: AtomicU64,
}

/// Remove scratch files that earlier processes left behind beside the shader cache.
pub fn remove_shader_scratch_leftovers(cache_path: &Path) {
    NativeScratch.remove_leftovers(&directory_of(cache_path));
}

/// The directory of a shader cache file.
fn directory_of(cache_path: &Path) -> PathBuf {
    cache_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map_or_else(|| PathBuf::from("."), Path::to_path_buf)
}

impl Scratch {
    fn create(
        host: &dyn HostScratch,
        cache_path: &Path,
        reloads: &'static AtomicU32,
    ) -> io::Result<Self> {
        Ok(Self {
            cache_path: cache_path.to_path_buf(),
            file: RwLock::new(Some(host.create(&directory_of(cache_path))?)),
            end: Mutex::new(0),
            reloads,
            failed: AtomicBool::new(false),
            closed: AtomicBool::new(false),
            out: Mutex::new(Vec::new()),
            reads: AtomicU64::new(0),
        })
    }

    fn read_at(&self, offset: u64, len: usize) -> io::Result<Vec<u8>> {
        let mut bytes = vec![0; len];
        self.with_file(|file| file.read_at(offset, &mut bytes))?;
        Ok(bytes)
    }

    fn with_file<T>(&self, io: impl FnOnce(&dyn ScratchFile) -> io::Result<T>) -> io::Result<T> {
        match &*self.file.read().unwrap_or_else(PoisonError::into_inner) {
            Some(file) => io(file.as_ref()),
            None => Err(io::Error::other("the scratch file is closed")),
        }
    }

    fn is_open(&self) -> bool {
        let file = self.file.read().unwrap_or_else(PoisonError::into_inner);
        file.is_some()
    }

    /// Close the file when `out`, the blocks that have left, has none in it any more. That
    /// gives its disk space back. Only once nothing may join.
    fn close_if_unused(&self, out: &[(ShaderCacheKey, Weak<Block>)]) {
        let used = out
            .iter()
            .filter_map(|(_, block)| block.upgrade())
            .any(|block| matches!(*locked(&block.at), At::File { .. }));
        if !used {
            *self.file.write().unwrap_or_else(PoisonError::into_inner) = None;
        }
    }

    /// Append `bytes` and read them back, returning where they are, or `None` when the file
    /// gave back something else.
    fn write(&self, bytes: &[u8]) -> io::Result<Option<u64>> {
        let offset = {
            let mut end = locked(&self.end);
            let offset = *end;
            self.with_file(|file| file.write_at(offset, bytes))?;
            *end = offset + bytes.len() as u64;
            offset
        };
        // A read that fails says as much against the file as one that gives other bytes.
        let read = self.read_at(offset, bytes.len());
        Ok(read.is_ok_and(|read| read == bytes).then_some(offset))
    }

    fn size(&self) -> u64 {
        *locked(&self.end)
    }

    /// Stop moving blocks out and bring back every one the saved cache still holds.
    fn give_up(&self) {
        // Held to the end, so that a second reader of a bad block waits for the blocks to be back.
        let mut list = locked(&self.out);
        self.closed.store(true, Ordering::Release);
        if self.failed.swap(true, Ordering::AcqRel) {
            return;
        }
        if list.iter().all(|(_, block)| block.strong_count() == 0) {
            eprintln!(
                "[nyxia-spvcache] warning: the shader scratch file gave a wrong read; no blocks \
                 are moved out"
            );
            self.close_if_unused(&list);
            return;
        }
        if self.reloads.fetch_add(1, Ordering::AcqRel) >= MAX_CACHE_RELOADS {
            eprintln!(
                "[nyxia-spvcache] warning: the shader scratch file gave a wrong read again; the \
                 saved cache is not reloaded, and no more blocks are moved out"
            );
            return;
        }
        let out = std::mem::take(&mut *list);
        let (saved, _) = crate::shader_disk_cache::load_shader_cache_from_path(&self.cache_path);
        let saved: HashMap<ShaderCacheKey, ColdBytes> =
            saved.compiled_blocks().into_iter().collect();
        let (mut restored, mut kept) = (0u64, Vec::new());
        for (key, block) in out {
            let Some(block) = block.upgrade() else {
                continue;
            };
            let mut at = locked(&block.at);
            let At::File { digest, .. } = &*at else {
                continue;
            };
            match saved.get(&key).and_then(|bytes| bytes.read().ok()) {
                Some(bytes)
                    if bytes.len() == block.len && *blake3::hash(&bytes).as_bytes() == *digest =>
                {
                    *at = At::Memory(bytes);
                    block.in_memory.store(true, Ordering::Release);
                    restored += 1;
                }
                _ => {
                    drop(at);
                    kept.push((key, Arc::downgrade(&block)));
                }
            }
        }
        eprintln!(
            "[nyxia-spvcache] warning: the shader scratch file gave a wrong read; restored={restored} \
             not_restored={}, no more blocks are moved out",
            kept.len()
        );
        *list = kept;
        self.close_if_unused(&list);
    }
}

/// Say whether the saved shader cache holds the modules of `entries`.
pub(crate) fn set_saved<'a>(entries: impl IntoIterator<Item = &'a CachedShaderEntry>, saved: bool) {
    for entry in entries {
        if let CachedShaderEntry::Compiled {
            words: SpirvWordStore::Zstd { compressed, .. },
            ..
        } = entry
        {
            compressed.set_saved(saved);
        }
    }
}

/// Where a [`ShaderCache`] keeps its scratch file.
#[derive(Debug, Default)]
pub(crate) struct ColdSlot(Mutex<Slot>);

/// Where scratch files and reloads come from; the process's own unless a test says otherwise.
#[derive(Clone, Copy)]
pub(crate) struct ColdHost<'a> {
    pub(crate) scratch: &'a dyn HostScratch,
    pub(crate) reloads: &'static AtomicU32,
}

impl ColdHost<'static> {
    fn native() -> Self {
        Self {
            scratch: &NativeScratch,
            reloads: &CACHE_RELOADS,
        }
    }
}

#[derive(Debug, Default)]
struct Slot {
    scratch: Option<Arc<Scratch>>,
    /// No scratch file could be made; none is tried again.
    refused: bool,
}

/// What one pass moved, and what is out in all.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShaderCacheColdMove {
    pub moved_modules: u64,
    pub moved_bytes: u64,
    /// Bytes written to the scratch file in all.
    pub file_bytes: u64,
    /// Reads of blocks that had left.
    pub reads: u64,
}

/// Blocks written to the scratch file and read back, their memory still held.
pub struct StagedShaderModules {
    scratch: Option<Arc<Scratch>>,
    /// Key, block, place in the file and digest.
    blocks: Vec<(ShaderCacheKey, ColdBytes, u64, [u8; 32])>,
    /// What ended the writing before every block was written.
    stopped: Option<io::Error>,
}

impl StagedShaderModules {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    /// What ended the writing early, if anything did. Nothing more is written after it.
    #[must_use]
    pub fn stopped(&self) -> Option<&io::Error> {
        self.stopped.as_ref()
    }

    /// Drop the memory of the staged blocks, all at once.
    #[must_use]
    pub fn release(self) -> ShaderCacheColdMove {
        let mut done = ShaderCacheColdMove::default();
        let Some(scratch) = self.scratch else {
            return done;
        };
        let mut out = locked(&scratch.out);
        if !scratch.failed.load(Ordering::Acquire) && scratch.is_open() {
            for (key, block, offset, digest) in self.blocks {
                let mut at = locked(&block.0.at);
                // Another pass may have staged the same block and released it first.
                if !matches!(*at, At::Memory(_)) {
                    continue;
                }
                out.push((key, Arc::downgrade(&block.0)));
                done.moved_modules += 1;
                done.moved_bytes += block.len() as u64;
                *at = At::File {
                    scratch: Arc::clone(&scratch),
                    offset,
                    digest,
                };
                block.0.in_memory.store(false, Ordering::Release);
            }
        }
        done.file_bytes = scratch.size();
        done.reads = scratch.reads.load(Ordering::Relaxed);
        done
    }
}

impl ShaderCache {
    /// Write the compressed words of every module the saved cache at `cache_path` holds into a
    /// scratch file beside it and read them back. [`StagedShaderModules::release`] then frees
    /// their memory.
    ///
    /// A cache has one saved file: `cache_path` must be the path it is saved to and loaded
    /// from, the same in every call. A module saved anywhere counts as held by it.
    ///
    /// # Errors
    /// The first time no scratch file can be made; every later pass is empty.
    pub fn stage_saved_modules_out(&self, cache_path: &Path) -> io::Result<StagedShaderModules> {
        self.stage_on(ColdHost::native(), cache_path)
    }

    pub(crate) fn stage_on(
        &self,
        host: ColdHost<'_>,
        cache_path: &Path,
    ) -> io::Result<StagedShaderModules> {
        let mut staged = StagedShaderModules {
            scratch: None,
            blocks: Vec::new(),
            stopped: None,
        };
        let mut slot = locked(&self.cold().0);
        if let Some(scratch) = &slot.scratch
            && scratch.closed.load(Ordering::Acquire)
        {
            // Blocks that left may have gone since.
            scratch.close_if_unused(&locked(&scratch.out));
            return Ok(staged);
        }
        if slot.refused
            || host
                .scratch
                .available_space(&directory_of(cache_path))
                .is_some_and(|free| free < DISK_KEPT_FREE)
        {
            return Ok(staged);
        }
        let candidates: Vec<(ShaderCacheKey, ColdBytes)> = self
            .compiled_blocks()
            .into_iter()
            .filter(|(_, block)| {
                block.len() >= MIN_BLOCK
                    && block.0.saved.load(Ordering::Acquire)
                    && block.in_memory() != 0
            })
            .collect();
        if candidates.is_empty() {
            return Ok(staged);
        }
        let scratch = match &slot.scratch {
            Some(scratch) => Arc::clone(scratch),
            None => {
                let made = Scratch::create(host.scratch, cache_path, host.reloads);
                let made = Arc::new(made.inspect_err(|_| slot.refused = true)?);
                slot.scratch = Some(Arc::clone(&made));
                made
            }
        };
        for (key, block) in candidates {
            if scratch.closed.load(Ordering::Acquire)
                || scratch.size() + block.len() as u64 > SCRATCH_LIMIT
            {
                break;
            }
            let bytes = match &*locked(&block.0.at) {
                At::Memory(bytes) => Arc::clone(bytes),
                At::File { .. } => continue,
            };
            match scratch.write(&bytes) {
                Ok(Some(offset)) => {
                    let digest = *blake3::hash(&bytes).as_bytes();
                    staged.blocks.push((key, block, offset, digest));
                }
                Ok(None) => {
                    staged.blocks.clear();
                    scratch.give_up();
                    break;
                }
                // A full disk says nothing about what was written before.
                Err(error) => {
                    scratch.closed.store(true, Ordering::Release);
                    staged.stopped = Some(error);
                    break;
                }
            }
        }
        staged.scratch = Some(scratch);
        Ok(staged)
    }

    /// Compiled modules whose words are out in the scratch file.
    #[must_use]
    pub fn modules_in_scratch(&self) -> usize {
        let blocks = self.compiled_blocks();
        blocks.iter().filter(|(_, b)| b.in_memory() == 0).count()
    }

    /// Drop from `entries`, and from this cache, the modules whose words are lost with the
    /// scratch file; they are translated again when next used. Returns how many there were.
    pub(crate) fn drop_unreadable(
        &self,
        entries: &mut Vec<(ShaderCacheKey, CachedShaderEntry)>,
    ) -> usize {
        let before = entries.len();
        entries.retain(|(key, entry)| match entry {
            CachedShaderEntry::Compiled {
                words: SpirvWordStore::Zstd { compressed, .. },
                ..
            } if compressed.read().is_err() => {
                self.evict_if_same(key, compressed);
                false
            }
            _ => true,
        });
        before - entries.len()
    }

    /// Bytes written to the scratch file so far.
    #[must_use]
    pub fn scratch_file_bytes(&self) -> u64 {
        locked(&self.cold().0)
            .scratch
            .as_ref()
            .map_or(0, |scratch| scratch.size())
    }

    /// The blocks of every compiled module that is held compressed, by key.
    pub(crate) fn compiled_blocks(&self) -> Vec<(ShaderCacheKey, ColdBytes)> {
        let mut blocks = Vec::new();
        self.for_each_compiled_entry(|key, store| {
            if let SpirvWordStore::Zstd { compressed, .. } = store {
                blocks.push((*key, compressed.clone()));
            }
        });
        blocks
    }
}

#[cfg(test)]
#[path = "shader_cold_blocks_tests.rs"]
mod tests;
