//! Shader modules held in RAM, host object counts and memory waiting to be freed.

use std::sync::{Arc, Mutex, Weak};

use crate::shader::ShaderCache;
use crate::shader_word_store::SpirvWordStore;

use super::blobs::BlobLedger;

/// Compiled modules held by the live in-memory shader caches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShaderCacheWalk {
    pub modules: u64,
    /// Payload of modules stored zstd-compressed and held in memory.
    pub compressed_bytes: u64,
    /// Payload of modules that left memory for the scratch file.
    pub cold_bytes: u64,
    /// Words of modules stored uncompressed.
    pub raw_bytes: u64,
    /// The part of `raw_bytes` that is the same allocation a resolved pipeline holds, so already
    /// in the resolved SPIR-V total.
    pub raw_in_resolved_spirv_bytes: u64,
}

/// Live image views and descriptor tokens, read from the structures that own them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ViewWalk {
    /// Views held by cached inline Xbox textures.
    pub inline_live: u64,
    /// Views registered for an inline texture the cache no longer knows.
    pub inline_unindexed: u64,
    /// Views of evicted inline textures awaiting destruction.
    pub inline_retired: u64,
    /// Shader views over resource textures (Xbox and Windows descriptor paths).
    pub resource_child: u64,
    /// Interned descriptor tokens that still resolve.
    pub tokens_live: u64,
    /// The part of `tokens_live` that refers to a texture view.
    pub tokens_texture_view: u64,
    /// Token table length, including invalidated entries.
    pub token_slots: u64,
    /// Views the full token table gave no token.
    pub tokens_refused: u64,
    /// Table rows that hold a buffer view, which should have travelled in its token.
    pub token_buffer_rows: u64,
}

/// Objects released by the title but not yet destroyed. All are still counted by the host totals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PendingFreeWalk {
    pub buffers: u64,
    pub buffer_bytes: u64,
    pub textures: u64,
    pub texture_bytes: u64,
    /// Retired RTV/DSV views.
    pub image_views: u64,
    pub inline_textures: u64,
    pub inline_texture_bytes: u64,
    pub staging_inflight: u64,
    pub staging_inflight_bytes: u64,
    /// Idle staging buffers kept for reuse.
    pub staging_pooled: u64,
    pub staging_pooled_bytes: u64,
}

static SHADER_CACHES: Mutex<Vec<Weak<ShaderCache>>> = Mutex::new(Vec::new());

/// Make a shader cache visible to later snapshots. Devices sharing a cache register it once.
pub(crate) fn register_shader_cache(cache: &Arc<ShaderCache>) {
    let mut caches = SHADER_CACHES.lock().unwrap_or_else(|p| p.into_inner());
    caches.retain(|c| c.strong_count() > 0);
    if !caches.iter().any(|c| c.as_ptr() == Arc::as_ptr(cache)) {
        caches.push(Arc::downgrade(cache));
    }
}

pub(super) fn walk_shader_caches() -> ShaderCacheWalk {
    let caches: Vec<Arc<ShaderCache>> = SHADER_CACHES
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .iter()
        .filter_map(Weak::upgrade)
        .collect();
    walk_caches(&caches, BlobLedger::process())
}

/// Non-blocking variant of [`walk_shader_caches`]. Returns `Err(reason)` immediately when any
/// shader-cache or blob-ledger lock is contended.
pub(super) fn try_walk_shader_caches() -> Result<ShaderCacheWalk, &'static str> {
    let caches: Vec<Arc<ShaderCache>> = match SHADER_CACHES.try_lock() {
        Ok(guard) => guard.iter().filter_map(Weak::upgrade).collect(),
        Err(std::sync::TryLockError::Poisoned(p)) => {
            p.into_inner().iter().filter_map(Weak::upgrade).collect()
        }
        Err(std::sync::TryLockError::WouldBlock) => {
            return Err("shader_cache registry lock held");
        }
    };
    try_walk_caches(&caches, BlobLedger::process())
}

pub(super) fn try_walk_caches(
    caches: &[Arc<ShaderCache>],
    blobs: &BlobLedger,
) -> Result<ShaderCacheWalk, &'static str> {
    let mut walk = ShaderCacheWalk::default();
    let mut raw: Vec<(usize, u64)> = Vec::new();
    for cache in caches {
        let visited = cache.try_for_each_compiled_store(|store| {
            walk.modules += 1;
            match store {
                SpirvWordStore::Raw(words) => raw.push((
                    Arc::as_ptr(words) as usize,
                    (words.capacity() * size_of::<u32>()) as u64,
                )),
                SpirvWordStore::Zstd { compressed, .. } => {
                    let held = compressed.in_memory();
                    walk.compressed_bytes += held as u64;
                    walk.cold_bytes += (compressed.len() - held) as u64;
                }
            }
        });
        if !visited {
            return Err("shader_cache modules lock held");
        }
    }
    raw.sort_unstable();
    raw.dedup();
    walk.raw_bytes = raw.iter().map(|&(_, bytes)| bytes).sum();
    walk.raw_in_resolved_spirv_bytes = blobs
        .try_resolved_bytes_of(&raw)
        .ok_or("blob_ledger spirv_sets lock held")?;
    Ok(walk)
}

pub(super) fn walk_caches(caches: &[Arc<ShaderCache>], blobs: &BlobLedger) -> ShaderCacheWalk {
    let mut walk = ShaderCacheWalk::default();
    let mut raw: Vec<(usize, u64)> = Vec::new();
    for cache in caches {
        cache.for_each_compiled_store(|store| {
            walk.modules += 1;
            match store {
                SpirvWordStore::Raw(words) => raw.push((
                    Arc::as_ptr(words) as usize,
                    (words.capacity() * size_of::<u32>()) as u64,
                )),
                SpirvWordStore::Zstd { compressed, .. } => {
                    let held = compressed.in_memory();
                    walk.compressed_bytes += held as u64;
                    walk.cold_bytes += (compressed.len() - held) as u64;
                }
            }
        });
    }
    raw.sort_unstable();
    raw.dedup();
    walk.raw_bytes = raw.iter().map(|&(_, bytes)| bytes).sum();
    walk.raw_in_resolved_spirv_bytes = blobs.resolved_bytes_of(&raw);
    walk
}
