//! Stackable base + delta overlay [`TitleVfs`] with whiteout tombstones.

use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

use crate::error::{VfsError, VfsResult};
use crate::path::{ancestors, normalize_path};
use crate::vfs::{
    TitleVfs, VerifyReport, VfsDirEntry, VfsFileHandle, VfsMetadata, VfsNodeKind, next_vfs_id,
};

#[derive(Debug, Clone, Copy)]
struct LayeredHandleEntry {
    layer_idx: usize,
    inner: VfsFileHandle,
}

/// Composite [`TitleVfs`] stacking a base layer with zero or more delta/overlay
/// layers (ordered bottom-to-top).
///
/// Higher layers shadow lower layers, `.szvd` whiteout tombstones hide deleted
/// files/directories from lower layers, and delta `ChunkKind::ParentRef` chunks
/// resolve cleanly against lower `.szvd` layers.
pub struct LayeredVfs {
    vfs_id: u64,
    layers: Vec<Arc<dyn TitleVfs>>,
    handles: RwLock<Vec<LayeredHandleEntry>>,
}

impl std::fmt::Debug for LayeredVfs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LayeredVfs")
            .field("vfs_id", &self.vfs_id)
            .field("layer_count", &self.layers.len())
            .finish()
    }
}

impl LayeredVfs {
    /// Construct a [`LayeredVfs`] from layers ordered bottom (base) to top (newest overlay).
    pub fn new(layers: Vec<Arc<dyn TitleVfs>>) -> VfsResult<Self> {
        if layers.is_empty() {
            return Err(VfsError::InvalidFormat(
                "LayeredVfs requires at least one layer".into(),
            ));
        }
        Ok(Self {
            vfs_id: next_vfs_id(),
            layers,
            handles: RwLock::new(Vec::new()),
        })
    }

    /// Push a higher-priority overlay layer onto the top of the stack.
    pub fn push_layer(&mut self, layer: Arc<dyn TitleVfs>) {
        self.layers.push(layer);
    }

    /// Number of mounted layers.
    #[must_use]
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    fn resolve_layer_for_path(&self, norm: &str) -> VfsResult<usize> {
        for (idx, layer) in self.layers.iter().enumerate().rev() {
            if let Some(szvd) = layer.as_szvd()
                && szvd.has_whiteout_or_ancestor(norm)
            {
                return Err(VfsError::NotFound(norm.to_string()));
            }
            match layer.stat(norm) {
                Ok(_) => return Ok(idx),
                Err(VfsError::NotFound(_)) => continue,
                Err(e) => return Err(e),
            }
        }
        Err(VfsError::NotFound(norm.to_string()))
    }

    fn resolve_parent_chunk(
        &self,
        from_layer: usize,
        blake3: &[u8; 32],
        raw_len: u32,
    ) -> VfsResult<Arc<[u8]>> {
        for layer in self.layers[..from_layer].iter().rev() {
            if let Some(szvd) = layer.as_szvd()
                && let Some(bytes) = szvd.read_chunk_by_hash(blake3, raw_len)?
            {
                return Ok(bytes);
            }
        }
        Err(VfsError::IntegrityMismatch(
            "ParentRef chunk not found in any lower layer".into(),
        ))
    }
}

impl TitleVfs for LayeredVfs {
    fn open(&self, path: &str) -> VfsResult<VfsFileHandle> {
        let norm = normalize_path(path)?;
        let layer_idx = self.resolve_layer_for_path(&norm)?;
        let inner = self.layers[layer_idx].open(&norm)?;
        let mut guard = self.handles.write().map_err(|_| VfsError::InvalidHandle)?;
        let entry_id = guard.len() as u64;
        guard.push(LayeredHandleEntry { layer_idx, inner });
        Ok(VfsFileHandle {
            vfs_id: self.vfs_id,
            entry_id,
            size: inner.size(),
        })
    }

    fn read_at(&self, handle: &VfsFileHandle, offset: u64, buf: &mut [u8]) -> VfsResult<usize> {
        if handle.vfs_id != self.vfs_id {
            return Err(VfsError::InvalidHandle);
        }
        let mapped = {
            let guard = self.handles.read().map_err(|_| VfsError::InvalidHandle)?;
            *guard
                .get(handle.entry_id as usize)
                .ok_or(VfsError::InvalidHandle)?
        };
        let layer = &self.layers[mapped.layer_idx];
        if let Some(szvd) = layer.as_szvd() {
            szvd.read_at_with_resolver(&mapped.inner, offset, buf, |hash, raw_len| {
                self.resolve_parent_chunk(mapped.layer_idx, hash, raw_len)
            })
        } else {
            layer.read_at(&mapped.inner, offset, buf)
        }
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
        let layer_idx = self.resolve_layer_for_path(&norm)?;
        self.layers[layer_idx].stat(&norm)
    }

    fn read_dir(&self, path: &str) -> VfsResult<Vec<VfsDirEntry>> {
        let norm = normalize_path(path)?;
        if !norm.is_empty() {
            let top_idx = self.resolve_layer_for_path(&norm)?;
            let meta = self.layers[top_idx].stat(&norm)?;
            if meta.kind != VfsNodeKind::Directory {
                return Err(VfsError::KindMismatch {
                    path: norm,
                    expected: "directory",
                });
            }
        }

        // Merge entries bottom-to-top using case-folded keys so overlays and
        // whiteouts operate consistently with case-insensitive title lookups.
        let norm_lower = norm.to_lowercase();
        let norm_ancestors: Vec<String> = ancestors(&norm_lower)
            .into_iter()
            .map(str::to_string)
            .collect();
        let mut merged: BTreeMap<String, VfsDirEntry> = BTreeMap::new();
        for layer in &self.layers {
            if let Some(szvd) = layer.as_szvd() {
                for wh in szvd.whiteouts() {
                    let wh_lower = wh.to_lowercase();
                    if !norm_lower.is_empty()
                        && (wh_lower == norm_lower || norm_ancestors.contains(&wh_lower))
                    {
                        merged.clear();
                    }
                    merged.retain(|k, entry| {
                        let entry_lower = entry.path.to_lowercase();
                        entry_lower != wh_lower
                            && !ancestors(&entry_lower).contains(&wh_lower.as_str())
                            && k != &wh_lower
                    });
                }
            }

            match layer.read_dir(&norm) {
                Ok(entries) => {
                    for entry in entries {
                        merged.insert(entry.name.to_lowercase(), entry);
                    }
                }
                Err(VfsError::NotFound(_)) => continue,
                Err(e) => return Err(e),
            }
        }

        let mut out: Vec<VfsDirEntry> = merged.into_values().collect();
        out.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(out)
    }

    fn verify(&self) -> VfsResult<VerifyReport> {
        let mut total_files = 0u64;
        let mut total_chunks = 0u64;
        let mut total_bytes = 0u64;
        let mut all_merkle = true;
        let mut last_root = [0u8; 32];

        for (idx, layer) in self.layers.iter().enumerate() {
            let report = if let Some(szvd) = layer.as_szvd()
                && szvd.is_delta()
            {
                let mut base_reader = None;
                for lower in self.layers[..idx].iter().rev() {
                    if let Some(candidate) = lower.as_szvd()
                        && candidate.root_hash() == szvd.parent_root_hash()
                    {
                        base_reader = Some(candidate);
                        break;
                    }
                }
                match base_reader {
                    Some(base) => szvd.verify_with_base(base)?,
                    None => szvd.verify()?,
                }
            } else {
                match layer.verify() {
                    Ok(r) => r,
                    Err(VfsError::Unsupported(_)) => continue,
                    Err(e) => return Err(e),
                }
            };
            total_files += report.files_verified;
            total_chunks += report.chunks_verified;
            total_bytes += report.bytes_verified;
            all_merkle &= report.merkle_verified;
            last_root = report.root_hash;
        }

        Ok(VerifyReport {
            files_verified: total_files,
            chunks_verified: total_chunks,
            bytes_verified: total_bytes,
            root_hash: last_root,
            merkle_verified: all_merkle,
        })
    }
}
