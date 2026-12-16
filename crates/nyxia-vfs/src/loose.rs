//! Loose host-directory implementation of [`TitleVfs`].

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use crate::error::{VfsError, VfsResult};
use crate::path::{CaseIndex, normalize_path, split_parent};
use crate::vfs::{
    TitleVfs, VerifyReport, VfsDirEntry, VfsFileHandle, VfsMetadata, VfsNodeKind, next_vfs_id,
    pread_some,
};

#[derive(Debug, Clone)]
struct LooseNode {
    norm_path: String,
    host_path: PathBuf,
    kind: VfsNodeKind,
    size: u64,
    attributes: u32,
}

/// [`TitleVfs`] backed by an unpacked directory tree on the host filesystem.
///
/// File lookups resolve exact-case matches first and fall back to
/// case-insensitive matches. File reads use lock-free positional OS I/O after a
/// brief shared read-lock lookup of the open `Arc<File>`.
#[derive(Debug)]
pub struct LooseDirVfs {
    vfs_id: u64,
    root: PathBuf,
    nodes: Vec<LooseNode>,
    index: CaseIndex<usize>,
    children: BTreeMap<String, Vec<usize>>,
    open_files: RwLock<Vec<Arc<File>>>,
}

impl LooseDirVfs {
    /// Mount `root` as a read-only [`LooseDirVfs`].
    pub fn open(root: impl AsRef<Path>) -> VfsResult<Self> {
        let root = root.as_ref().to_path_buf();
        let meta = fs::metadata(&root)?;
        if !meta.is_dir() {
            return Err(VfsError::KindMismatch {
                path: root.display().to_string(),
                expected: "directory",
            });
        }

        let mut nodes = Vec::new();
        let mut index = CaseIndex::default();
        let mut children: BTreeMap<String, Vec<usize>> = BTreeMap::new();

        // Root directory entry at index 0.
        nodes.push(LooseNode {
            norm_path: String::new(),
            host_path: root.clone(),
            kind: VfsNodeKind::Directory,
            size: 0,
            attributes: 0,
        });
        index.insert(String::new(), 0);
        children.insert(String::new(), Vec::new());

        collect_dir(&root, "", &mut nodes, &mut index, &mut children)?;

        Ok(Self {
            vfs_id: next_vfs_id(),
            root,
            nodes,
            index,
            children,
            open_files: RwLock::new(Vec::new()),
        })
    }

    /// Root host directory path.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    fn resolve(&self, path: &str) -> VfsResult<&LooseNode> {
        let norm = normalize_path(path)?;
        let (_, &idx) = self
            .index
            .get(&norm)
            .ok_or_else(|| VfsError::NotFound(norm))?;
        Ok(&self.nodes[idx])
    }
}

fn collect_dir(
    dir: &Path,
    prefix: &str,
    nodes: &mut Vec<LooseNode>,
    index: &mut CaseIndex<usize>,
    children: &mut BTreeMap<String, Vec<usize>>,
) -> VfsResult<()> {
    let mut entries: Vec<(String, PathBuf, fs::Metadata)> = Vec::new();
    for res in fs::read_dir(dir)? {
        let entry = res?;
        let name = entry
            .file_name()
            .into_string()
            .map_err(|_| VfsError::InvalidPath("non-UTF-8 filename in directory".to_string()))?;
        let host_path = entry.path();
        let meta = fs::metadata(&host_path)?;
        entries.push((name, host_path, meta));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    for (name, host_path, meta) in entries {
        let norm_path = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{prefix}/{name}")
        };
        let attributes = u32::from(meta.permissions().readonly());
        let kind = if meta.is_dir() {
            VfsNodeKind::Directory
        } else if meta.is_file() {
            VfsNodeKind::File
        } else {
            continue;
        };
        let size = if kind == VfsNodeKind::File {
            meta.len()
        } else {
            0
        };

        let idx = nodes.len();
        nodes.push(LooseNode {
            norm_path: norm_path.clone(),
            host_path: host_path.clone(),
            kind,
            size,
            attributes,
        });
        index.insert(norm_path.clone(), idx);
        let parent = split_parent(&norm_path).map_or("", |(p, _)| p).to_string();
        children.entry(parent).or_default().push(idx);

        if kind == VfsNodeKind::Directory {
            children.entry(norm_path.clone()).or_default();
            collect_dir(&host_path, &norm_path, nodes, index, children)?;
        }
    }

    Ok(())
}

impl TitleVfs for LooseDirVfs {
    fn open(&self, path: &str) -> VfsResult<VfsFileHandle> {
        let node = self.resolve(path)?;
        if node.kind != VfsNodeKind::File {
            return Err(VfsError::KindMismatch {
                path: node.norm_path.clone(),
                expected: "file",
            });
        }
        let file = Arc::new(File::open(&node.host_path)?);
        let mut guard = self
            .open_files
            .write()
            .map_err(|_| VfsError::InvalidHandle)?;
        let entry_id = guard.len() as u64;
        guard.push(file);
        Ok(VfsFileHandle {
            vfs_id: self.vfs_id,
            entry_id,
            size: node.size,
        })
    }

    fn read_at(&self, handle: &VfsFileHandle, offset: u64, buf: &mut [u8]) -> VfsResult<usize> {
        if handle.vfs_id != self.vfs_id {
            return Err(VfsError::InvalidHandle);
        }
        if buf.is_empty() || offset >= handle.size {
            return Ok(0);
        }
        let file = {
            let guard = self
                .open_files
                .read()
                .map_err(|_| VfsError::InvalidHandle)?;
            guard
                .get(handle.entry_id as usize)
                .cloned()
                .ok_or(VfsError::InvalidHandle)?
        };
        let remaining = (handle.size - offset).min(buf.len() as u64) as usize;
        Ok(pread_some(&file, offset, &mut buf[..remaining])?)
    }

    fn stat(&self, path: &str) -> VfsResult<VfsMetadata> {
        let node = self.resolve(path)?;
        Ok(VfsMetadata {
            size: node.size,
            kind: node.kind,
            attributes: node.attributes,
        })
    }

    fn read_dir(&self, path: &str) -> VfsResult<Vec<VfsDirEntry>> {
        let node = self.resolve(path)?;
        if node.kind != VfsNodeKind::Directory {
            return Err(VfsError::KindMismatch {
                path: node.norm_path.clone(),
                expected: "directory",
            });
        }
        let mut seen = BTreeSet::new();
        let mut out = Vec::new();
        if let Some(child_ids) = self.children.get(&node.norm_path) {
            for &idx in child_ids {
                let child = &self.nodes[idx];
                if !seen.insert(child.norm_path.clone()) {
                    continue;
                }
                let name = split_parent(&child.norm_path)
                    .map_or(child.norm_path.as_str(), |(_, n)| n)
                    .to_string();
                out.push(VfsDirEntry {
                    name,
                    path: child.norm_path.clone(),
                    kind: child.kind,
                    size: child.size,
                    attributes: child.attributes,
                });
            }
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(out)
    }

    fn verify(&self) -> VfsResult<VerifyReport> {
        Err(VfsError::Unsupported(
            "loose directories do not carry .szvd integrity metadata",
        ))
    }
}
