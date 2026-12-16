//! Library scanner for `.szvd` virtual disks, delta overlays, and loose directories.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use nyxia_vfs::{SzvdReader, szvd::FLAG_DELTA_LAYER};

/// Kind of library entry discovered in a configured title folder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntryKind {
    /// Standalone or base `.szvd` v1 archive.
    SzvdBase,
    /// Delta `.szvd` overlay referencing a parent container root hash.
    SzvdDelta,
    /// Unpacked loose title directory.
    LooseDir,
}

impl EntryKind {
    /// Short badge label for the entry kind.
    #[must_use]
    pub const fn badge_label(self) -> &'static str {
        match self {
            Self::SzvdBase => ".SZVD",
            Self::SzvdDelta => "DELTA",
            Self::LooseDir => "LOOSE",
        }
    }
}

/// Integrity verification state for a library entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerifyStatus {
    /// Not yet checked in this session.
    Unverified,
    /// Background BLAKE3 / Merkle verification is running.
    Verifying,
    /// Verified cleanly with matching BLAKE3 root digest.
    Verified { root_prefix: String },
    /// Integrity or I/O check failed.
    Failed(String),
}

/// Metadata record for one discovered library item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LibraryEntry {
    /// Human-friendly display title derived from file stem or directory name.
    pub display_name: String,
    /// Host path to the `.szvd` file or loose directory.
    pub path: PathBuf,
    /// Entry classification.
    pub kind: EntryKind,
    /// Uncompressed logical payload bytes.
    pub logical_bytes: u64,
    /// Actual bytes occupied on disk.
    pub container_bytes: u64,
    /// Number of files inside the container or loose directory.
    pub file_count: u64,
    /// Number of directories inside the container or loose directory.
    pub dir_count: u64,
    /// Number of whiteout tombstones (for delta overlays).
    pub whiteout_count: u64,
    /// `.szvd` chunk size in bytes (`0` for loose directories).
    pub chunk_size: u32,
    /// Total chunk count (`0` for loose directories).
    pub chunk_count: u64,
    /// Zero-eliminated chunk count.
    pub zero_chunks: u64,
    /// Raw uncompressed chunk count.
    pub raw_chunks: u64,
    /// Zstd-compressed chunk count.
    pub zstd_chunks: u64,
    /// Parent-referenced delta chunk count.
    pub parent_ref_chunks: u64,
    /// Full 64-char hex BLAKE3 root digest (`"loose-dir"` for loose folders).
    pub root_hash_hex: String,
    /// Full 64-char hex parent root digest (zeros for base/loose entries).
    pub parent_root_hash_hex: String,
    /// Current integrity verification state.
    pub verify_status: VerifyStatus,
    /// Paths of discovered delta overlays whose parent hash matches this base.
    pub delta_overlays: Vec<PathBuf>,
}

impl LibraryEntry {
    /// Percentage of logical storage saved on disk (`0.0..=100.0`).
    #[must_use]
    pub fn space_saved_pct(&self) -> f64 {
        if self.logical_bytes == 0 || self.container_bytes >= self.logical_bytes {
            0.0
        } else {
            ((self.logical_bytes - self.container_bytes) as f64 / self.logical_bytes as f64) * 100.0
        }
    }

    /// Abbreviated 12-character root digest prefix for compact table/card display.
    #[must_use]
    pub fn root_hash_prefix(&self) -> &str {
        if self.kind == EntryKind::LooseDir {
            "unpacked"
        } else if self.root_hash_hex.len() >= 12 {
            &self.root_hash_hex[..12]
        } else {
            &self.root_hash_hex
        }
    }
}

/// Output of scanning configured library folders.
#[derive(Debug, Default, Clone)]
pub struct ScanResult {
    /// Discovered `.szvd` archives and loose directories, deterministically sorted.
    pub entries: Vec<LibraryEntry>,
    /// Non-fatal directory/file read warnings encountered during scanning.
    pub warnings: Vec<String>,
}

/// Scan all configured `dirs` for `.szvd` archives and immediate loose subdirectories.
#[must_use]
pub fn scan_library_dirs(dirs: &[PathBuf]) -> ScanResult {
    let mut result = ScanResult::default();
    let mut seen_paths = std::collections::HashSet::new();

    for dir in dirs {
        if !dir.is_dir() {
            result.warnings.push(format!(
                "Library folder does not exist or is not a directory: {}",
                dir.display()
            ));
            continue;
        }
        let read_dir = match fs::read_dir(dir) {
            Ok(rd) => rd,
            Err(err) => {
                result
                    .warnings
                    .push(format!("Cannot read {}: {err}", dir.display()));
                continue;
            }
        };

        let mut children: Vec<PathBuf> = Vec::new();
        for item in read_dir.flatten() {
            children.push(item.path());
        }
        children.sort();

        for path in children {
            let canonical = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
            if !seen_paths.insert(canonical) {
                continue;
            }
            if path.is_file() && is_szvd_file(&path) {
                match inspect_szvd(&path) {
                    Ok(entry) => result.entries.push(entry),
                    Err(err) => result
                        .warnings
                        .push(format!("Skipped {}: {err}", path.display())),
                }
            } else if path.is_dir() {
                let entry = inspect_loose_dir(&path);
                result.entries.push(entry);
            }
        }
    }

    // Link discovered delta overlays onto matching base archives by root hash.
    let mut base_index_by_root: HashMap<String, usize> = HashMap::new();
    for (idx, entry) in result.entries.iter().enumerate() {
        if entry.kind == EntryKind::SzvdBase {
            base_index_by_root.insert(entry.root_hash_hex.clone(), idx);
        }
    }
    let delta_links: Vec<(usize, PathBuf)> = result
        .entries
        .iter()
        .filter(|e| e.kind == EntryKind::SzvdDelta)
        .filter_map(|delta| {
            base_index_by_root
                .get(&delta.parent_root_hash_hex)
                .map(|&base_idx| (base_idx, delta.path.clone()))
        })
        .collect();
    for (base_idx, overlay_path) in delta_links {
        result.entries[base_idx].delta_overlays.push(overlay_path);
    }

    result.entries.sort_by(|a, b| {
        a.display_name
            .to_ascii_lowercase()
            .cmp(&b.display_name.to_ascii_lowercase())
            .then_with(|| a.path.cmp(&b.path))
    });
    result
}

fn is_szvd_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("szvd"))
}

fn inspect_szvd(path: &Path) -> Result<LibraryEntry, String> {
    let reader = SzvdReader::open(path).map_err(|e| e.to_string())?;
    let info = reader.info();
    let is_delta = (info.flags & FLAG_DELTA_LAYER) != 0 || info.parent_root_hash != [0u8; 32];
    let display_name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("Untitled Archive")
        .to_string();

    Ok(LibraryEntry {
        display_name,
        path: path.to_path_buf(),
        kind: if is_delta {
            EntryKind::SzvdDelta
        } else {
            EntryKind::SzvdBase
        },
        logical_bytes: info.uncompressed_bytes,
        container_bytes: info.container_bytes,
        file_count: info.file_count,
        dir_count: info.dir_count,
        whiteout_count: info.whiteout_count,
        chunk_size: info.chunk_size,
        chunk_count: info.chunk_count,
        zero_chunks: info.zero_chunks,
        raw_chunks: info.raw_chunks,
        zstd_chunks: info.zstd_chunks,
        parent_ref_chunks: info.parent_ref_chunks,
        root_hash_hex: encode_hex(&info.root_hash),
        parent_root_hash_hex: encode_hex(&info.parent_root_hash),
        verify_status: VerifyStatus::Unverified,
        delta_overlays: Vec::new(),
    })
}

fn inspect_loose_dir(path: &Path) -> LibraryEntry {
    let mut logical_bytes = 0u64;
    let mut file_count = 0u64;
    let mut dir_count = 0u64;
    walk_loose_stats(path, &mut logical_bytes, &mut file_count, &mut dir_count);

    let display_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("Loose Directory")
        .to_string();

    LibraryEntry {
        display_name,
        path: path.to_path_buf(),
        kind: EntryKind::LooseDir,
        logical_bytes,
        container_bytes: logical_bytes,
        file_count,
        dir_count,
        whiteout_count: 0,
        chunk_size: 0,
        chunk_count: 0,
        zero_chunks: 0,
        raw_chunks: 0,
        zstd_chunks: 0,
        parent_ref_chunks: 0,
        root_hash_hex: String::from("loose-dir"),
        parent_root_hash_hex: String::new(),
        verify_status: VerifyStatus::Unverified,
        delta_overlays: Vec::new(),
    }
}

fn walk_loose_stats(dir: &Path, bytes: &mut u64, files: &mut u64, dirs: &mut u64) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        if ft.is_dir() {
            *dirs += 1;
            walk_loose_stats(&entry.path(), bytes, files, dirs);
        } else if ft.is_file() {
            *files += 1;
            if let Ok(meta) = entry.metadata() {
                *bytes = bytes.saturating_add(meta.len());
            }
        }
    }
}

/// Format a byte count using binary IEC units (`GiB`, `MiB`, `KiB`, `B`).
#[must_use]
pub fn format_iec_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GiB", b / GIB)
    } else if b >= MIB {
        format!("{:.1} MiB", b / MIB)
    } else if b >= KIB {
        format!("{:.1} KiB", b / KIB)
    } else {
        format!("{bytes} B")
    }
}

/// Encode bytes as lowercase hex.
#[must_use]
pub fn encode_hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Synthetic clean-room library entries used exclusively for `--dump-ui-png`
/// golden regression captures (zero real titles or host paths).
#[must_use]
pub fn synthetic_showcase_entries() -> Vec<LibraryEntry> {
    const GIB: u64 = 1024 * 1024 * 1024;
    vec![
        LibraryEntry {
            display_name: "Homebrew Sample".to_string(),
            path: PathBuf::from("./library/homebrew_sample.szvd"),
            kind: EntryKind::SzvdBase,
            logical_bytes: (42.8 * GIB as f64) as u64,
            container_bytes: (24.1 * GIB as f64) as u64,
            file_count: 1420,
            dir_count: 68,
            whiteout_count: 0,
            chunk_size: 128 * 1024,
            chunk_count: 350_617,
            zero_chunks: 18_420,
            raw_chunks: 4_112,
            zstd_chunks: 328_085,
            parent_ref_chunks: 0,
            root_hash_hex: "8f3a91c0d4e27b55a19c084e6f12d390b7a4c21e8890f123456789abcdef0123"
                .to_string(),
            parent_root_hash_hex: "0".repeat(64),
            verify_status: VerifyStatus::Verified {
                root_prefix: "8f3a91c0d4e2".to_string(),
            },
            delta_overlays: vec![PathBuf::from("./library/homebrew_v1.2_patch.szvd")],
        },
        LibraryEntry {
            display_name: "Vulkan Compute Demo".to_string(),
            path: PathBuf::from("./library/vulkan_compute_demo.szvd"),
            kind: EntryKind::SzvdBase,
            logical_bytes: (18.4 * GIB as f64) as u64,
            container_bytes: (9.6 * GIB as f64) as u64,
            file_count: 412,
            dir_count: 24,
            whiteout_count: 0,
            chunk_size: 128 * 1024,
            chunk_count: 150_732,
            zero_chunks: 11_204,
            raw_chunks: 1_908,
            zstd_chunks: 137_620,
            parent_ref_chunks: 0,
            root_hash_hex: "c41b7e0299a480df12b8e30155a9c7742081ef33112233445566778899aabbcc"
                .to_string(),
            parent_root_hash_hex: "0".repeat(64),
            verify_status: VerifyStatus::Verified {
                root_prefix: "c41b7e0299a4".to_string(),
            },
            delta_overlays: Vec::new(),
        },
        LibraryEntry {
            display_name: "Shader Test Pack".to_string(),
            path: PathBuf::from("./library/shader_test_pack"),
            kind: EntryKind::LooseDir,
            logical_bytes: (6.2 * GIB as f64) as u64,
            container_bytes: (6.2 * GIB as f64) as u64,
            file_count: 284,
            dir_count: 19,
            whiteout_count: 0,
            chunk_size: 0,
            chunk_count: 0,
            zero_chunks: 0,
            raw_chunks: 0,
            zstd_chunks: 0,
            parent_ref_chunks: 0,
            root_hash_hex: "loose-dir".to_string(),
            parent_root_hash_hex: String::new(),
            verify_status: VerifyStatus::Unverified,
            delta_overlays: Vec::new(),
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use nyxia_vfs::{SzvdOptions, SzvdWriter};

    #[test]
    fn scans_szvd_base_delta_and_loose_dir() {
        let root = std::env::temp_dir().join(format!("nyxia-app-lib-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let lib_dir = root.join("library");
        let loose_dir = lib_dir.join("Shader Test Pack");
        let src_v1 = root.join("src_v1");
        let src_v2 = root.join("src_v2");
        fs::create_dir_all(&loose_dir).unwrap();
        fs::create_dir_all(&src_v1).unwrap();
        fs::create_dir_all(&src_v2).unwrap();

        fs::write(loose_dir.join("shader.bin"), vec![7u8; 4096]).unwrap();
        fs::write(src_v1.join("data.bin"), vec![0xABu8; 128 * 1024]).unwrap();
        fs::write(src_v2.join("data.bin"), vec![0xABu8; 128 * 1024]).unwrap();
        fs::write(src_v2.join("patch.txt"), b"updated").unwrap();

        let base_szvd = lib_dir.join("Homebrew Sample.szvd");
        let delta_szvd = lib_dir.join("Homebrew Patch.szvd");
        let base_info = SzvdWriter::pack_dir(&src_v1, &base_szvd, SzvdOptions::default()).unwrap();
        let base_reader = SzvdReader::open(&base_szvd).unwrap();
        SzvdWriter::pack_delta(&base_reader, &src_v2, &delta_szvd, SzvdOptions::default()).unwrap();

        let scan = scan_library_dirs(&[lib_dir.clone()]);
        assert!(scan.warnings.is_empty(), "warnings: {:?}", scan.warnings);
        assert_eq!(scan.entries.len(), 3);

        let delta = scan
            .entries
            .iter()
            .find(|e| e.display_name == "Homebrew Patch")
            .unwrap();
        assert_eq!(delta.kind, EntryKind::SzvdDelta);
        assert_eq!(delta.parent_root_hash_hex, encode_hex(&base_info.root_hash));

        let base = scan
            .entries
            .iter()
            .find(|e| e.display_name == "Homebrew Sample")
            .unwrap();
        assert_eq!(base.kind, EntryKind::SzvdBase);
        assert_eq!(base.delta_overlays, vec![delta_szvd]);
        assert!(base.space_saved_pct() > 50.0);

        let loose = scan
            .entries
            .iter()
            .find(|e| e.display_name == "Shader Test Pack")
            .unwrap();
        assert_eq!(loose.kind, EntryKind::LooseDir);
        assert_eq!(loose.logical_bytes, 4096);
        assert_eq!(loose.file_count, 1);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn showcase_entries_are_populated_and_clean() {
        let entries = synthetic_showcase_entries();
        assert_eq!(entries.len(), 3);
        assert!(entries[0].space_saved_pct() > 40.0);
        assert_eq!(entries[0].root_hash_prefix(), "8f3a91c0d4e2");
    }
}
