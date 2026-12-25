//! Host-side read-only browse and maintenance API over persisted `NXGSAVE1`
//! `XGameSave` container stores.
//!
//! Allows the launcher and Save Manager to inspect partitions, containers,
//! blob sizes, timestamps, and quota usage without opening an active guest
//! `XGameSaveProviderHandle`, and without exposing raw host paths in errors.

use std::collections::BTreeMap;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use thiserror::Error;

use super::persistence::{
    GAMESAVE_KEY_HEX_BYTES, container_key_hex, is_valid_container_name, parse_any_container_file,
    parse_container_header_identity, partition_key_hex,
};
use super::state::{ContainerEntry, SaveKey};
use super::types::{MAX_SCID_LEN, XGAMESAVE_DEFAULT_QUOTA_BYTES};

/// Privacy-safe errors returned by host-side `XGameSave` browse and delete helpers.
///
/// No variant embeds raw host filesystem paths or OS error text that could leak
/// user directory names.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum GameSaveBrowseError {
    /// The supplied gamesave root path exists but is not a directory.
    #[error("gamesave root is not a directory")]
    NotADirectory,
    /// A filesystem operation failed (reported by operation tag and [`ErrorKind`] only).
    #[error("gamesave {op} failed ({kind:?})")]
    Io {
        /// Static operation label (e.g. `"read_dir"`, `"remove_file"`).
        op: &'static str,
        /// Platform-independent I/O error category.
        kind: ErrorKind,
    },
    /// The requested SCID is empty, too long, or contains embedded NUL bytes.
    #[error("invalid XGameSave service configuration ID")]
    InvalidScid,
    /// The requested container name violates `XGameSave` naming rules.
    #[error("invalid XGameSave container name")]
    InvalidContainerName,
    /// Refused to touch a symlink or path resolving outside the canonical gamesave root.
    #[error("refused unsafe or out-of-root gamesave path")]
    PathUnsafe,
    /// The on-disk file is not a valid `NXGSAVE1` container matching the requested identity.
    #[error("on-disk container is invalid or does not match target identity")]
    IdentityMismatch,
}

/// Summary metadata for one persisted `XGameSave` blob.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GameSaveBlobSummary {
    /// Guest blob name inside its parent container.
    pub name: String,
    /// Payload size in bytes.
    pub size_bytes: u64,
}

/// Summary metadata for one persisted `XGameSave` container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GameSaveContainerSummary {
    /// Canonical guest container name (preserving case and optional `/` segments).
    pub name: String,
    /// Human-readable display name recorded in the container.
    pub display_name: String,
    /// Total byte size of all blobs stored in this container.
    pub total_size_bytes: u64,
    /// Unix epoch timestamp in seconds when the container was last updated.
    pub last_modified_unix_secs: i64,
    /// Sorted list of blob summaries in this container.
    pub blobs: Vec<GameSaveBlobSummary>,
}

impl GameSaveContainerSummary {
    /// Number of blobs inside this container.
    #[must_use]
    pub fn blob_count(&self) -> usize {
        self.blobs.len()
    }
}

/// Summary metadata for one `(SCID, XUID)` partition inside a gamesave root.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GameSavePartitionSummary {
    /// Service Configuration ID identifying the title partition.
    pub scid: String,
    /// Offline/Xbox User ID owning this partition.
    pub xuid: u64,
    /// Deterministically sorted container summaries in this partition.
    pub containers: Vec<GameSaveContainerSummary>,
    /// Total blob payload bytes stored across all valid containers in this partition.
    pub used_bytes: u64,
    /// Configured per-partition quota in bytes ([`XGAMESAVE_DEFAULT_QUOTA_BYTES`]).
    pub quota_bytes: u64,
    /// Remaining quota in bytes (`quota_bytes.saturating_sub(used_bytes)`).
    pub remaining_quota_bytes: u64,
    /// Count of corrupt, unreadable, mismatched, or over-quota `.gs` files skipped in this partition.
    pub skipped_files: usize,
}

/// Aggregated read-only inventory of a persisted `XGameSave` directory root.
///
/// Storage quotas in `XGameSave` are enforced per `(SCID, XUID)` partition
/// ([`GameSavePartitionSummary::remaining_quota_bytes`]), not summed across
/// titles. [`Self::partition_quota_bytes`] records that per-partition limit
/// alongside total [`Self::used_bytes`] across all discovered partitions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GameSaveInventory {
    /// Deterministically sorted partitions keyed by `(scid, xuid)`.
    pub partitions: Vec<GameSavePartitionSummary>,
    /// Total blob payload bytes used across all discovered valid partitions.
    pub used_bytes: u64,
    /// Per-partition storage quota in bytes ([`XGAMESAVE_DEFAULT_QUOTA_BYTES`]).
    pub partition_quota_bytes: u64,
    /// Total count of corrupt, unreadable, symlinked, or misplaced save files skipped.
    pub skipped_files: usize,
}

impl GameSaveInventory {
    /// Total number of valid containers across all partitions.
    #[must_use]
    pub fn total_containers(&self) -> usize {
        self.partitions.iter().map(|p| p.containers.len()).sum()
    }

    /// Total number of valid blobs across all partitions.
    #[must_use]
    pub fn total_blobs(&self) -> usize {
        self.partitions
            .iter()
            .flat_map(|p| p.containers.iter())
            .map(|c| c.blobs.len())
            .sum()
    }

    /// Returns `true` when no valid partitions or containers are present.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.partitions.is_empty()
    }
}

pub(super) struct ScannedPartition {
    pub(super) scid: String,
    pub(super) xuid: u64,
    pub(super) containers: BTreeMap<String, ContainerEntry>,
    pub(super) used_bytes: u64,
    pub(super) skipped_files: usize,
}

pub(super) struct ScannedRoot {
    pub(super) partitions: Vec<ScannedPartition>,
    pub(super) skipped_files: usize,
}

pub(super) fn is_partition_dir_name(name: &str) -> bool {
    let expected_len = 2 + GAMESAVE_KEY_HEX_BYTES * 2;
    name.len() == expected_len
        && name.starts_with("p_")
        && name.as_bytes()[2..]
            .iter()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

pub(super) fn is_gs_filename(name: &str) -> bool {
    Path::new(name)
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext == "gs")
}

pub(super) fn scan_gamesave_root_entries(root: &Path) -> Result<ScannedRoot, GameSaveBrowseError> {
    let root_meta = match fs::metadata(root) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => {
            return Ok(ScannedRoot {
                partitions: Vec::new(),
                skipped_files: 0,
            });
        }
        Err(err) => {
            return Err(GameSaveBrowseError::Io {
                op: "stat_root",
                kind: err.kind(),
            });
        }
    };
    if !root_meta.is_dir() {
        return Err(GameSaveBrowseError::NotADirectory);
    }

    let read_dir = fs::read_dir(root).map_err(|err| GameSaveBrowseError::Io {
        op: "read_root",
        kind: err.kind(),
    })?;

    let mut root_entries: Vec<(String, PathBuf, Result<fs::FileType, ErrorKind>)> = Vec::new();
    let mut skipped_files = 0usize;
    for item in read_dir {
        match item {
            Ok(entry) => {
                let name = entry.file_name().to_string_lossy().into_owned();
                let path = entry.path();
                let ft = entry.file_type().map_err(|e| e.kind());
                root_entries.push((name, path, ft));
            }
            Err(_) => {
                skipped_files = skipped_files.saturating_add(1);
            }
        }
    }
    root_entries.sort_by(|a, b| a.0.cmp(&b.0));

    let mut grouped: BTreeMap<(String, u64), ScannedPartition> = BTreeMap::new();

    for (dir_name, dir_path, ft_res) in root_entries {
        let Ok(ft) = ft_res else {
            skipped_files = skipped_files.saturating_add(1);
            continue;
        };
        if ft.is_symlink() {
            if is_partition_dir_name(&dir_name) || is_gs_filename(&dir_name) {
                skipped_files = skipped_files.saturating_add(1);
            }
            continue;
        }
        if !ft.is_dir() {
            if is_gs_filename(&dir_name) {
                skipped_files = skipped_files.saturating_add(1);
            }
            continue;
        }
        if !is_partition_dir_name(&dir_name) {
            continue;
        }

        let part_rd = match fs::read_dir(&dir_path) {
            Ok(rd) => rd,
            Err(_) => {
                skipped_files = skipped_files.saturating_add(1);
                continue;
            }
        };

        let mut file_entries: Vec<(String, PathBuf, Result<fs::FileType, ErrorKind>)> = Vec::new();
        let mut dir_skipped = 0usize;
        for item in part_rd {
            match item {
                Ok(entry) => {
                    let name = entry.file_name().to_string_lossy().into_owned();
                    let path = entry.path();
                    let ft = entry.file_type().map_err(|e| e.kind());
                    file_entries.push((name, path, ft));
                }
                Err(_) => {
                    dir_skipped = dir_skipped.saturating_add(1);
                }
            }
        }
        file_entries.sort_by(|a, b| a.0.cmp(&b.0));

        let mut dir_partition_key: Option<(String, u64)> = None;

        for (file_name, file_path, file_ft_res) in file_entries {
            if !is_gs_filename(&file_name) {
                continue;
            }
            let Ok(file_ft) = file_ft_res else {
                dir_skipped = dir_skipped.saturating_add(1);
                continue;
            };
            if file_ft.is_symlink() || !file_ft.is_file() {
                dir_skipped = dir_skipped.saturating_add(1);
                continue;
            }

            let Ok((key, container_name, entry)) = parse_any_container_file(&file_path) else {
                dir_skipped = dir_skipped.saturating_add(1);
                continue;
            };

            let expected_dir_name = format!("p_{}", partition_key_hex(&key));
            let expected_file_name = format!("c_{}.gs", container_key_hex(&key, &container_name));
            if dir_name != expected_dir_name || file_name != expected_file_name {
                dir_skipped = dir_skipped.saturating_add(1);
                continue;
            }

            let map_key = (key.scid.clone(), key.xuid);
            dir_partition_key = Some(map_key.clone());
            let part = grouped.entry(map_key).or_insert_with(|| ScannedPartition {
                scid: key.scid,
                xuid: key.xuid,
                containers: BTreeMap::new(),
                used_bytes: 0,
                skipped_files: 0,
            });

            if part.containers.contains_key(&container_name) {
                dir_skipped = dir_skipped.saturating_add(1);
                continue;
            }

            let entry_size = entry.total_size();
            if part.used_bytes.saturating_add(entry_size) > XGAMESAVE_DEFAULT_QUOTA_BYTES {
                dir_skipped = dir_skipped.saturating_add(1);
                continue;
            }

            part.used_bytes = part.used_bytes.saturating_add(entry_size);
            part.containers.insert(container_name, entry);
        }

        if dir_skipped > 0 {
            skipped_files = skipped_files.saturating_add(dir_skipped);
            if let Some(pk) = dir_partition_key
                && let Some(part) = grouped.get_mut(&pk)
            {
                part.skipped_files = part.skipped_files.saturating_add(dir_skipped);
            }
        }
    }

    Ok(ScannedRoot {
        partitions: grouped.into_values().collect(),
        skipped_files,
    })
}

/// Scan a persisted `XGameSave` directory root without opening an active
/// `XGameSaveProviderHandle`, returning deterministic per-partition and
/// per-container metadata plus quota totals and skipped/corrupt file counts.
///
/// Missing roots return an empty [`GameSaveInventory`] with full default quota.
/// Corrupt, symlinked, or identity-mismatched container files are skipped fail-closed
/// and counted in [`GameSaveInventory::skipped_files`].
pub fn browse_gamesave_root(root: &Path) -> Result<GameSaveInventory, GameSaveBrowseError> {
    let scanned = scan_gamesave_root_entries(root)?;
    let mut total_used = 0u64;
    let mut partitions = Vec::with_capacity(scanned.partitions.len());

    for part in scanned.partitions {
        let mut containers = Vec::with_capacity(part.containers.len());
        for (name, entry) in part.containers {
            let total_size_bytes = entry.total_size();
            let blobs = entry
                .blobs
                .into_iter()
                .map(|(blob_name, data)| GameSaveBlobSummary {
                    name: blob_name,
                    size_bytes: data.len() as u64,
                })
                .collect();
            containers.push(GameSaveContainerSummary {
                name,
                display_name: entry.display_name,
                total_size_bytes,
                last_modified_unix_secs: entry.last_modified_time,
                blobs,
            });
        }
        total_used = total_used.saturating_add(part.used_bytes);
        partitions.push(GameSavePartitionSummary {
            scid: part.scid,
            xuid: part.xuid,
            containers,
            used_bytes: part.used_bytes,
            quota_bytes: XGAMESAVE_DEFAULT_QUOTA_BYTES,
            remaining_quota_bytes: XGAMESAVE_DEFAULT_QUOTA_BYTES.saturating_sub(part.used_bytes),
            skipped_files: part.skipped_files,
        });
    }

    Ok(GameSaveInventory {
        partitions,
        used_bytes: total_used,
        partition_quota_bytes: XGAMESAVE_DEFAULT_QUOTA_BYTES,
        skipped_files: scanned.skipped_files,
    })
}

/// Safely delete a single validated `NXGSAVE1` container file inside `root`.
///
/// Verifies canonicalized path containment under `root`, refuses symlinks, and
/// checks that the on-disk file is a valid `NXGSAVE1` container matching
/// `(scid, xuid, container_name)` before removing it. Empty parent partition
/// directories are cleaned up automatically.
///
/// Returns `Ok(true)` if the container file was removed, or `Ok(false)` if the
/// root or container file did not exist.
pub fn delete_gamesave_container(
    root: &Path,
    scid: &str,
    xuid: u64,
    container_name: &str,
) -> Result<bool, GameSaveBrowseError> {
    if scid.is_empty() || scid.len() > MAX_SCID_LEN || scid.as_bytes().contains(&0) {
        return Err(GameSaveBrowseError::InvalidScid);
    }
    if !is_valid_container_name(container_name) {
        return Err(GameSaveBrowseError::InvalidContainerName);
    }

    let root_meta = match fs::metadata(root) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(false),
        Err(err) => {
            return Err(GameSaveBrowseError::Io {
                op: "stat_root",
                kind: err.kind(),
            });
        }
    };
    if !root_meta.is_dir() {
        return Err(GameSaveBrowseError::NotADirectory);
    }

    let canonical_root = fs::canonicalize(root).map_err(|err| GameSaveBrowseError::Io {
        op: "canonicalize_root",
        kind: err.kind(),
    })?;

    let key = SaveKey {
        scid: scid.to_owned(),
        xuid,
    };
    let part_dir = canonical_root.join(format!("p_{}", partition_key_hex(&key)));
    let part_meta = match fs::symlink_metadata(&part_dir) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(false),
        Err(err) => {
            return Err(GameSaveBrowseError::Io {
                op: "stat_partition",
                kind: err.kind(),
            });
        }
    };
    if part_meta.file_type().is_symlink() || !part_meta.is_dir() {
        return Err(GameSaveBrowseError::PathUnsafe);
    }
    let canonical_part = fs::canonicalize(&part_dir).map_err(|err| GameSaveBrowseError::Io {
        op: "canonicalize_partition",
        kind: err.kind(),
    })?;
    if !canonical_part.starts_with(&canonical_root) || canonical_part == canonical_root {
        return Err(GameSaveBrowseError::PathUnsafe);
    }

    let target = canonical_part.join(format!("c_{}.gs", container_key_hex(&key, container_name)));
    let target_meta = match fs::symlink_metadata(&target) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(false),
        Err(err) => {
            return Err(GameSaveBrowseError::Io {
                op: "stat_container",
                kind: err.kind(),
            });
        }
    };
    if target_meta.file_type().is_symlink() || !target_meta.is_file() {
        return Err(GameSaveBrowseError::PathUnsafe);
    }
    let canonical_target = fs::canonicalize(&target).map_err(|err| GameSaveBrowseError::Io {
        op: "canonicalize_container",
        kind: err.kind(),
    })?;
    if !canonical_target.starts_with(&canonical_part) {
        return Err(GameSaveBrowseError::PathUnsafe);
    }

    match parse_container_header_identity(&canonical_target, &key) {
        Ok(found_name) if found_name == container_name => {}
        Ok(_) => return Err(GameSaveBrowseError::IdentityMismatch),
        Err("io_error") => {
            return Err(GameSaveBrowseError::Io {
                op: "verify_container",
                kind: ErrorKind::Other,
            });
        }
        Err(_) => return Err(GameSaveBrowseError::IdentityMismatch),
    }

    fs::remove_file(&canonical_target).map_err(|err| GameSaveBrowseError::Io {
        op: "remove_container",
        kind: err.kind(),
    })?;
    let _ = fs::remove_dir(&canonical_part);
    Ok(true)
}

/// Remove all valid `NXGSAVE1` container files under `root` and prune any
/// resulting empty `p_*` partition directories.
///
/// Never follows symlinks and never deletes unrelated non-`NXGSAVE1` files.
/// Returns the number of container files deleted (`0` if `root` does not exist).
pub fn clear_gamesave_root(root: &Path) -> Result<usize, GameSaveBrowseError> {
    let root_meta = match fs::metadata(root) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(0),
        Err(err) => {
            return Err(GameSaveBrowseError::Io {
                op: "stat_root",
                kind: err.kind(),
            });
        }
    };
    if !root_meta.is_dir() {
        return Err(GameSaveBrowseError::NotADirectory);
    }
    let canonical_root = fs::canonicalize(root).map_err(|err| GameSaveBrowseError::Io {
        op: "canonicalize_root",
        kind: err.kind(),
    })?;

    let read_dir = fs::read_dir(&canonical_root).map_err(|err| GameSaveBrowseError::Io {
        op: "read_root",
        kind: err.kind(),
    })?;

    let mut deleted = 0usize;
    for item in read_dir {
        let entry = item.map_err(|err| GameSaveBrowseError::Io {
            op: "read_root_entry",
            kind: err.kind(),
        })?;
        let dir_name = entry.file_name().to_string_lossy().into_owned();
        if !is_partition_dir_name(&dir_name) {
            continue;
        }
        let ft = entry.file_type().map_err(|err| GameSaveBrowseError::Io {
            op: "stat_partition",
            kind: err.kind(),
        })?;
        if ft.is_symlink() || !ft.is_dir() {
            continue;
        }
        let part_path = entry.path();
        let canonical_part =
            fs::canonicalize(&part_path).map_err(|err| GameSaveBrowseError::Io {
                op: "canonicalize_partition",
                kind: err.kind(),
            })?;
        if !canonical_part.starts_with(&canonical_root) || canonical_part == canonical_root {
            return Err(GameSaveBrowseError::PathUnsafe);
        }

        let part_rd = fs::read_dir(&canonical_part).map_err(|err| GameSaveBrowseError::Io {
            op: "read_partition",
            kind: err.kind(),
        })?;
        for file_item in part_rd {
            let file_entry = file_item.map_err(|err| GameSaveBrowseError::Io {
                op: "read_partition_entry",
                kind: err.kind(),
            })?;
            let file_name = file_entry.file_name().to_string_lossy().into_owned();
            if !is_gs_filename(&file_name) {
                continue;
            }
            let file_ft = file_entry
                .file_type()
                .map_err(|err| GameSaveBrowseError::Io {
                    op: "stat_container",
                    kind: err.kind(),
                })?;
            if file_ft.is_symlink() || !file_ft.is_file() {
                continue;
            }
            let file_path = file_entry.path();
            let canonical_file =
                fs::canonicalize(&file_path).map_err(|err| GameSaveBrowseError::Io {
                    op: "canonicalize_container",
                    kind: err.kind(),
                })?;
            if !canonical_file.starts_with(&canonical_part) {
                return Err(GameSaveBrowseError::PathUnsafe);
            }
            let Ok((key, container_name, _entry)) = parse_any_container_file(&canonical_file)
            else {
                continue;
            };
            let expected_dir_name = format!("p_{}", partition_key_hex(&key));
            let expected_file_name = format!("c_{}.gs", container_key_hex(&key, &container_name));
            if dir_name != expected_dir_name || file_name != expected_file_name {
                continue;
            }
            fs::remove_file(&canonical_file).map_err(|err| GameSaveBrowseError::Io {
                op: "remove_container",
                kind: err.kind(),
            })?;
            deleted = deleted.saturating_add(1);
        }
        let _ = fs::remove_dir(&canonical_part);
    }

    Ok(deleted)
}
