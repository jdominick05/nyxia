//! Versioned, human-inspectable loose folder export and import for persisted
//! `XGameSave` stores.
//!
//! Export format (`schema_version = 1`):
//! - `manifest.json`: pretty-printed JSON describing all `(SCID, XUID)` partitions,
//!   containers (canonical name, display name, timestamp), and blobs (original name,
//!   byte size, SHA-256 hex digest, and relative sanitized payload file path).
//! - `payloads/p<P>_c<C>_b<B>_<sanitized>`: raw blob payload bytes stored under
//!   platform-safe, collision-free ASCII filenames.
//!
//! Import validates schema version, metadata bounds, path safety, checksums, and
//! quotas completely before staging and atomically committing `NXGSAVE1` files
//! into the target `gamesave` root.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use thiserror::Error;

use super::browse::{GameSaveBrowseError, scan_gamesave_root_entries};
use super::persistence::{
    GAMESAVE_MAX_CONTAINER_BLOBS, container_file_path, hex_prefix_lower, is_valid_container_name,
    serialize_container_file, sha256, unix_timestamp_secs, write_container_file_atomic,
};
use super::state::{ContainerEntry, SaveKey};
use super::types::{
    MAX_BLOB_NAME_LEN, MAX_DISPLAY_NAME_LEN, MAX_SCID_LEN, XGAMESAVE_DEFAULT_QUOTA_BYTES,
};

/// Current manifest schema version for loose `XGameSave` folder exports.
pub const LOOSE_EXPORT_SCHEMA_VERSION: u32 = 1;
/// Format identifier recorded in `manifest.json`.
pub const LOOSE_EXPORT_FORMAT: &str = "nyxia-loose-gamesave";
/// Filename of the versioned manifest inside a loose export directory.
pub const LOOSE_EXPORT_MANIFEST_FILENAME: &str = "manifest.json";

const PAYLOADS_DIR_NAME: &str = "payloads";
const MAX_MANIFEST_BYTES: u64 = 16 * 1024 * 1024;
const MAX_JSON_DEPTH: usize = 16;
const MAX_SANITIZED_STEM_LEN: usize = 40;
const MAX_STAGING_ATTEMPTS: usize = 64;

static STAGING_DIR_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Policy controlling how [`import_loose_saves`] handles an occupied target directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImportConflictPolicy {
    /// Refuse to import when the target `gamesave` directory already contains any files or folders.
    FailIfNonEmpty,
    /// Move existing target contents into a timestamped sibling backup directory before committing.
    BackupAndReplace,
}

/// Privacy-safe errors returned by [`export_loose_saves`] and [`import_loose_saves`].
///
/// Error messages never embed raw host paths, usernames, or OS error strings.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum GameSaveExportError {
    /// Underlying filesystem error (reported by static op label and [`ErrorKind`] only).
    #[error("gamesave export/import {op} failed ({kind:?})")]
    Io {
        /// Static operation label.
        op: &'static str,
        /// Platform-independent I/O error category.
        kind: ErrorKind,
    },
    /// The source gamesave root exists but is not a directory.
    #[error("source gamesave root is not a directory")]
    SourceNotADirectory,
    /// The export destination exists but is not a directory.
    #[error("export destination is not a directory")]
    DestinationNotADirectory,
    /// The export destination directory already contains files or subdirectories.
    #[error("export destination directory is not empty")]
    DestinationNonEmpty,
    /// The import target exists but is not a directory.
    #[error("import target gamesave root is not a directory")]
    TargetNotADirectory,
    /// The import target root cannot have a sibling staging or backup directory.
    #[error("import target gamesave root has no valid parent directory or name")]
    InvalidTargetRoot,
    /// The import target already contains data and [`ImportConflictPolicy::FailIfNonEmpty`] was requested.
    #[error("import target gamesave directory is not empty")]
    TargetNonEmpty,
    /// `manifest.json` was missing or not a regular file in the loose import folder.
    #[error("loose save export is missing manifest.json")]
    MissingManifest,
    /// `manifest.json` exceeded the safety size limit.
    #[error("loose save manifest exceeds maximum supported size")]
    ManifestTooLarge,
    /// `manifest.json` failed strict JSON parsing or structural validation.
    #[error("malformed loose save manifest ({reason})")]
    MalformedManifest {
        /// Static machine-readable reason tag.
        reason: &'static str,
    },
    /// `schema_version` in `manifest.json` is unsupported.
    #[error("unsupported loose save manifest schema_version {version}")]
    UnsupportedSchemaVersion {
        /// Unsupported schema version read from the manifest.
        version: u32,
    },
    /// `format` in `manifest.json` did not match [`LOOSE_EXPORT_FORMAT`].
    #[error("unsupported loose save manifest format")]
    UnsupportedFormat,
    /// A partition SCID in the manifest was invalid.
    #[error("invalid XGameSave SCID in loose save manifest")]
    InvalidScid,
    /// A partition XUID in the manifest could not be parsed as a `u64`.
    #[error("invalid XUID in loose save manifest")]
    InvalidXuid,
    /// A container name violated `XGameSave` naming rules.
    #[error("invalid container name in loose save manifest")]
    InvalidContainerName,
    /// A container display name exceeded bounds or contained NUL bytes.
    #[error("invalid container display name in loose save manifest")]
    InvalidDisplayName,
    /// A blob name was empty, overlength, or contained embedded NUL bytes.
    #[error("invalid blob name in loose save manifest")]
    InvalidBlobName,
    /// The manifest contained duplicate `(scid, xuid)` partition entries.
    #[error("duplicate partition entry in loose save manifest")]
    DuplicatePartition,
    /// A partition contained duplicate container names.
    #[error("duplicate container name in loose save manifest")]
    DuplicateContainer,
    /// A container contained duplicate blob names.
    #[error("duplicate blob name in loose save manifest")]
    DuplicateBlob,
    /// A blob payload path attempted path traversal, used a symlink, or escaped the export root.
    #[error("unsafe or out-of-root payload file path in loose save manifest")]
    UnsafePayloadPath,
    /// A referenced blob payload file did not exist or was not a regular file.
    #[error("missing blob payload file in loose save export")]
    MissingPayloadFile,
    /// A blob payload file's size did not match `size_bytes` in the manifest.
    #[error("blob payload size did not match manifest metadata")]
    PayloadSizeMismatch,
    /// A blob payload file's SHA-256 digest did not match `sha256` in the manifest.
    #[error("blob payload SHA-256 checksum mismatch")]
    PayloadChecksumMismatch,
    /// A container exceeded the maximum permitted number of blobs.
    #[error("container blob count exceeds maximum limit")]
    TooManyBlobs,
    /// A single container exceeded [`XGAMESAVE_DEFAULT_QUOTA_BYTES`].
    #[error("imported container exceeds XGameSave storage quota")]
    ContainerQuotaExceeded,
    /// A partition exceeded [`XGAMESAVE_DEFAULT_QUOTA_BYTES`].
    #[error("imported partition exceeds XGameSave storage quota")]
    PartitionQuotaExceeded,
    /// Internal `NXGSAVE1` serialization or atomic staging failed.
    #[error("failed to serialize or stage imported container ({reason})")]
    SerializationFailed {
        /// Static failure reason tag.
        reason: &'static str,
    },
}

/// Summary returned by [`export_loose_saves`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LooseExportSummary {
    /// Manifest schema version written ([`LOOSE_EXPORT_SCHEMA_VERSION`]).
    pub schema_version: u32,
    /// Number of `(SCID, XUID)` partitions exported.
    pub partition_count: usize,
    /// Number of containers exported.
    pub container_count: usize,
    /// Number of blobs exported.
    pub blob_count: usize,
    /// Total blob payload bytes exported.
    pub total_bytes: u64,
    /// Number of corrupt or skipped `.gs` files omitted from the export.
    pub skipped_files: usize,
}

/// Summary returned by [`import_loose_saves`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LooseImportSummary {
    /// Number of `(SCID, XUID)` partitions imported.
    pub partition_count: usize,
    /// Number of containers imported.
    pub container_count: usize,
    /// Number of blobs imported.
    pub blob_count: usize,
    /// Total blob payload bytes imported.
    pub total_bytes: u64,
    /// Whether an automatic sibling backup was created before replacing existing saves.
    pub backup_created: bool,
    /// Basename of the sibling backup directory created under the target's parent, if any.
    ///
    /// Stored as a basename only (never a full host path) to remain privacy-safe.
    pub backup_dir_name: Option<String>,
}

/// Export all valid persisted `NXGSAVE1` containers from `source_gamesave_root`
/// into `dest_dir` as a versioned `manifest.json` plus sanitized payload files.
///
/// Refuses to write into a non-empty `dest_dir` so existing folders are never
/// silently clobbered.
pub fn export_loose_saves(
    source_gamesave_root: &Path,
    dest_dir: &Path,
) -> Result<LooseExportSummary, GameSaveExportError> {
    let scanned = scan_gamesave_root_entries(source_gamesave_root).map_err(|err| match err {
        GameSaveBrowseError::NotADirectory => GameSaveExportError::SourceNotADirectory,
        GameSaveBrowseError::Io { op, kind } => GameSaveExportError::Io { op, kind },
        _ => GameSaveExportError::Io {
            op: "scan_source",
            kind: ErrorKind::Other,
        },
    })?;

    let dest_existed = match fs::symlink_metadata(dest_dir) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_dir() {
                return Err(GameSaveExportError::DestinationNotADirectory);
            }
            if dir_is_non_empty(dest_dir)? {
                return Err(GameSaveExportError::DestinationNonEmpty);
            }
            true
        }
        Err(err) if err.kind() == ErrorKind::NotFound => false,
        Err(err) => {
            return Err(GameSaveExportError::Io {
                op: "stat_dest",
                kind: err.kind(),
            });
        }
    };

    if !dest_existed {
        fs::create_dir_all(dest_dir).map_err(|err| GameSaveExportError::Io {
            op: "create_dest",
            kind: err.kind(),
        })?;
    }

    let result = write_loose_export_contents(dest_dir, &scanned);
    if result.is_err() && !dest_existed {
        let _ = fs::remove_dir_all(dest_dir);
    }
    result
}

fn write_loose_export_contents(
    dest_dir: &Path,
    scanned: &super::browse::ScannedRoot,
) -> Result<LooseExportSummary, GameSaveExportError> {
    let payloads_dir = dest_dir.join(PAYLOADS_DIR_NAME);
    let mut created_payloads_dir = false;

    let mut manifest_partitions = Vec::with_capacity(scanned.partitions.len());
    let mut container_count = 0usize;
    let mut blob_count = 0usize;
    let mut total_bytes = 0u64;

    for (p_idx, part) in scanned.partitions.iter().enumerate() {
        let mut manifest_containers = Vec::with_capacity(part.containers.len());
        for (c_idx, (cname, entry)) in part.containers.iter().enumerate() {
            container_count = container_count.saturating_add(1);
            let mut manifest_blobs = Vec::with_capacity(entry.blobs.len());
            for (b_idx, (bname, data)) in entry.blobs.iter().enumerate() {
                if !created_payloads_dir {
                    fs::create_dir_all(&payloads_dir).map_err(|err| GameSaveExportError::Io {
                        op: "create_payloads_dir",
                        kind: err.kind(),
                    })?;
                    created_payloads_dir = true;
                }
                let stem = sanitize_payload_stem(bname);
                let file_name = format!("p{p_idx:03}_c{c_idx:03}_b{b_idx:03}_{stem}");
                let rel_path = format!("{PAYLOADS_DIR_NAME}/{file_name}");
                let full_path = payloads_dir.join(&file_name);

                write_new_file_synced(&full_path, data)?;

                let digest = hex_prefix_lower(&sha256(data), 32);
                blob_count = blob_count.saturating_add(1);
                total_bytes = total_bytes.saturating_add(data.len() as u64);
                manifest_blobs.push(ManifestBlob {
                    name: bname.clone(),
                    size_bytes: data.len() as u64,
                    sha256: Some(digest),
                    file: rel_path,
                });
            }
            manifest_containers.push(ManifestContainer {
                name: cname.clone(),
                display_name: entry.display_name.clone(),
                last_modified_unix_secs: entry.last_modified_time,
                blobs: manifest_blobs,
            });
        }
        manifest_partitions.push(ManifestPartition {
            scid: part.scid.clone(),
            xuid: part.xuid,
            containers: manifest_containers,
        });
    }

    let manifest_json = format_manifest_json(&manifest_partitions);
    let manifest_path = dest_dir.join(LOOSE_EXPORT_MANIFEST_FILENAME);
    write_new_file_synced(&manifest_path, manifest_json.as_bytes())?;

    Ok(LooseExportSummary {
        schema_version: LOOSE_EXPORT_SCHEMA_VERSION,
        partition_count: manifest_partitions.len(),
        container_count,
        blob_count,
        total_bytes,
        skipped_files: scanned.skipped_files,
    })
}

/// Import a versioned loose save folder (`manifest.json` + payload files) into
/// `target_gamesave_root`.
///
/// Validates the manifest schema, container and blob names, relative payload
/// paths, checksums, and per-container/per-partition quotas
/// ([`XGAMESAVE_DEFAULT_QUOTA_BYTES`] per `(SCID, XUID)` partition) before
/// streaming validated `NXGSAVE1` container files into a sibling staging
/// directory and committing atomically.
///
/// When `target_gamesave_root` is already non-empty, `policy` controls whether
/// the import fails closed ([`ImportConflictPolicy::FailIfNonEmpty`]) or moves
/// the existing directory into a timestamped sibling backup first
/// ([`ImportConflictPolicy::BackupAndReplace`]).
pub fn import_loose_saves(
    source_dir: &Path,
    target_gamesave_root: &Path,
    policy: ImportConflictPolicy,
) -> Result<LooseImportSummary, GameSaveExportError> {
    import_loose_saves_with_quota(
        source_dir,
        target_gamesave_root,
        policy,
        XGAMESAVE_DEFAULT_QUOTA_BYTES,
    )
}

pub(super) fn import_loose_saves_with_quota(
    source_dir: &Path,
    target_gamesave_root: &Path,
    policy: ImportConflictPolicy,
    partition_quota_bytes: u64,
) -> Result<LooseImportSummary, GameSaveExportError> {
    let source_meta = fs::metadata(source_dir).map_err(|err| {
        if err.kind() == ErrorKind::NotFound {
            GameSaveExportError::MissingManifest
        } else {
            GameSaveExportError::Io {
                op: "stat_import_source",
                kind: err.kind(),
            }
        }
    })?;
    if !source_meta.is_dir() {
        return Err(GameSaveExportError::MissingManifest);
    }
    let canonical_source = fs::canonicalize(source_dir).map_err(|err| GameSaveExportError::Io {
        op: "canonicalize_import_source",
        kind: err.kind(),
    })?;

    let manifest_path = canonical_source.join(LOOSE_EXPORT_MANIFEST_FILENAME);
    let manifest_meta = fs::symlink_metadata(&manifest_path).map_err(|err| {
        if err.kind() == ErrorKind::NotFound {
            GameSaveExportError::MissingManifest
        } else {
            GameSaveExportError::Io {
                op: "stat_manifest",
                kind: err.kind(),
            }
        }
    })?;
    if manifest_meta.file_type().is_symlink() || !manifest_meta.is_file() {
        return Err(GameSaveExportError::MissingManifest);
    }
    if manifest_meta.len() > MAX_MANIFEST_BYTES {
        return Err(GameSaveExportError::ManifestTooLarge);
    }
    let manifest_bytes = fs::read(&manifest_path).map_err(|err| GameSaveExportError::Io {
        op: "read_manifest",
        kind: err.kind(),
    })?;
    let manifest_text = std::str::from_utf8(&manifest_bytes).map_err(|_| {
        GameSaveExportError::MalformedManifest {
            reason: "invalid_utf8",
        }
    })?;
    let partitions = parse_manifest_json(manifest_text)?;

    // Pass 1: validate all metadata, names, relative payload paths, and per-container /
    // per-partition quotas BEFORE opening any payload file or creating staging directories.
    let mut seen_partitions: BTreeSet<(String, u64)> = BTreeSet::new();
    for part in &partitions {
        if part.scid.is_empty()
            || part.scid.len() > MAX_SCID_LEN
            || part.scid.as_bytes().contains(&0)
        {
            return Err(GameSaveExportError::InvalidScid);
        }
        if !seen_partitions.insert((part.scid.clone(), part.xuid)) {
            return Err(GameSaveExportError::DuplicatePartition);
        }
        let mut seen_containers: BTreeSet<&str> = BTreeSet::new();
        let mut partition_bytes = 0u64;
        for container in &part.containers {
            if !is_valid_container_name(&container.name) {
                return Err(GameSaveExportError::InvalidContainerName);
            }
            if container.display_name.len() > MAX_DISPLAY_NAME_LEN
                || container.display_name.as_bytes().contains(&0)
            {
                return Err(GameSaveExportError::InvalidDisplayName);
            }
            if !seen_containers.insert(container.name.as_str()) {
                return Err(GameSaveExportError::DuplicateContainer);
            }
            if container.blobs.len() > GAMESAVE_MAX_CONTAINER_BLOBS {
                return Err(GameSaveExportError::TooManyBlobs);
            }
            let mut seen_blobs: BTreeSet<&str> = BTreeSet::new();
            let mut container_bytes = 0u64;
            for blob in &container.blobs {
                if !is_valid_blob_name(&blob.name) {
                    return Err(GameSaveExportError::InvalidBlobName);
                }
                if !seen_blobs.insert(blob.name.as_str()) {
                    return Err(GameSaveExportError::DuplicateBlob);
                }
                if blob.size_bytes > u32::MAX as u64 {
                    return Err(GameSaveExportError::ContainerQuotaExceeded);
                }
                container_bytes = container_bytes
                    .checked_add(blob.size_bytes)
                    .ok_or(GameSaveExportError::ContainerQuotaExceeded)?;
                if container_bytes > partition_quota_bytes {
                    return Err(GameSaveExportError::ContainerQuotaExceeded);
                }
                partition_bytes = partition_bytes
                    .checked_add(blob.size_bytes)
                    .ok_or(GameSaveExportError::PartitionQuotaExceeded)?;
                if partition_bytes > partition_quota_bytes {
                    return Err(GameSaveExportError::PartitionQuotaExceeded);
                }
                let _ = resolve_safe_payload_path(&canonical_source, &blob.file)?;
            }
        }
    }

    // Validate target root & conflict policy before staging anything on disk.
    let target_name = target_gamesave_root
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| !n.is_empty())
        .ok_or(GameSaveExportError::InvalidTargetRoot)?;
    let target_parent = match target_gamesave_root.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        Some(_) => Path::new("."),
        None => return Err(GameSaveExportError::InvalidTargetRoot),
    };

    let target_state = match fs::symlink_metadata(target_gamesave_root) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_dir() {
                return Err(GameSaveExportError::TargetNotADirectory);
            }
            if dir_is_non_empty(target_gamesave_root)? {
                TargetState::NonEmpty
            } else {
                TargetState::EmptyDir
            }
        }
        Err(err) if err.kind() == ErrorKind::NotFound => TargetState::Missing,
        Err(err) => {
            return Err(GameSaveExportError::Io {
                op: "stat_target",
                kind: err.kind(),
            });
        }
    };

    if target_state == TargetState::NonEmpty && policy == ImportConflictPolicy::FailIfNonEmpty {
        return Err(GameSaveExportError::TargetNonEmpty);
    }

    let parent_existed = fs::metadata(target_parent).is_ok();
    if !parent_existed {
        fs::create_dir_all(target_parent).map_err(|err| GameSaveExportError::Io {
            op: "create_target_parent",
            kind: err.kind(),
        })?;
    }

    // Pass 2: stream each validated container directly into a sibling staging directory so RAM
    // stays bounded to one container at a time regardless of total multi-title backup size.
    let staging_dir = match create_unique_staging_dir(target_parent, target_name) {
        Ok(dir) => dir,
        Err(err) => {
            if !parent_existed {
                let _ = fs::remove_dir(target_parent);
            }
            return Err(err);
        }
    };

    let stage_result = stream_containers_to_staging(&canonical_source, &staging_dir, &partitions);
    let (total_containers, total_blobs, total_bytes) = match stage_result {
        Ok(totals) => totals,
        Err(err) => {
            let _ = fs::remove_dir_all(&staging_dir);
            if !parent_existed {
                let _ = fs::remove_dir(target_parent);
            }
            return Err(err);
        }
    };

    // Pass 3: swap staged directory into place, backing up existing non-empty target if configured.
    let mut backup_path: Option<(PathBuf, String)> = None;
    match target_state {
        TargetState::Missing => {}
        TargetState::EmptyDir => {
            if let Err(err) = fs::remove_dir(target_gamesave_root) {
                let _ = fs::remove_dir_all(&staging_dir);
                return Err(GameSaveExportError::Io {
                    op: "remove_empty_target",
                    kind: err.kind(),
                });
            }
        }
        TargetState::NonEmpty => {
            let (bpath, bname) = match reserve_backup_sibling(target_parent, target_name) {
                Ok(v) => v,
                Err(err) => {
                    let _ = fs::remove_dir_all(&staging_dir);
                    return Err(err);
                }
            };
            if let Err(err) = fs::rename(target_gamesave_root, &bpath) {
                let _ = fs::remove_dir_all(&staging_dir);
                return Err(GameSaveExportError::Io {
                    op: "backup_target",
                    kind: err.kind(),
                });
            }
            backup_path = Some((bpath, bname));
        }
    }

    if let Err(err) = fs::rename(&staging_dir, target_gamesave_root) {
        if let Some((ref bpath, _)) = backup_path {
            let _ = fs::rename(bpath, target_gamesave_root);
        }
        let _ = fs::remove_dir_all(&staging_dir);
        return Err(GameSaveExportError::Io {
            op: "commit_target",
            kind: err.kind(),
        });
    }

    Ok(LooseImportSummary {
        partition_count: partitions.len(),
        container_count: total_containers,
        blob_count: total_blobs,
        total_bytes,
        backup_created: backup_path.is_some(),
        backup_dir_name: backup_path.map(|(_, name)| name),
    })
}

fn stream_containers_to_staging(
    canonical_source: &Path,
    staging_dir: &Path,
    partitions: &[ManifestPartition],
) -> Result<(usize, usize, u64), GameSaveExportError> {
    let mut total_containers = 0usize;
    let mut total_blobs = 0usize;
    let mut total_bytes = 0u64;

    for part in partitions {
        let key = SaveKey {
            scid: part.scid.clone(),
            xuid: part.xuid,
        };
        for container in &part.containers {
            let mut blobs = BTreeMap::new();
            for blob in &container.blobs {
                let payload_path = resolve_safe_payload_path(canonical_source, &blob.file)?;
                let payload_meta = fs::symlink_metadata(&payload_path).map_err(|err| {
                    if err.kind() == ErrorKind::NotFound {
                        GameSaveExportError::MissingPayloadFile
                    } else {
                        GameSaveExportError::Io {
                            op: "stat_payload",
                            kind: err.kind(),
                        }
                    }
                })?;
                if payload_meta.file_type().is_symlink() {
                    return Err(GameSaveExportError::UnsafePayloadPath);
                }
                if !payload_meta.is_file() {
                    return Err(GameSaveExportError::MissingPayloadFile);
                }
                let canonical_payload =
                    fs::canonicalize(&payload_path).map_err(|err| GameSaveExportError::Io {
                        op: "canonicalize_payload",
                        kind: err.kind(),
                    })?;
                if !canonical_payload.starts_with(canonical_source) {
                    return Err(GameSaveExportError::UnsafePayloadPath);
                }
                if payload_meta.len() != blob.size_bytes {
                    return Err(GameSaveExportError::PayloadSizeMismatch);
                }

                let data = fs::read(&canonical_payload).map_err(|err| GameSaveExportError::Io {
                    op: "read_payload",
                    kind: err.kind(),
                })?;
                if data.len() as u64 != blob.size_bytes {
                    return Err(GameSaveExportError::PayloadSizeMismatch);
                }
                if let Some(expected_sha) = &blob.sha256 {
                    let actual_sha = hex_prefix_lower(&sha256(&data), 32);
                    if actual_sha != *expected_sha {
                        return Err(GameSaveExportError::PayloadChecksumMismatch);
                    }
                }
                total_bytes = total_bytes.saturating_add(blob.size_bytes);
                blobs.insert(blob.name.clone(), data);
                total_blobs = total_blobs.saturating_add(1);
            }

            let entry = ContainerEntry {
                display_name: container.display_name.clone(),
                blobs,
                last_modified_time: container.last_modified_unix_secs,
            };
            let serialized = serialize_container_file(&key, &container.name, &entry)
                .map_err(|reason| GameSaveExportError::SerializationFailed { reason })?;
            let dest = container_file_path(staging_dir, &key, &container.name);
            write_container_file_atomic(&dest, &serialized)
                .map_err(|reason| GameSaveExportError::SerializationFailed { reason })?;
            total_containers = total_containers.saturating_add(1);
        }
    }

    Ok((total_containers, total_blobs, total_bytes))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TargetState {
    Missing,
    EmptyDir,
    NonEmpty,
}

fn dir_is_non_empty(dir: &Path) -> Result<bool, GameSaveExportError> {
    let mut rd = fs::read_dir(dir).map_err(|err| GameSaveExportError::Io {
        op: "read_dir",
        kind: err.kind(),
    })?;
    match rd.next() {
        Some(Ok(_)) => Ok(true),
        Some(Err(err)) => Err(GameSaveExportError::Io {
            op: "read_dir_entry",
            kind: err.kind(),
        }),
        None => Ok(false),
    }
}

fn create_unique_staging_dir(
    parent: &Path,
    target_name: &str,
) -> Result<PathBuf, GameSaveExportError> {
    let pid = std::process::id();
    for _ in 0..MAX_STAGING_ATTEMPTS {
        let seq = STAGING_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".{target_name}.import-{pid}-{seq}.tmp"));
        match fs::create_dir(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(GameSaveExportError::Io {
                    op: "create_staging_dir",
                    kind: err.kind(),
                });
            }
        }
    }
    Err(GameSaveExportError::Io {
        op: "create_staging_dir",
        kind: ErrorKind::AlreadyExists,
    })
}

fn reserve_backup_sibling(
    parent: &Path,
    target_name: &str,
) -> Result<(PathBuf, String), GameSaveExportError> {
    let ts = unix_timestamp_secs().max(0);
    for attempt in 0..MAX_STAGING_ATTEMPTS {
        let name = if attempt == 0 {
            format!("{target_name}.backup-{ts}")
        } else {
            format!("{target_name}.backup-{ts}-{attempt}")
        };
        let path = parent.join(&name);
        match fs::symlink_metadata(&path) {
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok((path, name)),
            Ok(_) => continue,
            Err(err) => {
                return Err(GameSaveExportError::Io {
                    op: "stat_backup_sibling",
                    kind: err.kind(),
                });
            }
        }
    }
    Err(GameSaveExportError::Io {
        op: "reserve_backup_sibling",
        kind: ErrorKind::AlreadyExists,
    })
}

fn write_new_file_synced(path: &Path, bytes: &[u8]) -> Result<(), GameSaveExportError> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|err| GameSaveExportError::Io {
            op: "create_export_file",
            kind: err.kind(),
        })?;
    file.write_all(bytes)
        .map_err(|err| GameSaveExportError::Io {
            op: "write_export_file",
            kind: err.kind(),
        })?;
    file.sync_all().map_err(|err| GameSaveExportError::Io {
        op: "sync_export_file",
        kind: err.kind(),
    })?;
    Ok(())
}

fn sanitize_payload_stem(blob_name: &str) -> String {
    let mut out = String::new();
    let mut prev_dot = false;
    for ch in blob_name.chars() {
        if out.len() >= MAX_SANITIZED_STEM_LEN {
            break;
        }
        let mapped = if ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-') {
            prev_dot = false;
            ch
        } else if ch == '.' {
            if prev_dot {
                '_'
            } else {
                prev_dot = true;
                '.'
            }
        } else {
            prev_dot = false;
            '_'
        };
        out.push(mapped);
    }
    let trimmed = out.trim_matches('.');
    if trimmed.is_empty() {
        "blob".to_owned()
    } else {
        trimmed.to_owned()
    }
}

/// Validate a guest blob name matching `XGameSave` provider rules (`persistence.rs`):
/// non-empty UTF-8, bounded to [`MAX_BLOB_NAME_LEN`], and free of embedded NUL bytes.
///
/// Guest blob names are stored strictly as binary metadata inside `NXGSAVE1` containers
/// and never become host filesystem paths (payload file paths are validated separately
/// by [`resolve_safe_payload_path`]).
fn is_valid_blob_name(name: &str) -> bool {
    !name.is_empty() && name.len() <= MAX_BLOB_NAME_LEN && !name.as_bytes().contains(&0)
}

fn resolve_safe_payload_path(
    canonical_source: &Path,
    rel_file: &str,
) -> Result<PathBuf, GameSaveExportError> {
    if rel_file.is_empty()
        || rel_file.as_bytes().contains(&0)
        || rel_file.contains('\\')
        || rel_file.starts_with('/')
    {
        return Err(GameSaveExportError::UnsafePayloadPath);
    }
    if rel_file.len() >= 2
        && rel_file.as_bytes()[0].is_ascii_alphabetic()
        && rel_file.as_bytes()[1] == b':'
    {
        return Err(GameSaveExportError::UnsafePayloadPath);
    }

    let rel_path = Path::new(rel_file);
    let mut resolved = canonical_source.to_path_buf();
    let mut saw_component = false;
    for comp in rel_path.components() {
        match comp {
            Component::Normal(part) => {
                if part.is_empty() {
                    return Err(GameSaveExportError::UnsafePayloadPath);
                }
                resolved.push(part);
                saw_component = true;
            }
            Component::CurDir
            | Component::ParentDir
            | Component::RootDir
            | Component::Prefix(_) => {
                return Err(GameSaveExportError::UnsafePayloadPath);
            }
        }
    }
    if !saw_component {
        return Err(GameSaveExportError::UnsafePayloadPath);
    }
    Ok(resolved)
}

// -----------------------------------------------------------------------------
// Manifest data model + pure-std RFC 8259 JSON serializer & strict parser
// -----------------------------------------------------------------------------

struct ManifestPartition {
    scid: String,
    xuid: u64,
    containers: Vec<ManifestContainer>,
}

struct ManifestContainer {
    name: String,
    display_name: String,
    last_modified_unix_secs: i64,
    blobs: Vec<ManifestBlob>,
}

struct ManifestBlob {
    name: String,
    size_bytes: u64,
    sha256: Option<String>,
    file: String,
}

fn push_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn format_manifest_json(partitions: &[ManifestPartition]) -> String {
    use std::fmt::Write as _;

    let mut out = String::new();
    out.push_str("{\n");
    let _ = writeln!(out, "  \"schema_version\": {LOOSE_EXPORT_SCHEMA_VERSION},");
    out.push_str("  \"format\": ");
    push_json_string(&mut out, LOOSE_EXPORT_FORMAT);
    out.push_str(",\n");
    out.push_str("  \"partitions\": [");

    for (p_idx, part) in partitions.iter().enumerate() {
        if p_idx > 0 {
            out.push(',');
        }
        out.push_str("\n    {\n");
        out.push_str("      \"scid\": ");
        push_json_string(&mut out, &part.scid);
        out.push_str(",\n");
        let _ = writeln!(out, "      \"xuid\": \"0x{:016x}\",", part.xuid);
        out.push_str("      \"containers\": [");

        for (c_idx, container) in part.containers.iter().enumerate() {
            if c_idx > 0 {
                out.push(',');
            }
            out.push_str("\n        {\n");
            out.push_str("          \"name\": ");
            push_json_string(&mut out, &container.name);
            out.push_str(",\n");
            out.push_str("          \"display_name\": ");
            push_json_string(&mut out, &container.display_name);
            out.push_str(",\n");
            let _ = writeln!(
                out,
                "          \"last_modified_unix_secs\": {},",
                container.last_modified_unix_secs
            );
            out.push_str("          \"blobs\": [");

            for (b_idx, blob) in container.blobs.iter().enumerate() {
                if b_idx > 0 {
                    out.push(',');
                }
                out.push_str("\n            {\n");
                out.push_str("              \"name\": ");
                push_json_string(&mut out, &blob.name);
                out.push_str(",\n");
                let _ = writeln!(out, "              \"size_bytes\": {},", blob.size_bytes);
                if let Some(sha) = &blob.sha256 {
                    out.push_str("              \"sha256\": ");
                    push_json_string(&mut out, sha);
                    out.push_str(",\n");
                }
                out.push_str("              \"file\": ");
                push_json_string(&mut out, &blob.file);
                out.push_str("\n            }");
            }
            if !container.blobs.is_empty() {
                out.push_str("\n          ");
            }
            out.push_str("]\n        }");
        }
        if !part.containers.is_empty() {
            out.push_str("\n      ");
        }
        out.push_str("]\n    }");
    }
    if !partitions.is_empty() {
        out.push_str("\n  ");
    }
    out.push_str("]\n}\n");
    out
}

#[derive(Debug)]
enum JsonValue {
    Null,
    Bool,
    Int(i128),
    Str(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_root(mut self) -> Result<JsonValue, GameSaveExportError> {
        self.skip_ws();
        let value = self.parse_value(0)?;
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(GameSaveExportError::MalformedManifest {
                reason: "trailing_tokens",
            });
        }
        Ok(value)
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, GameSaveExportError> {
        if depth > MAX_JSON_DEPTH {
            return Err(GameSaveExportError::MalformedManifest {
                reason: "max_depth_exceeded",
            });
        }
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'"') => self.parse_string().map(JsonValue::Str),
            Some(b't') => self.expect_literal(b"true", JsonValue::Bool),
            Some(b'f') => self.expect_literal(b"false", JsonValue::Bool),
            Some(b'n') => self.expect_literal(b"null", JsonValue::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_integer().map(JsonValue::Int),
            _ => Err(GameSaveExportError::MalformedManifest {
                reason: "unexpected_token",
            }),
        }
    }

    fn expect_literal(
        &mut self,
        lit: &[u8],
        val: JsonValue,
    ) -> Result<JsonValue, GameSaveExportError> {
        let end = self.pos + lit.len();
        if self.bytes.get(self.pos..end) == Some(lit) {
            self.pos = end;
            Ok(val)
        } else {
            Err(GameSaveExportError::MalformedManifest {
                reason: "invalid_literal",
            })
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, GameSaveExportError> {
        self.pos += 1; // '{'
        self.skip_ws();
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(GameSaveExportError::MalformedManifest {
                    reason: "expected_object_key",
                });
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(GameSaveExportError::MalformedManifest {
                    reason: "expected_colon",
                });
            }
            self.pos += 1;
            let val = self.parse_value(depth)?;
            if map.insert(key, val).is_some() {
                return Err(GameSaveExportError::MalformedManifest {
                    reason: "duplicate_json_key",
                });
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => {
                    return Err(GameSaveExportError::MalformedManifest {
                        reason: "expected_comma_or_brace",
                    });
                }
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, GameSaveExportError> {
        self.pos += 1; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            let val = self.parse_value(depth)?;
            items.push(val);
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => {
                    return Err(GameSaveExportError::MalformedManifest {
                        reason: "expected_comma_or_bracket",
                    });
                }
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, GameSaveExportError> {
        self.pos += 1; // opening '"'
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            match b {
                b'"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.pos += 1;
                    let esc = self.bytes.get(self.pos).copied().ok_or(
                        GameSaveExportError::MalformedManifest {
                            reason: "unterminated_escape",
                        },
                    )?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\x08'),
                        b'f' => out.push('\x0c'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                // High surrogate must be followed by \uXXXX low surrogate.
                                if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                    return Err(GameSaveExportError::MalformedManifest {
                                        reason: "unpaired_surrogate",
                                    });
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(GameSaveExportError::MalformedManifest {
                                        reason: "invalid_low_surrogate",
                                    });
                                }
                                let scalar = 0x10000
                                    + (((u32::from(code) - 0xD800) << 10)
                                        | (u32::from(low) - 0xDC00));
                                let ch = char::from_u32(scalar).ok_or(
                                    GameSaveExportError::MalformedManifest {
                                        reason: "invalid_unicode_scalar",
                                    },
                                )?;
                                out.push(ch);
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return Err(GameSaveExportError::MalformedManifest {
                                    reason: "unpaired_surrogate",
                                });
                            } else {
                                let ch = char::from_u32(u32::from(code)).ok_or(
                                    GameSaveExportError::MalformedManifest {
                                        reason: "invalid_unicode_scalar",
                                    },
                                )?;
                                out.push(ch);
                            }
                        }
                        _ => {
                            return Err(GameSaveExportError::MalformedManifest {
                                reason: "invalid_escape",
                            });
                        }
                    }
                }
                0x00..=0x1F => {
                    return Err(GameSaveExportError::MalformedManifest {
                        reason: "unescaped_control_char",
                    });
                }
                0x20..=0x7F => {
                    out.push(b as char);
                    self.pos += 1;
                }
                _ => {
                    let seq_len = match b {
                        0xC2..=0xDF => 2,
                        0xE0..=0xEF => 3,
                        0xF0..=0xF4 => 4,
                        _ => {
                            return Err(GameSaveExportError::MalformedManifest {
                                reason: "invalid_utf8",
                            });
                        }
                    };
                    let slice = self.bytes.get(self.pos..self.pos + seq_len).ok_or(
                        GameSaveExportError::MalformedManifest {
                            reason: "invalid_utf8",
                        },
                    )?;
                    let s = std::str::from_utf8(slice).map_err(|_| {
                        GameSaveExportError::MalformedManifest {
                            reason: "invalid_utf8",
                        }
                    })?;
                    let ch = s
                        .chars()
                        .next()
                        .ok_or(GameSaveExportError::MalformedManifest {
                            reason: "invalid_utf8",
                        })?;
                    out.push(ch);
                    self.pos += seq_len;
                }
            }
        }
        Err(GameSaveExportError::MalformedManifest {
            reason: "unterminated_string",
        })
    }

    fn parse_hex4(&mut self) -> Result<u16, GameSaveExportError> {
        let slice = self.bytes.get(self.pos..self.pos + 4).ok_or(
            GameSaveExportError::MalformedManifest {
                reason: "truncated_unicode_escape",
            },
        )?;
        self.pos += 4;
        let mut val = 0u16;
        for &b in slice {
            let digit = match b {
                b'0'..=b'9' => u16::from(b - b'0'),
                b'a'..=b'f' => u16::from(b - b'a' + 10),
                b'A'..=b'F' => u16::from(b - b'A' + 10),
                _ => {
                    return Err(GameSaveExportError::MalformedManifest {
                        reason: "invalid_unicode_escape",
                    });
                }
            };
            val = (val << 4) | digit;
        }
        Ok(val)
    }

    fn parse_integer(&mut self) -> Result<i128, GameSaveExportError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(GameSaveExportError::MalformedManifest {
                        reason: "leading_zero",
                    });
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => {
                return Err(GameSaveExportError::MalformedManifest {
                    reason: "invalid_number",
                });
            }
        }
        if matches!(self.peek(), Some(b'.' | b'e' | b'E')) {
            return Err(GameSaveExportError::MalformedManifest {
                reason: "non_integer_number",
            });
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| {
            GameSaveExportError::MalformedManifest {
                reason: "invalid_number",
            }
        })?;
        s.parse::<i128>()
            .map_err(|_| GameSaveExportError::MalformedManifest {
                reason: "number_overflow",
            })
    }
}

fn parse_manifest_json(text: &str) -> Result<Vec<ManifestPartition>, GameSaveExportError> {
    let root = JsonParser::new(text).parse_root()?;
    let JsonValue::Object(mut obj) = root else {
        return Err(GameSaveExportError::MalformedManifest {
            reason: "root_not_object",
        });
    };

    let version_val =
        obj.remove("schema_version")
            .ok_or(GameSaveExportError::MalformedManifest {
                reason: "missing_schema_version",
            })?;
    let version = match version_val {
        JsonValue::Int(v) => {
            u32::try_from(v).map_err(|_| GameSaveExportError::MalformedManifest {
                reason: "invalid_schema_version",
            })?
        }
        _ => {
            return Err(GameSaveExportError::MalformedManifest {
                reason: "schema_version_not_int",
            });
        }
    };
    if version != LOOSE_EXPORT_SCHEMA_VERSION {
        return Err(GameSaveExportError::UnsupportedSchemaVersion { version });
    }

    let format_val = obj
        .remove("format")
        .ok_or(GameSaveExportError::MalformedManifest {
            reason: "missing_format",
        })?;
    let JsonValue::Str(format_str) = format_val else {
        return Err(GameSaveExportError::UnsupportedFormat);
    };
    if format_str != LOOSE_EXPORT_FORMAT {
        return Err(GameSaveExportError::UnsupportedFormat);
    }

    let parts_val = obj
        .remove("partitions")
        .ok_or(GameSaveExportError::MalformedManifest {
            reason: "missing_partitions",
        })?;
    let JsonValue::Array(part_items) = parts_val else {
        return Err(GameSaveExportError::MalformedManifest {
            reason: "partitions_not_array",
        });
    };

    let mut partitions = Vec::with_capacity(part_items.len());
    for item in part_items {
        let JsonValue::Object(mut pobj) = item else {
            return Err(GameSaveExportError::MalformedManifest {
                reason: "partition_not_object",
            });
        };
        let scid = take_required_string(&mut pobj, "scid", "missing_scid")?;
        let xuid = parse_xuid_value(
            pobj.remove("xuid")
                .ok_or(GameSaveExportError::InvalidXuid)?,
        )?;
        let containers_val =
            pobj.remove("containers")
                .ok_or(GameSaveExportError::MalformedManifest {
                    reason: "missing_containers",
                })?;
        let JsonValue::Array(container_items) = containers_val else {
            return Err(GameSaveExportError::MalformedManifest {
                reason: "containers_not_array",
            });
        };

        let mut containers = Vec::with_capacity(container_items.len());
        for citem in container_items {
            let JsonValue::Object(mut cobj) = citem else {
                return Err(GameSaveExportError::MalformedManifest {
                    reason: "container_not_object",
                });
            };
            let name = take_required_string(&mut cobj, "name", "missing_container_name")?;
            let display_name = match cobj.remove("display_name") {
                Some(JsonValue::Str(s)) => s,
                None => name.clone(),
                _ => {
                    return Err(GameSaveExportError::MalformedManifest {
                        reason: "display_name_not_string",
                    });
                }
            };
            let last_modified_unix_secs = match cobj.remove("last_modified_unix_secs") {
                Some(JsonValue::Int(v)) => {
                    i64::try_from(v).map_err(|_| GameSaveExportError::MalformedManifest {
                        reason: "invalid_timestamp",
                    })?
                }
                None => 0,
                _ => {
                    return Err(GameSaveExportError::MalformedManifest {
                        reason: "timestamp_not_int",
                    });
                }
            };
            let blobs_val = cobj
                .remove("blobs")
                .ok_or(GameSaveExportError::MalformedManifest {
                    reason: "missing_blobs",
                })?;
            let JsonValue::Array(blob_items) = blobs_val else {
                return Err(GameSaveExportError::MalformedManifest {
                    reason: "blobs_not_array",
                });
            };

            let mut blobs = Vec::with_capacity(blob_items.len());
            for bitem in blob_items {
                let JsonValue::Object(mut bobj) = bitem else {
                    return Err(GameSaveExportError::MalformedManifest {
                        reason: "blob_not_object",
                    });
                };
                let bname = take_required_string(&mut bobj, "name", "missing_blob_name")?;
                let file = take_required_string(&mut bobj, "file", "missing_blob_file")?;
                let size_val =
                    bobj.remove("size_bytes")
                        .ok_or(GameSaveExportError::MalformedManifest {
                            reason: "missing_blob_size",
                        })?;
                let size_bytes = match size_val {
                    JsonValue::Int(v) => {
                        u64::try_from(v).map_err(|_| GameSaveExportError::MalformedManifest {
                            reason: "invalid_blob_size",
                        })?
                    }
                    _ => {
                        return Err(GameSaveExportError::MalformedManifest {
                            reason: "blob_size_not_int",
                        });
                    }
                };
                let sha256 = match bobj.remove("sha256") {
                    Some(JsonValue::Str(s)) => {
                        let lower = s.to_ascii_lowercase();
                        if lower.len() != 64
                            || !lower
                                .bytes()
                                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
                        {
                            return Err(GameSaveExportError::MalformedManifest {
                                reason: "invalid_sha256",
                            });
                        }
                        Some(lower)
                    }
                    Some(JsonValue::Null) | None => None,
                    _ => {
                        return Err(GameSaveExportError::MalformedManifest {
                            reason: "sha256_not_string",
                        });
                    }
                };
                blobs.push(ManifestBlob {
                    name: bname,
                    size_bytes,
                    sha256,
                    file,
                });
            }
            containers.push(ManifestContainer {
                name,
                display_name,
                last_modified_unix_secs,
                blobs,
            });
        }
        partitions.push(ManifestPartition {
            scid,
            xuid,
            containers,
        });
    }

    Ok(partitions)
}

fn take_required_string(
    map: &mut BTreeMap<String, JsonValue>,
    key: &str,
    missing_reason: &'static str,
) -> Result<String, GameSaveExportError> {
    match map.remove(key) {
        Some(JsonValue::Str(s)) => Ok(s),
        Some(_) => Err(GameSaveExportError::MalformedManifest {
            reason: "expected_string",
        }),
        None => Err(GameSaveExportError::MalformedManifest {
            reason: missing_reason,
        }),
    }
}

fn parse_xuid_value(val: JsonValue) -> Result<u64, GameSaveExportError> {
    match val {
        JsonValue::Int(v) => u64::try_from(v).map_err(|_| GameSaveExportError::InvalidXuid),
        JsonValue::Str(s) => {
            let trimmed = s.trim();
            if let Some(hex) = trimmed
                .strip_prefix("0x")
                .or_else(|| trimmed.strip_prefix("0X"))
            {
                if hex.is_empty() || hex.len() > 16 {
                    return Err(GameSaveExportError::InvalidXuid);
                }
                u64::from_str_radix(hex, 16).map_err(|_| GameSaveExportError::InvalidXuid)
            } else {
                trimmed
                    .parse::<u64>()
                    .map_err(|_| GameSaveExportError::InvalidXuid)
            }
        }
        _ => Err(GameSaveExportError::InvalidXuid),
    }
}
