//! Platform-neutral verified dynamic library loading confined to a fixed directory.
//!
//! Public signatures expose zero Win32 or POSIX types. On Windows, the default
//! implementation verifies the file's Authenticode signature via `WinVerifyTrust`,
//! checks that the signing certificate belongs to an expected vendor, and loads
//! the library by full path via `LoadLibraryExW` with
//! `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32`. On Linux
//! and macOS, [`UnsupportedSignedLibraryLoader`] performs the same path checks
//! and returns [`LibraryLoadError::UnsupportedPlatform`] so callers fall back
//! cleanly without attempting to load nonexistent vendor binaries.

use std::ffi::{CStr, c_void};
use std::fmt;
use std::path::{Component, Path, PathBuf};

use thiserror::Error;

/// Failure returned when verifying or loading a vendor dynamic library.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum LibraryLoadError {
    /// The caller supplied a non-absolute or invalid allowed directory path.
    #[error("allowed library directory must be an absolute path")]
    RelativeDirectory,

    /// The caller supplied a relative library path instead of a full path.
    #[error("library path must be an absolute path")]
    RelativePath,

    /// The resolved library path lies outside the allowed directory (including
    /// parent-directory traversal, nested subdirectories, or escaping symlinks).
    #[error("library path is outside the allowed directory")]
    OutsideAllowedDirectory,

    /// The allowed directory or target library file does not exist.
    #[error("library file does not exist")]
    NotFound,

    /// Signed vendor runtime libraries are not shipped for this host OS.
    #[error("signed vendor libraries are not available on {0}")]
    UnsupportedPlatform(&'static str),

    /// OS signature verification rejected the file (for example unsigned,
    /// corrupt, tampered, expired, or untrusted root).
    #[error("Authenticode signature check failed: {reason}")]
    SignatureInvalid {
        /// Human-readable verification failure detail.
        reason: String,
    },

    /// The file had a valid OS signature, but its signer did not match any
    /// expected vendor name.
    #[error("library signer '{signer}' does not match an expected vendor")]
    ForeignSigner {
        /// Subject organization or common name extracted from the leaf certificate.
        signer: String,
    },

    /// The OS loader failed to load the verified library file.
    #[error("failed to load library: {reason}")]
    LoadFailed {
        /// Human-readable OS loader error detail.
        reason: String,
    },
}

/// RAII handle to a dynamically loaded shared library.
///
/// Implementations free the underlying OS module handle in [`Drop`].
pub trait LoadedLibrary: Send + Sync + fmt::Debug {
    /// Resolve an exported C symbol by NUL-terminated ASCII name.
    ///
    /// Returns `None` when the symbol is not exported by this library.
    fn symbol(&self, name: &CStr) -> Option<*const c_void>;
}

/// Platform-neutral loader for Authenticode-verified vendor dynamic libraries
/// confined to a fixed directory.
///
/// - **Windows:** Validates full-path direct containment inside `allowed_dir`,
///   verifies the Authenticode signature via `WinVerifyTrust`, checks the leaf
///   signer certificate against `expected_signers`, and loads the file by full
///   path via `LoadLibraryExW` with
///   `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32`.
/// - **Linux and macOS:** Validates path containment and returns
///   [`LibraryLoadError::UnsupportedPlatform`].
pub trait SignedLibraryLoader: Send + Sync {
    /// Returns `Some(platform)` on host operating systems that do not have
    /// signed vendor runtime libraries (such as `"Linux"` or `"macOS"`), or
    /// `None` when signed library loading is supported.
    fn unsupported_platform(&self) -> Option<&'static str> {
        None
    }

    /// Verify that `library_path` is an absolute path directly inside the
    /// absolute directory `allowed_dir`, passes OS signature verification, and
    /// is signed by one of `expected_signers`, without loading it.
    fn verify_in_dir(
        &self,
        allowed_dir: &Path,
        library_path: &Path,
        expected_signers: &[&str],
    ) -> Result<PathBuf, LibraryLoadError>;

    /// Verify and load `library_path` from the fixed directory `allowed_dir`.
    ///
    /// Relative paths, paths outside `allowed_dir`, unsigned or untrusted files,
    /// and foreign signers are all refused.
    fn load_verified_in_dir(
        &self,
        allowed_dir: &Path,
        library_path: &Path,
        expected_signers: &[&str],
    ) -> Result<Box<dyn LoadedLibrary>, LibraryLoadError>;
}

/// Complete fallback [`SignedLibraryLoader`] for platforms where signed vendor
/// DLLs do not exist (Linux and macOS).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnsupportedSignedLibraryLoader {
    platform: &'static str,
}

impl UnsupportedSignedLibraryLoader {
    /// Construct an unsupported-platform loader reporting `platform`.
    #[must_use]
    pub const fn new(platform: &'static str) -> Self {
        Self { platform }
    }
}

impl SignedLibraryLoader for UnsupportedSignedLibraryLoader {
    fn unsupported_platform(&self) -> Option<&'static str> {
        Some(self.platform)
    }

    fn verify_in_dir(
        &self,
        allowed_dir: &Path,
        library_path: &Path,
        _expected_signers: &[&str],
    ) -> Result<PathBuf, LibraryLoadError> {
        let _ = validate_library_in_dir(allowed_dir, library_path)?;
        Err(LibraryLoadError::UnsupportedPlatform(self.platform))
    }

    fn load_verified_in_dir(
        &self,
        allowed_dir: &Path,
        library_path: &Path,
        expected_signers: &[&str],
    ) -> Result<Box<dyn LoadedLibrary>, LibraryLoadError> {
        let _ = self.verify_in_dir(allowed_dir, library_path, expected_signers)?;
        Err(LibraryLoadError::UnsupportedPlatform(self.platform))
    }
}

/// Validate that `library_path` is an absolute path naming a regular file
/// directly inside the absolute directory `allowed_dir`, and return its
/// canonicalized path.
///
/// Refuses:
/// - relative `allowed_dir` or `library_path`
/// - `..` parent-directory traversal components
/// - nested subdirectories or files outside `allowed_dir`
/// - filenames containing `:` (such as Windows alternate data streams) or NUL bytes
/// - symlinks or junctions resolving outside `allowed_dir`
pub fn validate_library_in_dir(
    allowed_dir: &Path,
    library_path: &Path,
) -> Result<PathBuf, LibraryLoadError> {
    if !allowed_dir.is_absolute() || path_has_parent_dir(allowed_dir) || path_has_nul(allowed_dir) {
        return Err(LibraryLoadError::RelativeDirectory);
    }
    if !library_path.is_absolute() {
        return Err(LibraryLoadError::RelativePath);
    }
    if path_has_nul(library_path) {
        return Err(LibraryLoadError::LoadFailed {
            reason: "library path contains an interior NUL byte".to_string(),
        });
    }
    if path_has_parent_dir(library_path) {
        return Err(LibraryLoadError::OutsideAllowedDirectory);
    }
    let Some(file_name) = library_path.file_name() else {
        return Err(LibraryLoadError::OutsideAllowedDirectory);
    };
    if file_name.to_string_lossy().contains(':') {
        return Err(LibraryLoadError::OutsideAllowedDirectory);
    }
    let Some(lexical_parent) = library_path.parent() else {
        return Err(LibraryLoadError::OutsideAllowedDirectory);
    };
    if !paths_lexically_equal(lexical_parent, allowed_dir) {
        return Err(LibraryLoadError::OutsideAllowedDirectory);
    }

    let canon_dir = match std::fs::canonicalize(allowed_dir) {
        Ok(p) if p.is_dir() => p,
        Ok(_) => return Err(LibraryLoadError::NotFound),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Err(LibraryLoadError::NotFound);
        }
        Err(err) => {
            return Err(LibraryLoadError::LoadFailed {
                reason: format!("could not resolve allowed directory: {err}"),
            });
        }
    };

    let canon_file = match std::fs::canonicalize(library_path) {
        Ok(p) => p,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
            return Err(LibraryLoadError::NotFound);
        }
        Err(err) => {
            return Err(LibraryLoadError::LoadFailed {
                reason: format!("could not resolve library path: {err}"),
            });
        }
    };

    if !canon_file.is_file() {
        return Err(LibraryLoadError::NotFound);
    }
    if canon_file.parent() != Some(canon_dir.as_path()) {
        return Err(LibraryLoadError::OutsideAllowedDirectory);
    }

    Ok(canon_file)
}

/// Normalize a certificate subject organization or common name for exact
/// vendor comparison (trim whitespace, strip optional trailing period, ASCII
/// lowercase).
#[must_use]
pub fn normalize_signer_name(name: &str) -> String {
    name.trim()
        .trim_end_matches('.')
        .trim()
        .to_ascii_lowercase()
}

/// Return `true` when the extracted certificate subject matches one of
/// `expected_signers`.
///
/// When the subject Organization (`O`) attribute is present, it is authoritative
/// and must match `expected_signers` (preventing a foreign organization from
/// matching via a deceptive Common Name). Only when `O` is absent is the
/// Common Name (`CN`) checked.
#[must_use]
pub fn signer_matches_vendor(
    organization: Option<&str>,
    common_name: Option<&str>,
    expected_signers: &[&str],
) -> bool {
    if expected_signers.is_empty() {
        return false;
    }
    let candidate = match organization.map(str::trim).filter(|s| !s.is_empty()) {
        Some(org) => org,
        None => match common_name.map(str::trim).filter(|s| !s.is_empty()) {
            Some(cn) => cn,
            None => return false,
        },
    };
    let normalized = normalize_signer_name(candidate);
    expected_signers
        .iter()
        .any(|expected| normalize_signer_name(expected) == normalized)
}

fn path_has_parent_dir(path: &Path) -> bool {
    path.components().any(|c| matches!(c, Component::ParentDir))
}

fn path_has_nul(path: &Path) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        path.as_os_str().encode_wide().any(|u| u == 0)
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        path.as_os_str().as_bytes().contains(&0)
    }
    #[cfg(not(any(windows, unix)))]
    {
        path.to_string_lossy().contains('\0')
    }
}

fn paths_lexically_equal(a: &Path, b: &Path) -> bool {
    let a_comps: Vec<_> = a
        .components()
        .filter(|c| !matches!(c, Component::CurDir))
        .collect();
    let b_comps: Vec<_> = b
        .components()
        .filter(|c| !matches!(c, Component::CurDir))
        .collect();
    if a_comps.len() != b_comps.len() {
        return false;
    }
    #[cfg(windows)]
    {
        a_comps.iter().zip(b_comps.iter()).all(|(ac, bc)| {
            ac.as_os_str()
                .to_string_lossy()
                .eq_ignore_ascii_case(&bc.as_os_str().to_string_lossy())
        })
    }
    #[cfg(not(windows))]
    {
        a_comps == b_comps
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use super::{
        LibraryLoadError, SignedLibraryLoader, UnsupportedSignedLibraryLoader,
        signer_matches_vendor, validate_library_in_dir,
    };

    fn unique_temp_root(label: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("nyxia-os-lib-test-{label}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp test root");
        dir
    }

    #[test]
    fn rejects_relative_library_path_and_relative_directory() {
        let root = unique_temp_root("relative");
        let ffx_dir = root.join("fidelityfx");
        std::fs::create_dir_all(&ffx_dir).unwrap();

        assert_eq!(
            validate_library_in_dir(&ffx_dir, Path::new("amd_fidelityfx_loader_vk.dll")),
            Err(LibraryLoadError::RelativePath)
        );
        assert_eq!(
            validate_library_in_dir(
                &ffx_dir,
                Path::new("./fidelityfx/amd_fidelityfx_loader_vk.dll")
            ),
            Err(LibraryLoadError::RelativePath)
        );
        assert_eq!(
            validate_library_in_dir(
                Path::new("fidelityfx"),
                &ffx_dir.join("amd_fidelityfx_loader_vk.dll")
            ),
            Err(LibraryLoadError::RelativeDirectory)
        );

        let loader = crate::default_signed_library_loader();
        let err = loader
            .load_verified_in_dir(
                &ffx_dir,
                Path::new("amd_fidelityfx_loader_vk.dll"),
                &["Advanced Micro Devices, Inc."],
            )
            .expect_err("relative path must be refused");
        assert_eq!(err, LibraryLoadError::RelativePath);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn rejects_files_outside_allowed_directory() {
        let root = unique_temp_root("outside");
        let ffx_dir = root.join("fidelityfx");
        let sibling_dir = root.join("other");
        let nested_dir = ffx_dir.join("nested");
        std::fs::create_dir_all(&ffx_dir).unwrap();
        std::fs::create_dir_all(&sibling_dir).unwrap();
        std::fs::create_dir_all(&nested_dir).unwrap();

        let outside_file = sibling_dir.join("amd_fidelityfx_loader_vk.dll");
        let root_file = root.join("amd_fidelityfx_loader_vk.dll");
        let nested_file = nested_dir.join("amd_fidelityfx_loader_vk.dll");
        std::fs::write(&outside_file, b"unsigned stub").unwrap();
        std::fs::write(&root_file, b"unsigned stub").unwrap();
        std::fs::write(&nested_file, b"unsigned stub").unwrap();

        let traversal = ffx_dir.join("..").join("amd_fidelityfx_loader_vk.dll");

        assert_eq!(
            validate_library_in_dir(&ffx_dir, &outside_file),
            Err(LibraryLoadError::OutsideAllowedDirectory)
        );
        assert_eq!(
            validate_library_in_dir(&ffx_dir, &root_file),
            Err(LibraryLoadError::OutsideAllowedDirectory)
        );
        assert_eq!(
            validate_library_in_dir(&ffx_dir, &nested_file),
            Err(LibraryLoadError::OutsideAllowedDirectory)
        );
        assert_eq!(
            validate_library_in_dir(&ffx_dir, &traversal),
            Err(LibraryLoadError::OutsideAllowedDirectory)
        );

        let loader = crate::default_signed_library_loader();
        let err = loader
            .load_verified_in_dir(&ffx_dir, &outside_file, &["Advanced Micro Devices, Inc."])
            .expect_err("file outside allowed directory must be refused");
        assert_eq!(err, LibraryLoadError::OutsideAllowedDirectory);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn signer_matching_accepts_expected_vendor_and_rejects_foreign() {
        let allowed = [
            "Advanced Micro Devices, Inc.",
            "Advanced Micro Devices Inc.",
        ];

        assert!(signer_matches_vendor(
            Some("Advanced Micro Devices, Inc."),
            Some("Advanced Micro Devices, Inc."),
            &allowed
        ));
        assert!(signer_matches_vendor(
            Some("Advanced Micro Devices Inc."),
            None,
            &allowed
        ));
        assert!(signer_matches_vendor(
            Some("Advanced Micro Devices, Inc"),
            None,
            &allowed
        ));
        assert!(signer_matches_vendor(
            None,
            Some("Advanced Micro Devices, Inc."),
            &allowed
        ));

        // Foreign organization must be rejected even if CN mimics the vendor.
        assert!(!signer_matches_vendor(
            Some("Microsoft Corporation"),
            Some("Microsoft Corporation"),
            &allowed
        ));
        assert!(!signer_matches_vendor(
            Some("Foreign Publisher LLC"),
            Some("Advanced Micro Devices, Inc."),
            &allowed
        ));
        // Substring matches are never accepted.
        assert!(!signer_matches_vendor(
            Some("Advanced Micro Devices, Inc. Unofficial"),
            None,
            &allowed
        ));
        assert!(!signer_matches_vendor(None, None, &allowed));
        assert!(!signer_matches_vendor(
            Some("Advanced Micro Devices, Inc."),
            None,
            &[]
        ));
    }

    #[test]
    fn unsupported_platform_loader_falls_back_after_path_validation() {
        let root = unique_temp_root("unsupported-fallback");
        let ffx_dir = root.join("fidelityfx");
        std::fs::create_dir_all(&ffx_dir).unwrap();
        let stub = ffx_dir.join("amd_fidelityfx_loader_vk.dll");
        std::fs::write(&stub, b"stub").unwrap();

        for platform in ["Linux", "macOS"] {
            let loader = UnsupportedSignedLibraryLoader::new(platform);
            assert_eq!(loader.unsupported_platform(), Some(platform));

            // Relative paths and outside-dir paths are still refused first.
            assert_eq!(
                loader
                    .load_verified_in_dir(
                        &ffx_dir,
                        Path::new("amd_fidelityfx_loader_vk.dll"),
                        &["Advanced Micro Devices, Inc."],
                    )
                    .unwrap_err(),
                LibraryLoadError::RelativePath
            );
            assert_eq!(
                loader
                    .load_verified_in_dir(
                        &ffx_dir,
                        &root.join("amd_fidelityfx_loader_vk.dll"),
                        &["Advanced Micro Devices, Inc."],
                    )
                    .unwrap_err(),
                LibraryLoadError::OutsideAllowedDirectory
            );

            // A file inside the folder reports UnsupportedPlatform cleanly.
            assert_eq!(
                loader
                    .load_verified_in_dir(&ffx_dir, &stub, &["Advanced Micro Devices, Inc."])
                    .unwrap_err(),
                LibraryLoadError::UnsupportedPlatform(platform)
            );
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    #[cfg(any(target_os = "linux", target_os = "macos"))]
    #[test]
    fn default_unix_loader_reports_unsupported_platform() {
        let root = unique_temp_root("unix-default");
        let ffx_dir = root.join("fidelityfx");
        std::fs::create_dir_all(&ffx_dir).unwrap();
        let stub = ffx_dir.join("amd_fidelityfx_loader_vk.dll");
        std::fs::write(&stub, b"stub").unwrap();

        let loader = crate::default_signed_library_loader();
        assert!(loader.unsupported_platform().is_some());
        let err = loader
            .load_verified_in_dir(&ffx_dir, &stub, &["Advanced Micro Devices, Inc."])
            .unwrap_err();
        assert!(matches!(err, LibraryLoadError::UnsupportedPlatform(_)));

        let _ = std::fs::remove_dir_all(&root);
    }
}
