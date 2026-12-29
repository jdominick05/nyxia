use crate::library::{
    LibraryLoadError, LoadedLibrary, SignedLibraryLoader, UnsupportedSignedLibraryLoader,
};

/// Linux fallback implementation of [`SignedLibraryLoader`].
///
/// AMD FidelityFX SDK 2.4 does not ship Linux runtime libraries, so this loader
/// validates path containment and returns
/// [`LibraryLoadError::UnsupportedPlatform`] for files inside the folder.
#[derive(Debug, Default, Clone, Copy)]
pub struct LinuxSignedLibraryLoader;

impl LinuxSignedLibraryLoader {
    /// Create a new Linux signed-library loader fallback.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl SignedLibraryLoader for LinuxSignedLibraryLoader {
    fn unsupported_platform(&self) -> Option<&'static str> {
        UnsupportedSignedLibraryLoader::new("Linux").unsupported_platform()
    }

    fn verify_in_dir(
        &self,
        allowed_dir: &std::path::Path,
        library_path: &std::path::Path,
        expected_signers: &[&str],
    ) -> Result<std::path::PathBuf, LibraryLoadError> {
        UnsupportedSignedLibraryLoader::new("Linux").verify_in_dir(
            allowed_dir,
            library_path,
            expected_signers,
        )
    }

    fn load_verified_in_dir(
        &self,
        allowed_dir: &std::path::Path,
        library_path: &std::path::Path,
        expected_signers: &[&str],
    ) -> Result<Box<dyn LoadedLibrary>, LibraryLoadError> {
        UnsupportedSignedLibraryLoader::new("Linux").load_verified_in_dir(
            allowed_dir,
            library_path,
            expected_signers,
        )
    }
}
