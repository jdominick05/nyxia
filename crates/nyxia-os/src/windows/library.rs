//! Windows Authenticode-verified dynamic library loader (`WinVerifyTrust` + `LoadLibraryExW`).

use std::ffi::{CStr, OsString, c_void};
use std::fs::{File, OpenOptions};
use std::mem::size_of;
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::os::windows::fs::OpenOptionsExt;
use std::os::windows::io::AsRawHandle;
use std::path::{Path, PathBuf};

use windows_sys::Win32::Foundation::{
    FreeLibrary, GetLastError, HANDLE, HMODULE, HWND, INVALID_HANDLE_VALUE,
};
use windows_sys::Win32::Security::Cryptography::{
    CERT_CONTEXT, CERT_NAME_ATTR_TYPE, CertGetNameStringW, szOID_COMMON_NAME,
    szOID_ORGANIZATION_NAME,
};
use windows_sys::Win32::Security::WinTrust::{
    WINTRUST_ACTION_GENERIC_VERIFY_V2, WINTRUST_DATA, WINTRUST_DATA_0, WINTRUST_FILE_INFO,
    WTD_CACHE_ONLY_URL_RETRIEVAL, WTD_CHOICE_FILE, WTD_REVOKE_NONE, WTD_STATEACTION_CLOSE,
    WTD_STATEACTION_VERIFY, WTD_UI_NONE, WTD_UICONTEXT_EXECUTE, WTHelperGetProvCertFromChain,
    WTHelperGetProvSignerFromChain, WTHelperProvDataFromStateData, WinVerifyTrust,
};
use windows_sys::Win32::System::LibraryLoader::{
    GetProcAddress, LOAD_LIBRARY_FLAGS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR,
    LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExW,
};

use crate::library::{
    LibraryLoadError, LoadedLibrary, SignedLibraryLoader, signer_matches_vendor,
    validate_library_in_dir,
};

/// Win32 `FILE_SHARE_READ` share flag: allows `LoadLibraryExW` to map the
/// file for read/execute while blocking concurrent writes or renames/deletes
/// between `WinVerifyTrust` and `LoadLibraryExW`.
const FILE_SHARE_READ: u32 = 0x0000_0001;

/// `LoadLibraryExW` flags restricting dependent DLL resolution strictly to the
/// target library's own directory and `%SystemRoot%\System32`.
pub(super) const VERIFIED_LOAD_FLAGS: LOAD_LIBRARY_FLAGS =
    LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32;

const TRUST_E_NOSIGNATURE: i32 = 0x800B_0100u32 as i32;
const TRUST_E_EXPLICIT_DISTRUST: i32 = 0x800B_0111u32 as i32;
const TRUST_E_SUBJECT_NOT_TRUSTED: i32 = 0x800B_0004u32 as i32;
const TRUST_E_SUBJECT_FORM_UNKNOWN: i32 = 0x800B_0003u32 as i32;
const TRUST_E_BAD_DIGEST: i32 = 0x8009_6010u32 as i32;
const CERT_E_EXPIRED: i32 = 0x800B_0101u32 as i32;
const CERT_E_UNTRUSTEDROOT: i32 = 0x800B_0109u32 as i32;
const CERT_E_REVOKED: i32 = 0x800B_010Cu32 as i32;

/// Windows implementation of [`SignedLibraryLoader`].
#[derive(Debug, Default, Clone, Copy)]
pub struct WindowsSignedLibraryLoader;

impl WindowsSignedLibraryLoader {
    /// Create a new Windows verified dynamic library loader.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

/// RAII wrapper around a Windows `HMODULE` loaded via `LoadLibraryExW`.
struct WindowsLoadedLibrary {
    module: HMODULE,
}

// SAFETY: A Windows `HMODULE` and its exported function addresses are
// process-wide immutable values freed once in `Drop`.
unsafe impl Send for WindowsLoadedLibrary {}
// SAFETY: `WindowsLoadedLibrary` exposes only read-only `GetProcAddress` lookups
// and frees its `HMODULE` exclusively when dropped.
unsafe impl Sync for WindowsLoadedLibrary {}

impl std::fmt::Debug for WindowsLoadedLibrary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WindowsLoadedLibrary")
            .field("loaded", &(!self.module.is_null()))
            .finish()
    }
}

impl Drop for WindowsLoadedLibrary {
    fn drop(&mut self) {
        if !self.module.is_null() {
            // SAFETY: `self.module` was returned by `LoadLibraryExW` and is
            // freed exactly once here.
            unsafe {
                let _ = FreeLibrary(self.module);
            }
            self.module = std::ptr::null_mut();
        }
    }
}

impl LoadedLibrary for WindowsLoadedLibrary {
    fn symbol(&self, name: &CStr) -> Option<*const c_void> {
        if self.module.is_null() {
            return None;
        }
        // SAFETY: `self.module` is a live `HMODULE` and `name` is NUL-terminated.
        let proc = unsafe { GetProcAddress(self.module, name.as_ptr().cast::<u8>()) };
        proc.map(|f| f as *const c_void)
    }
}

impl SignedLibraryLoader for WindowsSignedLibraryLoader {
    fn verify_in_dir(
        &self,
        allowed_dir: &Path,
        library_path: &Path,
        expected_signers: &[&str],
    ) -> Result<PathBuf, LibraryLoadError> {
        let canon = validate_library_in_dir(allowed_dir, library_path)?;
        let load_path = strip_verbatim_prefix(&canon);
        let file = open_pinned_read_only(&canon)?;
        verify_authenticode_and_signer(&load_path, &file, expected_signers)?;
        Ok(load_path)
    }

    fn load_verified_in_dir(
        &self,
        allowed_dir: &Path,
        library_path: &Path,
        expected_signers: &[&str],
    ) -> Result<Box<dyn LoadedLibrary>, LibraryLoadError> {
        let canon = validate_library_in_dir(allowed_dir, library_path)?;
        let load_path = strip_verbatim_prefix(&canon);
        // Keep the `FILE_SHARE_READ`-only handle open across `WinVerifyTrust`
        // and `LoadLibraryExW` to prevent concurrent writes or replacements.
        let file = open_pinned_read_only(&canon)?;
        verify_authenticode_and_signer(&load_path, &file, expected_signers)?;

        let wide = encode_wide_nul(&load_path);
        // SAFETY: `wide` is a valid NUL-terminated absolute UTF-16 path;
        // `hFile` must be null; `VERIFIED_LOAD_FLAGS` restricts dependent DLL
        // resolution to the DLL's own directory and System32.
        let module =
            unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), VERIFIED_LOAD_FLAGS) };
        drop(file);
        if module.is_null() {
            // SAFETY: `GetLastError` reads the calling thread's last Win32 error.
            let code = unsafe { GetLastError() };
            return Err(LibraryLoadError::LoadFailed {
                reason: format!("LoadLibraryExW failed (Win32 error {code})"),
            });
        }
        Ok(Box::new(WindowsLoadedLibrary { module }))
    }
}

fn open_pinned_read_only(path: &Path) -> Result<File, LibraryLoadError> {
    OpenOptions::new()
        .read(true)
        .share_mode(FILE_SHARE_READ)
        .open(path)
        .map_err(|err| {
            if err.kind() == std::io::ErrorKind::NotFound {
                LibraryLoadError::NotFound
            } else {
                LibraryLoadError::LoadFailed {
                    reason: format!("failed to open library for signature verification: {err}"),
                }
            }
        })
}

fn verify_authenticode_and_signer(
    path: &Path,
    file: &File,
    expected_signers: &[&str],
) -> Result<(), LibraryLoadError> {
    let wide_path = encode_wide_nul(path);
    let mut file_info = WINTRUST_FILE_INFO {
        cbStruct: size_of::<WINTRUST_FILE_INFO>() as u32,
        pcwszFilePath: wide_path.as_ptr(),
        hFile: file.as_raw_handle() as HANDLE,
        pgKnownSubject: std::ptr::null_mut(),
    };

    let mut data = WINTRUST_DATA {
        cbStruct: size_of::<WINTRUST_DATA>() as u32,
        dwUIChoice: WTD_UI_NONE,
        fdwRevocationChecks: WTD_REVOKE_NONE,
        dwUnionChoice: WTD_CHOICE_FILE,
        Anonymous: WINTRUST_DATA_0 {
            pFile: &mut file_info,
        },
        dwStateAction: WTD_STATEACTION_VERIFY,
        dwProvFlags: WTD_CACHE_ONLY_URL_RETRIEVAL,
        dwUIContext: WTD_UICONTEXT_EXECUTE,
        ..WINTRUST_DATA::default()
    };

    let mut action_guid = WINTRUST_ACTION_GENERIC_VERIFY_V2;
    // SAFETY: `action_guid`, `data`, `file_info`, and `wide_path` remain valid
    // on the stack throughout `WinVerifyTrust` and its matching close call.
    let status = unsafe {
        WinVerifyTrust(
            INVALID_HANDLE_VALUE as HWND,
            &mut action_guid,
            (&mut data as *mut WINTRUST_DATA).cast::<c_void>(),
        )
    };

    let result = if status != 0 {
        Err(LibraryLoadError::SignatureInvalid {
            reason: describe_wintrust_status(status),
        })
    } else {
        check_signer_from_state_data(data.hWVTStateData, expected_signers)
    };

    // Always close the WinVerifyTrust state handle regardless of outcome.
    data.dwStateAction = WTD_STATEACTION_CLOSE;
    // SAFETY: Closing the state data allocated by the `WTD_STATEACTION_VERIFY`
    // call above while `file_info` and `wide_path` are still live.
    unsafe {
        let _ = WinVerifyTrust(
            INVALID_HANDLE_VALUE as HWND,
            &mut action_guid,
            (&mut data as *mut WINTRUST_DATA).cast::<c_void>(),
        );
    }

    result
}

fn check_signer_from_state_data(
    state_data: HANDLE,
    expected_signers: &[&str],
) -> Result<(), LibraryLoadError> {
    if state_data.is_null() {
        return Err(LibraryLoadError::SignatureInvalid {
            reason: "WinVerifyTrust returned no state data".to_string(),
        });
    }

    // SAFETY: `state_data` is an active handle populated by `WinVerifyTrust`.
    let prov_data = unsafe { WTHelperProvDataFromStateData(state_data) };
    if prov_data.is_null() {
        return Err(LibraryLoadError::SignatureInvalid {
            reason: "WinVerifyTrust returned no provider data".to_string(),
        });
    }

    // SAFETY: `prov_data` is non-null; index 0 selects the primary signer,
    // `fcountersigner = 0` requests the primary signer rather than a countersigner.
    let signer = unsafe { WTHelperGetProvSignerFromChain(prov_data, 0, 0, 0) };
    if signer.is_null() {
        return Err(LibraryLoadError::SignatureInvalid {
            reason: "Authenticode signature contains no signer".to_string(),
        });
    }

    // SAFETY: `signer` is non-null; index 0 selects the leaf signing certificate.
    let prov_cert = unsafe { WTHelperGetProvCertFromChain(signer, 0) };
    if prov_cert.is_null() {
        return Err(LibraryLoadError::SignatureInvalid {
            reason: "Authenticode signer contains no leaf certificate".to_string(),
        });
    }

    // SAFETY: `prov_cert` is a valid `CRYPT_PROVIDER_CERT` owned by `state_data`.
    let cert_ctx = unsafe { (*prov_cert).pCert };
    if cert_ctx.is_null() {
        return Err(LibraryLoadError::SignatureInvalid {
            reason: "Authenticode leaf certificate context is missing".to_string(),
        });
    }

    // SAFETY: `cert_ctx` is a valid `CERT_CONTEXT` while `state_data` is open.
    let org = unsafe { cert_subject_attr(cert_ctx, szOID_ORGANIZATION_NAME) };
    // SAFETY: `cert_ctx` is a valid `CERT_CONTEXT` while `state_data` is open.
    let cn = unsafe { cert_subject_attr(cert_ctx, szOID_COMMON_NAME) };

    if signer_matches_vendor(org.as_deref(), cn.as_deref(), expected_signers) {
        Ok(())
    } else {
        let signer_label = org.or(cn).unwrap_or_else(|| "<unknown signer>".to_string());
        Err(LibraryLoadError::ForeignSigner {
            signer: signer_label,
        })
    }
}

/// Extract a single subject RDN attribute (such as Organization `O` or Common
/// Name `CN`) from `cert_ctx` using `CertGetNameStringW`.
unsafe fn cert_subject_attr(cert_ctx: *const CERT_CONTEXT, oid: *const u8) -> Option<String> {
    // SAFETY: Caller guarantees `cert_ctx` is a valid `CERT_CONTEXT` and `oid`
    // is a NUL-terminated ASCII OID string.
    let needed = unsafe {
        CertGetNameStringW(
            cert_ctx,
            CERT_NAME_ATTR_TYPE,
            0,
            oid.cast::<c_void>(),
            std::ptr::null_mut(),
            0,
        )
    };
    if needed <= 1 {
        return None;
    }

    let mut buf = vec![0u16; needed as usize];
    // SAFETY: `buf` has length `needed` UTF-16 code units.
    let copied = unsafe {
        CertGetNameStringW(
            cert_ctx,
            CERT_NAME_ATTR_TYPE,
            0,
            oid.cast::<c_void>(),
            buf.as_mut_ptr(),
            needed,
        )
    };
    if copied <= 1 {
        return None;
    }

    let end = (copied as usize).saturating_sub(1).min(buf.len());
    let text = String::from_utf16_lossy(&buf[..end]).trim().to_string();
    (!text.is_empty()).then_some(text)
}

fn describe_wintrust_status(status: i32) -> String {
    match status {
        TRUST_E_NOSIGNATURE => "file is not Authenticode-signed".to_string(),
        TRUST_E_SUBJECT_FORM_UNKNOWN => {
            "file is unsigned or not a recognized Authenticode PE binary".to_string()
        }
        TRUST_E_EXPLICIT_DISTRUST => "Authenticode signature is explicitly distrusted".to_string(),
        TRUST_E_SUBJECT_NOT_TRUSTED => "Authenticode signature is not trusted".to_string(),
        TRUST_E_BAD_DIGEST => "file digest does not match its Authenticode signature".to_string(),
        CERT_E_EXPIRED => "Authenticode signing certificate has expired".to_string(),
        CERT_E_UNTRUSTEDROOT => {
            "Authenticode signing certificate chains to an untrusted root".to_string()
        }
        CERT_E_REVOKED => "Authenticode signing certificate has been revoked".to_string(),
        other => format!(
            "WinVerifyTrust rejected file (status 0x{:08x})",
            other as u32
        ),
    }
}

fn encode_wide_nul(path: &Path) -> Vec<u16> {
    path.as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect()
}

fn ascii_upper_u16(c: u16) -> u16 {
    if (b'a' as u16..=b'z' as u16).contains(&c) {
        c - 32
    } else {
        c
    }
}

fn is_ascii_letter_u16(c: u16) -> bool {
    (b'A' as u16..=b'Z' as u16).contains(&c) || (b'a' as u16..=b'z' as u16).contains(&c)
}

/// Convert a `std::fs::canonicalize` verbatim path (`\\?\C:\...` or
/// `\\?\UNC\server\share\...`) back to a standard Win32 path when it fits
/// within `MAX_PATH`, avoiding `LoadLibraryExW(..., LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR)`
/// and `WinVerifyTrust` quirks with the `\\?\` prefix.
pub(super) fn strip_verbatim_prefix(path: &Path) -> PathBuf {
    const MAX_STANDARD_PATH: usize = 260;
    const VERBATIM_PREFIX: &[u16] = &[b'\\' as u16, b'\\' as u16, b'?' as u16, b'\\' as u16];
    const VERBATIM_UNC: &[u16] = &[
        b'\\' as u16,
        b'\\' as u16,
        b'?' as u16,
        b'\\' as u16,
        b'U' as u16,
        b'N' as u16,
        b'C' as u16,
        b'\\' as u16,
    ];

    let wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    if wide.len() > VERBATIM_UNC.len()
        && wide[..VERBATIM_UNC.len()]
            .iter()
            .zip(VERBATIM_UNC.iter())
            .all(|(&a, &b)| ascii_upper_u16(a) == b)
    {
        let mut unc = Vec::with_capacity(2 + (wide.len() - VERBATIM_UNC.len()));
        unc.push(b'\\' as u16);
        unc.push(b'\\' as u16);
        unc.extend_from_slice(&wide[VERBATIM_UNC.len()..]);
        if unc.len() < MAX_STANDARD_PATH {
            return PathBuf::from(OsString::from_wide(&unc));
        }
    } else if wide.len() >= 6
        && wide.starts_with(VERBATIM_PREFIX)
        && is_ascii_letter_u16(wide[4])
        && wide[5] == b':' as u16
        && (wide.len() - VERBATIM_PREFIX.len()) < MAX_STANDARD_PATH
    {
        return PathBuf::from(OsString::from_wide(&wide[VERBATIM_PREFIX.len()..]));
    }

    path.to_path_buf()
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use windows_sys::Win32::System::LibraryLoader::{
        LOAD_LIBRARY_SEARCH_APPLICATION_DIR, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32,
        LOAD_LIBRARY_SEARCH_USER_DIRS,
    };

    use crate::library::{LibraryLoadError, SignedLibraryLoader};

    use super::{VERIFIED_LOAD_FLAGS, WindowsSignedLibraryLoader, strip_verbatim_prefix};

    #[test]
    fn verified_load_flags_restrict_dependencies_to_dll_dir_and_system32() {
        assert_eq!(
            VERIFIED_LOAD_FLAGS,
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32
        );
        assert_eq!(VERIFIED_LOAD_FLAGS & LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, 0);
        assert_eq!(VERIFIED_LOAD_FLAGS & LOAD_LIBRARY_SEARCH_APPLICATION_DIR, 0);
        assert_eq!(VERIFIED_LOAD_FLAGS & LOAD_LIBRARY_SEARCH_USER_DIRS, 0);
    }

    #[test]
    fn strip_verbatim_prefix_normalizes_drive_and_unc_paths() {
        assert_eq!(
            strip_verbatim_prefix(Path::new(
                r"\\?\D:\app\fidelityfx\amd_fidelityfx_loader_vk.dll"
            )),
            Path::new(r"D:\app\fidelityfx\amd_fidelityfx_loader_vk.dll")
        );
        assert_eq!(
            strip_verbatim_prefix(Path::new(
                r"\\?\UNC\server\share\fidelityfx\amd_fidelityfx_loader_vk.dll"
            )),
            Path::new(r"\\server\share\fidelityfx\amd_fidelityfx_loader_vk.dll")
        );
        assert_eq!(
            strip_verbatim_prefix(Path::new(r"D:\app\fidelityfx\amd_fidelityfx_loader_vk.dll")),
            Path::new(r"D:\app\fidelityfx\amd_fidelityfx_loader_vk.dll")
        );
    }

    #[test]
    fn windows_loader_refuses_unsigned_file_in_allowed_dir() {
        let root =
            std::env::temp_dir().join(format!("nyxia-os-win-unsigned-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let ffx_dir = root.join("fidelityfx");
        std::fs::create_dir_all(&ffx_dir).expect("create temp fidelityfx dir");

        let unsigned_stub = ffx_dir.join("amd_fidelityfx_loader_vk.dll");
        std::fs::write(&unsigned_stub, b"not a signed PE binary").expect("write unsigned stub");

        let loader = WindowsSignedLibraryLoader::new();
        let err = loader
            .load_verified_in_dir(
                &ffx_dir,
                &unsigned_stub,
                &[
                    "Advanced Micro Devices, Inc.",
                    "Advanced Micro Devices Inc.",
                ],
            )
            .expect_err("unsigned file must be refused by WinVerifyTrust");

        assert!(
            matches!(err, LibraryLoadError::SignatureInvalid { ref reason } if !reason.is_empty()),
            "expected SignatureInvalid with clear message, got: {err:?}"
        );

        let _ = std::fs::remove_dir_all(&root);
    }
}
