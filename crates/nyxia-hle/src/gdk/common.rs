use std::collections::HashSet;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{LazyLock, Mutex, RwLock};

use super::async_ops::XAsyncBlock;
use crate::dstorage::IID_IUNKNOWN;

/// `S_OK` (`0`).
pub const S_OK: i32 = 0;
/// `E_PENDING` (`0x8000000A`).
pub const E_PENDING: i32 = 0x8000_000Au32 as i32;
/// `E_NOINTERFACE` (`0x80004002`).
pub const E_NOINTERFACE: i32 = 0x8000_4002u32 as i32;
/// `E_POINTER` (`0x80004003`).
pub const E_POINTER: i32 = 0x8000_4003u32 as i32;
/// `E_ABORT` (`0x80004004`).
pub const E_ABORT: i32 = 0x8000_4004u32 as i32;
/// `E_FAIL` (`0x80004005`).
pub const E_FAIL: i32 = 0x8000_4005u32 as i32;
/// `E_HANDLE` (`0x80070006`).
pub const E_HANDLE: i32 = 0x8007_0006u32 as i32;
/// `E_INVALIDARG` (`0x80070057`).
pub const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
/// `HRESULT_FROM_WIN32(ERROR_INSUFFICIENT_BUFFER)` (`0x8007007A`).
pub const E_INSUFFICIENT_BUFFER: i32 = 0x8007_007Au32 as i32;

/// `XSystemDeviceType::XboxScarlettLockhart` (Xbox Series S, `6`).
pub const XSYSTEM_DEVICE_TYPE_XBOX_SERIES_S: u32 = 6;
/// `XSystemDeviceType::XboxScarlettAnaconda` (Xbox Series X, `7`).
pub const XSYSTEM_DEVICE_TYPE_XBOX_SERIES_X: u32 = 7;
/// `XUserState::SignedIn` (`0`).
pub const XUSER_STATE_SIGNED_IN: u32 = 0;
/// Synthetic offline Xbox Title ID (`"NYX1"`).
pub const SYNTHETIC_XBOX_TITLE_ID: u32 = 0x4E59_5831;
/// Synthetic offline XUID.
pub const SYNTHETIC_XUID: u64 = 0x0009_0000_0000_0001;

/// Default offline Xbox/GDK local user gamertag (`"Nyxia User"`).
pub const DEFAULT_USER_GAMERTAG: &str = "Nyxia User";
/// Default offline Xbox/GDK local user XUID (`0x0009_0000_0000_0001`).
pub const DEFAULT_USER_XUID: u64 = SYNTHETIC_XUID;
/// Default offline Xbox/GDK local user ID (`1`).
pub const DEFAULT_USER_LOCAL_ID: u64 = 1;
/// Maximum UTF-8 byte length permitted for a sanitized local user gamertag (excluding NUL).
pub const MAX_USER_GAMERTAG_BYTES: usize = 32;

/// `XUserAgeGroup::Adult` (`3`).
pub const XUSER_AGE_GROUP_ADULT: u32 = 3;
/// `XUserGamertagComponent::Classic` (`0`).
pub const XUSER_GAMERTAG_COMPONENT_CLASSIC: u32 = 0;
/// `XUserGamertagComponent::Modern` (`1`).
pub const XUSER_GAMERTAG_COMPONENT_MODERN: u32 = 1;
/// `XUserGamertagComponent::ModernSuffix` (`2`).
pub const XUSER_GAMERTAG_COMPONENT_MODERN_SUFFIX: u32 = 2;
/// `XUserGamertagComponent::UniqueModern` (`3`).
pub const XUSER_GAMERTAG_COMPONENT_UNIQUE_MODERN: u32 = 3;
/// `E_GAMEUSER_USER_NOT_FOUND` (`0x89245104`).
pub const E_GAMEUSER_USER_NOT_FOUND: i32 = 0x8924_5104u32 as i32;
/// `E_GAMEUSER_FAILED_TO_GET_TOKEN` (`0x89245111`).
pub const E_GAMEUSER_FAILED_TO_GET_TOKEN: i32 = 0x8924_5111u32 as i32;

/// `E_GS_INVALID_CONTAINER_NAME` (`0x80830001`).
pub const E_GS_INVALID_CONTAINER_NAME: i32 = 0x8083_0001u32 as i32;
/// `E_GS_UPDATE_TOO_BIG` (`0x80830005`).
pub const E_GS_UPDATE_TOO_BIG: i32 = 0x8083_0005u32 as i32;
/// `E_GS_QUOTA_EXCEEDED` (`0x80830006`).
pub const E_GS_QUOTA_EXCEEDED: i32 = 0x8083_0006u32 as i32;
/// `E_GS_PROVIDED_BUFFER_TOO_SMALL` (`0x80830007`).
pub const E_GS_PROVIDED_BUFFER_TOO_SMALL: i32 = 0x8083_0007u32 as i32;
/// `E_GS_BLOB_NOT_FOUND` (`0x80830008`).
pub const E_GS_BLOB_NOT_FOUND: i32 = 0x8083_0008u32 as i32;

/// Configurable local offline Xbox/GDK user profile served by `XUser` APIs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalUserProfile {
    /// Display gamertag returned for Classic/Modern/UniqueModern components.
    pub gamertag: String,
    /// Synthetic offline XUID (`0` normalizes to [`DEFAULT_USER_XUID`]).
    pub xuid: u64,
    /// Synthetic local user identifier (`0` normalizes to [`DEFAULT_USER_LOCAL_ID`]).
    pub local_id: u64,
}

impl Default for LocalUserProfile {
    fn default() -> Self {
        Self {
            gamertag: DEFAULT_USER_GAMERTAG.to_string(),
            xuid: DEFAULT_USER_XUID,
            local_id: DEFAULT_USER_LOCAL_ID,
        }
    }
}

/// Sanitize a user-configured gamertag: trim surrounding whitespace, fall back to
/// [`DEFAULT_USER_GAMERTAG`] if blank, and clamp to [`MAX_USER_GAMERTAG_BYTES`]
/// UTF-8 bytes without splitting a code point.
#[must_use]
pub fn sanitize_user_gamertag(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return DEFAULT_USER_GAMERTAG.to_string();
    }
    if trimmed.len() <= MAX_USER_GAMERTAG_BYTES {
        return trimmed.to_string();
    }
    let mut end = MAX_USER_GAMERTAG_BYTES;
    while end > 0 && !trimmed.is_char_boundary(end) {
        end -= 1;
    }
    let clamped = trimmed[..end].trim_end();
    if clamped.is_empty() {
        DEFAULT_USER_GAMERTAG.to_string()
    } else {
        clamped.to_string()
    }
}

impl LocalUserProfile {
    /// Return a sanitized copy of this profile.
    #[must_use]
    pub fn sanitized(&self) -> Self {
        Self {
            gamertag: sanitize_user_gamertag(&self.gamertag),
            xuid: if self.xuid == 0 {
                DEFAULT_USER_XUID
            } else {
                self.xuid
            },
            local_id: if self.local_id == 0 {
                DEFAULT_USER_LOCAL_ID
            } else {
                self.local_id
            },
        }
    }
}

static LOCAL_USER_PROFILE: LazyLock<RwLock<LocalUserProfile>> =
    LazyLock::new(|| RwLock::new(LocalUserProfile::default()));

/// Return a snapshot of the active offline [`LocalUserProfile`].
#[must_use]
pub fn local_user_profile() -> LocalUserProfile {
    LOCAL_USER_PROFILE
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// Replace the active offline [`LocalUserProfile`] after sanitizing `gamertag`
/// and replacing zero `xuid`/`local_id` values with defaults.
///
/// Returns the sanitized profile that was installed.
pub fn set_local_user_profile(profile: LocalUserProfile) -> LocalUserProfile {
    let sanitized = profile.sanitized();
    let mut guard = LOCAL_USER_PROFILE
        .write()
        .unwrap_or_else(|e| e.into_inner());
    *guard = sanitized.clone();
    sanitized
}

pub(super) const SYNTHETIC_CONSOLE_ID: &[u8] = b"00000000.00000000.00000000.00000000.00\0";
pub(super) const SYNTHETIC_SANDBOX_ID: &[u8] = b"RETAIL\0";
pub(super) const SYNTHETIC_APP_DEVICE_ID: &[u8] = b"NYXIA-DEVICE-0001\0";
pub(super) const ASYNC_MAGIC: u64 = 0x4E59_5841_5359_4E43; // "NYXASYNC"
pub(super) const INFINITE_TIMEOUT: u32 = 0xFFFF_FFFF;

/// Maximum length of an `XPackage` identifier buffer including the trailing NUL (`33`).
pub const XPACKAGE_IDENTIFIER_MAX_LENGTH: usize = 33;
/// Synthetic offline package identifier (32 ASCII bytes + NUL = 33 bytes).
pub const SYNTHETIC_PACKAGE_IDENTIFIER: &[u8] = b"NYXIA000-0000-0000-0000-00000001\0";
/// Virtual mount path returned for mounted `XPackage` handles (`"G:\\\0"`, 4 bytes).
pub const XPACKAGE_MOUNT_PATH: &[u8] = b"G:\\\0";

/// `XPackageChunkAvailability` matching the public Microsoft GDK enum (`uint32_t`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XPackageChunkAvailability {
    /// Chunk is installed and ready to read (`0`).
    Ready = 0,
    /// Chunk is queued for installation (`1`).
    Pending = 1,
    /// Chunk is not installed by default but can be downloaded on demand (`2`).
    Installable = 2,
    /// Chunk cannot be downloaded or accessed (`3`).
    Unavailable = 3,
}

/// `XPackageKind` matching the public Microsoft GDK enum (`uint32_t`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XPackageKind {
    /// Main game application package (`0`).
    Game = 0,
    /// Downloadable content package (`1`).
    Content = 1,
    /// Publisher-hosted content package (`2`).
    PublisherContent = 2,
}

/// `XPackageEnumerationScope` matching the public Microsoft GDK enum (`uint32_t`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XPackageEnumerationScope {
    /// Only packages associated directly with the calling process (`0`).
    ThisOnly = 0,
    /// Calling package and related packages (`1`).
    ThisAndRelated = 1,
    /// All packages from the same publisher (`2`).
    ThisPublisher = 2,
}

/// Clean-room `XPackageInstallationProgress` matching the public Win64 GDK ABI layout (32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XPackageInstallationProgress {
    /// Total number of bytes required for the monitored package/chunk set.
    pub total_bytes: u64,
    /// Number of bytes installed so far.
    pub installed_bytes: u64,
    /// Number of bytes required before the content becomes launchable.
    pub launch_bytes: u64,
    /// Whether the launch threshold has been reached.
    pub launchable: bool,
    /// Whether installation is complete.
    pub completed: bool,
}

/// Payload union for [`XPackageChunkSelector`] (8 bytes on x64).
#[repr(C)]
#[derive(Clone, Copy)]
pub union XPackageChunkSelectorValue {
    /// Language string pointer (when selector type is `Language`).
    pub language: *const u8,
    /// Tag string pointer (when selector type is `Tag`).
    pub tag: *const u8,
    /// Feature string pointer (when selector type is `Feature`).
    pub feature: *const u8,
    /// Numeric chunk identifier (when selector type is `Chunk`).
    pub chunk_id: u32,
}

/// Clean-room `XPackageChunkSelector` matching the public Win64 GDK ABI layout (16 bytes on x64).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XPackageChunkSelector {
    /// Selector discriminant (`XPackageChunkSelectorType`).
    pub ty: u32,
    /// Selector value union (pointer or `chunk_id`).
    pub value: XPackageChunkSelectorValue,
}

/// Clean-room `XPackageDetails` matching the base Win64 GDK ABI layout (56 bytes on x64).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct XPackageDetails {
    /// NUL-terminated package identifier.
    pub package_identifier: *const u8,
    /// Package version.
    pub version: XVersion,
    /// Package kind (`XPackageKind`).
    pub kind: u32,
    /// NUL-terminated display name.
    pub display_name: *const u8,
    /// NUL-terminated description.
    pub description: *const u8,
    /// NUL-terminated publisher name.
    pub publisher: *const u8,
    /// NUL-terminated store ID.
    pub store_id: *const u8,
}

/// Clean-room `XGameRuntimeOptions` matching the public Win64 GDK ABI layout.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct XGameRuntimeOptions {
    /// Game config source (`XGameRuntimeGameConfigSource`).
    pub game_config_source: u32,
    /// Optional pointer to game config path or inline XML.
    pub game_config: *const c_void,
}

/// Clean-room `XVersion` matching the public Win64 GDK ABI layout.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct XVersion {
    /// Major version.
    pub major: u16,
    /// Minor version.
    pub minor: u16,
    /// Build number.
    pub build: u16,
    /// Revision number.
    pub revision: u16,
}

/// Clean-room `XSystemAnalyticsInfo` matching the public Win64 GDK ABI layout.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct XSystemAnalyticsInfo {
    /// Guest OS version.
    pub os_version: XVersion,
    /// Hosting OS version.
    pub hosting_os_version: XVersion,
    /// Device family (e.g., `"Xbox"`).
    pub family: [u8; 64],
    /// Device form (e.g., `"Xbox Series X"`).
    pub form: [u8; 64],
}

/// Clean-room 16-byte GUID matching Win32 `GUID` layout.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdkGuid {
    /// First 32-bit group.
    pub data1: u32,
    /// Second 16-bit group.
    pub data2: u16,
    /// Third 16-bit group.
    pub data3: u16,
    /// Remaining 8 bytes.
    pub data4: [u8; 8],
}

/// `XErrorCallback` signature (`extern "win64"`).
pub type XErrorCallback = nyxia_guest_fn_ptr!(
    unsafe extern "win64" fn(hr: i32, msg: *const u8, context: *mut c_void) -> bool
);

/// Opaque handle to an `XTaskQueue`.
pub type XTaskQueueHandle = *mut c_void;
/// Opaque handle to an `XTaskQueue` port.
pub type XTaskQueuePortHandle = *mut c_void;
/// Opaque handle to an `XUser`.
pub type XUserHandle = *mut c_void;

/// `XTaskQueueCallback` signature (`extern "win64"`).
pub type XTaskQueueCallback =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(context: *mut c_void, canceled: bool));

/// `XAsyncCompletionRoutine` signature (`extern "win64"`).
pub type XAsyncCompletionRoutine =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(async_block: *mut XAsyncBlock));

pub(super) unsafe fn write_utf8_z_field(
    src: &[u8],
    dst_size: usize,
    dst: *mut u8,
    used: *mut usize,
) -> i32 {
    if !used.is_null() {
        // SAFETY: caller/guest provided writable `used` pointer.
        unsafe {
            *used = src.len();
        }
    }
    if dst.is_null() || dst_size < src.len() {
        return E_INSUFFICIENT_BUFFER;
    }
    // SAFETY: `dst` is non-null and has capacity for at least `src.len()` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
    }
    S_OK
}

pub(super) fn format_mixed_endian_guid(bytes: &[u8; 16]) -> String {
    let d1 = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let d2 = u16::from_le_bytes([bytes[4], bytes[5]]);
    let d3 = u16::from_le_bytes([bytes[6], bytes[7]]);
    format!(
        "{{{d1:08X}-{d2:04X}-{d3:04X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}}}",
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15]
    )
}

/// Mixed-endian Win32 GUID for the `XSystem` `QueryApiImpl` provider
/// (`{E349BD1A-FC20-4E40-B99C-4178CC6B409F}`).
pub const PROVIDER_XSYSTEM: [u8; 16] = [
    0x1A, 0xBD, 0x49, 0xE3, 0x20, 0xFC, 0x40, 0x4E, 0xB9, 0x9C, 0x41, 0x78, 0xCC, 0x6B, 0x40, 0x9F,
];
/// Mixed-endian Win32 GUID for the `XSystem` `QueryApiImpl` interface
/// (`{1861CF2E-E18B-4834-A9F5-B4A4E6EFB4CF}`).
pub const IID_XSYSTEM_PROVIDER: [u8; 16] = [
    0x2E, 0xCF, 0x61, 0x18, 0x8B, 0xE1, 0x34, 0x48, 0xA9, 0xF5, 0xB4, 0xA4, 0xE6, 0xEF, 0xB4, 0xCF,
];
/// Mixed-endian Win32 GUID for the `XGame` `QueryApiImpl` provider
/// (`{973A344E-24BF-4D0F-8457-56C534892B29}`).
pub const PROVIDER_XGAME: [u8; 16] = [
    0x4E, 0x34, 0x3A, 0x97, 0xBF, 0x24, 0x0F, 0x4D, 0x84, 0x57, 0x56, 0xC5, 0x34, 0x89, 0x2B, 0x29,
];
/// Mixed-endian Win32 GUID for the `XGame` `QueryApiImpl` interface
/// (`{2549F142-6419-4A06-97B5-931AAB7C2F34}`).
pub const IID_XGAME_PROVIDER: [u8; 16] = [
    0x42, 0xF1, 0x49, 0x25, 0x19, 0x64, 0x06, 0x4A, 0x97, 0xB5, 0x93, 0x1A, 0xAB, 0x7C, 0x2F, 0x34,
];
/// Mixed-endian Win32 GUID for the `XNetworking` `QueryApiImpl` provider
/// (`{37E56907-2F10-41E8-B72F-36EDB185331A}`).
pub const PROVIDER_XNETWORKING: [u8; 16] = [
    0x07, 0x69, 0xE5, 0x37, 0x10, 0x2F, 0xE8, 0x41, 0xB7, 0x2F, 0x36, 0xED, 0xB1, 0x85, 0x33, 0x1A,
];
/// Mixed-endian Win32 GUID for the `XNetworking` `QueryApiImpl` interface
/// (`{BF2346B2-39AF-4658-B5EA-44713C7E83B3}`).
pub const IID_XNETWORKING_PROVIDER: [u8; 16] = [
    0xB2, 0x46, 0x23, 0xBF, 0xAF, 0x39, 0x58, 0x46, 0xB5, 0xEA, 0x44, 0x71, 0x3C, 0x7E, 0x83, 0xB3,
];
/// Mixed-endian Win32 GUID for the `XUser` `QueryApiImpl` provider
/// (`{01ACD177-91F9-4763-A38E-CCBB55CE32E0}`).
pub const PROVIDER_XUSER: [u8; 16] = [
    0x77, 0xD1, 0xAC, 0x01, 0xF9, 0x91, 0x63, 0x47, 0xA3, 0x8E, 0xCC, 0xBB, 0x55, 0xCE, 0x32, 0xE0,
];
/// Mixed-endian Win32 GUID for the `XUser` `QueryApiImpl` interface
/// (`{EB9BF948-18DC-4D82-BBCC-40E0A809C4C0}`).
pub const IID_XUSER_PROVIDER: [u8; 16] = [
    0x48, 0xF9, 0x9B, 0xEB, 0xDC, 0x18, 0x82, 0x4D, 0xBB, 0xCC, 0x40, 0xE0, 0xA8, 0x09, 0xC4, 0xC0,
];
/// Mixed-endian Win32 GUID for the `XUser` gamertag COM interface
/// (`{CEF4FAC0-7676-4A94-A119-4C43F9EB5B74}`).
pub const IID_XUSER_GAMERTAG: [u8; 16] = [
    0xC0, 0xFA, 0xF4, 0xCE, 0x76, 0x76, 0x94, 0x4A, 0xA1, 0x19, 0x4C, 0x43, 0xF9, 0xEB, 0x5B, 0x74,
];
/// Mixed-endian Win32 GUID for the `XUser` device association `QueryApiImpl` provider
/// (`{7D824997-10DC-45AB-86B7-2737767C0BF1}`).
pub const PROVIDER_XUSER_DEVICE: [u8; 16] = [
    0x97, 0x49, 0x82, 0x7D, 0xDC, 0x10, 0xAB, 0x45, 0x86, 0xB7, 0x27, 0x37, 0x76, 0x7C, 0x0B, 0xF1,
];
/// Mixed-endian Win32 GUID for the `XUser` device association COM interface
/// (`{0CC6A956-E7E1-4FDF-9341-9D5DA649EBC8}`).
pub const IID_XUSER_DEVICE: [u8; 16] = [
    0x56, 0xA9, 0xC6, 0x0C, 0xE1, 0xE7, 0xDF, 0x4F, 0x93, 0x41, 0x9D, 0x5D, 0xA6, 0x49, 0xEB, 0xC8,
];
/// Mixed-endian Win32 GUID for the `XAsync` / `XTaskQueue` `QueryApiImpl` provider
/// (`{073B7DCB-1FCF-4030-94BE-E3C9EB623428}`).
pub const PROVIDER_XASYNC: [u8; 16] = [
    0xCB, 0x7D, 0x3B, 0x07, 0xCF, 0x1F, 0x30, 0x40, 0x94, 0xBE, 0xE3, 0xC9, 0xEB, 0x62, 0x34, 0x28,
];
/// Mixed-endian Win32 GUID for the `XPersistentLocalStorage` `QueryApiImpl` provider
/// (`{F4FAF4D4-2D04-4FCE-B3E0-474A713A3E84}`).
pub const PROVIDER_XPERSISTENT_LOCAL_STORAGE: [u8; 16] = [
    0xD4, 0xF4, 0xFA, 0xF4, 0x04, 0x2D, 0xCE, 0x4F, 0xB3, 0xE0, 0x47, 0x4A, 0x71, 0x3A, 0x3E, 0x84,
];
/// Mixed-endian Win32 GUID for the `XPersistentLocalStorage` COM interface
/// (`{41A4E10C-5A7E-41D9-8C37-37BDE62A07D6}`).
pub const IID_XPERSISTENT_LOCAL_STORAGE_PROVIDER: [u8; 16] = [
    0x0C, 0xE1, 0xA4, 0x41, 0x7E, 0x5A, 0xD9, 0x41, 0x8C, 0x37, 0x37, 0xBD, 0xE6, 0x2A, 0x07, 0xD6,
];
/// Mixed-endian Win32 GUID for the `XGameSave` `QueryApiImpl` provider
/// (`{704C3F58-E629-4CC2-B197-30511B996FE2}`).
pub const PROVIDER_XGAMESAVE: [u8; 16] = [
    0x58, 0x3F, 0x4C, 0x70, 0x29, 0xE6, 0xC2, 0x4C, 0xB1, 0x97, 0x30, 0x51, 0x1B, 0x99, 0x6F, 0xE2,
];
/// Mixed-endian Win32 GUID for the `XGameSave` COM interface
/// (`{1BFFF3AF-F14A-40A3-8E35-9ADA906593F9}`).
pub const IID_XGAMESAVE_PROVIDER: [u8; 16] = [
    0xAF, 0xF3, 0xFF, 0x1B, 0x4A, 0xF1, 0xA3, 0x40, 0x8E, 0x35, 0x9A, 0xDA, 0x90, 0x65, 0x93, 0xF9,
];
/// Mixed-endian Win32 GUID for the `XPackage` `QueryApiImpl` provider
/// (`{AF406016-E850-4AA8-A88D-2F3DCB9DAC7E}`).
pub const PROVIDER_XPACKAGE: [u8; 16] = [
    0x16, 0x60, 0x40, 0xAF, 0x50, 0xE8, 0xA8, 0x4A, 0xA8, 0x8D, 0x2F, 0x3D, 0xCB, 0x9D, 0xAC, 0x7E,
];
/// Mixed-endian Win32 GUID for the `XPackage` COM interface
/// (`{0B9D556E-AB70-43F4-BAA0-9999AC4CB040}`).
pub const IID_XPACKAGE_PROVIDER: [u8; 16] = [
    0x6E, 0x55, 0x9D, 0x0B, 0x70, 0xAB, 0xF4, 0x43, 0xBA, 0xA0, 0x99, 0x99, 0xAC, 0x4C, 0xB0, 0x40,
];
/// Mixed-endian Win32 GUID for the `XDisplay` `QueryApiImpl` provider
/// (`{03F0FE74-FDD9-4E5C-B630-F9339C47ACC5}`).
pub const PROVIDER_XDISPLAY: [u8; 16] = [
    0x74, 0xFE, 0xF0, 0x03, 0xD9, 0xFD, 0x5C, 0x4E, 0xB6, 0x30, 0xF9, 0x33, 0x9C, 0x47, 0xAC, 0xC5,
];
/// Mixed-endian Win32 GUID for the `XDisplay` COM interface
/// (`{35F07670-706E-4BFB-9476-090798C5EBF3}`).
pub const IID_XDISPLAY_PROVIDER: [u8; 16] = [
    0x70, 0x76, 0xF0, 0x35, 0x6E, 0x70, 0xFB, 0x4B, 0x94, 0x76, 0x09, 0x07, 0x98, 0xC5, 0xEB, 0xF3,
];
/// Mixed-endian Win32 GUID for the `XSpeechSynthesizer` `QueryApiImpl` provider
/// (`{3E241977-6237-41E9-8559-102C2D9983F1}`).
pub const PROVIDER_XSPEECH: [u8; 16] = [
    0x77, 0x19, 0x24, 0x3E, 0x37, 0x62, 0xE9, 0x41, 0x85, 0x59, 0x10, 0x2C, 0x2D, 0x99, 0x83, 0xF1,
];
/// Mixed-endian Win32 GUID for the `XSpeechSynthesizer` COM interface
/// (`{D722B373-8C4D-4692-9E51-D6AD9B37AA7D}`).
pub const IID_XSPEECH_PROVIDER: [u8; 16] = [
    0x73, 0xB3, 0x22, 0xD7, 0x4D, 0x8C, 0x92, 0x46, 0x9E, 0x51, 0xD6, 0xAD, 0x9B, 0x37, 0xAA, 0x7D,
];
/// Mixed-endian Win32 GUID for the `XStore` `QueryApiImpl` provider
/// (`{0DD112AC-7C24-448C-B92B-3960FB5BD30C}`).
pub const PROVIDER_XSTORE: [u8; 16] = [
    0xAC, 0x12, 0xD1, 0x0D, 0x24, 0x7C, 0x8C, 0x44, 0xB9, 0x2B, 0x39, 0x60, 0xFB, 0x5B, 0xD3, 0x0C,
];
/// Mixed-endian Win32 GUID for the `XStore` COM interface
/// (`{B09D803C-2414-4A05-82C6-66DFDC9E9A44}`).
pub const IID_XSTORE_PROVIDER: [u8; 16] = [
    0x3C, 0x80, 0x9D, 0xB0, 0x14, 0x24, 0x05, 0x4A, 0x82, 0xC6, 0x66, 0xDF, 0xDC, 0x9E, 0x9A, 0x44,
];
/// Mixed-endian Win32 GUID for the extended `XStore` durables COM interface
/// (`{2D42FEA5-E71D-4B76-97CD-C50AFBB3AE5D}`).
pub const IID_XSTORE_DURABLES: [u8; 16] = [
    0xA5, 0xFE, 0x42, 0x2D, 0x1D, 0xE7, 0x76, 0x4B, 0x97, 0xCD, 0xC5, 0x0A, 0xFB, 0xB3, 0xAE, 0x5D,
];

/// Clean-room `XAsyncProviderData` matching the public Win64 GDK ABI layout (32 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct XAsyncProviderData {
    /// Owning async block.
    pub async_block: *mut XAsyncBlock,
    /// Size of `buffer` in bytes.
    pub buffer_size: usize,
    /// Optional result buffer pointer.
    pub buffer: *mut c_void,
    /// Provider-supplied context pointer.
    pub context: *mut c_void,
}

/// `XAsyncProvider` callback signature (`extern "win64"`).
pub type XAsyncProviderCallback =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(op: u32, data: *const XAsyncProviderData) -> i32);

/// `XAsyncWork` callback signature (`extern "win64"`).
pub type XAsyncWorkCallback =
    nyxia_guest_fn_ptr!(unsafe extern "win64" fn(async_block: *mut XAsyncBlock) -> i32);

pub(super) const XASYNC_OP_BEGIN: u32 = 0;
pub(super) const XASYNC_OP_DO_WORK: u32 = 1;
pub(super) const XASYNC_OP_GET_RESULT: u32 = 2;

/// Default Xbox Live preferred local UDP multiplayer port (`3074`).
pub const XNETWORKING_DEFAULT_UDP_MULTIPLAYER_PORT: u16 = 3074;
/// `XNetworkingConnectivityLevelHint::None` (`1`).
pub const XNETWORKING_CONNECTIVITY_LEVEL_NONE: u32 = 1;
/// `XNetworkingConnectivityCostHint::Unknown` (`0`).
pub const XNETWORKING_CONNECTIVITY_COST_UNKNOWN: u32 = 0;

/// Clean-room `XNetworkingConnectivityHint` matching the public Win64 GDK ABI layout (16 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XNetworkingConnectivityHint {
    /// Connectivity level (`XNetworkingConnectivityLevelHint`: `0 = Unknown`, `1 = None`,
    /// `2 = LocalAccess`, `3 = InternetAccess`, `4 = ConstrainedInternetAccess`).
    pub connectivity_level: u32,
    /// Connectivity cost (`XNetworkingConnectivityCostHint`: `0 = Unknown`, `1 = Unrestricted`,
    /// `2 = Fixed`, `3 = Variable`).
    pub connectivity_cost: u32,
    /// IANA interface type identifier (`0` when offline/unknown).
    pub iana_interface_type: u32,
    /// Non-zero once the networking stack has initialized (`bool`).
    pub network_initialized: u8,
    /// Non-zero when approaching a metered data limit (`bool`).
    pub approaching_data_limit: u8,
    /// Non-zero when over a metered data limit (`bool`).
    pub over_data_limit: u8,
    /// Non-zero when roaming (`bool`).
    pub roaming: u8,
}

pub(super) fn com_add_ref_count(refcount: &AtomicU32) -> u32 {
    let mut current = refcount.load(Ordering::Acquire);
    loop {
        if current == 0 {
            return 0;
        }
        let next = current.saturating_add(1);
        match refcount.compare_exchange_weak(current, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return next,
            Err(actual) => current = actual,
        }
    }
}

pub(super) unsafe fn com_release_obj<T>(this: *mut T, refcount_ptr: *const AtomicU32) -> u32 {
    // SAFETY: caller guarantees `this` is a live `Box<T>` and `refcount_ptr` points to its refcount field.
    let mut current = unsafe { (*refcount_ptr).load(Ordering::Acquire) };
    loop {
        if current == 0 {
            return 0;
        }
        // SAFETY: object remains live until this CAS transitions `1 -> 0`.
        match unsafe {
            (*refcount_ptr).compare_exchange_weak(
                current,
                current - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
        } {
            Ok(_) => {
                if current == 1 {
                    // SAFETY: `this` was allocated via `Box::into_raw(Box::new(T))`
                    // and this thread transitioned the refcount from 1 to 0.
                    unsafe {
                        drop(Box::from_raw(this));
                    }
                }
                return current - 1;
            }
            Err(actual) => current = actual,
        }
    }
}

pub(super) unsafe fn com_query_interface_single(
    this: *mut c_void,
    refcount: &AtomicU32,
    supported_iid: [u8; 16],
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    // SAFETY: `ppv` is non-null and writable.
    unsafe {
        *ppv = std::ptr::null_mut();
    }
    if riid.is_null() {
        return E_POINTER;
    }
    // SAFETY: `riid` is non-null and points to a 16-byte COM GUID.
    let iid = unsafe { *(riid as *const [u8; 16]) };
    if iid == IID_IUNKNOWN || iid == supported_iid {
        if com_add_ref_count(refcount) == 0 {
            return E_INVALIDARG;
        }
        // SAFETY: `ppv` is non-null and writable.
        unsafe {
            *ppv = this;
        }
        S_OK
    } else {
        E_NOINTERFACE
    }
}

pub(super) fn alloc_provider_token(next: &AtomicU64, set: &LazyLock<Mutex<HashSet<u64>>>) -> u64 {
    let mut guard = set.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let candidate = next.fetch_add(1, Ordering::Relaxed);
        if candidate != 0 && guard.insert(candidate) {
            break candidate;
        }
    }
}

pub(super) fn remove_provider_token(set: &LazyLock<Mutex<HashSet<u64>>>, token: u64) -> bool {
    if token == 0 {
        return false;
    }
    set.lock().unwrap_or_else(|e| e.into_inner()).remove(&token)
}

pub(super) unsafe fn com_query_interface_multi(
    this: *mut c_void,
    refcount: &AtomicU32,
    supported_iids: &[[u8; 16]],
    riid: *const u8,
    ppv: *mut *mut c_void,
) -> i32 {
    if ppv.is_null() {
        return E_POINTER;
    }
    // SAFETY: `ppv` is non-null and writable.
    unsafe {
        *ppv = std::ptr::null_mut();
    }
    if riid.is_null() {
        return E_POINTER;
    }
    // SAFETY: `riid` is non-null and points to a 16-byte COM GUID.
    let iid = unsafe { *(riid as *const [u8; 16]) };
    if iid == IID_IUNKNOWN || supported_iids.contains(&iid) {
        if com_add_ref_count(refcount) == 0 {
            return E_INVALIDARG;
        }
        // SAFETY: `ppv` is non-null and writable.
        unsafe {
            *ppv = this;
        }
        S_OK
    } else {
        E_NOINTERFACE
    }
}

pub(super) fn copy_fixed_cstr<const N: usize>(src: &[u8]) -> [u8; N] {
    let mut buf = [0u8; N];
    let n = src.len().min(N.saturating_sub(1));
    buf[..n].copy_from_slice(&src[..n]);
    buf
}
