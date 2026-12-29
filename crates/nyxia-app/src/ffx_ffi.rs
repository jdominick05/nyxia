#![allow(dead_code)]

//! Clean-room dynamic FFI loader for the **AMD FidelityFX SDK 2.4** Vulkan C ABI.
//!
//! Defines `#[repr(C)]` Rust bindings matching the public C ABI headers
//! (`ffxCreateContext`, `ffxDestroyContext`, `ffxConfigure`, `ffxQuery`,
//! `ffxDispatch`) and loads verified runtime libraries through
//! [`nyxia_os::SignedLibraryLoader`]:
//!
//! - **Library scope:** Probes only the fixed `fidelityfx/` directory next to
//!   the running executable by full path, never via the OS search path or the
//!   current working directory.
//! - **Windows verification:** `nyxia-os` validates path containment, checks
//!   the Authenticode signature via `WinVerifyTrust`, confirms the signing
//!   certificate belongs to AMD (`Advanced Micro Devices`), and loads via
//!   `LoadLibraryExW` with `LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR |
//!   LOAD_LIBRARY_SEARCH_SYSTEM32`.
//! - **Linux and macOS:** AMD FidelityFX SDK 2.4 does not distribute native
//!   Linux or macOS shared libraries; `nyxia-os` reports an unsupported
//!   platform so Nyxia uses its own built-in filter.
//! - **License distinction:** In the AMD FidelityFX SDK license file, the SDK
//!   headers and API sources are under the MIT License, whereas the prebuilt
//!   signed runtime DLLs fall under the default license of that file (free
//!   redistribution in binary form with required notices, no reverse
//!   engineering, decompilation, or disassembly). Nyxia neither bundles nor
//!   downloads these DLLs.
//! - **No dispatch yet:** Loading and version querying here do not wire
//!   `ffxDispatch` into live title sessions; upscaling still runs Nyxia's own
//!   built-in filter.

use std::ffi::{CStr, c_char, c_void};
use std::path::{Path, PathBuf};

use nyxia_os::{LibraryLoadError, LoadedLibrary, SignedLibraryLoader};

/// Opaque FidelityFX SDK 2.x context handle (`ffxContext`).
pub type FfxContext = *mut c_void;

/// FidelityFX SDK 2.x API return code (`ffxReturnCode_t`, `uint32_t`).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FfxApiReturnCode(pub u32);

impl FfxApiReturnCode {
    /// Operation succeeded (`FFX_API_RETURN_OK`).
    pub const OK: Self = Self(0);
    /// Generic failure (`FFX_API_RETURN_ERROR`).
    pub const ERROR: Self = Self(1);
    /// Unknown descriptor header type (`FFX_API_RETURN_ERROR_UNKNOWN_DESCTYPE`).
    pub const ERROR_UNKNOWN_DESCTYPE: Self = Self(2);
    /// Runtime error inside backend (`FFX_API_RETURN_ERROR_RUNTIME_ERROR`).
    pub const ERROR_RUNTIME_ERROR: Self = Self(3);
    /// No provider available for the requested descriptor (`FFX_API_RETURN_NO_PROVIDER`).
    pub const NO_PROVIDER: Self = Self(4);
    /// Out-of-memory error (`FFX_API_RETURN_ERROR_MEMORY`).
    pub const ERROR_MEMORY: Self = Self(5);
    /// Invalid parameter (`FFX_API_RETURN_ERROR_PARAMETER`).
    pub const ERROR_PARAMETER: Self = Self(6);
    /// Provider does not support the chained descriptor type (`FFX_API_RETURN_PROVIDER_NO_SUPPORT_NEW_DESCTYPE`).
    pub const PROVIDER_NO_SUPPORT_NEW_DESCTYPE: Self = Self(7);
}

/// Effect ID for FidelityFX Super Resolution / Upscaling (`FFX_API_EFFECT_ID_UPSCALE`).
pub const FFX_API_EFFECT_ID_UPSCALE: u64 = 0x0001_0000;

/// Effect ID for FidelityFX Frame Generation (`FFX_API_EFFECT_ID_FRAMEGENERATION`).
pub const FFX_API_EFFECT_ID_FRAMEGENERATION: u64 = 0x0002_0000;

/// Query descriptor type for enumerating SDK versions (`FFX_API_DESC_TYPE_GETVERSIONS`).
pub const FFX_API_DESC_TYPE_GETVERSIONS: u64 = 4;

/// Create-context descriptor type for Upscaling.
pub const FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE: u64 = FFX_API_EFFECT_ID_UPSCALE;

/// Dispatch descriptor type for Upscaling.
pub const FFX_API_DISPATCH_DESC_TYPE_UPSCALE: u64 = FFX_API_EFFECT_ID_UPSCALE | 0x0001;

/// Query descriptor type for `GetUpscaleRatioFromQualityMode`.
pub const FFX_API_QUERY_DESC_TYPE_UPSCALE_GETUPSCALERATIOFROMQUALITYMODE: u64 =
    FFX_API_EFFECT_ID_UPSCALE | 0x0002;

/// Query descriptor type for `GetRenderResolutionFromQualityMode`.
pub const FFX_API_QUERY_DESC_TYPE_UPSCALE_GETRENDERRESOLUTIONFROMQUALITYMODE: u64 =
    FFX_API_EFFECT_ID_UPSCALE | 0x0003;

/// Query descriptor type for `GetJitterPhaseCount`.
pub const FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTERPHASECOUNT: u64 =
    FFX_API_EFFECT_ID_UPSCALE | 0x0004;

/// Query descriptor type for `GetJitterOffset`.
pub const FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTEROFFSET: u64 = FFX_API_EFFECT_ID_UPSCALE | 0x0005;

/// Create-context descriptor type for Frame Generation.
pub const FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION: u64 =
    FFX_API_EFFECT_ID_FRAMEGENERATION | 0x0001;

/// Chained descriptor header (`ffxApiHeader`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FfxApiHeader {
    /// Descriptor type identifier.
    pub r#type: u64,
    /// Optional pointer to the next chained descriptor.
    pub p_next: *mut FfxApiHeader,
}

impl Default for FfxApiHeader {
    fn default() -> Self {
        Self {
            r#type: 0,
            p_next: std::ptr::null_mut(),
        }
    }
}

/// 2D integer dimensions (`FfxApiDimensions2D`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FfxApiDimensions2D {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
}

/// 2D floating-point coordinates (`FfxApiFloatCoords2D`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FfxApiFloatCoords2D {
    /// X coordinate.
    pub x: f32,
    /// Y coordinate.
    pub y: f32,
}

/// Resource metadata (`FfxApiResourceDescription`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FfxApiResourceDescription {
    /// Resource type (texture/buffer).
    pub r#type: u32,
    /// Surface pixel format.
    pub format: u32,
    /// Width in pixels or bytes.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Depth or array slice count.
    pub depth: u32,
    /// Mip level count.
    pub mip_count: u32,
    /// Resource flags.
    pub flags: u32,
    /// Resource usage bitmask.
    pub usage: u32,
}

/// FidelityFX API resource handle (`FfxApiResource`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FfxApiResource {
    /// Backend-specific resource pointer.
    pub resource: *mut c_void,
    /// Resource dimensions and format description.
    pub description: FfxApiResourceDescription,
    /// Current resource state.
    pub state: u32,
}

impl Default for FfxApiResource {
    fn default() -> Self {
        Self {
            resource: std::ptr::null_mut(),
            description: FfxApiResourceDescription::default(),
            state: 0,
        }
    }
}

/// Query descriptor for enumerating available SDK versions (`ffxQueryDescGetVersions`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FfxApiQueryDescGetVersions {
    /// Header with `type = FFX_API_DESC_TYPE_GETVERSIONS`.
    pub header: FfxApiHeader,
    /// Create-context descriptor type (e.g. `FFX_API_EFFECT_ID_UPSCALE`).
    pub create_desc_type: u64,
    /// Optional backend device pointer.
    pub device: *mut c_void,
    /// Output count of available versions.
    pub output_count: *mut u64,
    /// Caller-allocated array of version IDs.
    pub version_ids: *mut u64,
    /// Caller-allocated array of C-string version names.
    pub version_names: *mut *const c_char,
}

/// Query descriptor for `GetRenderResolutionFromQualityMode`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FfxApiQueryDescUpscaleGetRenderResolutionFromQualityMode {
    /// Header with `type = FFX_API_QUERY_DESC_TYPE_UPSCALE_GETRENDERRESOLUTIONFROMQUALITYMODE`.
    pub header: FfxApiHeader,
    /// Target display width.
    pub display_width: u32,
    /// Target display height.
    pub display_height: u32,
    /// FidelityFX quality mode enum value.
    pub quality_mode: u32,
    /// Output pointer for internal render width.
    pub p_out_render_width: *mut u32,
    /// Output pointer for internal render height.
    pub p_out_render_height: *mut u32,
}

/// Query descriptor for `GetJitterPhaseCount`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FfxApiQueryDescUpscaleGetJitterPhaseCount {
    /// Header with `type = FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTERPHASECOUNT`.
    pub header: FfxApiHeader,
    /// Internal render width.
    pub render_width: u32,
    /// Target display width.
    pub display_width: u32,
    /// Output pointer for jitter phase count.
    pub p_out_phase_count: *mut i32,
}

/// Query descriptor for `GetJitterOffset`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FfxApiQueryDescUpscaleGetJitterOffset {
    /// Header with `type = FFX_API_QUERY_DESC_TYPE_UPSCALE_GETJITTEROFFSET`.
    pub header: FfxApiHeader,
    /// Current frame index.
    pub index: i32,
    /// Total jitter phase count.
    pub phase_count: i32,
    /// Output pointer for X jitter offset.
    pub p_out_x: *mut f32,
    /// Output pointer for Y jitter offset.
    pub p_out_y: *mut f32,
}

/// Platform `wchar_t` type (`u16` on Windows, `i32` on Unix ABIs).
#[cfg(windows)]
pub type FfxApiWchar = u16;
/// Platform `wchar_t` type (`u16` on Windows, `i32` on Unix ABIs).
#[cfg(not(windows))]
pub type FfxApiWchar = i32;

/// Create-context descriptor for FidelityFX Upscaling (`ffxCreateContextDescUpscale`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FfxApiCreateContextDescUpscale {
    /// Header with `type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE`.
    pub header: FfxApiHeader,
    /// Initialization flags.
    pub flags: u32,
    /// Maximum internal render resolution.
    pub max_render_size: FfxApiDimensions2D,
    /// Maximum output display resolution.
    pub max_upscale_size: FfxApiDimensions2D,
    /// Optional diagnostic message callback (`const wchar_t*`).
    pub fp_message: Option<unsafe extern "C" fn(u32, *const FfxApiWchar)>,
}

/// Dispatch descriptor for FidelityFX Upscaling (`ffxDispatchDescUpscale`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FfxApiDispatchDescUpscale {
    /// Header with `type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE`.
    pub header: FfxApiHeader,
    /// Backend command list pointer.
    pub command_list: *mut c_void,
    /// Input jittered color resource.
    pub color: FfxApiResource,
    /// Input depth resource.
    pub depth: FfxApiResource,
    /// Input motion vectors resource.
    pub motion_vectors: FfxApiResource,
    /// Optional exposure resource.
    pub exposure: FfxApiResource,
    /// Optional reactive mask resource.
    pub reactive: FfxApiResource,
    /// Optional transparency and composition mask resource.
    pub transparency_and_composition: FfxApiResource,
    /// Output upscaled color resource.
    pub output: FfxApiResource,
    /// Sub-pixel jitter offset.
    pub jitter_offset: FfxApiFloatCoords2D,
    /// Motion vector scale factor.
    pub motion_vector_scale: FfxApiFloatCoords2D,
    /// Internal render dimensions for this frame.
    pub render_size: FfxApiDimensions2D,
    /// Target upscale dimensions for this frame.
    pub upscale_size: FfxApiDimensions2D,
    /// Enable RCAS sharpening pass.
    pub enable_sharpening: bool,
    /// RCAS sharpness strength (`0.0..=1.0`).
    pub sharpness: f32,
    /// Frame delta time in milliseconds.
    pub frame_time_delta: f32,
    /// Pre-exposure scale factor.
    pub pre_exposure: f32,
    /// Reset temporal history.
    pub reset: bool,
    /// Camera near plane distance.
    pub camera_near: f32,
    /// Camera far plane distance.
    pub camera_far: f32,
    /// Vertical field of view in radians.
    pub camera_fov_angle_vertical: f32,
    /// Conversion factor from view-space units to meters.
    pub view_space_to_meters_factor: f32,
    /// Per-dispatch flags.
    pub flags: u32,
}

/// Create-context descriptor for FidelityFX Frame Generation (`ffxCreateContextDescFrameGeneration`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct FfxApiCreateContextDescFrameGeneration {
    /// Header with `type = FFX_API_CREATE_CONTEXT_DESC_TYPE_FRAMEGENERATION`.
    pub header: FfxApiHeader,
    /// Initialization flags.
    pub flags: u32,
    /// Target display dimensions.
    pub display_size: FfxApiDimensions2D,
    /// Maximum internal render dimensions.
    pub max_render_size: FfxApiDimensions2D,
    /// Back-buffer surface format.
    pub back_buffer_format: u32,
}

/// Function pointer type for `ffxCreateContext`.
pub type PfnFfxCreateContext = unsafe extern "C" fn(
    context: *mut FfxContext,
    desc: *mut FfxApiHeader,
    mem_cb: *const c_void,
) -> FfxApiReturnCode;

/// Function pointer type for `ffxDestroyContext`.
pub type PfnFfxDestroyContext =
    unsafe extern "C" fn(context: *mut FfxContext, mem_cb: *const c_void) -> FfxApiReturnCode;

/// Function pointer type for `ffxConfigure`.
pub type PfnFfxConfigure =
    unsafe extern "C" fn(context: *mut FfxContext, desc: *const FfxApiHeader) -> FfxApiReturnCode;

/// Function pointer type for `ffxQuery`.
pub type PfnFfxQuery =
    unsafe extern "C" fn(context: *mut FfxContext, desc: *mut FfxApiHeader) -> FfxApiReturnCode;

/// Function pointer type for `ffxDispatch`.
pub type PfnFfxDispatch =
    unsafe extern "C" fn(context: *mut FfxContext, desc: *const FfxApiHeader) -> FfxApiReturnCode;

/// Fixed subdirectory name next to the executable searched for signed SDK 2.4 Vulkan DLLs.
pub const FIDELITYFX_SUBDIR: &str = "fidelityfx";

/// AMD FidelityFX SDK 2.4 Vulkan loader DLL exporting the five C ABI entry points.
pub const FIDELITYFX_LOADER_FILENAME: &str = "amd_fidelityfx_loader_vk.dll";

/// AMD FidelityFX SDK 2.4 Vulkan upscaler effect provider DLL.
pub const FIDELITYFX_UPSCALER_FILENAME: &str = "amd_fidelityfx_upscaler_vk.dll";

/// AMD FidelityFX SDK 2.4 Vulkan frame-generation effect provider DLL.
pub const FIDELITYFX_FRAMEGEN_FILENAME: &str = "amd_fidelityfx_framegeneration_vk.dll";

/// Signed AMD FidelityFX SDK 2.4 Vulkan runtime DLL filenames recognized in `fidelityfx/`.
pub const FIDELITYFX_LIBRARY_FILENAMES: &[&str] = &[
    FIDELITYFX_LOADER_FILENAME,
    FIDELITYFX_UPSCALER_FILENAME,
    FIDELITYFX_FRAMEGEN_FILENAME,
];

/// Accepted Authenticode certificate subject organization / common names for AMD.
///
/// The libraries of SDK 2.4.0 carry the plain name; the other two are the company's legal name.
pub const FIDELITYFX_EXPECTED_SIGNERS: &[&str] = &[
    "Advanced Micro Devices",
    "Advanced Micro Devices, Inc.",
    "Advanced Micro Devices Inc.",
];

const MAX_SDK_VERSIONS: usize = 32;

/// Return the fixed `<exe_dir>/fidelityfx` folder next to the running binary.
///
/// Never consults the current working directory or `PATH`.
#[must_use]
pub fn default_fidelityfx_dir() -> Option<PathBuf> {
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|parent| parent.join(FIDELITYFX_SUBDIR)))
}

/// Structured result from probing and verifying FidelityFX SDK 2.4 Vulkan libraries.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FfxLibraryProbe {
    /// Full path to the examined loader or candidate DLL, if one was present or requested.
    pub library_path: Option<PathBuf>,
    /// True if the verified loader DLL resolved all five SDK 2.x C ABI entry points.
    pub api_2x_symbols_loaded: bool,
    /// True if `amd_fidelityfx_upscaler_vk.dll` was verified inside `fidelityfx/`.
    pub upscaler_dll_verified: bool,
    /// True if `amd_fidelityfx_framegeneration_vk.dll` was verified inside `fidelityfx/`.
    pub framegen_dll_verified: bool,
    /// True if `ffxQuery` reported at least one Upscale effect version.
    pub has_upscale_versions: bool,
    /// True if `ffxQuery` reported at least one Frame Generation effect version.
    pub has_framegen_versions: bool,
    /// Live SDK version strings returned by `ffxQuery` (`FFX_API_DESC_TYPE_GETVERSIONS`).
    pub sdk_versions: Vec<String>,
    /// Host OS label when the platform does not have signed SDK 2.4 runtime DLLs.
    pub unsupported_platform: Option<&'static str>,
    /// Human-readable refusal or load/symbol diagnostic, if any.
    pub load_error: Option<String>,
}

/// Safe RAII wrapper around a verified AMD FidelityFX SDK 2.4 Vulkan loader library
/// and any preloaded companion effect provider DLLs from `fidelityfx/`.
pub struct FidelityFxLibrary {
    // Declared first so the loader drops before preloaded companion effect DLLs.
    _loader: Box<dyn LoadedLibrary>,
    _companions: Vec<Box<dyn LoadedLibrary>>,
    /// Resolved `ffxCreateContext` symbol, if present.
    pub ffx_create_context: Option<PfnFfxCreateContext>,
    /// Resolved `ffxDestroyContext` symbol, if present.
    pub ffx_destroy_context: Option<PfnFfxDestroyContext>,
    /// Resolved `ffxConfigure` symbol, if present.
    pub ffx_configure: Option<PfnFfxConfigure>,
    /// Resolved `ffxQuery` symbol, if present.
    pub ffx_query: Option<PfnFfxQuery>,
    /// Resolved `ffxDispatch` symbol, if present.
    pub ffx_dispatch: Option<PfnFfxDispatch>,
}

impl std::fmt::Debug for FidelityFxLibrary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FidelityFxLibrary")
            .field("api_2x_ready", &self.has_all_2x_symbols())
            .field("companion_count", &self._companions.len())
            .finish()
    }
}

impl FidelityFxLibrary {
    /// Returns `true` if all five FidelityFX SDK 2.x C ABI entry points resolved.
    #[must_use]
    pub const fn has_all_2x_symbols(&self) -> bool {
        self.ffx_create_context.is_some()
            && self.ffx_destroy_context.is_some()
            && self.ffx_configure.is_some()
            && self.ffx_query.is_some()
            && self.ffx_dispatch.is_some()
    }

    /// Safely query available SDK version strings via `ffxQuery(None, &mut desc)`
    /// when `ffxQuery` is present.
    #[must_use]
    pub fn query_versions(&self, create_desc_type: u64) -> Vec<String> {
        let Some(query_fn) = self.ffx_query else {
            return Vec::new();
        };

        let mut count: u64 = 0;
        let mut count_desc = FfxApiQueryDescGetVersions {
            header: FfxApiHeader {
                r#type: FFX_API_DESC_TYPE_GETVERSIONS,
                p_next: std::ptr::null_mut(),
            },
            create_desc_type,
            device: std::ptr::null_mut(),
            output_count: &mut count,
            version_ids: std::ptr::null_mut(),
            version_names: std::ptr::null_mut(),
        };

        // SAFETY: `count_desc` is a valid stack-allocated descriptor whose
        // `output_count` points to `count` and array pointers are null for the
        // initial count query.
        let rc = unsafe {
            query_fn(
                std::ptr::null_mut(),
                (&mut count_desc as *mut FfxApiQueryDescGetVersions).cast::<FfxApiHeader>(),
            )
        };
        if rc != FfxApiReturnCode::OK || count == 0 {
            return Vec::new();
        }

        let capped = (count as usize).min(MAX_SDK_VERSIONS);
        let mut actual_count: u64 = capped as u64;
        let mut ids = vec![0u64; capped];
        let mut names: Vec<*const c_char> = vec![std::ptr::null(); capped];
        let mut fill_desc = FfxApiQueryDescGetVersions {
            header: FfxApiHeader {
                r#type: FFX_API_DESC_TYPE_GETVERSIONS,
                p_next: std::ptr::null_mut(),
            },
            create_desc_type,
            device: std::ptr::null_mut(),
            output_count: &mut actual_count,
            version_ids: ids.as_mut_ptr(),
            version_names: names.as_mut_ptr(),
        };

        // SAFETY: `ids` and `names` have length `capped` and remain valid for
        // the duration of the `ffxQuery` call.
        let rc = unsafe {
            query_fn(
                std::ptr::null_mut(),
                (&mut fill_desc as *mut FfxApiQueryDescGetVersions).cast::<FfxApiHeader>(),
            )
        };
        if rc != FfxApiReturnCode::OK {
            return Vec::new();
        }

        let valid_len = (actual_count as usize).min(capped);
        let mut versions = Vec::with_capacity(valid_len);
        for &ptr in names.iter().take(valid_len) {
            if !ptr.is_null() {
                // SAFETY: Non-null version strings returned by `ffxQuery` are
                // static NUL-terminated C strings.
                let s = unsafe { CStr::from_ptr(ptr) }
                    .to_string_lossy()
                    .into_owned();
                if !s.is_empty() && !versions.contains(&s) {
                    versions.push(s);
                }
            }
        }
        versions
    }
}

/// Probe the fixed `fidelityfx_dir` for AMD FidelityFX SDK 2.4 Vulkan DLLs
/// using the host platform's default [`SignedLibraryLoader`].
///
/// Refuses relative directories, files outside `fidelityfx_dir`, unsigned or
/// untrusted files, foreign signers, and unsupported platforms (Linux/macOS),
/// returning `(None, probe)` with a clear diagnostic so callers fall back to
/// Nyxia's own filter without panicking.
#[must_use]
pub fn probe_and_load_fidelityfx(
    fidelityfx_dir: &Path,
) -> (Option<FidelityFxLibrary>, FfxLibraryProbe) {
    let loader = nyxia_os::default_signed_library_loader();
    probe_and_load_fidelityfx_with(fidelityfx_dir, loader.as_ref())
}

/// Probe the fixed `fidelityfx_dir` using an explicit [`SignedLibraryLoader`].
#[must_use]
pub fn probe_and_load_fidelityfx_with(
    fidelityfx_dir: &Path,
    loader: &dyn SignedLibraryLoader,
) -> (Option<FidelityFxLibrary>, FfxLibraryProbe) {
    if !fidelityfx_dir.is_absolute() {
        return (
            None,
            FfxLibraryProbe {
                load_error: Some(LibraryLoadError::RelativeDirectory.to_string()),
                ..FfxLibraryProbe::default()
            },
        );
    }

    if let Some(platform) = loader.unsupported_platform() {
        return (
            None,
            FfxLibraryProbe {
                unsupported_platform: Some(platform),
                ..FfxLibraryProbe::default()
            },
        );
    }

    let loader_path = fidelityfx_dir.join(FIDELITYFX_LOADER_FILENAME);
    let upscaler_path = fidelityfx_dir.join(FIDELITYFX_UPSCALER_FILENAME);
    let framegen_path = fidelityfx_dir.join(FIDELITYFX_FRAMEGEN_FILENAME);

    let loader_present = std::fs::symlink_metadata(&loader_path).is_ok();
    let upscaler_present = std::fs::symlink_metadata(&upscaler_path).is_ok();
    let framegen_present = std::fs::symlink_metadata(&framegen_path).is_ok();

    if !loader_present && !upscaler_present && !framegen_present {
        return (None, FfxLibraryProbe::default());
    }

    // Verify every present SDK 2.4 Vulkan DLL before loading any module so an
    // unsigned or foreign companion DLL can never be picked up by the loader.
    for (present, path) in [
        (loader_present, &loader_path),
        (upscaler_present, &upscaler_path),
        (framegen_present, &framegen_path),
    ] {
        if present
            && let Err(err) =
                loader.verify_in_dir(fidelityfx_dir, path, FIDELITYFX_EXPECTED_SIGNERS)
        {
            return (None, probe_from_load_error(path, err));
        }
    }

    if !loader_present {
        let seen_path = if upscaler_present {
            upscaler_path
        } else {
            framegen_path
        };
        return (
            None,
            FfxLibraryProbe {
                library_path: Some(seen_path),
                load_error: Some(format!(
                    "{FIDELITYFX_LOADER_FILENAME} is missing from {FIDELITYFX_SUBDIR}/ \
                     (required by FidelityFX SDK 2.4 alongside effect DLLs)"
                )),
                ..FfxLibraryProbe::default()
            },
        );
    }

    // Preload verified companion effect DLLs from `fidelityfx/` first so the
    // SDK 2.4 loader reuses these verified modules instead of searching beside
    // the executable.
    let mut companions = Vec::new();
    for (present, path) in [
        (upscaler_present, &upscaler_path),
        (framegen_present, &framegen_path),
    ] {
        if present {
            match loader.load_verified_in_dir(fidelityfx_dir, path, FIDELITYFX_EXPECTED_SIGNERS) {
                Ok(lib) => companions.push(lib),
                Err(err) => return (None, probe_from_load_error(path, err)),
            }
        }
    }

    let loaded_loader = match loader.load_verified_in_dir(
        fidelityfx_dir,
        &loader_path,
        FIDELITYFX_EXPECTED_SIGNERS,
    ) {
        Ok(lib) => lib,
        Err(err) => return (None, probe_from_load_error(&loader_path, err)),
    };

    build_library_and_probe(
        &loader_path,
        loaded_loader,
        companions,
        upscaler_present,
        framegen_present,
    )
}

/// Attempt to verify and load a specific FidelityFX loader library path inside
/// `allowed_dir` using the host platform's default [`SignedLibraryLoader`].
#[must_use]
pub fn probe_library_file(
    allowed_dir: &Path,
    path: &Path,
) -> (Option<FidelityFxLibrary>, FfxLibraryProbe) {
    let loader = nyxia_os::default_signed_library_loader();
    probe_library_file_with(allowed_dir, path, loader.as_ref())
}

/// Attempt to verify and load a specific FidelityFX loader library path inside
/// `allowed_dir` using an explicit [`SignedLibraryLoader`].
#[must_use]
pub fn probe_library_file_with(
    allowed_dir: &Path,
    path: &Path,
    loader: &dyn SignedLibraryLoader,
) -> (Option<FidelityFxLibrary>, FfxLibraryProbe) {
    let loaded = match loader.load_verified_in_dir(allowed_dir, path, FIDELITYFX_EXPECTED_SIGNERS) {
        Ok(lib) => lib,
        Err(err) => return (None, probe_from_load_error(path, err)),
    };

    build_library_and_probe(path, loaded, Vec::new(), false, false)
}

fn probe_from_load_error(path: &Path, err: LibraryLoadError) -> FfxLibraryProbe {
    let unsupported_platform = match err {
        LibraryLoadError::UnsupportedPlatform(p) => Some(p),
        _ => None,
    };
    FfxLibraryProbe {
        library_path: Some(path.to_path_buf()),
        unsupported_platform,
        load_error: Some(err.to_string()),
        ..FfxLibraryProbe::default()
    }
}

fn build_library_and_probe(
    path: &Path,
    loaded: Box<dyn LoadedLibrary>,
    companions: Vec<Box<dyn LoadedLibrary>>,
    upscaler_dll_verified: bool,
    framegen_dll_verified: bool,
) -> (Option<FidelityFxLibrary>, FfxLibraryProbe) {
    let mut probe = FfxLibraryProbe {
        library_path: Some(path.to_path_buf()),
        upscaler_dll_verified,
        framegen_dll_verified,
        ..FfxLibraryProbe::default()
    };

    // SAFETY: `loaded` is a verified AMD FidelityFX SDK 2.4 Vulkan loader
    // handle and each transmuted symbol matches the documented `extern "C"` ABI.
    let lib = unsafe {
        let ffx_create_context: Option<PfnFfxCreateContext> = loaded
            .symbol(c"ffxCreateContext")
            .map(|p| std::mem::transmute(p));
        let ffx_destroy_context: Option<PfnFfxDestroyContext> = loaded
            .symbol(c"ffxDestroyContext")
            .map(|p| std::mem::transmute(p));
        let ffx_configure: Option<PfnFfxConfigure> = loaded
            .symbol(c"ffxConfigure")
            .map(|p| std::mem::transmute(p));
        let ffx_query: Option<PfnFfxQuery> =
            loaded.symbol(c"ffxQuery").map(|p| std::mem::transmute(p));
        let ffx_dispatch: Option<PfnFfxDispatch> = loaded
            .symbol(c"ffxDispatch")
            .map(|p| std::mem::transmute(p));

        FidelityFxLibrary {
            _loader: loaded,
            _companions: companions,
            ffx_create_context,
            ffx_destroy_context,
            ffx_configure,
            ffx_query,
            ffx_dispatch,
        }
    };

    probe.api_2x_symbols_loaded = lib.has_all_2x_symbols();
    if !probe.api_2x_symbols_loaded {
        probe.load_error =
            Some("Library does not export all five FidelityFX SDK 2.x C ABI symbols".to_string());
        return (None, probe);
    }

    let upscale_vers = lib.query_versions(FFX_API_EFFECT_ID_UPSCALE);
    let framegen_vers = lib.query_versions(FFX_API_EFFECT_ID_FRAMEGENERATION);
    probe.has_upscale_versions = !upscale_vers.is_empty();
    probe.has_framegen_versions = !framegen_vers.is_empty();
    let mut versions = upscale_vers;
    for v in framegen_vers {
        if !versions.contains(&v) {
            versions.push(v);
        }
    }
    probe.sdk_versions = versions;

    (Some(lib), probe)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nyxia_os::{UnsupportedSignedLibraryLoader, validate_library_in_dir};
    use std::mem::{align_of, size_of};

    fn unique_temp_root(label: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("nyxia-ffx-ffi-test-{label}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp test root");
        dir
    }

    /// The subject of the certificate on the loader library of SDK 2.4.0, read from the released
    /// file: `CN=Advanced Micro Devices, O=Advanced Micro Devices, S=California, C=US`.
    #[test]
    fn the_signer_of_the_released_sdk_is_accepted() {
        let vendor = Some("Advanced Micro Devices");
        let accepted = |organization, common_name| {
            nyxia_os::signer_matches_vendor(organization, common_name, FIDELITYFX_EXPECTED_SIGNERS)
        };
        assert!(accepted(vendor, vendor));
        assert!(!accepted(Some("Somebody Else"), vendor));
        assert!(!accepted(Some("Advanced Micro Devices Unofficial"), vendor));
    }

    #[derive(Debug)]
    struct StubRejectLoader {
        err_kind: StubRejectKind,
    }

    #[derive(Debug, Clone, Copy)]
    enum StubRejectKind {
        Unsigned,
        ForeignSigner,
    }

    impl SignedLibraryLoader for StubRejectLoader {
        fn verify_in_dir(
            &self,
            allowed_dir: &Path,
            library_path: &Path,
            _expected_signers: &[&str],
        ) -> Result<PathBuf, LibraryLoadError> {
            let _ = validate_library_in_dir(allowed_dir, library_path)?;
            match self.err_kind {
                StubRejectKind::Unsigned => Err(LibraryLoadError::SignatureInvalid {
                    reason: "file is not Authenticode-signed".to_string(),
                }),
                StubRejectKind::ForeignSigner => Err(LibraryLoadError::ForeignSigner {
                    signer: "Foreign Vendor Corp".to_string(),
                }),
            }
        }

        fn load_verified_in_dir(
            &self,
            allowed_dir: &Path,
            library_path: &Path,
            expected_signers: &[&str],
        ) -> Result<Box<dyn LoadedLibrary>, LibraryLoadError> {
            let _ = self.verify_in_dir(allowed_dir, library_path, expected_signers)?;
            unreachable!("StubRejectLoader always rejects after path validation")
        }
    }

    #[test]
    fn abi_structs_have_expected_c_layout_and_alignment() {
        assert_eq!(size_of::<FfxApiReturnCode>(), 4);
        assert_eq!(align_of::<FfxApiReturnCode>(), 4);
        assert_eq!(size_of::<FfxApiHeader>(), 16);
        assert_eq!(align_of::<FfxApiHeader>(), 8);
        assert_eq!(size_of::<FfxApiDimensions2D>(), 8);
        assert_eq!(size_of::<FfxApiFloatCoords2D>(), 8);
        assert_eq!(size_of::<FfxApiResourceDescription>(), 32);
        assert_eq!(
            size_of::<FfxApiQueryDescGetVersions>(),
            16 + 8 + size_of::<*mut c_void>() * 4
        );
        assert_eq!(
            size_of::<FfxApiQueryDescUpscaleGetRenderResolutionFromQualityMode>(),
            16 + 16 + size_of::<*mut u32>() * 2
        );
        assert_eq!(
            size_of::<FfxApiQueryDescUpscaleGetJitterPhaseCount>(),
            16 + 8 + size_of::<*mut i32>()
        );
        assert_eq!(
            size_of::<FfxApiQueryDescUpscaleGetJitterOffset>(),
            16 + 8 + size_of::<*mut f32>() * 2
        );
        assert!(size_of::<FfxApiCreateContextDescUpscale>() >= 40);
        assert!(size_of::<FfxApiDispatchDescUpscale>() >= 320);
        assert_eq!(size_of::<FfxApiCreateContextDescFrameGeneration>(), 40);
    }

    #[test]
    fn library_filenames_match_sdk_2_4_vulkan_dlls_only() {
        assert_eq!(FIDELITYFX_LOADER_FILENAME, "amd_fidelityfx_loader_vk.dll");
        assert_eq!(
            FIDELITYFX_UPSCALER_FILENAME,
            "amd_fidelityfx_upscaler_vk.dll"
        );
        assert_eq!(
            FIDELITYFX_FRAMEGEN_FILENAME,
            "amd_fidelityfx_framegeneration_vk.dll"
        );
        assert_eq!(
            FIDELITYFX_LIBRARY_FILENAMES,
            &[
                "amd_fidelityfx_loader_vk.dll",
                "amd_fidelityfx_upscaler_vk.dll",
                "amd_fidelityfx_framegeneration_vk.dll",
            ]
        );
        for legacy in [
            "amd_fidelityfx_vk_x64.dll",
            "amd_fidelityfx_vk_loader_x64.dll",
            "amd_fidelityfx_upscaler_dx12.dll",
            "ffx_fsr3upscaler_x64.dll",
            "libamd_fidelityfx_vk.so",
        ] {
            assert!(
                !FIDELITYFX_LIBRARY_FILENAMES.contains(&legacy),
                "obsolete or non-Vulkan filename must not be probed: {legacy}"
            );
        }
    }

    #[test]
    fn missing_library_returns_graceful_empty_probe() {
        let missing_dir = std::env::temp_dir().join(format!(
            "nyxia-ffx-ffi-missing-dir-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&missing_dir);

        let loader = StubRejectLoader {
            err_kind: StubRejectKind::Unsigned,
        };
        let (lib, probe) = probe_and_load_fidelityfx_with(&missing_dir, &loader);
        assert!(lib.is_none());
        assert!(probe.library_path.is_none());
        assert!(!probe.api_2x_symbols_loaded);
        assert!(probe.sdk_versions.is_empty());
        assert!(probe.load_error.is_none());
    }

    #[test]
    fn refuses_relative_paths_and_relative_directories() {
        let root = unique_temp_root("relative");
        let ffx_dir = root.join(FIDELITYFX_SUBDIR);
        std::fs::create_dir_all(&ffx_dir).unwrap();

        let (lib_dir, probe_dir) = probe_and_load_fidelityfx(Path::new("fidelityfx"));
        assert!(lib_dir.is_none());
        assert!(!probe_dir.api_2x_symbols_loaded);
        assert!(
            probe_dir
                .load_error
                .as_deref()
                .is_some_and(|m| m.contains("absolute"))
        );

        let (lib_file, probe_file) =
            probe_library_file(&ffx_dir, Path::new(FIDELITYFX_LOADER_FILENAME));
        assert!(lib_file.is_none());
        assert!(!probe_file.api_2x_symbols_loaded);
        assert!(
            probe_file
                .load_error
                .as_deref()
                .is_some_and(|m| m.contains("absolute"))
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn refuses_file_outside_fidelityfx_folder() {
        let root = unique_temp_root("outside");
        let ffx_dir = root.join(FIDELITYFX_SUBDIR);
        std::fs::create_dir_all(&ffx_dir).unwrap();

        // A file sitting next to the executable (outside `fidelityfx/`) must never load.
        let outside_dll = root.join(FIDELITYFX_LOADER_FILENAME);
        std::fs::write(&outside_dll, b"unsigned stub").unwrap();

        let (lib_outside, probe_outside) = probe_library_file(&ffx_dir, &outside_dll);
        assert!(lib_outside.is_none());
        assert!(!probe_outside.api_2x_symbols_loaded);
        assert!(
            probe_outside
                .load_error
                .as_deref()
                .is_some_and(|m| m.contains("outside"))
        );

        let traversal = ffx_dir.join("..").join(FIDELITYFX_LOADER_FILENAME);
        let (lib_trav, probe_trav) = probe_library_file(&ffx_dir, &traversal);
        assert!(lib_trav.is_none());
        assert!(
            probe_trav
                .load_error
                .as_deref()
                .is_some_and(|m| m.contains("outside"))
        );

        // Probing `fidelityfx/` must ignore the file placed in `root/`.
        let loader = StubRejectLoader {
            err_kind: StubRejectKind::Unsigned,
        };
        let (lib_probe, probe_empty) = probe_and_load_fidelityfx_with(&ffx_dir, &loader);
        assert!(lib_probe.is_none());
        assert!(probe_empty.library_path.is_none());
        assert!(probe_empty.load_error.is_none());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn refuses_unsigned_and_foreign_signed_files_with_clear_error() {
        let root = unique_temp_root("unsigned-and-foreign");
        let ffx_dir = root.join(FIDELITYFX_SUBDIR);
        std::fs::create_dir_all(&ffx_dir).unwrap();

        let fake_dll = ffx_dir.join(FIDELITYFX_LOADER_FILENAME);
        std::fs::write(&fake_dll, b"not a signed PE library").unwrap();

        // Mock unsigned rejection (runs on every platform).
        let unsigned_loader = StubRejectLoader {
            err_kind: StubRejectKind::Unsigned,
        };
        let (lib_u, probe_u) = probe_and_load_fidelityfx_with(&ffx_dir, &unsigned_loader);
        assert!(lib_u.is_none());
        assert_eq!(probe_u.library_path.as_deref(), Some(fake_dll.as_path()));
        assert!(!probe_u.api_2x_symbols_loaded);
        assert!(
            probe_u
                .load_error
                .as_deref()
                .is_some_and(|m| m.contains("Authenticode"))
        );

        // Mock foreign signer rejection (runs on every platform).
        let foreign_loader = StubRejectLoader {
            err_kind: StubRejectKind::ForeignSigner,
        };
        let (lib_f, probe_f) = probe_and_load_fidelityfx_with(&ffx_dir, &foreign_loader);
        assert!(lib_f.is_none());
        assert!(!probe_f.api_2x_symbols_loaded);
        assert!(
            probe_f
                .load_error
                .as_deref()
                .is_some_and(|m| m.contains("Foreign Vendor Corp"))
        );

        // Host OS check: on Windows, `WinVerifyTrust` rejects the unsigned file directly.
        let (lib_host, probe_host) = probe_and_load_fidelityfx(&ffx_dir);
        assert!(lib_host.is_none());
        assert!(!probe_host.api_2x_symbols_loaded);
        #[cfg(windows)]
        {
            assert_eq!(probe_host.library_path.as_deref(), Some(fake_dll.as_path()));
            assert!(
                probe_host
                    .load_error
                    .as_deref()
                    .is_some_and(|m| m.contains("Authenticode"))
            );
        }
        #[cfg(not(windows))]
        {
            assert!(probe_host.unsupported_platform.is_some());
        }

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn refuses_unsigned_companion_effect_dll_before_loading_loader() {
        let root = unique_temp_root("unsigned-companion");
        let ffx_dir = root.join(FIDELITYFX_SUBDIR);
        std::fs::create_dir_all(&ffx_dir).unwrap();

        let loader_dll = ffx_dir.join(FIDELITYFX_LOADER_FILENAME);
        let upscaler_dll = ffx_dir.join(FIDELITYFX_UPSCALER_FILENAME);
        std::fs::write(&loader_dll, b"loader stub").unwrap();
        std::fs::write(&upscaler_dll, b"unsigned companion stub").unwrap();

        #[derive(Debug)]
        struct RejectCompanionLoader;

        impl SignedLibraryLoader for RejectCompanionLoader {
            fn verify_in_dir(
                &self,
                allowed_dir: &Path,
                library_path: &Path,
                _expected_signers: &[&str],
            ) -> Result<PathBuf, LibraryLoadError> {
                let canon = validate_library_in_dir(allowed_dir, library_path)?;
                if library_path.file_name().and_then(|n| n.to_str())
                    == Some(FIDELITYFX_UPSCALER_FILENAME)
                {
                    return Err(LibraryLoadError::SignatureInvalid {
                        reason: "file is not Authenticode-signed".to_string(),
                    });
                }
                Ok(canon)
            }

            fn load_verified_in_dir(
                &self,
                _allowed_dir: &Path,
                _library_path: &Path,
                _expected_signers: &[&str],
            ) -> Result<Box<dyn LoadedLibrary>, LibraryLoadError> {
                panic!("load_verified_in_dir must not run when companion verification fails");
            }
        }

        let (lib, probe) = probe_and_load_fidelityfx_with(&ffx_dir, &RejectCompanionLoader);
        assert!(lib.is_none());
        assert_eq!(probe.library_path.as_deref(), Some(upscaler_dll.as_path()));
        assert!(!probe.api_2x_symbols_loaded);
        assert!(
            probe
                .load_error
                .as_deref()
                .is_some_and(|m| m.contains("Authenticode"))
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn linux_and_macos_loaders_fall_back_cleanly() {
        let root = unique_temp_root("unix-fallback");
        let ffx_dir = root.join(FIDELITYFX_SUBDIR);
        std::fs::create_dir_all(&ffx_dir).unwrap();

        for platform in ["Linux", "macOS"] {
            let loader = UnsupportedSignedLibraryLoader::new(platform);
            let (lib, probe) = probe_and_load_fidelityfx_with(&ffx_dir, &loader);
            assert!(lib.is_none());
            assert!(!probe.api_2x_symbols_loaded);
            assert_eq!(probe.unsupported_platform, Some(platform));
            assert!(probe.load_error.is_none());
        }

        let _ = std::fs::remove_dir_all(&root);
    }
}
