#![allow(dead_code)]

//! Clean-room dynamic FFI loader for the public MIT **AMD FidelityFX SDK 2.x** C ABI.
//!
//! Defines the `#[repr(C)]` C ABI types, constants, and function pointer
//! signatures (`ffxCreateContext`, `ffxDestroyContext`, `ffxConfigure`,
//! `ffxQuery`, `ffxDispatch`) and provides a safe RAII [`FidelityFxLibrary`]
//! loader using `LoadLibraryW`/`GetProcAddress`/`FreeLibrary` on Windows and
//! `dlopen`/`dlsym`/`dlclose` on Unix.

use std::ffi::{CStr, c_char, c_void};
use std::path::{Path, PathBuf};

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

/// Portable FidelityFX SDK 2.x / legacy FSR 3 library filenames probed at runtime.
pub const FIDELITYFX_LIBRARY_FILENAMES: &[&str] = &[
    "amd_fidelityfx_vk_x64.dll",
    "amd_fidelityfx_vk_loader_x64.dll",
    "amd_fidelityfx_upscaler_dx12.dll",
    "ffx_fsr3upscaler_x64.dll",
    "libamd_fidelityfx_vk.so",
];

const MAX_SDK_VERSIONS: usize = 32;

/// Structured result from probing and dynamically loading a FidelityFX library.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FfxLibraryProbe {
    /// Path to the candidate library file if one was found on disk.
    pub library_path: Option<PathBuf>,
    /// True if all five FidelityFX SDK 2.x entry points resolved.
    pub api_2x_symbols_loaded: bool,
    /// True if legacy FSR 3.x C symbols (`ffxFsr3UpscalerContextCreate`) resolved.
    pub legacy_fsr3_symbols_loaded: bool,
    /// True if `ffxQuery` reported at least one Upscale effect version.
    pub has_upscale_versions: bool,
    /// True if `ffxQuery` reported at least one Frame Generation effect version.
    pub has_framegen_versions: bool,
    /// Live SDK version strings returned by `ffxQuery` (`FFX_API_DESC_TYPE_GETVERSIONS`).
    pub sdk_versions: Vec<String>,
    /// Human-readable load or symbol resolution error, if any.
    pub load_error: Option<String>,
}

/// Safe RAII wrapper around a dynamically loaded FidelityFX SDK 2.x shared library.
pub struct FidelityFxLibrary {
    handle: *mut c_void,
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
    /// True if legacy FSR 3 upscaler symbols were resolved.
    pub has_legacy_fsr3: bool,
}

// SAFETY: The OS module handle (`HMODULE` / `dlopen` handle) and resolved
// `extern "C"` function pointers are process-wide immutable addresses.
unsafe impl Send for FidelityFxLibrary {}
// SAFETY: `FidelityFxLibrary` only exposes immutable function pointers and frees
// its handle solely in `Drop` when the last owner drops it.
unsafe impl Sync for FidelityFxLibrary {}

impl Drop for FidelityFxLibrary {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: `self.handle` was returned by `LoadLibraryW` or `dlopen`
            // and is freed exactly once when `FidelityFxLibrary` drops.
            unsafe {
                platform::close_library(self.handle);
            }
            self.handle = std::ptr::null_mut();
        }
    }
}

impl std::fmt::Debug for FidelityFxLibrary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FidelityFxLibrary")
            .field("api_2x_ready", &self.has_all_2x_symbols())
            .field("has_legacy_fsr3", &self.has_legacy_fsr3)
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

/// Probe `dirs` for a FidelityFX dynamic library, attempt to load it, resolve
/// symbols, and query live SDK versions without ever panicking.
///
/// If an existing candidate file fails to load (e.g. a foreign-platform or
/// corrupt stub), probing continues across remaining filenames and directories
/// before falling back to the first recorded load diagnostic.
#[must_use]
pub fn probe_and_load_fidelityfx(dirs: &[PathBuf]) -> (Option<FidelityFxLibrary>, FfxLibraryProbe) {
    let mut first_failure: Option<FfxLibraryProbe> = None;
    for dir in dirs {
        for filename in FIDELITYFX_LIBRARY_FILENAMES {
            let candidate = dir.join(filename);
            if candidate.is_file() {
                let (lib, probe) = probe_library_file(&candidate);
                if lib.is_some()
                    && (probe.api_2x_symbols_loaded || probe.legacy_fsr3_symbols_loaded)
                {
                    return (lib, probe);
                }
                if first_failure.is_none() {
                    first_failure = Some(probe);
                }
            }
        }
    }
    (None, first_failure.unwrap_or_default())
}

/// Attempt to load a specific FidelityFX library path and inspect its exported
/// C ABI symbols and versions.
#[must_use]
pub fn probe_library_file(path: &Path) -> (Option<FidelityFxLibrary>, FfxLibraryProbe) {
    let mut probe = FfxLibraryProbe {
        library_path: Some(path.to_path_buf()),
        ..FfxLibraryProbe::default()
    };

    let handle = match platform::open_library(path) {
        Ok(h) => h,
        Err(err) => {
            probe.load_error = Some(err);
            return (None, probe);
        }
    };

    // SAFETY: `handle` is a valid opened shared library handle and each
    // transmuted symbol matches the FidelityFX SDK 2.x `extern "C"` ABI.
    let lib = unsafe {
        let ffx_create_context: Option<PfnFfxCreateContext> =
            platform::load_symbol(handle, c"ffxCreateContext").map(|p| std::mem::transmute(p));
        let ffx_destroy_context: Option<PfnFfxDestroyContext> =
            platform::load_symbol(handle, c"ffxDestroyContext").map(|p| std::mem::transmute(p));
        let ffx_configure: Option<PfnFfxConfigure> =
            platform::load_symbol(handle, c"ffxConfigure").map(|p| std::mem::transmute(p));
        let ffx_query: Option<PfnFfxQuery> =
            platform::load_symbol(handle, c"ffxQuery").map(|p| std::mem::transmute(p));
        let ffx_dispatch: Option<PfnFfxDispatch> =
            platform::load_symbol(handle, c"ffxDispatch").map(|p| std::mem::transmute(p));
        let has_legacy_fsr3 = platform::load_symbol(handle, c"ffxFsr3UpscalerContextCreate")
            .is_some()
            || platform::load_symbol(handle, c"ffxFsr3ContextCreate").is_some();

        FidelityFxLibrary {
            handle,
            ffx_create_context,
            ffx_destroy_context,
            ffx_configure,
            ffx_query,
            ffx_dispatch,
            has_legacy_fsr3,
        }
    };

    probe.api_2x_symbols_loaded = lib.has_all_2x_symbols();
    probe.legacy_fsr3_symbols_loaded = lib.has_legacy_fsr3;

    if probe.api_2x_symbols_loaded {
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
    } else if !probe.legacy_fsr3_symbols_loaded {
        probe.load_error = Some("No FidelityFX SDK 2.x or FSR 3 symbols exported".to_string());
    }

    (Some(lib), probe)
}

#[cfg(windows)]
mod platform {
    use std::ffi::{CStr, c_void};
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    use windows_sys::Win32::Foundation::{FreeLibrary, GetLastError, HMODULE};
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    pub fn open_library(path: &Path) -> Result<*mut c_void, String> {
        let wide: Vec<u16> = path
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        // SAFETY: `wide` is a valid NUL-terminated UTF-16 path string.
        let module: HMODULE = unsafe { LoadLibraryW(wide.as_ptr()) };
        if module.is_null() {
            // SAFETY: `GetLastError` reads thread-local Win32 error code.
            let code = unsafe { GetLastError() };
            return Err(format!("LoadLibraryW failed (Win32 error {code})"));
        }
        Ok(module)
    }

    pub unsafe fn load_symbol(handle: *mut c_void, name: &CStr) -> Option<*const c_void> {
        // SAFETY: Caller guarantees `handle` is a valid `HMODULE` and `name`
        // is NUL-terminated ASCII.
        let proc = unsafe { GetProcAddress(handle as HMODULE, name.as_ptr().cast::<u8>()) };
        proc.map(|f| f as *const c_void)
    }

    pub unsafe fn close_library(handle: *mut c_void) {
        // SAFETY: Caller guarantees `handle` is a valid `HMODULE`.
        let _ = unsafe { FreeLibrary(handle as HMODULE) };
    }
}

#[cfg(unix)]
mod platform {
    use std::ffi::{CStr, CString, c_void};
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    pub fn open_library(path: &Path) -> Result<*mut c_void, String> {
        let c_path = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| "library path contains interior NUL byte".to_string())?;
        // SAFETY: `c_path` is a valid NUL-terminated path string.
        let handle = unsafe { libc::dlopen(c_path.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
        if handle.is_null() {
            // SAFETY: `dlerror` returns a thread-safe or static diagnostic string.
            let err_ptr = unsafe { libc::dlerror() };
            let msg = if err_ptr.is_null() {
                "dlopen failed".to_string()
            } else {
                unsafe { CStr::from_ptr(err_ptr) }
                    .to_string_lossy()
                    .into_owned()
            };
            return Err(msg);
        }
        Ok(handle)
    }

    pub unsafe fn load_symbol(handle: *mut c_void, name: &CStr) -> Option<*const c_void> {
        // SAFETY: Caller guarantees `handle` is a valid `dlopen` handle and
        // `name` is NUL-terminated.
        let sym = unsafe { libc::dlsym(handle, name.as_ptr()) };
        if sym.is_null() { None } else { Some(sym) }
    }

    pub unsafe fn close_library(handle: *mut c_void) {
        // SAFETY: Caller guarantees `handle` is a valid `dlopen` handle.
        let _ = unsafe { libc::dlclose(handle) };
    }
}

#[cfg(not(any(windows, unix)))]
mod platform {
    use std::ffi::{CStr, c_void};
    use std::path::Path;

    pub fn open_library(_path: &Path) -> Result<*mut c_void, String> {
        Err("dynamic library loading unsupported on this platform".to_string())
    }

    pub unsafe fn load_symbol(_handle: *mut c_void, _name: &CStr) -> Option<*const c_void> {
        None
    }

    pub unsafe fn close_library(_handle: *mut c_void) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, size_of};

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
    fn missing_library_returns_graceful_empty_probe() {
        let missing_dir = std::env::temp_dir().join("nyxia-ffx-ffi-missing-dir-test");
        let _ = std::fs::remove_dir_all(&missing_dir);
        let (lib, probe) = probe_and_load_fidelityfx(&[missing_dir]);
        assert!(lib.is_none());
        assert!(probe.library_path.is_none());
        assert!(!probe.api_2x_symbols_loaded);
        assert!(!probe.legacy_fsr3_symbols_loaded);
        assert!(probe.sdk_versions.is_empty());
        assert!(probe.load_error.is_none());
    }

    #[test]
    fn invalid_non_dll_file_is_rejected_without_crashing() {
        let tmp = std::env::temp_dir().join("nyxia-ffx-ffi-invalid-dll-test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let fake_dll = tmp.join("amd_fidelityfx_vk_x64.dll");
        std::fs::write(&fake_dll, b"not a valid PE/ELF shared library").unwrap();

        let (lib, probe) = probe_and_load_fidelityfx(std::slice::from_ref(&tmp));
        assert!(lib.is_none());
        assert_eq!(probe.library_path.as_deref(), Some(fake_dll.as_path()));
        assert!(!probe.api_2x_symbols_loaded);
        assert!(!probe.legacy_fsr3_symbols_loaded);
        assert!(probe.load_error.is_some());

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
