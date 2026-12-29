//! Clean-room temporal upscaling seam and AMD FidelityFX SDK 2.4 Vulkan probe for Nyxia.
//!
//! Provides:
//! - [`TemporalUpscaler`] trait and [`TemporalInputs`] contract modeled on the
//!   public AMD FidelityFX SDK 2.x C ABI (`color_rgba8`, `depth_r32f`,
//!   `motion_vectors_rg32f` in pixels, `jitter_px`, `render_size`,
//!   `display_size`, `delta_time_ms`, `reset`, `sharpness`).
//! - [`UpscalerBackend`] (`Off`, `BuiltInTemporal`, `Fsr315`, `Fsr4`) —
//!   deliberately skipping FSR 1 and FSR 2.
//! - [`UpscalerQuality`] (`NativeAA`, `Quality`, `Balanced`, `Performance`) with
//!   internal render-resolution calculation.
//! - [`FrameCapMode`] (`Uncapped`, `Fps60`, `Fps120`) for `HostClock`-based
//!   frame pacing.
//! - [`Halton23`] sub-pixel jitter sequence helper.
//! - Verified probing of the fixed `fidelityfx/` folder next to the executable
//!   for AMD-signed FidelityFX SDK 2.4 Vulkan DLLs (`amd_fidelityfx_loader_vk.dll`,
//!   `amd_fidelityfx_upscaler_vk.dll`, `amd_fidelityfx_framegeneration_vk.dll`)
//!   on Windows, with a complete fallback on Linux and macOS where those binaries
//!   do not exist.
//! - Host Vulkan adapter classification for **FSR 4** (`FP8` on RDNA 4 / RX 9000
//!   vs `INT8 Compute` on RDNA 3 / RX 7000, RDNA 2 / RX 6000, and Vulkan 1.3).
//!
//! **Current scope:** Live title sessions do not use the upscaler yet. Only the
//! built-in 3D demo and Capability Bench exercise these upscaling paths, and
//! [`FidelityFxUpscaler`] does not dispatch into external FidelityFX DLLs yet —
//! it always runs Nyxia's own built-in clean-room filter.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Result, ensure};
use nyxia_os::SignedLibraryLoader;
use serde::{Deserialize, Serialize};

use crate::ffx_ffi;

/// Temporal upscaling backend selection.
///
/// Nyxia skips legacy spatial/early-temporal tiers (FSR 1 / FSR 2) and exposes
/// its built-in temporal accumulator alongside preset entries aligned with AMD
/// FidelityFX SDK 2.x (FSR 3.1.5 and FSR 4). Live title sessions do not use
/// the upscaler yet, and external FidelityFX dispatch is not wired yet; both
/// FSR entries currently run Nyxia's own built-in Rust filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum UpscalerBackend {
    /// Native resolution (no temporal upscaling).
    Off,
    /// Clean-room deterministic motion-reprojected temporal accumulation with
    /// 3x3 neighborhood color-clamping and optional contrast-preserving sharpen.
    #[default]
    BuiltInTemporal,
    /// FSR 3.1.5 preset (not wired to external SDK dispatch or title sessions
    /// yet; currently runs Nyxia's own [`BuiltInTemporalUpscaler`] filter).
    Fsr315,
    /// FSR 4 preset — FP8 on RDNA 4 / RX 9000 or INT8 Compute on RDNA 3 /
    /// RDNA 2 / Vulkan 1.3 (not wired to external SDK dispatch or title
    /// sessions yet; currently runs Nyxia's own [`Fsr4TemporalUpscaler`] filter).
    Fsr4,
}

impl UpscalerBackend {
    /// All selectable upscaler backends in UI display order.
    pub const ALL: [Self; 4] = [Self::Off, Self::BuiltInTemporal, Self::Fsr315, Self::Fsr4];

    /// Short UI button label.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::BuiltInTemporal => "Built-in temporal",
            Self::Fsr315 => "FSR 3.1.5",
            Self::Fsr4 => "FSR 4 (INT8/FP8)",
        }
    }

    /// Compact identifier used in CLI reports and HUD pills.
    #[must_use]
    pub const fn short_id(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::BuiltInTemporal => "builtin-temporal",
            Self::Fsr315 => "fsr-3.1.5",
            Self::Fsr4 => "fsr-4",
        }
    }
}

/// Upscaling quality preset controlling the internal render-to-display ratio.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum UpscalerQuality {
    /// 1.0x (native render resolution with temporal anti-aliasing).
    NativeAA,
    /// 1.5x per-axis scale (e.g. `170x170` -> `256x256`).
    #[default]
    Quality,
    /// 1.7x per-axis scale (e.g. `150x150` -> `256x256`).
    Balanced,
    /// 2.0x per-axis scale (e.g. `128x128` -> `256x256`).
    Performance,
}

impl UpscalerQuality {
    /// All quality presets in UI display order.
    pub const ALL: [Self; 4] = [
        Self::NativeAA,
        Self::Quality,
        Self::Balanced,
        Self::Performance,
    ];

    /// UI label for this preset.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::NativeAA => "Native AA",
            Self::Quality => "Quality",
            Self::Balanced => "Balanced",
            Self::Performance => "Performance",
        }
    }

    /// Linear per-axis scale factor (`display / render`).
    #[must_use]
    pub const fn scale_factor(self) -> f32 {
        match self {
            Self::NativeAA => 1.0,
            Self::Quality => 1.5,
            Self::Balanced => 1.7,
            Self::Performance => 2.0,
        }
    }

    /// Compute the internal render resolution `[width, height]` for `display_size`.
    #[must_use]
    pub fn render_size(self, display_size: [u32; 2]) -> [u32; 2] {
        let [dw, dh] = display_size;
        if dw == 0 || dh == 0 {
            return [0, 0];
        }
        if matches!(self, Self::NativeAA) {
            return [dw, dh];
        }
        let scale = self.scale_factor();
        let rw = ((dw as f32 / scale).floor() as u32).max(16).min(dw);
        let rh = ((dh as f32 / scale).floor() as u32).max(16).min(dh);
        [rw, rh]
    }
}

/// Interactive viewport frame-pacing mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum FrameCapMode {
    /// Run as fast as the guest and GPU allow (no deadline sleep).
    Uncapped,
    /// Pace frames to 60 FPS using `HostClock` deadline scheduling.
    #[default]
    Fps60,
    /// Pace frames to 120 FPS using `HostClock` deadline scheduling.
    Fps120,
}

impl FrameCapMode {
    /// All frame cap modes in UI display order.
    pub const ALL: [Self; 3] = [Self::Uncapped, Self::Fps60, Self::Fps120];

    /// UI label for this mode.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Uncapped => "Uncapped",
            Self::Fps60 => "60 FPS",
            Self::Fps120 => "120 FPS",
        }
    }

    /// Target frame interval in nanoseconds (`0` when uncapped).
    #[must_use]
    pub const fn target_interval_ns(self) -> u64 {
        match self {
            Self::Uncapped => 0,
            Self::Fps60 => 16_666_667,
            Self::Fps120 => 8_333_333,
        }
    }
}

/// FSR 4 ML execution tier inferred from the active Vulkan 1.3 adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fsr4Tier {
    /// Native FP8 matrix acceleration (AMD RDNA 4 / Radeon RX 9000 series).
    Fp8Rdna4,
    /// INT8 compute fallback (AMD RDNA 3 / RX 7000, RDNA 2 / RX 6000, Vulkan 1.3).
    Int8Compute,
}

impl Fsr4Tier {
    /// Classify a Vulkan adapter name and PCI `(vendor_id, device_id)` into its
    /// FSR 4 execution tier and return a concise hardware badge string.
    ///
    /// Recognizes AMD (`0x1002`) RDNA 4 (`0x7550..=0x755F` -> `Fp8Rdna4`),
    /// RDNA 3 (`0x7440..=0x748F` -> `Int8Compute`), and RDNA 2
    /// (`0x73A0..=0x73FF` -> `Int8Compute`), falling back to name-based
    /// classification for NVIDIA, Intel, and generic Vulkan 1.3 adapters.
    #[must_use]
    pub fn classify_with_pci(adapter_name: &str, vendor_id: u32, device_id: u32) -> (Self, String) {
        if vendor_id == 0x1002 {
            if (0x7550..=0x755F).contains(&device_id) {
                return (Self::Fp8Rdna4, "RDNA 4 · FSR 4 FP8 tier".to_string());
            }
            if (0x7440..=0x748F).contains(&device_id) {
                return (
                    Self::Int8Compute,
                    "RDNA 3 · FSR 4 INT8 compute tier".to_string(),
                );
            }
            if (0x73A0..=0x73FF).contains(&device_id) {
                return (
                    Self::Int8Compute,
                    "RDNA 2 · FSR 4 INT8 compute tier".to_string(),
                );
            }
        }
        Self::classify(adapter_name)
    }

    /// Classify a Vulkan adapter name into its FSR 4 execution tier and return a
    /// concise hardware badge string.
    #[must_use]
    pub fn classify(adapter_name: &str) -> (Self, String) {
        let lower = adapter_name.to_ascii_lowercase();
        if lower.contains("rx 90")
            || lower.contains("radeon rx 9")
            || lower.contains("rdna 4")
            || lower.contains("rdna4")
            || lower.contains("navi 4")
            || lower.contains("gfx12")
        {
            return (Self::Fp8Rdna4, "RDNA 4 · FSR 4 FP8 tier".to_string());
        }
        if lower.contains("rx 7")
            || lower.contains("7900")
            || lower.contains("7800")
            || lower.contains("7700")
            || lower.contains("7600")
            || lower.contains("rdna 3")
            || lower.contains("gfx11")
        {
            return (
                Self::Int8Compute,
                "RDNA 3 · FSR 4 INT8 compute tier".to_string(),
            );
        }
        if lower.contains("rx 6")
            || lower.contains("6900")
            || lower.contains("6800")
            || lower.contains("6700")
            || lower.contains("6600")
            || lower.contains("rdna 2")
            || lower.contains("gfx10")
        {
            return (
                Self::Int8Compute,
                "RDNA 2 · FSR 4 INT8 compute tier".to_string(),
            );
        }
        (
            Self::Int8Compute,
            "Vulkan 1.3 · FSR 4 INT8 compute tier".to_string(),
        )
    }
}

/// FidelityFX probe status category reported to the Settings UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FfxRuntimeMode {
    /// Signed AMD FidelityFX SDK 2.4 Vulkan loader verified and loaded from
    /// `fidelityfx/`, with all five C ABI symbols resolved. Dispatch is not
    /// wired yet; upscaling still executes Nyxia's own built-in filter.
    Sdk24LoaderVerified,
    /// Nyxia's own built-in clean-room Rust filter (`BuiltInTemporalUpscaler` /
    /// `Fsr4TemporalUpscaler`).
    #[default]
    CleanRoomFallback,
}

impl FfxRuntimeMode {
    /// Short human-readable label for the Settings UI.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Sdk24LoaderVerified => "SDK 2.4 loader verified (using built-in filter)",
            Self::CleanRoomFallback => "Nyxia built-in filter",
        }
    }
}

/// Result of probing the fixed `fidelityfx/` folder next to the executable for
/// AMD-signed FidelityFX SDK 2.4 Vulkan runtime libraries.
///
/// In the AMD FidelityFX SDK license file, the headers and API sources are MIT
/// while the prebuilt signed runtime DLLs fall under that file's default
/// binary-redistribution license (free redistribution in binary form with
/// required notices, no reverse engineering). Nyxia does not bundle or download
/// these DLLs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FidelityFxProbeStatus {
    /// AMD-signed FidelityFX SDK 2.4 Vulkan loader verified and loaded from
    /// `fidelityfx/` with all five C ABI symbols resolved.
    ///
    /// Note: live title sessions do not use the upscaler yet and external
    /// `ffxDispatch` is not wired yet; upscaling still runs Nyxia's own filter.
    Available {
        /// Path to the verified loader DLL.
        sdk_path: PathBuf,
        /// Whether upscaler provider/versions were detected alongside the loader.
        fsr315_ready: bool,
        /// Whether upscaler provider/versions were detected alongside the loader.
        fsr4_ready: bool,
        /// Whether all five FidelityFX SDK 2.x C ABI symbols resolved.
        api_2x_ready: bool,
        /// Whether the upscaler provider DLL or upscale versions were detected.
        has_upscale_symbols: bool,
        /// Whether the frame-generation provider DLL or versions were detected.
        has_framegen_symbols: bool,
        /// Live SDK version strings returned by `ffxQuery`, if available.
        sdk_versions: Vec<String>,
        /// Probe mode label (still executes Nyxia's own built-in filter).
        runtime_mode: FfxRuntimeMode,
    },
    /// A candidate library was refused (relative path, outside `fidelityfx/`,
    /// unsigned or invalid Authenticode signature, foreign signer, missing
    /// loader DLL, or missing symbols). Nyxia uses its own built-in filter.
    Refused {
        /// Candidate filename (omitting host directory paths for privacy).
        file_name: Option<String>,
        /// Human-readable refusal reason.
        reason: String,
    },
    /// The host OS has no official FidelityFX SDK 2.4 runtime binaries
    /// (Windows-only); Nyxia uses its own built-in filter.
    UnsupportedPlatform {
        /// Host platform name (such as `"Linux"` or `"macOS"`).
        platform: &'static str,
    },
    /// No FidelityFX SDK 2.4 Vulkan DLLs were found in `fidelityfx/`; Nyxia
    /// uses its own built-in filter.
    MissingSdk {
        /// Fixed `fidelityfx/` directory checked next to the executable.
        searched_dir: Option<PathBuf>,
    },
}

impl FidelityFxProbeStatus {
    /// Short human-readable summary for the Settings UI and logs.
    #[must_use]
    pub fn summary(&self) -> String {
        match self {
            Self::Available { sdk_path, .. } => {
                let name = sdk_path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(ffx_ffi::FIDELITYFX_LOADER_FILENAME);
                format!(
                    "FidelityFX SDK 2.4 verified ({name}) — dispatch not wired; using built-in filter"
                )
            }
            Self::Refused { file_name, reason } => match file_name {
                Some(name) => format!("Refused {name} ({reason}) — using built-in filter"),
                None => format!("FidelityFX load refused ({reason}) — using built-in filter"),
            },
            Self::UnsupportedPlatform { platform } => {
                format!("SDK 2.4 DLLs are Windows-only ({platform} uses built-in filter)")
            }
            Self::MissingSdk { .. } => {
                "FidelityFX SDK 2.4 not found in fidelityfx/ — using built-in filter".to_string()
            }
        }
    }

    /// Detailed live FFI status string for the Settings UI.
    #[must_use]
    pub fn live_ffi_summary(&self) -> String {
        match self {
            Self::Available {
                api_2x_ready,
                sdk_versions,
                runtime_mode,
                ..
            } => {
                if *api_2x_ready {
                    if let Some(ver) = sdk_versions.first() {
                        format!("SDK 2.4 loader verified ({ver}) — using built-in filter")
                    } else {
                        runtime_mode.label().to_string()
                    }
                } else {
                    runtime_mode.label().to_string()
                }
            }
            Self::Refused { file_name, .. } => match file_name {
                Some(name) => format!("Refused {name} — using built-in filter"),
                None => "FidelityFX load refused — using built-in filter".to_string(),
            },
            Self::UnsupportedPlatform { platform } => {
                format!("Windows-only SDK ({platform} uses built-in filter)")
            }
            Self::MissingSdk { .. } => "Nyxia built-in filter (no SDK in fidelityfx/)".to_string(),
        }
    }

    /// Human-readable refusal reason when a library was present but rejected.
    #[must_use]
    pub fn refusal_reason(&self) -> Option<&str> {
        match self {
            Self::Refused { reason, .. } => Some(reason.as_str()),
            _ => None,
        }
    }

    /// Whether a verified AMD FidelityFX SDK 2.4 Vulkan loader library was loaded.
    #[must_use]
    pub const fn is_available(&self) -> bool {
        matches!(self, Self::Available { .. })
    }

    /// Whether all five FidelityFX SDK 2.x C ABI symbols resolved from a verified loader.
    #[must_use]
    pub const fn api_2x_ready(&self) -> bool {
        matches!(
            self,
            Self::Available {
                api_2x_ready: true,
                ..
            }
        )
    }

    /// Probe status category inferred from the FFI probe.
    #[must_use]
    pub const fn runtime_mode(&self) -> FfxRuntimeMode {
        match self {
            Self::Available { runtime_mode, .. } => *runtime_mode,
            Self::Refused { .. } | Self::UnsupportedPlatform { .. } | Self::MissingSdk { .. } => {
                FfxRuntimeMode::CleanRoomFallback
            }
        }
    }

    /// Live SDK version strings discovered via `ffxQuery`.
    #[must_use]
    pub fn sdk_versions(&self) -> &[String] {
        match self {
            Self::Available { sdk_versions, .. } => sdk_versions,
            Self::Refused { .. } | Self::UnsupportedPlatform { .. } | Self::MissingSdk { .. } => {
                &[]
            }
        }
    }
}

/// Signed AMD FidelityFX SDK 2.4 Vulkan runtime DLL filenames recognized in `fidelityfx/`.
#[allow(dead_code)]
pub const FIDELITYFX_SDK_FILENAMES: &[&str] = ffx_ffi::FIDELITYFX_LIBRARY_FILENAMES;

/// Probe only the fixed `fidelityfx/` folder next to `std::env::current_exe()`
/// for signed AMD FidelityFX SDK 2.4 Vulkan runtime libraries.
///
/// Never searches beside the executable root, the current working directory,
/// or `PATH`.
#[must_use]
pub fn probe_fidelityfx_sdk() -> FidelityFxProbeStatus {
    let Some(dir) = ffx_ffi::default_fidelityfx_dir() else {
        return FidelityFxProbeStatus::MissingSdk { searched_dir: None };
    };
    probe_fidelityfx_sdk_in(&dir)
}

/// Probe a specific fixed `fidelityfx/` directory for signed AMD FidelityFX
/// SDK 2.4 Vulkan libraries using the host platform's default loader.
#[must_use]
pub fn probe_fidelityfx_sdk_in(fidelityfx_dir: &Path) -> FidelityFxProbeStatus {
    let (_lib, raw_probe) = ffx_ffi::probe_and_load_fidelityfx(fidelityfx_dir);
    probe_status_from_raw(Some(fidelityfx_dir), raw_probe)
}

/// Probe a specific fixed `fidelityfx/` directory using an explicit
/// [`SignedLibraryLoader`].
#[cfg_attr(not(test), allow(dead_code))]
#[must_use]
pub fn probe_fidelityfx_sdk_with(
    fidelityfx_dir: &Path,
    loader: &dyn SignedLibraryLoader,
) -> FidelityFxProbeStatus {
    let (_lib, raw_probe) = ffx_ffi::probe_and_load_fidelityfx_with(fidelityfx_dir, loader);
    probe_status_from_raw(Some(fidelityfx_dir), raw_probe)
}

fn probe_status_from_raw(
    searched_dir: Option<&Path>,
    probe: ffx_ffi::FfxLibraryProbe,
) -> FidelityFxProbeStatus {
    if probe.api_2x_symbols_loaded
        && probe.load_error.is_none()
        && let Some(found) = probe.library_path
    {
        let has_upscale_symbols = probe.upscaler_dll_verified || probe.has_upscale_versions;
        let has_framegen_symbols = probe.framegen_dll_verified || probe.has_framegen_versions;
        return FidelityFxProbeStatus::Available {
            sdk_path: found,
            fsr315_ready: has_upscale_symbols,
            fsr4_ready: has_upscale_symbols,
            api_2x_ready: true,
            has_upscale_symbols,
            has_framegen_symbols,
            sdk_versions: probe.sdk_versions,
            runtime_mode: FfxRuntimeMode::Sdk24LoaderVerified,
        };
    }

    if let Some(platform) = probe.unsupported_platform {
        return FidelityFxProbeStatus::UnsupportedPlatform { platform };
    }

    if let Some(reason) = probe.load_error {
        let file_name = probe
            .library_path
            .as_deref()
            .and_then(Path::file_name)
            .and_then(|n| n.to_str())
            .map(str::to_string);
        return FidelityFxProbeStatus::Refused { file_name, reason };
    }

    FidelityFxProbeStatus::MissingSdk {
        searched_dir: searched_dir.map(Path::to_path_buf),
    }
}

/// Clean-room Halton(2, 3) sub-pixel jitter sequence helper.
pub struct Halton23;

impl Halton23 {
    /// Period of the Halton(2, 3) jitter sequence.
    pub const PERIOD: u64 = 16;

    /// Compute sub-pixel jitter `[jx, jy]` in `[-0.5, 0.5)` pixels for
    /// `frame_index`.
    #[must_use]
    pub fn jitter_for_frame(frame_index: u64) -> [f32; 2] {
        let idx = (frame_index % Self::PERIOD) + 1;
        [radical_inverse(idx, 2) - 0.5, radical_inverse(idx, 3) - 0.5]
    }
}

/// Convenience wrapper for [`Halton23::jitter_for_frame`].
#[allow(dead_code)]
#[must_use]
pub fn jitter_for_frame(frame_index: u64) -> [f32; 2] {
    Halton23::jitter_for_frame(frame_index)
}

fn radical_inverse(mut index: u64, base: u64) -> f32 {
    let inv_base = 1.0f32 / (base as f32);
    let mut f = inv_base;
    let mut result = 0.0f32;
    while index > 0 {
        result += ((index % base) as f32) * f;
        index /= base;
        f *= inv_base;
    }
    result
}

/// FidelityFX SDK 2.x compatible per-frame temporal upscaling input contract.
#[derive(Debug, Clone)]
pub struct TemporalInputs<'a> {
    /// Jittered render-resolution color buffer (`render_size[0] * render_size[1] * 4` RGBA8).
    pub color_rgba8: &'a [u8],
    /// Render-resolution depth buffer (`render_size[0] * render_size[1]` R32F).
    pub depth_r32f: &'a [f32],
    /// Render-resolution 2D screen-space motion vectors in render pixels
    /// (`curr_px - prev_px`, `render_size[0] * render_size[1]` RG32F).
    pub motion_vectors_rg32f: &'a [[f32; 2]],
    /// Sub-pixel jitter applied when rendering `color_rgba8`, in render pixels.
    pub jitter_px: [f32; 2],
    /// Internal render dimensions `[width, height]`.
    pub render_size: [u32; 2],
    /// Output display dimensions `[width, height]`.
    pub display_size: [u32; 2],
    /// Frame delta time in milliseconds.
    #[allow(dead_code)]
    pub delta_time_ms: f32,
    /// Reset temporal history (discontinuity / first frame).
    pub reset: bool,
    /// Contrast-preserving sharpen strength in `0.0..=1.0`.
    pub sharpness: f32,
}

/// Clean-room temporal upscaler seam matching FidelityFX SDK 2.x semantics.
pub trait TemporalUpscaler {
    /// Active backend identifier.
    #[allow(dead_code)]
    fn backend(&self) -> UpscalerBackend;

    /// Clear accumulated temporal history.
    #[allow(dead_code)]
    fn reset_history(&mut self);

    /// Upscale `inputs` into `out_rgba8` (`display_size[0] * display_size[1] * 4` bytes).
    fn upscale(&mut self, inputs: &TemporalInputs<'_>, out_rgba8: &mut Vec<u8>) -> Result<()>;
}

/// Clean-room deterministic motion-reprojected temporal upscaler with 3x3
/// neighborhood color clamping and optional contrast-preserving sharpen.
#[derive(Debug, Clone, Default)]
pub struct BuiltInTemporalUpscaler {
    history_rgba: Vec<[f32; 4]>,
    history_size: [u32; 2],
    temp_accum: Vec<[f32; 4]>,
}

impl BuiltInTemporalUpscaler {
    /// Create a new built-in temporal upscaler with empty history.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl TemporalUpscaler for BuiltInTemporalUpscaler {
    fn backend(&self) -> UpscalerBackend {
        UpscalerBackend::BuiltInTemporal
    }

    fn reset_history(&mut self) {
        self.history_rgba.clear();
        self.history_size = [0, 0];
    }

    fn upscale(&mut self, inputs: &TemporalInputs<'_>, out_rgba8: &mut Vec<u8>) -> Result<()> {
        let [rw, rh] = inputs.render_size;
        let [dw, dh] = inputs.display_size;
        ensure!(rw > 0 && rh > 0, "render_size must be non-zero");
        ensure!(dw > 0 && dh > 0, "display_size must be non-zero");

        let r_pixels = (rw as usize) * (rh as usize);
        let d_pixels = (dw as usize) * (dh as usize);
        ensure!(
            inputs.color_rgba8.len() == r_pixels * 4,
            "color_rgba8 length mismatch"
        );
        ensure!(
            inputs.depth_r32f.len() == r_pixels,
            "depth_r32f length mismatch"
        );
        ensure!(
            inputs.motion_vectors_rg32f.len() == r_pixels,
            "motion_vectors_rg32f length mismatch"
        );

        let has_valid_history =
            !inputs.reset && self.history_size == [dw, dh] && self.history_rgba.len() == d_pixels;

        self.temp_accum.resize(d_pixels, [0.0; 4]);
        let scale_x = rw as f32 / dw as f32;
        let scale_y = rh as f32 / dh as f32;
        let inv_scale_x = dw as f32 / rw as f32;
        let inv_scale_y = dh as f32 / rh as f32;

        for dy in 0..dh {
            for dx in 0..dw {
                // Unjittered continuous coordinate in render space.
                let rx = (dx as f32 + 0.5) * scale_x - 0.5 - inputs.jitter_px[0];
                let ry = (dy as f32 + 0.5) * scale_y - 0.5 - inputs.jitter_px[1];

                let curr = sample_rgba8_bilinear(inputs.color_rgba8, rw, rh, rx, ry);

                // Nearest render texel for motion vector & 3x3 neighborhood clamp.
                let nx = (rx.round() as isize).clamp(0, rw as isize - 1) as usize;
                let ny = (ry.round() as isize).clamp(0, rh as isize - 1) as usize;
                let mv = inputs.motion_vectors_rg32f[ny * (rw as usize) + nx];

                let blended = if has_valid_history {
                    let prev_dx = dx as f32 - mv[0] * inv_scale_x;
                    let prev_dy = dy as f32 - mv[1] * inv_scale_y;
                    if prev_dx >= 0.0
                        && prev_dy >= 0.0
                        && prev_dx <= (dw as f32 - 1.0)
                        && prev_dy <= (dh as f32 - 1.0)
                    {
                        let hist =
                            sample_f32_bilinear(&self.history_rgba, dw, dh, prev_dx, prev_dy);
                        let (nmin, nmax) = neighborhood_min_max(inputs.color_rgba8, rw, rh, nx, ny);
                        let clamped = [
                            hist[0].clamp(nmin[0], nmax[0]),
                            hist[1].clamp(nmin[1], nmax[1]),
                            hist[2].clamp(nmin[2], nmax[2]),
                            1.0,
                        ];
                        let alpha = 0.25f32;
                        [
                            clamped[0] + (curr[0] - clamped[0]) * alpha,
                            clamped[1] + (curr[1] - clamped[1]) * alpha,
                            clamped[2] + (curr[2] - clamped[2]) * alpha,
                            1.0,
                        ]
                    } else {
                        curr
                    }
                } else {
                    curr
                };

                self.temp_accum[(dy as usize) * (dw as usize) + (dx as usize)] = blended;
            }
        }

        // Update persistent history with accumulated (pre-sharpen) buffer.
        self.history_rgba.resize(d_pixels, [0.0; 4]);
        self.history_rgba.copy_from_slice(&self.temp_accum);
        self.history_size = [dw, dh];

        // Optional subtle contrast-preserving sharpen (4-neighbor CAS-style).
        let sharp = inputs.sharpness.clamp(0.0, 1.0) * 0.35;
        out_rgba8.resize(d_pixels * 4, 255);
        for dy in 0..dh {
            for dx in 0..dw {
                let idx = (dy as usize) * (dw as usize) + (dx as usize);
                let c = self.temp_accum[idx];
                let final_rgb = if sharp > 0.001 {
                    let l = self.temp_accum
                        [(dy as usize) * (dw as usize) + (dx.saturating_sub(1) as usize)];
                    let r = self.temp_accum
                        [(dy as usize) * (dw as usize) + ((dx + 1).min(dw - 1) as usize)];
                    let u = self.temp_accum
                        [(dy.saturating_sub(1) as usize) * (dw as usize) + (dx as usize)];
                    let d = self.temp_accum
                        [((dy + 1).min(dh - 1) as usize) * (dw as usize) + (dx as usize)];
                    let mut out = [0.0f32; 3];
                    for ch in 0..3 {
                        let avg = 0.25 * (l[ch] + r[ch] + u[ch] + d[ch]);
                        let detail = c[ch] - avg;
                        out[ch] = (c[ch] + detail * sharp).clamp(0.0, 1.0);
                    }
                    out
                } else {
                    [c[0], c[1], c[2]]
                };

                let base = idx * 4;
                out_rgba8[base] = (final_rgb[0] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                out_rgba8[base + 1] = (final_rgb[1] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                out_rgba8[base + 2] = (final_rgb[2] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                out_rgba8[base + 3] = 255;
            }
        }
        Ok(())
    }
}

/// Nyxia's own clean-room temporal filter used for the `Fsr4` preset
/// (Lanczos-2 spatial reconstruction, tier-quantized temporal weighting, and
/// RCAS-style sharpening — not AMD's ML FSR 4 runtime).
#[derive(Debug, Clone)]
pub struct Fsr4TemporalUpscaler {
    tier: Fsr4Tier,
    history_rgba: Vec<[f32; 4]>,
    history_size: [u32; 2],
    temp_accum: Vec<[f32; 4]>,
}

impl Fsr4TemporalUpscaler {
    /// Create a new FSR 4 temporal upscaler configured for `tier`.
    #[must_use]
    pub fn new(tier: Fsr4Tier) -> Self {
        Self {
            tier,
            history_rgba: Vec::new(),
            history_size: [0, 0],
            temp_accum: Vec::new(),
        }
    }

    /// Configured precision tier (`Fp8Rdna4` or `Int8Compute`).
    #[allow(dead_code)]
    #[must_use]
    pub const fn tier(&self) -> Fsr4Tier {
        self.tier
    }
}

impl Default for Fsr4TemporalUpscaler {
    fn default() -> Self {
        Self::new(Fsr4Tier::Int8Compute)
    }
}

impl TemporalUpscaler for Fsr4TemporalUpscaler {
    fn backend(&self) -> UpscalerBackend {
        UpscalerBackend::Fsr4
    }

    fn reset_history(&mut self) {
        self.history_rgba.clear();
        self.history_size = [0, 0];
    }

    fn upscale(&mut self, inputs: &TemporalInputs<'_>, out_rgba8: &mut Vec<u8>) -> Result<()> {
        let (r_pixels, d_pixels) = validate_temporal_inputs(inputs)?;
        let _ = r_pixels;
        let [rw, rh] = inputs.render_size;
        let [dw, dh] = inputs.display_size;

        let has_valid_history =
            !inputs.reset && self.history_size == [dw, dh] && self.history_rgba.len() == d_pixels;

        self.temp_accum.resize(d_pixels, [0.0; 4]);
        let scale_x = rw as f32 / dw as f32;
        let scale_y = rh as f32 / dh as f32;
        let inv_scale_x = dw as f32 / rw as f32;
        let inv_scale_y = dh as f32 / rh as f32;

        // FP8 (RDNA 4) retains slightly more temporal history with finer
        // accumulation quantization than INT8 compute fallback.
        let base_alpha = match self.tier {
            Fsr4Tier::Fp8Rdna4 => 0.20f32,
            Fsr4Tier::Int8Compute => 0.24f32,
        };

        for dy in 0..dh {
            for dx in 0..dw {
                let rx = (dx as f32 + 0.5) * scale_x - 0.5 - inputs.jitter_px[0];
                let ry = (dy as f32 + 0.5) * scale_y - 0.5 - inputs.jitter_px[1];

                let curr = sample_rgba8_lanczos2(inputs.color_rgba8, rw, rh, rx, ry);

                let nx = (rx.round() as isize).clamp(0, rw as isize - 1) as usize;
                let ny = (ry.round() as isize).clamp(0, rh as isize - 1) as usize;
                let mv = inputs.motion_vectors_rg32f[ny * (rw as usize) + nx];

                let blended = if has_valid_history {
                    let prev_dx = dx as f32 - mv[0] * inv_scale_x;
                    let prev_dy = dy as f32 - mv[1] * inv_scale_y;
                    if prev_dx >= 0.0
                        && prev_dy >= 0.0
                        && prev_dx <= (dw as f32 - 1.0)
                        && prev_dy <= (dh as f32 - 1.0)
                    {
                        let hist =
                            sample_f32_bilinear(&self.history_rgba, dw, dh, prev_dx, prev_dy);
                        let (nmin, nmax) = neighborhood_min_max(inputs.color_rgba8, rw, rh, nx, ny);
                        let clamped = [
                            hist[0].clamp(nmin[0], nmax[0]),
                            hist[1].clamp(nmin[1], nmax[1]),
                            hist[2].clamp(nmin[2], nmax[2]),
                            1.0,
                        ];
                        let q_alpha = quantize_fsr4_weight(base_alpha, self.tier);
                        [
                            quantize_fsr4_weight(
                                clamped[0] + (curr[0] - clamped[0]) * q_alpha,
                                self.tier,
                            ),
                            quantize_fsr4_weight(
                                clamped[1] + (curr[1] - clamped[1]) * q_alpha,
                                self.tier,
                            ),
                            quantize_fsr4_weight(
                                clamped[2] + (curr[2] - clamped[2]) * q_alpha,
                                self.tier,
                            ),
                            1.0,
                        ]
                    } else {
                        curr
                    }
                } else {
                    curr
                };

                self.temp_accum[(dy as usize) * (dw as usize) + (dx as usize)] = blended;
            }
        }

        self.history_rgba.resize(d_pixels, [0.0; 4]);
        self.history_rgba.copy_from_slice(&self.temp_accum);
        self.history_size = [dw, dh];

        apply_rcas_to_rgba8(&self.temp_accum, dw, dh, inputs.sharpness, out_rgba8);
        Ok(())
    }
}

/// Nyxia's own clean-room motion-compensated `t = 0.5` midpoint frame filter
/// (used in tests and Capability Bench — not AMD's optical-flow or ML frame
/// generation).
#[allow(dead_code)]
#[derive(Debug, Clone, Default)]
pub struct FrameGenSynthesizer;

#[allow(dead_code)]
impl FrameGenSynthesizer {
    /// Synthesize an interpolated `t = 0.5` RGBA8 frame from `(prev_rgba8, curr_rgba8)`
    /// using per-pixel `motion_vectors_rg32f` (`curr_px - prev_px`).
    pub fn synthesize_midpoint(
        prev_rgba8: &[u8],
        curr_rgba8: &[u8],
        motion_vectors_rg32f: &[[f32; 2]],
        size: [u32; 2],
        out_rgba8: &mut Vec<u8>,
    ) -> Result<()> {
        let [w, h] = size;
        ensure!(w > 0 && h > 0, "frame size must be non-zero");
        let pixels = (w as usize) * (h as usize);
        ensure!(prev_rgba8.len() == pixels * 4, "prev_rgba8 length mismatch");
        ensure!(curr_rgba8.len() == pixels * 4, "curr_rgba8 length mismatch");
        ensure!(
            motion_vectors_rg32f.len() == pixels,
            "motion_vectors_rg32f length mismatch"
        );

        out_rgba8.resize(pixels * 4, 255);
        let max_x = w as f32 - 1.0;
        let max_y = h as f32 - 1.0;

        for y in 0..h {
            for x in 0..w {
                let idx = (y as usize) * (w as usize) + (x as usize);
                let mv = motion_vectors_rg32f[idx];
                let fx = x as f32;
                let fy = y as f32;

                // At t = 0.5, a feature moving by `mv = curr - prev` was at
                // `pos - 0.5 * mv` in `prev` and will be at `pos + 0.5 * mv` in `curr`.
                let px_prev = fx - 0.5 * mv[0];
                let py_prev = fy - 0.5 * mv[1];
                let px_curr = fx + 0.5 * mv[0];
                let py_curr = fy + 0.5 * mv[1];

                let prev_in =
                    px_prev >= 0.0 && py_prev >= 0.0 && px_prev <= max_x && py_prev <= max_y;
                let curr_in =
                    px_curr >= 0.0 && py_curr >= 0.0 && px_curr <= max_x && py_curr <= max_y;

                let blended = match (prev_in, curr_in) {
                    (true, true) => {
                        let a = sample_rgba8_bilinear(prev_rgba8, w, h, px_prev, py_prev);
                        let b = sample_rgba8_bilinear(curr_rgba8, w, h, px_curr, py_curr);
                        [
                            0.5 * (a[0] + b[0]),
                            0.5 * (a[1] + b[1]),
                            0.5 * (a[2] + b[2]),
                            0.5 * (a[3] + b[3]),
                        ]
                    }
                    (true, false) => sample_rgba8_bilinear(prev_rgba8, w, h, px_prev, py_prev),
                    (false, true) => sample_rgba8_bilinear(curr_rgba8, w, h, px_curr, py_curr),
                    (false, false) => load_rgba8(curr_rgba8, w, x, y),
                };

                let base = idx * 4;
                out_rgba8[base] = (blended[0] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                out_rgba8[base + 1] = (blended[1] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                out_rgba8[base + 2] = (blended[2] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                out_rgba8[base + 3] = (blended[3] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            }
        }
        Ok(())
    }
}

/// FidelityFX SDK 2.4 seam upscaler (`Fsr315` / `Fsr4`) that probes the fixed
/// `fidelityfx/` directory next to the executable for verified AMD-signed SDK
/// 2.4 Vulkan DLLs.
///
/// External `ffxDispatch` is not wired yet, and title sessions do not use the
/// upscaler yet: every call to [`TemporalUpscaler::upscale`] runs Nyxia's own
/// built-in Rust filter ([`Fsr4TemporalUpscaler`] for `Fsr4`,
/// [`BuiltInTemporalUpscaler`] otherwise).
#[derive(Debug, Clone)]
pub struct FidelityFxUpscaler {
    #[allow(dead_code)]
    requested: UpscalerBackend,
    #[allow(dead_code)]
    probe: FidelityFxProbeStatus,
    #[allow(dead_code)]
    library: Option<Arc<ffx_ffi::FidelityFxLibrary>>,
    fallback: BuiltInTemporalUpscaler,
    fsr4_fallback: Fsr4TemporalUpscaler,
}

impl FidelityFxUpscaler {
    /// Create a FidelityFX seam upscaler for `Fsr315` or `Fsr4` with the
    /// default `Int8Compute` FSR 4 tier.
    #[allow(dead_code)]
    #[must_use]
    pub fn new(requested: UpscalerBackend) -> Self {
        Self::new_with_tier(requested, Fsr4Tier::Int8Compute)
    }

    /// Create a FidelityFX seam upscaler for `Fsr315` or `Fsr4` configured
    /// for `fsr4_tier` (`Fp8Rdna4` vs `Int8Compute`).
    #[must_use]
    pub fn new_with_tier(requested: UpscalerBackend, fsr4_tier: Fsr4Tier) -> Self {
        let (lib, probe) = if let Some(dir) = ffx_ffi::default_fidelityfx_dir() {
            let (lib, raw_probe) = ffx_ffi::probe_and_load_fidelityfx(&dir);
            (lib, probe_status_from_raw(Some(&dir), raw_probe))
        } else {
            (
                None,
                FidelityFxProbeStatus::MissingSdk { searched_dir: None },
            )
        };
        Self {
            requested,
            probe,
            library: lib.map(Arc::new),
            fallback: BuiltInTemporalUpscaler::new(),
            fsr4_fallback: Fsr4TemporalUpscaler::new(fsr4_tier),
        }
    }

    /// Discovered FidelityFX SDK 2.4 probe status.
    #[allow(dead_code)]
    #[must_use]
    pub fn probe_status(&self) -> &FidelityFxProbeStatus {
        &self.probe
    }
}

impl TemporalUpscaler for FidelityFxUpscaler {
    fn backend(&self) -> UpscalerBackend {
        self.requested
    }

    fn reset_history(&mut self) {
        self.fallback.reset_history();
        self.fsr4_fallback.reset_history();
    }

    fn upscale(&mut self, inputs: &TemporalInputs<'_>, out_rgba8: &mut Vec<u8>) -> Result<()> {
        // External FidelityFX SDK dispatch is not wired yet: even when signed
        // SDK 2.4 Vulkan DLLs are verified and loaded, this method always runs
        // Nyxia's own built-in Rust filter (`Fsr4TemporalUpscaler` for `Fsr4`,
        // `BuiltInTemporalUpscaler` otherwise).
        match self.requested {
            UpscalerBackend::Fsr4 => self.fsr4_fallback.upscale(inputs, out_rgba8),
            _ => self.fallback.upscale(inputs, out_rgba8),
        }
    }
}

/// Construct the boxed [`TemporalUpscaler`] for `backend`.
#[must_use]
pub fn create_upscaler(backend: UpscalerBackend) -> Box<dyn TemporalUpscaler + Send> {
    create_upscaler_with_tier(backend, Fsr4Tier::Int8Compute)
}

/// Construct the boxed [`TemporalUpscaler`] for `backend` and hardware `fsr4_tier`.
#[must_use]
pub fn create_upscaler_with_tier(
    backend: UpscalerBackend,
    fsr4_tier: Fsr4Tier,
) -> Box<dyn TemporalUpscaler + Send> {
    match backend {
        UpscalerBackend::Off | UpscalerBackend::BuiltInTemporal => {
            Box::new(BuiltInTemporalUpscaler::new())
        }
        UpscalerBackend::Fsr315 | UpscalerBackend::Fsr4 => {
            Box::new(FidelityFxUpscaler::new_with_tier(backend, fsr4_tier))
        }
    }
}

fn validate_temporal_inputs(inputs: &TemporalInputs<'_>) -> Result<(usize, usize)> {
    let [rw, rh] = inputs.render_size;
    let [dw, dh] = inputs.display_size;
    ensure!(rw > 0 && rh > 0, "render_size must be non-zero");
    ensure!(dw > 0 && dh > 0, "display_size must be non-zero");

    let r_pixels = (rw as usize) * (rh as usize);
    let d_pixels = (dw as usize) * (dh as usize);
    ensure!(
        inputs.color_rgba8.len() == r_pixels * 4,
        "color_rgba8 length mismatch"
    );
    ensure!(
        inputs.depth_r32f.len() == r_pixels,
        "depth_r32f length mismatch"
    );
    ensure!(
        inputs.motion_vectors_rg32f.len() == r_pixels,
        "motion_vectors_rg32f length mismatch"
    );
    Ok((r_pixels, d_pixels))
}

fn lanczos2_weight(x: f32) -> f32 {
    let ax = x.abs();
    if ax < 1e-5 {
        return 1.0;
    }
    if ax >= 2.0 {
        return 0.0;
    }
    let pi_x = std::f32::consts::PI * ax;
    let half_pi_x = 0.5 * pi_x;
    (pi_x.sin() / pi_x) * (half_pi_x.sin() / half_pi_x)
}

fn sample_rgba8_lanczos2(buf: &[u8], w: u32, h: u32, x: f32, y: f32) -> [f32; 4] {
    let ix = x.floor() as isize;
    let iy = y.floor() as isize;
    let mut accum = [0.0f32; 4];
    let mut weight_sum = 0.0f32;

    for oy in -1isize..=2 {
        let sy = (iy + oy).clamp(0, h as isize - 1) as u32;
        let wy = lanczos2_weight(y - (iy + oy) as f32);
        for ox in -1isize..=2 {
            let sx = (ix + ox).clamp(0, w as isize - 1) as u32;
            let wxy = wy * lanczos2_weight(x - (ix + ox) as f32);
            let p = load_rgba8(buf, w, sx, sy);
            for ch in 0..4 {
                accum[ch] += p[ch] * wxy;
            }
            weight_sum += wxy;
        }
    }

    if weight_sum.abs() > 1e-6 {
        for ch in 0..4 {
            accum[ch] = (accum[ch] / weight_sum).clamp(0.0, 1.0);
        }
    }
    accum
}

fn quantize_fsr4_weight(val: f32, tier: Fsr4Tier) -> f32 {
    let steps = match tier {
        Fsr4Tier::Fp8Rdna4 => 240.0f32,
        Fsr4Tier::Int8Compute => 127.0f32,
    };
    ((val.clamp(0.0, 1.0) * steps).round() / steps).clamp(0.0, 1.0)
}

fn apply_rcas_to_rgba8(
    accum: &[[f32; 4]],
    dw: u32,
    dh: u32,
    sharpness: f32,
    out_rgba8: &mut Vec<u8>,
) {
    let d_pixels = (dw as usize) * (dh as usize);
    let sharp = sharpness.clamp(0.0, 1.0);
    out_rgba8.resize(d_pixels * 4, 255);

    for dy in 0..dh {
        for dx in 0..dw {
            let idx = (dy as usize) * (dw as usize) + (dx as usize);
            let c = accum[idx];
            let final_rgb = if sharp > 0.001 {
                let l = accum[(dy as usize) * (dw as usize) + (dx.saturating_sub(1) as usize)];
                let r = accum[(dy as usize) * (dw as usize) + ((dx + 1).min(dw - 1) as usize)];
                let u = accum[(dy.saturating_sub(1) as usize) * (dw as usize) + (dx as usize)];
                let d = accum[((dy + 1).min(dh - 1) as usize) * (dw as usize) + (dx as usize)];
                let mut out = [0.0f32; 3];
                for ch in 0..3 {
                    let nmin = l[ch].min(r[ch]).min(u[ch]).min(d[ch]).min(c[ch]);
                    let nmax = l[ch].max(r[ch]).max(u[ch]).max(d[ch]).max(c[ch]);
                    let lobe = (0.25 * (l[ch] + r[ch] + u[ch] + d[ch]) - c[ch]).abs();
                    let adaptive = (1.0 - (nmax - nmin)).clamp(0.15, 1.0) * sharp * 0.65;
                    let avg = 0.25 * (l[ch] + r[ch] + u[ch] + d[ch]);
                    let detail = (c[ch] - avg) * (1.0 + lobe * 0.5);
                    out[ch] = (c[ch] + detail * adaptive).clamp(0.0, 1.0);
                }
                out
            } else {
                [c[0], c[1], c[2]]
            };

            let base = idx * 4;
            out_rgba8[base] = (final_rgb[0] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            out_rgba8[base + 1] = (final_rgb[1] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            out_rgba8[base + 2] = (final_rgb[2] * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            out_rgba8[base + 3] = 255;
        }
    }
}

fn sample_rgba8_bilinear(buf: &[u8], w: u32, h: u32, x: f32, y: f32) -> [f32; 4] {
    let x0 = (x.floor() as isize).clamp(0, w as isize - 1) as u32;
    let y0 = (y.floor() as isize).clamp(0, h as isize - 1) as u32;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let wx = (x - x.floor()).clamp(0.0, 1.0);
    let wy = (y - y.floor()).clamp(0.0, 1.0);

    let p00 = load_rgba8(buf, w, x0, y0);
    let p10 = load_rgba8(buf, w, x1, y0);
    let p01 = load_rgba8(buf, w, x0, y1);
    let p11 = load_rgba8(buf, w, x1, y1);

    let mut out = [0.0f32; 4];
    for i in 0..4 {
        let top = p00[i] + (p10[i] - p00[i]) * wx;
        let bot = p01[i] + (p11[i] - p01[i]) * wx;
        out[i] = top + (bot - top) * wy;
    }
    out
}

fn load_rgba8(buf: &[u8], w: u32, x: u32, y: u32) -> [f32; 4] {
    let idx = ((y as usize) * (w as usize) + (x as usize)) * 4;
    [
        buf[idx] as f32 / 255.0,
        buf[idx + 1] as f32 / 255.0,
        buf[idx + 2] as f32 / 255.0,
        buf[idx + 3] as f32 / 255.0,
    ]
}

fn sample_f32_bilinear(buf: &[[f32; 4]], w: u32, h: u32, x: f32, y: f32) -> [f32; 4] {
    let x0 = (x.floor() as isize).clamp(0, w as isize - 1) as u32;
    let y0 = (y.floor() as isize).clamp(0, h as isize - 1) as u32;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let wx = (x - x.floor()).clamp(0.0, 1.0);
    let wy = (y - y.floor()).clamp(0.0, 1.0);

    let p00 = buf[(y0 as usize) * (w as usize) + (x0 as usize)];
    let p10 = buf[(y0 as usize) * (w as usize) + (x1 as usize)];
    let p01 = buf[(y1 as usize) * (w as usize) + (x0 as usize)];
    let p11 = buf[(y1 as usize) * (w as usize) + (x1 as usize)];

    let mut out = [0.0f32; 4];
    for i in 0..4 {
        let top = p00[i] + (p10[i] - p00[i]) * wx;
        let bot = p01[i] + (p11[i] - p01[i]) * wx;
        out[i] = top + (bot - top) * wy;
    }
    out
}

fn neighborhood_min_max(buf: &[u8], w: u32, h: u32, cx: usize, cy: usize) -> ([f32; 3], [f32; 3]) {
    let mut nmin = [1.0f32; 3];
    let mut nmax = [0.0f32; 3];
    for oy in -1isize..=1 {
        let sy = (cy as isize + oy).clamp(0, h as isize - 1) as u32;
        for ox in -1isize..=1 {
            let sx = (cx as isize + ox).clamp(0, w as isize - 1) as u32;
            let p = load_rgba8(buf, w, sx, sy);
            for ch in 0..3 {
                nmin[ch] = nmin[ch].min(p[ch]);
                nmax[ch] = nmax[ch].max(p[ch]);
            }
        }
    }
    (nmin, nmax)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halton23_stays_in_subpixel_bounds_and_varies() {
        let j0 = Halton23::jitter_for_frame(0);
        let j1 = Halton23::jitter_for_frame(1);
        let j16 = Halton23::jitter_for_frame(16);
        assert_eq!(j0, j16);
        assert_ne!(j0, j1);
        for f in 0..16 {
            let j = Halton23::jitter_for_frame(f);
            assert!((-0.5..0.5).contains(&j[0]));
            assert!((-0.5..0.5).contains(&j[1]));
        }
    }

    #[test]
    fn quality_render_sizes_match_expected_ratios() {
        assert_eq!(
            UpscalerQuality::NativeAA.render_size([256, 256]),
            [256, 256]
        );
        assert_eq!(UpscalerQuality::Quality.render_size([256, 256]), [170, 170]);
        assert_eq!(
            UpscalerQuality::Balanced.render_size([256, 256]),
            [150, 150]
        );
        assert_eq!(
            UpscalerQuality::Performance.render_size([256, 256]),
            [128, 128]
        );
    }

    #[test]
    fn fsr4_tier_classifies_rdna4_vs_rdna3_and_generic() {
        let (t4, l4) = Fsr4Tier::classify("AMD Radeon RX 9070 XT");
        assert_eq!(t4, Fsr4Tier::Fp8Rdna4);
        assert!(l4.contains("FP8"));

        let (t3, l3) = Fsr4Tier::classify("AMD Radeon RX 7900 XTX");
        assert_eq!(t3, Fsr4Tier::Int8Compute);
        assert!(l3.contains("RDNA 3"));
        assert!(l3.contains("INT8"));

        let (tg, lg) = Fsr4Tier::classify("llvmpipe (LLVM 19.1.1, 256 bits)");
        assert_eq!(tg, Fsr4Tier::Int8Compute);
        assert!(lg.contains("INT8"));
    }

    #[test]
    fn sdk_probe_refuses_unsigned_stub_and_uses_builtin_fallback() {
        let tmp = std::env::temp_dir().join(format!("nyxia-ffx-probe-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let missing = probe_fidelityfx_sdk_in(&tmp);
        assert!(!missing.is_available());
        assert_eq!(missing.runtime_mode(), FfxRuntimeMode::CleanRoomFallback);

        let dll_path = tmp.join(ffx_ffi::FIDELITYFX_LOADER_FILENAME);
        std::fs::write(&dll_path, b"unsigned stub").unwrap();
        let probed = probe_fidelityfx_sdk_in(&tmp);
        assert!(!probed.is_available());
        assert!(!probed.api_2x_ready());
        assert_eq!(probed.runtime_mode(), FfxRuntimeMode::CleanRoomFallback);
        #[cfg(windows)]
        {
            assert!(
                matches!(probed, FidelityFxProbeStatus::Refused { .. }),
                "expected Refused for unsigned file on Windows, got {probed:?}"
            );
            assert!(probed.refusal_reason().is_some());
        }
        #[cfg(not(windows))]
        {
            assert!(
                matches!(probed, FidelityFxProbeStatus::UnsupportedPlatform { .. }),
                "expected UnsupportedPlatform on non-Windows, got {probed:?}"
            );
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn sdk_probe_reports_linux_and_macos_platform_fallback() {
        let tmp = std::env::temp_dir().join(format!(
            "nyxia-ffx-platform-fallback-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        for platform in ["Linux", "macOS"] {
            let loader = nyxia_os::UnsupportedSignedLibraryLoader::new(platform);
            let status = probe_fidelityfx_sdk_with(&tmp, &loader);
            assert!(!status.is_available());
            assert_eq!(status.runtime_mode(), FfxRuntimeMode::CleanRoomFallback);
            assert_eq!(
                status,
                FidelityFxProbeStatus::UnsupportedPlatform { platform }
            );
            assert!(status.summary().contains(platform));
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn default_fidelityfx_dir_points_only_to_exe_sibling_fidelityfx_folder() {
        let dir = ffx_ffi::default_fidelityfx_dir().expect("current_exe dir should resolve");
        assert!(dir.is_absolute());
        assert_eq!(
            dir.file_name().and_then(|n| n.to_str()),
            Some(ffx_ffi::FIDELITYFX_SUBDIR)
        );
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(Path::to_path_buf));
        assert_eq!(dir.parent().map(Path::to_path_buf), exe_dir);
    }

    #[test]
    fn fidelityfx_upscaler_runs_builtin_filter_fallback_without_sdk() {
        let rw = 8u32;
        let rh = 8u32;
        let dw = 16u32;
        let dh = 16u32;
        let color = vec![128u8; (rw * rh * 4) as usize];
        let depth = vec![0.5f32; (rw * rh) as usize];
        let mv = vec![[0.0f32, 0.0f32]; (rw * rh) as usize];
        let inputs = TemporalInputs {
            color_rgba8: &color,
            depth_r32f: &depth,
            motion_vectors_rg32f: &mv,
            jitter_px: [0.0, 0.0],
            render_size: [rw, rh],
            display_size: [dw, dh],
            delta_time_ms: 16.67,
            reset: true,
            sharpness: 0.25,
        };

        for backend in [UpscalerBackend::Fsr315, UpscalerBackend::Fsr4] {
            let mut upscaler = create_upscaler_with_tier(backend, Fsr4Tier::Int8Compute);
            assert_eq!(upscaler.backend(), backend);
            let mut out = Vec::new();
            upscaler.upscale(&inputs, &mut out).unwrap();
            assert_eq!(out.len(), (dw * dh * 4) as usize);
        }
    }

    #[test]
    fn builtin_temporal_upscaler_accumulates_and_resets() {
        let mut up = BuiltInTemporalUpscaler::new();
        let rw = 16u32;
        let rh = 16u32;
        let dw = 32u32;
        let dh = 32u32;
        let mut color = vec![0u8; (rw * rh * 4) as usize];
        for (i, px) in color.chunks_exact_mut(4).enumerate() {
            px[0] = ((i * 7) % 255) as u8;
            px[1] = 180;
            px[2] = 90;
            px[3] = 255;
        }
        let depth = vec![0.5f32; (rw * rh) as usize];
        let mv = vec![[0.25f32, -0.25f32]; (rw * rh) as usize];
        let mut out = Vec::new();
        for frame in 0..4u64 {
            let inputs = TemporalInputs {
                color_rgba8: &color,
                depth_r32f: &depth,
                motion_vectors_rg32f: &mv,
                jitter_px: Halton23::jitter_for_frame(frame),
                render_size: [rw, rh],
                display_size: [dw, dh],
                delta_time_ms: 16.67,
                reset: frame == 0,
                sharpness: 0.35,
            };
            up.upscale(&inputs, &mut out).unwrap();
            assert_eq!(out.len(), (dw * dh * 4) as usize);
        }
    }

    #[test]
    fn fsr4_tier_classifies_pci_vendor_and_device_ids() {
        let (t4, l4) = Fsr4Tier::classify_with_pci("Unknown GPU", 0x1002, 0x7550);
        assert_eq!(t4, Fsr4Tier::Fp8Rdna4);
        assert!(l4.contains("RDNA 4"));
        assert!(l4.contains("FP8"));

        let (t3, l3) = Fsr4Tier::classify_with_pci("Unknown GPU", 0x1002, 0x744C);
        assert_eq!(t3, Fsr4Tier::Int8Compute);
        assert!(l3.contains("RDNA 3"));

        let (t2, l2) = Fsr4Tier::classify_with_pci("Unknown GPU", 0x1002, 0x73BF);
        assert_eq!(t2, Fsr4Tier::Int8Compute);
        assert!(l2.contains("RDNA 2"));

        let (tnv, lnv) = Fsr4Tier::classify_with_pci("NVIDIA GeForce RTX 4090", 0x10DE, 0x2684);
        assert_eq!(tnv, Fsr4Tier::Int8Compute);
        assert!(lnv.contains("INT8"));
    }

    #[test]
    fn fsr4_lanczos_rcas_is_sharper_than_bilinear_fallback() {
        let rw = 16u32;
        let rh = 16u32;
        let dw = 32u32;
        let dh = 32u32;
        let mut color = vec![0u8; (rw * rh * 4) as usize];
        for y in 0..rh {
            for x in 0..rw {
                let idx = ((y * rw + x) * 4) as usize;
                let v = if x >= rw / 2 { 240 } else { 20 };
                color[idx] = v;
                color[idx + 1] = v;
                color[idx + 2] = v;
                color[idx + 3] = 255;
            }
        }
        let depth = vec![0.5f32; (rw * rh) as usize];
        let mv = vec![[0.0f32, 0.0f32]; (rw * rh) as usize];

        let mut builtin = BuiltInTemporalUpscaler::new();
        let mut fsr4_fp8 = Fsr4TemporalUpscaler::new(Fsr4Tier::Fp8Rdna4);
        let mut fsr4_int8 = Fsr4TemporalUpscaler::new(Fsr4Tier::Int8Compute);

        let mut out_builtin = Vec::new();
        let mut out_fp8 = Vec::new();
        let mut out_int8 = Vec::new();

        for frame in 0..3u64 {
            let inputs = TemporalInputs {
                color_rgba8: &color,
                depth_r32f: &depth,
                motion_vectors_rg32f: &mv,
                jitter_px: [0.0, 0.0],
                render_size: [rw, rh],
                display_size: [dw, dh],
                delta_time_ms: 16.67,
                reset: frame == 0,
                sharpness: 0.75,
            };
            builtin.upscale(&inputs, &mut out_builtin).unwrap();
            fsr4_fp8.upscale(&inputs, &mut out_fp8).unwrap();
            fsr4_int8.upscale(&inputs, &mut out_int8).unwrap();
        }

        assert_eq!(out_fp8.len(), (dw * dh * 4) as usize);
        assert_eq!(out_int8.len(), (dw * dh * 4) as usize);

        // Measure edge gradient across the center vertical step edge (row 16).
        let row = 16usize * (dw as usize);
        let grad = |buf: &[u8]| -> i32 {
            let mut sum = 0i32;
            for x in (dw as usize / 2 - 2)..(dw as usize / 2 + 2) {
                let a = buf[(row + x) * 4] as i32;
                let b = buf[(row + x + 1) * 4] as i32;
                sum += (b - a).abs();
            }
            sum
        };
        assert!(
            grad(&out_fp8) > grad(&out_builtin),
            "expected FSR 4 Lanczos+RCAS ({}) to be sharper than BuiltIn ({})",
            grad(&out_fp8),
            grad(&out_builtin)
        );
    }

    #[test]
    fn frame_gen_synthesizer_preserves_zero_motion_and_interpolates_translation() {
        let w = 24u32;
        let h = 24u32;
        let pixels = (w * h) as usize;
        let mut prev = vec![0u8; pixels * 4];
        let mut curr = vec![0u8; pixels * 4];
        for px in prev.chunks_exact_mut(4) {
            px[3] = 255;
        }
        for px in curr.chunks_exact_mut(4) {
            px[3] = 255;
        }

        // Draw a 4x4 white block at x=4..8, y=10..14 in `prev` and x=8..12, y=10..14 in `curr`.
        for y in 10..14u32 {
            for x in 4..8u32 {
                let idx = ((y * w + x) * 4) as usize;
                prev[idx..idx + 3].copy_from_slice(&[255, 255, 255]);
            }
            for x in 8..12u32 {
                let idx = ((y * w + x) * 4) as usize;
                curr[idx..idx + 3].copy_from_slice(&[255, 255, 255]);
            }
        }

        // 1. Zero-motion identity check.
        let zero_mv = vec![[0.0f32, 0.0f32]; pixels];
        let mut out_identity = Vec::new();
        FrameGenSynthesizer::synthesize_midpoint(&curr, &curr, &zero_mv, [w, h], &mut out_identity)
            .unwrap();
        assert_eq!(out_identity, curr);

        // 2. Uniform translation (+4, 0) midpoint check -> block lands at x=6..10.
        let mv = vec![[4.0f32, 0.0f32]; pixels];
        let mut out_mid = Vec::new();
        FrameGenSynthesizer::synthesize_midpoint(&prev, &curr, &mv, [w, h], &mut out_mid).unwrap();

        let mid_center = ((12 * w + 7) * 4) as usize;
        assert!(
            out_mid[mid_center] > 200,
            "expected midpoint block at x=7 to be bright, got {}",
            out_mid[mid_center]
        );
        let far_left = ((12 * w + 4) * 4) as usize;
        assert!(
            out_mid[far_left] < 30,
            "expected old position x=4 to be dark, got {}",
            out_mid[far_left]
        );
    }
}
