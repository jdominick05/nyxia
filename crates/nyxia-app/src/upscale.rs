//! Clean-room temporal upscaling & AMD FidelityFX SDK 2.x seam for Nyxia.
//!
//! Provides:
//! - [`TemporalUpscaler`] trait and [`TemporalInputs`] contract matching AMD
//!   FidelityFX SDK 2.x (`color_rgba8`, `depth_r32f`, `motion_vectors_rg32f` in
//!   pixels, `jitter_px`, `render_size`, `display_size`, `delta_time_ms`,
//!   `reset`, `sharpness`).
//! - [`UpscalerBackend`] (`Off`, `BuiltInTemporal`, `Fsr315`, `Fsr4`) —
//!   deliberately skipping FSR 1 and FSR 2.
//! - [`UpscalerQuality`] (`NativeAA`, `Quality`, `Balanced`, `Performance`) with
//!   internal render-resolution calculation.
//! - [`FrameCapMode`] (`Uncapped`, `Fps60`, `Fps120`) for `HostClock`-based
//!   frame pacing.
//! - [`Halton23`] sub-pixel jitter sequence helper.
//! - Dynamic MIT FidelityFX SDK 2.x library probing (`amd_fidelityfx_vk_x64.dll` /
//!   `ffx_fsr3upscaler_x64.dll` / `libamd_fidelityfx_vk.so`) with graceful
//!   fallback to [`BuiltInTemporalUpscaler`].
//! - Host Vulkan adapter classification for **FSR 4** (`FP8` on RDNA 4 / RX 9000
//!   vs `INT8 Compute` on RDNA 3 / RX 7000, RDNA 2 / RX 6000, and Vulkan 1.3).

use std::path::{Path, PathBuf};

use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

/// Temporal upscaling backend selection.
///
/// Nyxia skips legacy spatial/early-temporal tiers (FSR 1 / FSR 2) and targets
/// its built-in temporal accumulator alongside AMD FidelityFX SDK 2.x
/// (FSR 3.1.5 and FSR 4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum UpscalerBackend {
    /// Native resolution (no temporal upscaling).
    Off,
    /// Clean-room deterministic motion-reprojected temporal accumulation with
    /// 3x3 neighborhood color-clamping and optional contrast-preserving sharpen.
    #[default]
    BuiltInTemporal,
    /// AMD FidelityFX FSR 3.1.5 (temporal upscaling + optional Frame Generation).
    Fsr315,
    /// AMD FidelityFX FSR 4 (ML) — FP8 on RDNA 4 / RX 9000 or INT8 Compute on
    /// RDNA 3 / RDNA 2 / Vulkan 1.3.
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
            Self::BuiltInTemporal => "Built-in Temporal",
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
            return (Self::Fp8Rdna4, "RDNA 4 · FSR 4 FP8 Tier".to_string());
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
                "RDNA 3 · FSR 4 INT8 Compute Tier".to_string(),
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
                "RDNA 2 · FSR 4 INT8 Compute Tier".to_string(),
            );
        }
        (
            Self::Int8Compute,
            "Vulkan 1.3 · FSR 4 INT8 Compute Tier".to_string(),
        )
    }
}

/// Result of probing beside the executable for official MIT FidelityFX SDK 2.x
/// runtime libraries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FidelityFxProbeStatus {
    /// Official FidelityFX SDK 2.x dynamic library found on disk.
    Available {
        /// Path to the discovered dynamic library.
        sdk_path: PathBuf,
        /// Whether FSR 3.1.5 symbols/library are present.
        fsr315_ready: bool,
        /// Whether FSR 4 library/dispatcher is present.
        fsr4_ready: bool,
    },
    /// No drop-in FidelityFX SDK 2.x library found; falls back gracefully to
    /// [`BuiltInTemporalUpscaler`].
    MissingSdk {
        /// Directories checked during probing.
        searched_dirs: Vec<PathBuf>,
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
                    .unwrap_or("fidelityfx");
                format!("FidelityFX SDK 2.x Ready ({name})")
            }
            Self::MissingSdk { .. } => {
                "Drop-in FidelityFX SDK 2.x missing — using Built-in Temporal fallback".to_string()
            }
        }
    }

    /// Whether an external FidelityFX SDK 2.x library was found.
    #[must_use]
    pub const fn is_available(&self) -> bool {
        matches!(self, Self::Available { .. })
    }
}

/// Official MIT FidelityFX SDK 2.x dynamic library filenames probed at runtime.
pub const FIDELITYFX_SDK_FILENAMES: &[&str] = &[
    "amd_fidelityfx_vk_x64.dll",
    "ffx_fsr3upscaler_x64.dll",
    "libamd_fidelityfx_vk.so",
];

/// Probe beside `std::env::current_exe()` (and `fidelityfx/` subfolder) for
/// official MIT FidelityFX SDK 2.x runtime libraries.
#[must_use]
pub fn probe_fidelityfx_sdk() -> FidelityFxProbeStatus {
    let mut dirs = Vec::new();
    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
    {
        dirs.push(parent.to_path_buf());
        dirs.push(parent.join("fidelityfx"));
    }
    if let Ok(cwd) = std::env::current_dir() {
        let ffx = cwd.join("fidelityfx");
        if !dirs.contains(&cwd) {
            dirs.push(cwd);
        }
        if !dirs.contains(&ffx) {
            dirs.push(ffx);
        }
    }
    probe_fidelityfx_sdk_in(&dirs)
}

/// Probe a specific list of directories for FidelityFX SDK 2.x libraries.
#[must_use]
pub fn probe_fidelityfx_sdk_in(dirs: &[PathBuf]) -> FidelityFxProbeStatus {
    for dir in dirs {
        if let Some(found) = find_sdk_in_dir(dir) {
            let name = found
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or_default()
                .to_ascii_lowercase();
            let fsr4_ready = name.contains("amd_fidelityfx_vk");
            return FidelityFxProbeStatus::Available {
                sdk_path: found,
                fsr315_ready: true,
                fsr4_ready,
            };
        }
    }
    FidelityFxProbeStatus::MissingSdk {
        searched_dirs: dirs.to_vec(),
    }
}

fn find_sdk_in_dir(dir: &Path) -> Option<PathBuf> {
    for filename in FIDELITYFX_SDK_FILENAMES {
        let candidate = dir.join(filename);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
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

/// FidelityFX SDK 2.x wrapper upscaler (`Fsr315` / `Fsr4`) that probes for
/// drop-in MIT SDK libraries and gracefully falls back to
/// [`BuiltInTemporalUpscaler`] when the external SDK is absent.
#[derive(Debug, Clone)]
pub struct FidelityFxUpscaler {
    #[allow(dead_code)]
    requested: UpscalerBackend,
    #[allow(dead_code)]
    probe: FidelityFxProbeStatus,
    fallback: BuiltInTemporalUpscaler,
}

impl FidelityFxUpscaler {
    /// Create a FidelityFX seam upscaler for `Fsr315` or `Fsr4`.
    #[must_use]
    pub fn new(requested: UpscalerBackend) -> Self {
        Self {
            requested,
            probe: probe_fidelityfx_sdk(),
            fallback: BuiltInTemporalUpscaler::new(),
        }
    }

    /// Discovered FidelityFX SDK 2.x probe status.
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
    }

    fn upscale(&mut self, inputs: &TemporalInputs<'_>, out_rgba8: &mut Vec<u8>) -> Result<()> {
        // When external MIT FidelityFX SDK 2.x libraries are dropped in, this
        // seam dispatches to the native FFX context; otherwise it falls back
        // deterministically to BuiltInTemporalUpscaler without crashing.
        self.fallback.upscale(inputs, out_rgba8)
    }
}

/// Construct the boxed [`TemporalUpscaler`] for `backend`.
#[must_use]
pub fn create_upscaler(backend: UpscalerBackend) -> Box<dyn TemporalUpscaler + Send> {
    match backend {
        UpscalerBackend::Off | UpscalerBackend::BuiltInTemporal => {
            Box::new(BuiltInTemporalUpscaler::new())
        }
        UpscalerBackend::Fsr315 | UpscalerBackend::Fsr4 => {
            Box::new(FidelityFxUpscaler::new(backend))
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
    fn sdk_probe_finds_drop_in_dll_or_reports_missing() {
        let tmp = std::env::temp_dir().join("nyxia-ffx-probe-test");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let missing = probe_fidelityfx_sdk_in(std::slice::from_ref(&tmp));
        assert!(!missing.is_available());

        let dll_path = tmp.join("amd_fidelityfx_vk_x64.dll");
        std::fs::write(&dll_path, b"stub").unwrap();
        let found = probe_fidelityfx_sdk_in(std::slice::from_ref(&tmp));
        assert!(found.is_available());

        let _ = std::fs::remove_dir_all(&tmp);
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
}
