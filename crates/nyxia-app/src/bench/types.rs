use anyhow::{Result, anyhow};
use serde::{Deserialize, Serialize};

use crate::upscale::{FrameCapMode, UpscalerBackend, UpscalerQuality};

/// Fixed output width for all 10 `nyxia-bench` pages.
pub const BENCH_WIDTH: u32 = 256;
/// Fixed output height for all 10 `nyxia-bench` pages.
pub const BENCH_HEIGHT: u32 = 256;
/// Default archive filename for the bundled capability bench.
pub const BENCH_SZVD_FILENAME: &str = "nyxia-bench.szvd";
/// Display title embedded in `MicrosoftGame.config`.
pub const BENCH_DISPLAY_TITLE: &str = "Nyxia Capability Bench";
/// Identity name embedded in `MicrosoftGame.config`.
pub const BENCH_IDENTITY_NAME: &str = "Nyxia.CapabilityBench";

/// The 10 benchmark pages inside `nyxia-bench.szvd`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BenchPage {
    Compute,
    Raster3d,
    Textures,
    Temporal,
    Io,
    BvhRt,
    DxilSm6,
    Fsr4Fg,
    XboxGdk,
    DxilSm66,
}

impl BenchPage {
    /// All 10 benchmark pages in canonical display order.
    pub const ALL: [Self; 10] = [
        Self::Compute,
        Self::Raster3d,
        Self::Textures,
        Self::Temporal,
        Self::Io,
        Self::BvhRt,
        Self::DxilSm6,
        Self::Fsr4Fg,
        Self::XboxGdk,
        Self::DxilSm66,
    ];

    /// Parse a CLI `--page` value.
    pub fn from_cli_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "compute" => Ok(Self::Compute),
            "raster3d" => Ok(Self::Raster3d),
            "textures" => Ok(Self::Textures),
            "temporal" => Ok(Self::Temporal),
            "io" => Ok(Self::Io),
            "bvh-rt" | "bvh_rt" => Ok(Self::BvhRt),
            "dxil-sm6" | "dxil_sm6" => Ok(Self::DxilSm6),
            "fsr4-fg" | "fsr4_fg" => Ok(Self::Fsr4Fg),
            "xbox-gdk" | "xbox_gdk" => Ok(Self::XboxGdk),
            "dxil-sm66" | "dxil_sm66" => Ok(Self::DxilSm66),
            other => Err(anyhow!(
                "unknown bench page '{other}' (expected compute|raster3d|textures|temporal|io|bvh-rt|dxil-sm6|fsr4-fg|xbox-gdk|dxil-sm66|all)"
            )),
        }
    }

    /// Canonical CLI / JSON identifier.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Compute => "compute",
            Self::Raster3d => "raster3d",
            Self::Textures => "textures",
            Self::Temporal => "temporal",
            Self::Io => "io",
            Self::BvhRt => "bvh-rt",
            Self::DxilSm6 => "dxil-sm6",
            Self::Fsr4Fg => "fsr4-fg",
            Self::XboxGdk => "xbox-gdk",
            Self::DxilSm66 => "dxil-sm66",
        }
    }

    /// Human-readable title for the page.
    #[must_use]
    pub const fn title(self) -> &'static str {
        match self {
            Self::Compute => "Compute & Wave/LDS Stress",
            Self::Raster3d => "3D Raster, Depth & Blending",
            Self::Textures => "Textures, Mipmaps & Samplers",
            Self::Temporal => "Temporal Upscaling & Motion Vectors",
            Self::Io => "Input, Audio & .szvd VFS",
            Self::BvhRt => "BVH Ray Tracing (GFX10.3)",
            Self::DxilSm6 => "DXIL SM 6.0+ -> SPIR-V 1.6",
            Self::Fsr4Fg => "FSR 4 Lanczos+RCAS & Frame Gen",
            Self::XboxGdk => "Xbox GDK, DirectStorage & XAudio2",
            Self::DxilSm66 => "DXIL SM 6.6 Bindless Heap & Loops",
        }
    }

    /// Compact pill label for the interactive viewport switcher.
    #[must_use]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::Compute => "1: Compute",
            Self::Raster3d => "2: 3D Raster",
            Self::Textures => "3: Textures",
            Self::Temporal => "4: Temporal",
            Self::Io => "5: I/O & Audio",
            Self::BvhRt => "6: BVH RT",
            Self::DxilSm6 => "7: DXIL SM6",
            Self::Fsr4Fg => "8: FSR 4 / FG",
            Self::XboxGdk => "9: Xbox GDK",
            Self::DxilSm66 => "10: SM 6.6",
        }
    }

    /// Bare PNG filename used for `--dump-dir` and CI goldens.
    #[must_use]
    pub const fn png_filename(self) -> &'static str {
        match self {
            Self::Compute => "bench_compute.png",
            Self::Raster3d => "bench_raster3d.png",
            Self::Textures => "bench_textures.png",
            Self::Temporal => "bench_temporal.png",
            Self::Io => "bench_io.png",
            Self::BvhRt => "bench_bvh_rt.png",
            Self::DxilSm6 => "bench_dxil_sm6.png",
            Self::Fsr4Fg => "bench_fsr4_fg.png",
            Self::XboxGdk => "bench_xbox_gdk.png",
            Self::DxilSm66 => "bench_dxil_sm66.png",
        }
    }

    /// Path of the compiled shader (`NYXS` or `DXIL`) inside `nyxia-bench.szvd`.
    #[must_use]
    pub const fn nyxs_path(self) -> &'static str {
        match self {
            Self::Compute => "shaders/bench_compute.nyxs",
            Self::Raster3d => "shaders/bench_raster3d.nyxs",
            Self::Textures => "shaders/bench_textures.nyxs",
            Self::Temporal => "shaders/bench_temporal.nyxs",
            Self::Io => "shaders/bench_io.nyxs",
            Self::BvhRt => "shaders/bench_bvh_rt.nyxs",
            Self::DxilSm6 => "shaders/bench_dxil_sm6.dxil",
            Self::Fsr4Fg => "shaders/bench_fsr4_fg.nyxs",
            Self::XboxGdk => "shaders/bench_xbox_gdk.nyxs",
            Self::DxilSm66 => "shaders/dxil_sm66.dxil",
        }
    }

    /// Return the next page (wrapping).
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Compute => Self::Raster3d,
            Self::Raster3d => Self::Textures,
            Self::Textures => Self::Temporal,
            Self::Temporal => Self::Io,
            Self::Io => Self::BvhRt,
            Self::BvhRt => Self::DxilSm6,
            Self::DxilSm6 => Self::Fsr4Fg,
            Self::Fsr4Fg => Self::XboxGdk,
            Self::XboxGdk => Self::DxilSm66,
            Self::DxilSm66 => Self::Compute,
        }
    }

    /// Return the previous page (wrapping).
    #[must_use]
    pub const fn prev(self) -> Self {
        match self {
            Self::Compute => Self::DxilSm66,
            Self::Raster3d => Self::Compute,
            Self::Textures => Self::Raster3d,
            Self::Temporal => Self::Textures,
            Self::Io => Self::Temporal,
            Self::BvhRt => Self::Io,
            Self::DxilSm6 => Self::BvhRt,
            Self::Fsr4Fg => Self::DxilSm6,
            Self::XboxGdk => Self::Fsr4Fg,
            Self::DxilSm66 => Self::XboxGdk,
        }
    }
}

/// GPU feature flags reported in [`BenchSuiteReport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchFeaturesReport {
    pub timeline_fences: bool,
    pub dynamic_rendering: bool,
    pub descriptor_buffers: bool,
    pub mesh_shaders: bool,
    pub placed_resources: bool,
    pub fsr4_tier: String,
}

/// Per-page result in [`BenchSuiteReport`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchPageReport {
    pub page: String,
    pub status: String,
    pub render_size: [u32; 2],
    pub display_size: [u32; 2],
    pub frames: u64,
    #[serde(default)]
    pub warmup_frames: u64,
    #[serde(default)]
    pub median_frame_ms: f64,
    #[serde(default)]
    pub p95_frame_ms: f64,
    pub avg_frame_ms: f64,
    pub uncapped_fps: f64,
    pub validation_errors: usize,
    pub readback_blake3: String,
    pub png_filename: Option<String>,
}

/// Privacy-safe structured report emitted by `--bench --json-report` and the
/// interactive "Run All 6 & Copy Hardware Report" workflow.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchSuiteReport {
    pub schema_version: u32,
    #[serde(default)]
    pub nyxia_version: String,
    pub os: String,
    pub arch: String,
    pub adapter_name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub api_version: String,
    pub driver_version: String,
    #[serde(default)]
    pub validation_requested: bool,
    #[serde(default)]
    pub validation_active: bool,
    pub features: BenchFeaturesReport,
    pub pages: Vec<BenchPageReport>,
}

impl BenchSuiteReport {
    /// Human-readable Vulkan validation status label for Markdown and UI reports.
    #[must_use]
    pub fn validation_status_label(&self) -> String {
        if self.validation_active {
            let total_errs: usize = self.pages.iter().map(|p| p.validation_errors).sum();
            format!("active ({total_errs} error(s))")
        } else if self.validation_requested {
            "inactive (VK_LAYER_KHRONOS_validation not installed)".to_string()
        } else {
            "disabled".to_string()
        }
    }

    /// Format a privacy-safe Markdown compatibility report suitable for
    /// pasting into `.github/ISSUE_TEMPLATE/hardware_report.yml`.
    #[must_use]
    pub fn to_markdown(&self) -> String {
        let all_pass = self
            .pages
            .iter()
            .all(|p| p.status == "PASS" && p.validation_errors == 0);
        let overall = if all_pass { "PASS" } else { "FAIL" };

        let mut md = String::new();
        md.push_str("### Nyxia Capability Bench — Hardware Compatibility Report\n\n");
        md.push_str(&format!("- **Overall:** `{overall}`\n"));
        if !self.nyxia_version.is_empty() {
            md.push_str(&format!("- **Nyxia Version:** `{}`\n", self.nyxia_version));
        }
        md.push_str(&format!(
            "- **OS / Arch:** `{}` / `{}`\n",
            self.os, self.arch
        ));
        md.push_str(&format!(
            "- **GPU Adapter:** `{}` (`0x{:04X}:0x{:04X}`)\n",
            self.adapter_name, self.vendor_id, self.device_id
        ));
        md.push_str(&format!(
            "- **Vulkan API / Driver:** `{}` / `{}`\n",
            self.api_version, self.driver_version
        ));
        md.push_str(&format!(
            "- **Validation:** `{}`\n",
            self.validation_status_label()
        ));
        md.push_str(&format!(
            "- **Features:** timeline_fences=`{}` · dynamic_rendering=`{}` · descriptor_buffers=`{}` · mesh_shaders=`{}` · placed_resources=`{}` · fsr4_tier=`{}`\n",
            self.features.timeline_fences,
            self.features.dynamic_rendering,
            self.features.descriptor_buffers,
            self.features.mesh_shaders,
            self.features.placed_resources,
            self.features.fsr4_tier,
        ));
        let warmup_frames = self
            .pages
            .iter()
            .map(|p| p.warmup_frames)
            .min()
            .unwrap_or(0);
        let is_smoke_one_frame = !self.pages.is_empty() && self.pages.iter().all(|p| p.frames == 1);
        if is_smoke_one_frame {
            md.push_str(&format!(
                "- **Warmup:** `{warmup_frames}` frame(s) *(1-frame run is a functional/determinism smoke check; use `--frames 100` for steady-state perf)*\n\n"
            ));
        } else {
            md.push_str(&format!("- **Warmup:** `{warmup_frames}` frame(s)\n\n"));
        }
        md.push_str("| Page | Status | Size | Frames | Median ms | P95 ms | FPS | Val Err | Readback BLAKE3 |\n");
        md.push_str("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |\n");
        for p in &self.pages {
            let short_hash = &p.readback_blake3[..p.readback_blake3.len().min(12)];
            let val_err_cell = if self.validation_active {
                p.validation_errors.to_string()
            } else {
                "N/A".to_string()
            };
            md.push_str(&format!(
                "| `{}` | {} | {}x{} | {} | {:.2} | {:.2} | {:.1} | {} | `{}` |\n",
                p.page,
                p.status,
                p.display_size[0],
                p.display_size[1],
                p.frames,
                p.median_frame_ms,
                p.p95_frame_ms,
                p.uncapped_fps,
                val_err_cell,
                short_hash,
            ));
        }
        md
    }
}

/// Shared live configuration for interactive `Nyxia Capability Bench` sessions.
#[derive(Debug, Clone)]
pub struct BenchSessionSettings {
    pub active_page: BenchPage,
    pub workload_level: u32,
    pub backend: UpscalerBackend,
    pub quality: UpscalerQuality,
    pub sharpness: f32,
    pub frame_cap: FrameCapMode,
}

impl Default for BenchSessionSettings {
    fn default() -> Self {
        Self {
            active_page: BenchPage::Compute,
            workload_level: 4,
            backend: UpscalerBackend::BuiltInTemporal,
            quality: UpscalerQuality::Quality,
            sharpness: 0.35,
            frame_cap: FrameCapMode::Fps60,
        }
    }
}
