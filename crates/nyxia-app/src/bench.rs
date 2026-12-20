//! Bundled 10-page clean-room `nyxia-bench.szvd` capability bench, headless
//! CLI runner, and privacy-safe hardware compatibility report generator.

use nyxia_hle::{nyxia_guest_fn, nyxia_guest_fn_ptr};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context as AnyhowContext, Result, anyhow, ensure};
use gantry_host::context::{Context as GantryContext, validation_errors};
use gantry_host::vkhost::VkHost;
use gantry_host_api::HostGpu;
use gantry_host_api::command::{
    Barrier, BufferCopy, BufferRange, CommandListKind, DispatchArgs, RootConstants, RootDescriptor,
    SubmitDesc,
};
use gantry_host_api::handle::{ComputePipelineId, RootSignatureId};
use gantry_host_api::pipeline::{
    ComputePipelineDesc, RootParameter, RootSignatureDesc, ShaderCode, ShaderDesc, ShaderStage,
};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass, ResourceState};
use nyxia_d3d12::dxbc::DXBC_MAGIC;
use nyxia_d3d12::dxil::{DXIL_MAGIC, LLVM_BITCODE_MAGIC, compile_dxil_to_spirv};
use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
use nyxia_d3d12::shader::{
    NyxsInput, NyxsInputKind, NyxsRootShape, NyxsSgprBinding, NyxsShaderPackage, ShaderCache,
};
use nyxia_d3d12::{FrameSink, PresentedFrame};
use nyxia_hle::KernelContext;
use nyxia_hle::dstorage::{
    DSTORAGE_REQUEST_DESTINATION_MEMORY, DSTORAGE_REQUEST_SOURCE_FILE, DStorageConfiguration,
    DStorageDestination, DStorageDestinationMemory, DStorageQueueDesc, DStorageRequest,
    DStorageRequestOptions, DStorageSource, DStorageSourceFile, IDStorageFactoryVtbl,
    IDStorageFileVtbl, IDStorageQueueVtbl, IDStorageStatusArrayVtbl,
};
use nyxia_hle::gdk::{
    S_OK, XAsyncBlock, XSYSTEM_DEVICE_TYPE_XBOX_SERIES_X, XTaskQueueDispatchMode, XTaskQueueHandle,
    XTaskQueuePort, XUserHandle, win64_xasync_wait, win64_xgame_runtime_initialize,
    win64_xsystem_get_device_type, win64_xtask_queue_close_handle, win64_xtask_queue_create,
    win64_xtask_queue_dispatch, win64_xuser_add_async, win64_xuser_add_result,
    win64_xuser_close_handle, win64_xuser_get_gamertag,
};
use nyxia_hle::pe::ImportSymbol;
use nyxia_hle::xaudio2::{
    IXAudio2MasteringVoiceVtbl, IXAudio2SourceVoiceVtbl, IXAudio2Vtbl, WAVE_FORMAT_PCM,
    WaveFormatEx, XAudio2Buffer,
};
use nyxia_os::{
    GamepadState, HostAudio, RingBufferAudio, VirtualInput, default_clock, default_memory,
};
use nyxia_vfs::{LayeredVfs, SzvdOptions, SzvdReader, SzvdWriter, TitleVfs};
use serde::{Deserialize, Serialize};

use crate::gpu_upscale::{GpuUpscaleParams, GpuUpscalePipelines};
use crate::headless_png::encode_rgba_png;
use crate::library::encode_hex;
use crate::runtime::{RuntimeState, build_homebrew_guest_pe};
use crate::upscale::{FrameCapMode, Fsr4Tier, Halton23, UpscalerBackend, UpscalerQuality};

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

const NULL_SOFFSET: u32 = gfx10_spv::gfx10::NULL as u32;
const LITERAL: u32 = 255;
const S_ENDPGM: u32 = 0xBF81_0000;
const S_BARRIER: u32 = 0xBF8A_0000;
const S_WAITCNT_ZERO: u32 = 0xBF8C_0000;

const F_ZERO: u32 = 128;
const F_HALF: u32 = 240;
const F_ONE: u32 = 242;
const F_NEG_ONE: u32 = 243;
const F_TWO: u32 = 244;

#[inline]
const fn vgpr(n: u32) -> u32 {
    256 + n
}

#[inline]
const fn inline_u32(val: u32) -> u32 {
    128 + val
}

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

const fn vop2(op: u32, vdst: u32, vsrc1: u32, src0: u32) -> u32 {
    (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

const fn vopc(op: u32, vsrc1: u32, src0: u32) -> u32 {
    0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0
}

const fn sop2(op: u32, sdst: u32, ssrc1: u32, ssrc0: u32) -> u32 {
    0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
}

const fn sopp(op: u32, simm16: i16) -> u32 {
    0xBF80_0000 | (op << 16) | ((simm16 as u16) as u32)
}

const fn ds_write_b32(vaddr: u32, vdata: u32, offset0: u8) -> [u32; 2] {
    let w0 = 0xD800_0000 | (0x00D << 18) | (offset0 as u32);
    let w1 = ((vdata & 0xFF) << 8) | (vaddr & 0xFF);
    [w0, w1]
}

const fn ds_read_b32(vdst: u32, vaddr: u32, offset0: u8) -> [u32; 2] {
    let w0 = 0xD800_0000 | (0x036 << 18) | (offset0 as u32);
    let w1 = ((vdst & 0xFF) << 24) | (vaddr & 0xFF);
    [w0, w1]
}

const fn mubuf(opcode: u32, vdata: u32, vaddr: u32, srsrc_base: u32, offen: bool) -> [u32; 2] {
    let w0 = 0xE000_0000 | (opcode << 18) | if offen { 1 << 12 } else { 0 };
    let w1 = (NULL_SOFFSET << 24) | ((srsrc_base / 4) << 16) | (vdata << 8) | vaddr;
    [w0, w1]
}

const fn mubuf_off(opcode: u32, vdata: u32, vaddr: u32, srsrc_base: u32, offset: u32) -> [u32; 2] {
    let w0 = 0xE000_0000 | (opcode << 18) | (offset & 0x0FFF);
    let w1 = (NULL_SOFFSET << 24) | ((srsrc_base / 4) << 16) | (vdata << 8) | vaddr;
    [w0, w1]
}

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

// ============================================================================
// Clean-room GFX10.3 NYXS shader builders (6 pages)
// ============================================================================

/// Helper: compute pixel coordinates `(v2=x, v3=y)` clamped to `(s0-1, s1-1)`
/// and byte offset `v4 = (y * s0 + x) * 4` for `256x256` or arbitrary `(s0, s1)`.
fn emit_compute_coords(w: &mut Vec<u32>) {
    // v2 = x = (s4 << 3) | v0; v3 = y = (s5 << 3) | v1
    w.push(vop1(0x01, 2, 4)); // v_mov_b32 v2, s4 (GroupId X)
    w.push(vop2(0x1A, 2, 2, inline_u32(3))); // v_lshlrev_b32 v2, 3, v2
    w.push(vop2(0x1C, 2, 2, vgpr(0))); // v_or_b32 v2, v0, v2

    w.push(vop1(0x01, 3, 5)); // v_mov_b32 v3, s5 (GroupId Y)
    w.push(vop2(0x1A, 3, 3, inline_u32(3)));
    w.push(vop2(0x1C, 3, 3, vgpr(1)));

    // Clamp to s0-1 / s1-1
    w.push(vop1(0x01, 40, inline_u32(1)));
    w.push(vop2(0x26, 40, 40, 0)); // v40 = s0 - 1
    w.push(vop2(0x13, 2, 2, vgpr(40)));
    w.push(vop1(0x01, 40, inline_u32(1)));
    w.push(vop2(0x26, 40, 40, 1)); // v40 = s1 - 1
    w.push(vop2(0x13, 3, 3, vgpr(40)));

    // v4 = (y * s0 + x) * 4
    w.push(vop1(0x06, 4, vgpr(3)));
    w.push(vop1(0x06, 5, 0));
    w.push(vop2(0x08, 4, 4, vgpr(5)));
    w.push(vop1(0x06, 5, vgpr(2)));
    w.push(vop2(0x03, 4, 4, vgpr(5)));
    w.push(vop1(0x07, 4, vgpr(4)));
    w.push(vop2(0x1A, 4, 4, inline_u32(2)));
}

/// Helper: pack `(v20=r, v21=g, v22=b)` in `0.0..=1.0` into `v23` RGBA8 and store to `u0` (`s[8:11]`).
fn emit_pack_and_store_rgba8(w: &mut Vec<u32>) {
    // Clamp each channel to [0, 1] via v_max_f32(..., 0.0) and v_min_f32(..., 1.0)
    for reg in [20u32, 21, 22] {
        w.push(vop2(0x10, reg, reg, F_ZERO)); // v_max_f32
        w.push(vop2(0x0F, reg, reg, F_ONE)); // v_min_f32
    }
    w.push(vop1(0x01, 40, LITERAL));
    w.push(255.0f32.to_bits());
    for (src, dst) in [(20u32, 24u32), (21, 25), (22, 26)] {
        w.push(vop2(0x08, dst, src, vgpr(40)));
        w.push(vop1(0x07, dst, vgpr(dst))); // v_cvt_u32_f32
    }
    w.push(vop2(0x1A, 25, 25, inline_u32(8)));
    w.push(vop2(0x1A, 26, 26, inline_u32(16)));
    w.push(vop2(0x1C, 23, 24, vgpr(25)));
    w.push(vop2(0x1C, 23, 23, vgpr(26)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0xFF00_0000);
    w.push(vop2(0x1C, 23, 23, vgpr(40)));

    w.extend(mubuf(0x1C, 23, 4, 8, true)); // buffer_store_dword v23, v4, s[8:11], 0 offen
    w.push(S_WAITCNT_ZERO);
    w.push(S_ENDPGM);
}

fn standard_bench_nyxs(
    code: &[u32],
    lds_dwords: u32,
    extra_uavs: usize,
    with_srv: bool,
) -> Vec<u8> {
    let mut root_shapes = vec![NyxsRootShape::Constants(4), NyxsRootShape::Descriptor];
    for _ in 0..extra_uavs {
        root_shapes.push(NyxsRootShape::Descriptor);
    }
    if with_srv {
        root_shapes.push(NyxsRootShape::Descriptor);
    }

    let mut sgpr_bindings = vec![
        (0, NyxsSgprBinding::Constant { field: 0, dword: 0 }),
        (1, NyxsSgprBinding::Constant { field: 0, dword: 1 }),
        (2, NyxsSgprBinding::Constant { field: 0, dword: 2 }),
        (3, NyxsSgprBinding::Constant { field: 0, dword: 3 }),
        (8, NyxsSgprBinding::Descriptor { field: 1, dword: 0 }),
        (9, NyxsSgprBinding::Descriptor { field: 1, dword: 1 }),
        (10, NyxsSgprBinding::Descriptor { field: 1, dword: 2 }),
        (11, NyxsSgprBinding::Descriptor { field: 1, dword: 3 }),
    ];
    let mut next_field = 2usize;
    let mut next_sgpr = 12u8;
    for _ in 0..extra_uavs {
        for dw in 0..4u8 {
            sgpr_bindings.push((
                next_sgpr + dw,
                NyxsSgprBinding::Descriptor {
                    field: next_field,
                    dword: u32::from(dw),
                },
            ));
        }
        next_field += 1;
        next_sgpr += 4;
    }
    if with_srv {
        for dw in 0..4u8 {
            sgpr_bindings.push((
                next_sgpr + dw,
                NyxsSgprBinding::Descriptor {
                    field: next_field,
                    dword: u32::from(dw),
                },
            ));
        }
    }

    NyxsShaderPackage {
        stage: ShaderStage::Compute,
        workgroup: [8, 8, 1],
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
        inputs: vec![
            NyxsInput {
                is_sgpr: false,
                reg: 0,
                kind: NyxsInputKind::ThreadIdInGroup(0),
            },
            NyxsInput {
                is_sgpr: false,
                reg: 1,
                kind: NyxsInputKind::ThreadIdInGroup(1),
            },
            NyxsInput {
                is_sgpr: true,
                reg: 4,
                kind: NyxsInputKind::GroupId(0),
            },
            NyxsInput {
                is_sgpr: true,
                reg: 5,
                kind: NyxsInputKind::GroupId(1),
            },
        ],
        exports: Vec::new(),
        root_shapes,
        sgpr_bindings,
        initialized_sgprs: None,
        lds_dwords,
        wave64: false,
        has_static_samplers: false,
    }
    .encode()
}

/// Page 1 (`compute`): GFX10.3 Wave/LDS Stress Benchmark using `ds_write_b32`,
/// `s_barrier`, `ds_read_b32`, and a configurable iteration loop (`s2` = iters, `s3` = phase).
#[must_use]
pub fn build_bench_compute_nyxs() -> Vec<u8> {
    let mut w: Vec<u32> = Vec::new();
    emit_compute_coords(&mut w);

    // local_idx = (v1 << 3) | v0 -> v10; lds_addr = local_idx * 4 -> v11
    w.push(vop2(0x1A, 10, 1, inline_u32(3)));
    w.push(vop2(0x1C, 10, 10, vgpr(0)));
    w.push(vop2(0x1A, 11, 10, inline_u32(2)));

    // Compute wave seed = (x ^ y) + s3 -> v12, write to LDS, barrier, read neighbor
    w.push(vop2(0x1D, 12, 2, vgpr(3))); // v_xor_b32 v12, v3, v2
    w.push(vop2(0x25, 12, 12, 3)); // v_add_u32 v12, s3, v12
    w.extend(ds_write_b32(11, 12, 0));
    w.push(S_WAITCNT_ZERO);
    w.push(S_BARRIER);

    // Neighbor slot = ((local_idx ^ 0x1B) & 63) * 4 -> v13
    w.push(vop2(0x1D, 13, 10, inline_u32(0x1B)));
    w.push(vop1(0x01, 40, inline_u32(63)));
    w.push(vop2(0x1B, 13, 13, vgpr(40)));
    w.push(vop2(0x1A, 13, 13, inline_u32(2)));
    w.extend(ds_read_b32(14, 13, 0));
    w.push(S_WAITCNT_ZERO);

    // Normalize x, y into v15, v16 in [0, 1]
    w.push(vop1(0x06, 38, 0));
    w.push(vop1(0x2A, 38, vgpr(38))); // 1/w
    w.push(vop1(0x06, 39, 1));
    w.push(vop1(0x2A, 39, vgpr(39))); // 1/h
    w.push(vop1(0x06, 15, vgpr(2)));
    w.push(vop2(0x08, 15, 15, vgpr(38)));
    w.push(vop1(0x06, 16, vgpr(3)));
    w.push(vop2(0x08, 16, 16, vgpr(39)));

    // Configurable iteration loop (s2 iterations, clamped >= 1)
    // v17 = accumulator = (lds_val & 63) / 64.0
    w.push(vop1(0x01, 40, inline_u32(63)));
    w.push(vop2(0x1B, 17, 14, vgpr(40)));
    w.push(vop1(0x06, 17, vgpr(17)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push((1.0f32 / 64.0).to_bits());
    w.push(vop2(0x08, 17, 17, vgpr(40)));

    // s6 = max(s2, 1)
    w.push(sop2(0x00, 6, 2, inline_u32(0))); // s_add_u32 s6, s2, 0
    let loop_start = w.len();
    // v17 = fract(v17 * 1.37 + v15 * 0.73 + v16 * 0.41)
    w.push(vop1(0x01, 40, LITERAL));
    w.push(1.37f32.to_bits());
    w.push(vop2(0x08, 17, 17, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.73f32.to_bits());
    w.push(vop2(0x08, 41, 15, vgpr(40)));
    w.push(vop2(0x03, 17, 17, vgpr(41)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.41f32.to_bits());
    w.push(vop2(0x08, 41, 16, vgpr(40)));
    w.push(vop2(0x03, 17, 17, vgpr(41)));
    w.push(vop1(0x20, 17, vgpr(17))); // v_fract_f32
    w.push(sop2(0x01, 6, inline_u32(1), 6)); // s_sub_u32 s6, s6, 1 (sets SCC if != 0)
    let branch_idx = w.len();
    let rel = (loop_start as isize - (branch_idx as isize + 1)) as i16;
    w.push(sopp(0x05, rel)); // s_cbranch_scc1

    // Colorize: obsidian base + emerald wave + cyan LDS interference
    // r = 0.04 + 0.08 * v17, g = 0.10 + 0.75 * v17, b = 0.12 + 0.45 * (1.0 - v17) * v15
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.08f32.to_bits());
    w.push(vop2(0x08, 20, 17, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.04f32.to_bits());
    w.push(vop2(0x03, 20, 20, vgpr(40)));

    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.78f32.to_bits());
    w.push(vop2(0x08, 21, 17, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.09f32.to_bits());
    w.push(vop2(0x03, 21, 21, vgpr(40)));

    w.push(vop2(0x04, 41, 17, F_ONE)); // 1.0 - v17
    w.push(vop2(0x08, 41, 41, vgpr(15)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.55f32.to_bits());
    w.push(vop2(0x08, 22, 41, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.11f32.to_bits());
    w.push(vop2(0x03, 22, 22, vgpr(40)));

    // Tile grid border highlight on 8x8 workgroup edges (v0 == 0 || v1 == 0)
    w.push(vopc(0xC2, 0, inline_u32(0))); // v_cmp_eq_u32 vcc, 0, v0
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.18f32.to_bits());
    w.push(vop2(0x03, 41, 21, vgpr(40)));
    w.push(vop2(0x01, 21, 41, vgpr(21))); // v_cndmask_b32

    emit_pack_and_store_rgba8(&mut w);
    standard_bench_nyxs(&w, 64, 0, false)
}

/// Page 2 (`raster3d`): 3D shaded sphere + depth-ordered pillar + alpha-blended HUD overlay.
#[must_use]
pub fn build_bench_raster3d_nyxs() -> Vec<u8> {
    let mut w: Vec<u32> = Vec::new();
    emit_compute_coords(&mut w);

    // Load sin_a (v6), cos_a (v7) from SRV0 (s[16:19])
    w.extend(mubuf_off(0x0C, 6, 0, 12, 0));
    w.extend(mubuf_off(0x0C, 7, 0, 12, 4));
    w.push(S_WAITCNT_ZERO);

    // ndc_x = (x + 0.5)/w * 2 - 1 -> v10; ndc_y = -((y + 0.5)/h * 2 - 1) -> v11
    w.push(vop1(0x06, 38, 0));
    w.push(vop1(0x2A, 38, vgpr(38)));
    w.push(vop1(0x06, 39, 1));
    w.push(vop1(0x2A, 39, vgpr(39)));

    w.push(vop1(0x06, 10, vgpr(2)));
    w.push(vop2(0x03, 10, 10, F_HALF));
    w.push(vop2(0x08, 10, 10, vgpr(38)));
    w.push(vop2(0x08, 10, 10, F_TWO));
    w.push(vop2(0x03, 10, 10, F_NEG_ONE));

    w.push(vop1(0x06, 11, vgpr(3)));
    w.push(vop2(0x03, 11, 11, F_HALF));
    w.push(vop2(0x08, 11, 11, vgpr(39)));
    w.push(vop2(0x08, 11, 11, F_TWO));
    w.push(vop2(0x03, 11, 11, F_NEG_ONE));
    w.push(vop2(0x08, 11, 11, F_NEG_ONE));

    // Background gradient: r=0.05, g=0.07+0.08*(ndc_y+1)*0.5, b=0.11+0.12*(ndc_y+1)*0.5
    w.push(vop2(0x03, 40, 11, F_ONE));
    w.push(vop2(0x08, 40, 40, F_HALF));
    w.push(vop1(0x01, 20, LITERAL));
    w.push(0.05f32.to_bits());
    w.push(vop1(0x01, 41, LITERAL));
    w.push(0.08f32.to_bits());
    w.push(vop2(0x08, 21, 40, vgpr(41)));
    w.push(vop1(0x01, 41, LITERAL));
    w.push(0.07f32.to_bits());
    w.push(vop2(0x03, 21, 21, vgpr(41)));
    w.push(vop1(0x01, 41, LITERAL));
    w.push(0.14f32.to_bits());
    w.push(vop2(0x08, 22, 40, vgpr(41)));
    w.push(vop1(0x01, 41, LITERAL));
    w.push(0.11f32.to_bits());
    w.push(vop2(0x03, 22, 22, vgpr(41)));

    // Depth buffer in v30 = 10.0
    w.push(vop1(0x01, 30, LITERAL));
    w.push(10.0f32.to_bits());

    // Object A: rotating 3D orb at (0.38*cos_a, 0.12*sin_a), radius 0.42, z = 2.0 + 0.5*sin_a
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.38f32.to_bits());
    w.push(vop2(0x08, 12, 7, vgpr(40))); // cx
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.12f32.to_bits());
    w.push(vop2(0x08, 13, 6, vgpr(40))); // cy
    w.push(vop2(0x04, 14, 12, vgpr(10))); // dx = ndc_x - cx
    w.push(vop2(0x04, 15, 13, vgpr(11))); // dy = ndc_y - cy
    w.push(vop2(0x08, 40, 14, vgpr(14)));
    w.push(vop2(0x08, 41, 15, vgpr(15)));
    w.push(vop2(0x03, 16, 40, vgpr(41))); // r2 = dx^2 + dy^2
    w.push(vop1(0x01, 42, LITERAL));
    w.push((0.42f32 * 0.42f32).to_bits());
    // z_a = 2.0 + 0.5*sin_a - sqrt(max(0, R^2 - r2))
    w.push(vop2(0x04, 43, 16, vgpr(42))); // R^2 - r2
    w.push(vop2(0x10, 43, 43, F_ZERO));
    w.push(vop1(0x33, 17, vgpr(43))); // nz = sqrt(...)
    w.push(vop2(0x08, 40, 6, F_HALF));
    w.push(vop2(0x03, 40, 40, F_TWO));
    w.push(vop2(0x04, 18, 17, vgpr(40))); // z_a

    // Shade A: ndotl = max(0.15, (dx*0.5 + dy*0.6 + nz*0.8) * 1.4)
    w.push(vop2(0x08, 40, 14, F_HALF));
    w.push(vop2(0x08, 41, 15, F_HALF));
    w.push(vop2(0x03, 40, 40, vgpr(41)));
    w.push(vop2(0x03, 40, 40, vgpr(17)));
    w.push(vop1(0x01, 41, LITERAL));
    w.push(0.18f32.to_bits());
    w.push(vop2(0x10, 19, 40, vgpr(41)));
    // Hit A if r2 < R^2 && z_a < depth
    w.push(vopc(0x01, 42, vgpr(16))); // r2 < R^2
    w.push(vop2(0x01, 20, 19, vgpr(20))); // r = ndotl*0.2 -> actually 0.15*ndotl
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.15f32.to_bits());
    w.push(vop2(0x08, 41, 19, vgpr(40)));
    w.push(vop2(0x01, 20, 41, vgpr(20)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.95f32.to_bits());
    w.push(vop2(0x08, 41, 19, vgpr(40)));
    w.push(vop2(0x01, 21, 41, vgpr(21)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.60f32.to_bits());
    w.push(vop2(0x08, 41, 19, vgpr(40)));
    w.push(vop2(0x01, 22, 41, vgpr(22)));
    w.push(vop2(0x01, 30, 18, vgpr(30)));

    // Object B: counter-orbiting amber/slate box/disk at (-0.35*cos_a, -0.10*sin_a), z_b = 2.0 - 0.5*sin_a
    w.push(vop1(0x01, 40, LITERAL));
    w.push((-0.35f32).to_bits());
    w.push(vop2(0x08, 12, 7, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push((-0.10f32).to_bits());
    w.push(vop2(0x08, 13, 6, vgpr(40)));
    w.push(vop2(0x04, 14, 12, vgpr(10)));
    w.push(vop2(0x04, 15, 13, vgpr(11)));
    // Box test: max(|dx|, |dy|) < 0.34
    w.push(vop2(0x08, 40, 14, vgpr(14)));
    w.push(vop1(0x33, 40, vgpr(40))); // |dx|
    w.push(vop2(0x08, 41, 15, vgpr(15)));
    w.push(vop1(0x33, 41, vgpr(41))); // |dy|
    w.push(vop2(0x10, 16, 40, vgpr(41))); // max(|dx|, |dy|)
    w.push(vop1(0x01, 42, LITERAL));
    w.push(0.34f32.to_bits());
    w.push(vop2(0x08, 40, 6, F_HALF));
    w.push(vop2(0x04, 18, 40, F_TWO)); // z_b = 2.0 - 0.5*sin_a

    // Depth test: (box_hit && z_b < depth) -> v_cmp_lt_f32
    w.push(vopc(0x01, 42, vgpr(16))); // max < 0.34
    w.push(vop1(0x01, 43, inline_u32(1)));
    w.push(vop2(0x01, 44, 43, F_ZERO));
    w.push(vopc(0x01, 30, vgpr(18))); // z_b < depth
    w.push(vop2(0x01, 45, 43, F_ZERO));
    w.push(vop2(0x1B, 44, 44, vgpr(45))); // both true
    w.push(vopc(0xC2, 44, inline_u32(1))); // vcc = (both == 1)

    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.92f32.to_bits());
    w.push(vop2(0x01, 20, 40, vgpr(20)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.58f32.to_bits());
    w.push(vop2(0x01, 21, 40, vgpr(21)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.18f32.to_bits());
    w.push(vop2(0x01, 22, 40, vgpr(22)));

    // Translucent alpha-blended HUD overlay bar at bottom (ndc_y < -0.58)
    w.push(vop1(0x01, 42, LITERAL));
    w.push((-0.58f32).to_bits());
    w.push(vopc(0x01, 42, vgpr(11))); // ndc_y < -0.58
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.45f32.to_bits()); // blend toward emerald-tinted glass
    w.push(vop2(0x08, 41, 20, vgpr(40)));
    w.push(vop2(0x01, 20, 41, vgpr(20)));
    w.push(vop2(0x08, 41, 21, vgpr(40)));
    w.push(vop1(0x01, 43, LITERAL));
    w.push(0.35f32.to_bits());
    w.push(vop2(0x03, 41, 41, vgpr(43)));
    w.push(vop2(0x01, 21, 41, vgpr(21)));

    emit_pack_and_store_rgba8(&mut w);
    standard_bench_nyxs(&w, 0, 0, true)
}

/// Page 3 (`textures`): 2×2 test sheet showing mip checkerboard, linear vs nearest
/// filtering, perceptual color/emerald ramps, and radial zone plate.
#[must_use]
pub fn build_bench_textures_nyxs() -> Vec<u8> {
    let mut w: Vec<u32> = Vec::new();
    emit_compute_coords(&mut w);

    // u = (x + 0.5)/w -> v10; v = (y + 0.5)/h -> v11
    w.push(vop1(0x06, 38, 0));
    w.push(vop1(0x2A, 38, vgpr(38)));
    w.push(vop1(0x06, 39, 1));
    w.push(vop1(0x2A, 39, vgpr(39)));
    w.push(vop1(0x06, 10, vgpr(2)));
    w.push(vop2(0x03, 10, 10, F_HALF));
    w.push(vop2(0x08, 10, 10, vgpr(38)));
    w.push(vop1(0x06, 11, vgpr(3)));
    w.push(vop2(0x03, 11, 11, F_HALF));
    w.push(vop2(0x08, 11, 11, vgpr(39)));

    // Quadrant flags: qx = x >= 128, qy = y >= 128
    // Default (top-left: mip-level checkerboard cascade):
    // checker = ((x >> 4) ^ (y >> 4)) & 1, modulated by ((x >> 3) ^ (y >> 3)) & 1
    w.push(vop2(0x18, 12, 2, inline_u32(4))); // v_lshrrev_b32 v12, 4, v2
    w.push(vop2(0x18, 13, 3, inline_u32(4)));
    w.push(vop2(0x1D, 12, 12, vgpr(13)));
    w.push(vop2(0x1B, 12, 12, inline_u32(1)));
    w.push(vop1(0x06, 12, vgpr(12))); // 0.0 or 1.0

    w.push(vop1(0x01, 20, LITERAL));
    w.push(0.10f32.to_bits());
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.75f32.to_bits());
    w.push(vop2(0x08, 21, 12, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.12f32.to_bits());
    w.push(vop2(0x03, 21, 21, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.45f32.to_bits());
    w.push(vop2(0x08, 22, 12, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.18f32.to_bits());
    w.push(vop2(0x03, 22, 22, vgpr(40)));

    // Top-right (x >= 128 && y < 128): smooth bilinear-style wave + SRV texel sample
    // Load texel from SRV0 at ((x & 15) + (y & 15)*16) * 4 -> v14
    w.push(vop2(0x1B, 14, 2, inline_u32(15)));
    w.push(vop2(0x1B, 15, 3, inline_u32(15)));
    w.push(vop2(0x1A, 15, 15, inline_u32(4)));
    w.push(vop2(0x25, 14, 14, vgpr(15)));
    w.push(vop2(0x1A, 14, 14, inline_u32(2)));
    w.extend(mubuf(0x0C, 16, 14, 12, true)); // buffer_load_dword v16, v14, s[16:19], 0 offen
    w.push(S_WAITCNT_ZERO);
    // Unpack low byte as float
    w.push(vop1(0x01, 40, LITERAL));
    w.push(255u32);
    w.push(vop2(0x1B, 17, 16, vgpr(40)));
    w.push(vop1(0x06, 17, vgpr(17)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push((1.0f32 / 255.0).to_bits());
    w.push(vop2(0x08, 17, 17, vgpr(40)));

    w.push(vop1(0x01, 41, inline_u32(128))); // 128? no, inline_u32(128) is 256! Use LITERAL 128.
    w.pop();
    w.push(vop1(0x01, 41, LITERAL));
    w.push(128u32);
    w.push(vopc(0x54, 41, vgpr(2))); // x >= 128 -> v_cmp_ge_u32(src0=128?, wait: vopc(op, vsrc1, src0) compares src0 OP vsrc1!)
    // Let's use float comparison: u >= 0.5 and v < 0.5
    w.pop();
    w.pop();
    w.pop();
    w.push(vopc(0x03, 10, F_HALF)); // 0.5 <= u  (v_cmp_le_f32 vcc, 0.5, v10)
    w.push(vop2(0x01, 20, 17, vgpr(20)));
    w.push(vop2(0x08, 40, 17, vgpr(10)));
    w.push(vop2(0x01, 22, 40, vgpr(22)));

    // Bottom-left (v >= 0.5 && u < 0.5): RGB + Emerald color ramp
    w.push(vopc(0x03, 11, F_HALF)); // 0.5 <= v
    w.push(vop2(0x01, 20, 10, vgpr(20)));
    w.push(vop2(0x01, 21, 11, vgpr(21)));
    w.push(vop2(0x04, 40, 10, F_ONE)); // 1 - u
    w.push(vop2(0x01, 22, 40, vgpr(22)));

    // Center crosshair lines (|u - 0.5| < 0.008 || |v - 0.5| < 0.008)
    w.push(vop2(0x04, 40, 10, F_HALF));
    w.push(vop2(0x08, 40, 40, vgpr(40)));
    w.push(vop1(0x33, 40, vgpr(40)));
    w.push(vop1(0x01, 41, LITERAL));
    w.push(0.006f32.to_bits());
    w.push(vopc(0x01, 41, vgpr(40))); // |u-0.5| < 0.006
    w.push(vop1(0x01, 42, F_ONE));
    w.push(vop2(0x01, 20, 42, vgpr(20)));
    w.push(vop2(0x01, 21, 42, vgpr(21)));
    w.push(vop2(0x01, 22, 42, vgpr(22)));

    emit_pack_and_store_rgba8(&mut w);
    standard_bench_nyxs(&w, 0, 0, true)
}

/// Page 4 (`temporal`): Moving high-frequency diagonal bars + disocclusion diamond
/// emitting Color (u0 RGBA8), Depth (u1 R32F), and 2D Motion Vectors (u2 RG32F).
#[must_use]
pub fn build_bench_temporal_nyxs() -> Vec<u8> {
    let mut w: Vec<u32> = Vec::new();
    emit_compute_coords(&mut w);
    w.push(vop2(0x1A, 5, 4, inline_u32(1))); // v5 = byte_offset_8

    // Load jitter_x (v6), jitter_y (v7), phase (v8), prev_phase (v9) from SRV0 (s[20:23])
    w.extend(mubuf_off(0x0C, 6, 0, 20, 0));
    w.extend(mubuf_off(0x0C, 7, 0, 20, 4));
    w.extend(mubuf_off(0x0C, 8, 0, 20, 8));
    w.extend(mubuf_off(0x0C, 9, 0, 20, 12));
    w.push(S_WAITCNT_ZERO);

    // ndc_x, ndc_y in v10, v11 with jitter
    w.push(vop1(0x06, 38, 0));
    w.push(vop1(0x2A, 38, vgpr(38)));
    w.push(vop1(0x06, 39, 1));
    w.push(vop1(0x2A, 39, vgpr(39)));
    w.push(vop1(0x06, 10, vgpr(2)));
    w.push(vop2(0x03, 10, 10, F_HALF));
    w.push(vop2(0x03, 10, 10, vgpr(6)));
    w.push(vop2(0x08, 10, 10, vgpr(38)));
    w.push(vop2(0x08, 10, 10, F_TWO));
    w.push(vop2(0x03, 10, 10, F_NEG_ONE));

    w.push(vop1(0x06, 11, vgpr(3)));
    w.push(vop2(0x03, 11, 11, F_HALF));
    w.push(vop2(0x03, 11, 11, vgpr(7)));
    w.push(vop2(0x08, 11, 11, vgpr(39)));
    w.push(vop2(0x08, 11, 11, F_TWO));
    w.push(vop2(0x03, 11, 11, F_NEG_ONE));

    // High-frequency diagonal bars: continuous triangle wave (avoids 1-ULP step flips across GPUs)
    w.push(vop1(0x01, 40, LITERAL));
    w.push(6.0f32.to_bits());
    w.push(vop2(0x08, 12, 10, vgpr(40)));
    w.push(vop2(0x08, 13, 11, vgpr(40)));
    w.push(vop2(0x03, 12, 12, vgpr(13)));
    w.push(vop2(0x03, 12, 12, vgpr(8)));
    w.push(vop1(0x20, 12, vgpr(12))); // fract in [0, 1)
    w.push(vop2(0x04, 12, 12, F_HALF)); // fract - 0.5 in [-0.5, 0.5)
    w.push(vop2(0x08, 12, 12, vgpr(12)));
    w.push(vop1(0x33, 12, vgpr(12))); // |fract - 0.5| in [0, 0.5]
    w.push(vop2(0x08, 12, 12, F_TWO)); // wave in [0, 1]
    // r = 0.08 + 0.16 * wave, g = 0.14 + 0.68 * wave, b = 0.18 + 0.42 * wave
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.16f32.to_bits());
    w.push(vop2(0x08, 20, 12, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.08f32.to_bits());
    w.push(vop2(0x03, 20, 20, vgpr(40)));

    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.68f32.to_bits());
    w.push(vop2(0x08, 21, 12, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.14f32.to_bits());
    w.push(vop2(0x03, 21, 21, vgpr(40)));

    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.42f32.to_bits());
    w.push(vop2(0x08, 22, 12, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.18f32.to_bits());
    w.push(vop2(0x03, 22, 22, vgpr(40)));

    // Depth = 0.85 for background, 0.25 for foreground disocclusion diamond
    w.push(vop1(0x01, 30, LITERAL));
    w.push(0.85f32.to_bits());
    // Diamond centered at (phase * 0.25, 0.0): |ndc_x - cx| + |ndc_y| < 0.48
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.25f32.to_bits());
    w.push(vop2(0x08, 14, 8, vgpr(40))); // cx
    w.push(vop2(0x04, 15, 14, vgpr(10))); // ndc_x - cx
    w.push(vop2(0x08, 15, 15, vgpr(15)));
    w.push(vop1(0x33, 15, vgpr(15))); // |dx|
    w.push(vop2(0x08, 16, 11, vgpr(11)));
    w.push(vop1(0x33, 16, vgpr(16))); // |dy|
    w.push(vop2(0x03, 15, 15, vgpr(16)));
    w.push(vop1(0x01, 42, LITERAL));
    w.push(0.48f32.to_bits());
    w.push(vopc(0x01, 42, vgpr(15))); // diamond hit
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.95f32.to_bits());
    w.push(vop2(0x01, 20, 40, vgpr(20)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.40f32.to_bits());
    w.push(vop2(0x01, 21, 40, vgpr(21)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.15f32.to_bits());
    w.push(vop2(0x01, 22, 40, vgpr(22)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.25f32.to_bits());
    w.push(vop2(0x01, 30, 40, vgpr(30)));

    // Write Depth (v30) to u1 (s[12:15]) at byte_offset v4
    w.extend(mubuf(0x1C, 30, 4, 12, true));
    // Write 2D Motion Vector (mv_x = (prev_phase - phase)*0.125*w, mv_y = 0) to u2 (s[16:19])
    w.push(vop2(0x04, 32, 8, vgpr(9))); // prev_phase - phase
    w.push(vop1(0x06, 40, 0));
    w.push(vop2(0x08, 32, 32, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.125f32.to_bits());
    w.push(vop2(0x08, 32, 32, vgpr(40)));
    w.push(vop1(0x01, 33, F_ZERO));
    w.extend(mubuf(0x1D, 32, 5, 16, true)); // buffer_store_dwordx2 v[32:33], v5, s[16:19], 0 offen

    emit_pack_and_store_rgba8(&mut w);
    standard_bench_nyxs(&w, 0, 2, true)
}

/// Page 5 (`io`): Visualizes live `XInputGetState` gamepad state, `RingBufferAudio`
/// sine-wave PCM metrics, and `.szvd` BLAKE3 verification status.
#[must_use]
pub fn build_bench_io_nyxs() -> Vec<u8> {
    let mut w: Vec<u32> = Vec::new();
    emit_compute_coords(&mut w);

    // SRV0 (s[16:19]): [buttons_f32, stick_x, stick_y, audio_peak, vfs_ok_f32, phase]
    w.extend(mubuf_off(0x0C, 6, 0, 12, 0)); // buttons_mask_norm
    w.extend(mubuf_off(0x0C, 7, 0, 12, 4)); // stick_x
    w.extend(mubuf_off(0x0C, 8, 0, 12, 8)); // stick_y
    w.extend(mubuf_off(0x0C, 9, 0, 12, 12)); // audio_peak
    w.extend(mubuf_off(0x0C, 10, 0, 12, 16)); // vfs_ok (1.0 or 0.0)
    w.extend(mubuf_off(0x0C, 11, 0, 12, 20)); // phase
    w.push(S_WAITCNT_ZERO);

    // u, v in v12, v13
    w.push(vop1(0x06, 38, 0));
    w.push(vop1(0x2A, 38, vgpr(38)));
    w.push(vop1(0x06, 39, 1));
    w.push(vop1(0x2A, 39, vgpr(39)));
    w.push(vop1(0x06, 12, vgpr(2)));
    w.push(vop2(0x03, 12, 12, F_HALF));
    w.push(vop2(0x08, 12, 12, vgpr(38)));
    w.push(vop1(0x06, 13, vgpr(3)));
    w.push(vop2(0x03, 13, 13, F_HALF));
    w.push(vop2(0x08, 13, 13, vgpr(39)));

    // Dark obsidian background
    w.push(vop1(0x01, 20, LITERAL));
    w.push(0.05f32.to_bits());
    w.push(vop1(0x01, 21, LITERAL));
    w.push(0.07f32.to_bits());
    w.push(vop1(0x01, 22, LITERAL));
    w.push(0.09f32.to_bits());

    // Top-left Gamepad stick reticle centered at (0.28, 0.30) + stick offset * 0.12
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.28f32.to_bits());
    w.push(vop1(0x01, 41, LITERAL));
    w.push(0.12f32.to_bits());
    w.push(vop2(0x08, 42, 7, vgpr(41)));
    w.push(vop2(0x03, 40, 40, vgpr(42)));
    w.push(vop2(0x04, 14, 40, vgpr(12)));

    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.30f32.to_bits());
    w.push(vop2(0x08, 42, 8, vgpr(41)));
    w.push(vop2(0x03, 40, 40, vgpr(42)));
    w.push(vop2(0x04, 15, 40, vgpr(13)));

    w.push(vop2(0x08, 40, 14, vgpr(14)));
    w.push(vop2(0x08, 41, 15, vgpr(15)));
    w.push(vop2(0x03, 16, 40, vgpr(41)));
    w.push(vop1(0x01, 42, LITERAL));
    w.push((0.06f32 * 0.06f32).to_bits());
    w.push(vopc(0x01, 42, vgpr(16)));
    // Reticle Red: 0.12 + 0.78 * activity (0.12 when neutral, bright gold when button/trigger active)
    w.push(vop1(0x01, 41, LITERAL));
    w.push(0.78f32.to_bits());
    w.push(vop2(0x08, 40, 6, vgpr(41)));
    w.push(vop1(0x01, 41, LITERAL));
    w.push(0.12f32.to_bits());
    w.push(vop2(0x03, 40, 40, vgpr(41)));
    w.push(vop2(0x01, 20, 40, vgpr(20)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.88f32.to_bits());
    w.push(vop2(0x01, 21, 40, vgpr(21)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.55f32.to_bits());
    w.push(vop2(0x01, 22, 40, vgpr(22)));

    // Trigger / button activity bar: v in [0.26, 0.34), u in [0.56, 0.56 + 0.32 * v6)
    // When v6 == 0.0 (neutral input), [0.56, 0.56) is empty so zero pixels are modified.
    w.push(vop1(0x01, 43, F_ONE));
    w.push(vop1(0x01, 44, LITERAL));
    w.push(0.26f32.to_bits());
    w.push(vopc(0x03, 13, vgpr(44))); // 0.26 <= v
    w.push(vop2(0x01, 43, 43, F_ZERO));
    w.push(vop1(0x01, 44, LITERAL));
    w.push(0.34f32.to_bits());
    w.push(vopc(0x01, 44, vgpr(13))); // v < 0.34
    w.push(vop2(0x01, 43, 43, F_ZERO));
    w.push(vop1(0x01, 44, LITERAL));
    w.push(0.56f32.to_bits());
    w.push(vopc(0x03, 12, vgpr(44))); // 0.56 <= u
    w.push(vop2(0x01, 43, 43, F_ZERO));
    w.push(vop1(0x01, 45, LITERAL));
    w.push(0.32f32.to_bits());
    w.push(vop2(0x08, 45, 6, vgpr(45)));
    w.push(vop2(0x03, 45, 45, vgpr(44))); // 0.56 + 0.32 * v6
    w.push(vopc(0x01, 45, vgpr(12))); // u < 0.56 + 0.32 * v6
    w.push(vop2(0x01, 43, 43, F_ZERO));
    w.push(vopc(0x01, 43, F_HALF)); // 0.5 < mask
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.95f32.to_bits());
    w.push(vop2(0x01, 20, 40, vgpr(20)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.65f32.to_bits());
    w.push(vop2(0x01, 21, 40, vgpr(21)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.15f32.to_bits());
    w.push(vop2(0x01, 22, 40, vgpr(22)));

    // Middle Audio oscilloscope bar: |v - (0.62 + 0.10*audio_peak*sin)|
    // Approximate wave using fract(u * 6.0 + phase) triangle wave
    w.push(vop1(0x01, 40, LITERAL));
    w.push(6.0f32.to_bits());
    w.push(vop2(0x08, 17, 12, vgpr(40)));
    w.push(vop2(0x03, 17, 17, vgpr(11)));
    w.push(vop1(0x20, 17, vgpr(17))); // [0, 1)
    w.push(vop2(0x04, 17, 17, F_HALF)); // [-0.5, 0.5)
    w.push(vop2(0x08, 17, 17, vgpr(17)));
    w.push(vop1(0x33, 17, vgpr(17))); // [0, 0.5]
    w.push(vop2(0x08, 17, 17, F_TWO));
    w.push(vop2(0x03, 17, 17, F_NEG_ONE)); // [-1, 1] triangle
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.10f32.to_bits());
    w.push(vop2(0x08, 17, 17, vgpr(40)));
    w.push(vop2(0x08, 17, 17, vgpr(9))); // scaled by audio_peak
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.62f32.to_bits());
    w.push(vop2(0x03, 17, 17, vgpr(40)));
    w.push(vop2(0x04, 17, 17, vgpr(13)));
    w.push(vop2(0x08, 17, 17, vgpr(17)));
    w.push(vop1(0x33, 17, vgpr(17)));
    w.push(vop1(0x01, 42, LITERAL));
    w.push(0.015f32.to_bits());
    w.push(vopc(0x01, 42, vgpr(17)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.20f32.to_bits());
    w.push(vop2(0x01, 20, 40, vgpr(20)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.92f32.to_bits());
    w.push(vop2(0x01, 21, 40, vgpr(21)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.85f32.to_bits());
    w.push(vop2(0x01, 22, 40, vgpr(22)));

    // Bottom .szvd BLAKE3 verification status bar (v >= 0.84)
    w.push(vop1(0x01, 42, LITERAL));
    w.push(0.84f32.to_bits());
    w.push(vopc(0x03, 13, vgpr(42))); // 0.84 <= v
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.08f32.to_bits());
    w.push(vop2(0x01, 20, 40, vgpr(20)));
    w.push(vop2(0x01, 21, 10, vgpr(21))); // emerald if vfs_ok == 1.0
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.35f32.to_bits());
    w.push(vop2(0x01, 22, 40, vgpr(22)));

    emit_pack_and_store_rgba8(&mut w);
    standard_bench_nyxs(&w, 0, 0, true)
}

/// Emit a ray-sphere intersection test gated on `aabb_hit` (`v36 == 1`),
/// `disc > 0.0`, `t_hit > 0.0`, and `t_hit < best_t` (`v37`), normalizing
/// `N = (P - S) * rsqrt(r^2)` and updating `best_t` and `(v20, v21, v22)`.
fn emit_bvh_sphere_test(w: &mut Vec<u32>, srv_offset: u32, albedo: [f32; 3]) {
    w.extend(mubuf_off(0x0C, 6, 0, 12, srv_offset));
    w.extend(mubuf_off(0x0C, 7, 0, 12, srv_offset + 4));
    w.extend(mubuf_off(0x0C, 8, 0, 12, srv_offset + 8));
    w.extend(mubuf_off(0x0C, 9, 0, 12, srv_offset + 12));
    w.push(S_WAITCNT_ZERO);

    // OC = O - S = (-sx, 0.55 - sy, 2.8 - sz) -> (v24, v25, v26)
    w.push(vop2(0x08, 24, 6, F_NEG_ONE));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.55f32.to_bits());
    w.push(vop2(0x04, 25, 7, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(2.8f32.to_bits());
    w.push(vop2(0x04, 26, 8, vgpr(40)));

    // b = dot(OC, D) -> v27; c = dot(OC, OC) - r^2 -> v28; disc = b^2 - c -> v29
    w.push(vop2(0x08, 27, 24, vgpr(12)));
    w.push(vop2(0x08, 40, 25, vgpr(13)));
    w.push(vop2(0x03, 27, 27, vgpr(40)));
    w.push(vop2(0x08, 40, 26, vgpr(14)));
    w.push(vop2(0x03, 27, 27, vgpr(40)));

    w.push(vop2(0x08, 28, 24, vgpr(24)));
    w.push(vop2(0x08, 40, 25, vgpr(25)));
    w.push(vop2(0x03, 28, 28, vgpr(40)));
    w.push(vop2(0x08, 40, 26, vgpr(26)));
    w.push(vop2(0x03, 28, 28, vgpr(40)));
    w.push(vop2(0x04, 28, 9, vgpr(28)));

    w.push(vop2(0x08, 29, 27, vgpr(27)));
    w.push(vop2(0x04, 29, 28, vgpr(29))); // disc

    // t_hit = -b - sqrt(max(0.0, disc)) -> v41
    w.push(vop2(0x10, 40, 29, F_ZERO));
    w.push(vop1(0x33, 40, vgpr(40)));
    w.push(vop2(0x08, 41, 27, F_NEG_ONE));
    w.push(vop2(0x04, 41, 40, vgpr(41)));

    // Normalized normal N = ((O + t*D) - S) * rsqrt(r^2)
    w.push(vop1(0x2E, 40, vgpr(9))); // inv_r = v_rsq_f32(r^2)
    w.push(vop2(0x08, 42, 41, vgpr(12)));
    w.push(vop2(0x03, 42, 42, vgpr(24)));
    w.push(vop2(0x08, 42, 42, vgpr(40))); // Nx
    w.push(vop2(0x08, 43, 41, vgpr(13)));
    w.push(vop2(0x03, 43, 43, vgpr(25)));
    w.push(vop2(0x08, 43, 43, vgpr(40))); // Ny
    w.push(vop2(0x08, 44, 41, vgpr(14)));
    w.push(vop2(0x03, 44, 44, vgpr(26)));
    w.push(vop2(0x08, 44, 44, vgpr(40))); // Nz

    // luma = max(0.18, Nx*0.45 + Ny*0.75 + Nz*0.50) -> v42
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.45f32.to_bits());
    w.push(vop2(0x08, 42, 42, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.75f32.to_bits());
    w.push(vop2(0x08, 43, 43, vgpr(40)));
    w.push(vop2(0x03, 42, 42, vgpr(43)));
    w.push(vop2(0x08, 44, 44, F_HALF));
    w.push(vop2(0x03, 42, 42, vgpr(44)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.18f32.to_bits());
    w.push(vop2(0x10, 42, 42, vgpr(40)));

    // hit_mask (v45) = (aabb_hit == 1) & (disc > 0) & (t_hit > 0) & (t_hit < best_t)
    w.push(vop1(0x01, 43, inline_u32(1)));
    w.push(vop1(0x01, 45, inline_u32(0)));
    w.push(vopc(0x01, 29, F_ZERO)); // 0 < disc
    w.push(vop2(0x01, 45, 43, vgpr(45)));
    w.push(vop2(0x1B, 45, 45, vgpr(36))); // & aabb_hit

    w.push(vopc(0x01, 41, F_ZERO)); // 0 < t_hit
    w.push(vop2(0x01, 44, 43, F_ZERO));
    w.push(vop2(0x1B, 45, 45, vgpr(44)));

    w.push(vopc(0x01, 37, vgpr(41))); // t_hit < best_t (src0=v41 < vsrc1=v37)
    w.push(vop2(0x01, 44, 43, F_ZERO));
    w.push(vop2(0x1B, 45, 45, vgpr(44)));

    w.push(vopc(0xC2, 45, inline_u32(1))); // vcc = (hit_mask == 1)
    w.push(vop2(0x01, 37, 41, vgpr(37))); // update best_t

    for (dst, ch) in [(20u32, albedo[0]), (21, albedo[1]), (22, albedo[2])] {
        w.push(vop1(0x01, 40, LITERAL));
        w.push(ch.to_bits());
        w.push(vop2(0x08, 43, 42, vgpr(40)));
        w.push(vop2(0x01, dst, 43, vgpr(dst)));
    }
}

/// Page 6 (`bvh-rt`): Clean-room GFX10.3 Compute BVH Ray Tracer traversing a
/// compact AABB BVH + ray-sphere & ground-plane intersections with nearest-hit
/// depth ordering and normalized surface shading.
#[must_use]
pub fn build_bench_bvh_rt_nyxs() -> Vec<u8> {
    let mut w: Vec<u32> = Vec::new();
    emit_compute_coords(&mut w);

    // Load BVH / camera uniforms from SRV0 (s[16:19]):
    // 0: s0_x, 4: s0_y, 8: s0_z, 12: s0_r2,
    // 16: s1_x, 20: s1_y, 24: s1_z, 28: s1_r2,
    // 32: aabb_min_x, 36: aabb_min_y, 40: aabb_min_z,
    // 44: aabb_max_x, 48: aabb_max_y, 52: aabb_max_z,
    // 56: light_x, 60: light_y, 64: light_z
    w.extend(mubuf_off(0x0C, 6, 0, 12, 0));
    w.extend(mubuf_off(0x0C, 7, 0, 12, 4));
    w.extend(mubuf_off(0x0C, 8, 0, 12, 8));
    w.extend(mubuf_off(0x0C, 9, 0, 12, 12));
    w.push(S_WAITCNT_ZERO);

    // ndc_x, ndc_y -> v10, v11
    w.push(vop1(0x06, 38, 0));
    w.push(vop1(0x2A, 38, vgpr(38)));
    w.push(vop1(0x06, 39, 1));
    w.push(vop1(0x2A, 39, vgpr(39)));
    w.push(vop1(0x06, 10, vgpr(2)));
    w.push(vop2(0x03, 10, 10, F_HALF));
    w.push(vop2(0x08, 10, 10, vgpr(38)));
    w.push(vop2(0x08, 10, 10, F_TWO));
    w.push(vop2(0x03, 10, 10, F_NEG_ONE));

    w.push(vop1(0x06, 11, vgpr(3)));
    w.push(vop2(0x03, 11, 11, F_HALF));
    w.push(vop2(0x08, 11, 11, vgpr(39)));
    w.push(vop2(0x08, 11, 11, F_TWO));
    w.push(vop2(0x03, 11, 11, F_NEG_ONE));
    w.push(vop2(0x08, 11, 11, F_NEG_ONE));

    // Ray origin O = (0, 0.55, 2.8); dir D = normalize(ndc_x*0.58, ndc_y*0.58 - 0.14, -1.0)
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.58f32.to_bits());
    w.push(vop2(0x08, 12, 10, vgpr(40)));
    w.push(vop2(0x08, 13, 11, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push((-0.14f32).to_bits());
    w.push(vop2(0x03, 13, 13, vgpr(40)));
    w.push(vop1(0x01, 14, F_NEG_ONE));

    // Normalize D -> (v12, v13, v14)
    w.push(vop2(0x08, 40, 12, vgpr(12)));
    w.push(vop2(0x08, 41, 13, vgpr(13)));
    w.push(vop2(0x03, 40, 40, vgpr(41)));
    w.push(vop2(0x08, 41, 14, vgpr(14)));
    w.push(vop2(0x03, 40, 40, vgpr(41)));
    w.push(vop1(0x2E, 40, vgpr(40))); // v_rsq_f32
    w.push(vop2(0x08, 12, 12, vgpr(40)));
    w.push(vop2(0x08, 13, 13, vgpr(40)));
    w.push(vop2(0x08, 14, 14, vgpr(40)));

    // Sky gradient in v20..v22: t_sky = clamp(D.y*0.5 + 0.5, 0, 1)
    w.push(vop2(0x08, 40, 13, F_HALF));
    w.push(vop2(0x03, 40, 40, F_HALF));
    w.push(vop2(0x10, 40, 40, F_ZERO));
    w.push(vop2(0x0F, 40, 40, F_ONE));
    w.push(vop1(0x01, 41, LITERAL));
    w.push(0.05f32.to_bits());
    w.push(vop2(0x08, 20, 40, vgpr(41)));
    w.push(vop1(0x01, 41, LITERAL));
    w.push(0.20f32.to_bits());
    w.push(vop2(0x08, 21, 40, vgpr(41)));
    w.push(vop1(0x01, 41, LITERAL));
    w.push(0.06f32.to_bits());
    w.push(vop2(0x03, 21, 21, vgpr(41)));
    w.push(vop1(0x01, 41, LITERAL));
    w.push(0.28f32.to_bits());
    w.push(vop2(0x08, 22, 40, vgpr(41)));
    w.push(vop1(0x01, 41, LITERAL));
    w.push(0.10f32.to_bits());
    w.push(vop2(0x03, 22, 22, vgpr(41)));

    // Floor plane y = -0.65: t_floor = (-0.65 - 0.55) / D.y = -1.20 / D.y (valid when D.y < -0.02)
    w.push(vop1(0x01, 40, LITERAL));
    w.push((-0.02f32).to_bits());
    w.push(vopc(0x01, 40, vgpr(13))); // D.y < -0.02 -> vcc
    w.push(vop1(0x2A, 41, vgpr(13))); // 1/D.y
    w.push(vop1(0x01, 42, LITERAL));
    w.push((-1.20f32).to_bits());
    w.push(vop2(0x08, 15, 41, vgpr(42))); // t_floor
    // Floor hit point fx = O.x + t*D.x, fz = O.z + t*D.z (O.x=0, O.z=2.8)
    w.push(vop2(0x08, 16, 15, vgpr(12)));
    w.push(vop2(0x08, 17, 15, vgpr(14)));
    w.push(vop1(0x01, 42, LITERAL));
    w.push(2.8f32.to_bits());
    w.push(vop2(0x03, 17, 17, vgpr(42)));
    // Checkerboard: fract(fx*0.5) < 0.5 ^ fract(fz*0.5) < 0.5
    w.push(vop2(0x08, 43, 16, F_HALF));
    w.push(vop1(0x20, 43, vgpr(43)));
    w.push(vop2(0x08, 44, 17, F_HALF));
    w.push(vop1(0x20, 44, vgpr(44)));
    w.push(vop2(0x04, 43, 43, F_HALF));
    w.push(vop2(0x04, 44, 44, F_HALF));
    w.push(vop2(0x08, 43, 43, vgpr(44))); // >0 same sign, <0 opposite sign
    // Fade with distance: atten = 1 / (1 + 0.04 * t_floor)
    w.push(vop1(0x01, 42, LITERAL));
    w.push(0.04f32.to_bits());
    w.push(vop2(0x08, 45, 15, vgpr(42)));
    w.push(vop2(0x03, 45, 45, F_ONE));
    w.push(vop1(0x2A, 45, vgpr(45)));
    // Floor color: 0.08 or 0.22
    w.push(vopc(0x04, 43, F_ZERO)); // 0.0 > product => product < 0
    w.push(vop1(0x01, 41, LITERAL));
    w.push(0.24f32.to_bits());
    w.push(vop1(0x01, 42, LITERAL));
    w.push(0.08f32.to_bits());
    w.push(vop2(0x01, 43, 42, vgpr(41))); // checker intensity
    w.push(vop2(0x08, 43, 43, vgpr(45)));
    // Apply floor if D.y < -0.02
    w.push(vopc(0x01, 40, vgpr(13))); // re-evaluate D.y < -0.02 (v40 still -0.02)
    w.push(vop2(0x01, 20, 43, vgpr(20)));
    w.push(vop2(0x08, 44, 43, F_HALF));
    w.push(vop2(0x03, 44, 43, vgpr(44))); // 1.5x green
    w.push(vop2(0x01, 21, 44, vgpr(21)));
    w.push(vop2(0x01, 22, 43, vgpr(22)));

    // Ray-AABB BVH slab test for root BVH node (aabb_min in 32..40, aabb_max in 44..52)
    w.extend(mubuf_off(0x0C, 30, 0, 12, 32)); // min_x
    w.extend(mubuf_off(0x0C, 31, 0, 12, 36)); // min_y
    w.extend(mubuf_off(0x0C, 32, 0, 12, 40)); // min_z
    w.extend(mubuf_off(0x0C, 33, 0, 12, 44)); // max_x
    w.extend(mubuf_off(0x0C, 34, 0, 12, 48)); // max_y
    w.extend(mubuf_off(0x0C, 35, 0, 12, 52)); // max_z
    w.push(S_WAITCNT_ZERO);

    // Initialize tmin = 0.0 (v24), tmax = 1000.0 (v25), best_t = 1000.0 (v37)
    w.push(vop1(0x01, 24, F_ZERO));
    w.push(vop1(0x01, 25, LITERAL));
    w.push(1000.0f32.to_bits());
    w.push(vop1(0x01, 37, vgpr(25)));

    // Slab test across X (origin=0.0), Y (origin=0.55), Z (origin=2.8)
    let axes = [
        (30u32, 33u32, 12u32, 0.0f32),
        (31, 34, 13, 0.55f32),
        (32, 35, 14, 2.8f32),
    ];
    for (min_r, max_r, dir_r, origin_val) in axes {
        w.push(vop1(0x2A, 40, vgpr(dir_r))); // inv_d = 1 / D_axis
        w.push(vop1(0x01, 41, LITERAL));
        w.push(origin_val.to_bits());
        w.push(vop2(0x04, 42, 41, vgpr(min_r))); // min - origin
        w.push(vop2(0x08, 42, 42, vgpr(40))); // t0
        w.push(vop2(0x04, 43, 41, vgpr(max_r))); // max - origin
        w.push(vop2(0x08, 43, 43, vgpr(40))); // t1
        w.push(vop2(0x0F, 44, 42, vgpr(43))); // min(t0, t1)
        w.push(vop2(0x10, 45, 42, vgpr(43))); // max(t0, t1)
        w.push(vop2(0x10, 24, 24, vgpr(44))); // tmin = max(tmin, min(t0, t1))
        w.push(vop2(0x0F, 25, 25, vgpr(45))); // tmax = min(tmax, max(t0, t1))
    }

    // aabb_hit (v36) = (tmax >= tmin) ? 1 : 0
    w.push(vop1(0x01, 40, inline_u32(1)));
    w.push(vop1(0x01, 36, inline_u32(0)));
    w.push(vopc(0x03, 25, vgpr(24))); // tmin <= tmax -> vcc
    w.push(vop2(0x01, 36, 40, vgpr(36)));

    // Traverse leaf spheres inside BVH node with nearest-hit ordering & normalized normals
    emit_bvh_sphere_test(&mut w, 0, [0.22, 0.95, 0.70]);
    emit_bvh_sphere_test(&mut w, 16, [0.85, 0.70, 0.35]);

    emit_pack_and_store_rgba8(&mut w);
    standard_bench_nyxs(&w, 0, 0, true)
}

struct DxilBitWriter {
    bytes: Vec<u8>,
    bit_pos: usize,
    width_stack: Vec<(u32, usize)>,
}

impl DxilBitWriter {
    fn new() -> Self {
        Self {
            bytes: LLVM_BITCODE_MAGIC.to_vec(),
            bit_pos: 32,
            width_stack: vec![(2, 0)],
        }
    }

    fn cur_width(&self) -> u32 {
        self.width_stack.last().map_or(2, |w| w.0)
    }

    fn write_bits(&mut self, val: u64, width: u32) {
        for i in 0..width as usize {
            let bp = self.bit_pos + i;
            if bp / 8 >= self.bytes.len() {
                self.bytes.push(0);
            }
            if ((val >> i) & 1) != 0 {
                self.bytes[bp / 8] |= 1 << (bp % 8);
            }
        }
        self.bit_pos += width as usize;
    }

    fn write_vbr(&mut self, mut val: u64, width: u32) {
        let mask = (1u64 << (width - 1)) - 1;
        let cont = 1u64 << (width - 1);
        loop {
            let chunk = val & mask;
            val >>= width - 1;
            if val == 0 {
                self.write_bits(chunk, width);
                break;
            } else {
                self.write_bits(chunk | cont, width);
            }
        }
    }

    fn align_32(&mut self) {
        let rem = self.bit_pos % 32;
        if rem != 0 {
            self.write_bits(0, (32 - rem) as u32);
        }
    }

    fn enter_subblock(&mut self, block_id: u32, new_width: u32) {
        let cw = self.cur_width();
        self.write_bits(1, cw);
        self.write_vbr(u64::from(block_id), 8);
        self.write_vbr(u64::from(new_width), 4);
        self.align_32();
        let size_pos = self.bit_pos;
        self.write_bits(0, 32);
        self.width_stack.push((new_width, size_pos));
    }

    fn end_block(&mut self) {
        let cw = self.cur_width();
        self.write_bits(0, cw);
        self.align_32();
        let (_, size_pos) = self.width_stack.pop().expect("block stack");
        let words = ((self.bit_pos - (size_pos + 32)) / 32) as u32;
        let byte_idx = size_pos / 8;
        self.bytes[byte_idx..byte_idx + 4].copy_from_slice(&words.to_le_bytes());
    }

    fn unabbrev(&mut self, code: u64, ops: &[u64]) {
        let cw = self.cur_width();
        self.write_bits(3, cw);
        self.write_vbr(code, 6);
        self.write_vbr(ops.len() as u64, 6);
        for &op in ops {
            self.write_vbr(op, 6);
        }
    }

    fn unabbrev_str(&mut self, code: u64, prefix: &[u64], s: &str) {
        let mut ops = prefix.to_vec();
        for &b in s.as_bytes() {
            ops.push(u64::from(b));
        }
        self.unabbrev(code, &ops);
    }

    fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

fn encode_dxil_sign_rotated(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v as u64) << 1) | 1
    }
}

fn build_dxil_container(bitcode: &[u8]) -> Vec<u8> {
    let prog_ver = (5u32 << 16) | (6u32 << 4); // cs_6_0
    let total_bytes = 24 + bitcode.len();
    let size_u32 = total_bytes.div_ceil(4) as u32;
    let mut dxil = Vec::with_capacity(size_u32 as usize * 4);
    dxil.extend_from_slice(&prog_ver.to_le_bytes());
    dxil.extend_from_slice(&size_u32.to_le_bytes());
    dxil.extend_from_slice(&DXIL_MAGIC.to_le_bytes());
    dxil.extend_from_slice(&0x0001_0000u32.to_le_bytes());
    dxil.extend_from_slice(&16u32.to_le_bytes());
    dxil.extend_from_slice(&(bitcode.len() as u32).to_le_bytes());
    dxil.extend_from_slice(bitcode);
    while dxil.len() % 4 != 0 {
        dxil.push(0);
    }

    let header_size = 36usize; // 32 + 1 chunk * 4
    let total_container = header_size + 8 + dxil.len();
    let mut out = Vec::with_capacity(total_container);
    out.extend_from_slice(&DXBC_MAGIC);
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(total_container as u32).to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(header_size as u32).to_le_bytes());
    out.extend_from_slice(b"DXIL");
    out.extend_from_slice(&(dxil.len() as u32).to_le_bytes());
    out.extend_from_slice(&dxil);
    out
}

/// Page 7 (`dxil-sm6`): Clean-room LLVM 3.7 Bitcode DXIL `cs_6_0` container
/// using `dx.op.threadId.i32`, `dx.op.createHandle`, and `dx.op.rawBufferStore.i32`.
#[must_use]
pub fn build_bench_dxil_sm6() -> Vec<u8> {
    let mut bw = DxilBitWriter::new();
    bw.enter_subblock(8, 4); // MODULE_BLOCK_ID

    // TYPE_BLOCK_ID_NEW (17)
    bw.enter_subblock(17, 4);
    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(7, &[8]); // 2: i8
    bw.unabbrev(7, &[1]); // 3: i1
    bw.unabbrev(6, &[]); // 4: handle
    bw.unabbrev(21, &[0, 0]); // 5: void()
    bw.unabbrev(21, &[0, 1, 1, 1]); // 6: i32(i32, i32) threadId
    bw.unabbrev(21, &[0, 4, 1, 2, 1, 1, 3]); // 7: handle(i32, i8, i32, i32, i1) createHandle
    bw.unabbrev(21, &[0, 0, 1, 4, 1, 1, 1, 1, 1, 1, 2, 1]); // 8: rawBufferStore.i32
    bw.end_block();

    // FUNCTION declarations (0..3)
    bw.unabbrev(8, &[5, 0, 0, 0]); // 0: main
    bw.unabbrev(8, &[6, 0, 1, 0]); // 1: dx.op.threadId.i32
    bw.unabbrev(8, &[7, 0, 1, 0]); // 2: dx.op.createHandle
    bw.unabbrev(8, &[8, 0, 1, 0]); // 3: dx.op.rawBufferStore.i32

    // CONSTANTS_BLOCK_ID (11), value IDs 4..20
    bw.enter_subblock(11, 4);
    bw.unabbrev(1, &[1]); // i32
    bw.unabbrev(4, &[encode_dxil_sign_rotated(0)]); // 4: 0
    bw.unabbrev(4, &[encode_dxil_sign_rotated(1)]); // 5: 1
    bw.unabbrev(4, &[encode_dxil_sign_rotated(2)]); // 6: 2
    bw.unabbrev(4, &[encode_dxil_sign_rotated(4)]); // 7: 4
    bw.unabbrev(4, &[encode_dxil_sign_rotated(8)]); // 8: 8
    bw.unabbrev(4, &[encode_dxil_sign_rotated(57)]); // 9: CREATE_HANDLE
    bw.unabbrev(4, &[encode_dxil_sign_rotated(93)]); // 10: THREAD_ID
    bw.unabbrev(4, &[encode_dxil_sign_rotated(140)]); // 11: RAW_BUFFER_STORE
    bw.unabbrev(4, &[encode_dxil_sign_rotated(128)]); // 12: 128
    bw.unabbrev(4, &[encode_dxil_sign_rotated(255)]); // 13: 255
    bw.unabbrev(
        4,
        &[encode_dxil_sign_rotated(i64::from(0xFF00_0000u32 as i32))],
    ); // 14: alpha mask
    bw.unabbrev(4, &[encode_dxil_sign_rotated(16)]); // 15: 16
    bw.unabbrev(4, &[encode_dxil_sign_rotated(2304)]); // 16: 48^2 radius^2
    bw.unabbrev(
        4,
        &[encode_dxil_sign_rotated(i64::from(0xFF40_C8F8u32 as i32))],
    ); // 17: gold RGBA8
    bw.unabbrev(4, &[encode_dxil_sign_rotated(7)]); // 18: 7
    bw.unabbrev(1, &[2]); // i8
    bw.unabbrev(4, &[encode_dxil_sign_rotated(1)]); // 19: i8 1 (UAV / mask=1)
    bw.unabbrev(1, &[3]); // i1
    bw.unabbrev(4, &[encode_dxil_sign_rotated(0)]); // 20: i1 0
    bw.end_block();

    // VALUE_SYMTAB_BLOCK_ID (14)
    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[0], "main");
    bw.unabbrev_str(1, &[1], "dx.op.threadId.i32");
    bw.unabbrev_str(1, &[2], "dx.op.createHandle");
    bw.unabbrev_str(1, &[3], "dx.op.rawBufferStore.i32");
    bw.end_block();

    // METADATA_BLOCK_ID (15)
    bw.enter_subblock(15, 4);
    bw.unabbrev_str(1, &[], "out_buf"); // md 0
    bw.unabbrev(2, &[1, 4]); // md 1: i32 0
    bw.unabbrev(2, &[1, 5]); // md 2: i32 1
    bw.unabbrev(2, &[1, 7]); // md 3: i32 4 (numThreads tag)
    bw.unabbrev(2, &[1, 8]); // md 4: i32 8
    bw.unabbrev(3, &[2, 0, 1, 2, 2, 3]); // md 5: UAV entry u0
    bw.unabbrev(3, &[6]); // md 6: uav list [md 5]
    bw.unabbrev(3, &[0, 7, 0, 0]); // md 7: dx.resources
    bw.unabbrev(3, &[5, 5, 3]); // md 8: [8, 8, 1]
    bw.unabbrev(3, &[4, 9]); // md 9: props [tag=4, md 8]
    bw.unabbrev(3, &[0, 0, 0, 0, 10]); // md 10: entryPoint
    bw.unabbrev_str(4, &[], "dx.resources");
    bw.unabbrev(10, &[7]);
    bw.unabbrev_str(4, &[], "dx.entryPoints");
    bw.unabbrev(10, &[10]);
    bw.end_block();

    // FUNCTION_BLOCK_ID (12), nv = 21
    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[1]);
    let mut nv = 21u64;
    let rel = |target: u64, cur: u64| -> u64 { cur - target };

    // 21: tx = threadId(93, 0)
    bw.unabbrev(34, &[0, 0, rel(1, nv), rel(10, nv), rel(4, nv)]);
    nv += 1;
    // 22: ty = threadId(93, 1)
    bw.unabbrev(34, &[0, 0, rel(1, nv), rel(10, nv), rel(5, nv)]);
    nv += 1;
    // 23: row = ty << 8
    bw.unabbrev(2, &[rel(22, nv), rel(8, nv), 7]);
    nv += 1;
    // 24: idx = row + tx
    bw.unabbrev(2, &[rel(23, nv), rel(21, nv), 0]);
    nv += 1;
    // 25: byte_off = idx << 2
    bw.unabbrev(2, &[rel(24, nv), rel(6, nv), 7]);
    nv += 1;
    // 26: xor_v = tx ^ ty
    bw.unabbrev(2, &[rel(21, nv), rel(22, nv), 12]);
    nv += 1;
    // 27: dx = tx - 128
    bw.unabbrev(2, &[rel(21, nv), rel(12, nv), 1]);
    nv += 1;
    // 28: dy = ty - 128
    bw.unabbrev(2, &[rel(22, nv), rel(12, nv), 1]);
    nv += 1;
    // 29: dx2 = dx * dx
    bw.unabbrev(2, &[rel(27, nv), rel(27, nv), 2]);
    nv += 1;
    // 30: dy2 = dy * dy
    bw.unabbrev(2, &[rel(28, nv), rel(28, nv), 2]);
    nv += 1;
    // 31: d2 = dx2 + dy2
    bw.unabbrev(2, &[rel(29, nv), rel(30, nv), 0]);
    nv += 1;
    // 32: ring_sh = d2 >> 7 (ashr)
    bw.unabbrev(2, &[rel(31, nv), rel(18, nv), 9]);
    nv += 1;
    // 33: ring_band = ring_sh & 255
    bw.unabbrev(2, &[rel(32, nv), rel(13, nv), 10]);
    nv += 1;
    // 34: r_raw = tx + ring_band
    bw.unabbrev(2, &[rel(21, nv), rel(33, nv), 0]);
    nv += 1;
    // 35: r_sh = r_raw >> 1
    bw.unabbrev(2, &[rel(34, nv), rel(5, nv), 8]);
    nv += 1;
    // 36: r = r_sh & 255
    bw.unabbrev(2, &[rel(35, nv), rel(13, nv), 10]);
    nv += 1;
    // 37: g_raw = xor_v ^ ring_band
    bw.unabbrev(2, &[rel(26, nv), rel(33, nv), 12]);
    nv += 1;
    // 38: g = g_raw & 255
    bw.unabbrev(2, &[rel(37, nv), rel(13, nv), 10]);
    nv += 1;
    // 39: b_sub = 255 - ty
    bw.unabbrev(2, &[rel(13, nv), rel(22, nv), 1]);
    nv += 1;
    // 40: b = b_sub & 255
    bw.unabbrev(2, &[rel(39, nv), rel(13, nv), 10]);
    nv += 1;
    // 41: g_sh = g << 8
    bw.unabbrev(2, &[rel(38, nv), rel(8, nv), 7]);
    nv += 1;
    // 42: b_sh = b << 16
    bw.unabbrev(2, &[rel(40, nv), rel(15, nv), 7]);
    nv += 1;
    // 43: rg = r | g_sh
    bw.unabbrev(2, &[rel(36, nv), rel(41, nv), 11]);
    nv += 1;
    // 44: rgb = rg | b_sh
    bw.unabbrev(2, &[rel(43, nv), rel(42, nv), 11]);
    nv += 1;
    // 45: bg_rgba = rgb | 0xFF00_0000
    bw.unabbrev(2, &[rel(44, nv), rel(14, nv), 11]);
    nv += 1;
    // 46: in_circle = icmp ult d2, 2304
    bw.unabbrev(28, &[rel(31, nv), rel(16, nv), 36]);
    nv += 1;
    // 47: rgba = select in_circle, 0xFF40_C8F8, bg_rgba
    bw.unabbrev(29, &[rel(17, nv), rel(45, nv), rel(46, nv)]);
    nv += 1;
    // 48: handle = createHandle(57, i8 1, 0, 0, i1 0)
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(2, nv),
            rel(9, nv),
            rel(19, nv),
            rel(4, nv),
            rel(4, nv),
            rel(20, nv),
        ],
    );
    nv += 1;
    // rawBufferStore(140, handle, byte_off, 0, rgba, 0, 0, 0, i8 1, 4)
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(3, nv),
            rel(11, nv),
            rel(48, nv),
            rel(25, nv),
            rel(4, nv),
            rel(47, nv),
            rel(4, nv),
            rel(4, nv),
            rel(4, nv),
            rel(19, nv),
            rel(7, nv),
        ],
    );
    bw.unabbrev(10, &[]);
    bw.end_block();
    bw.end_block();

    build_dxil_container(&bw.finish())
}

/// Page 8 (`fsr4-fg`): High-contrast moving geometric bands, foreground diamond,
/// depth, and 2D motion vectors for `Fsr4TemporalUpscaler` + `FrameGenSynthesizer`.
#[must_use]
pub fn build_bench_fsr4_fg_nyxs() -> Vec<u8> {
    let mut w: Vec<u32> = Vec::new();
    emit_compute_coords(&mut w);
    w.push(vop2(0x1A, 5, 4, inline_u32(1))); // v5 = byte_offset_8

    // Load jitter_x (v6), jitter_y (v7), phase (v8), prev_phase (v9) from SRV0 (s[20:23])
    w.extend(mubuf_off(0x0C, 6, 0, 20, 0));
    w.extend(mubuf_off(0x0C, 7, 0, 20, 4));
    w.extend(mubuf_off(0x0C, 8, 0, 20, 8));
    w.extend(mubuf_off(0x0C, 9, 0, 20, 12));
    w.push(S_WAITCNT_ZERO);

    // ndc_x, ndc_y in v10, v11 with jitter
    w.push(vop1(0x06, 38, 0));
    w.push(vop1(0x2A, 38, vgpr(38)));
    w.push(vop1(0x06, 39, 1));
    w.push(vop1(0x2A, 39, vgpr(39)));
    w.push(vop1(0x06, 10, vgpr(2)));
    w.push(vop2(0x03, 10, 10, F_HALF));
    w.push(vop2(0x03, 10, 10, vgpr(6)));
    w.push(vop2(0x08, 10, 10, vgpr(38)));
    w.push(vop2(0x08, 10, 10, F_TWO));
    w.push(vop2(0x03, 10, 10, F_NEG_ONE));

    w.push(vop1(0x06, 11, vgpr(3)));
    w.push(vop2(0x03, 11, 11, F_HALF));
    w.push(vop2(0x03, 11, 11, vgpr(7)));
    w.push(vop2(0x08, 11, 11, vgpr(39)));
    w.push(vop2(0x08, 11, 11, F_TWO));
    w.push(vop2(0x03, 11, 11, F_NEG_ONE));

    // Smooth high-contrast diagonal sine wave (avoids v_fract_f32 1-ULP step flips)
    w.push(vop1(0x01, 40, LITERAL));
    w.push(4.0f32.to_bits());
    w.push(vop2(0x08, 12, 10, vgpr(40)));
    w.push(vop2(0x08, 13, 11, vgpr(40)));
    w.push(vop2(0x03, 12, 12, vgpr(13)));
    w.push(vop2(0x03, 12, 12, vgpr(8)));
    w.push(vop1(0x35, 12, vgpr(12))); // sin in [-1, 1]
    w.push(vop2(0x08, 12, 12, F_HALF));
    w.push(vop2(0x03, 12, 12, F_HALF)); // wave in [0, 1]

    // Emerald/cyan diagonal bands
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.16f32.to_bits());
    w.push(vop2(0x08, 20, 12, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.08f32.to_bits());
    w.push(vop2(0x03, 20, 20, vgpr(40)));

    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.68f32.to_bits());
    w.push(vop2(0x08, 21, 12, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.14f32.to_bits());
    w.push(vop2(0x03, 21, 21, vgpr(40)));

    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.48f32.to_bits());
    w.push(vop2(0x08, 22, 12, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.18f32.to_bits());
    w.push(vop2(0x03, 22, 22, vgpr(40)));

    // Depth = 0.85 for background, 0.25 for foreground diamond
    w.push(vop1(0x01, 30, LITERAL));
    w.push(0.85f32.to_bits());
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.25f32.to_bits());
    w.push(vop2(0x08, 14, 8, vgpr(40))); // cx = phase * 0.25
    w.push(vop2(0x04, 15, 14, vgpr(10))); // ndc_x - cx
    w.push(vop2(0x08, 15, 15, vgpr(15)));
    w.push(vop1(0x33, 15, vgpr(15))); // |dx|
    w.push(vop2(0x08, 16, 11, vgpr(11)));
    w.push(vop1(0x33, 16, vgpr(16))); // |dy|
    w.push(vop2(0x03, 15, 15, vgpr(16)));
    w.push(vop1(0x01, 42, F_HALF)); // 0.5 exact threshold
    w.push(vopc(0x01, 42, vgpr(15))); // diamond hit
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.95f32.to_bits());
    w.push(vop2(0x01, 20, 40, vgpr(20)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.40f32.to_bits());
    w.push(vop2(0x01, 21, 40, vgpr(21)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.15f32.to_bits());
    w.push(vop2(0x01, 22, 40, vgpr(22)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.25f32.to_bits());
    w.push(vop2(0x01, 30, 40, vgpr(30)));

    // Write Depth (v30) to u1 (s[12:15]) at byte_offset v4
    w.extend(mubuf(0x1C, 30, 4, 12, true));
    // Write 2D Motion Vector (mv_x = (prev_phase - phase)*0.125*w, mv_y = 0) to u2 (s[16:19])
    w.push(vop2(0x04, 32, 8, vgpr(9))); // prev_phase - phase
    w.push(vop1(0x06, 40, 0));
    w.push(vop2(0x08, 32, 32, vgpr(40)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.125f32.to_bits());
    w.push(vop2(0x08, 32, 32, vgpr(40)));
    w.push(vop1(0x01, 33, F_ZERO));
    w.extend(mubuf(0x1D, 32, 5, 16, true));

    emit_pack_and_store_rgba8(&mut w);
    standard_bench_nyxs(&w, 0, 2, true)
}

/// Deterministic 64 KiB payload embedded as `assets/gdk_stream.bin` in `nyxia-bench.szvd`.
#[must_use]
pub fn build_gdk_stream_payload() -> Vec<u8> {
    let mut out = vec![0u8; 64 * 1024];
    for (i, b) in out.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(131) ^ (i >> 8).wrapping_mul(17)) & 0xFF) as u8;
    }
    out
}

/// Page 9 (`xbox-gdk`): Visualizes live Milestone 5C Xbox GDK, `DirectStorage`,
/// and `XAudio2` subsystem pass bars + harmonic stereo waveform.
#[must_use]
pub fn build_bench_xbox_gdk_nyxs() -> Vec<u8> {
    let mut w: Vec<u32> = Vec::new();
    emit_compute_coords(&mut w);

    // SRV0 (s[16:19]): [user_ok, task_ok, dstorage_ok, xaudio_ok, audio_peak, phase]
    w.extend(mubuf_off(0x0C, 6, 0, 12, 0)); // user_ok
    w.extend(mubuf_off(0x0C, 7, 0, 12, 4)); // task_ok
    w.extend(mubuf_off(0x0C, 8, 0, 12, 8)); // dstorage_ok
    w.extend(mubuf_off(0x0C, 9, 0, 12, 12)); // xaudio_ok
    w.extend(mubuf_off(0x0C, 10, 0, 12, 16)); // audio_peak
    w.extend(mubuf_off(0x0C, 11, 0, 12, 20)); // phase
    w.push(S_WAITCNT_ZERO);

    // u, v in v12, v13
    w.push(vop1(0x06, 38, 0));
    w.push(vop1(0x2A, 38, vgpr(38)));
    w.push(vop1(0x06, 39, 1));
    w.push(vop1(0x2A, 39, vgpr(39)));
    w.push(vop1(0x06, 12, vgpr(2)));
    w.push(vop2(0x03, 12, 12, F_HALF));
    w.push(vop2(0x08, 12, 12, vgpr(38)));
    w.push(vop1(0x06, 13, vgpr(3)));
    w.push(vop2(0x03, 13, 13, F_HALF));
    w.push(vop2(0x08, 13, 13, vgpr(39)));

    // Dark obsidian background (0.04, 0.06, 0.08)
    w.push(vop1(0x01, 20, LITERAL));
    w.push(0.04f32.to_bits());
    w.push(vop1(0x01, 21, LITERAL));
    w.push(0.06f32.to_bits());
    w.push(vop1(0x01, 22, LITERAL));
    w.push(0.08f32.to_bits());

    // 4 horizontal subsystem health bars in upper half:
    // y bands: [0.10..0.18], [0.22..0.30], [0.34..0.42], [0.46..0.54], x in [0.12..0.88]
    let bands: [(f32, f32, u32); 4] = [
        (0.10, 0.18, 6), // XUser / XSystem
        (0.22, 0.30, 7), // XTaskQueue / XAsync
        (0.34, 0.42, 8), // DirectStorage .szvd
        (0.46, 0.54, 9), // XAudio2 Stereo
    ];
    for (y0, y1, ok_vgpr) in bands {
        w.push(vop1(0x01, 43, F_ONE));
        w.push(vop1(0x01, 44, LITERAL));
        w.push(y0.to_bits());
        w.push(vopc(0x03, 13, vgpr(44)));
        w.push(vop2(0x01, 43, 43, F_ZERO));
        w.push(vop1(0x01, 44, LITERAL));
        w.push(y1.to_bits());
        w.push(vopc(0x01, 44, vgpr(13)));
        w.push(vop2(0x01, 43, 43, F_ZERO));
        w.push(vop1(0x01, 44, LITERAL));
        w.push(0.12f32.to_bits());
        w.push(vopc(0x03, 12, vgpr(44)));
        w.push(vop2(0x01, 43, 43, F_ZERO));
        w.push(vop1(0x01, 44, LITERAL));
        w.push(0.88f32.to_bits());
        w.push(vopc(0x01, 44, vgpr(12)));
        w.push(vop2(0x01, 43, 43, F_ZERO));
        w.push(vopc(0x01, 43, F_HALF)); // bar_mask in vcc

        // Pass color: (0.10, 0.85 * ok + 0.15, 0.35 * ok + 0.12)
        w.push(vop1(0x01, 40, LITERAL));
        w.push(0.12f32.to_bits());
        w.push(vop2(0x01, 20, 40, vgpr(20)));
        w.push(vop1(0x01, 41, LITERAL));
        w.push(0.76f32.to_bits());
        w.push(vop2(0x08, 40, ok_vgpr, vgpr(41)));
        w.push(vop1(0x01, 41, LITERAL));
        w.push(0.12f32.to_bits());
        w.push(vop2(0x03, 40, 40, vgpr(41)));
        w.push(vop2(0x01, 21, 40, vgpr(21)));
        w.push(vop1(0x01, 41, LITERAL));
        w.push(0.32f32.to_bits());
        w.push(vop2(0x08, 40, ok_vgpr, vgpr(41)));
        w.push(vop1(0x01, 41, LITERAL));
        w.push(0.10f32.to_bits());
        w.push(vop2(0x03, 40, 40, vgpr(41)));
        w.push(vop2(0x01, 22, 40, vgpr(22)));
    }

    // Harmonic waveform in lower half: y_wave = 0.76 + 0.14 * audio_peak * sin(u * 4.0 + phase)
    w.push(vop1(0x01, 40, LITERAL));
    w.push(4.0f32.to_bits());
    w.push(vop2(0x08, 41, 12, vgpr(40)));
    w.push(vop2(0x03, 41, 41, vgpr(11)));
    w.push(vop1(0x35, 41, vgpr(41))); // sin
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.14f32.to_bits());
    w.push(vop2(0x08, 41, 41, vgpr(40)));
    w.push(vop2(0x08, 41, 41, vgpr(10))); // * audio_peak
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.76f32.to_bits());
    w.push(vop2(0x03, 41, 41, vgpr(40)));
    w.push(vop2(0x04, 41, 41, vgpr(13))); // v - y_wave
    w.push(vop2(0x08, 41, 41, vgpr(41)));
    w.push(vop1(0x33, 41, vgpr(41))); // |v - y_wave|
    w.push(vop1(0x01, 42, LITERAL));
    w.push(0.025f32.to_bits());
    w.push(vopc(0x01, 42, vgpr(41)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.25f32.to_bits());
    w.push(vop2(0x01, 20, 40, vgpr(20)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.95f32.to_bits());
    w.push(vop2(0x01, 21, 40, vgpr(21)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0.60f32.to_bits());
    w.push(vop2(0x01, 22, 40, vgpr(22)));

    emit_pack_and_store_rgba8(&mut w);
    standard_bench_nyxs(&w, 0, 0, true)
}

/// Generate crisp 160x160 obsidian/emerald cover art PNG bytes for `nyxia-bench.szvd`.
#[must_use]
pub fn build_bench_cover_png() -> Vec<u8> {
    let w = 160usize;
    let h = 160usize;
    let mut rgba = vec![0u8; w * h * 4];
    for y in 0..h {
        for x in 0..w {
            let nx = (x as f32 + 0.5) / w as f32 * 2.0 - 1.0;
            let ny = (y as f32 + 0.5) / h as f32 * 2.0 - 1.0;
            let dist = (nx * nx + ny * ny).sqrt();
            let diamond = nx.abs() + ny.abs();

            // Obsidian base with subtle emerald radial glow
            let glow = (1.0 - (dist * 0.95).clamp(0.0, 1.0)).powf(2.0);
            let mut r = 10.0 + glow * 10.0;
            let mut g = 15.0 + glow * 90.0;
            let mut b = 14.0 + glow * 55.0;

            // Outer emerald border ring
            if (0.78..0.85).contains(&diamond) {
                r = 16.0;
                g = 185.0;
                b = 129.0;
            }
            // Inner geometric prism
            if diamond < 0.48 {
                let shade = 0.6 + 0.4 * (nx - ny);
                r = 22.0 * shade;
                g = 211.0 * shade;
                b = 153.0 * shade;
            }
            // Subtle scanline grid
            if y % 8 == 0 && x % 8 == 0 {
                g = (g + 18.0).min(255.0);
            }

            let idx = (y * w + x) * 4;
            rgba[idx] = r.clamp(0.0, 255.0) as u8;
            rgba[idx + 1] = g.clamp(0.0, 255.0) as u8;
            rgba[idx + 2] = b.clamp(0.0, 255.0) as u8;
            rgba[idx + 3] = 255;
        }
    }
    encode_rgba_png(w, h, &rgba).expect("encode bench cover PNG")
}

/// Page 10 (`dxil-sm66`): Clean-room DXIL SM 6.6 (`cs_6_6`) shader with
/// `ResourceDescriptorHeap[]` bindless indexing, structured `for` loop, and `if`/`else` branching.
#[must_use]
pub fn build_bench_dxil_sm66() -> Vec<u8> {
    include_bytes!("../shaders/dxil_sm66_bench.dxil").to_vec()
}

/// Build the clean-room 10-page `nyxia-bench.szvd` archive at `dest_szvd`.
pub fn build_bench_szvd(dest_szvd: &Path) -> Result<()> {
    if let Some(parent) = dest_szvd.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .with_context(|| format!("create parent dir for {}", dest_szvd.display()))?;
    }
    let stage = std::env::temp_dir().join(format!(
        "nyxia-bench-stage-{}-{:?}",
        std::process::id(),
        std::thread::current().id()
    ));
    let _ = fs::remove_dir_all(&stage);
    fs::create_dir_all(stage.join("assets"))?;
    fs::create_dir_all(stage.join("shaders"))?;

    let config_xml = format!(
        concat!(
            "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n",
            "<Game configVersion=\"1\">\n",
            "  <Identity Name=\"{id}\" Publisher=\"CN=Nyxia\" Version=\"0.1.0.0\"/>\n",
            "  <ExecutableList>\n",
            "    <Executable Name=\"nyxia-bench.exe\" TargetDeviceFamily=\"XboxScarlett\"/>\n",
            "  </ExecutableList>\n",
            "  <ShellVisuals DefaultDisplayName=\"{title}\" Square150x150Logo=\"assets\\cover.png\" Square44x44Logo=\"assets\\cover.png\"/>\n",
            "</Game>\n",
        ),
        id = BENCH_IDENTITY_NAME,
        title = BENCH_DISPLAY_TITLE,
    );
    fs::write(stage.join("MicrosoftGame.config"), config_xml)?;
    fs::write(
        stage.join("assets").join("cover.png"),
        build_bench_cover_png(),
    )?;
    fs::write(
        stage.join("assets").join("gdk_stream.bin"),
        build_gdk_stream_payload(),
    )?;
    fs::write(stage.join("nyxia-bench.exe"), build_homebrew_guest_pe())?;

    fs::write(
        stage.join(BenchPage::Compute.nyxs_path()),
        build_bench_compute_nyxs(),
    )?;
    fs::write(
        stage.join(BenchPage::Raster3d.nyxs_path()),
        build_bench_raster3d_nyxs(),
    )?;
    fs::write(
        stage.join(BenchPage::Textures.nyxs_path()),
        build_bench_textures_nyxs(),
    )?;
    fs::write(
        stage.join(BenchPage::Temporal.nyxs_path()),
        build_bench_temporal_nyxs(),
    )?;
    fs::write(stage.join(BenchPage::Io.nyxs_path()), build_bench_io_nyxs())?;
    fs::write(
        stage.join(BenchPage::BvhRt.nyxs_path()),
        build_bench_bvh_rt_nyxs(),
    )?;
    fs::write(
        stage.join(BenchPage::DxilSm6.nyxs_path()),
        build_bench_dxil_sm6(),
    )?;
    fs::write(
        stage.join(BenchPage::Fsr4Fg.nyxs_path()),
        build_bench_fsr4_fg_nyxs(),
    )?;
    fs::write(
        stage.join(BenchPage::XboxGdk.nyxs_path()),
        build_bench_xbox_gdk_nyxs(),
    )?;
    fs::write(
        stage.join(BenchPage::DxilSm66.nyxs_path()),
        build_bench_dxil_sm66(),
    )?;

    let res = SzvdWriter::pack_dir(&stage, dest_szvd, SzvdOptions::default());
    let _ = fs::remove_dir_all(&stage);
    res?;
    Ok(())
}

/// Locate an existing `titles/nyxia-bench.szvd` (beside the executable or in the
/// working directory) or auto-generate it cleanly into `<exe_dir>/titles/nyxia-bench.szvd`.
pub fn resolve_or_materialize_bench_szvd() -> Result<PathBuf> {
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let exe_candidate = dir.join("titles").join(BENCH_SZVD_FILENAME);
        if exe_candidate.is_file() {
            return Ok(exe_candidate);
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let cwd_candidate = cwd.join("titles").join(BENCH_SZVD_FILENAME);
        if cwd_candidate.is_file() {
            return Ok(cwd_candidate);
        }
    }

    let dest = if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        dir.join("titles").join(BENCH_SZVD_FILENAME)
    } else {
        PathBuf::from("titles").join(BENCH_SZVD_FILENAME)
    };
    build_bench_szvd(&dest)?;
    Ok(dest)
}

/// Return `true` if a library `.szvd` path corresponds to `nyxia-bench.szvd`.
#[must_use]
pub fn is_bench_szvd_path(path: &Path) -> bool {
    path.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.eq_ignore_ascii_case(BENCH_SZVD_FILENAME))
}

struct PageGpuPipeline {
    _root_sig: RootSignatureId,
    pso: ComputePipelineId,
    extra_uavs: usize,
    with_srv: bool,
}

unsafe fn com_release_ptr(ptr: *mut std::ffi::c_void) {
    if !ptr.is_null() {
        unsafe {
            let vtbl = *(ptr as *const *const nyxia_d3d12::com::IUnknownVtbl);
            ((*vtbl).release)(ptr);
        }
    }
}

/// Reusable D3D12 SM 6.6 bindless (`ResourceDescriptorHeap[]`) compute runner
/// for Page 10 (`dxil-sm66`). Keeps PSO, descriptor heap, and buffers alive across
/// warmup and measured frames so repeated dispatches have zero per-frame setup cost.
struct DxilSm66Runner {
    _dev: nyxia_d3d12::com::ComPtr<nyxia_d3d12::ID3D12Device>,
    rs_ptr: *mut std::ffi::c_void,
    pso_ptr: *mut std::ffi::c_void,
    queue_ptr: *mut std::ffi::c_void,
    alloc_ptr: *mut std::ffi::c_void,
    cl_ptr: *mut std::ffi::c_void,
    fence_ptr: *mut std::ffi::c_void,
    cb_buf: *mut std::ffi::c_void,
    srv_buf: *mut std::ffi::c_void,
    uav_buf: *mut std::ffi::c_void,
    rb_buf: *mut std::ffi::c_void,
    heap: *mut std::ffi::c_void,
    cb_va: u64,
    fence_val: u64,
}

impl DxilSm66Runner {
    fn new(host: &Arc<dyn HostGpu>, vfs: &LayeredVfs) -> Result<Self> {
        use nyxia_d3d12::blob::ID3DBlob;
        use nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList;
        use nyxia_d3d12::com::{
            IID_ID3D12COMMAND_ALLOCATOR, IID_ID3D12COMMAND_QUEUE, IID_ID3D12DESCRIPTOR_HEAP,
            IID_ID3D12FENCE, IID_ID3D12GRAPHICS_COMMAND_LIST, IID_ID3D12PIPELINE_STATE,
            IID_ID3D12RESOURCE, IID_ID3D12ROOT_SIGNATURE, S_OK,
        };
        use nyxia_d3d12::fence::ID3D12Fence;
        use nyxia_d3d12::heap::ID3D12DescriptorHeap;
        use nyxia_d3d12::queue::ID3D12CommandQueue;
        use nyxia_d3d12::resource::ID3D12Resource;
        use nyxia_d3d12::types::{
            D3D_ROOT_SIGNATURE_VERSION_1_0, D3D12_COMMAND_LIST_TYPE_DIRECT,
            D3D12_COMMAND_QUEUE_DESC, D3D12_COMPUTE_PIPELINE_STATE_DESC,
            D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC,
            D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT,
            D3D12_HEAP_TYPE_READBACK, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_BARRIER,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_DESC,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_ROOT_DESCRIPTOR, D3D12_ROOT_PARAMETER,
            D3D12_ROOT_PARAMETER_TYPE_CBV, D3D12_ROOT_PARAMETER_UNION, D3D12_ROOT_SIGNATURE_DESC,
            D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED, D3D12_SHADER_BYTECODE,
            D3D12_SHADER_RESOURCE_VIEW_DESC, D3D12_SHADER_VISIBILITY_ALL,
            D3D12_UNORDERED_ACCESS_VIEW_DESC,
        };
        use nyxia_d3d12::win64_d3d12_serialize_root_signature;
        use std::ffi::c_void;

        let shader_path = BenchPage::DxilSm66.nyxs_path();
        let handle = vfs.open(shader_path)?;
        let stat = vfs.stat(shader_path)?;
        let mut dxil_bytes = vec![0u8; stat.size as usize];
        let n = vfs.read_at(&handle, 0, &mut dxil_bytes)?;
        dxil_bytes.truncate(n);

        let dev = nyxia_d3d12::create_device(Arc::clone(host));
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        let mut pso_ptr: *mut c_void = std::ptr::null_mut();
        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        let mut fence_ptr: *mut c_void = std::ptr::null_mut();
        let mut cb_buf: *mut c_void = std::ptr::null_mut();
        let mut srv_up: *mut c_void = std::ptr::null_mut();
        let mut srv_buf: *mut c_void = std::ptr::null_mut();
        let mut uav_buf: *mut c_void = std::ptr::null_mut();
        let mut rb_buf: *mut c_void = std::ptr::null_mut();
        let mut heap: *mut c_void = std::ptr::null_mut();

        // SAFETY: All COM pointers and descriptors are created and validated through nyxia-d3d12.
        let cb_va = unsafe {
            let dvt = &*dev.vtbl;
            let dp = dev.as_void_ptr();

            let root_param = D3D12_ROOT_PARAMETER {
                parameter_type: D3D12_ROOT_PARAMETER_TYPE_CBV,
                u: D3D12_ROOT_PARAMETER_UNION {
                    descriptor: D3D12_ROOT_DESCRIPTOR {
                        shader_register: 0,
                        register_space: 0,
                    },
                },
                shader_visibility: D3D12_SHADER_VISIBILITY_ALL,
            };
            let rs_desc = D3D12_ROOT_SIGNATURE_DESC {
                num_parameters: 1,
                p_parameters: &root_param,
                num_static_samplers: 0,
                p_static_samplers: std::ptr::null(),
                flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED,
            };
            let mut rs_blob: *mut c_void = std::ptr::null_mut();
            ensure!(
                win64_d3d12_serialize_root_signature(
                    &rs_desc,
                    D3D_ROOT_SIGNATURE_VERSION_1_0,
                    &mut rs_blob,
                    std::ptr::null_mut(),
                ) == S_OK,
                "D3D12SerializeRootSignature failed for dxil-sm66"
            );
            let rs_b = &*(rs_blob as *const ID3DBlob);
            let rs_hr = (dvt.create_root_signature)(
                dp,
                0,
                ((*rs_b.vtbl).get_buffer_pointer)(rs_blob),
                ((*rs_b.vtbl).get_buffer_size)(rs_blob),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr,
            );
            com_release_ptr(rs_blob);
            ensure!(rs_hr == S_OK, "CreateRootSignature failed: 0x{rs_hr:08X}");

            let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                root_signature: rs_ptr,
                cs: D3D12_SHADER_BYTECODE {
                    shader_bytecode: dxil_bytes.as_ptr() as *const c_void,
                    byte_length: dxil_bytes.len(),
                },
                cached_pso: std::ptr::null(),
                cached_pso_size: 0,
                node_mask: 0,
                flags: 0,
            };
            ensure!(
                (dvt.create_compute_pipeline_state)(
                    dp,
                    &pso_desc,
                    &IID_ID3D12PIPELINE_STATE,
                    &mut pso_ptr,
                ) == S_OK,
                "CreateComputePipelineState failed for dxil-sm66"
            );

            let q_desc = D3D12_COMMAND_QUEUE_DESC {
                ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
                priority: 0,
                flags: 0,
                node_mask: 0,
            };
            ensure!(
                (dvt.create_command_queue)(dp, &q_desc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr)
                    == S_OK,
                "CreateCommandQueue failed"
            );
            ensure!(
                (dvt.create_command_allocator)(
                    dp,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    &IID_ID3D12COMMAND_ALLOCATOR,
                    &mut alloc_ptr,
                ) == S_OK,
                "CreateCommandAllocator failed"
            );
            ensure!(
                (dvt.create_command_list)(
                    dp,
                    0,
                    D3D12_COMMAND_LIST_TYPE_DIRECT,
                    alloc_ptr,
                    pso_ptr,
                    &IID_ID3D12GRAPHICS_COMMAND_LIST,
                    &mut cl_ptr,
                ) == S_OK,
                "CreateCommandList failed"
            );
            ensure!(
                (dvt.create_fence)(dp, 0, 0, &IID_ID3D12FENCE, &mut fence_ptr) == S_OK,
                "CreateFence failed"
            );

            const PALETTE_ENTRIES: usize = 256;
            const LUT_BYTES: u64 = (PALETTE_ENTRIES * 4) as u64;
            let pixel_bytes = (BENCH_WIDTH as u64) * (BENCH_HEIGHT as u64) * 4;
            let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
            let upload_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_UPLOAD);
            let readback_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK);

            ensure!(
                (dvt.create_committed_resource)(
                    dp,
                    &upload_hp,
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC::buffer(256, 0),
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut cb_buf,
                ) == S_OK,
                "CreateCommittedResource cb_buf failed"
            );
            ensure!(
                (dvt.create_committed_resource)(
                    dp,
                    &upload_hp,
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC::buffer(LUT_BYTES, 0),
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut srv_up,
                ) == S_OK,
                "CreateCommittedResource srv_up failed"
            );
            ensure!(
                (dvt.create_committed_resource)(
                    dp,
                    &default_hp,
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC::buffer(LUT_BYTES, 0),
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut srv_buf,
                ) == S_OK,
                "CreateCommittedResource srv_buf failed"
            );
            ensure!(
                (dvt.create_committed_resource)(
                    dp,
                    &default_hp,
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC::buffer(
                        pixel_bytes,
                        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    ),
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut uav_buf,
                ) == S_OK,
                "CreateCommittedResource uav_buf failed"
            );
            ensure!(
                (dvt.create_committed_resource)(
                    dp,
                    &readback_hp,
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC::buffer(pixel_bytes, 0),
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    std::ptr::null(),
                    &IID_ID3D12RESOURCE,
                    &mut rb_buf,
                ) == S_OK,
                "CreateCommittedResource rb_buf failed"
            );

            // Populate 256-entry RGBA8 palette LUT once.
            let sup_vt = &*(*(srv_up as *const ID3D12Resource)).vtbl;
            let mut sup_map: *mut c_void = std::ptr::null_mut();
            ensure!(
                (sup_vt.map)(srv_up, 0, std::ptr::null(), &mut sup_map) == S_OK,
                "Map srv_up failed"
            );
            let mut palette = [0u32; PALETTE_ENTRIES];
            for (i, slot) in palette.iter_mut().enumerate() {
                let t = (i as f32) / 255.0;
                let r = (20.0 + 180.0 * (0.5 + 0.5 * (t * 6.283_185 + 0.2).sin())) as u32;
                let g = (40.0 + 200.0 * t.powf(0.75)) as u32;
                let b = (70.0 + 175.0 * (0.5 + 0.5 * (t * 4.5 + 1.8).cos())) as u32;
                *slot = 0xFF00_0000 | ((b & 0xFF) << 16) | ((g & 0xFF) << 8) | (r & 0xFF);
            }
            std::ptr::copy_nonoverlapping(
                palette.as_ptr() as *const u8,
                sup_map as *mut u8,
                LUT_BYTES as usize,
            );
            (sup_vt.unmap)(srv_up, 0, std::ptr::null());

            ensure!(
                (dvt.create_descriptor_heap)(
                    dp,
                    &D3D12_DESCRIPTOR_HEAP_DESC {
                        ty: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        num_descriptors: 2,
                        flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        node_mask: 0,
                    },
                    &IID_ID3D12DESCRIPTOR_HEAP,
                    &mut heap,
                ) == S_OK,
                "CreateDescriptorHeap failed"
            );
            let hvt = &*(*(heap as *const ID3D12DescriptorHeap)).vtbl;
            let cpu0 = (hvt.get_cpu_handle)(heap);
            let cpu1 = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu0.ptr + 32 };
            (dvt.create_shader_resource_view)(
                dp,
                srv_buf,
                &D3D12_SHADER_RESOURCE_VIEW_DESC {
                    format: 0,
                    view_dimension: 1, // BUFFER
                    shader_4_component_mapping: 0x1688,
                    first_element_or_mip: 0,
                    num_elements_or_mips: PALETTE_ENTRIES as u32,
                    structure_byte_stride: 0,
                },
                cpu0,
            );
            (dvt.create_unordered_access_view)(
                dp,
                uav_buf,
                std::ptr::null_mut(),
                &D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    format: 0,
                    view_dimension: 1, // BUFFER
                    first_element_or_mip: 0,
                    num_elements_or_plane: BENCH_WIDTH * BENCH_HEIGHT,
                    structure_byte_stride: 0,
                },
                cpu1,
            );

            // Upload palette LUT once and transition srv_buf to NON_PIXEL_SHADER_RESOURCE.
            let cl_vt = &*(*(cl_ptr as *const ID3D12GraphicsCommandList)).vtbl;
            (cl_vt.copy_buffer_region)(cl_ptr, srv_buf, 0, srv_up, 0, LUT_BYTES);
            let to_srv = D3D12_RESOURCE_BARRIER::transition(
                srv_buf,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            );
            (cl_vt.resource_barrier)(cl_ptr, 1, &to_srv);
            ensure!((cl_vt.close)(cl_ptr) == S_OK, "CommandList Close failed");

            let q_vt = &*(*(queue_ptr as *const ID3D12CommandQueue)).vtbl;
            let lists = [cl_ptr];
            (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
            ensure!(
                (q_vt.signal)(queue_ptr, fence_ptr, 1) == S_OK,
                "Queue Signal failed"
            );
            let f_vt = &*(*(fence_ptr as *const ID3D12Fence)).vtbl;
            ensure!(
                (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()) == S_OK,
                "Fence SetEventOnCompletion failed"
            );
            com_release_ptr(srv_up);

            let cb_vt = &*(*(cb_buf as *const ID3D12Resource)).vtbl;
            (cb_vt.get_gpu_virtual_address)(cb_buf)
        };

        Ok(Self {
            _dev: dev,
            rs_ptr,
            pso_ptr,
            queue_ptr,
            alloc_ptr,
            cl_ptr,
            fence_ptr,
            cb_buf,
            srv_buf,
            uav_buf,
            rb_buf,
            heap,
            cb_va,
            fence_val: 1,
        })
    }

    fn render_frame(
        &mut self,
        width: u32,
        height: u32,
        workload: u32,
        frame_idx: u64,
        out_rgba: &mut Vec<u8>,
    ) -> Result<()> {
        use nyxia_d3d12::allocator::ID3D12CommandAllocator;
        use nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList;
        use nyxia_d3d12::com::S_OK;
        use nyxia_d3d12::fence::ID3D12Fence;
        use nyxia_d3d12::queue::ID3D12CommandQueue;
        use nyxia_d3d12::resource::ID3D12Resource;
        use nyxia_d3d12::types::{
            D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        };
        use std::ffi::c_void;

        let buf_bytes = (width as u64) * (height as u64) * 4;
        // SAFETY: All COM pointers are owned by `self` and valid until `Drop`.
        unsafe {
            let cb_vt = &*(*(self.cb_buf as *const ID3D12Resource)).vtbl;
            let mut cb_map: *mut c_void = std::ptr::null_mut();
            ensure!(
                (cb_vt.map)(self.cb_buf, 0, std::ptr::null(), &mut cb_map) == S_OK,
                "Map cb_buf failed"
            );
            let cb_words: [u32; 8] = [
                width,
                height,
                frame_idx as u32,
                workload,
                0, // srv_idx
                1, // uav_idx
                0,
                0,
            ];
            std::ptr::copy_nonoverlapping(
                cb_words.as_ptr() as *const u8,
                cb_map as *mut u8,
                std::mem::size_of_val(&cb_words),
            );
            (cb_vt.unmap)(self.cb_buf, 0, std::ptr::null());

            let alloc_vt = &*(*(self.alloc_ptr as *const ID3D12CommandAllocator)).vtbl;
            ensure!(
                (alloc_vt.reset)(self.alloc_ptr) == S_OK,
                "CommandAllocator Reset failed"
            );
            let cl_vt = &*(*(self.cl_ptr as *const ID3D12GraphicsCommandList)).vtbl;
            ensure!(
                (cl_vt.reset)(self.cl_ptr, self.alloc_ptr, self.pso_ptr) == S_OK,
                "CommandList Reset failed"
            );

            (cl_vt.set_pipeline_state)(self.cl_ptr, self.pso_ptr);
            (cl_vt.set_compute_root_signature)(self.cl_ptr, self.rs_ptr);
            let heaps = [self.heap];
            (cl_vt.set_descriptor_heaps)(self.cl_ptr, 1, heaps.as_ptr());
            (cl_vt.set_compute_root_constant_buffer_view)(self.cl_ptr, 0, self.cb_va);
            (cl_vt.dispatch)(self.cl_ptr, width.div_ceil(8), height.div_ceil(8), 1);

            let to_src = D3D12_RESOURCE_BARRIER::transition(
                self.uav_buf,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            );
            (cl_vt.resource_barrier)(self.cl_ptr, 1, &to_src);
            (cl_vt.copy_buffer_region)(self.cl_ptr, self.rb_buf, 0, self.uav_buf, 0, buf_bytes);
            let to_uav = D3D12_RESOURCE_BARRIER::transition(
                self.uav_buf,
                D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            (cl_vt.resource_barrier)(self.cl_ptr, 1, &to_uav);
            ensure!(
                (cl_vt.close)(self.cl_ptr) == S_OK,
                "CommandList Close failed"
            );

            let q_vt = &*(*(self.queue_ptr as *const ID3D12CommandQueue)).vtbl;
            let lists = [self.cl_ptr];
            (q_vt.execute_command_lists)(self.queue_ptr, 1, lists.as_ptr());
            self.fence_val += 1;
            ensure!(
                (q_vt.signal)(self.queue_ptr, self.fence_ptr, self.fence_val) == S_OK,
                "Queue Signal failed"
            );
            let f_vt = &*(*(self.fence_ptr as *const ID3D12Fence)).vtbl;
            ensure!(
                (f_vt.set_event_on_completion)(
                    self.fence_ptr,
                    self.fence_val,
                    std::ptr::null_mut()
                ) == S_OK,
                "Fence SetEventOnCompletion failed"
            );

            let rb_vt = &*(*(self.rb_buf as *const ID3D12Resource)).vtbl;
            let mut rb_map: *mut c_void = std::ptr::null_mut();
            ensure!(
                (rb_vt.map)(self.rb_buf, 0, std::ptr::null(), &mut rb_map) == S_OK,
                "Map rb_buf failed"
            );
            out_rgba.resize(buf_bytes as usize, 0);
            std::ptr::copy_nonoverlapping(
                rb_map as *const u8,
                out_rgba.as_mut_ptr(),
                buf_bytes as usize,
            );
            (rb_vt.unmap)(self.rb_buf, 0, std::ptr::null());
        }
        Ok(())
    }
}

impl Drop for DxilSm66Runner {
    fn drop(&mut self) {
        // SAFETY: Releases all D3D12 COM objects created in `new` in reverse creation order.
        unsafe {
            com_release_ptr(self.rb_buf);
            com_release_ptr(self.uav_buf);
            com_release_ptr(self.srv_buf);
            com_release_ptr(self.cb_buf);
            com_release_ptr(self.heap);
            com_release_ptr(self.fence_ptr);
            com_release_ptr(self.cl_ptr);
            com_release_ptr(self.alloc_ptr);
            com_release_ptr(self.queue_ptr);
            com_release_ptr(self.pso_ptr);
            com_release_ptr(self.rs_ptr);
        }
    }
}

fn create_page_pipeline(
    host: &Arc<dyn HostGpu>,
    cache: &ShaderCache,
    vfs: &LayeredVfs,
    page: BenchPage,
) -> Result<PageGpuPipeline> {
    let shader_path = page.nyxs_path();
    let handle = vfs.open(shader_path)?;
    let stat = vfs.stat(shader_path)?;
    let mut shader_bytes = vec![0u8; stat.size as usize];
    let n = vfs.read_at(&handle, 0, &mut shader_bytes)?;
    shader_bytes.truncate(n);

    let extra_uavs = match page {
        BenchPage::Temporal | BenchPage::Fsr4Fg => 2,
        _ => 0,
    };
    let with_srv = !matches!(page, BenchPage::Compute | BenchPage::DxilSm6);

    let spirv_words = if page == BenchPage::DxilSm6 {
        let nyrs_root_sig = NyrsRootSignature {
            parameters: vec![
                RootParamMeta::Constants {
                    shader_register: 0,
                    register_space: 0,
                    dword_count: 4,
                },
                RootParamMeta::Uav {
                    shader_register: 0,
                    register_space: 0,
                },
            ],
            static_samplers: Vec::new(),
        };
        compile_dxil_to_spirv(&shader_bytes, ShaderStage::Compute, Some(&nyrs_root_sig))?
    } else {
        cache
            .get_or_compile(&shader_bytes, ShaderStage::Compute)?
            .to_vec()
    };

    let mut params = vec![
        RootParameter::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 4,
        },
        RootParameter::Uav {
            shader_register: 0,
            register_space: 0,
        },
    ];
    for i in 0..extra_uavs {
        params.push(RootParameter::Uav {
            shader_register: (1 + i) as u32,
            register_space: 0,
        });
    }
    if with_srv {
        params.push(RootParameter::Srv {
            shader_register: 0,
            register_space: 0,
        });
    }

    let root_sig = host.create_root_signature(&RootSignatureDesc::new(&params))?;
    let pso = host.create_compute_pipeline(&ComputePipelineDesc::new(
        root_sig,
        ShaderDesc::new(
            ShaderStage::Compute,
            ShaderCode::Spirv(&spirv_words),
            "main",
        ),
    ))?;

    Ok(PageGpuPipeline {
        _root_sig: root_sig,
        pso,
        extra_uavs,
        with_srv,
    })
}

#[derive(Debug, Clone, Copy)]
struct XboxGdkDiagResult {
    user_ok: bool,
    task_ok: bool,
    dstorage_ok: bool,
    xaudio_ok: bool,
    audio_peak: f32,
}

fn fill_srv_payload_for_page(
    page: BenchPage,
    frame_idx: u64,
    jitter: [f32; 2],
    gp: &GamepadState,
    audio_peak: f32,
    vfs_ok: bool,
    gdk_diag: &XboxGdkDiagResult,
) -> Vec<u8> {
    let mut floats: Vec<f32> = Vec::new();
    match page {
        BenchPage::Compute | BenchPage::DxilSm6 | BenchPage::DxilSm66 => {}
        BenchPage::Raster3d => {
            let angle = (frame_idx as f32) * 0.05;
            floats.extend_from_slice(&[angle.sin(), angle.cos(), 0.0, 0.0]);
        }
        BenchPage::Textures => {
            // 16x16 procedural RGBA8-packed u32 texels
            let mut words = Vec::with_capacity(256);
            for ty in 0..16u32 {
                for tx in 0..16u32 {
                    let r = ((tx * 16) ^ (ty * 16)) & 0xFF;
                    let g = (ty * 16) & 0xFF;
                    let b = (tx * 16) & 0xFF;
                    words.push(0xFF00_0000 | (b << 16) | (g << 8) | r);
                }
            }
            let mut bytes = Vec::with_capacity(words.len() * 4);
            for w in words {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            return bytes;
        }
        BenchPage::Temporal => {
            let phase = (frame_idx as f32) * 0.08;
            let prev_phase = if frame_idx == 0 {
                phase
            } else {
                ((frame_idx - 1) as f32) * 0.08
            };
            floats.extend_from_slice(&[jitter[0], jitter[1], phase, prev_phase]);
        }
        BenchPage::Fsr4Fg => {
            let phase = (frame_idx as f32) * 0.16;
            let prev_phase = if frame_idx == 0 {
                phase
            } else {
                ((frame_idx - 1) as f32) * 0.16
            };
            floats.extend_from_slice(&[jitter[0], jitter[1], phase, prev_phase]);
        }
        BenchPage::Io => {
            let stick_x = (gp.thumb_lx as f32) / 32768.0;
            let stick_y = normalize_stick_y(gp.thumb_ly);
            let lt_norm = f32::from(gp.left_trigger) / 255.0;
            let rt_norm = f32::from(gp.right_trigger) / 255.0;
            let btn_norm = if gp.buttons != 0 { 1.0f32 } else { 0.0 };
            let activity = btn_norm.max(lt_norm).max(rt_norm);
            let vfs_flag = if vfs_ok { 1.0 } else { 0.0 };
            let phase = (frame_idx as f32) * 0.07;
            floats.extend_from_slice(&[activity, stick_x, stick_y, audio_peak, vfs_flag, phase]);
        }
        BenchPage::BvhRt => {
            let t = (frame_idx as f32) * 0.04;
            let s0_x = -0.42 + 0.12 * t.sin();
            let s0_y = 0.08 + 0.06 * t.cos();
            let s0_z = -0.25;
            let s0_r2 = 0.44 * 0.44;
            let s1_x = 0.48 - 0.10 * t.sin();
            let s1_y = -0.04;
            let s1_z = -0.45 + 0.12 * t.cos();
            let s1_r2 = 0.34 * 0.34;
            floats.extend_from_slice(&[
                s0_x, s0_y, s0_z, s0_r2, s1_x, s1_y, s1_z, s1_r2, -1.2, -0.65, -1.2, 1.2, 0.85, 0.6,
            ]);
        }
        BenchPage::XboxGdk => {
            let phase = (frame_idx as f32) * 0.08;
            floats.extend_from_slice(&[
                if gdk_diag.user_ok { 1.0 } else { 0.0 },
                if gdk_diag.task_ok { 1.0 } else { 0.0 },
                if gdk_diag.dstorage_ok { 1.0 } else { 0.0 },
                if gdk_diag.xaudio_ok { 1.0 } else { 0.0 },
                gdk_diag.audio_peak,
                phase,
            ]);
        }
    }
    let mut bytes = vec![0u8; (floats.len() * 4).max(256)];
    for (i, f) in floats.iter().enumerate() {
        bytes[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
    }
    bytes
}

fn open_bench_vfs() -> Result<(Arc<LayeredVfs>, bool)> {
    let temp_szvd = std::env::temp_dir().join(format!(
        "nyxia-bench-rt-{}-{:?}.szvd",
        std::process::id(),
        std::thread::current().id()
    ));
    let bench_path = match resolve_or_materialize_bench_szvd() {
        Ok(p) => p,
        Err(_) => {
            build_bench_szvd(&temp_szvd)?;
            temp_szvd.clone()
        }
    };
    let reader = SzvdReader::open(&bench_path)?;
    let vfs_ok = reader.verify().is_ok();
    let vfs = Arc::new(LayeredVfs::new(vec![Arc::new(reader)])?);
    let _ = fs::remove_file(&temp_szvd);
    Ok((vfs, vfs_ok))
}

fn exercise_xbox_gdk_diagnostics(vfs: &Arc<LayeredVfs>) -> XboxGdkDiagResult {
    use std::ffi::c_void;

    let vfs_dyn: Arc<dyn TitleVfs> = Arc::clone(vfs) as Arc<dyn TitleVfs>;
    let ctx = KernelContext::new(
        vfs_dyn,
        Arc::from(default_memory()),
        Arc::from(default_clock()),
    );
    let _guard = KernelContext::enter(&ctx);

    // 1. XGameRuntimeInitialize + XSystemGetDeviceType + XTaskQueue + XUserAddAsync
    let mut user_ok = false;
    let mut task_ok = false;
    if win64_xgame_runtime_initialize() == S_OK {
        let dev_ok = win64_xsystem_get_device_type() == XSYSTEM_DEVICE_TYPE_XBOX_SERIES_X;

        let mut queue: XTaskQueueHandle = std::ptr::null_mut();
        let q_ok = unsafe {
            win64_xtask_queue_create(
                XTaskQueueDispatchMode::Manual as u32,
                XTaskQueueDispatchMode::Manual as u32,
                &mut queue,
            )
        } == S_OK
            && !queue.is_null();

        if q_ok {
            let cb_ran = AtomicBool::new(false);
            nyxia_guest_fn! {
            unsafe extern "win64" fn on_user_added(block: *mut XAsyncBlock) {
                            unsafe {
                                let flag = &*((*block).context as *const AtomicBool);
                                flag.store(true, Ordering::Release);
                            }
                        }
            }
            let mut async_block = XAsyncBlock {
                queue,
                context: (&cb_ran as *const AtomicBool) as *mut c_void,
                callback: Some(on_user_added),
                internal: [0u8; 32],
            };
            let add_ok = unsafe { win64_xuser_add_async(0, &mut async_block) } == S_OK
                && unsafe { win64_xasync_wait(&mut async_block, 1_000) } == S_OK;
            let dispatched =
                win64_xtask_queue_dispatch(queue, XTaskQueuePort::Completion as u32, 0);
            task_ok = add_ok && dispatched && cb_ran.load(Ordering::Acquire);

            let mut user_handle: XUserHandle = std::ptr::null_mut();
            if unsafe { win64_xuser_add_result(&mut async_block, &mut user_handle) } == S_OK
                && !user_handle.is_null()
            {
                let mut tag_buf = [0u8; 32];
                let mut written = 0usize;
                let tag_ok = unsafe {
                    win64_xuser_get_gamertag(
                        user_handle,
                        0,
                        tag_buf.len(),
                        tag_buf.as_mut_ptr(),
                        &mut written,
                    )
                } == S_OK
                    && written > 0
                    && tag_buf[..written - 1] == *b"NyxiaPlayer";
                user_ok = dev_ok && tag_ok;
                let _ = win64_xuser_close_handle(user_handle);
            }
            let _ = win64_xtask_queue_close_handle(queue);
        }
    }

    // 2. DirectStorage readback from nyxia-bench.szvd (assets/gdk_stream.bin)
    #[repr(C)]
    struct ComObject<V> {
        lp_vtbl: *const V,
    }
    let mut dstorage_ok = false;
    let exports = KernelContext::default_exports();
    if let Some(get_factory_addr) = exports.resolve(
        "dstorage.dll",
        &ImportSymbol::Name {
            name: "DStorageGetFactory".into(),
            hint: 0,
        },
    ) {
        if let Some(set_cfg_addr) = exports.resolve(
            "dstorage.dll",
            &ImportSymbol::Name {
                name: "DStorageSetConfiguration".into(),
                hint: 0,
            },
        ) {
            let dstorage_set_cfg: nyxia_guest_fn_ptr!(
                unsafe extern "win64" fn(*const DStorageConfiguration) -> i32
            ) = unsafe { std::mem::transmute(set_cfg_addr) };
            let cfg = DStorageConfiguration::default();
            unsafe {
                let _ = dstorage_set_cfg(&cfg);
            }
        }
        let dstorage_get_factory: nyxia_guest_fn_ptr!(
            unsafe extern "win64" fn(*const u8, *mut *mut c_void) -> i32
        ) = unsafe { std::mem::transmute(get_factory_addr) };
        let mut factory_ptr: *mut c_void = std::ptr::null_mut();
        if unsafe { dstorage_get_factory(std::ptr::null(), &mut factory_ptr) } == S_OK
            && !factory_ptr.is_null()
        {
            let factory = unsafe { &*(factory_ptr as *const ComObject<IDStorageFactoryVtbl>) };
            let factory_vtbl = unsafe { &*factory.lp_vtbl };
            let path_w: Vec<u16> = "D:\\assets\\gdk_stream.bin\0".encode_utf16().collect();
            let mut file_ptr: *mut c_void = std::ptr::null_mut();
            if unsafe {
                (factory_vtbl.open_file)(
                    factory_ptr,
                    path_w.as_ptr(),
                    std::ptr::null(),
                    &mut file_ptr,
                )
            } == S_OK
                && !file_ptr.is_null()
            {
                let q_desc = DStorageQueueDesc {
                    source_type: DSTORAGE_REQUEST_SOURCE_FILE,
                    capacity: 16,
                    priority: 0,
                    name: std::ptr::null(),
                    device: std::ptr::null_mut(),
                };
                let mut queue_ptr: *mut c_void = std::ptr::null_mut();
                let mut status_ptr: *mut c_void = std::ptr::null_mut();
                let q_ok = unsafe {
                    (factory_vtbl.create_queue)(
                        factory_ptr,
                        &q_desc,
                        std::ptr::null(),
                        &mut queue_ptr,
                    )
                } == S_OK
                    && !queue_ptr.is_null();
                let s_ok = unsafe {
                    (factory_vtbl.create_status_array)(
                        factory_ptr,
                        2,
                        std::ptr::null(),
                        std::ptr::null(),
                        &mut status_ptr,
                    )
                } == S_OK
                    && !status_ptr.is_null();
                if q_ok && s_ok {
                    let expected = build_gdk_stream_payload();
                    let mut guest_buf = vec![0u8; expected.len()];
                    let req = DStorageRequest {
                        options: DStorageRequestOptions::new(
                            DSTORAGE_REQUEST_SOURCE_FILE,
                            DSTORAGE_REQUEST_DESTINATION_MEMORY,
                            0,
                        ),
                        source: DStorageSource {
                            file: DStorageSourceFile {
                                source: file_ptr,
                                offset: 0,
                                size: expected.len() as u32,
                            },
                        },
                        destination: DStorageDestination {
                            memory: DStorageDestinationMemory {
                                buffer: guest_buf.as_mut_ptr() as *mut c_void,
                                size: expected.len() as u32,
                            },
                        },
                        uncompressed_size: expected.len() as u32,
                        cancellation_tag: 0x52,
                        name: std::ptr::null(),
                    };
                    let queue = unsafe { &*(queue_ptr as *const ComObject<IDStorageQueueVtbl>) };
                    let queue_vtbl = unsafe { &*queue.lp_vtbl };
                    let status =
                        unsafe { &*(status_ptr as *const ComObject<IDStorageStatusArrayVtbl>) };
                    let status_vtbl = unsafe { &*status.lp_vtbl };
                    unsafe {
                        (queue_vtbl.enqueue_request)(queue_ptr, &req);
                        (queue_vtbl.enqueue_status)(queue_ptr, status_ptr, 0);
                        (queue_vtbl.submit)(queue_ptr);
                        if (status_vtbl.is_complete)(status_ptr, 0)
                            && (status_vtbl.get_hresult)(status_ptr, 0) == S_OK
                        {
                            dstorage_ok = guest_buf == expected;
                        }
                        (status_vtbl.release)(status_ptr);
                        (queue_vtbl.release)(queue_ptr);
                    }
                }
                let file = unsafe { &*(file_ptr as *const ComObject<IDStorageFileVtbl>) };
                let file_vtbl = unsafe { &*file.lp_vtbl };
                unsafe {
                    (file_vtbl.release)(file_ptr);
                }
            }
            unsafe {
                (factory_vtbl.release)(factory_ptr);
            }
        }
    }

    // 3. XAudio2 deterministic stereo PCM16 chord -> RingBufferAudio
    let mut xaudio_ok = false;
    let mut audio_peak = 0.0f32;
    if let Some(create_addr) = exports.resolve(
        "xaudio2_9.dll",
        &ImportSymbol::Name {
            name: "XAudio2Create".into(),
            hint: 0,
        },
    ) {
        let xaudio2_create: nyxia_guest_fn_ptr!(
            unsafe extern "win64" fn(*mut *mut c_void, u32, u32) -> i32
        ) = unsafe { std::mem::transmute(create_addr) };
        let mut xa2_ptr: *mut c_void = std::ptr::null_mut();
        if unsafe { xaudio2_create(&mut xa2_ptr, 0, 0) } == S_OK && !xa2_ptr.is_null() {
            let xa2 = unsafe { &*(xa2_ptr as *const ComObject<IXAudio2Vtbl>) };
            let vtbl = unsafe { &*xa2.lp_vtbl };
            let mut master_ptr: *mut c_void = std::ptr::null_mut();
            if unsafe {
                (vtbl.create_mastering_voice)(
                    xa2_ptr,
                    &mut master_ptr,
                    2,
                    48_000,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                )
            } == S_OK
                && !master_ptr.is_null()
            {
                let fmt_pcm16 = WaveFormatEx {
                    w_format_tag: WAVE_FORMAT_PCM,
                    n_channels: 2,
                    n_samples_per_sec: 48_000,
                    n_avg_bytes_per_sec: 48_000 * 4,
                    n_block_align: 4,
                    w_bits_per_sample: 16,
                    cb_size: 0,
                };
                let mut src_ptr: *mut c_void = std::ptr::null_mut();
                if unsafe {
                    (vtbl.create_source_voice)(
                        xa2_ptr,
                        &mut src_ptr,
                        &fmt_pcm16,
                        0,
                        2.0,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                    )
                } == S_OK
                    && !src_ptr.is_null()
                {
                    let mut pcm16 = Vec::with_capacity(512 * 2);
                    for i in 0..512usize {
                        let t = i as f32 / 48_000.0;
                        let s_l = ((t * 440.0 * std::f32::consts::TAU).sin() * 0.45
                            + (t * 659.25 * std::f32::consts::TAU).sin() * 0.35)
                            * 24_000.0;
                        let s_r = ((t * 554.37 * std::f32::consts::TAU).sin() * 0.45
                            + (t * 659.25 * std::f32::consts::TAU).sin() * 0.35)
                            * 24_000.0;
                        pcm16.push(s_l.round() as i16);
                        pcm16.push(s_r.round() as i16);
                    }
                    let pcm_bytes: Vec<u8> = pcm16.iter().flat_map(|s| s.to_le_bytes()).collect();
                    let buf = XAudio2Buffer {
                        flags: 0,
                        audio_bytes: pcm_bytes.len() as u32,
                        p_audio_data: pcm_bytes.as_ptr(),
                        play_begin: 0,
                        play_length: 0,
                        loop_begin: 0,
                        loop_length: 0,
                        loop_count: 0,
                        p_context: std::ptr::null_mut(),
                    };
                    let src = unsafe { &*(src_ptr as *const ComObject<IXAudio2SourceVoiceVtbl>) };
                    let src_vtbl = unsafe { &*src.lp_vtbl };
                    unsafe {
                        let _ = (src_vtbl.submit_source_buffer)(src_ptr, &buf, std::ptr::null());
                        let _ = (src_vtbl.start)(src_ptr, 0, 0);
                        (src_vtbl.base.destroy_voice)(src_ptr);
                    }
                    let mut drained = vec![0.0f32; 512 * 2];
                    let count = ctx.audio().drain_pcm_f32(&mut drained);
                    if count > 0 {
                        audio_peak = drained[..count]
                            .iter()
                            .fold(0.0f32, |acc, &v| acc.max(v.abs()))
                            .clamp(0.0, 1.0);
                        xaudio_ok = audio_peak > 0.05;
                    }
                }
                let master =
                    unsafe { &*(master_ptr as *const ComObject<IXAudio2MasteringVoiceVtbl>) };
                let master_vtbl = unsafe { &*master.lp_vtbl };
                unsafe {
                    (master_vtbl.base.destroy_voice)(master_ptr);
                }
            }
            unsafe {
                (vtbl.release)(xa2_ptr);
            }
        }
    }

    XboxGdkDiagResult {
        user_ok,
        task_ok,
        dstorage_ok,
        xaudio_ok,
        audio_peak,
    }
}

fn exercise_io_diagnostics(vfs_ok: bool) -> f32 {
    let mut peak = 0.75f32;
    if let Ok(audio) = RingBufferAudio::new(48_000, 2, 2048) {
        let mut samples = [0.0f32; 256];
        for (i, s) in samples.iter_mut().enumerate() {
            let phase = (i as f32) * (440.0 * std::f32::consts::TAU / 48_000.0);
            *s = phase.sin() * 0.8;
        }
        let _ = audio.submit_pcm_f32(&samples);
        let mut drained = [0.0f32; 256];
        let count = audio.drain_pcm_f32(&mut drained);
        if count > 0 {
            peak = drained
                .iter()
                .fold(0.0f32, |acc, &v| acc.max(v.abs()))
                .clamp(0.1, 1.0);
        }
    }
    if !vfs_ok {
        peak *= 0.5;
    }
    peak
}

/// Return `true` when validation was requested and `VK_LAYER_KHRONOS_validation`
/// is actually installed on the host Vulkan loader.
fn is_validation_layer_active(vk_ctx: &GantryContext, validation_requested: bool) -> bool {
    validation_requested
        && unsafe { vk_ctx.entry.enumerate_instance_layer_properties() }
            .map(|layers| {
                layers.iter().any(|layer| {
                    // SAFETY: Vulkan guarantees `layer_name` is a NUL-terminated C string.
                    unsafe { std::ffi::CStr::from_ptr(layer.layer_name.as_ptr()) }.to_string_lossy()
                        == "VK_LAYER_KHRONOS_validation"
                })
            })
            .unwrap_or(false)
}

/// Run the full 9-page (or single-page) benchmark suite on Gantry `VkHost`,
/// optionally dumping PNGs into `dump_dir`, and returning a privacy-safe [`BenchSuiteReport`].
fn normalize_stick_y(thumb_ly: i16) -> f32 {
    let y = -(thumb_ly as f32) / 32768.0;
    if y == 0.0 { 0.0 } else { y }
}

fn compute_frame_timing_stats(frame_times_ms: &[f64]) -> (f64, f64, f64, f64) {
    if frame_times_ms.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let mut sorted: Vec<f64> = frame_times_ms
        .iter()
        .copied()
        .map(|v| v.max(1e-6))
        .collect();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let median_ms = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    };
    let p95_idx = ((0.95 * n as f64).ceil() as usize)
        .saturating_sub(1)
        .min(n - 1);
    let p95_ms = sorted[p95_idx];
    let avg_ms = sorted.iter().sum::<f64>() / n as f64;
    let uncapped_fps = 1000.0 / median_ms.max(1e-6);
    (median_ms, p95_ms, avg_ms, uncapped_fps)
}

pub fn run_bench_suite(
    pages: &[BenchPage],
    frames_per_page: u64,
    warmup_frames: Option<u64>,
    device: Option<usize>,
    validation: bool,
    dump_dir: Option<&Path>,
    upscaler_backend: UpscalerBackend,
    upscaler_quality: UpscalerQuality,
    workload_level: u32,
) -> Result<BenchSuiteReport> {
    ensure!(
        !pages.is_empty(),
        "at least one bench page must be selected"
    );
    let frames_per_page = frames_per_page.max(1);
    let requested_warmup = warmup_frames.unwrap_or(if frames_per_page > 1 { 10 } else { 0 });
    let (vfs, vfs_ok) = open_bench_vfs()?;

    let vk_ctx = GantryContext::new(validation, device, None)
        .map_err(|e| anyhow!("Vulkan 1.3 initialization failed: {e}"))?;
    let validation_active = is_validation_layer_active(&vk_ctx, validation);
    let host: Arc<dyn HostGpu> =
        Arc::new(VkHost::new(vk_ctx).map_err(|e| anyhow!("Gantry VkHost creation failed: {e}"))?);

    let adapter = host.adapter_info();
    let dev = host.device_info();
    let features = host.features();
    let (fsr4_tier, fsr4_label) =
        Fsr4Tier::classify_with_pci(&adapter.name, adapter.vendor_id, adapter.device_id);

    let cache = ShaderCache::new();
    let max_pixels = (BENCH_WIDTH as u64) * (BENCH_HEIGHT as u64);
    let uav_usage = BufferUsage {
        copy_source: true,
        shader_read: true,
        unordered_access: true,
        ..BufferUsage::NONE
    };
    let color_uav = host.create_buffer(
        &BufferDesc::new(max_pixels * 4, uav_usage).in_memory(MemoryClass::Device),
    )?;
    let depth_uav = host.create_buffer(
        &BufferDesc::new(max_pixels * 4, uav_usage).in_memory(MemoryClass::Device),
    )?;
    let mv_uav = host.create_buffer(
        &BufferDesc::new(max_pixels * 8, uav_usage).in_memory(MemoryClass::Device),
    )?;
    let srv_size = 2048u64;
    let srv_upload = host.create_buffer(
        &BufferDesc::new(
            srv_size,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    let srv_buf = host.create_buffer(
        &BufferDesc::new(
            srv_size,
            BufferUsage {
                copy_dest: true,
                shader_read: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Device),
    )?;
    let color_rb = host.create_buffer(
        &BufferDesc::new(max_pixels * 4, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let mut gpu_upscale = GpuUpscalePipelines::new(&host, BENCH_WIDTH, BENCH_HEIGHT)?;
    let cmd = host.create_command_list(CommandListKind::Compute)?;
    let fence = host.create_fence(0)?;

    let audio_peak = exercise_io_diagnostics(vfs_ok);
    let gdk_diag = exercise_xbox_gdk_diagnostics(&vfs);
    let mut fence_val = 0u64;
    let mut initialized_res = false;
    #[allow(unused_assignments)]
    let mut color_state = ResourceState::Common;
    let mut depth_state = ResourceState::Common;
    let mut mv_state = ResourceState::Common;
    let mut page_reports = Vec::with_capacity(pages.len());

    if let Some(dir) = dump_dir {
        fs::create_dir_all(dir).with_context(|| format!("create dump dir {}", dir.display()))?;
    }

    for &page in pages {
        let page_baseline_errs = validation_errors();
        let mut final_rgba = Vec::new();
        let page_warmup = if page == BenchPage::Fsr4Fg && requested_warmup == 0 {
            1
        } else {
            requested_warmup
        };
        let dispatch_frames = page_warmup + frames_per_page;
        let mut frame_times_ms = Vec::with_capacity(frames_per_page as usize);
        let (rw, rh) = if page == BenchPage::DxilSm66 {
            let mut sm66 = DxilSm66Runner::new(&host, &vfs)?;
            for f_idx in 0..dispatch_frames {
                let frame_started = (f_idx >= page_warmup).then(Instant::now);
                sm66.render_frame(
                    BENCH_WIDTH,
                    BENCH_HEIGHT,
                    workload_level.max(1),
                    f_idx,
                    &mut final_rgba,
                )?;
                if let Some(t0) = frame_started {
                    frame_times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                }
            }
            (BENCH_WIDTH, BENCH_HEIGHT)
        } else {
            let pipe = create_page_pipeline(&host, &cache, &vfs, page)?;
            gpu_upscale.reset();
            let use_gpu_upscale = (page == BenchPage::Temporal
                && upscaler_backend != UpscalerBackend::Off)
                || page == BenchPage::Fsr4Fg;
            let [rw, rh] = if use_gpu_upscale {
                upscaler_quality.render_size([BENCH_WIDTH, BENCH_HEIGHT])
            } else {
                [BENCH_WIDTH, BENCH_HEIGHT]
            };
            let r_pixels = (rw as u64) * (rh as u64);

            for f_idx in 0..dispatch_frames {
                let frame_started = (f_idx >= page_warmup).then(Instant::now);
                let jitter = if use_gpu_upscale {
                    Halton23::jitter_for_frame(f_idx)
                } else {
                    [0.0, 0.0]
                };

                if pipe.with_srv {
                    let payload = fill_srv_payload_for_page(
                        page,
                        f_idx,
                        jitter,
                        &GamepadState::default(),
                        audio_peak,
                        vfs_ok,
                        &gdk_diag,
                    );
                    let mut mapped = host.map_buffer(srv_upload, 0, payload.len() as u64)?;
                    mapped.write(0, &payload)?;
                    host.unmap_buffer(mapped);
                }

                host.begin_command_list(cmd)?;
                let mut pre_barriers = Vec::with_capacity(5);
                if !initialized_res {
                    pre_barriers.push(Barrier::buffer(
                        color_rb,
                        ResourceState::Common,
                        ResourceState::CopyDest,
                    ));
                    pre_barriers.push(Barrier::buffer(
                        srv_buf,
                        ResourceState::Common,
                        ResourceState::CopyDest,
                    ));
                    initialized_res = true;
                } else {
                    pre_barriers.push(Barrier::buffer(
                        srv_buf,
                        ResourceState::ShaderResource,
                        ResourceState::CopyDest,
                    ));
                }
                if color_state != ResourceState::UnorderedAccess {
                    pre_barriers.push(Barrier::buffer(
                        color_uav,
                        color_state,
                        ResourceState::UnorderedAccess,
                    ));
                }
                if depth_state != ResourceState::UnorderedAccess {
                    pre_barriers.push(Barrier::buffer(
                        depth_uav,
                        depth_state,
                        ResourceState::UnorderedAccess,
                    ));
                    depth_state = ResourceState::UnorderedAccess;
                }
                if mv_state != ResourceState::UnorderedAccess {
                    pre_barriers.push(Barrier::buffer(
                        mv_uav,
                        mv_state,
                        ResourceState::UnorderedAccess,
                    ));
                    mv_state = ResourceState::UnorderedAccess;
                }
                host.barriers(cmd, &pre_barriers)?;

                if pipe.with_srv {
                    host.copy_buffer(
                        cmd,
                        &BufferCopy::new(BufferRange::new(srv_upload, 0, srv_size), srv_buf, 0),
                    )?;
                }
                host.barriers(
                    cmd,
                    &[Barrier::buffer(
                        srv_buf,
                        ResourceState::CopyDest,
                        ResourceState::ShaderResource,
                    )],
                )?;

                host.bind_compute_pipeline(cmd, pipe.pso)?;
                host.set_root_constants(
                    cmd,
                    RootConstants::new(0, &[rw, rh, workload_level.max(1), f_idx as u32]),
                )?;
                host.set_root_descriptor(
                    cmd,
                    RootDescriptor {
                        parameter: 1,
                        address: host.buffer_address(color_uav)?,
                        size: max_pixels * 4,
                    },
                )?;
                if pipe.extra_uavs >= 2 {
                    host.set_root_descriptor(
                        cmd,
                        RootDescriptor {
                            parameter: 2,
                            address: host.buffer_address(depth_uav)?,
                            size: max_pixels * 4,
                        },
                    )?;
                    host.set_root_descriptor(
                        cmd,
                        RootDescriptor {
                            parameter: 3,
                            address: host.buffer_address(mv_uav)?,
                            size: max_pixels * 8,
                        },
                    )?;
                }
                if pipe.with_srv {
                    let srv_slot = 2 + pipe.extra_uavs as u32;
                    host.set_root_descriptor(
                        cmd,
                        RootDescriptor {
                            parameter: srv_slot,
                            address: host.buffer_address(srv_buf)?,
                            size: srv_size,
                        },
                    )?;
                }

                let gx = rw.div_ceil(8);
                let gy = rh.div_ceil(8);
                host.dispatch(cmd, DispatchArgs::new(gx, gy, 1))?;

                let out_bytes = if use_gpu_upscale {
                    host.barriers(
                        cmd,
                        &[
                            Barrier::buffer(
                                color_uav,
                                ResourceState::UnorderedAccess,
                                ResourceState::ShaderResource,
                            ),
                            Barrier::buffer(
                                mv_uav,
                                ResourceState::UnorderedAccess,
                                ResourceState::ShaderResource,
                            ),
                        ],
                    )?;
                    color_state = ResourceState::ShaderResource;
                    mv_state = ResourceState::ShaderResource;

                    let params = GpuUpscaleParams {
                        render_size: [rw, rh],
                        display_size: [BENCH_WIDTH, BENCH_HEIGHT],
                        jitter_px: jitter,
                        sharpness: if page == BenchPage::Fsr4Fg {
                            0.15
                        } else {
                            0.35
                        },
                        reset: f_idx == 0,
                        use_fsr4: page == BenchPage::Fsr4Fg
                            || upscaler_backend == UpscalerBackend::Fsr4,
                        fsr4_tier,
                    };
                    if page == BenchPage::Fsr4Fg {
                        gpu_upscale.record_fsr4_fg_split(&host, cmd, color_uav, mv_uav, &params)?;
                    } else {
                        gpu_upscale
                            .record_temporal_upscale(&host, cmd, color_uav, mv_uav, &params)?;
                    }
                    host.copy_buffer(
                        cmd,
                        &BufferCopy::new(
                            BufferRange::new(gpu_upscale.final_display_uav, 0, max_pixels * 4),
                            color_rb,
                            0,
                        ),
                    )?;
                    max_pixels * 4
                } else {
                    host.barriers(
                        cmd,
                        &[Barrier::buffer(
                            color_uav,
                            ResourceState::UnorderedAccess,
                            ResourceState::CopySource,
                        )],
                    )?;
                    color_state = ResourceState::CopySource;
                    host.copy_buffer(
                        cmd,
                        &BufferCopy::new(BufferRange::new(color_uav, 0, r_pixels * 4), color_rb, 0),
                    )?;
                    r_pixels * 4
                };
                host.end_command_list(cmd)?;

                fence_val += 1;
                host.submit(&SubmitDesc::new(&[cmd]).signalling(fence, fence_val))?;
                host.wait_fence(fence, fence_val, Some(5_000_000_000))?;

                final_rgba.resize(out_bytes as usize, 0);
                {
                    let mut mapped = host.map_buffer(color_rb, 0, out_bytes)?;
                    mapped.read(0, &mut final_rgba)?;
                    host.unmap_buffer(mapped);
                }
                if let Some(t0) = frame_started {
                    frame_times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                }
            }
            (rw, rh)
        };

        let (median_frame_ms, p95_frame_ms, avg_frame_ms, uncapped_fps) =
            compute_frame_timing_stats(&frame_times_ms);
        let page_val_errs = validation_errors().saturating_sub(page_baseline_errs);
        let blake3_hex = encode_hex(blake3::hash(&final_rgba).as_bytes());

        let png_filename = if let Some(dir) = dump_dir {
            let name = page.png_filename();
            let png_bytes =
                encode_rgba_png(BENCH_WIDTH as usize, BENCH_HEIGHT as usize, &final_rgba)?;
            fs::write(dir.join(name), png_bytes)?;
            Some(name.to_string())
        } else {
            None
        };

        let status = if page_val_errs == 0 {
            "PASS".to_string()
        } else {
            "FAIL".to_string()
        };

        page_reports.push(BenchPageReport {
            page: page.id().to_string(),
            status,
            render_size: [rw, rh],
            display_size: [BENCH_WIDTH, BENCH_HEIGHT],
            frames: frames_per_page,
            warmup_frames: page_warmup,
            median_frame_ms,
            p95_frame_ms,
            avg_frame_ms,
            uncapped_fps,
            validation_errors: page_val_errs,
            readback_blake3: blake3_hex,
            png_filename,
        });
    }

    Ok(BenchSuiteReport {
        schema_version: 1,
        nyxia_version: crate::version::full_version_string(),
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        adapter_name: adapter.name.clone(),
        vendor_id: adapter.vendor_id,
        device_id: adapter.device_id,
        api_version: format!("{}.{}", dev.api_version.0, dev.api_version.1),
        driver_version: format!("{}.{}", dev.driver_version.0, dev.driver_version.1),
        validation_requested: validation,
        validation_active,
        features: BenchFeaturesReport {
            timeline_fences: features.timeline_fences,
            dynamic_rendering: features.dynamic_rendering,
            descriptor_buffers: features.descriptor_buffers,
            mesh_shaders: features.mesh_shaders,
            placed_resources: features.placed_resources,
            fsr4_tier: fsr4_label.to_string(),
        },
        pages: page_reports,
    })
}

/// CLI entry point for `--bench`.
pub fn run_bench_cli(
    page_arg: &str,
    frames: u64,
    warmup: Option<u64>,
    device: Option<usize>,
    validation: bool,
    dump_dir: Option<&Path>,
    json_report: Option<&Path>,
) -> Result<()> {
    let pages: Vec<BenchPage> = if page_arg.eq_ignore_ascii_case("all") {
        BenchPage::ALL.to_vec()
    } else {
        vec![BenchPage::from_cli_str(page_arg)?]
    };

    let report = run_bench_suite(
        &pages,
        frames,
        warmup,
        device,
        validation,
        dump_dir,
        UpscalerBackend::BuiltInTemporal,
        UpscalerQuality::Quality,
        4,
    )?;

    if let Some(json_path) = json_report {
        if let Some(parent) = json_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let pretty = serde_json::to_string_pretty(&report)?;
        fs::write(json_path, pretty)?;
    }

    for p in &report.pages {
        println!(
            "nyxia bench {}: page={} | render={}x{} | display={}x{} | warmup={} | frames={} | median_ms={:.2} | p95_ms={:.2} | avg_ms={:.2} | fps={:.1} | validation_active={} | validation_errors={} | blake3={}",
            p.status,
            p.page,
            p.render_size[0],
            p.render_size[1],
            p.display_size[0],
            p.display_size[1],
            p.warmup_frames,
            p.frames,
            p.median_frame_ms,
            p.p95_frame_ms,
            p.avg_frame_ms,
            p.uncapped_fps,
            report.validation_active,
            p.validation_errors,
            &p.readback_blake3[..12],
        );
    }

    let failed = report
        .pages
        .iter()
        .filter(|p| p.status != "PASS" || p.validation_errors > 0)
        .count();
    ensure!(
        failed == 0,
        "nyxia bench failed: {failed} page(s) failed or reported Vulkan validation errors"
    );
    Ok(())
}

/// Pleasant stereo harmonic synthesizer for Page 5 (`5: I/O & Audio`).
struct Page5AudioSynth {
    phase_a: f32,
    phase_b: f32,
    env_phase: f32,
    beep_phase: f32,
    beep_frames_left: usize,
    scratch: Vec<f32>,
}

impl Page5AudioSynth {
    fn new() -> Self {
        Self {
            phase_a: 0.0,
            phase_b: 0.0,
            env_phase: 0.0,
            beep_phase: 0.0,
            beep_frames_left: 0,
            scratch: Vec::with_capacity(4096),
        }
    }

    fn trigger_beep(&mut self, sample_rate: u32) {
        self.beep_frames_left = (sample_rate / 12) as usize;
    }

    fn pump(&mut self, ring: &RingBufferAudio) -> f32 {
        const TARGET_BUFFERED_SAMPLES: usize = 3840; // ~40 ms stereo @ 48 kHz
        let sr = ring.sample_rate_hz().max(1) as f32;
        let buffered = ring.metrics().buffered_samples;
        let needed_frames = TARGET_BUFFERED_SAMPLES.saturating_sub(buffered) / 2;
        if needed_frames == 0 {
            return 0.35;
        }

        let inc_a = std::f32::consts::TAU * 440.0 / sr;
        let inc_b = std::f32::consts::TAU * 554.37 / sr;
        let inc_env = std::f32::consts::TAU * 1.5 / sr;
        let inc_beep = std::f32::consts::TAU * 660.0 / sr;

        self.scratch.clear();
        self.scratch.reserve(needed_frames * 2);
        let mut peak = 0.0f32;

        for _ in 0..needed_frames {
            let env = 0.65 + 0.35 * self.env_phase.sin();
            let chime = (self.phase_a.sin() * 0.65 + self.phase_b.sin() * 0.35) * 0.18 * env;
            let beep = if self.beep_frames_left > 0 {
                self.beep_frames_left -= 1;
                self.beep_phase.sin() * 0.16
            } else {
                0.0
            };
            let left = (chime + beep).clamp(-0.9, 0.9);
            let right = (chime * 0.95 + beep).clamp(-0.9, 0.9);
            peak = peak.max(left.abs()).max(right.abs());
            self.scratch.push(left);
            self.scratch.push(right);

            self.phase_a = (self.phase_a + inc_a) % std::f32::consts::TAU;
            self.phase_b = (self.phase_b + inc_b) % std::f32::consts::TAU;
            self.env_phase = (self.env_phase + inc_env) % std::f32::consts::TAU;
            self.beep_phase = (self.beep_phase + inc_beep) % std::f32::consts::TAU;
        }

        let _ = ring.submit_pcm_f32(&self.scratch);
        (peak * 3.0).clamp(0.15, 1.0)
    }
}

/// Interactive background session thread for `Nyxia Capability Bench`.
#[allow(clippy::too_many_arguments)]
pub fn run_bench_session_thread(
    device: Option<usize>,
    validation: bool,
    frame_sink: Arc<FrameSink>,
    input_target: Arc<Mutex<Option<Arc<VirtualInput>>>>,
    logs: Arc<Mutex<Vec<String>>>,
    state: Arc<Mutex<RuntimeState>>,
    val_errs: Arc<AtomicUsize>,
    settings: Arc<Mutex<BenchSessionSettings>>,
    pause_flag: Arc<AtomicBool>,
    audio_ring: Option<Arc<RingBufferAudio>>,
) {
    let baseline = validation_errors();
    let res = run_bench_session_inner(
        device,
        validation,
        &frame_sink,
        &input_target,
        &logs,
        &state,
        &settings,
        &pause_flag,
        audio_ring.as_deref(),
    );
    let errs = validation_errors().saturating_sub(baseline);
    val_errs.store(errs, Ordering::Release);

    if let Err(err) = res {
        logs.lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(format!("Bench session error: {err:#}"));
        *state.lock().unwrap_or_else(|p| p.into_inner()) = RuntimeState::Failed(format!("{err:#}"));
    } else {
        *state.lock().unwrap_or_else(|p| p.into_inner()) = RuntimeState::Stopped;
    }
}

#[allow(clippy::too_many_arguments)]
fn run_bench_session_inner(
    device: Option<usize>,
    validation: bool,
    frame_sink: &Arc<FrameSink>,
    input_target: &Arc<Mutex<Option<Arc<VirtualInput>>>>,
    logs: &Arc<Mutex<Vec<String>>>,
    state: &Arc<Mutex<RuntimeState>>,
    settings: &Arc<Mutex<BenchSessionSettings>>,
    pause_flag: &Arc<AtomicBool>,
    audio_ring: Option<&RingBufferAudio>,
) -> Result<()> {
    let push_log = |msg: String| {
        let mut g = logs.lock().unwrap_or_else(|p| p.into_inner());
        if g.len() > 200 {
            g.remove(0);
        }
        g.push(msg);
    };

    let (vfs, vfs_ok) = open_bench_vfs()?;
    push_log(format!(
        "Loaded nyxia-bench.szvd (BLAKE3 verify={})",
        if vfs_ok { "PASS" } else { "FAIL" }
    ));

    let vk_ctx = GantryContext::new(validation, device, None)
        .map_err(|e| anyhow!("Vulkan 1.3 initialization failed: {e}"))?;
    let validation_active = is_validation_layer_active(&vk_ctx, validation);
    let host: Arc<dyn HostGpu> =
        Arc::new(VkHost::new(vk_ctx).map_err(|e| anyhow!("Gantry VkHost creation failed: {e}"))?);
    let adapter_name = host.adapter_info().name.clone();
    push_log(format!(
        "GPU adapter ready: {adapter_name} (validation={})",
        if validation_active {
            "active"
        } else {
            "inactive"
        }
    ));
    *state.lock().unwrap_or_else(|p| p.into_inner()) = RuntimeState::Running { adapter_name };

    let vinput = Arc::new(VirtualInput::new());
    *input_target.lock().unwrap_or_else(|p| p.into_inner()) = Some(Arc::clone(&vinput));

    let cache = ShaderCache::new();
    let mut pipelines = Vec::with_capacity(BenchPage::ALL.len());
    for &p in &BenchPage::ALL {
        if p != BenchPage::DxilSm66 {
            pipelines.push((p, create_page_pipeline(&host, &cache, &vfs, p)?));
        }
    }
    let mut sm66_runner = DxilSm66Runner::new(&host, &vfs)?;
    let fsr4_tier = {
        let adapter = host.adapter_info();
        Fsr4Tier::classify_with_pci(&adapter.name, adapter.vendor_id, adapter.device_id).0
    };

    let max_pixels = (BENCH_WIDTH as u64) * (BENCH_HEIGHT as u64);
    let uav_usage = BufferUsage {
        copy_source: true,
        shader_read: true,
        unordered_access: true,
        ..BufferUsage::NONE
    };
    let color_uav = host.create_buffer(
        &BufferDesc::new(max_pixels * 4, uav_usage).in_memory(MemoryClass::Device),
    )?;
    let depth_uav = host.create_buffer(
        &BufferDesc::new(max_pixels * 4, uav_usage).in_memory(MemoryClass::Device),
    )?;
    let mv_uav = host.create_buffer(
        &BufferDesc::new(max_pixels * 8, uav_usage).in_memory(MemoryClass::Device),
    )?;
    let srv_size = 2048u64;
    let srv_upload = host.create_buffer(
        &BufferDesc::new(
            srv_size,
            BufferUsage {
                copy_source: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Upload),
    )?;
    let srv_buf = host.create_buffer(
        &BufferDesc::new(
            srv_size,
            BufferUsage {
                copy_dest: true,
                shader_read: true,
                ..BufferUsage::NONE
            },
        )
        .in_memory(MemoryClass::Device),
    )?;
    let color_rb = host.create_buffer(
        &BufferDesc::new(max_pixels * 4, BufferUsage::STAGING).in_memory(MemoryClass::Readback),
    )?;
    let mut gpu_upscale = GpuUpscalePipelines::new(&host, BENCH_WIDTH, BENCH_HEIGHT)?;
    let cmd = host.create_command_list(CommandListKind::Compute)?;
    let fence = host.create_fence(0)?;

    let clock = default_clock();
    let started = Instant::now();
    let base_audio_peak = exercise_io_diagnostics(vfs_ok);
    let gdk_diag = exercise_xbox_gdk_diagnostics(&vfs);
    let mut audio_synth = Page5AudioSynth::new();
    let mut prev_page = settings
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .active_page;
    let mut active_backend = settings.lock().unwrap_or_else(|p| p.into_inner()).backend;
    let mut active_quality = settings.lock().unwrap_or_else(|p| p.into_inner()).quality;
    let mut frame_idx = 0u64;
    let mut fence_val = 0u64;
    let mut initialized_res = false;
    let mut color_state = ResourceState::Common;
    let mut depth_state = ResourceState::Common;
    let mut mv_state = ResourceState::Common;
    let mut next_deadline_ns = clock.now_nanos();
    let mut prev_buttons = 0u32;
    let mut prev_triggers_active = false;

    while !frame_sink.is_stop_requested() {
        if pause_flag.load(Ordering::Acquire) {
            if let Some(ring) = audio_ring {
                ring.clear();
            }
            std::thread::sleep(Duration::from_millis(25));
            continue;
        }

        let gp = vinput.gamepad_state(0).unwrap_or_default();
        let newly_pressed = gp.buttons & !prev_buttons;
        prev_buttons = gp.buttons;
        let triggers_active = gp.left_trigger > 32 || gp.right_trigger > 32;
        let trigger_rising = triggers_active && !prev_triggers_active;
        prev_triggers_active = triggers_active;

        {
            let mut s = settings.lock().unwrap_or_else(|p| p.into_inner());
            if newly_pressed & 0x0004 != 0 {
                // D-pad Left -> decrease workload
                s.workload_level = s.workload_level.saturating_sub(1).max(1);
            }
            if newly_pressed & 0x0008 != 0 {
                // D-pad Right -> increase workload
                s.workload_level = (s.workload_level + 1).min(16);
            }
        }

        let cfg = settings.lock().unwrap_or_else(|p| p.into_inner()).clone();
        let page = cfg.active_page;
        let mut need_reset = frame_idx == 0;
        if cfg.backend != active_backend {
            active_backend = cfg.backend;
            need_reset = true;
        }
        if cfg.quality != active_quality {
            active_quality = cfg.quality;
            need_reset = true;
        }
        if page != prev_page {
            need_reset = true;
        }
        if need_reset {
            gpu_upscale.reset();
        }
        let audio_peak = if let Some(ring) = audio_ring {
            if page == BenchPage::Io {
                if newly_pressed != 0 || trigger_rising {
                    audio_synth.trigger_beep(ring.sample_rate_hz());
                }
                audio_synth.pump(ring)
            } else {
                if prev_page == BenchPage::Io {
                    ring.clear();
                }
                base_audio_peak
            }
        } else {
            base_audio_peak
        };
        prev_page = page;
        let display_rgba = if page == BenchPage::DxilSm66 {
            let mut out = Vec::new();
            sm66_runner.render_frame(
                BENCH_WIDTH,
                BENCH_HEIGHT,
                cfg.workload_level.max(1),
                frame_idx,
                &mut out,
            )?;
            out
        } else {
            let pipe = &pipelines
                .iter()
                .find(|(p, _)| *p == page)
                .expect("all non-SM66 pipelines initialized")
                .1;

            let use_gpu_upscale = (page == BenchPage::Temporal
                && cfg.backend != UpscalerBackend::Off)
                || page == BenchPage::Fsr4Fg;
            let [rw, rh] = if use_gpu_upscale {
                cfg.quality.render_size([BENCH_WIDTH, BENCH_HEIGHT])
            } else {
                [BENCH_WIDTH, BENCH_HEIGHT]
            };
            let jitter = if use_gpu_upscale {
                Halton23::jitter_for_frame(frame_idx)
            } else {
                [0.0, 0.0]
            };

            if pipe.with_srv {
                let payload = fill_srv_payload_for_page(
                    page, frame_idx, jitter, &gp, audio_peak, vfs_ok, &gdk_diag,
                );
                let mut mapped = host.map_buffer(srv_upload, 0, payload.len() as u64)?;
                mapped.write(0, &payload)?;
                host.unmap_buffer(mapped);
            }

            let r_pixels = (rw as u64) * (rh as u64);
            host.begin_command_list(cmd)?;
            let mut pre_barriers = Vec::with_capacity(5);
            if !initialized_res {
                pre_barriers.push(Barrier::buffer(
                    color_rb,
                    ResourceState::Common,
                    ResourceState::CopyDest,
                ));
                pre_barriers.push(Barrier::buffer(
                    srv_buf,
                    ResourceState::Common,
                    ResourceState::CopyDest,
                ));
                initialized_res = true;
            } else {
                pre_barriers.push(Barrier::buffer(
                    srv_buf,
                    ResourceState::ShaderResource,
                    ResourceState::CopyDest,
                ));
            }
            if color_state != ResourceState::UnorderedAccess {
                pre_barriers.push(Barrier::buffer(
                    color_uav,
                    color_state,
                    ResourceState::UnorderedAccess,
                ));
            }
            if depth_state != ResourceState::UnorderedAccess {
                pre_barriers.push(Barrier::buffer(
                    depth_uav,
                    depth_state,
                    ResourceState::UnorderedAccess,
                ));
                depth_state = ResourceState::UnorderedAccess;
            }
            if mv_state != ResourceState::UnorderedAccess {
                pre_barriers.push(Barrier::buffer(
                    mv_uav,
                    mv_state,
                    ResourceState::UnorderedAccess,
                ));
                mv_state = ResourceState::UnorderedAccess;
            }
            host.barriers(cmd, &pre_barriers)?;

            if pipe.with_srv {
                host.copy_buffer(
                    cmd,
                    &BufferCopy::new(BufferRange::new(srv_upload, 0, srv_size), srv_buf, 0),
                )?;
            }
            host.barriers(
                cmd,
                &[Barrier::buffer(
                    srv_buf,
                    ResourceState::CopyDest,
                    ResourceState::ShaderResource,
                )],
            )?;

            host.bind_compute_pipeline(cmd, pipe.pso)?;
            host.set_root_constants(
                cmd,
                RootConstants::new(0, &[rw, rh, cfg.workload_level.max(1), frame_idx as u32]),
            )?;
            host.set_root_descriptor(
                cmd,
                RootDescriptor {
                    parameter: 1,
                    address: host.buffer_address(color_uav)?,
                    size: max_pixels * 4,
                },
            )?;
            if pipe.extra_uavs >= 2 {
                host.set_root_descriptor(
                    cmd,
                    RootDescriptor {
                        parameter: 2,
                        address: host.buffer_address(depth_uav)?,
                        size: max_pixels * 4,
                    },
                )?;
                host.set_root_descriptor(
                    cmd,
                    RootDescriptor {
                        parameter: 3,
                        address: host.buffer_address(mv_uav)?,
                        size: max_pixels * 8,
                    },
                )?;
            }
            if pipe.with_srv {
                let srv_slot = 2 + pipe.extra_uavs as u32;
                host.set_root_descriptor(
                    cmd,
                    RootDescriptor {
                        parameter: srv_slot,
                        address: host.buffer_address(srv_buf)?,
                        size: srv_size,
                    },
                )?;
            }

            host.dispatch(cmd, DispatchArgs::new(rw.div_ceil(8), rh.div_ceil(8), 1))?;
            let out_bytes = if use_gpu_upscale {
                host.barriers(
                    cmd,
                    &[
                        Barrier::buffer(
                            color_uav,
                            ResourceState::UnorderedAccess,
                            ResourceState::ShaderResource,
                        ),
                        Barrier::buffer(
                            mv_uav,
                            ResourceState::UnorderedAccess,
                            ResourceState::ShaderResource,
                        ),
                    ],
                )?;
                color_state = ResourceState::ShaderResource;
                mv_state = ResourceState::ShaderResource;

                let params = GpuUpscaleParams {
                    render_size: [rw, rh],
                    display_size: [BENCH_WIDTH, BENCH_HEIGHT],
                    jitter_px: jitter,
                    sharpness: cfg.sharpness,
                    reset: need_reset,
                    use_fsr4: page == BenchPage::Fsr4Fg || cfg.backend == UpscalerBackend::Fsr4,
                    fsr4_tier,
                };
                if page == BenchPage::Fsr4Fg {
                    gpu_upscale.record_fsr4_fg_split(&host, cmd, color_uav, mv_uav, &params)?;
                } else {
                    gpu_upscale.record_temporal_upscale(&host, cmd, color_uav, mv_uav, &params)?;
                }
                host.copy_buffer(
                    cmd,
                    &BufferCopy::new(
                        BufferRange::new(gpu_upscale.final_display_uav, 0, max_pixels * 4),
                        color_rb,
                        0,
                    ),
                )?;
                max_pixels * 4
            } else {
                host.barriers(
                    cmd,
                    &[Barrier::buffer(
                        color_uav,
                        ResourceState::UnorderedAccess,
                        ResourceState::CopySource,
                    )],
                )?;
                color_state = ResourceState::CopySource;
                host.copy_buffer(
                    cmd,
                    &BufferCopy::new(BufferRange::new(color_uav, 0, r_pixels * 4), color_rb, 0),
                )?;
                r_pixels * 4
            };
            host.end_command_list(cmd)?;

            fence_val += 1;
            host.submit(&SubmitDesc::new(&[cmd]).signalling(fence, fence_val))?;
            host.wait_fence(fence, fence_val, Some(5_000_000_000))?;

            let mut display_rgba = vec![0u8; out_bytes as usize];
            {
                let mut mapped = host.map_buffer(color_rb, 0, out_bytes)?;
                mapped.read(0, &mut display_rgba)?;
                host.unmap_buffer(mapped);
            }
            display_rgba
        };

        frame_sink.publish(PresentedFrame {
            frame_index: frame_idx + 1,
            width: BENCH_WIDTH,
            height: BENCH_HEIGHT,
            rgba8: display_rgba,
            elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
        });
        frame_idx += 1;

        let interval_ns = cfg.frame_cap.target_interval_ns();
        if interval_ns > 0 {
            next_deadline_ns += interval_ns;
            let now_ns = clock.now_nanos();
            if next_deadline_ns > now_ns {
                std::thread::sleep(Duration::from_nanos(next_deadline_ns - now_ns));
            } else {
                next_deadline_ns = now_ns;
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_ten_bench_shaders_compile_to_spirv_cleanly() {
        let cache = ShaderCache::new();
        let nyxs_shaders = [
            ("compute", build_bench_compute_nyxs()),
            ("raster3d", build_bench_raster3d_nyxs()),
            ("textures", build_bench_textures_nyxs()),
            ("temporal", build_bench_temporal_nyxs()),
            ("io", build_bench_io_nyxs()),
            ("bvh-rt", build_bench_bvh_rt_nyxs()),
            ("fsr4-fg", build_bench_fsr4_fg_nyxs()),
            ("xbox-gdk", build_bench_xbox_gdk_nyxs()),
        ];
        for (name, bytes) in nyxs_shaders {
            let spirv = cache
                .get_or_compile(&bytes, ShaderStage::Compute)
                .unwrap_or_else(|e| panic!("bench shader '{name}' failed gfx10-spv: {e}"));
            assert!(
                spirv.len() > 16,
                "bench shader '{name}' produced unexpectedly tiny SPIR-V"
            );
        }

        let dxil_bytes = build_bench_dxil_sm6();
        let nyrs_root_sig = NyrsRootSignature {
            parameters: vec![
                RootParamMeta::Constants {
                    shader_register: 0,
                    register_space: 0,
                    dword_count: 4,
                },
                RootParamMeta::Uav {
                    shader_register: 0,
                    register_space: 0,
                },
            ],
            static_samplers: Vec::new(),
        };
        let dxil_spirv =
            compile_dxil_to_spirv(&dxil_bytes, ShaderStage::Compute, Some(&nyrs_root_sig))
                .expect("bench DXIL SM 6.0 shader compiles cleanly to SPIR-V 1.6");
        assert!(dxil_spirv.len() > 16);

        let sm66_bytes = build_bench_dxil_sm66();
        let sm66_rs = NyrsRootSignature {
            parameters: vec![
                RootParamMeta::Cbv {
                    shader_register: 0,
                    register_space: 0,
                },
                RootParamMeta::ResourceHeap,
            ],
            static_samplers: Vec::new(),
        };
        let sm66_spirv = compile_dxil_to_spirv(&sm66_bytes, ShaderStage::Compute, Some(&sm66_rs))
            .expect("bench DXIL SM 6.6 bindless shader compiles cleanly to SPIR-V 1.6");
        assert!(sm66_spirv.len() > 16);
    }

    #[test]
    fn checked_in_nyxia_bench_szvd_opens_and_verifies_cleanly() {
        let repo_szvd = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("titles")
            .join(BENCH_SZVD_FILENAME);
        assert!(
            repo_szvd.is_file(),
            "missing checked-in {}",
            repo_szvd.display()
        );
        let reader = SzvdReader::open(&repo_szvd).expect("open checked-in nyxia-bench.szvd");
        reader
            .verify()
            .expect("verify BLAKE3 Merkle tree of checked-in nyxia-bench.szvd");
        assert!(reader.stat("MicrosoftGame.config").is_ok());
        assert!(reader.stat("assets/cover.png").is_ok());
        assert!(reader.stat("assets/gdk_stream.bin").is_ok());
        assert!(reader.stat("nyxia-bench.exe").is_ok());
        for page in BenchPage::ALL {
            assert!(
                reader.stat(page.nyxs_path()).is_ok(),
                "missing shader {} in nyxia-bench.szvd",
                page.nyxs_path()
            );
        }
    }

    #[test]
    fn bench_report_json_and_markdown_are_privacy_safe() {
        let report = BenchSuiteReport {
            schema_version: 1,
            nyxia_version: "v0.1.0-alpha.1 (abc1234)".to_string(),
            os: "windows".to_string(),
            arch: "x86_64".to_string(),
            adapter_name: "AMD Radeon RX 7900 XTX".to_string(),
            vendor_id: 0x1002,
            device_id: 0x744C,
            api_version: "1.3".to_string(),
            driver_version: "24.1".to_string(),
            validation_requested: true,
            validation_active: true,
            features: BenchFeaturesReport {
                timeline_fences: true,
                dynamic_rendering: true,
                descriptor_buffers: true,
                mesh_shaders: false,
                placed_resources: true,
                fsr4_tier: "INT8 Compute".to_string(),
            },
            pages: vec![BenchPageReport {
                page: "bvh-rt".to_string(),
                status: "PASS".to_string(),
                render_size: [256, 256],
                display_size: [256, 256],
                frames: 1,
                warmup_frames: 0,
                median_frame_ms: 0.42,
                p95_frame_ms: 0.42,
                avg_frame_ms: 0.42,
                uncapped_fps: 2380.9,
                validation_errors: 0,
                readback_blake3: "0123456789abcdef0123456789abcdef".to_string(),
                png_filename: Some("bench_bvh_rt.png".to_string()),
            }],
        };
        let json = serde_json::to_string_pretty(&report).unwrap();
        let md = report.to_markdown();
        for text in [&json, &md] {
            assert!(!text.contains(":\\"));
            assert!(!text.contains(concat!("/", "Users", "/")));
            assert!(!text.contains(concat!("/", "home", "/")));
        }
        assert!(md.contains("v0.1.0-alpha.1 (abc1234)"));
        assert!(md.contains("AMD Radeon RX 7900 XTX"));
        assert!(md.contains("- **Validation:** `active (0 error(s))`"));
        assert!(md.contains("1-frame run is a functional/determinism smoke check"));
        assert!(md.contains(
            "| `bvh-rt` | PASS | 256x256 | 1 | 0.42 | 0.42 | 2380.9 | 0 | `0123456789ab` |"
        ));

        // When validation was requested but the layer isn't installed, report N/A instead of 0.
        let mut inactive = report.clone();
        inactive.validation_active = false;
        let inactive_md = inactive.to_markdown();
        assert!(
            inactive_md.contains(
                "- **Validation:** `inactive (VK_LAYER_KHRONOS_validation not installed)`"
            )
        );
        assert!(inactive_md.contains(
            "| `bvh-rt` | PASS | 256x256 | 1 | 0.42 | 0.42 | 2380.9 | N/A | `0123456789ab` |"
        ));

        // When validation was disabled, report disabled and N/A.
        let mut disabled = report;
        disabled.validation_requested = false;
        disabled.validation_active = false;
        let disabled_md = disabled.to_markdown();
        assert!(disabled_md.contains("- **Validation:** `disabled`"));
        assert!(disabled_md.contains("| N/A |"));
    }

    #[test]
    fn frame_timing_stats_median_and_p95_ignore_outliers() {
        let mut samples = vec![0.50; 94];
        samples.extend([1.20, 1.40, 1.60, 1.80, 2.00, 25.0]);
        let (median, p95, avg, fps) = compute_frame_timing_stats(&samples);
        assert!((median - 0.50).abs() < 1e-6);
        assert!((p95 - 1.20).abs() < 1e-6);
        assert!(avg > median);
        assert!((fps - 2000.0).abs() < 1e-3);

        let (m_even, p95_even, _, _) = compute_frame_timing_stats(&[1.0, 3.0, 2.0, 4.0]);
        assert!((m_even - 2.5).abs() < 1e-6);
        assert!((p95_even - 4.0).abs() < 1e-6);
    }

    #[test]
    fn stick_y_axis_maps_up_to_negative_screen_space_and_zero_is_positive() {
        assert!(normalize_stick_y(16384) < 0.0);
        assert!((normalize_stick_y(16384) + 0.5).abs() < 1e-6);
        assert!(normalize_stick_y(-32768) > 0.0);
        assert!((normalize_stick_y(-32768) - 1.0).abs() < 1e-6);
        assert_eq!(normalize_stick_y(0).to_bits(), 0.0f32.to_bits());
    }
}
