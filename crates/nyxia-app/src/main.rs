#![cfg_attr(windows, windows_subsystem = "windows")]
//! Nyxia portable desktop application and headless CLI entry point.
//!
//! - Default (no args): launches the portable `eframe` desktop GUI window.
//! - `--smoke [--device N] [--validation]`: runs the headless Slice 1 Vulkan 1.3 proof.
//! - `--homebrew-demo [--device N] [--validation] [--dump-png <path>]`: runs the clean-room D3D12 homebrew demo.
//! - `--homebrew-3d-demo [--device N] [--validation] [--dump-png <path>]`: runs the 3D rotating-geometry temporal homebrew demo.
//! - `--dump-ui-png <dir>`: renders deterministic showcase UI PNGs for visual regression.

mod artwork;
mod bench;
mod config;
mod demo3d;
mod ffx_ffi;
mod gpu_upscale;
mod headless_png;
mod jobs;
mod library;
mod runtime;
mod smoke;
mod theme;
mod ui;
mod updater;
mod upscale;
mod version;

use std::path::PathBuf;

use anyhow::{Result, bail};
use clap::Parser;
use egui::{Vec2, ViewportBuilder};

#[derive(Debug, Parser)]
#[command(
    name = "nyxia-app",
    version = version::CLI_VERSION,
    about = "Nyxia — Xbox Series X|S Emulator (Pre-Alpha) portable GUI and headless smoke runner"
)]
struct Cli {
    /// Run the Slice 1 end-to-end VFS + gfx10-spv + VkHost compute smoke proof.
    #[arg(long)]
    smoke: bool,

    /// Run the built-in clean-room D3D12 + GFX10.3 homebrew demo headlessly.
    #[arg(long = "homebrew-demo")]
    homebrew_demo: bool,

    /// Run the built-in 3D rotating-geometry GFX10.3 temporal homebrew demo headlessly.
    #[arg(long = "homebrew-3d-demo")]
    homebrew_3d_demo: bool,

    /// Run the bundled 9-page `nyxia-bench.szvd` GPU capability benchmark headlessly.
    #[arg(long)]
    bench: bool,

    /// Benchmark page for `--bench` (`compute|raster3d|textures|temporal|io|bvh-rt|dxil-sm6|fsr4-fg|xbox-gdk|all`).
    #[arg(long, default_value = "all", value_name = "PAGE")]
    page: String,

    /// Measured frames to render per page for `--bench`.
    #[arg(long, default_value_t = 100, value_name = "N")]
    frames: u64,

    /// Untimed warmup frames per page for `--bench` (defaults to 10 when `--frames > 1`, or 0 when `--frames 1`).
    #[arg(long, value_name = "N")]
    warmup: Option<u64>,

    /// Export a clean `nyxia-bench.szvd` archive to PATH and exit.
    #[arg(long = "export-bench", value_name = "PATH")]
    export_bench: Option<PathBuf>,

    /// Vulkan physical device index to select for --smoke, --homebrew-demo, --homebrew-3d-demo, or --bench.
    #[arg(long)]
    device: Option<usize>,

    /// Enable VK_LAYER_KHRONOS_validation and fail on any validation error.
    #[arg(long)]
    validation: bool,

    /// Save the final frame of --homebrew-demo or --homebrew-3d-demo as an RGBA8 PNG.
    #[arg(long = "dump-png", value_name = "PATH")]
    dump_png: Option<PathBuf>,

    /// Save per-page 256x256 RGBA8 PNGs from `--bench` into DIR.
    #[arg(long = "dump-dir", value_name = "DIR")]
    dump_dir: Option<PathBuf>,

    /// Write structured privacy-safe JSON report from `--bench` to PATH.
    #[arg(long = "json-report", value_name = "PATH")]
    json_report: Option<PathBuf>,

    /// Render deterministic showcase UI PNGs (Library, Packer, Settings) into DIR.
    #[arg(long = "dump-ui-png", value_name = "DIR")]
    dump_ui_png: Option<PathBuf>,

    /// Audit PE32+ imports for a raw .exe/.dll file or a .szvd virtual disk and exit.
    #[arg(long = "audit-imports", value_name = "PATH")]
    audit_imports: Option<PathBuf>,
}

fn main() -> Result<()> {
    attach_parent_console_if_cli();
    let cli = Cli::parse();
    validate_cli(&cli)?;

    if cli.smoke {
        return smoke::run_smoke(cli.device, cli.validation);
    }

    if cli.homebrew_demo {
        return runtime::run_homebrew_demo_cli(cli.device, cli.validation, cli.dump_png.as_deref());
    }

    if cli.homebrew_3d_demo {
        return demo3d::run_homebrew_3d_demo_cli(
            cli.device,
            cli.validation,
            cli.dump_png.as_deref(),
        );
    }

    if cli.bench {
        return bench::run_bench_cli(
            &cli.page,
            cli.frames,
            cli.warmup,
            cli.device,
            cli.validation,
            cli.dump_dir.as_deref(),
            cli.json_report.as_deref(),
        );
    }

    if let Some(export_path) = cli.export_bench {
        bench::build_bench_szvd(&export_path)?;
        println!(
            "Exported clean nyxia-bench.szvd to {}",
            export_path.display()
        );
        return Ok(());
    }

    if let Some(dir) = cli.dump_ui_png {
        return headless_png::dump_showcase_pngs(&dir);
    }

    if let Some(path) = cli.audit_imports {
        let report = run_audit_imports(&path)?;
        print!("{report}");
        return Ok(());
    }

    run_gui()
}

fn build_full_hle_registry() -> nyxia_hle::ExportRegistry {
    let mut registry = nyxia_hle::ExportRegistry::new();
    nyxia_hle::register_kernel_exports(&mut registry);
    for &(module, symbol, addr) in nyxia_d3d12::d3d12_export_table() {
        registry.register_fn(module, symbol, addr);
    }
    registry
}

fn run_audit_imports(path: &std::path::Path) -> Result<String> {
    let registry = build_full_hle_registry();
    let is_szvd = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("szvd"));
    if is_szvd {
        let vfs = nyxia_vfs::SzvdReader::open(path)
            .map_err(|e| anyhow::anyhow!("open .szvd '{}': {e}", path.display()))?;
        let audit = nyxia_hle::audit_vfs_imports(&vfs, &registry)
            .map_err(|e| anyhow::anyhow!("audit .szvd '{}': {e}", path.display()))?;
        let mut out = String::new();
        out.push_str(&format!(
            "SZVD Import Audit: {} ({} executable(s), {} bundled sibling DLL(s))\n",
            path.display(),
            audit.executables.len(),
            audit.sibling_dlls.len()
        ));
        for exe in &audit.executables {
            out.push_str(&exe.format_report());
        }
        Ok(out)
    } else {
        let bytes = std::fs::read(path)
            .map_err(|e| anyhow::anyhow!("read PE '{}': {e}", path.display()))?;
        let label = path.display().to_string();
        let audit = nyxia_hle::audit_pe_imports_with_registry(&bytes, &registry, Some(&label))
            .map_err(|e| anyhow::anyhow!("audit PE '{}': {e}", path.display()))?;
        Ok(audit.format_report())
    }
}

fn validate_cli(cli: &Cli) -> Result<()> {
    let modes = u8::from(cli.smoke)
        + u8::from(cli.homebrew_demo)
        + u8::from(cli.homebrew_3d_demo)
        + u8::from(cli.bench)
        + u8::from(cli.export_bench.is_some())
        + u8::from(cli.dump_ui_png.is_some())
        + u8::from(cli.audit_imports.is_some());
    if modes > 1 {
        bail!(
            "--smoke, --homebrew-demo, --homebrew-3d-demo, --bench, --export-bench, --dump-ui-png, and --audit-imports are mutually exclusive"
        );
    }

    if !cli.smoke
        && !cli.homebrew_demo
        && !cli.homebrew_3d_demo
        && !cli.bench
        && (cli.device.is_some() || cli.validation)
    {
        bail!(
            "--device and --validation require --smoke, --homebrew-demo, --homebrew-3d-demo, or --bench"
        );
    }

    if cli.dump_png.is_some() && !cli.homebrew_demo && !cli.homebrew_3d_demo {
        bail!("--dump-png requires --homebrew-demo or --homebrew-3d-demo");
    }

    if (cli.dump_dir.is_some() || cli.json_report.is_some()) && !cli.bench {
        bail!("--dump-dir and --json-report require --bench");
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_rejects_smoke_flags_without_smoke() {
        let cli = Cli::parse_from(["nyxia-app", "--validation"]);
        assert!(validate_cli(&cli).is_err());

        let cli = Cli::parse_from(["nyxia-app", "--device", "0"]);
        assert!(validate_cli(&cli).is_err());
    }

    #[test]
    fn cli_rejects_mutually_exclusive_modes() {
        let cli = Cli::parse_from(["nyxia-app", "--smoke", "--dump-ui-png", "out"]);
        assert!(validate_cli(&cli).is_err());
    }

    #[test]
    fn cli_version_flag_outputs_package_version_and_sha() {
        let err = Cli::try_parse_from(["nyxia-app", "--version"])
            .expect_err("--version exits via clap DisplayVersion");
        assert_eq!(err.kind(), clap::error::ErrorKind::DisplayVersion);
        let text = err.to_string();
        assert!(text.contains(version::display_version()));
        assert!(text.contains(version::PKG_VERSION));
    }

    #[test]
    fn cli_audit_imports_audits_raw_pe_and_szvd() {
        use nyxia_hle::pe::{
            IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_SCN_MEM_READ,
            IMAGE_SCN_MEM_WRITE,
        };
        use nyxia_vfs::{SzvdOptions, SzvdWriter};

        // Minimal valid PE32+ with no imports.
        let mut pe = vec![0u8; 0x400];
        pe[0..2].copy_from_slice(&0x5A4Du16.to_le_bytes());
        pe[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        pe[0x80..0x84].copy_from_slice(b"PE\0\0");
        let coff = 0x84;
        pe[coff..coff + 2].copy_from_slice(&IMAGE_FILE_MACHINE_AMD64.to_le_bytes());
        pe[coff + 2..coff + 4].copy_from_slice(&1u16.to_le_bytes());
        pe[coff + 16..coff + 18].copy_from_slice(&240u16.to_le_bytes());
        pe[coff + 18..coff + 20].copy_from_slice(&0x0022u16.to_le_bytes());
        let opt = 0x98;
        pe[opt..opt + 2].copy_from_slice(&IMAGE_NT_OPTIONAL_HDR64_MAGIC.to_le_bytes());
        pe[opt + 16..opt + 20].copy_from_slice(&0x1000u32.to_le_bytes());
        pe[opt + 24..opt + 32].copy_from_slice(&0x0000_0001_4000_0000u64.to_le_bytes());
        pe[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes());
        pe[opt + 36..opt + 40].copy_from_slice(&0x0200u32.to_le_bytes());
        pe[opt + 56..opt + 60].copy_from_slice(&0x2000u32.to_le_bytes());
        pe[opt + 60..opt + 64].copy_from_slice(&0x0200u32.to_le_bytes());
        pe[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes());
        pe[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());
        let sec = opt + 240;
        pe[sec..sec + 5].copy_from_slice(b".data");
        pe[sec + 8..sec + 12].copy_from_slice(&0x200u32.to_le_bytes());
        pe[sec + 12..sec + 16].copy_from_slice(&0x1000u32.to_le_bytes());
        pe[sec + 16..sec + 20].copy_from_slice(&0x200u32.to_le_bytes());
        pe[sec + 20..sec + 24].copy_from_slice(&0x200u32.to_le_bytes());
        pe[sec + 36..sec + 40]
            .copy_from_slice(&(IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE).to_le_bytes());

        let tmp = std::env::temp_dir().join(format!("nyxia-app-audit-test-{}", std::process::id()));
        let src_dir = tmp.join("src");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&src_dir).unwrap();

        let raw_exe = src_dir.join("sample.exe");
        std::fs::write(&raw_exe, &pe).unwrap();
        let raw_report = run_audit_imports(&raw_exe).unwrap();
        assert!(raw_report.contains("PE32+ Import Audit:"));
        assert!(raw_report.contains("0 DLL(s), 0 total import(s)"));

        let szvd_path = tmp.join("sample.szvd");
        SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();

        let szvd_report = run_audit_imports(&szvd_path).unwrap();
        assert!(szvd_report.contains("SZVD Import Audit:"));
        assert!(szvd_report.contains("1 executable(s), 0 bundled sibling DLL(s)"));

        let _ = std::fs::remove_dir_all(&tmp);
    }
}

fn run_gui() -> Result<()> {
    updater::cleanup_previous_update_artifacts();
    let config_path = config::resolve_portable_config_path();
    let (initial_cfg, _) = config::load_config(&config_path);
    let initial_icon = artwork::build_nx_window_icon(&initial_cfg.theme.palette());

    let native_options = eframe::NativeOptions {
        viewport: ViewportBuilder::default()
            .with_title(version::window_title())
            .with_icon(initial_icon)
            .with_inner_size(Vec2::new(1120.0, 700.0))
            .with_min_inner_size(Vec2::new(920.0, 580.0)),
        persist_window: false,
        system_font_fallback: false,
        ..Default::default()
    };

    eframe::run_native(
        "Nyxia",
        native_options,
        Box::new(|cc| Ok(Box::new(ui::NyxiaApp::new_live(cc)))),
    )
    .map_err(|e| anyhow::anyhow!("eframe desktop UI failed: {e}"))
}

#[cfg(windows)]
fn attach_parent_console_if_cli() {
    if std::env::args_os().len() <= 1 {
        return;
    }
    // Only attach to the parent console when stdout is not already redirected
    // (e.g. interactive PowerShell/cmd without pipes). Redirected/piped CLI
    // invocations already have a valid stdout handle that AttachConsole must
    // not clobber.
    // SAFETY: Win32 GetStdHandle and AttachConsole take only integer constants
    // and return handles/BOOL without dereferencing Rust pointers.
    unsafe {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Console::{
            ATTACH_PARENT_PROCESS, AttachConsole, GetStdHandle, STD_OUTPUT_HANDLE,
        };
        let stdout = GetStdHandle(STD_OUTPUT_HANDLE);
        if stdout.is_null() || stdout == INVALID_HANDLE_VALUE {
            let _ = AttachConsole(ATTACH_PARENT_PROCESS);
        }
    }
}

#[cfg(not(windows))]
fn attach_parent_console_if_cli() {}
