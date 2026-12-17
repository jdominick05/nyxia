//! Nyxia portable desktop application and headless CLI entry point.
//!
//! - Default (no args): launches the portable `eframe` desktop GUI window.
//! - `--smoke [--device N] [--validation]`: runs the headless Slice 1 Vulkan 1.3 proof.
//! - `--homebrew-demo [--device N] [--validation] [--dump-png <path>]`: runs the clean-room D3D12 homebrew demo.
//! - `--homebrew-3d-demo [--device N] [--validation] [--dump-png <path>]`: runs the 3D rotating-geometry temporal homebrew demo.
//! - `--dump-ui-png <dir>`: renders deterministic showcase UI PNGs for visual regression.

mod artwork;
mod config;
mod demo3d;
mod headless_png;
mod jobs;
mod library;
mod runtime;
mod smoke;
mod theme;
mod ui;
mod upscale;

use std::path::PathBuf;

use anyhow::{Result, bail};
use clap::Parser;
use egui::{Vec2, ViewportBuilder};

#[derive(Debug, Parser)]
#[command(
    name = "nyxia-app",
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

    /// Vulkan physical device index to select for --smoke, --homebrew-demo, or --homebrew-3d-demo.
    #[arg(long)]
    device: Option<usize>,

    /// Enable VK_LAYER_KHRONOS_validation and fail on any validation error.
    #[arg(long)]
    validation: bool,

    /// Save the final frame of --homebrew-demo or --homebrew-3d-demo as an RGBA8 PNG.
    #[arg(long = "dump-png", value_name = "PATH")]
    dump_png: Option<PathBuf>,

    /// Render deterministic showcase UI PNGs (Library, Packer, Settings) into DIR.
    #[arg(long = "dump-ui-png", value_name = "DIR")]
    dump_ui_png: Option<PathBuf>,
}

fn main() -> Result<()> {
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

    if let Some(dir) = cli.dump_ui_png {
        return headless_png::dump_showcase_pngs(&dir);
    }

    run_gui()
}

fn validate_cli(cli: &Cli) -> Result<()> {
    let modes = u8::from(cli.smoke)
        + u8::from(cli.homebrew_demo)
        + u8::from(cli.homebrew_3d_demo)
        + u8::from(cli.dump_ui_png.is_some());
    if modes > 1 {
        bail!(
            "--smoke, --homebrew-demo, --homebrew-3d-demo, and --dump-ui-png are mutually exclusive"
        );
    }

    if !cli.smoke
        && !cli.homebrew_demo
        && !cli.homebrew_3d_demo
        && (cli.device.is_some() || cli.validation)
    {
        bail!("--device and --validation require --smoke, --homebrew-demo, or --homebrew-3d-demo");
    }

    if cli.dump_png.is_some() && !cli.homebrew_demo && !cli.homebrew_3d_demo {
        bail!("--dump-png requires --homebrew-demo or --homebrew-3d-demo");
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
}

fn run_gui() -> Result<()> {
    let config_path = config::resolve_portable_config_path();
    let (initial_cfg, _) = config::load_config(&config_path);
    let initial_icon = artwork::build_nx_window_icon(&initial_cfg.theme.palette());

    let native_options = eframe::NativeOptions {
        viewport: ViewportBuilder::default()
            .with_title("Nyxia — Xbox Series X|S Emulator (Pre-Alpha)")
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
