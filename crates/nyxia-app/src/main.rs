//! Nyxia portable desktop application and headless CLI entry point.
//!
//! - Default (no args): launches the portable `eframe` desktop GUI window.
//! - `--smoke [--device N] [--validation]`: runs the headless Slice 1 Vulkan 1.3 proof.
//! - `--dump-ui-png <dir>`: renders deterministic showcase UI PNGs for visual regression.

mod config;
mod headless_png;
mod jobs;
mod library;
mod smoke;
mod theme;
mod ui;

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

    /// Vulkan physical device index to select for --smoke.
    #[arg(long)]
    device: Option<usize>,

    /// Enable VK_LAYER_KHRONOS_validation and fail on any validation error.
    #[arg(long)]
    validation: bool,

    /// Render deterministic showcase UI PNGs (Library, Packer, Settings) into DIR.
    #[arg(long = "dump-ui-png", value_name = "DIR")]
    dump_ui_png: Option<PathBuf>,
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    if cli.smoke && cli.dump_ui_png.is_some() {
        bail!("--smoke and --dump-ui-png are mutually exclusive");
    }

    if cli.smoke {
        return smoke::run_smoke(cli.device, cli.validation);
    }

    if let Some(dir) = cli.dump_ui_png {
        return headless_png::dump_showcase_pngs(&dir);
    }

    run_gui()
}

fn run_gui() -> Result<()> {
    let native_options = eframe::NativeOptions {
        viewport: ViewportBuilder::default()
            .with_title("Nyxia — Xbox Series X|S Emulator (Pre-Alpha)")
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
