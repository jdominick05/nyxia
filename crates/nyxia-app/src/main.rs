#![cfg_attr(windows, windows_subsystem = "windows")]
//! Nyxia portable desktop application and headless CLI entry point.
//!
//! - Default (no args): launches the portable `eframe` desktop GUI window.
//! - `--smoke [--device N] [--validation]`: runs the headless Slice 1 Vulkan 1.3 proof.
//! - `--homebrew-demo [--device N] [--validation] [--dump-png <path>]`: runs the clean-room D3D12 homebrew demo.
//! - `--homebrew-3d-demo [--device N] [--validation] [--dump-png <path>]`: runs the 3D rotating-geometry temporal homebrew demo.
//! - `--dump-ui-png <dir>`: renders deterministic showcase UI PNGs for visual regression.

mod alloc_stats;
mod artwork;
mod bench;
mod boot_cli;
mod boot_summary;
mod config;
mod debug_channel;
mod demo3d;
mod discord_presence;
mod dxil_scan_cli;
mod ffx_ffi;
mod game_window;
mod gpu_upscale;
mod headless_png;
mod input_mapping;
mod jobs;
mod library;
mod mem_ledger;
mod native_surface;
mod overlay;
mod perf_hud;
mod pipeline_cache;
mod pipeline_mem_diag;
mod runtime;
mod save_slots;
mod save_storage;
mod shader_rebuild_cli;
mod smoke;
mod theme;
mod ui;
mod unified_overlay;
mod updater;
mod upscale;
mod version;

#[global_allocator]
static GLOBAL: alloc_stats::CountingAllocator =
    alloc_stats::CountingAllocator(&alloc_stats::PROCESS);

use std::path::PathBuf;

use anyhow::{Result, bail};
use clap::Parser;
use egui::{Vec2, ViewportBuilder};

#[derive(Debug, Parser)]
#[command(
    name = "nyxia-app",
    version = version::CLI_VERSION,
    about = "Nyxia — Xbox Series X|S emulator (pre-alpha) portable launcher and headless CLI"
)]
struct Cli {
    /// Run the end-to-end VFS, gfx10-spv, and VkHost Vulkan compute smoke test.
    #[arg(long)]
    smoke: bool,

    /// Run the built-in clean-room D3D12 and GFX10.3 homebrew demo headlessly.
    #[arg(long = "homebrew-demo")]
    homebrew_demo: bool,

    /// Run the built-in 3D rotating-geometry GFX10.3 temporal homebrew demo headlessly.
    #[arg(long = "homebrew-3d-demo")]
    homebrew_3d_demo: bool,

    /// Run the bundled nyxia-bench.szvd GPU capability benchmark headlessly.
    #[arg(long)]
    bench: bool,

    /// Benchmark page slug for --bench (or "all").
    #[arg(long, default_value = "all", value_name = "PAGE")]
    page: String,

    /// Measured frames to render per page for --bench.
    #[arg(long, default_value_t = 100, value_name = "N")]
    frames: u64,

    /// Untimed warmup frames per page for --bench (defaults to 10 when --frames > 1, or 0 when --frames 1).
    #[arg(long, value_name = "N")]
    warmup: Option<u64>,

    /// Export a clean nyxia-bench.szvd archive to PATH and exit.
    #[arg(long = "export-bench", value_name = "PATH")]
    export_bench: Option<PathBuf>,

    /// Launch a .szvd archive or loose title folder directly into the pop-out game window.
    #[arg(long = "launch", value_name = "PATH")]
    launch: Option<PathBuf>,

    /// Start the --launch pop-out game window directly in borderless fullscreen.
    #[arg(long = "fullscreen")]
    fullscreen: bool,

    /// Vulkan physical device index to select for --smoke, --homebrew-demo, --homebrew-3d-demo, --bench, --boot-probe, or --launch.
    #[arg(long)]
    device: Option<usize>,

    /// Enable VK_LAYER_KHRONOS_validation and fail on any validation error.
    #[arg(long)]
    validation: bool,

    /// Save the final frame of --homebrew-demo or --homebrew-3d-demo as an RGBA8 PNG.
    #[arg(long = "dump-png", value_name = "PATH")]
    dump_png: Option<PathBuf>,

    /// Save per-page 256x256 RGBA8 PNGs from --bench into DIR.
    #[arg(long = "dump-dir", value_name = "DIR")]
    dump_dir: Option<PathBuf>,

    /// Write a structured, privacy-safe JSON report from --bench, --scan-dxil, or
    /// --rebuild-shader-cache to PATH.
    #[arg(long = "json-report", value_name = "PATH")]
    json_report: Option<PathBuf>,

    /// Render deterministic showcase UI PNGs (Library, Packer, Settings) into DIR.
    #[arg(long = "dump-ui-png", value_name = "DIR")]
    dump_ui_png: Option<PathBuf>,

    /// Audit PE32+ imports for a raw .exe/.dll file or a .szvd archive and exit.
    #[arg(long = "audit-imports", value_name = "PATH")]
    audit_imports: Option<PathBuf>,

    /// Validate multi-module PE32+ loader readiness (LaunchPlan) for a .szvd archive without executing guest code.
    #[arg(long = "dry-run-boot", value_name = "PATH")]
    dry_run_boot: Option<PathBuf>,

    /// Override the entry executable VFS path for --dry-run-boot, --boot-probe, or --launch.
    #[arg(long, value_name = "VFS_PATH")]
    entry: Option<String>,

    /// Run a staged live multi-module boot probe on a .szvd archive and exit.
    #[arg(long = "boot-probe", value_name = "PATH")]
    boot_probe: Option<PathBuf>,

    /// Boot probe stage for --boot-probe (map, init, entry; defaults to map) or stage filter
    /// for --pipeline-mem-diag (compute, graphics, all; defaults to all).
    #[arg(long, value_name = "STAGE")]
    stage: Option<String>,

    /// Guest execution timeout in milliseconds for --boot-probe (defaults to 5000) or --launch.
    #[arg(long = "timeout-ms", value_name = "N")]
    timeout_ms: Option<u64>,

    /// Echo HLE API calls to stderr and append recent HLE calls to --boot-probe or --launch output.
    #[arg(long = "trace-hle")]
    trace_hle: bool,

    /// Enable D3D12 stderr tracing for --boot-probe or --launch (equivalent to NYXIA_TRACE_D3D12=1).
    #[arg(long = "trace-d3d12")]
    trace_d3d12: bool,

    /// Append a "[nyxia-boot] diagnostic ..." footer line to the full --boot-probe report.
    #[arg(short = 'v', long = "verbose")]
    verbose: bool,

    /// Print only one "[nyxia-boot] stage=... status=..." summary line for --boot-probe.
    #[arg(short = 'q', long = "quiet")]
    quiet: bool,

    /// Write a deterministic, privacy-safe boot-probe summary JSON to PATH.
    #[arg(long = "probe-summary-json", value_name = "PATH")]
    probe_summary_json: Option<PathBuf>,

    /// Save the first presented RGBA8 frame from --boot-probe as a PNG (persisted immediately on present).
    #[arg(long = "dump-first-frame", value_name = "PATH")]
    dump_first_frame: Option<PathBuf>,

    /// Save the first presented non-black RGBA8 frame from --boot-probe or --launch as a PNG (persisted immediately on present).
    #[arg(long = "dump-first-nonblack-frame", value_name = "PATH")]
    dump_first_nonblack_frame: Option<PathBuf>,

    /// Save the final presented RGBA8 frame from --boot-probe or --launch as a PNG (persisted once at shutdown).
    #[arg(long = "dump-last-frame", value_name = "PATH")]
    dump_last_frame: Option<PathBuf>,

    /// Save the first published RGBA8 frame with frame_index >= FRAME from --boot-probe or --launch as a PNG
    /// (repeatable; format FRAME=PATH).
    #[arg(long = "dump-frame-at", value_name = "FRAME=PATH")]
    dump_frame_at: Vec<String>,

    /// Persist the Vulkan pipeline cache (VkPipelineCache) to PATH across --boot-probe, --launch, or GUI sessions.
    #[arg(long = "pipeline-cache", value_name = "PATH")]
    pipeline_cache: Option<PathBuf>,

    /// Persist the compiled SPIR-V shader cache to PATH across --boot-probe, --launch, or GUI sessions
    /// (defaults to PIPELINE_CACHE.spvcache when --pipeline-cache is supplied).
    #[arg(long = "shader-cache", value_name = "PATH")]
    shader_cache: Option<PathBuf>,

    /// Persist game saves (XGameSave containers and writable console drives settings:, p:/pls:, t:)
    /// under DIR across --boot-probe, --launch, or GUI sessions.
    #[arg(long = "save-dir", value_name = "DIR")]
    save_dir: Option<PathBuf>,

    /// Enable the opt-in local same-user IPC debug channel for --boot-probe or --launch
    /// (defaults to nyxia-debug-PID when NAME is omitted; pass --debug-channel=NAME to name it).
    #[arg(long = "debug-channel", value_name = "NAME", require_equals = true)]
    debug_channel: Option<Option<String>>,

    /// Give the guest the registry values listed in FILE, one `key path|value name|type|data`
    /// per line (also `NYXIA_GUEST_REGISTRY=FILE`). Without it every registry query finds nothing.
    #[arg(long = "guest-registry", value_name = "FILE")]
    guest_registry: Option<PathBuf>,

    /// Run the offline DXIL compatibility scanner on a file, folder, or .szvd archive.
    #[arg(long = "scan-dxil", value_name = "PATH")]
    scan_dxil: Option<PathBuf>,

    /// Validate emitted SPIR-V 1.6 modules via "spirv-val --target-env vulkan1.3" during
    /// --scan-dxil or --rebuild-shader-cache.
    #[arg(long = "spirv-val")]
    spirv_val: bool,

    /// Stop --scan-dxil after scanning at most N validated containers (including duplicates).
    #[arg(long = "max-containers", value_name = "N")]
    max_containers: Option<usize>,

    /// Compare --scan-dxil or --rebuild-shader-cache results against a --json-report file saved by
    /// an earlier run of the same command. A rebuild fails, and leaves an existing --shader-cache
    /// as it is, when an input newly fails.
    #[arg(long = "baseline-json", value_name = "PATH")]
    baseline_json: Option<PathBuf>,

    /// Fail --scan-dxil with a non-zero exit code on regressions vs. --baseline-json (assumes the same input corpus).
    #[arg(long = "fail-on-regression")]
    fail_on_regression: bool,

    /// Run offline per-pipeline memory attribution against a v6 Nyxia shader disk cache (NYXSPVC\0).
    #[arg(long = "pipeline-mem-diag", value_name = "SPVCACHE")]
    pipeline_mem_diag: Option<PathBuf>,

    /// Cap the number of compiled entries replayed during --pipeline-mem-diag.
    #[arg(long = "max-pipelines", value_name = "N")]
    max_pipelines: Option<usize>,

    /// Number of created pipelines per memory checkpoint batch during --pipeline-mem-diag (defaults to 16).
    #[arg(long = "batch-size", value_name = "N")]
    batch_size: Option<usize>,

    /// Destroy all created pipelines and root signatures before the final --pipeline-mem-diag checkpoint.
    #[arg(long = "destroy-pipelines-at-end")]
    destroy_pipelines_at_end: bool,

    /// Translate every shader input captured in DIR (see NYXIA_SHADER_CAPTURE_DIR) with this
    /// build, on the CPU only. --shader-cache names the cache to write.
    #[arg(long = "rebuild-shader-cache", value_name = "DIR")]
    rebuild_shader_cache: Option<PathBuf>,

    /// Replace an existing --shader-cache file during --rebuild-shader-cache.
    #[arg(long)]
    overwrite: bool,

    /// Worker threads for --rebuild-shader-cache (default: one per core, at most 8).
    #[arg(long, value_name = "N")]
    jobs: Option<usize>,

    /// Also translate these variants of each captured compute input during
    /// --rebuild-shader-cache.
    #[arg(long, value_enum, value_delimiter = ',', value_name = "VARIANT")]
    variants: Vec<shader_rebuild_cli::VariantArg>,

    /// Translate only the captured inputs whose shader digest, input identity or cache key starts
    /// with HEX (repeatable), and print the failure with the operations around its code offset.
    #[arg(long, value_delimiter = ',', value_name = "HEX")]
    only: Vec<String>,

    /// SPIR-V word budget for --rebuild-shader-cache instead of the captured one (0 = unlimited),
    /// to measure oversized modules. Writes no cache.
    #[arg(long, value_name = "WORDS")]
    spirv_word_budget: Option<u64>,

    /// Also translate the shaders of captured pipelines during --rebuild-shader-cache, including
    /// those no launch asked for, and report them in a section of their own.
    #[arg(long, requires = "rebuild_shader_cache")]
    pipeline_shaders: bool,

    /// Replay only pipelines START to END (END excluded) in identity order, which is a random
    /// sample; implies --pipeline-shaders.
    #[arg(
        long,
        value_name = "START..END",
        value_parser = parse_pipeline_range,
        requires = "rebuild_shader_cache"
    )]
    pipeline_shaders_range: Option<(usize, usize)>,
}

fn parse_pipeline_range(raw: &str) -> Result<(usize, usize), String> {
    raw.split_once("..")
        .and_then(|(start, end)| Some((start.parse().ok()?, end.parse().ok()?)))
        .filter(|(start, end)| start < end)
        .ok_or_else(|| "expected START..END with START below END".to_owned())
}

const BCPACK_TABLES_DIR_ENV: &str = "NYXIA_BCPACK_TABLES_DIR";

/// Loads optional runtime BCPack reconstruction tables from `NYXIA_BCPACK_TABLES_DIR`.
///
/// Fails closed (clearing installed tables and logging a privacy-safe diagnostic without the
/// host path) on load or validation error, without aborting launch.
fn install_bcpack_tables_from_env() {
    let Some(dir) = std::env::var_os(BCPACK_TABLES_DIR_ENV) else {
        return;
    };
    if dir.is_empty() {
        return;
    }
    match nyxia_hle::bcpack::loader::load_dir(std::path::Path::new(&dir)) {
        Ok(tables) => {
            let loaded = tables.loaded_count();
            nyxia_hle::dstorage::set_bcpack_tables(Some(std::sync::Arc::new(tables)));
            eprintln!(
                "nyxia: loaded {}",
                library::format_count(
                    loaded as u64,
                    "BCPack runtime table",
                    "BCPack runtime tables"
                )
            );
        }
        Err(err) => {
            nyxia_hle::dstorage::set_bcpack_tables(None);
            eprintln!(
                "nyxia: failed to load BCPack runtime tables ({BCPACK_TABLES_DIR_ENV}): {err}"
            );
        }
    }
}

/// Slow-frame log lines (`NYXIA_SLOW_FRAME_MS`, `NYXIA_GPU_FRAME_TIMES`), including the time
/// guest threads spend waiting.
fn install_frame_cost_accounting() {
    nyxia_d3d12::frame_cost::configure_from_env();
    if nyxia_d3d12::frame_cost::enabled() {
        nyxia_hle::kernel::set_guest_wait_observer(|handles| {
            Box::new(nyxia_d3d12::frame_cost::guest_wait(handles))
        });
        // The title may be waiting for its own loading, which these threads do.
        nyxia_hle::dstorage::set_dstorage_work_observer(|| {
            Box::new(nyxia_d3d12::frame_cost::scope(
                nyxia_d3d12::frame_cost::Category::DStorage,
            ))
        });
    }
}

/// Load the registry values for the guest, from the option or else the environment.
fn install_guest_registry(option: Option<&std::path::Path>) -> Result<()> {
    let from_env = std::env::var_os("NYXIA_GUEST_REGISTRY").filter(|v| !v.is_empty());
    let Some(path) = option.or_else(|| from_env.as_deref().map(std::path::Path::new)) else {
        return Ok(());
    };
    if let Err(error) = nyxia_hle::guest_registry::load_guest_registry(path) {
        bail!("cannot read the guest registry file: {error}");
    }
    Ok(())
}

fn main() -> Result<()> {
    attach_parent_console_if_cli();
    let cli = Cli::parse();
    validate_cli(&cli)?;
    install_guest_registry(cli.guest_registry.as_deref())?;
    nyxia_d3d12::init_renderdoc_capture_hook();
    install_frame_cost_accounting();
    // The driver counts every host import in full; half of physical memory may go to them.
    let ram = perf_hud::query_memory_snapshot().system_ram_total_bytes;
    nyxia_d3d12::set_host_import_budget(ram.map_or(0, |total| total / 2));
    let d3d12_trace_enabled = boot_summary::apply_d3d12_trace_env(cli.trace_d3d12);
    install_bcpack_tables_from_env();
    // Skipped work and the shader input capture are reported once on the way out.
    let _exit_reports = ExitReports;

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
        let report = boot_cli::run_audit_imports(&path)?;
        print!("{report}");
        return Ok(());
    }

    if let Some(path) = cli.dry_run_boot {
        let report = boot_cli::run_dry_run_boot(&path, cli.entry.as_deref())?;
        print!("{report}");
        return Ok(());
    }

    if let Some(path) = cli.boot_probe {
        let stage = parse_boot_stage_arg(cli.stage.as_deref())?.unwrap_or(boot_cli::BootStage::Map);
        let timeout_ms = cli.timeout_ms.unwrap_or(5000);
        let verbosity = if cli.quiet {
            boot_summary::BootVerbosity::Quiet
        } else if cli.verbose {
            boot_summary::BootVerbosity::Verbose
        } else {
            boot_summary::BootVerbosity::Normal
        };
        let dump_frame_at = parse_dump_frame_at_args(&cli.dump_frame_at)?;
        let resolved_debug_channel =
            debug_channel::resolve_channel_name(cli.debug_channel.as_ref().map(|o| o.as_deref()))
                .map_err(|msg| anyhow::anyhow!("{msg}"))?;
        let opts = boot_cli::BootProbeCliOptions {
            path: &path,
            entry: cli.entry.as_deref(),
            stage,
            timeout_ms,
            device: cli.device,
            validation: cli.validation,
            trace_hle: cli.trace_hle,
            verbosity,
            summary_json: cli.probe_summary_json.as_deref(),
            d3d12_trace_enabled,
            dump_first_frame: cli.dump_first_frame.as_deref(),
            dump_first_nonblack_frame: cli.dump_first_nonblack_frame.as_deref(),
            dump_last_frame: cli.dump_last_frame.as_deref(),
            dump_frame_at: &dump_frame_at,
            pipeline_cache: cli.pipeline_cache.as_deref(),
            shader_cache: cli.shader_cache.as_deref(),
            save_dir: cli.save_dir.as_deref(),
            debug_channel: resolved_debug_channel.as_deref(),
        };
        let stdout = std::io::stdout();
        let mut lock = stdout.lock();
        return boot_cli::run_boot_probe_cli(&opts, &mut lock);
    }

    if let Some(path) = cli.scan_dxil {
        return dxil_scan_cli::run_dxil_scan_cli(
            &path,
            cli.spirv_val,
            cli.max_containers,
            cli.json_report.as_deref(),
            cli.baseline_json.as_deref(),
            cli.fail_on_regression,
        );
    }

    if let Some(spvcache_path) = cli.pipeline_mem_diag {
        let stage_filter = match cli.stage.as_deref() {
            Some(raw) => pipeline_mem_diag::StageFilter::parse(raw)?,
            None => pipeline_mem_diag::StageFilter::All,
        };
        let batch_size = cli
            .batch_size
            .unwrap_or(pipeline_mem_diag::DEFAULT_BATCH_SIZE);
        return pipeline_mem_diag::run_pipeline_mem_diag_cli(
            &spvcache_path,
            cli.pipeline_cache.as_deref(),
            cli.device,
            cli.validation,
            stage_filter,
            cli.max_pipelines,
            batch_size,
            cli.destroy_pipelines_at_end,
            cli.json_report.as_deref(),
        );
    }

    if let Some(dir) = cli.rebuild_shader_cache {
        return shader_rebuild_cli::run_shader_rebuild_cli(
            &dir,
            &shader_rebuild_cli::RebuildCliOptions {
                output: cli.shader_cache.as_deref(),
                overwrite: cli.overwrite,
                jobs: cli.jobs.unwrap_or(0),
                variants: &cli.variants,
                spirv_val: cli.spirv_val,
                json_report: cli.json_report.as_deref(),
                baseline_json: cli.baseline_json.as_deref(),
                only: &cli.only,
                max_words: cli.spirv_word_budget,
                pipelines: (cli.pipeline_shaders || cli.pipeline_shaders_range.is_some())
                    .then_some(nyxia_d3d12::shader_capture::PipelineReplayOptions {
                        range: cli.pipeline_shaders_range,
                    }),
            },
        );
    }

    if let Some(path) = cli.launch {
        let dump_frame_at = parse_dump_frame_at_args(&cli.dump_frame_at)?;
        let resolved_debug_channel =
            debug_channel::resolve_channel_name(cli.debug_channel.as_ref().map(|o| o.as_deref()))
                .map_err(|msg| anyhow::anyhow!("{msg}"))?;
        // Taken before a window opens: with the name in another session's hands, a client would
        // ask that session without noticing.
        let debug_channel = resolved_debug_channel
            .map(|name| {
                debug_channel::ReservedDebugChannel::bind(&name)
                    .map_err(|err| anyhow::anyhow!("start --debug-channel '{name}': {err}"))
            })
            .transpose()?;
        let launch_request = game_window::LaunchRequest {
            path,
            entry: cli.entry,
            device: cli.device,
            validation: cli.validation,
            fullscreen: cli.fullscreen,
            timeout_ms: cli.timeout_ms,
            trace_hle: cli.trace_hle,
            probe_summary_json: cli.probe_summary_json,
            dump_first_nonblack_frame: cli.dump_first_nonblack_frame,
            dump_last_frame: cli.dump_last_frame,
            dump_frame_at,
            debug_channel,
        };
        return run_gui(
            cli.pipeline_cache,
            cli.shader_cache,
            cli.save_dir,
            Some(launch_request),
        );
    }

    run_gui(cli.pipeline_cache, cli.shader_cache, cli.save_dir, None)
}

/// Prints the skipped-work table, and flushes the shader input capture when one is active.
struct ExitReports;

impl Drop for ExitReports {
    fn drop(&mut self) {
        nyxia_d3d12::skip_ledger::report_skipped_work();
        nyxia_d3d12::rt_control::shadow_late_pages::report();
        nyxia_d3d12::shader_capture::report_process_shader_capture();
    }
}

pub(crate) fn write_report_and_flush<W: std::io::Write>(
    mut out: W,
    report: &str,
) -> std::io::Result<()> {
    out.write_all(report.as_bytes())?;
    out.flush()
}

fn parse_boot_stage_arg(raw: Option<&str>) -> Result<Option<boot_cli::BootStage>> {
    match raw {
        Some(value) => <boot_cli::BootStage as clap::ValueEnum>::from_str(value, false)
            .map(Some)
            .map_err(|_| anyhow::anyhow!("--stage for --boot-probe must be map, init, or entry")),
        None => Ok(None),
    }
}

fn validate_cli(cli: &Cli) -> Result<()> {
    let modes = u8::from(cli.smoke)
        + u8::from(cli.homebrew_demo)
        + u8::from(cli.homebrew_3d_demo)
        + u8::from(cli.bench)
        + u8::from(cli.export_bench.is_some())
        + u8::from(cli.dump_ui_png.is_some())
        + u8::from(cli.audit_imports.is_some())
        + u8::from(cli.dry_run_boot.is_some())
        + u8::from(cli.boot_probe.is_some())
        + u8::from(cli.scan_dxil.is_some())
        + u8::from(cli.pipeline_mem_diag.is_some())
        + u8::from(cli.rebuild_shader_cache.is_some())
        + u8::from(cli.launch.is_some());
    if modes > 1 {
        bail!(
            "--smoke, --homebrew-demo, --homebrew-3d-demo, --bench, --export-bench, --dump-ui-png, --audit-imports, --dry-run-boot, --boot-probe, --scan-dxil, --pipeline-mem-diag, --rebuild-shader-cache, and --launch are mutually exclusive"
        );
    }

    if let Some(path) = &cli.launch
        && path.as_os_str().is_empty()
    {
        bail!("--launch path must not be empty");
    }

    if cli.fullscreen && cli.launch.is_none() {
        bail!("--fullscreen requires --launch");
    }

    if !cli.smoke
        && !cli.homebrew_demo
        && !cli.homebrew_3d_demo
        && !cli.bench
        && cli.boot_probe.is_none()
        && cli.pipeline_mem_diag.is_none()
        && cli.launch.is_none()
        && (cli.device.is_some() || cli.validation)
    {
        bail!(
            "--device and --validation require --smoke, --homebrew-demo, --homebrew-3d-demo, --bench, --boot-probe, --pipeline-mem-diag, or --launch"
        );
    }

    if cli.dump_png.is_some() && !cli.homebrew_demo && !cli.homebrew_3d_demo {
        bail!("--dump-png requires --homebrew-demo or --homebrew-3d-demo");
    }

    if cli.dump_dir.is_some() && !cli.bench {
        bail!("--dump-dir requires --bench");
    }

    let rebuild = cli.rebuild_shader_cache.is_some();
    if let Some(dir) = &cli.rebuild_shader_cache {
        validate_dir_path(dir, "--rebuild-shader-cache")?;
    }
    let narrowed = !cli.only.is_empty() || cli.spirv_word_budget.is_some();
    if !rebuild && (cli.overwrite || cli.jobs.is_some() || !cli.variants.is_empty()) {
        bail!("--overwrite, --jobs, and --variants require --rebuild-shader-cache");
    }
    if !rebuild && narrowed {
        bail!("--only and --spirv-word-budget require --rebuild-shader-cache");
    }
    if narrowed && (cli.shader_cache.is_some() || cli.baseline_json.is_some()) {
        bail!(
            "--only and --spirv-word-budget cannot be used with --shader-cache or --baseline-json"
        );
    }
    if cli
        .only
        .iter()
        .any(|p| p.is_empty() || !p.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')))
    {
        bail!("--only takes lowercase hex prefixes");
    }
    if cli.jobs == Some(0) {
        bail!("--jobs must be greater than 0");
    }

    if cli.json_report.is_some()
        && !cli.bench
        && cli.scan_dxil.is_none()
        && cli.pipeline_mem_diag.is_none()
        && !rebuild
    {
        bail!(
            "--json-report requires --bench, --scan-dxil, --pipeline-mem-diag, or --rebuild-shader-cache"
        );
    }

    if (cli.scan_dxil.is_some() || cli.pipeline_mem_diag.is_some() || rebuild)
        && let Some(path) = &cli.json_report
    {
        validate_file_path(path, "--json-report")?;
    }

    if let Some(path) = &cli.pipeline_mem_diag {
        validate_file_path(path, "--pipeline-mem-diag")?;
    }

    if let Some(n) = cli.max_pipelines {
        if cli.pipeline_mem_diag.is_none() {
            bail!("--max-pipelines requires --pipeline-mem-diag");
        }
        if n == 0 {
            bail!("--max-pipelines must be greater than 0");
        }
    }

    if let Some(n) = cli.batch_size {
        if cli.pipeline_mem_diag.is_none() {
            bail!("--batch-size requires --pipeline-mem-diag");
        }
        if n == 0 {
            bail!("--batch-size must be greater than 0");
        }
    }

    if cli.destroy_pipelines_at_end && cli.pipeline_mem_diag.is_none() {
        bail!("--destroy-pipelines-at-end requires --pipeline-mem-diag");
    }

    if cli.spirv_val && cli.scan_dxil.is_none() && !rebuild {
        bail!("--spirv-val requires --scan-dxil or --rebuild-shader-cache");
    }

    if let Some(n) = cli.max_containers {
        if cli.scan_dxil.is_none() {
            bail!("--max-containers requires --scan-dxil");
        }
        if n == 0 {
            bail!("--max-containers must be greater than 0");
        }
    }

    if cli.baseline_json.is_some() && cli.scan_dxil.is_none() && !rebuild {
        bail!("--baseline-json requires --scan-dxil or --rebuild-shader-cache");
    }

    if let Some(path) = &cli.baseline_json {
        validate_file_path(path, "--baseline-json")?;
    }

    if cli.fail_on_regression && cli.baseline_json.is_none() {
        bail!("--fail-on-regression requires --baseline-json");
    }

    if cli.entry.is_some()
        && cli.dry_run_boot.is_none()
        && cli.boot_probe.is_none()
        && cli.launch.is_none()
    {
        bail!("--entry requires --dry-run-boot, --boot-probe, or --launch");
    }

    if let Some(raw_stage) = cli.stage.as_deref() {
        if cli.boot_probe.is_some() {
            let _ = parse_boot_stage_arg(Some(raw_stage))?;
        } else if cli.pipeline_mem_diag.is_some() {
            let _ = pipeline_mem_diag::StageFilter::parse(raw_stage)?;
        } else {
            bail!("--stage requires --boot-probe or --pipeline-mem-diag");
        }
    }

    if let Some(ms) = cli.timeout_ms {
        if cli.boot_probe.is_none() && cli.launch.is_none() {
            bail!("--timeout-ms requires --boot-probe or --launch");
        }
        if ms == 0 {
            bail!("--timeout-ms must be greater than 0");
        }
    }

    if cli.trace_hle && cli.boot_probe.is_none() && cli.launch.is_none() {
        bail!("--trace-hle requires --boot-probe or --launch");
    }

    if cli.verbose && cli.quiet {
        bail!("--verbose and --quiet are mutually exclusive");
    }

    if (cli.verbose || cli.quiet) && cli.boot_probe.is_none() {
        bail!("--verbose and --quiet require --boot-probe");
    }

    if cli.trace_d3d12 && cli.boot_probe.is_none() && cli.launch.is_none() {
        bail!("--trace-d3d12 requires --boot-probe or --launch");
    }

    if cli.probe_summary_json.is_some() && cli.boot_probe.is_none() && cli.launch.is_none() {
        bail!("--probe-summary-json requires --boot-probe or --launch");
    }

    if let Some(path) = &cli.probe_summary_json
        && path
            .file_name()
            .is_none_or(|file_name| file_name.is_empty())
    {
        bail!("--probe-summary-json path must name a file");
    }

    if cli.dump_first_frame.is_some() && cli.boot_probe.is_none() {
        bail!("--dump-first-frame requires --boot-probe");
    }

    if let Some(path) = &cli.dump_first_frame {
        validate_file_path(path, "--dump-first-frame")?;
    }

    if cli.dump_first_nonblack_frame.is_some() && cli.boot_probe.is_none() && cli.launch.is_none() {
        bail!("--dump-first-nonblack-frame requires --boot-probe or --launch");
    }

    if let Some(path) = &cli.dump_first_nonblack_frame {
        validate_file_path(path, "--dump-first-nonblack-frame")?;
    }

    if cli.dump_last_frame.is_some() && cli.boot_probe.is_none() && cli.launch.is_none() {
        bail!("--dump-last-frame requires --boot-probe or --launch");
    }

    if let Some(path) = &cli.dump_last_frame {
        validate_file_path(path, "--dump-last-frame")?;
    }

    if !cli.dump_frame_at.is_empty() && cli.boot_probe.is_none() && cli.launch.is_none() {
        bail!("--dump-frame-at requires --boot-probe or --launch");
    }

    if !cli.dump_frame_at.is_empty() {
        let parsed = parse_dump_frame_at_args(&cli.dump_frame_at)?;
        if let Some(last_path) = &cli.dump_last_frame {
            let last_key = normalize_output_path_key(last_path);
            if parsed
                .iter()
                .any(|(_, p)| normalize_output_path_key(p) == last_key)
            {
                bail!("--dump-frame-at and --dump-last-frame must use distinct output paths");
            }
        }
    }

    if cli.pipeline_cache.is_some()
        && modes > 0
        && cli.boot_probe.is_none()
        && cli.pipeline_mem_diag.is_none()
        && cli.launch.is_none()
    {
        bail!("--pipeline-cache requires --boot-probe, --pipeline-mem-diag, --launch, or GUI mode");
    }

    if let Some(path) = &cli.pipeline_cache {
        validate_file_path(path, "--pipeline-cache")?;
    }

    if cli.shader_cache.is_some()
        && modes > 0
        && cli.boot_probe.is_none()
        && cli.launch.is_none()
        && !rebuild
    {
        bail!(
            "--shader-cache requires --boot-probe, --launch, --rebuild-shader-cache, or GUI mode"
        );
    }

    if let Some(path) = &cli.shader_cache {
        validate_file_path(path, "--shader-cache")?;
    }

    if cli.save_dir.is_some() && modes > 0 && cli.boot_probe.is_none() && cli.launch.is_none() {
        bail!("--save-dir requires --boot-probe, --launch, or GUI mode");
    }

    if let Some(path) = &cli.save_dir {
        validate_dir_path(path, "--save-dir")?;
    }

    if let Some(channel_opt) = &cli.debug_channel {
        if cli.boot_probe.is_none() && cli.launch.is_none() {
            bail!("--debug-channel requires --boot-probe or --launch");
        }
        debug_channel::resolve_channel_name(Some(channel_opt.as_deref()))
            .map_err(|msg| anyhow::anyhow!("{msg}"))?;
    }

    Ok(())
}

fn normalize_output_path_key(path: &std::path::Path) -> PathBuf {
    path.components()
        .filter(|component| !matches!(component, std::path::Component::CurDir))
        .collect()
}

fn parse_dump_frame_at_args(raw_args: &[String]) -> Result<Vec<(u64, PathBuf)>> {
    let mut targets = Vec::with_capacity(raw_args.len());
    for raw in raw_args {
        let Some((frame_str, path_str)) = raw.split_once('=') else {
            bail!("--dump-frame-at must use FRAME=PATH format");
        };
        if frame_str.is_empty() || !frame_str.bytes().all(|b| b.is_ascii_digit()) {
            bail!("--dump-frame-at frame index must be a valid u64");
        }
        let frame_index = frame_str
            .parse::<u64>()
            .map_err(|_| anyhow::anyhow!("--dump-frame-at frame index must be a valid u64"))?;
        let path = PathBuf::from(path_str);
        validate_file_path(&path, "--dump-frame-at")?;
        targets.push((frame_index, path));
    }
    targets.sort_by_key(|(frame_index, _)| *frame_index);
    if targets.windows(2).any(|w| w[0].0 == w[1].0) {
        bail!("--dump-frame-at contains duplicate frame index");
    }
    let mut seen_paths = std::collections::BTreeSet::new();
    for (_, path) in &targets {
        if !seen_paths.insert(normalize_output_path_key(path)) {
            bail!("--dump-frame-at contains duplicate output path");
        }
    }
    Ok(targets)
}

fn validate_file_path(path: &std::path::Path, flag: &str) -> Result<()> {
    if path.as_os_str().is_empty()
        || boot_summary::ends_with_path_separator(path)
        || path
            .file_name()
            .is_none_or(|file_name| file_name.is_empty())
    {
        bail!("{flag} path must name a file");
    }
    if path.is_dir() {
        bail!("{flag} path must name a file, not a directory");
    }
    Ok(())
}

fn validate_dir_path(path: &std::path::Path, flag: &str) -> Result<()> {
    if path.as_os_str().is_empty() {
        bail!("{flag} path must not be empty");
    }
    if matches!(std::fs::metadata(path), Ok(meta) if !meta.is_dir()) {
        bail!("{flag} path must name a directory, not a file");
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

        let cli = Cli::parse_from([
            "nyxia-app",
            "--dry-run-boot",
            "title.szvd",
            "--audit-imports",
            "title.szvd",
        ]);
        assert!(validate_cli(&cli).is_err());

        let cli = Cli::parse_from(["nyxia-app", "--dry-run-boot", "title.szvd", "--smoke"]);
        assert!(validate_cli(&cli).is_err());
    }

    #[test]
    fn cli_rejects_entry_without_dry_run_boot() {
        let cli = Cli::parse_from(["nyxia-app", "--entry", "game.exe"]);
        assert!(validate_cli(&cli).is_err());

        let cli = Cli::parse_from([
            "nyxia-app",
            "--audit-imports",
            "title.szvd",
            "--entry",
            "game.exe",
        ]);
        assert!(validate_cli(&cli).is_err());

        let cli = Cli::parse_from([
            "nyxia-app",
            "--dry-run-boot",
            "title.szvd",
            "--entry",
            "game.exe",
        ]);
        assert!(validate_cli(&cli).is_ok());

        let cli = Cli::parse_from([
            "nyxia-app",
            "--boot-probe",
            "title.szvd",
            "--entry",
            "game.exe",
        ]);
        assert!(validate_cli(&cli).is_ok());
    }

    #[test]
    fn cli_validates_boot_probe_flags_and_mutual_exclusion() {
        // --stage and --timeout-ms rejected without --boot-probe
        let cli = Cli::parse_from(["nyxia-app", "--stage", "init"]);
        assert!(validate_cli(&cli).is_err());

        let cli = Cli::parse_from(["nyxia-app", "--timeout-ms", "1000"]);
        assert!(validate_cli(&cli).is_err());

        // --timeout-ms 0 rejected even with --boot-probe
        let cli = Cli::parse_from([
            "nyxia-app",
            "--boot-probe",
            "title.szvd",
            "--timeout-ms",
            "0",
        ]);
        assert!(validate_cli(&cli).is_err());

        // Mutually exclusive with --dry-run-boot, --audit-imports, --smoke
        let cli = Cli::parse_from([
            "nyxia-app",
            "--boot-probe",
            "title.szvd",
            "--dry-run-boot",
            "title.szvd",
        ]);
        assert!(validate_cli(&cli).is_err());

        let cli = Cli::parse_from([
            "nyxia-app",
            "--boot-probe",
            "title.szvd",
            "--audit-imports",
            "title.szvd",
        ]);
        assert!(validate_cli(&cli).is_err());

        let cli = Cli::parse_from(["nyxia-app", "--boot-probe", "title.szvd", "--smoke"]);
        assert!(validate_cli(&cli).is_err());

        // Valid combinations with --stage, --timeout-ms, --device, --validation, --entry
        let cli = Cli::parse_from([
            "nyxia-app",
            "--boot-probe",
            "title.szvd",
            "--stage",
            "entry",
            "--timeout-ms",
            "2500",
            "--device",
            "0",
            "--validation",
            "--entry",
            "bin/game.exe",
        ]);
        assert!(validate_cli(&cli).is_ok());
        assert_eq!(cli.stage.as_deref(), Some("entry"));
        assert_eq!(cli.timeout_ms, Some(2500));
    }

    #[test]
    fn cli_validates_trace_hle_flag() {
        let cli = Cli::parse_from(["nyxia-app", "--trace-hle"]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--trace-hle requires --boot-probe or --launch"
        );

        let cli = Cli::parse_from(["nyxia-app", "--dry-run-boot", "title.szvd", "--trace-hle"]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--trace-hle requires --boot-probe or --launch"
        );

        let cli = Cli::parse_from(["nyxia-app", "--smoke", "--trace-hle"]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--trace-hle requires --boot-probe or --launch"
        );

        let cli = Cli::parse_from(["nyxia-app", "--bench", "--trace-hle"]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--trace-hle requires --boot-probe or --launch"
        );

        let cli = Cli::parse_from(["nyxia-app", "--boot-probe", "title.szvd", "--trace-hle"]);
        assert!(validate_cli(&cli).is_ok());
        assert!(cli.trace_hle);

        let cli = Cli::parse_from(["nyxia-app", "--launch", "title.szvd", "--trace-hle"]);
        assert!(validate_cli(&cli).is_ok());
        assert!(cli.trace_hle);
    }

    #[test]
    fn cli_validates_trace_d3d12_flag() {
        let cli = Cli::parse_from(["nyxia-app", "--trace-d3d12"]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--trace-d3d12 requires --boot-probe or --launch"
        );

        let cli = Cli::parse_from(["nyxia-app", "--dry-run-boot", "title.szvd", "--trace-d3d12"]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--trace-d3d12 requires --boot-probe or --launch"
        );

        let cli = Cli::parse_from(["nyxia-app", "--smoke", "--trace-d3d12"]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--trace-d3d12 requires --boot-probe or --launch"
        );

        let cli = Cli::parse_from(["nyxia-app", "--bench", "--trace-d3d12"]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--trace-d3d12 requires --boot-probe or --launch"
        );

        // Value-less flag: `--trace-d3d12=1` is a clap error.
        assert!(
            Cli::try_parse_from(["nyxia-app", "--boot-probe", "title.szvd", "--trace-d3d12=1"])
                .is_err()
        );

        let cli = Cli::parse_from(["nyxia-app", "--boot-probe", "title.szvd", "--trace-d3d12"]);
        assert!(validate_cli(&cli).is_ok());
        assert!(cli.trace_d3d12);

        let cli = Cli::parse_from([
            "nyxia-app",
            "--boot-probe",
            "title.szvd",
            "--stage",
            "map",
            "--trace-d3d12",
        ]);
        assert!(validate_cli(&cli).is_ok());
        assert!(cli.trace_d3d12);

        let cli = Cli::parse_from(["nyxia-app", "--launch", "title.szvd", "--trace-d3d12"]);
        assert!(validate_cli(&cli).is_ok());
        assert!(cli.trace_d3d12);

        let cli = Cli::parse_from([
            "nyxia-app",
            "--launch",
            "title.szvd",
            "--trace-hle",
            "--trace-d3d12",
        ]);
        assert!(validate_cli(&cli).is_ok());
        assert!(cli.trace_hle);
        assert!(cli.trace_d3d12);
    }

    #[test]
    fn cli_validates_verbosity_and_summary_flags() {
        let cli = Cli::parse_from([
            "nyxia-app",
            "--boot-probe",
            "title.szvd",
            "--verbose",
            "--quiet",
        ]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--verbose and --quiet are mutually exclusive"
        );

        let cli = Cli::parse_from(["nyxia-app", "--verbose"]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--verbose and --quiet require --boot-probe"
        );

        let cli = Cli::parse_from(["nyxia-app", "--quiet"]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--verbose and --quiet require --boot-probe"
        );

        let cli = Cli::parse_from(["nyxia-app", "--boot-probe", "title.szvd", "-v"]);
        assert!(validate_cli(&cli).is_ok());
        assert!(cli.verbose);
        assert!(!cli.quiet);

        let cli = Cli::parse_from(["nyxia-app", "--boot-probe", "title.szvd", "-q"]);
        assert!(validate_cli(&cli).is_ok());
        assert!(cli.quiet);
        assert!(!cli.verbose);

        let cli = Cli::parse_from([
            "nyxia-app",
            "--boot-probe",
            "title.szvd",
            "--probe-summary-json",
            "out.json",
        ]);
        assert!(validate_cli(&cli).is_ok());
        assert_eq!(cli.probe_summary_json, Some(PathBuf::from("out.json")));

        let cli = Cli::parse_from([
            "nyxia-app",
            "--dry-run-boot",
            "title.szvd",
            "--probe-summary-json",
            "out.json",
        ]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--probe-summary-json requires --boot-probe or --launch"
        );

        let cli = Cli::parse_from(["nyxia-app", "--bench", "--probe-summary-json", "out.json"]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--probe-summary-json requires --boot-probe or --launch"
        );

        let cli = Cli::parse_from([
            "nyxia-app",
            "--boot-probe",
            "title.szvd",
            "--quiet",
            "--trace-d3d12",
            "--probe-summary-json",
            "out.json",
            "--trace-hle",
        ]);
        assert!(validate_cli(&cli).is_ok());
        assert!(cli.quiet);
        assert!(cli.trace_d3d12);
        assert!(cli.trace_hle);
        assert_eq!(cli.probe_summary_json, Some(PathBuf::from("out.json")));
    }

    #[test]
    fn cli_rejects_probe_summary_json_paths_without_file_name() {
        let root = std::path::MAIN_SEPARATOR.to_string();
        let cli = Cli::parse_from([
            "nyxia-app",
            "--boot-probe",
            "title.szvd",
            "--probe-summary-json",
            root.as_str(),
        ]);
        assert!(validate_cli(&cli).is_err());
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--probe-summary-json path must name a file"
        );

        // Empty path (also rejected by clap in some CLI paths) fails fast in validate_cli too.
        let mut cli = Cli::parse_from(["nyxia-app", "--boot-probe", "title.szvd"]);
        cli.probe_summary_json = Some(PathBuf::from(""));
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--probe-summary-json path must name a file"
        );

        // A root path from direct construction fails fast as well.
        let mut cli = Cli::parse_from(["nyxia-app", "--boot-probe", "title.szvd"]);
        cli.probe_summary_json = Some(PathBuf::from(&root));
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--probe-summary-json path must name a file"
        );

        // Non-probe modes still report the --boot-probe requirement before path shape.
        let cli = Cli::parse_from([
            "nyxia-app",
            "--dry-run-boot",
            "title.szvd",
            "--probe-summary-json",
            root.as_str(),
        ]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--probe-summary-json requires --boot-probe or --launch"
        );
    }

    #[test]
    fn cli_help_documents_new_flags() {
        let err = Cli::try_parse_from(["nyxia-app", "--help"])
            .expect_err("--help exits via clap DisplayHelp");
        assert_eq!(err.kind(), clap::error::ErrorKind::DisplayHelp);
        let text = err.to_string();
        assert!(text.contains("--launch"), "{text}");
        assert!(text.contains("--fullscreen"), "{text}");
        assert!(text.contains("--trace-d3d12"), "{text}");
        assert!(text.contains("--verbose"), "{text}");
        assert!(text.contains("--quiet"), "{text}");
        assert!(text.contains("--probe-summary-json"), "{text}");
        assert!(text.contains("--dump-first-frame"), "{text}");
        assert!(text.contains("--dump-first-nonblack-frame"), "{text}");
        assert!(text.contains("--dump-last-frame"), "{text}");
        assert!(text.contains("--dump-frame-at"), "{text}");
        assert!(text.contains("--pipeline-cache"), "{text}");
        assert!(text.contains("--scan-dxil"), "{text}");
        assert!(text.contains("--spirv-val"), "{text}");
        assert!(text.contains("--max-containers"), "{text}");
        assert!(text.contains("--baseline-json"), "{text}");
        assert!(text.contains("--fail-on-regression"), "{text}");
        assert!(text.contains("--rebuild-shader-cache"), "{text}");
    }

    #[test]
    fn cli_validates_rebuild_shader_cache_flags() {
        let cli = Cli::parse_from([
            "nyxia-app",
            "--rebuild-shader-cache",
            "captured",
            "--shader-cache",
            "out.spvcache",
            "--overwrite",
            "--jobs",
            "2",
            "--variants",
            "telemetry,bvh-float",
            "--spirv-val",
            "--json-report",
            "out.json",
            "--baseline-json",
            "base.json",
        ]);
        validate_cli(&cli).expect("every companion flag");
        assert_eq!(cli.variants.len(), 2);

        let cli = Cli::parse_from([
            "nyxia-app",
            "--rebuild-shader-cache",
            "c",
            "--only",
            "0a1b,ff",
            "--spirv-word-budget",
            "0",
        ]);
        validate_cli(&cli).expect("selection");
        assert_eq!(cli.only, ["0a1b", "ff"]);
        for extra in [["--only", "XYZ"], ["--shader-cache", "out.spvcache"]] {
            let mut args = vec![
                "nyxia-app",
                "--rebuild-shader-cache",
                "c",
                "--spirv-word-budget",
                "0",
            ];
            args.extend(extra);
            assert!(validate_cli(&Cli::parse_from(args)).is_err(), "{extra:?}");
        }
        let cli = Cli::parse_from(["nyxia-app", "--only", "ab"]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--only and --spirv-word-budget require --rebuild-shader-cache"
        );

        let cli = Cli::parse_from(["nyxia-app", "--overwrite"]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--overwrite, --jobs, and --variants require --rebuild-shader-cache"
        );
        let cli = Cli::parse_from(["nyxia-app", "--rebuild-shader-cache", "c", "--jobs", "0"]);
        assert!(validate_cli(&cli).is_err());
        let cli = Cli::parse_from(["nyxia-app", "--rebuild-shader-cache", "c", "--smoke"]);
        assert!(validate_cli(&cli).is_err());
        let cli = Cli::parse_from(["nyxia-app", "--rebuild-shader-cache", "c", "--device", "0"]);
        assert!(validate_cli(&cli).is_err());
        let cli = Cli::parse_from([
            "nyxia-app",
            "--rebuild-shader-cache",
            "c",
            "--pipeline-mem-diag",
            "in.spvcache",
        ]);
        let err = validate_cli(&cli).unwrap_err().to_string();
        assert!(err.contains("mutually exclusive"), "{err}");
        // Neither mode takes the other's companion flags.
        for args in [
            ["--rebuild-shader-cache", "c", "--batch-size", "4"].as_slice(),
            &["--rebuild-shader-cache", "c", "--pipeline-cache", "p.bin"],
            &["--pipeline-mem-diag", "in.spvcache", "--jobs", "2"],
            &[
                "--pipeline-mem-diag",
                "in.spvcache",
                "--shader-cache",
                "out.spvcache",
            ],
        ] {
            let cli = Cli::parse_from(std::iter::once(&"nyxia-app").chain(args));
            assert!(validate_cli(&cli).is_err(), "{args:?}");
        }
    }

    #[test]
    fn cli_validates_scan_dxil_flags_and_mutual_exclusion() {
        // Companion flags rejected without --scan-dxil
        let cli = Cli::parse_from(["nyxia-app", "--spirv-val"]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--spirv-val requires --scan-dxil or --rebuild-shader-cache"
        );
        let cli = Cli::parse_from(["nyxia-app", "--max-containers", "10"]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--max-containers requires --scan-dxil"
        );
        let cli = Cli::parse_from([
            "nyxia-app",
            "--scan-dxil",
            "in.szvd",
            "--max-containers",
            "0",
        ]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--max-containers must be greater than 0"
        );

        // --json-report accepted with --bench and --scan-dxil, rejected otherwise
        let cli = Cli::parse_from(["nyxia-app", "--json-report", "out.json"]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--json-report requires --bench, --scan-dxil, --pipeline-mem-diag, or --rebuild-shader-cache"
        );
        let cli = Cli::parse_from(["nyxia-app", "--bench", "--json-report", "out.json"]);
        assert!(validate_cli(&cli).is_ok());
        let cli = Cli::parse_from([
            "nyxia-app",
            "--scan-dxil",
            "in.szvd",
            "--spirv-val",
            "--max-containers",
            "5",
            "--json-report",
            "out.json",
        ]);
        assert!(validate_cli(&cli).is_ok());

        // Reject directory/empty --json-report with --scan-dxil
        let mut cli = Cli::parse_from(["nyxia-app", "--scan-dxil", "in.szvd"]);
        cli.json_report = Some(PathBuf::from(""));
        assert!(validate_cli(&cli).is_err());

        // --baseline-json and --fail-on-regression validation
        let cli = Cli::parse_from(["nyxia-app", "--baseline-json", "base.json"]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--baseline-json requires --scan-dxil or --rebuild-shader-cache"
        );
        let cli = Cli::parse_from(["nyxia-app", "--fail-on-regression"]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--fail-on-regression requires --baseline-json"
        );
        let cli = Cli::parse_from([
            "nyxia-app",
            "--scan-dxil",
            "in.szvd",
            "--fail-on-regression",
        ]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--fail-on-regression requires --baseline-json"
        );
        let cli = Cli::parse_from([
            "nyxia-app",
            "--bench",
            "--baseline-json",
            "base.json",
            "--fail-on-regression",
        ]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--baseline-json requires --scan-dxil or --rebuild-shader-cache"
        );
        assert!(
            Cli::try_parse_from(["nyxia-app", "--scan-dxil", "in.szvd", "--baseline-json"])
                .is_err()
        );
        let mut cli = Cli::parse_from(["nyxia-app", "--scan-dxil", "in.szvd"]);
        cli.baseline_json = Some(PathBuf::from(""));
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--baseline-json path must name a file"
        );
        let cli = Cli::parse_from([
            "nyxia-app",
            "--scan-dxil",
            "in.szvd",
            "--baseline-json",
            "base.json",
        ]);
        assert!(validate_cli(&cli).is_ok());
        let cli = Cli::parse_from([
            "nyxia-app",
            "--scan-dxil",
            "in.szvd",
            "--baseline-json",
            "base.json",
            "--fail-on-regression",
        ]);
        assert!(validate_cli(&cli).is_ok());

        // Mutual exclusion with other modes
        for other in [
            vec!["--smoke"],
            vec!["--bench"],
            vec!["--audit-imports", "t.szvd"],
            vec!["--dry-run-boot", "t.szvd"],
            vec!["--boot-probe", "t.szvd"],
        ] {
            let mut args = vec!["nyxia-app", "--scan-dxil", "in.szvd"];
            args.extend(other);
            let cli = Cli::parse_from(args);
            assert!(validate_cli(&cli).is_err());
        }

        // Reject unrelated runtime flags with --scan-dxil
        for bad in [
            vec!["--device", "0"],
            vec!["--validation"],
            vec!["--dump-png", "f.png"],
            vec!["--entry", "a.exe"],
            vec!["--stage", "map"],
            vec!["--timeout-ms", "100"],
            vec!["--trace-hle"],
            vec!["--trace-d3d12"],
            vec!["--verbose"],
            vec!["--quiet"],
            vec!["--probe-summary-json", "p.json"],
            vec!["--dump-first-frame", "f.png"],
            vec!["--dump-first-nonblack-frame", "nb.png"],
            vec!["--dump-last-frame", "last.png"],
            vec!["--dump-frame-at", "10=f10.png"],
            vec!["--pipeline-cache", "cache.bin"],
        ] {
            let mut args = vec!["nyxia-app", "--scan-dxil", "in.szvd"];
            args.extend(bad);
            let cli = Cli::parse_from(args);
            assert!(validate_cli(&cli).is_err());
        }
    }

    #[test]
    fn cli_validates_dump_first_frame_flag() {
        for args in [
            vec!["nyxia-app", "--dump-first-frame", "frame0.png"],
            vec![
                "nyxia-app",
                "--dry-run-boot",
                "title.szvd",
                "--dump-first-frame",
                "frame0.png",
            ],
            vec!["nyxia-app", "--bench", "--dump-first-frame", "frame0.png"],
        ] {
            let cli = Cli::parse_from(args);
            assert_eq!(
                validate_cli(&cli).unwrap_err().to_string(),
                "--dump-first-frame requires --boot-probe"
            );
        }

        let root = std::path::MAIN_SEPARATOR.to_string();
        for bad in ["", root.as_str(), "out/dir/", "out\\dir\\", "/", "."] {
            let mut cli = Cli::parse_from(["nyxia-app", "--boot-probe", "title.szvd"]);
            cli.dump_first_frame = Some(PathBuf::from(bad));
            assert_eq!(
                validate_cli(&cli).unwrap_err().to_string(),
                "--dump-first-frame path must name a file",
                "for {bad:?}"
            );
        }

        let tmp_dir =
            std::env::temp_dir().join(format!("nyxia-cli-dump-dir-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let cli = Cli::parse_from([
            "nyxia-app",
            "--boot-probe",
            "title.szvd",
            "--dump-first-frame",
            tmp_dir.to_str().unwrap(),
        ]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--dump-first-frame path must name a file, not a directory"
        );
        let _ = std::fs::remove_dir_all(&tmp_dir);

        for stage in ["map", "init", "entry"] {
            let cli = Cli::parse_from([
                "nyxia-app",
                "--boot-probe",
                "title.szvd",
                "--stage",
                stage,
                "--dump-first-frame",
                "frame0.png",
            ]);
            assert!(validate_cli(&cli).is_ok(), "stage={stage}");
            assert_eq!(cli.dump_first_frame, Some(PathBuf::from("frame0.png")));
        }
    }

    #[test]
    fn cli_validates_dump_first_nonblack_frame_flag() {
        for args in [
            vec!["nyxia-app", "--dump-first-nonblack-frame", "nonblack.png"],
            vec![
                "nyxia-app",
                "--dry-run-boot",
                "title.szvd",
                "--dump-first-nonblack-frame",
                "nonblack.png",
            ],
            vec![
                "nyxia-app",
                "--bench",
                "--dump-first-nonblack-frame",
                "nonblack.png",
            ],
        ] {
            let cli = Cli::parse_from(args);
            assert_eq!(
                validate_cli(&cli).unwrap_err().to_string(),
                "--dump-first-nonblack-frame requires --boot-probe or --launch"
            );
        }

        // Missing value rejected by clap just like --dump-first-frame.
        assert!(
            Cli::try_parse_from([
                "nyxia-app",
                "--boot-probe",
                "title.szvd",
                "--dump-first-nonblack-frame",
            ])
            .is_err()
        );

        let root = std::path::MAIN_SEPARATOR.to_string();
        for bad in ["", root.as_str(), "out/dir/", "out\\dir\\", "/", "."] {
            let mut cli = Cli::parse_from(["nyxia-app", "--boot-probe", "title.szvd"]);
            cli.dump_first_nonblack_frame = Some(PathBuf::from(bad));
            assert_eq!(
                validate_cli(&cli).unwrap_err().to_string(),
                "--dump-first-nonblack-frame path must name a file",
                "for {bad:?}"
            );
        }

        let tmp_dir = std::env::temp_dir().join(format!(
            "nyxia-cli-dump-nonblack-dir-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let cli = Cli::parse_from([
            "nyxia-app",
            "--boot-probe",
            "title.szvd",
            "--dump-first-nonblack-frame",
            tmp_dir.to_str().unwrap(),
        ]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--dump-first-nonblack-frame path must name a file, not a directory"
        );
        let _ = std::fs::remove_dir_all(&tmp_dir);

        // Both flags allowed simultaneously across all stages.
        for stage in ["map", "init", "entry"] {
            let cli = Cli::parse_from([
                "nyxia-app",
                "--boot-probe",
                "title.szvd",
                "--stage",
                stage,
                "--dump-first-frame",
                "frame0.png",
                "--dump-first-nonblack-frame",
                "nonblack.png",
            ]);
            assert!(validate_cli(&cli).is_ok(), "stage={stage}");
            assert_eq!(cli.dump_first_frame, Some(PathBuf::from("frame0.png")));
            assert_eq!(
                cli.dump_first_nonblack_frame,
                Some(PathBuf::from("nonblack.png"))
            );
        }
    }

    #[test]
    fn cli_validates_dump_last_frame_flag() {
        for args in [
            vec!["nyxia-app", "--dump-last-frame", "last.png"],
            vec![
                "nyxia-app",
                "--dry-run-boot",
                "title.szvd",
                "--dump-last-frame",
                "last.png",
            ],
            vec!["nyxia-app", "--bench", "--dump-last-frame", "last.png"],
        ] {
            let cli = Cli::parse_from(args);
            assert_eq!(
                validate_cli(&cli).unwrap_err().to_string(),
                "--dump-last-frame requires --boot-probe or --launch"
            );
        }

        assert!(
            Cli::try_parse_from([
                "nyxia-app",
                "--boot-probe",
                "title.szvd",
                "--dump-last-frame"
            ])
            .is_err()
        );

        let root = std::path::MAIN_SEPARATOR.to_string();
        for bad in ["", root.as_str(), "out/dir/", "out\\dir\\", "/", "."] {
            let mut cli = Cli::parse_from(["nyxia-app", "--boot-probe", "title.szvd"]);
            cli.dump_last_frame = Some(PathBuf::from(bad));
            assert_eq!(
                validate_cli(&cli).unwrap_err().to_string(),
                "--dump-last-frame path must name a file",
                "for {bad:?}"
            );
        }

        let tmp_dir = std::env::temp_dir().join(format!(
            "nyxia-cli-dump-last-dir-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let cli = Cli::parse_from([
            "nyxia-app",
            "--boot-probe",
            "title.szvd",
            "--dump-last-frame",
            tmp_dir.to_str().unwrap(),
        ]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--dump-last-frame path must name a file, not a directory"
        );
        let _ = std::fs::remove_dir_all(&tmp_dir);

        for stage in ["map", "init", "entry"] {
            let cli = Cli::parse_from([
                "nyxia-app",
                "--boot-probe",
                "title.szvd",
                "--stage",
                stage,
                "--dump-last-frame",
                "last.png",
            ]);
            assert!(validate_cli(&cli).is_ok(), "stage={stage}");
            assert_eq!(cli.dump_last_frame, Some(PathBuf::from("last.png")));
        }
    }

    #[test]
    fn cli_validates_dump_frame_at_flag_and_parsing() {
        for args in [
            vec!["nyxia-app", "--dump-frame-at", "10=f10.png"],
            vec![
                "nyxia-app",
                "--dry-run-boot",
                "title.szvd",
                "--dump-frame-at",
                "10=f10.png",
            ],
            vec!["nyxia-app", "--bench", "--dump-frame-at", "10=f10.png"],
        ] {
            let cli = Cli::parse_from(args);
            assert_eq!(
                validate_cli(&cli).unwrap_err().to_string(),
                "--dump-frame-at requires --boot-probe or --launch"
            );
        }

        assert!(
            Cli::try_parse_from(["nyxia-app", "--boot-probe", "title.szvd", "--dump-frame-at"])
                .is_err()
        );

        for bad in ["10", "no_equals.png"] {
            let cli = Cli::parse_from([
                "nyxia-app",
                "--boot-probe",
                "title.szvd",
                "--dump-frame-at",
                bad,
            ]);
            assert_eq!(
                validate_cli(&cli).unwrap_err().to_string(),
                "--dump-frame-at must use FRAME=PATH format",
                "for {bad:?}"
            );
        }

        for bad in [
            "=f.png",
            "abc=f.png",
            "-1=f.png",
            "+1=f.png",
            "18446744073709551616=f.png",
            "10.5=f.png",
        ] {
            let cli = Cli::parse_from([
                "nyxia-app",
                "--boot-probe",
                "title.szvd",
                &format!("--dump-frame-at={bad}"),
            ]);
            assert_eq!(
                validate_cli(&cli).unwrap_err().to_string(),
                "--dump-frame-at frame index must be a valid u64",
                "for {bad:?}"
            );
        }

        let root = std::path::MAIN_SEPARATOR.to_string();
        for bad in [
            "5=",
            &format!("5={root}"),
            "5=out/dir/",
            "5=out\\dir\\",
            "5=/",
            "5=.",
        ] {
            let cli = Cli::parse_from([
                "nyxia-app",
                "--boot-probe",
                "title.szvd",
                "--dump-frame-at",
                bad,
            ]);
            assert_eq!(
                validate_cli(&cli).unwrap_err().to_string(),
                "--dump-frame-at path must name a file",
                "for {bad:?}"
            );
        }

        let tmp_dir =
            std::env::temp_dir().join(format!("nyxia-cli-dump-at-dir-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let cli = Cli::parse_from([
            "nyxia-app",
            "--boot-probe",
            "title.szvd",
            "--dump-frame-at",
            &format!("5={}", tmp_dir.to_str().unwrap()),
        ]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--dump-frame-at path must name a file, not a directory"
        );
        let _ = std::fs::remove_dir_all(&tmp_dir);

        // Duplicate frame index rejected.
        let cli = Cli::parse_from([
            "nyxia-app",
            "--boot-probe",
            "title.szvd",
            "--dump-frame-at",
            "10=a.png",
            "--dump-frame-at",
            "10=b.png",
        ]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--dump-frame-at contains duplicate frame index"
        );

        // Duplicate output paths across --dump-frame-at entries rejected.
        let cli = Cli::parse_from([
            "nyxia-app",
            "--boot-probe",
            "title.szvd",
            "--dump-frame-at",
            "10=out/same.png",
            "--dump-frame-at",
            "20=./out/same.png",
        ]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--dump-frame-at contains duplicate output path"
        );

        // Output path shared between --dump-frame-at and --dump-last-frame rejected.
        let cli = Cli::parse_from([
            "nyxia-app",
            "--boot-probe",
            "title.szvd",
            "--dump-last-frame",
            "out/shared.png",
            "--dump-frame-at",
            "20=./out/shared.png",
        ]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--dump-frame-at and --dump-last-frame must use distinct output paths"
        );

        // Valid repeatable args sort by target frame and preserve `=` inside file paths.
        let cli = Cli::parse_from([
            "nyxia-app",
            "--boot-probe",
            "title.szvd",
            "--stage",
            "entry",
            "--dump-first-frame",
            "f0.png",
            "--dump-first-nonblack-frame",
            "nb.png",
            "--dump-last-frame",
            "last.png",
            "--dump-frame-at",
            "500=out/a=b.png",
            "--dump-frame-at",
            "0=out/zero.png",
            "--dump-frame-at",
            "100=out/mid.png",
        ]);
        assert!(validate_cli(&cli).is_ok());
        let parsed = parse_dump_frame_at_args(&cli.dump_frame_at).unwrap();
        assert_eq!(
            parsed,
            vec![
                (0, PathBuf::from("out/zero.png")),
                (100, PathBuf::from("out/mid.png")),
                (500, PathBuf::from("out/a=b.png")),
            ]
        );
    }

    #[test]
    fn cli_validates_pipeline_cache_flag() {
        // Allowed in GUI mode (no headless mode selected) and with --boot-probe.
        let cli = Cli::parse_from(["nyxia-app", "--pipeline-cache", "vk_cache.bin"]);
        assert!(validate_cli(&cli).is_ok());
        assert_eq!(cli.pipeline_cache, Some(PathBuf::from("vk_cache.bin")));

        let cli = Cli::parse_from([
            "nyxia-app",
            "--boot-probe",
            "title.szvd",
            "--pipeline-cache",
            "vk_cache.bin",
        ]);
        assert!(validate_cli(&cli).is_ok());
        assert_eq!(cli.pipeline_cache, Some(PathBuf::from("vk_cache.bin")));

        // Rejected with incompatible modes.
        for args in [
            vec!["nyxia-app", "--smoke", "--pipeline-cache", "vk_cache.bin"],
            vec!["nyxia-app", "--bench", "--pipeline-cache", "vk_cache.bin"],
            vec![
                "nyxia-app",
                "--dry-run-boot",
                "title.szvd",
                "--pipeline-cache",
                "vk_cache.bin",
            ],
            vec![
                "nyxia-app",
                "--audit-imports",
                "title.szvd",
                "--pipeline-cache",
                "vk_cache.bin",
            ],
            vec![
                "nyxia-app",
                "--scan-dxil",
                "title.szvd",
                "--pipeline-cache",
                "vk_cache.bin",
            ],
        ] {
            let cli = Cli::parse_from(args);
            assert_eq!(
                validate_cli(&cli).unwrap_err().to_string(),
                "--pipeline-cache requires --boot-probe, --pipeline-mem-diag, --launch, or GUI mode"
            );
        }

        // Missing value rejected by clap.
        assert!(Cli::try_parse_from(["nyxia-app", "--pipeline-cache"]).is_err());

        // Empty/root/trailing-separator paths rejected.
        let root = std::path::MAIN_SEPARATOR.to_string();
        for bad in ["", root.as_str(), "out/dir/", "out\\dir\\", "/", "."] {
            let mut cli = Cli::parse_from(["nyxia-app", "--boot-probe", "title.szvd"]);
            cli.pipeline_cache = Some(PathBuf::from(bad));
            assert_eq!(
                validate_cli(&cli).unwrap_err().to_string(),
                "--pipeline-cache path must name a file",
                "for {bad:?}"
            );
        }

        // Existing directory path rejected.
        let tmp_dir = std::env::temp_dir().join(format!(
            "nyxia-cli-pipeline-cache-dir-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let cli = Cli::parse_from([
            "nyxia-app",
            "--boot-probe",
            "title.szvd",
            "--pipeline-cache",
            tmp_dir.to_str().unwrap(),
        ]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--pipeline-cache path must name a file, not a directory"
        );
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn shader_cache_flag_validates_modes_and_paths() {
        let cli_gui = Cli::parse_from(["nyxia-app", "--shader-cache", "shaders.spvcache"]);
        assert!(validate_cli(&cli_gui).is_ok());

        let cli_probe = Cli::parse_from([
            "nyxia-app",
            "--boot-probe",
            "title.szvd",
            "--shader-cache",
            "shaders.spvcache",
        ]);
        assert!(validate_cli(&cli_probe).is_ok());

        let cli_bad_mode =
            Cli::parse_from(["nyxia-app", "--smoke", "--shader-cache", "s.spvcache"]);
        assert_eq!(
            validate_cli(&cli_bad_mode).unwrap_err().to_string(),
            "--shader-cache requires --boot-probe, --launch, --rebuild-shader-cache, or GUI mode"
        );

        let mut cli_empty = Cli::parse_from(["nyxia-app", "--boot-probe", "title.szvd"]);
        cli_empty.shader_cache = Some(PathBuf::from(""));
        assert_eq!(
            validate_cli(&cli_empty).unwrap_err().to_string(),
            "--shader-cache path must name a file"
        );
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
        let raw_report = boot_cli::run_audit_imports(&raw_exe).unwrap();
        assert!(raw_report.contains("PE32+ Import Audit:"));
        assert!(raw_report.contains("0 DLL(s), 0 total import(s)"));

        let szvd_path = tmp.join("sample.szvd");
        SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();

        let szvd_report = boot_cli::run_audit_imports(&szvd_path).unwrap();
        assert!(szvd_report.contains("SZVD Import Audit:"));
        assert!(szvd_report.contains("1 executable(s), 0 bundled sibling DLL(s)"));
        assert!(szvd_report.contains("None (0 missing)"));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cli_validates_launch_flags_and_mutual_exclusion() {
        // Basic --launch valid for both file and directory paths.
        let cli = Cli::parse_from(["nyxia-app", "--launch", "title.szvd"]);
        assert!(validate_cli(&cli).is_ok());
        assert_eq!(cli.launch, Some(PathBuf::from("title.szvd")));

        // Empty --launch rejected.
        let mut cli_empty = Cli::parse_from(["nyxia-app", "--launch", "title.szvd"]);
        cli_empty.launch = Some(PathBuf::from(""));
        assert_eq!(
            validate_cli(&cli_empty).unwrap_err().to_string(),
            "--launch path must not be empty"
        );

        // --fullscreen requires --launch.
        for args in [
            vec!["nyxia-app", "--fullscreen"],
            vec!["nyxia-app", "--boot-probe", "title.szvd", "--fullscreen"],
            vec!["nyxia-app", "--smoke", "--fullscreen"],
        ] {
            let cli = Cli::parse_from(args);
            assert_eq!(
                validate_cli(&cli).unwrap_err().to_string(),
                "--fullscreen requires --launch"
            );
        }

        // Mutually exclusive with every other mode.
        for other in [
            vec!["--smoke"],
            vec!["--homebrew-demo"],
            vec!["--homebrew-3d-demo"],
            vec!["--bench"],
            vec!["--export-bench", "b.szvd"],
            vec!["--dump-ui-png", "ui_out"],
            vec!["--audit-imports", "t.szvd"],
            vec!["--dry-run-boot", "t.szvd"],
            vec!["--boot-probe", "t.szvd"],
            vec!["--scan-dxil", "t.szvd"],
        ] {
            let mut args = vec!["nyxia-app", "--launch", "title.szvd"];
            args.extend(other);
            let cli = Cli::parse_from(&args);
            assert!(
                validate_cli(&cli).is_err(),
                "expected mutual exclusion for {args:?}"
            );
        }

        // Boot-probe-only flags remain rejected with --launch.
        for bad in [
            vec!["--stage", "entry"],
            vec!["--verbose"],
            vec!["--quiet"],
            vec!["--dump-first-frame", "f0.png"],
        ] {
            let mut args = vec!["nyxia-app", "--launch", "title.szvd"];
            args.extend(bad);
            let cli = Cli::parse_from(&args);
            assert!(
                validate_cli(&cli).is_err(),
                "expected rejection for {args:?}"
            );
        }

        // --timeout-ms 0 rejected with --launch.
        let cli_zero =
            Cli::parse_from(["nyxia-app", "--launch", "title.szvd", "--timeout-ms", "0"]);
        assert_eq!(
            validate_cli(&cli_zero).unwrap_err().to_string(),
            "--timeout-ms must be greater than 0"
        );

        // Full valid --launch combination.
        let cli_full = Cli::parse_from([
            "nyxia-app",
            "--launch",
            "title.szvd",
            "--entry",
            "bin/game.exe",
            "--pipeline-cache",
            "vk.bin",
            "--shader-cache",
            "spv.cache",
            "--fullscreen",
            "--timeout-ms",
            "3000",
            "--trace-hle",
            "--trace-d3d12",
            "--probe-summary-json",
            "summary.json",
            "--dump-first-nonblack-frame",
            "nb.png",
            "--dump-last-frame",
            "last.png",
            "--dump-frame-at",
            "10=f10.png",
            "--device",
            "0",
            "--validation",
        ]);
        assert!(validate_cli(&cli_full).is_ok());
        assert!(cli_full.fullscreen);
        assert!(cli_full.validation);
        assert!(cli_full.trace_hle);
        assert!(cli_full.trace_d3d12);
        assert_eq!(cli_full.device, Some(0));
        assert_eq!(cli_full.timeout_ms, Some(3000));
        assert_eq!(cli_full.entry.as_deref(), Some("bin/game.exe"));
        assert_eq!(cli_full.pipeline_cache, Some(PathBuf::from("vk.bin")));
        assert_eq!(cli_full.shader_cache, Some(PathBuf::from("spv.cache")));
        assert_eq!(
            cli_full.probe_summary_json,
            Some(PathBuf::from("summary.json"))
        );
        assert_eq!(
            cli_full.dump_first_nonblack_frame,
            Some(PathBuf::from("nb.png"))
        );
        assert_eq!(cli_full.dump_last_frame, Some(PathBuf::from("last.png")));
        assert_eq!(
            parse_dump_frame_at_args(&cli_full.dump_frame_at).unwrap(),
            vec![(10, PathBuf::from("f10.png"))]
        );
    }

    #[test]
    fn cli_save_dir_gating_and_validation() {
        let gui_ok = Cli::parse_from(["nyxia-app", "--save-dir", "my-saves"]);
        assert!(validate_cli(&gui_ok).is_ok());
        assert_eq!(gui_ok.save_dir, Some(PathBuf::from("my-saves")));

        let probe_ok = Cli::parse_from([
            "nyxia-app",
            "--boot-probe",
            "title.szvd",
            "--save-dir",
            "probe-saves",
        ]);
        assert!(validate_cli(&probe_ok).is_ok());

        let launch_ok = Cli::parse_from([
            "nyxia-app",
            "--launch",
            "title.szvd",
            "--save-dir",
            "launch-saves",
        ]);
        assert!(validate_cli(&launch_ok).is_ok());

        let smoke_err = Cli::parse_from(["nyxia-app", "--smoke", "--save-dir", "bad"]);
        assert!(validate_cli(&smoke_err).is_err());

        let demo_err = Cli::parse_from(["nyxia-app", "--homebrew-demo", "--save-dir", "bad"]);
        assert!(validate_cli(&demo_err).is_err());

        assert!(Cli::try_parse_from(["nyxia-app", "--save-dir", ""]).is_err());
        let mut cli_empty = Cli::parse_from(["nyxia-app"]);
        cli_empty.save_dir = Some(PathBuf::from(""));
        assert!(validate_cli(&cli_empty).is_err());

        let tmp_file = std::env::temp_dir().join(format!(
            "nyxia-cli-save-dir-file-{}.tmp",
            std::process::id()
        ));
        std::fs::write(&tmp_file, b"not a dir").unwrap();
        let file_err = Cli::parse_from([
            "nyxia-app",
            "--save-dir",
            tmp_file.to_str().expect("utf8 temp path"),
        ]);
        let res = validate_cli(&file_err);
        let _ = std::fs::remove_file(&tmp_file);
        assert!(res.is_err());
    }

    #[test]
    fn write_report_and_flush_writes_then_flushes() {
        use std::cell::RefCell;
        use std::io::{self, Write};
        use std::rc::Rc;

        struct RecordingWriter {
            events: Rc<RefCell<Vec<String>>>,
            fail_flush: bool,
        }

        impl Write for RecordingWriter {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                self.events
                    .borrow_mut()
                    .push(format!("write:{}", String::from_utf8_lossy(buf)));
                Ok(buf.len())
            }

            fn flush(&mut self) -> io::Result<()> {
                self.events.borrow_mut().push("flush".to_string());
                if self.fail_flush {
                    Err(io::Error::other("flush failed"))
                } else {
                    Ok(())
                }
            }
        }

        let events = Rc::new(RefCell::new(Vec::new()));
        let mut writer = RecordingWriter {
            events: Rc::clone(&events),
            fail_flush: false,
        };
        write_report_and_flush(&mut writer, "Status: TIMEOUT after 300 ms\n").unwrap();
        assert_eq!(
            &*events.borrow(),
            &[
                "write:Status: TIMEOUT after 300 ms\n".to_string(),
                "flush".to_string()
            ]
        );

        let events = Rc::new(RefCell::new(Vec::new()));
        let mut writer = RecordingWriter {
            events: Rc::clone(&events),
            fail_flush: true,
        };
        let err = write_report_and_flush(&mut writer, "report").unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::Other);
        assert_eq!(
            &*events.borrow(),
            &["write:report".to_string(), "flush".to_string()]
        );
    }

    #[test]
    fn cli_validates_pipeline_mem_diag_flags_and_mutual_exclusion() {
        // Standalone mode-specific flags rejected without --pipeline-mem-diag.
        for args in [
            vec!["nyxia-app", "--max-pipelines", "10"],
            vec!["nyxia-app", "--batch-size", "4"],
            vec!["nyxia-app", "--destroy-pipelines-at-end"],
        ] {
            let cli = Cli::parse_from(args);
            assert!(validate_cli(&cli).is_err());
        }

        // Zero caps rejected.
        let cli = Cli::parse_from([
            "nyxia-app",
            "--pipeline-mem-diag",
            "cache.spvcache",
            "--max-pipelines",
            "0",
        ]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--max-pipelines must be greater than 0"
        );
        let cli = Cli::parse_from([
            "nyxia-app",
            "--pipeline-mem-diag",
            "cache.spvcache",
            "--batch-size",
            "0",
        ]);
        assert_eq!(
            validate_cli(&cli).unwrap_err().to_string(),
            "--batch-size must be greater than 0"
        );

        // Invalid --stage value rejected for each mode.
        let cli = Cli::parse_from([
            "nyxia-app",
            "--pipeline-mem-diag",
            "cache.spvcache",
            "--stage",
            "entry",
        ]);
        assert!(validate_cli(&cli).is_err());
        let cli = Cli::parse_from([
            "nyxia-app",
            "--boot-probe",
            "title.szvd",
            "--stage",
            "compute",
        ]);
        assert!(validate_cli(&cli).is_err());

        // Mutually exclusive with every other mode.
        for other in [
            vec!["--smoke"],
            vec!["--bench"],
            vec!["--scan-dxil", "in.szvd"],
            vec!["--boot-probe", "title.szvd"],
            vec!["--launch", "title.szvd"],
            vec!["--dump-ui-png", "out"],
        ] {
            let mut args = vec!["nyxia-app", "--pipeline-mem-diag", "cache.spvcache"];
            args.extend(other);
            let cli = Cli::parse_from(args);
            assert!(validate_cli(&cli).is_err());
        }

        // Full valid invocation succeeds.
        let cli = Cli::parse_from([
            "nyxia-app",
            "--pipeline-mem-diag",
            "cache.spvcache",
            "--pipeline-cache",
            "vk.bin",
            "--device",
            "0",
            "--validation",
            "--stage",
            "compute",
            "--max-pipelines",
            "50",
            "--batch-size",
            "8",
            "--destroy-pipelines-at-end",
            "--json-report",
            "report.json",
        ]);
        assert!(validate_cli(&cli).is_ok());
        assert_eq!(cli.stage.as_deref(), Some("compute"));
        assert_eq!(cli.max_pipelines, Some(50));
        assert_eq!(cli.batch_size, Some(8));
        assert!(cli.destroy_pipelines_at_end);
        assert!(cli.validation);
        assert_eq!(cli.device, Some(0));
    }

    #[test]
    fn cli_validates_debug_channel_flag_and_names() {
        // Off by default.
        let cli = Cli::parse_from(["nyxia-app", "--launch", "title.szvd"]);
        assert!(validate_cli(&cli).is_ok());
        assert_eq!(cli.debug_channel, None);

        // Bare --debug-channel uses default per-PID name on --launch and --boot-probe.
        let cli = Cli::parse_from(["nyxia-app", "--launch", "title.szvd", "--debug-channel"]);
        assert!(validate_cli(&cli).is_ok());
        assert_eq!(cli.debug_channel, Some(None));

        let cli = Cli::parse_from([
            "nyxia-app",
            "--boot-probe",
            "title.szvd",
            "--debug-channel=custom-chan_1.0",
        ]);
        assert!(validate_cli(&cli).is_ok());
        assert_eq!(cli.debug_channel, Some(Some("custom-chan_1.0".to_string())));

        // Rejected without --boot-probe or --launch (including GUI mode and --smoke).
        let cli = Cli::parse_from(["nyxia-app", "--debug-channel"]);
        assert!(validate_cli(&cli).is_err());

        let cli = Cli::parse_from(["nyxia-app", "--smoke", "--debug-channel"]);
        assert!(validate_cli(&cli).is_err());

        // Invalid channel names are rejected at CLI validation time.
        for bad in ["../escape", "bad/name", r"bad\name", "has space"] {
            let arg = format!("--debug-channel={bad}");
            let cli = Cli::parse_from(["nyxia-app", "--launch", "title.szvd", &arg]);
            assert!(
                validate_cli(&cli).is_err(),
                "expected validate_cli to reject {arg}"
            );
        }
    }
}

fn run_gui(
    pipeline_cache: Option<PathBuf>,
    shader_cache: Option<PathBuf>,
    save_dir: Option<PathBuf>,
    launch_request: Option<game_window::LaunchRequest>,
) -> Result<()> {
    updater::cleanup_previous_update_artifacts();
    let config_path = config::resolve_portable_config_path();
    let (initial_cfg, _) = config::load_config(&config_path);
    let initial_icon = artwork::build_nx_window_icon(&initial_cfg.theme.palette());

    let native_options = eframe::NativeOptions {
        viewport: ViewportBuilder::default()
            .with_decorations(false)
            .with_title("Nyxia")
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
        Box::new(move |cc| {
            Ok(Box::new(ui::NyxiaApp::new_live(
                cc,
                pipeline_cache,
                shader_cache,
                save_dir,
                launch_request,
            )))
        }),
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
