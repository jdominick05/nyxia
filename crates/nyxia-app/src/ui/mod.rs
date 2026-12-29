//! Interactive and headless-capable `egui` UI for Nyxia.
//!
//! [`NyxiaApp`] implements both [`eframe::App`] (for the live desktop window)
//! and [`NyxiaApp::render_ui`] (for deterministic headless PNG captures).

mod app;
mod chrome;
mod launch;
mod library;
mod modals;
mod packer;
mod settings;
mod sidebar;
mod updates;
mod url;
mod widgets;

#[cfg(test)]
mod tests;

#[cfg(test)]
pub use url::prepare_local_folder_for_open;
pub use url::{open_external_https_url, open_local_folder, validate_https_url};

use std::collections::{BTreeSet, HashMap};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use egui::{TextureHandle, ViewportId};
use nyxia_os::HostGamepadPoller;
use nyxia_vfs::{TitleVfs, VfsDirEntry};

use crate::bench::BenchSuiteReport;
use crate::config::{self, ConfigStorageStatus, NyxiaConfig};
use crate::game_window::{CliLaunchState, GameWindowState, LaunchRequest, LaunchTarget};
use crate::jobs::JobManager;
use crate::library::{LibraryEntry, LibraryKindFilter};
use crate::native_surface::{
    NativePresentStatus, NativePresentationSurface, PendingScreenshot, PendingSurfaceDestroy,
};
use crate::runtime::LaunchSession;
use crate::smoke::{SmokeReport, VulkanDeviceSummary};
use crate::theme::ThemeId;
use crate::updater::UpdateCheckOutcome;
use crate::upscale::FidelityFxProbeStatus;

/// Primary navigation tabs in the Nyxia desktop shell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tab {
    Library,
    Packer,
    Settings,
}

/// Sub-navigation category in the 2-pane Settings workspace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SettingsSection {
    #[default]
    Appearance,
    Library,
    Saves,
    Graphics,
    Upscaling,
    ShaderCache,
    WindowAudio,
    Controls,
    ProfileUpdates,
}

impl SettingsSection {
    /// All Settings categories in sidebar display order.
    pub const ALL: [Self; 9] = [
        Self::Appearance,
        Self::Library,
        Self::Saves,
        Self::Graphics,
        Self::Upscaling,
        Self::ShaderCache,
        Self::WindowAudio,
        Self::Controls,
        Self::ProfileUpdates,
    ];

    /// Compact single-line label for the Settings sub-rail.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Appearance => "Appearance",
            Self::Library => "Library & Paths",
            Self::Saves => "Game Saves",
            Self::Graphics => "Graphics & GPU",
            Self::Upscaling => "Upscaling",
            Self::ShaderCache => "Shader Cache",
            Self::WindowAudio => "Window & Audio",
            Self::Controls => "Controls",
            Self::ProfileUpdates => "Profile & Updates",
        }
    }

    /// Page title displayed at the top of the right Settings detail pane.
    #[must_use]
    pub const fn title(self) -> &'static str {
        self.label()
    }

    /// One-line subtitle displayed beneath the page title.
    #[must_use]
    pub const fn subtitle(self) -> &'static str {
        match self {
            Self::Appearance => {
                "Select workspace color theme, configure cover artwork lookup, and inspect portable config storage."
            }
            Self::Library => {
                "Manage scanned library folders, standalone .szvd archives, and portable configuration."
            }
            Self::Saves => {
                "Configure persistent XGameSave storage, active save slots, and loose backup management."
            }
            Self::Graphics => {
                "Select the Gantry Vulkan 1.3 GPU adapter and run validation self-tests."
            }
            Self::Upscaling => {
                "Configure frame pacing and demo/benchmark upscaling (title sessions do not use the upscaler yet; fallback uses Nyxia's own filter)."
            }
            Self::ShaderCache => {
                "Manage persistent SPIR-V shader and Vulkan pipeline caches stored on disk."
            }
            Self::WindowAudio => {
                "Configure game viewport behavior, Performance HUD, audio output, and mouse capture."
            }
            Self::Controls => {
                "Select keyboard controller presets and customize per-button bindings."
            }
            Self::ProfileUpdates => {
                "Configure your offline user profile, Discord status, and portable Nyxia updates."
            }
        }
    }
}

/// Active operation mode inside the `.szvd` packer tab.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackerMode {
    Pack,
    Delta,
    Verify,
}

impl PackerMode {
    #[must_use]
    const fn label(self) -> &'static str {
        match self {
            Self::Pack => "Pack folder -> .szvd",
            Self::Delta => "Create delta overlay",
            Self::Verify => "Verify .szvd",
        }
    }
}

/// State for a dedicated popped-out native OS window hosting one launched title session.
pub struct TitleWindowSession {
    pub session_id: u64,
    pub viewport_id: ViewportId,
    pub launch_target: LaunchTarget,
    pub session: LaunchSession,
    pub game_window: GameWindowState,
    pub launch_cli: Option<CliLaunchState>,
    pub readback_guard: Option<nyxia_d3d12::dxgi::FrameSinkReadbackGuard>,
    pub native_surface: Option<NativePresentationSurface>,
    pub native_present_status: NativePresentStatus,
    pub(crate) unified_overlay: crate::unified_overlay::UnifiedOverlayHost,
    pub(crate) startup_pipeline_tracker: crate::game_window::StartupPipelineTracker,
    pub pending_screenshot: Option<PendingScreenshot>,
    pub last_surface_extent: Option<(u32, u32)>,
    pub last_surface_visible: Option<bool>,
    pub texture: Option<TextureHandle>,
    pub last_frame_index: Option<u64>,
    pub last_frame_count: Option<u64>,
    pub fps_ema: f32,
    pub last_frame_instant: Option<Instant>,
    pub show_runtime_logs: bool,
    pub bench_report: Option<BenchSuiteReport>,
    pub bench_report_status: Option<Result<String, String>>,
    pub bench_report_running: bool,
    pub bench_report_rx: Option<std::sync::mpsc::Receiver<Result<BenchSuiteReport, String>>>,
    pub open_issue_status: Option<Result<String, String>>,
    pub prev_gamepad_buttons: u32,
}

impl TitleWindowSession {
    fn new(
        session_id: u64,
        launch_target: LaunchTarget,
        session: LaunchSession,
        native_surface: Option<NativePresentationSurface>,
        cfg: &config::GameWindowConfig,
    ) -> Self {
        session.set_audio_volume(cfg.audio_volume);
        session.set_audio_muted(cfg.audio_muted);
        let capture_first_nonblack = session.captures_first_nonblack();
        let readback_guard = if native_surface.is_some() && !capture_first_nonblack {
            None
        } else {
            Some(session.frame_sink.acquire_continuous_readback())
        };
        let initial_status =
            session
                .native_present_fallback()
                .unwrap_or(if capture_first_nonblack {
                    NativePresentStatus::ReadbackStartup
                } else {
                    NativePresentStatus::NativeStartup
                });
        // Baseline the process-global prepared-PSO counter at session construction, not at the
        // first frame poll, so early PSOs are attributed to this session.
        let pso_baseline = session.pso_created_count();
        Self {
            session_id,
            viewport_id: ViewportId::from_hash_of(("nyxia_title_viewport", session_id)),
            launch_target,
            session,
            game_window: GameWindowState::from_config(cfg),
            launch_cli: None,
            readback_guard,
            native_surface,
            native_present_status: initial_status,
            unified_overlay: crate::unified_overlay::UnifiedOverlayHost::new(),
            startup_pipeline_tracker: crate::game_window::StartupPipelineTracker::with_pso_baseline(
                pso_baseline,
            ),
            pending_screenshot: None,
            last_surface_extent: None,
            last_surface_visible: None,
            texture: None,
            last_frame_index: None,
            last_frame_count: None,
            fps_ema: 0.0,
            last_frame_instant: None,
            show_runtime_logs: false,
            bench_report: None,
            bench_report_status: None,
            bench_report_running: false,
            bench_report_rx: None,
            open_issue_status: None,
            prev_gamepad_buttons: 0,
        }
    }
}

/// Snapshot of resolved save storage state displayed in the Settings `Game Saves` card.
#[derive(Debug, Clone)]
pub(super) struct GameSaveOverviewSnapshot {
    pub(super) location: crate::save_slots::EffectiveSaveLocation,
    pub(super) display_root: String,
    pub(super) total_used_bytes: u64,
    pub(super) total_containers: usize,
    pub(super) total_blobs: usize,
}

/// Confirmation state for destructive or overwriting Save Manager actions.
#[derive(Debug, Clone)]
pub(super) enum SaveManagerConfirmAction {
    DeleteContainer {
        slot_id: String,
        scid: String,
        xuid: u64,
        container_name: String,
        display_name: String,
    },
    ClearSlot {
        slot_id: String,
        slot_label: String,
    },
    ImportOccupiedSlot {
        slot_id: String,
        slot_label: String,
        source_dir: PathBuf,
    },
}

/// Modal state for the Save Manager (`nyxia_hle` browse + loose export/import/delete).
#[derive(Debug, Clone, Default)]
pub(super) struct SaveManagerModalState {
    pub(super) open: bool,
    pub(super) selected_slot_id: String,
    pub(super) inventory: Option<Result<nyxia_hle::GameSaveInventory, String>>,
    pub(super) expanded_containers: BTreeSet<(String, u64, String)>,
    pub(super) pending_action: Option<SaveManagerConfirmAction>,
    pub(super) feedback: Option<Result<String, String>>,
}

/// Tracks a closing session whose async `nyxia-guest-reaper` has not yet joined.
#[derive(Debug, Clone)]
pub(super) struct PendingSessionTeardown {
    pub(super) locked_save_slot_id: Option<String>,
    pub(super) teardown_done: Arc<std::sync::atomic::AtomicBool>,
}

/// Launch target queued for restart once its prior session finishes async teardown.
#[derive(Debug, Clone)]
pub(super) struct PendingRestartTarget {
    pub(super) target: LaunchTarget,
    pub(super) wait_for: Arc<std::sync::atomic::AtomicBool>,
}

/// Main Nyxia application state shared between live `eframe` and headless PNG dumps.
pub struct NyxiaApp {
    pub active_tab: Tab,
    /// Active category selected inside the 2-pane Settings tab.
    pub settings_section: SettingsSection,
    pub config: NyxiaConfig,
    pub config_status: ConfigStorageStatus,
    pub config_feedback: Option<Result<String, String>>,

    // Library state
    pub library_entries: Vec<LibraryEntry>,
    pub scan_warnings: Vec<String>,
    pub search_query: String,
    pub kind_filter: LibraryKindFilter,
    pub new_dir_input: String,
    pub inspect_entry: Option<LibraryEntry>,
    pub inspect_vfs: Option<Arc<dyn TitleVfs>>,
    pub inspect_vfs_path: String,
    pub inspect_vfs_entries: Vec<VfsDirEntry>,
    pub inspect_vfs_err: Option<String>,
    pub title_windows: Vec<TitleWindowSession>,
    pending_surface_destroys: Vec<PendingSurfaceDestroy>,
    pending_session_teardowns: Vec<PendingSessionTeardown>,
    pending_restarts: Vec<PendingRestartTarget>,
    next_session_id: u64,
    pub ffx_probe: FidelityFxProbeStatus,

    // Cover artwork state
    pub art_cache_dir: PathBuf,
    pub art_textures: HashMap<PathBuf, TextureHandle>,
    pub art_feedback: Option<String>,
    pub show_sgdb_key: bool,

    // Packer / Converter state
    pub packer_mode: PackerMode,
    pub pack_input_dir: String,
    pub pack_output_szvd: String,
    pub delta_base_szvd: String,
    pub delta_updated_dir: String,
    pub delta_output_szvd: String,
    pub verify_target_szvd: String,
    pub verify_base_szvd: String,
    pub packer_chunk_kib: u32,
    pub packer_zstd_level: i32,
    pub packer_threads: usize,
    pub packer_align_4k: bool,
    pub packer_validation_err: Option<String>,

    // Background workers & GPU diagnostics
    pub jobs: JobManager,
    pub devices: Vec<VulkanDeviceSummary>,
    pub devices_probing: bool,
    pub library_scanning: bool,
    pub smoke_running: bool,
    pub smoke_status: Option<Result<SmokeReport, String>>,
    pub bundled_bench_path: Option<PathBuf>,
    pub update_checking: bool,
    pub update_status: Option<Result<UpdateCheckOutcome, String>>,
    pub update_action_err: Option<String>,

    // Deterministic capture mode disables background probing/timers for golden PNGs.
    deterministic: bool,
    applied_theme: Option<ThemeId>,
    pipeline_cache_path: Option<PathBuf>,
    shader_cache_path: Option<PathBuf>,
    save_dir_path: Option<PathBuf>,
    pending_launch: Option<LaunchRequest>,
    shader_cache_snapshot: crate::pipeline_cache::DiskCacheSnapshot,
    shader_cache_feedback: Option<String>,
    save_overview: GameSaveOverviewSnapshot,
    save_custom_root_input: String,
    save_new_slot_label: String,
    save_rename_slot_id: Option<String>,
    save_rename_label_input: String,
    save_pending_delete_slot_id: Option<String>,
    save_settings_feedback: Option<Result<String, String>>,
    save_manager: SaveManagerModalState,
    capturing_control: Option<crate::input_mapping::ControlSlot>,
    controls_feedback: Option<Result<String, String>>,
    gamepad_poller: HostGamepadPoller,
    window_chrome: chrome::WindowChromeState,
    discord_presence: Option<crate::discord_presence::DiscordPresenceHandle>,
    launcher_started_at_unix: u64,
}
