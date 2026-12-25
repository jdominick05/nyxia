//! Chrome-free pop-out game window, hotkeys, aspect-ratio letterboxing, screenshot capture,
//! mouse capture management, and window-geometry persistence.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use egui::{
    Color32, ColorImage, CursorGrab, Image, Key, Margin, Pos2, Rect, RichText, ScrollArea, Vec2,
    ViewportBuilder, ViewportCommand, WindowLevel,
};
use nyxia_d3d12::dxgi::PresentedFrame;
use nyxia_d3d12::trace::{GpuExecutionMilestonesSnapshot, snapshot_gpu_execution_milestones};
use nyxia_d3d12::{FssmEmitCounters, fssm_emit_counters};
use nyxia_os::{GamepadState, MAX_GAMEPAD_SLOTS, merge_gamepad_with_keyboard};

use crate::artwork;
use crate::bench::BenchPage;
use crate::boot_cli::{
    BootStage, FirstNonBlackFrameDumpOutcome, FirstNonBlackFrameDumper, LateFrameDumpOutcome,
    LateFrameDumper, fssm_summary_delta, host_resources_summary_from_stats,
    milestones_summary_from_snapshot, upload_flush_summary_from_snapshot,
};
use crate::boot_summary::{
    BOOT_SUMMARY_SCHEMA_VERSION, BootD3d12Summary, BootGpuMilestonesSummary, BootHleSummary,
    BootProbeStatus, BootProbeSummary, DStorageSummary, ExecuteIndirectSummary,
    FssmShaderCompilationSummary, GpuRuntimeKind, HostResourcesSummary,
    ResourceMemoryProfileSummary, UploadFlushSummary, Wave67StderrTelemetry, XboxExtSlotSummary,
    dstorage_telemetry_delta, emit_wave67_telemetry_stderr, write_bytes_atomic, write_summary_json,
    xbox_ext_slot_stats_delta, xbox_ext_slot_summaries_from_stats,
};
use crate::config::{GameWindowConfig, MouseReleaseShortcut};
use crate::headless_png::encode_rgba_png;
use crate::input_mapping::{BindableKey, InputMapping};
use crate::library::LibraryEntry;
use crate::native_surface::{
    PendingScreenshot, PendingSurfaceDestroy, ReadbackGateInputs, compute_surface_sync_plan,
    evaluate_native_present_gate,
};
use crate::overlay::{
    self, OverlayParams, OverlayState, StartupPipelineProgress, ToastNotification,
    render_compilation_pill, render_in_game_overlay, render_startup_pipeline_screen, render_toast,
};
use crate::perf_hud::{
    FrameTimeHistory, PerfHudSnapshot, VramSampleCache, fssm_counters_delta, query_memory_snapshot,
    render_perf_hud,
};
use crate::runtime::{LaunchSession, LaunchSessionTelemetry, RuntimeState};
use crate::theme::{self, ThemePalette};
use crate::ui::{TitleWindowSession, open_external_https_url};
use crate::upscale::{FrameCapMode, UpscalerBackend, UpscalerQuality};
use crate::version;

/// CLI parameters for `--launch <PATH>` forwarded into the live GUI on startup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchRequest {
    pub path: PathBuf,
    pub entry: Option<String>,
    pub device: Option<usize>,
    pub validation: bool,
    pub fullscreen: bool,
    pub timeout_ms: Option<u64>,
    pub trace_hle: bool,
    pub probe_summary_json: Option<PathBuf>,
    pub dump_first_nonblack_frame: Option<PathBuf>,
    pub dump_last_frame: Option<PathBuf>,
    pub dump_frame_at: Vec<(u64, PathBuf)>,
}

/// Per-window capture, timeout, and summary state attached only to `--launch` sessions.
pub struct CliLaunchState {
    pub timeout_ms: Option<u64>,
    pub trace_hle: bool,
    pub probe_summary_json: Option<PathBuf>,
    nonblack_dumper: Option<FirstNonBlackFrameDumper>,
    nonblack_spawn_error: Option<String>,
    late_dumper: Option<LateFrameDumper>,
    late_spawn_error: Option<String>,
    baseline_milestones: GpuExecutionMilestonesSnapshot,
    baseline_fssm: FssmEmitCounters,
    baseline_upload_flush: nyxia_d3d12::trace::UploadFlushSnapshot,
    baseline_resource_memory_profile: nyxia_d3d12::trace::ResourceMemoryProfileSnapshot,
    baseline_execute_indirect: nyxia_d3d12::trace::ExecuteIndirectTelemetrySnapshot,
    baseline_xbox_ext_slots: Vec<nyxia_d3d12::cmdlist::XboxExtSlotStat>,
    baseline_dstorage: nyxia_hle::dstorage::DStorageTelemetrySnapshot,
    finalized: bool,
}

impl CliLaunchState {
    /// Construct launch capture state, spawning frame-dump watchers only when requested so
    /// native zero-readback presentation remains undisturbed by default.
    #[must_use]
    pub fn from_request(req: &LaunchRequest, frame_sink: Arc<nyxia_d3d12::FrameSink>) -> Self {
        let mut nonblack_dumper = None;
        let mut nonblack_spawn_error = None;
        if let Some(path) = &req.dump_first_nonblack_frame {
            match FirstNonBlackFrameDumper::spawn(Arc::clone(&frame_sink), path.clone()) {
                Ok(dumper) => nonblack_dumper = Some(dumper),
                Err(_) => {
                    nonblack_spawn_error =
                        Some("--dump-first-nonblack-frame watcher spawn failed".to_string());
                }
            }
        }

        let mut late_dumper = None;
        let mut late_spawn_error = None;
        if req.dump_last_frame.is_some() || !req.dump_frame_at.is_empty() {
            match LateFrameDumper::spawn(
                Arc::clone(&frame_sink),
                req.dump_last_frame.clone(),
                req.dump_frame_at.clone(),
            ) {
                Ok(dumper) => late_dumper = Some(dumper),
                Err(_) => {
                    late_spawn_error = Some("late-frame dump watcher spawn failed".to_string());
                }
            }
        }

        Self {
            timeout_ms: req.timeout_ms,
            trace_hle: req.trace_hle,
            probe_summary_json: req.probe_summary_json.clone(),
            nonblack_dumper,
            nonblack_spawn_error,
            late_dumper,
            late_spawn_error,
            baseline_milestones: snapshot_gpu_execution_milestones(),
            baseline_fssm: fssm_emit_counters(),
            baseline_upload_flush: nyxia_d3d12::trace::snapshot_upload_flush_stats(),
            baseline_resource_memory_profile: nyxia_d3d12::trace::resource_memory_profile_snapshot(
            ),
            baseline_execute_indirect: nyxia_d3d12::trace::snapshot_execute_indirect_telemetry(),
            baseline_xbox_ext_slots: nyxia_d3d12::cmdlist::snapshot_xbox_cmdlist_ext_slot_stats(),
            baseline_dstorage: nyxia_hle::dstorage::dstorage_telemetry_snapshot(),
            finalized: false,
        }
    }
}

/// Build a privacy-safe [`BootProbeSummary`] from a completed `--launch` GUI session.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_launch_probe_summary(
    timed_out: bool,
    timeout_ms: Option<u64>,
    elapsed_ms: u64,
    runtime_state: &RuntimeState,
    telemetry: &LaunchSessionTelemetry,
    trace_hle: bool,
    recent_calls_retained: usize,
    frames_presented: u64,
    nonblack_outcome: &FirstNonBlackFrameDumpOutcome,
    late_outcome: &LateFrameDumpOutcome,
    gpu_milestones: BootGpuMilestonesSummary,
    host_resources: Option<HostResourcesSummary>,
    fssm_shader_compilation: FssmShaderCompilationSummary,
    upload_flush: UploadFlushSummary,
    resource_memory_profile: ResourceMemoryProfileSummary,
    execute_indirect: ExecuteIndirectSummary,
    xbox_cmdlist_ext_slots: Vec<XboxExtSlotSummary>,
    dstorage: DStorageSummary,
) -> BootProbeSummary {
    let status = if timed_out {
        BootProbeStatus::Timeout
    } else if telemetry.faulted {
        BootProbeStatus::Faulted
    } else if matches!(
        runtime_state,
        RuntimeState::Failed(_) | RuntimeState::Diagnostics(_)
    ) {
        BootProbeStatus::Error
    } else {
        BootProbeStatus::Exited
    };
    let gpu_runtime = if telemetry.gpu_initialized {
        GpuRuntimeKind::Vulkan13
    } else {
        GpuRuntimeKind::Unknown
    };
    BootProbeSummary {
        schema_version: BOOT_SUMMARY_SCHEMA_VERSION,
        stage: BootStage::Entry,
        status,
        exit_code: telemetry.exit_code,
        timeout_ms: timeout_ms.unwrap_or(0),
        elapsed_ms,
        entry: telemetry.resolved_entry.clone(),
        gpu_runtime,
        faults: telemetry.faults,
        hle: BootHleSummary {
            trace_requested: trace_hle,
            recent_calls_retained,
        },
        d3d12: BootD3d12Summary {
            trace_enabled: std::env::var_os(crate::boot_summary::D3D12_TRACE_ENV).is_some(),
        },
        frames_presented: frames_presented
            .max(nonblack_outcome.frames_presented)
            .max(late_outcome.frames_presented),
        first_frame_dumped: false,
        first_frame_dimensions: None,
        first_nonblack_frame_dumped: nonblack_outcome.first_nonblack_frame_dumped,
        first_nonblack_frame_dimensions: nonblack_outcome.first_nonblack_frame_dimensions,
        first_nonblack_frame_index: nonblack_outcome.first_nonblack_frame_index,
        last_frame_dumped: late_outcome.last_frame_dumped,
        last_frame_dimensions: late_outcome.last_frame_dimensions,
        last_frame_index: late_outcome.last_frame_index,
        frame_at_dumps: late_outcome.summary_entries(),
        gpu_milestones,
        host_resources,
        fssm_shader_compilation,
        upload_flush,
        resource_memory_profile,
        execute_indirect,
        xbox_cmdlist_ext_slots,
        dstorage,
        pipeline_cache: telemetry.pipeline_cache_summary.clone(),
        shader_cache: telemetry.shader_cache_summary.clone(),
        vk_pipeline_feedback: telemetry.vk_pipeline_feedback,
    }
}

/// Bounded wait for in-flight cache saves during `--launch` close/timeout teardown.
///
/// `CacheSaverSlots::flush_and_wait` returns immediately via condvar once any active teardown
/// owner and in-flight flushes complete, so small or fast saves exit without waiting for this full
/// budget. The larger bound allows multi-GiB `VkPipelineCache` writes (including pre-flush GPU
/// handle reclamation and atomic `sync_all()` persistence) to finish cleanly instead of abandoning
/// them mid-write on CLI exit (at the explicit tradeoff that a stuck flush delays exit by up to
/// 120 seconds).
pub(crate) const CLI_LAUNCH_CACHE_FLUSH_TIMEOUT: Duration = Duration::from_secs(120);

/// Idempotently stop a `--launch` session, flush caches and readbacks, finalize requested PNG
/// dumps, and write `--probe-summary-json` when configured.
///
/// Safe to invoke from window close, `Shift+Tab -> Return to library`, `--timeout-ms` expiry,
/// or `NyxiaApp::drop`; subsequent calls on an already-finalized session are no-ops.
pub(crate) fn finalize_cli_launch_on_close(win: &mut TitleWindowSession, timed_out: bool) {
    let Some(cli_state) = win.launch_cli.as_mut() else {
        win.session.stop();
        return;
    };
    if cli_state.finalized {
        return;
    }
    cli_state.finalized = true;

    let runtime_state = win
        .session
        .state
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone();
    let host_resources = win
        .session
        .resource_stats()
        .map(host_resources_summary_from_stats);

    // Stop new presents and drain completed async readbacks before revoking the host GPU.
    win.session.frame_sink.request_stop();
    win.session.frame_sink.flush_pending_readbacks();
    win.session.stop();
    let _ = win.session.wait_for_teardown(Duration::from_secs(5));
    let _ = win.session.flush_caches(CLI_LAUNCH_CACHE_FLUSH_TIMEOUT);

    let nonblack_outcome = if let Some(mut dumper) = cli_state.nonblack_dumper.take() {
        let mut res = dumper.finish();
        if res.error.is_none() {
            res.error = cli_state.nonblack_spawn_error.clone();
        }
        res
    } else {
        FirstNonBlackFrameDumpOutcome {
            frames_presented: win.session.frame_sink.frame_count(),
            error: cli_state.nonblack_spawn_error.clone(),
            ..FirstNonBlackFrameDumpOutcome::default()
        }
    };
    if let Some(err) = &nonblack_outcome.error {
        eprintln!("[nyxia-launch] warning: {err}");
    }

    let late_outcome = if let Some(mut dumper) = cli_state.late_dumper.take() {
        dumper.finish()
    } else {
        LateFrameDumpOutcome {
            frames_presented: win.session.frame_sink.frame_count(),
            last_frame_error: cli_state.late_spawn_error.clone(),
            ..LateFrameDumpOutcome::default()
        }
    };
    if let Some(err) = &late_outcome.last_frame_error {
        eprintln!("[nyxia-launch] warning: {err}");
    }
    for entry in &late_outcome.frame_at {
        if let Some(err) = &entry.error {
            eprintln!(
                "[nyxia-launch] warning: --dump-frame-at target={} failed: {err}",
                entry.target_frame
            );
        }
    }

    let d3d12_trace_enabled = nyxia_d3d12::trace::d3d12_trace_enabled();
    let hle_trace_enabled = cli_state.trace_hle || nyxia_hle::hle_trace_stderr_enabled();
    if cli_state.probe_summary_json.is_some() || d3d12_trace_enabled || hle_trace_enabled {
        let delta_upload_flush = nyxia_d3d12::trace::snapshot_upload_flush_stats()
            .saturating_sub(cli_state.baseline_upload_flush);
        let delta_resource_memory_profile = nyxia_d3d12::trace::resource_memory_profile_snapshot()
            .saturating_sub(cli_state.baseline_resource_memory_profile);
        let delta_execute_indirect = nyxia_d3d12::trace::snapshot_execute_indirect_telemetry()
            .saturating_sub(cli_state.baseline_execute_indirect);
        let after_xbox_ext_slots = nyxia_d3d12::cmdlist::snapshot_xbox_cmdlist_ext_slot_stats();
        let delta_xbox_ext_slots =
            xbox_ext_slot_stats_delta(&after_xbox_ext_slots, &cli_state.baseline_xbox_ext_slots);
        let after_dstorage = nyxia_hle::dstorage::dstorage_telemetry_snapshot();
        let delta_dstorage =
            dstorage_telemetry_delta(&after_dstorage, &cli_state.baseline_dstorage);

        if let Some(summary_path) = cli_state.probe_summary_json.as_deref() {
            let elapsed_ms = u64::try_from(win.session.session_started_at().elapsed().as_millis())
                .unwrap_or(u64::MAX);
            let telemetry = win.session.telemetry_snapshot();
            let milestones = milestones_summary_from_snapshot(
                snapshot_gpu_execution_milestones().saturating_sub(cli_state.baseline_milestones),
            );
            let fssm = fssm_summary_delta(fssm_emit_counters(), cli_state.baseline_fssm);
            let upload_flush = upload_flush_summary_from_snapshot(delta_upload_flush);
            let resource_memory_profile =
                ResourceMemoryProfileSummary::from_snapshot(delta_resource_memory_profile);
            let execute_indirect = ExecuteIndirectSummary::from_snapshot(delta_execute_indirect);
            let xbox_cmdlist_ext_slots = xbox_ext_slot_summaries_from_stats(&delta_xbox_ext_slots);
            let dstorage = DStorageSummary::from_snapshot(&delta_dstorage);
            let recent_calls_retained = nyxia_hle::recent_hle_calls(usize::MAX).len();
            let summary = build_launch_probe_summary(
                timed_out,
                cli_state.timeout_ms,
                elapsed_ms,
                &runtime_state,
                &telemetry,
                cli_state.trace_hle,
                recent_calls_retained,
                win.session.frame_sink.frame_count(),
                &nonblack_outcome,
                &late_outcome,
                milestones,
                host_resources,
                fssm,
                upload_flush,
                resource_memory_profile,
                execute_indirect,
                xbox_cmdlist_ext_slots,
                dstorage,
            );
            if write_summary_json(summary_path, &summary).is_err() {
                eprintln!("[nyxia-launch] warning: failed to write --probe-summary-json");
            }
        }

        let stderr_telemetry = Wave67StderrTelemetry {
            upload_flush: delta_upload_flush,
            resource_memory_profile: delta_resource_memory_profile,
            execute_indirect: delta_execute_indirect,
            xbox_ext_slots: delta_xbox_ext_slots,
            dstorage: delta_dstorage,
        };
        emit_wave67_telemetry_stderr(&stderr_telemetry, d3d12_trace_enabled, hle_trace_enabled);
    }
}

/// Target descriptor retained on [`TitleWindowSession`] so `Restart title` can relaunch cleanly.
#[derive(Debug, Clone)]
pub enum LaunchTarget {
    HomebrewDemo,
    Homebrew3dDemo,
    Bench,
    Title(LibraryEntry),
}

/// Per-window UI state for the chrome-free game viewport.
pub struct GameWindowState {
    pub overlay: OverlayState,
    pub frame_history: FrameTimeHistory,
    pub vram_cache: VramSampleCache,
    pub baseline_milestones: GpuExecutionMilestonesSnapshot,
    pub baseline_fssm: FssmEmitCounters,
    pub initial_pos: Option<Pos2>,
    pub initial_size: Vec2,
    pub fullscreen: bool,
    pub always_on_top: bool,
    pub mouse_captured: bool,
    pub applied_fullscreen: Option<bool>,
    pub applied_always_on_top: Option<bool>,
    pub applied_mouse_capture: Option<bool>,
    pub toast: Option<ToastNotification>,
    pub last_window_rect: Option<[f32; 4]>,
    pub screenshot_seq: u32,
    pub suppressed_hotkey_keys: SuppressedHotkeyKeys,
}

impl GameWindowState {
    /// Initialize per-window state from persisted [`GameWindowConfig`].
    #[must_use]
    pub fn from_config(cfg: &GameWindowConfig) -> Self {
        let initial_pos = cfg.pos_x.zip(cfg.pos_y).map(|(x, y)| Pos2::new(x, y));
        let initial_size = Vec2::new(cfg.width.max(560.0), cfg.height.max(360.0));
        Self {
            overlay: OverlayState::default(),
            frame_history: FrameTimeHistory::default(),
            vram_cache: VramSampleCache::default(),
            baseline_milestones: snapshot_gpu_execution_milestones(),
            baseline_fssm: fssm_emit_counters(),
            initial_pos,
            initial_size,
            fullscreen: cfg.borderless_fullscreen,
            always_on_top: cfg.always_on_top,
            mouse_captured: false,
            applied_fullscreen: None,
            applied_always_on_top: None,
            applied_mouse_capture: None,
            toast: None,
            last_window_rect: cfg
                .pos_x
                .zip(cfg.pos_y)
                .map(|(x, y)| [x, y, cfg.width, cfg.height]),
            screenshot_seq: 0,
            suppressed_hotkey_keys: SuppressedHotkeyKeys::default(),
        }
    }
}

/// Compute the destination rectangle for rendering a guest frame inside `avail`.
///
/// When `preserve_aspect` is `true`, scales uniformly to fit inside `avail` and centers
/// symmetrically so surrounding space renders as pure-black letterboxing. When `false`,
/// stretches to fill `avail`.
#[must_use]
pub fn compute_aspect_letterbox_rect(avail: Rect, frame_size: Vec2, preserve_aspect: bool) -> Rect {
    if !avail.is_finite() || avail.width() <= 0.0 || avail.height() <= 0.0 {
        return avail;
    }
    if !preserve_aspect || !frame_size.is_finite() || frame_size.x <= 0.0 || frame_size.y <= 0.0 {
        return avail;
    }
    let scale = (avail.width() / frame_size.x).min(avail.height() / frame_size.y);
    let draw_size = frame_size * scale;
    Rect::from_center_size(avail.center(), draw_size)
}

const BTN_DPAD_UP: u32 = 0x0001;
const BTN_DPAD_DOWN: u32 = 0x0002;
const BTN_DPAD_LEFT: u32 = 0x0004;
const BTN_DPAD_RIGHT: u32 = 0x0008;
const BTN_START: u32 = 0x0010;
const BTN_BACK: u32 = 0x0020;
const BTN_LEFT_THUMB: u32 = 0x0040;
const BTN_RIGHT_THUMB: u32 = 0x0080;
const BTN_LEFT_SHOULDER: u32 = 0x0100;
const BTN_RIGHT_SHOULDER: u32 = 0x0200;
const BTN_A: u32 = 0x1000;
const BTN_B: u32 = 0x2000;
const BTN_X: u32 = 0x4000;
const BTN_Y: u32 = 0x8000;

fn digital_axis(neg: bool, pos: bool) -> i16 {
    match (neg, pos) {
        (true, false) => -32_767,
        (false, true) => 32_767,
        _ => 0,
    }
}

/// Keys consumed by window hotkeys that remain suppressed from guest gamepad forwarding
/// until released.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SuppressedHotkeyKeys {
    pub escape: bool,
    pub tab: bool,
    pub enter: bool,
}

impl SuppressedHotkeyKeys {
    /// Clear each latch once its corresponding key is no longer held.
    pub fn release_inactive(&mut self, input: &egui::InputState) {
        if self.escape && !input.key_down(Key::Escape) {
            self.escape = false;
        }
        if self.tab && !input.key_down(Key::Tab) {
            self.tab = false;
        }
        if self.enter && !input.key_down(Key::Enter) {
            self.enter = false;
        }
    }

    /// Latch hotkey-owned keys across overlay transitions or `Alt+Enter`.
    pub fn latch_from_transition(
        &mut self,
        input: &egui::InputState,
        shift_tab_fired: bool,
        escape_closed_overlay: bool,
        alt_enter_fired: bool,
        overlay_closed_this_frame: bool,
    ) {
        if escape_closed_overlay {
            self.escape = true;
        }
        if shift_tab_fired {
            self.tab = true;
        }
        if alt_enter_fired {
            self.enter = true;
        }
        if overlay_closed_this_frame {
            self.escape |= input.key_down(Key::Escape);
            self.tab |= input.key_down(Key::Tab);
            self.enter |= input.key_down(Key::Enter);
        }
    }
}

/// Pure translation from a configured [`InputMapping`] and key-held predicate into a
/// virtual [`GamepadState`] with full digital deflection on triggers and thumbsticks.
#[must_use]
pub fn mapping_to_gamepad(mapping: &InputMapping, pressed: impl Fn(Key) -> bool) -> GamepadState {
    let held =
        |slot: Option<BindableKey>| -> bool { slot.is_some_and(|k| pressed(k.to_egui_key())) };

    let mut buttons: u32 = 0;
    if held(mapping.a) || held(mapping.a_alt) {
        buttons |= BTN_A;
    }
    if held(mapping.b) {
        buttons |= BTN_B;
    }
    if held(mapping.x) {
        buttons |= BTN_X;
    }
    if held(mapping.y) {
        buttons |= BTN_Y;
    }
    if held(mapping.menu) {
        buttons |= BTN_START;
    }
    if held(mapping.view) {
        buttons |= BTN_BACK;
    }
    if held(mapping.dpad_up) {
        buttons |= BTN_DPAD_UP;
    }
    if held(mapping.dpad_down) {
        buttons |= BTN_DPAD_DOWN;
    }
    if held(mapping.dpad_left) {
        buttons |= BTN_DPAD_LEFT;
    }
    if held(mapping.dpad_right) {
        buttons |= BTN_DPAD_RIGHT;
    }
    if held(mapping.left_bumper) {
        buttons |= BTN_LEFT_SHOULDER;
    }
    if held(mapping.right_bumper) {
        buttons |= BTN_RIGHT_SHOULDER;
    }
    if held(mapping.left_thumb) {
        buttons |= BTN_LEFT_THUMB;
    }
    if held(mapping.right_thumb) {
        buttons |= BTN_RIGHT_THUMB;
    }

    let left_trigger = if held(mapping.left_trigger) { 255 } else { 0 };
    let right_trigger = if held(mapping.right_trigger) { 255 } else { 0 };

    let thumb_lx = digital_axis(
        held(mapping.left_stick_left),
        held(mapping.left_stick_right),
    );
    let thumb_ly = digital_axis(held(mapping.left_stick_down), held(mapping.left_stick_up));
    let thumb_rx = digital_axis(
        held(mapping.right_stick_left),
        held(mapping.right_stick_right),
    );
    let thumb_ry = digital_axis(held(mapping.right_stick_down), held(mapping.right_stick_up));

    GamepadState {
        connected: true,
        packet_number: 0,
        buttons,
        left_trigger,
        right_trigger,
        thumb_lx,
        thumb_ly,
        thumb_rx,
        thumb_ry,
    }
}

/// Translate held keyboard keys into a virtual [`GamepadState`] using the default mapping.
///
/// Guards `Tab` with `!modifiers.shift` and `Enter` with `!modifiers.alt` so window
/// hotkeys (`Shift+Tab`, `Alt+Enter`) do not leak into guest controller input.
#[cfg(test)]
#[must_use]
pub fn keyboard_to_gamepad_state(input: &egui::InputState) -> GamepadState {
    keyboard_to_gamepad_state_suppressed(
        input,
        &InputMapping::default(),
        SuppressedHotkeyKeys::default(),
    )
}

/// Translate held keyboard keys into a virtual [`GamepadState`] using `mapping`, ignoring any
/// hotkey-owned keys that are still latched in `suppressed` until released.
#[must_use]
pub fn keyboard_to_gamepad_state_suppressed(
    input: &egui::InputState,
    mapping: &InputMapping,
    suppressed: SuppressedHotkeyKeys,
) -> GamepadState {
    mapping_to_gamepad(mapping, |key| {
        if !input.key_down(key) {
            return false;
        }
        match key {
            Key::Escape => !suppressed.escape,
            Key::Tab => !input.modifiers.shift && !suppressed.tab,
            Key::Enter => !input.modifiers.alt && !suppressed.enter,
            _ => true,
        }
    })
}

/// Check whether the configured mouse-release shortcut fired in this frame's input state.
#[must_use]
pub fn mouse_release_shortcut_pressed(
    shortcut: MouseReleaseShortcut,
    input: &egui::InputState,
) -> bool {
    match shortcut {
        MouseReleaseShortcut::CtrlAlt => input.modifiers.ctrl && input.modifiers.alt,
        MouseReleaseShortcut::F10 => input.key_pressed(Key::F10),
        MouseReleaseShortcut::ScrollLock => input.key_pressed(Key::ScrollLock),
    }
}

/// Resolve the screenshot destination directory, defaulting to portable `screenshots/`
/// beside the running executable when no override is configured.
#[must_use]
pub fn resolve_screenshots_dir(config_override: Option<&Path>) -> PathBuf {
    if let Some(dir) = config_override
        && !dir.as_os_str().is_empty()
    {
        return dir.to_path_buf();
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(parent) = exe.parent()
    {
        return parent.join("screenshots");
    }
    std::env::current_dir().map_or_else(
        |_| PathBuf::from("screenshots"),
        |cwd| cwd.join("screenshots"),
    )
}

/// Convert UNIX epoch seconds into UTC `(year, month, day, hour, min, sec)`.
fn unix_secs_to_utc(secs: u64) -> (i64, u32, u32, u32, u32, u32) {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hour = (rem / 3600) as u32;
    let min = ((rem % 3600) / 60) as u32;
    let sec = (rem % 60) as u32;

    // Howard Hinnant's civil-from-days algorithm
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    (year, m as u32, d as u32, hour, min, sec)
}

/// Format a collision-safe screenshot filename `nyxia_YYYYMMDD_HHMMSS[_N].png`.
#[must_use]
pub fn format_screenshot_filename(epoch_secs: u64, seq: u32) -> String {
    let (year, month, day, hour, min, sec) = unix_secs_to_utc(epoch_secs);
    if seq == 0 {
        format!("nyxia_{year:04}{month:02}{day:02}_{hour:02}{min:02}{sec:02}.png")
    } else {
        format!("nyxia_{year:04}{month:02}{day:02}_{hour:02}{min:02}{sec:02}_{seq}.png")
    }
}

/// Encode `frame` as RGBA8 PNG and write it atomically into `dir`.
pub fn save_frame_screenshot_atomic(
    dir: &Path,
    frame: &PresentedFrame,
    seq: &mut u32,
) -> Result<PathBuf, String> {
    let expected = (frame.width as usize)
        .checked_mul(frame.height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| "screenshot dimensions overflow".to_string())?;
    if frame.width == 0 || frame.height == 0 || frame.rgba8.len() != expected {
        return Err("invalid presented frame dimensions or buffer length".to_string());
    }
    let png = encode_rgba_png(frame.width as usize, frame.height as usize, &frame.rgba8)
        .map_err(|e| format!("PNG encode failed: {e}"))?;
    let epoch_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let mut candidate = dir.join(format_screenshot_filename(epoch_secs, *seq));
    while candidate.exists() {
        *seq = seq.saturating_add(1);
        candidate = dir.join(format_screenshot_filename(epoch_secs, *seq));
    }
    *seq = seq.saturating_add(1);
    write_bytes_atomic(&candidate, &png, "F12 screenshot", true)
        .map_err(|e| format!("save failed: {e}"))?;
    Ok(candidate)
}

/// Outcome returned by [`show_launch_viewports`] so `NyxiaApp` can apply config changes,
/// close stopped sessions, defer Win32 `HWND` destruction until teardown completes, and
/// relaunch restarted titles cleanly.
#[derive(Default)]
pub struct LaunchViewportOutcome {
    pub to_remove: Vec<usize>,
    pub restart_targets: Vec<LaunchTarget>,
    pub pending_destroys: Vec<PendingSurfaceDestroy>,
    pub config_dirty: bool,
    pub exit_app: bool,
}

/// Shared config/context bundle passed to [`show_launch_viewports`].
pub struct LaunchViewportEnv<'a> {
    pub palette: &'a ThemePalette,
    pub selected_device: usize,
    pub upscaler_backend: &'a mut UpscalerBackend,
    pub upscaler_quality: &'a mut UpscalerQuality,
    pub upscaler_sharpness: &'a mut f32,
    pub frame_cap_mode: &'a mut FrameCapMode,
    pub game_window_cfg: &'a mut GameWindowConfig,
    pub hw_slots: &'a [GamepadState; MAX_GAMEPAD_SLOTS],
}

/// Render all popped-out game window viewports with chrome-free surfaces, overlays, and HUDs.
pub fn show_launch_viewports(
    ctx: &egui::Context,
    title_windows: &mut [TitleWindowSession],
    mut env: LaunchViewportEnv<'_>,
) -> LaunchViewportOutcome {
    let mut outcome = LaunchViewportOutcome::default();
    if title_windows.is_empty() {
        return outcome;
    }

    let icon = Arc::new(artwork::build_nx_window_icon(env.palette));
    let single_window = title_windows.len() == 1;
    let palette = env.palette;
    let mut claimed_parents: Vec<usize> = title_windows
        .iter()
        .filter_map(|w| w.native_surface.as_ref()?.parent_hwnd())
        .collect();

    for (idx, win) in title_windows.iter_mut().enumerate() {
        let mut close_requested = false;
        let mut timed_out = false;
        let mut return_to_library = false;
        let mut restart_title = false;
        let vp_title = format!("Nyxia — {}", win.session.title_name);
        let mut builder = ViewportBuilder::default()
            .with_title(vp_title)
            .with_inner_size(win.game_window.initial_size)
            .with_min_inner_size([560.0, 360.0])
            .with_icon(Arc::clone(&icon));
        if let Some(pos) = win.game_window.initial_pos {
            builder = builder.with_position(pos);
        }
        if win.game_window.always_on_top {
            builder = builder.with_window_level(WindowLevel::AlwaysOnTop);
        }

        ctx.show_viewport_immediate(win.viewport_id, builder, |vp_ctx, _class| {
            theme::apply_nyxia_theme(vp_ctx, palette, false);
            if *env.frame_cap_mode == FrameCapMode::Uncapped {
                vp_ctx.request_repaint();
            } else {
                vp_ctx.request_repaint_after(Duration::from_millis(8));
            }
            if let Some(ms) = win.launch_cli.as_ref().and_then(|c| c.timeout_ms) {
                let remaining = Duration::from_millis(ms)
                    .saturating_sub(win.session.session_started_at().elapsed());
                if remaining.is_zero() {
                    close_requested = true;
                    timed_out = true;
                } else {
                    vp_ctx.request_repaint_after(remaining.min(Duration::from_millis(25)));
                }
            }

            // Record window geometry while windowed (not fullscreen)
            let vp_info = vp_ctx.input(|i| i.viewport().clone());
            if vp_info.close_requested() {
                close_requested = true;
            }
            if !win.game_window.fullscreen
                && let Some(inner) = vp_info.inner_rect
                && inner.width() >= 560.0
                && inner.height() >= 360.0
            {
                let pos = vp_info.outer_rect.map_or(inner.min, |r| r.min);
                win.game_window.last_window_rect = Some([pos.x, pos.y, inner.width(), inner.height()]);
            }

            // Poll background Hardware Report runner if active
            if let Some(rx) = &win.bench_report_rx
                && let Ok(res) = rx.try_recv()
            {
                win.bench_report_running = false;
                win.bench_report_rx = None;
                let _ = win.session.set_paused(false);
                match res {
                    Ok(report) => {
                        let md = report.to_markdown();
                        let copied = arboard::Clipboard::new()
                            .and_then(|mut cb| cb.set_text(md.clone()))
                            .is_ok();
                        vp_ctx.copy_text(md);
                        win.bench_report = Some(report);
                        let msg = if copied {
                            "Hardware report copied to clipboard!".to_string()
                        } else {
                            "Hardware report generated (click Copy if clipboard blocked)".to_string()
                        };
                        win.game_window.toast = Some(ToastNotification::new(
                            msg.clone(),
                            false,
                            Instant::now(),
                        ));
                        win.bench_report_status = Some(Ok(msg));
                    }
                    Err(err) => {
                        win.game_window.toast = Some(ToastNotification::new(
                            format!("Hardware report failed: {err}"),
                            true,
                            Instant::now(),
                        ));
                        win.bench_report_status = Some(Err(err));
                    }
                }
            }

            // Hotkeys & keyboard forwarding
            let vp_focused = vp_ctx.input(|i| i.focused);
            let mut kb_state = GamepadState {
                connected: true,
                ..Default::default()
            };
            let mut direct_page: Option<BenchPage> = None;
            let mut take_screenshot_now = false;
            if vp_focused {
                vp_ctx.input(|i| {
                    let overlay_was_open = win.game_window.overlay.open;
                    win.game_window.suppressed_hotkey_keys.release_inactive(i);

                    // Shift+Tab toggles translucent overlay and ALWAYS releases mouse capture.
                    let shift_tab_fired = i.modifiers.shift && i.key_pressed(Key::Tab);
                    if shift_tab_fired {
                        win.game_window.overlay.toggle();
                        if win.game_window.overlay.open {
                            win.game_window.mouse_captured = false;
                        }
                    }

                    // Escape closes overlay when open (never hard-stops live game sessions).
                    let escape_closed_overlay =
                        i.key_pressed(Key::Escape) && win.game_window.overlay.open;
                    if escape_closed_overlay {
                        win.game_window.overlay.close();
                    }

                    // Alt+Enter or F11 toggles borderless fullscreen.
                    let alt_enter_fired = i.modifiers.alt && i.key_pressed(Key::Enter);
                    if i.key_pressed(Key::F11) || alt_enter_fired {
                        win.game_window.fullscreen = !win.game_window.fullscreen;
                        env.game_window_cfg.borderless_fullscreen = win.game_window.fullscreen;
                        outcome.config_dirty = true;
                    }

                    let overlay_closed_this_frame =
                        overlay_was_open && !win.game_window.overlay.open;
                    win.game_window
                        .suppressed_hotkey_keys
                        .latch_from_transition(
                            i,
                            shift_tab_fired,
                            escape_closed_overlay,
                            alt_enter_fired,
                            overlay_closed_this_frame,
                        );

                    // F3 cycles performance HUD tier.
                    if i.key_pressed(Key::F3) {
                        env.game_window_cfg.perf_overlay = env.game_window_cfg.perf_overlay.cycle();
                        outcome.config_dirty = true;
                    }

                    // F12 captures native-resolution PNG screenshot atomically.
                    if i.key_pressed(Key::F12) {
                        take_screenshot_now = true;
                    }

                    // Configured mouse-capture release shortcut.
                    if win.game_window.mouse_captured
                        && mouse_release_shortcut_pressed(
                            env.game_window_cfg.mouse_release_shortcut,
                            i,
                        )
                    {
                        win.game_window.mouse_captured = false;
                    }

                    // Forward gameplay keys only when overlay was and remains closed so closing
                    // with Escape or opening with Shift+Tab never leaks into guest input.
                    if !overlay_was_open && !win.game_window.overlay.open {
                        if win.session.bench_settings.is_some() {
                            if i.key_pressed(Key::Num1) {
                                direct_page = Some(BenchPage::Compute);
                            } else if i.key_pressed(Key::Num2) {
                                direct_page = Some(BenchPage::Raster3d);
                            } else if i.key_pressed(Key::Num3) {
                                direct_page = Some(BenchPage::Textures);
                            } else if i.key_pressed(Key::Num4) {
                                direct_page = Some(BenchPage::Temporal);
                            } else if i.key_pressed(Key::Num5) {
                                direct_page = Some(BenchPage::Io);
                            } else if i.key_pressed(Key::Num6) {
                                direct_page = Some(BenchPage::BvhRt);
                            } else if i.key_pressed(Key::Num7) {
                                direct_page = Some(BenchPage::DxilSm6);
                            } else if i.key_pressed(Key::Num8) {
                                direct_page = Some(BenchPage::Fsr4Fg);
                            } else if i.key_pressed(Key::Num9) {
                                direct_page = Some(BenchPage::XboxGdk);
                            } else if i.key_pressed(Key::Num0) {
                                direct_page = Some(BenchPage::DxilSm66);
                            }
                        }
                        kb_state = keyboard_to_gamepad_state_suppressed(
                            i,
                            &env.game_window_cfg.input_mapping,
                            win.game_window.suppressed_hotkey_keys,
                        );
                    }
                });
            } else {
                // Always release mouse capture on focus loss.
                win.game_window.mouse_captured = false;
            }

            // Forward merged physical XInput + keyboard gamepad input when overlay is closed.
            if (single_window || vp_focused) && !win.game_window.overlay.open {
                let merged_slot0 = merge_gamepad_with_keyboard(env.hw_slots[0], kb_state);
                let newly_pressed = merged_slot0.buttons & !win.prev_gamepad_buttons;
                win.prev_gamepad_buttons = merged_slot0.buttons;

                if let Some(bench_cfg) = &win.session.bench_settings {
                    let mut cfg = bench_cfg.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(p) = direct_page {
                        cfg.active_page = p;
                    } else if newly_pressed & BTN_LEFT_SHOULDER != 0 {
                        cfg.active_page = cfg.active_page.prev();
                    } else if newly_pressed & BTN_RIGHT_SHOULDER != 0 {
                        cfg.active_page = cfg.active_page.next();
                    }
                }

                if let Some(input) = win.session.input() {
                    let _ = input.set_gamepad_state(0, merged_slot0);
                    for (slot_idx, gp) in env.hw_slots.iter().enumerate().skip(1) {
                        let _ = input.set_gamepad_state(slot_idx as u8, *gp);
                    }
                }
            } else {
                win.prev_gamepad_buttons = env.hw_slots[0].buttons;
                if let Some(input) = win.session.input() {
                    for slot_idx in 0..MAX_GAMEPAD_SLOTS {
                        let _ = input.set_gamepad_state(slot_idx as u8, GamepadState::default());
                    }
                }
            }

            // Upload newest readback PresentedFrame into this window's TextureHandle, and track
            // frametime/FPS from `frame_count` so HUD metrics stay live during zero-readback
            // native Vulkan presentation as well as readback fallback.
            let frame_count = win.session.frame_sink.frame_count();
            if frame_count > 0 && win.last_frame_count != Some(frame_count) {
                let now = Instant::now();
                if let (Some(prev_time), Some(prev_count)) =
                    (win.last_frame_instant, win.last_frame_count)
                    && frame_count > prev_count
                {
                    let dt_secs = now.duration_since(prev_time).as_secs_f32();
                    let delta_frames = frame_count.saturating_sub(prev_count) as f32;
                    if dt_secs > 0.0001 {
                        let frame_ms = (dt_secs * 1000.0) / delta_frames;
                        win.game_window.frame_history.push_frame_ms(frame_ms);
                        let inst_fps = delta_frames / dt_secs;
                        win.fps_ema = if win.fps_ema == 0.0 {
                            inst_fps
                        } else {
                            win.fps_ema * 0.85 + inst_fps * 0.15
                        };
                    }
                }
                win.last_frame_instant = Some(now);
                win.last_frame_count = Some(frame_count);
            }
            let latest = win.session.frame_sink.latest_frame();
            if let Some(frame) = &latest
                && win.last_frame_index != Some(frame.frame_index)
            {
                win.last_frame_index = Some(frame.frame_index);
                let img = ColorImage::from_rgba_unmultiplied(
                    [frame.width as usize, frame.height as usize],
                    &frame.rgba8,
                );
                match &mut win.texture {
                    Some(tex) => tex.set(img, TextureOptions_nearest()),
                    None => {
                        win.texture = Some(vp_ctx.load_texture(
                            format!("nyxia-title-viewport-{}", win.session_id),
                            img,
                            TextureOptions_nearest(),
                        ));
                    }
                }
            }

            let runtime_state = win
                .session
                .state
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clone();
            let first_nonblack_seen = win.session.frame_sink.has_first_nonblack_frame();
            let tracker_now = Instant::now();
            // Poll in-flight compiles before completed counters so Release->Acquire ordering
            // prevents a 1-frame gap when a compile increments completed and drops its guard.
            let in_flight_compiles = win.session.in_flight_shader_compiles();
            let startup_compiling_pipelines = win.startup_pipeline_tracker.update(
                frame_count,
                win.session.pipeline_creations_count(),
                win.session.pso_created_count(),
                in_flight_compiles,
                tracker_now,
            );
            let startup_screen_visible = should_show_startup_screen(
                &runtime_state,
                first_nonblack_seen,
                win.session.captures_first_nonblack(),
                frame_count,
                startup_compiling_pipelines,
            );
            // In-game pill: only the pill honours the toggle; the startup screen never does.
            let raw_pill = win.startup_pipeline_tracker.compilation_pill(tracker_now);
            let res_stats = win.session.resource_stats();
            let cache_stats = win.session.shader_cache_stats();
            let val_errs = win.session.validation_errors.load(Ordering::Acquire);
            let logs_snapshot = win
                .session
                .logs
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .clone();

            // Pure chrome-free full-window black game surface
            egui::CentralPanel::default()
                .frame(egui::Frame::NONE.fill(Color32::BLACK).inner_margin(Margin::ZERO))
                .show(vp_ctx, |ui| match &runtime_state {
                    RuntimeState::Diagnostics(diag) => {
                        ui.add_space(16.0);
                        ui.horizontal(|ui| {
                            ui.add_space(16.0);
                            theme::card_frame(palette).show(ui, |ui| {
                                ui.label(
                                    RichText::new("Unsupported / Unresolved Guest Imports")
                                        .size(14.0)
                                        .strong()
                                        .color(palette.badge_warn_fg),
                                );
                                ui.add_space(4.0);
                                ui.label(
                                    RichText::new(format!(
                                        "Executable: {} | Entry RVA: 0x{:08X} | ImageBase: 0x{:016X}",
                                        diag.executable_path,
                                        diag.entry_point_rva,
                                        diag.image_base
                                    ))
                                    .size(11.5)
                                    .color(palette.text_secondary),
                                );
                                ui.label(
                                    RichText::new(format!(
                                        "Sections: {} | Imported DLLs: {} | Unresolved APIs: {}",
                                        diag.sections.len(),
                                        diag.imported_dlls.len(),
                                        diag.unresolved.len()
                                    ))
                                    .size(11.5)
                                    .color(palette.text_secondary),
                                );
                                ui.add_space(6.0);
                                ScrollArea::vertical().show(ui, |ui| {
                                    for (dll, sym) in &diag.unresolved {
                                        ui.label(
                                            RichText::new(format!("• {dll} ! {sym}"))
                                                .size(11.5)
                                                .color(palette.text_primary),
                                        );
                                    }
                                });
                            });
                        });
                    }
                    RuntimeState::Failed(err) => {
                        ui.add_space(16.0);
                        ui.horizontal(|ui| {
                            ui.add_space(16.0);
                            theme::card_frame(palette).show(ui, |ui| {
                                ui.label(
                                    RichText::new("Guest Runtime Error")
                                        .size(14.0)
                                        .strong()
                                        .color(palette.badge_warn_fg),
                                );
                                ui.add_space(4.0);
                                ui.label(
                                    RichText::new(err)
                                        .size(12.0)
                                        .color(palette.text_secondary),
                                );
                            });
                        });
                    }
                    RuntimeState::Stopped if frame_count == 0 && win.texture.is_none() => {
                        ui.vertical_centered(|ui| {
                            let avail_h = ui.available_height();
                            ui.add_space((avail_h * 0.5 - 56.0).max(16.0));
                            theme::card_frame(palette).show(ui, |ui| {
                                ui.set_min_width(300.0);
                                ui.vertical_centered(|ui| {
                                    ui.label(
                                        RichText::new("Session stopped before first frame")
                                            .size(15.0)
                                            .strong()
                                            .color(palette.text_primary),
                                    );
                                    ui.add_space(6.0);
                                    ui.label(
                                        RichText::new(
                                            "Press Shift+Tab to restart or return to library.",
                                        )
                                        .size(12.0)
                                        .color(palette.text_secondary),
                                    );
                                });
                            });
                        });
                    }
                    _ if startup_screen_visible => {
                        // Host pipelines only; prepared PSOs come from the tracker and are labelled
                        // separately (they advance while the host count is still 0).
                        let (gfx_psos, comp_psos) = res_stats.map_or((0, 0), |r| {
                            (r.graphics_pipelines.live, r.compute_pipelines.live)
                        });
                        let (hits, misses) = cache_stats.map_or((0, 0), |c| (c.hits, c.misses));
                        let progress = StartupPipelineProgress {
                            elapsed: win.session.session_started_at().elapsed(),
                            psos_prepared: win.startup_pipeline_tracker.psos_prepared(),
                            host_gfx_pipelines: gfx_psos,
                            host_compute_pipelines: comp_psos,
                            cache_hits: hits,
                            cache_misses: misses,
                            cache_load: win.session.shader_cache_load_outcome(),
                            checkpoint: win.session.shader_cache_checkpoint(),
                            psos_per_sec: win.startup_pipeline_tracker.psos_per_sec(tracker_now),
                            idle_for: win.startup_pipeline_tracker.idle_for(tracker_now),
                        };
                        render_startup_pipeline_screen(ui, palette, &progress);
                    }
                    _ => {
                        let avail = ui.max_rect();
                        if let Some(tex) = &win.texture {
                            let target_rect = compute_aspect_letterbox_rect(
                                avail,
                                tex.resolution_vec2(),
                                env.game_window_cfg.preserve_aspect_ratio,
                            );
                            let resp = ui.put(
                                target_rect,
                                Image::new((tex.id(), target_rect.size())).sense(egui::Sense::click()),
                            );
                            if resp.clicked()
                                && env.game_window_cfg.mouse_capture
                                && !win.game_window.overlay.open
                            {
                                win.game_window.mouse_captured = true;
                            }
                        }
                    }
                });

            // Translucent Shift+Tab in-game overlay
            let adapter_name = match &runtime_state {
                RuntimeState::Running { adapter_name } => adapter_name.as_str(),
                RuntimeState::Starting => "Starting...",
                RuntimeState::Diagnostics(_) => "PE32+ Diagnostics",
                RuntimeState::Failed(_) => "Failed",
                RuntimeState::Stopped => "Stopped",
            };
            let bench_active_page = win
                .session
                .bench_settings
                .as_ref()
                .map(|s| s.lock().unwrap_or_else(|e| e.into_inner()).active_page);
            let overlay_params = OverlayParams {
                session_id: win.session_id,
                title_name: &win.session.title_name,
                adapter_name,
                fullscreen: win.game_window.fullscreen,
                always_on_top: win.game_window.always_on_top,
                preserve_aspect_ratio: env.game_window_cfg.preserve_aspect_ratio,
                native_vulkan_present_enabled: env.game_window_cfg.native_vulkan_present,
                show_compilation_indicator: env.game_window_cfg.show_compilation_indicator,
                native_present_status: win.native_present_status,
                mouse_capture_enabled: env.game_window_cfg.mouse_capture,
                mouse_captured: win.game_window.mouse_captured,
                mouse_release_shortcut: env.game_window_cfg.mouse_release_shortcut,
                frame_cap_mode: *env.frame_cap_mode,
                upscaler_backend: *env.upscaler_backend,
                upscaler_quality: *env.upscaler_quality,
                upscaler_sharpness: *env.upscaler_sharpness,
                perf_level: env.game_window_cfg.perf_overlay,
                audio_volume: if win.session.has_audio() {
                    win.session.audio_volume()
                } else {
                    env.game_window_cfg.audio_volume
                },
                audio_muted: if win.session.has_audio() {
                    win.session.is_audio_muted()
                } else {
                    env.game_window_cfg.audio_muted
                },
                has_audio: win.session.has_audio(),
                can_pause: win.session.can_pause(),
                is_paused: win.session.is_paused(),
                hw_slots: env.hw_slots,
                input_mapping: &env.game_window_cfg.input_mapping,
                bench_active_page,
                bench_report_running: win.bench_report_running,
                bench_report_status: win.bench_report_status.as_ref(),
                bench_report: win.bench_report.as_ref(),
                open_issue_status: win.open_issue_status.as_ref(),
                show_runtime_logs: win.show_runtime_logs,
                logs_snapshot: &logs_snapshot,
            };
            let act = render_in_game_overlay(
                vp_ctx,
                palette,
                &mut win.game_window.overlay,
                &overlay_params,
            );
            apply_overlay_actions(
                win,
                act,
                &mut env,
                &mut outcome,
                &mut take_screenshot_now,
                &mut restart_title,
                &mut return_to_library,
            );

            // Handle F12 / overlay screenshot action (one-shot readback when in zero-readback native mode)
            let mut save_frame_now: Option<&PresentedFrame> = None;
            let now = Instant::now();
            if take_screenshot_now {
                if win.readback_guard.is_none() {
                    // Continuous readback is currently off: arm temporary readback until a fresh frame arrives.
                    win.pending_screenshot = Some(PendingScreenshot {
                        baseline_frame_index: latest.as_ref().map(|f| f.frame_index),
                        started_at: now,
                    });
                } else if let Some(frame) = &latest {
                    save_frame_now = Some(frame);
                } else {
                    win.game_window.toast = Some(ToastNotification::new(
                        "No frame available yet to capture",
                        true,
                        now,
                    ));
                }
            } else if let Some(pending) = win.pending_screenshot {
                let latest_idx = latest.as_ref().map(|f| f.frame_index);
                if pending.is_ready(latest_idx) {
                    win.pending_screenshot = None;
                    save_frame_now = latest.as_ref();
                } else if pending.is_timed_out(now) {
                    win.pending_screenshot = None;
                    win.game_window.toast = Some(ToastNotification::new(
                        "Timed out waiting for a fresh frame to capture",
                        true,
                        now,
                    ));
                }
            }
            if let Some(frame) = save_frame_now {
                let dir = resolve_screenshots_dir(env.game_window_cfg.screenshots_dir.as_deref());
                let toast = match save_frame_screenshot_atomic(
                    &dir,
                    frame,
                    &mut win.game_window.screenshot_seq,
                ) {
                    Ok(saved) => {
                        let name = saved
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("screenshot.png");
                        ToastNotification::new(format!("Saved screenshot: {name}"), false, now)
                    }
                    Err(err) => ToastNotification::new(
                        format!("Screenshot failed: {err}"),
                        true,
                        now,
                    ),
                };
                win.game_window.toast = Some(toast);
            }

            // Render active corner toast notification
            if let Some(toast) = &win.game_window.toast {
                if toast.is_active(now) {
                    render_toast(vp_ctx, win.session_id, palette, toast, now);
                } else {
                    win.game_window.toast = None;
                }
            }

            // Re-evaluate compilation pill visibility after overlay actions, then evaluate the
            // native presentation gate BEFORE rendering the F3 HUD or compilation pill so
            // duplicate egui overlays are suppressed whenever the native surface will show.
            let compilation_pill = raw_pill.filter(|_| {
                matches!(runtime_state, RuntimeState::Running { .. })
                    && compilation_pill_visible(
                        env.game_window_cfg.show_compilation_indicator,
                        startup_screen_visible,
                        raw_pill,
                    )
            });
            let perf_level = env.game_window_cfg.perf_overlay;
            let toast_active = win.game_window.toast.as_ref().is_some_and(|t| t.is_active(now));
            let gate = evaluate_native_present_gate(&ReadbackGateInputs {
                has_native_presenter: win.session.has_native_presenter(),
                native_enabled_in_config: env.game_window_cfg.native_vulkan_present,
                capture_first_nonblack: win.session.captures_first_nonblack(),
                first_nonblack_seen,
                frames_presented: frame_count,
                startup_compiling_pipelines,
                runtime_is_running_or_starting: matches!(
                    runtime_state,
                    RuntimeState::Starting | RuntimeState::Running { .. }
                ),
                overlay_open: win.game_window.overlay.open,
                perf_hud_visible: perf_level != crate::perf_hud::PerfOverlayLevel::Off,
                toast_active,
                compilation_indicator_active: compilation_pill.is_some(),
                native_overlay_compositor_ready: win.session.overlay_compositor_ready(),
                screenshot_pending: win.pending_screenshot.is_some(),
                session_uses_cpu_upscaler: win.session.uses_cpu_upscaler(),
                fallback_reason: win.session.native_present_fallback(),
            });
            win.native_present_status = gate.status;
            if gate.hold_readback_guard && win.readback_guard.is_none() {
                win.readback_guard = Some(win.session.frame_sink.acquire_continuous_readback());
            } else if !gate.hold_readback_guard && win.readback_guard.is_some() {
                win.readback_guard = None;
            }

            // Keep Windows child presentation HWND synchronized in physical pixels.
            let mut synced_surface_extent: Option<(u32, u32)> = None;
            if let Some(surface) = &mut win.native_surface {
                if !surface.is_parent_attached()
                    && !close_requested
                    && !return_to_library
                    && !restart_title
                {
                    let attach_title = format!("Nyxia — {}", win.session.title_name);
                    if surface.attach_to_viewport_by_title(&attach_title, &claimed_parents) {
                        if let Some(parent) = surface.parent_hwnd() {
                            claimed_parents.push(parent);
                        }
                        win.last_surface_extent = None;
                        win.last_surface_visible = None;
                    }
                }
                let (client_w, client_h) = surface.parent_client_size();
                let sync_plan = compute_surface_sync_plan(
                    client_w,
                    client_h,
                    gate.show_native_surface,
                    win.last_surface_extent,
                    win.last_surface_visible,
                );
                if sync_plan.should_resize_presenter {
                    win.session
                        .request_native_resize(sync_plan.resize_extent.0, sync_plan.resize_extent.1);
                }
                surface.apply_sync(sync_plan);
                win.last_surface_extent = Some(sync_plan.resize_extent);
                win.last_surface_visible = Some(sync_plan.show_window);
                if sync_plan.resize_extent.0 > 0 && sync_plan.resize_extent.1 > 0 {
                    synced_surface_extent = Some(sync_plan.resize_extent);
                }
            }

            // Build F3 HUD snapshot once with the up-to-date presentation status label.
            let perf_snap = (perf_level != crate::perf_hud::PerfOverlayLevel::Off).then(|| {
                let detailed_or_dev = matches!(
                    perf_level,
                    crate::perf_hud::PerfOverlayLevel::Detailed
                        | crate::perf_hud::PerfOverlayLevel::Developer
                );
                if detailed_or_dev {
                    win.game_window.vram_cache.refresh_if_due(
                        tracker_now,
                        || win.session.memory_budget_usage(),
                        || win.session.device_memory_budget(),
                    );
                }
                let milestones = snapshot_gpu_execution_milestones()
                    .saturating_sub(win.game_window.baseline_milestones);
                let fssm = fssm_counters_delta(fssm_emit_counters(), win.game_window.baseline_fssm);
                PerfHudSnapshot {
                    fps: if win.game_window.frame_history.is_empty() {
                        win.fps_ema
                    } else {
                        win.game_window.frame_history.fps()
                    },
                    frame_time_ms: win.game_window.frame_history.latest_ms(),
                    one_percent_low_fps: win.game_window.frame_history.one_percent_low_fps(),
                    cpu_frame_ms: (!win.game_window.frame_history.is_empty())
                        .then_some(win.game_window.frame_history.mean_ms()),
                    gpu_frame_ms: detailed_or_dev
                        .then(|| win.session.gpu_frame_ms())
                        .flatten(),
                    gpu_util_pct: None,
                    dedicated_vram: win.game_window.vram_cache.live_budget_usage(),
                    device_memory_budget: win.game_window.vram_cache.device_memory_budget(),
                    system_mem: if detailed_or_dev {
                        query_memory_snapshot()
                    } else {
                        Default::default()
                    },
                    milestones,
                    resources: res_stats,
                    shader_cache: cache_stats,
                    fssm_fallbacks: fssm,
                    validation_errors: val_errs,
                    guest_faults: if perf_level == crate::perf_hud::PerfOverlayLevel::Developer {
                        win.session.guest_faults()
                    } else {
                        None
                    },
                    present_mode_label: win.native_present_status.label(),
                    nyxia_sha: version::GIT_SHA,
                    gantry_sha: version::GANTRY_GIT_SHA,
                }
            });

            if gate.show_native_surface {
                // Zero-readback GPU overlay compositing: suppress duplicate egui HUD/pill and
                // push software-rasterized RGBA8 subrects sized in physical swapchain pixels.
                if let Some((surf_w, surf_h)) =
                    synced_surface_extent.or_else(|| win.session.native_swapchain_extent())
                {
                    let time_secs = vp_ctx.input(|i| i.time);
                    if let Some(layers) = win.native_overlay_manager.update_layers(
                        tracker_now,
                        time_secs,
                        surf_w,
                        surf_h,
                        palette,
                        perf_level,
                        &win.game_window.frame_history,
                        perf_snap.as_ref(),
                        compilation_pill.as_ref(),
                    ) {
                        win.session.set_overlay_layers(layers);
                    }
                }
                if compilation_pill.is_some() {
                    vp_ctx.request_repaint_after(Duration::from_millis(66));
                }
            } else {
                // Readback / startup / interactive overlay path: clear GPU overlay layers and
                // keep the existing egui F3 HUD + compilation pill as the readback fallback.
                if let Some(empty) = win.native_overlay_manager.clear_if_active() {
                    win.session.set_overlay_layers(empty);
                }
                if let Some(snap) = &perf_snap {
                    render_perf_hud(
                        vp_ctx,
                        win.session_id,
                        perf_level,
                        palette,
                        &win.game_window.frame_history,
                        snap,
                    );
                }
                if let Some(pill) = compilation_pill {
                    render_compilation_pill(vp_ctx, win.session_id, palette, &pill);
                    vp_ctx.request_repaint_after(Duration::from_millis(66));
                }
            }

            // Send ViewportCommand transitions only when state changes (not every frame)
            if win.game_window.applied_fullscreen != Some(win.game_window.fullscreen) {
                vp_ctx.send_viewport_cmd(ViewportCommand::Fullscreen(win.game_window.fullscreen));
                win.game_window.applied_fullscreen = Some(win.game_window.fullscreen);
            }
            if win.game_window.applied_always_on_top != Some(win.game_window.always_on_top) {
                let lvl = if win.game_window.always_on_top {
                    WindowLevel::AlwaysOnTop
                } else {
                    WindowLevel::Normal
                };
                vp_ctx.send_viewport_cmd(ViewportCommand::WindowLevel(lvl));
                win.game_window.applied_always_on_top = Some(win.game_window.always_on_top);
            }
            if win.game_window.applied_mouse_capture != Some(win.game_window.mouse_captured) {
                if win.game_window.mouse_captured {
                    // Send Confined first so X11 (where Locked is unsupported) retains confinement
                    // while macOS/Windows/Wayland upgrade to Locked.
                    vp_ctx.send_viewport_cmd(ViewportCommand::CursorGrab(CursorGrab::Confined));
                    vp_ctx.send_viewport_cmd(ViewportCommand::CursorGrab(CursorGrab::Locked));
                } else {
                    vp_ctx.send_viewport_cmd(ViewportCommand::CursorGrab(CursorGrab::None));
                }
                vp_ctx.send_viewport_cmd(ViewportCommand::CursorVisible(
                    !win.game_window.mouse_captured,
                ));
                win.game_window.applied_mouse_capture = Some(win.game_window.mouse_captured);
            }
        });

        if close_requested || return_to_library || restart_title {
            // Release cursor grab before tearing down viewport
            if win.game_window.mouse_captured {
                ctx.send_viewport_cmd_to(
                    win.viewport_id,
                    ViewportCommand::CursorGrab(CursorGrab::None),
                );
                ctx.send_viewport_cmd_to(win.viewport_id, ViewportCommand::CursorVisible(true));
            }
            if let Some([x, y, w, h]) = win.game_window.last_window_rect {
                env.game_window_cfg.pos_x = Some(x);
                env.game_window_cfg.pos_y = Some(y);
                env.game_window_cfg.width = w;
                env.game_window_cfg.height = h;
                outcome.config_dirty = true;
            }
            if restart_title {
                outcome.restart_targets.push(win.launch_target.clone());
            }
            if let Some(surface) = &mut win.native_surface {
                if let Some(parent) = surface.parent_hwnd() {
                    claimed_parents.retain(|&p| p != parent);
                }
                surface.detach_to_hidden_popup();
            }
            win.readback_guard = None;
            if win.launch_cli.is_some() {
                finalize_cli_launch_on_close(win, timed_out);
                if timed_out {
                    outcome.exit_app = true;
                }
            } else {
                win.session.stop();
            }
            if let Some(surface) = win.native_surface.take() {
                outcome.pending_destroys.push(PendingSurfaceDestroy::new(
                    surface,
                    win.session.native_teardown_done(),
                ));
            }
            outcome.to_remove.push(idx);
        }
    }

    outcome
}

#[allow(clippy::too_many_arguments)]
fn apply_overlay_actions(
    win: &mut TitleWindowSession,
    act: overlay::OverlayAction,
    env: &mut LaunchViewportEnv<'_>,
    outcome: &mut LaunchViewportOutcome,
    take_screenshot_now: &mut bool,
    restart_title: &mut bool,
    return_to_library: &mut bool,
) {
    if act.resume {
        win.game_window.overlay.close();
    }
    if act.toggle_pause {
        let cur = win.session.is_paused();
        let _ = win.session.set_paused(!cur);
    }
    if act.toggle_fullscreen {
        win.game_window.fullscreen = !win.game_window.fullscreen;
        env.game_window_cfg.borderless_fullscreen = win.game_window.fullscreen;
        outcome.config_dirty = true;
    }
    if act.toggle_always_on_top {
        win.game_window.always_on_top = !win.game_window.always_on_top;
        env.game_window_cfg.always_on_top = win.game_window.always_on_top;
        outcome.config_dirty = true;
    }
    if act.toggle_preserve_aspect {
        env.game_window_cfg.preserve_aspect_ratio = !env.game_window_cfg.preserve_aspect_ratio;
        outcome.config_dirty = true;
    }
    if act.toggle_native_vulkan_present {
        env.game_window_cfg.native_vulkan_present = !env.game_window_cfg.native_vulkan_present;
        outcome.config_dirty = true;
    }
    if act.toggle_compilation_indicator {
        env.game_window_cfg.show_compilation_indicator =
            !env.game_window_cfg.show_compilation_indicator;
        outcome.config_dirty = true;
    }
    if act.toggle_mouse_capture {
        env.game_window_cfg.mouse_capture = !env.game_window_cfg.mouse_capture;
        if !env.game_window_cfg.mouse_capture {
            win.game_window.mouse_captured = false;
        }
        outcome.config_dirty = true;
    }
    if let Some(sc) = act.new_mouse_release_shortcut {
        env.game_window_cfg.mouse_release_shortcut = sc;
        let _ = env.game_window_cfg.input_mapping.normalize(sc);
        outcome.config_dirty = true;
    }
    if let Some(cap) = act.new_frame_cap {
        *env.frame_cap_mode = cap;
        win.session.set_frame_cap(cap);
        outcome.config_dirty = true;
    }
    if let Some(backend) = act.new_upscaler_backend {
        *env.upscaler_backend = backend;
        sync_upscaler_settings(
            &win.session,
            backend,
            *env.upscaler_quality,
            *env.upscaler_sharpness,
        );
        outcome.config_dirty = true;
    }
    if let Some(quality) = act.new_upscaler_quality {
        *env.upscaler_quality = quality;
        sync_upscaler_settings(
            &win.session,
            *env.upscaler_backend,
            quality,
            *env.upscaler_sharpness,
        );
        outcome.config_dirty = true;
    }
    if let Some(sharp) = act.new_upscaler_sharpness {
        *env.upscaler_sharpness = sharp;
        sync_upscaler_settings(
            &win.session,
            *env.upscaler_backend,
            *env.upscaler_quality,
            sharp,
        );
        outcome.config_dirty = true;
    }
    if let Some(level) = act.new_perf_level {
        env.game_window_cfg.perf_overlay = level;
        outcome.config_dirty = true;
    }
    if let Some(vol) = act.new_audio_volume {
        env.game_window_cfg.audio_volume = vol.clamp(0.0, 1.0);
        win.session
            .set_audio_volume(env.game_window_cfg.audio_volume);
        outcome.config_dirty = true;
    }
    if let Some(muted) = act.new_audio_muted {
        env.game_window_cfg.audio_muted = muted;
        win.session.set_audio_muted(muted);
        outcome.config_dirty = true;
    }
    if let Some(page) = act.select_bench_page
        && let Some(bench_cfg) = &win.session.bench_settings
    {
        bench_cfg
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active_page = page;
    }
    if act.run_bench_report && !win.bench_report_running {
        if let Some(bench_cfg) = &win.session.bench_settings {
            win.bench_report_running = true;
            win.bench_report_status = None;
            let _ = win.session.set_paused(true);
            let (tx, rx) = std::sync::mpsc::channel();
            win.bench_report_rx = Some(rx);
            let dev = Some(env.selected_device);
            let backend = *env.upscaler_backend;
            let quality = *env.upscaler_quality;
            let workload = bench_cfg
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .workload_level;
            std::thread::spawn(move || {
                let res = crate::bench::run_bench_suite(
                    &BenchPage::ALL,
                    100,
                    None,
                    dev,
                    true,
                    None,
                    backend,
                    quality,
                    workload,
                )
                .map_err(|e| format!("{e:#}"));
                let _ = tx.send(res);
            });
        }
    }
    if act.open_hardware_issue {
        let url = "https://github.com/jdominick05/nyxia/issues/new?template=hardware_report.yml";
        win.open_issue_status = Some(
            open_external_https_url(url)
                .map(|()| "Opened hardware issue form in browser.".to_string()),
        );
    }
    if act.toggle_logs {
        win.show_runtime_logs = !win.show_runtime_logs;
    }
    if act.take_screenshot {
        *take_screenshot_now = true;
    }
    if act.restart_title {
        *restart_title = true;
    }
    if act.return_to_library {
        *return_to_library = true;
    }
}

fn sync_upscaler_settings(
    session: &LaunchSession,
    backend: UpscalerBackend,
    quality: UpscalerQuality,
    sharpness: f32,
) {
    if let Some(d3d_cfg) = &session.demo3d_settings {
        let mut cfg = d3d_cfg.lock().unwrap_or_else(|e| e.into_inner());
        cfg.backend = backend;
        cfg.quality = quality;
        cfg.sharpness = sharpness;
    }
    if let Some(bench_cfg) = &session.bench_settings {
        let mut cfg = bench_cfg.lock().unwrap_or_else(|e| e.into_inner());
        cfg.backend = backend;
        cfg.quality = quality;
        cfg.sharpness = sharpness;
    }
}

/// Grace window for startup PSO compilation activity before transitioning away from the
/// zero-readback startup progress screen when `frames_presented == 1`.
pub(crate) const STARTUP_PIPELINE_ACTIVITY_WINDOW: Duration = Duration::from_secs(2);

/// Idle grace after the last pipeline creation or in-flight compile before the in-game
/// compilation pill hides.
pub(crate) const COMPILATION_PILL_IDLE_GRACE: Duration = Duration::from_millis(3500);

/// Linear fade-out tail at the end of [`COMPILATION_PILL_IDLE_GRACE`].
pub(crate) const COMPILATION_PILL_FADE_DURATION: Duration = Duration::from_millis(750);

/// Rolling window retained for guest-PSO preparation throughput (`PSOs/s`).
pub(crate) const PIPELINE_RATE_WINDOW: Duration = Duration::from_secs(3);

/// Minimum elapsed span required before reporting a rolling `PSOs/s` throughput value,
/// guarding against zero or sub-frame jitter spikes.
const PIPELINE_RATE_MIN_ELAPSED: Duration = Duration::from_millis(100);

/// Compute the compilation pill opacity (`0.0..=1.0`) from the elapsed idle duration since
/// the last pipeline/PSO activity.
///
/// Returns `1.0` while active or before the final [`COMPILATION_PILL_FADE_DURATION`] of
/// [`COMPILATION_PILL_IDLE_GRACE`], then fades linearly from `1.0` to `0.0` across that tail,
/// clamping to `0.0` at or past [`COMPILATION_PILL_IDLE_GRACE`].
#[must_use]
pub(crate) fn compilation_pill_fade_alpha(idle: Duration) -> f32 {
    let fade_start = COMPILATION_PILL_IDLE_GRACE.saturating_sub(COMPILATION_PILL_FADE_DURATION);
    if idle <= fade_start {
        return 1.0;
    }
    if idle >= COMPILATION_PILL_IDLE_GRACE {
        return 0.0;
    }
    let remaining = COMPILATION_PILL_IDLE_GRACE
        .saturating_sub(idle)
        .as_secs_f32();
    let fade_secs = COMPILATION_PILL_FADE_DURATION.as_secs_f32();
    if fade_secs <= 0.0 {
        0.0
    } else {
        (remaining / fade_secs).clamp(0.0, 1.0)
    }
}

/// Compute rolling guest-PSO throughput (`PSOs/s`) from a chronological `(timestamp, total)`
/// sample deque over [`PIPELINE_RATE_WINDOW`].
///
/// Samples older than [`PIPELINE_RATE_WINDOW`] relative to `now` (or timestamped after `now`)
/// are ignored. Returns `None` when no positive progress occurred or when elapsed time is zero
/// or below [`PIPELINE_RATE_MIN_ELAPSED`].
#[must_use]
pub(crate) fn rolling_pso_rate(samples: &VecDeque<(Instant, u64)>, now: Instant) -> Option<f64> {
    let mut first: Option<(Instant, u64)> = None;
    let mut last: Option<(Instant, u64)> = None;
    for &(ts, count) in samples {
        let Some(age) = now.checked_duration_since(ts) else {
            continue;
        };
        if age > PIPELINE_RATE_WINDOW {
            continue;
        }
        if first.is_none() {
            first = Some((ts, count));
        }
        last = Some((ts, count));
    }
    let (first_ts, first_count) = first?;
    let (_last_ts, last_count) = last?;
    let delta = last_count.saturating_sub(first_count);
    if delta == 0 {
        return None;
    }
    let elapsed = now.checked_duration_since(first_ts)?;
    if elapsed < PIPELINE_RATE_MIN_ELAPSED {
        return None;
    }
    let secs = elapsed.as_secs_f64();
    if secs <= 0.0 || !secs.is_finite() {
        return None;
    }
    let rate = delta as f64 / secs;
    (rate.is_finite() && rate > 0.0).then_some(rate)
}

/// Live snapshot rendered by the in-game compilation pill.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CompilationPillState {
    /// Host pipelines created since the current compilation burst began.
    pub created_in_burst: u64,
    /// Total host pipelines created by the session so far.
    pub total_created: u64,
    /// Guest PSOs prepared (translated and validated) since the current burst began.
    ///
    /// Tracked separately from host pipelines: under deferred pipeline creation the host count
    /// stays at 0 until first bind while this one advances.
    pub psos_prepared_in_burst: u64,
    /// Total guest PSOs prepared by this session so far (per-session delta, not the global).
    pub psos_prepared_total: u64,
    /// `true` while compilation is in flight or before the fade-out tail begins; `false` during
    /// the final [`COMPILATION_PILL_FADE_DURATION`] fade-out.
    pub active: bool,
    /// Rolling guest-PSO preparation throughput (`PSOs/s`) over [`PIPELINE_RATE_WINDOW`].
    pub psos_per_sec: Option<f64>,
    /// Opacity factor (`0.0..=1.0`): `1.0` while in flight or before the final
    /// [`COMPILATION_PILL_FADE_DURATION`] of [`COMPILATION_PILL_IDLE_GRACE`], then smoothly fading
    /// to `0.0`.
    pub fade_alpha: f32,
}

/// Tracks shader/PSO creation activity at every frame count.
///
/// Drives two surfaces: the startup progress screen (while the first compilation burst is
/// still advancing) and the in-game compilation pill (`idle -> compiling -> fade-out -> hidden`)
/// for bursts after startup has settled.
#[derive(Debug, Clone)]
pub(crate) struct StartupPipelineTracker {
    last_pipeline_count: u64,
    /// Process-global `pso_created_total` observed at the first poll; later totals are reported
    /// as session deltas so a second launch in the same process never false-triggers.
    pso_baseline: Option<u64>,
    /// Prepared PSOs seen so far this session (delta over `pso_baseline`).
    last_pso_count: u64,
    /// Short rolling window of `(timestamp, psos_prepared_total)` pruned to [`PIPELINE_RATE_WINDOW`].
    pso_samples: VecDeque<(Instant, u64)>,
    last_activity_at: Option<Instant>,
    /// Most recent instant at which guest PSO preparation (`pso_created_total`) advanced.
    ///
    /// Tracked separately from `last_activity_at` so background host prewarm workers advancing
    /// `pipeline_count` cannot hold the full-screen startup modal open past frame 2.
    last_pso_activity_at: Option<Instant>,
    /// Most recent instant at which compilation was observed in flight (or just finished).
    last_in_flight_at: Option<Instant>,
    /// Live count of host pipeline creations and shader translations currently in flight.
    in_flight_compiles: u64,
    /// Highest `frames_presented` count observed so far this session.
    last_frames_presented: u64,
    /// Most recent instant at which `frames_presented` increased.
    ///
    /// Used at `frames_presented >= 2` so only actively advancing frames allow background host
    /// prewarm to hand off to the compilation pill, while a frozen frame during a synchronous
    /// compile retains full startup-screen protection.
    last_frame_advance_at: Option<Instant>,
    frame_one_seen_at: Option<Instant>,
    /// Latched once the startup burst has gone idle after the first presented frame.
    startup_over: bool,
    /// Host pipeline count when the current compilation burst began.
    burst_base_count: u64,
    /// Prepared-PSO count when the current compilation burst began.
    burst_base_pso: u64,
}

impl Default for StartupPipelineTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl StartupPipelineTracker {
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            last_pipeline_count: 0,
            pso_baseline: None,
            last_pso_count: 0,
            pso_samples: VecDeque::new(),
            last_activity_at: None,
            last_pso_activity_at: None,
            last_in_flight_at: None,
            in_flight_compiles: 0,
            last_frames_presented: 0,
            last_frame_advance_at: None,
            frame_one_seen_at: None,
            startup_over: false,
            burst_base_count: 0,
            burst_base_pso: 0,
        }
    }

    /// Construct with the process-global prepared-PSO counter already baselined.
    ///
    /// Call this when the session is created so PSOs prepared between guest-thread spawn and the
    /// first frame poll count toward this session instead of being folded into the baseline.
    #[must_use]
    pub(crate) const fn with_pso_baseline(pso_created_global: u64) -> Self {
        let mut tracker = Self::new();
        tracker.pso_baseline = Some(pso_created_global);
        tracker
    }

    fn activity_within(&self, now: Instant, window: Duration) -> bool {
        self.last_activity_at
            .is_some_and(|t| now.saturating_duration_since(t) < window)
    }

    fn pso_activity_within(&self, now: Instant, window: Duration) -> bool {
        self.last_pso_activity_at
            .is_some_and(|t| now.saturating_duration_since(t) < window)
    }

    fn frame_advanced_within(&self, now: Instant, window: Duration) -> bool {
        self.last_frame_advance_at
            .is_some_and(|t| now.saturating_duration_since(t) < window)
    }

    fn last_pill_activity_at(&self) -> Option<Instant> {
        match (self.last_activity_at, self.last_in_flight_at) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    fn pill_activity_within(&self, now: Instant, window: Duration) -> bool {
        self.last_pill_activity_at()
            .is_some_and(|t| now.saturating_duration_since(t) < window)
    }

    fn record_pso_sample(&mut self, pso_count: u64, pso_advanced: bool, now: Instant) {
        while let Some(&(ts, _)) = self.pso_samples.front() {
            if now.saturating_duration_since(ts) > PIPELINE_RATE_WINDOW {
                self.pso_samples.pop_front();
            } else {
                break;
            }
        }
        if !pso_advanced && !(self.pso_samples.is_empty() && self.last_activity_at.is_none()) {
            return;
        }
        if let Some(&mut (last_ts, ref mut last_count)) = self.pso_samples.back_mut() {
            if last_ts == now {
                *last_count = (*last_count).max(pso_count);
                return;
            }
            if *last_count == pso_count {
                return;
            }
        }
        self.pso_samples.push_back((now, pso_count));
    }

    /// Prepared PSOs observed this session (delta over the first-poll global baseline).
    #[must_use]
    pub(crate) const fn psos_prepared(&self) -> u64 {
        self.last_pso_count
    }

    /// Rolling guest-PSO preparation throughput (`PSOs/s`) over [`PIPELINE_RATE_WINDOW`].
    #[must_use]
    pub(crate) fn psos_per_sec(&self, now: Instant) -> Option<f64> {
        rolling_pso_rate(&self.pso_samples, now)
    }

    /// Elapsed duration since the most recent pipeline/PSO activity, or `None` if no activity
    /// has been observed yet this session.
    #[must_use]
    pub(crate) fn idle_for(&self, now: Instant) -> Option<Duration> {
        self.last_activity_at
            .map(|t| now.saturating_duration_since(t))
    }

    /// Record `(frames_presented, host pipeline_count, global pso_created_count, in_flight_compiles)`
    /// at every frame count and return `true` while the *startup* compilation burst should keep
    /// the progress screen visible.
    ///
    /// `pso_created_global` is the process-global prepared-PSO counter; the first call seeds its
    /// baseline and only later advancement counts as activity. Combined activity (`last_activity_at`)
    /// is refreshed when either the host pipeline count or the prepared-PSO count advances
    /// (deferred pipelines keep the host count at 0 while PSOs are still being prepared). While
    /// `in_flight_compiles > 0`, the pill stays active at full opacity and burst baselines are
    /// preserved without disturbing `idle_for` (which tracks completed ticks for the startup
    /// screen's slow-shader notice).
    ///
    /// At `frames_presented == 0`, startup stays active until latched off. At
    /// `frames_presented == 1` — or whenever `frames_presented >= 2` has stalled without advancing
    /// within [`STARTUP_PIPELINE_ACTIVITY_WINDOW`] — any recent host/PSO activity, initial grace,
    /// or in-flight compile keeps the startup screen visible so synchronous compiles never flash
    /// a frozen or black frame. Once `frames_presented >= 2` is actively advancing within
    /// [`STARTUP_PIPELINE_ACTIVITY_WINDOW`], only recent guest PSO preparation
    /// (`last_pso_activity_at`) or initial grace keeps the startup screen visible so ongoing
    /// background prewarm hands off to [`Self::compilation_pill`] instead of locking the modal
    /// over the live surface.
    ///
    /// Startup ends (latched) the first time the startup barrier goes idle after the first
    /// presented frame; later bursts are reported through [`Self::compilation_pill`] instead.
    pub(crate) fn update(
        &mut self,
        frames_presented: u64,
        pipeline_count: u64,
        pso_created_global: u64,
        in_flight_compiles: u64,
        now: Instant,
    ) -> bool {
        let baseline = *self.pso_baseline.get_or_insert(pso_created_global);
        let pso_count = pso_created_global.saturating_sub(baseline);
        let host_advanced = pipeline_count > self.last_pipeline_count;
        let pso_advanced = pso_count > self.last_pso_count;
        let was_in_flight = self.in_flight_compiles > 0;
        let is_in_flight = in_flight_compiles > 0;
        self.record_pso_sample(pso_count, pso_advanced, now);
        let burst_active =
            was_in_flight || self.pill_activity_within(now, COMPILATION_PILL_IDLE_GRACE);
        if (host_advanced || pso_advanced || is_in_flight) && !burst_active {
            self.burst_base_count = self.last_pipeline_count;
            self.burst_base_pso = self.last_pso_count;
        }
        if host_advanced {
            self.last_pipeline_count = pipeline_count;
        }
        if pso_advanced {
            self.last_pso_count = pso_count;
            self.last_pso_activity_at = Some(now);
        }
        if host_advanced || pso_advanced {
            self.last_activity_at = Some(now);
        }
        if is_in_flight || was_in_flight {
            self.last_in_flight_at = Some(now);
        }
        self.in_flight_compiles = in_flight_compiles;
        if frames_presented > self.last_frames_presented {
            self.last_frames_presented = frames_presented;
            self.last_frame_advance_at = Some(now);
        }
        if frames_presented == 0 {
            return !self.startup_over;
        }
        if frames_presented >= 1 {
            self.frame_one_seen_at.get_or_insert(now);
        }
        let in_initial_grace = self.last_pipeline_count == 0
            && self.last_pso_count == 0
            && self.frame_one_seen_at.is_some_and(|t| {
                now.saturating_duration_since(t) < STARTUP_PIPELINE_ACTIVITY_WINDOW
            });
        let frames_advancing = frames_presented >= 2
            && self.frame_advanced_within(now, STARTUP_PIPELINE_ACTIVITY_WINDOW);
        let compiling = if frames_advancing {
            let recent_pso = self.pso_activity_within(now, STARTUP_PIPELINE_ACTIVITY_WINDOW);
            recent_pso || in_initial_grace
        } else {
            let recent_activity = self.activity_within(now, STARTUP_PIPELINE_ACTIVITY_WINDOW);
            recent_activity || in_initial_grace || is_in_flight
        };
        if !compiling {
            self.startup_over = true;
        }
        compiling && !self.startup_over
    }

    /// Live in-game pill state, or `None` while idle (before a burst, or once the idle grace
    /// has elapsed with nothing in flight).
    ///
    /// This does not consult the startup latch: the caller suppresses the pill while the startup
    /// screen is visible (see [`compilation_pill_visible`]). That lets a compile burst that is
    /// still advancing after the startup screen hides (first-nonblack capture launches) show the
    /// pill immediately instead of waiting for a 2s idle gap.
    #[must_use]
    pub(crate) fn compilation_pill(&self, now: Instant) -> Option<CompilationPillState> {
        let (active, fade_alpha) = if self.in_flight_compiles > 0 {
            (true, 1.0)
        } else {
            let idle = now.saturating_duration_since(self.last_pill_activity_at()?);
            if idle >= COMPILATION_PILL_IDLE_GRACE {
                return None;
            }
            let fade_start =
                COMPILATION_PILL_IDLE_GRACE.saturating_sub(COMPILATION_PILL_FADE_DURATION);
            (idle <= fade_start, compilation_pill_fade_alpha(idle))
        };
        Some(CompilationPillState {
            created_in_burst: self
                .last_pipeline_count
                .saturating_sub(self.burst_base_count),
            total_created: self.last_pipeline_count,
            psos_prepared_in_burst: self.last_pso_count.saturating_sub(self.burst_base_pso),
            psos_prepared_total: self.last_pso_count,
            active,
            psos_per_sec: self.psos_per_sec(now),
            fade_alpha,
        })
    }
}

/// Return `true` while the startup pipeline/shader-cache progress screen should stay visible.
///
/// - When `capture_first_nonblack` is `true`, stays visible across all-black initial `Present`
///   frames until a non-black frame has been latched by [`nyxia_d3d12::FrameSink`].
/// - Otherwise (zero-readback native startup), stays visible while `frames_presented == 0` or
///   while the startup compilation burst is still advancing, at any frame count. Callers pass
///   [`StartupPipelineTracker::update`], which latches off once startup has settled.
#[must_use]
pub(crate) fn should_show_startup_screen(
    runtime_state: &RuntimeState,
    first_nonblack_seen: bool,
    capture_first_nonblack: bool,
    frames_presented: u64,
    startup_compiling_pipelines: bool,
) -> bool {
    if !matches!(
        runtime_state,
        RuntimeState::Starting | RuntimeState::Running { .. }
    ) {
        return false;
    }
    if capture_first_nonblack {
        !first_nonblack_seen
    } else {
        frames_presented == 0 || startup_compiling_pipelines
    }
}

/// Decide whether the in-game compilation pill is shown.
///
/// Only the pill honours `show_compilation_indicator`; the startup barrier screen is
/// unconditional so disabling the pill can never recreate a blank black startup screen.
#[must_use]
pub(crate) fn compilation_pill_visible(
    show_compilation_indicator: bool,
    startup_screen_visible: bool,
    pill: Option<CompilationPillState>,
) -> bool {
    show_compilation_indicator && !startup_screen_visible && pill.is_some()
}

#[allow(non_snake_case)]
fn TextureOptions_nearest() -> egui::TextureOptions {
    egui::TextureOptions::NEAREST
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startup_screen_stays_visible_until_first_nonblack_frame_while_running() {
        let starting = RuntimeState::Starting;
        let running = RuntimeState::Running {
            adapter_name: "Test GPU".to_string(),
        };
        // Capture-enabled mode preserves ReadbackStartup until first non-black latched.
        assert!(should_show_startup_screen(&starting, false, true, 0, false));
        assert!(should_show_startup_screen(&running, false, true, 5, false));
        assert!(!should_show_startup_screen(&starting, true, true, 1, true));
        assert!(!should_show_startup_screen(&running, true, true, 1, true));
        // Zero-readback mode shows NativeStartup on frame 0 and frame 1 while compiling.
        assert!(should_show_startup_screen(
            &starting, false, false, 0, false
        ));
        assert!(should_show_startup_screen(&running, false, false, 0, false));
        assert!(should_show_startup_screen(&running, false, false, 1, true));
        assert!(!should_show_startup_screen(
            &running, false, false, 1, false
        ));
        // Compilation still advancing past frame 2 keeps the barrier screen (zero readback).
        assert!(should_show_startup_screen(&running, false, false, 2, true));
        assert!(should_show_startup_screen(&running, false, false, 90, true));
        assert!(!should_show_startup_screen(
            &running, false, false, 2, false
        ));
        assert!(!should_show_startup_screen(
            &RuntimeState::Stopped,
            false,
            true,
            0,
            true
        ));
        assert!(!should_show_startup_screen(
            &RuntimeState::Stopped,
            false,
            false,
            0,
            true
        ));
        assert!(!should_show_startup_screen(
            &RuntimeState::Failed("boom".to_string()),
            false,
            true,
            0,
            true
        ));
        assert!(!should_show_startup_screen(
            &RuntimeState::Failed("boom".to_string()),
            false,
            false,
            0,
            true
        ));
    }

    #[test]
    fn startup_pipeline_tracker_keeps_startup_screen_past_frame_two_until_idle() {
        let t0 = Instant::now();
        let ms = Duration::from_millis;
        let mut tracker = StartupPipelineTracker::new();

        // Frame 0 always reports compiling.
        assert!(tracker.update(0, 0, 0, 0, t0));
        // Frame 1 with zero PSOs stays true during the initial 2s grace window.
        assert!(tracker.update(1, 0, 0, 0, t0 + ms(500)));
        // Advancing PSO count refreshes the 2s activity window.
        assert!(tracker.update(1, 42, 42, 0, t0 + ms(1800)));
        // Frame >= 2 keeps recording activity: still startup while guest PSO creation advances.
        assert!(tracker.update(2, 100, 100, 0, t0 + ms(3000)));
        assert!(tracker.update(5, 160, 160, 0, t0 + ms(4500)));
        assert!(tracker.update(5, 160, 160, 0, t0 + ms(6400)));
        // Idle for >= 2s at any frame count clears startup and latches it off.
        assert!(!tracker.update(5, 160, 160, 0, t0 + ms(6500)));
        assert!(!tracker.update(5, 200, 200, 0, t0 + ms(7000)));

        // Frame 1 with no PSOs ever also clears after the 2s grace window.
        let mut idle_tracker = StartupPipelineTracker::new();
        assert!(idle_tracker.update(1, 0, 0, 0, t0));
        assert!(!idle_tracker.update(1, 0, 0, 0, t0 + STARTUP_PIPELINE_ACTIVITY_WINDOW));
        // Initial grace starts at the first poll at frame >= 1, even when frame 1 was skipped
        // between polls (8ms poll vs 16ms presents).
        let mut late = StartupPipelineTracker::new();
        assert!(late.update(2, 0, 0, 0, t0));
        assert!(late.update(2, 0, 0, 0, t0 + ms(1900)));
        assert!(!late.update(2, 0, 0, 0, t0 + STARTUP_PIPELINE_ACTIVITY_WINDOW));
    }

    #[test]
    fn compilation_pill_follows_idle_compiling_fade_hidden_past_frame_two() {
        let t0 = Instant::now();
        let ms = Duration::from_millis;
        let mut tracker = StartupPipelineTracker::new();

        // Startup burst: pill is suppressed by the caller while the startup screen is visible.
        let running = RuntimeState::Running {
            adapter_name: "Test GPU".to_string(),
        };
        assert!(tracker.update(0, 0, 0, 0, t0));
        let startup = tracker.update(1, 10, 0, 0, t0 + ms(100));
        assert!(startup);
        assert!(!compilation_pill_visible(
            true,
            should_show_startup_screen(&running, false, false, 1, startup),
            tracker.compilation_pill(t0 + ms(100))
        ));
        assert!(!tracker.update(3, 10, 0, 0, t0 + ms(100) + COMPILATION_PILL_IDLE_GRACE));
        // Idle after startup: hidden.
        assert_eq!(
            tracker.compilation_pill(t0 + ms(100) + COMPILATION_PILL_IDLE_GRACE),
            None
        );

        // New in-game burst: idle -> compiling.
        let b0 = t0 + ms(10_000);
        assert!(!tracker.update(600, 15, 0, 0, b0));
        assert_eq!(
            tracker.compilation_pill(b0),
            Some(CompilationPillState {
                created_in_burst: 5,
                total_created: 15,
                psos_prepared_in_burst: 0,
                psos_prepared_total: 0,
                active: true,
                psos_per_sec: None,
                fade_alpha: 1.0,
            })
        );
        assert!(!tracker.update(601, 22, 0, 0, b0 + ms(300)));
        let live = tracker.compilation_pill(b0 + ms(300)).expect("live pill");
        assert_eq!((live.created_in_burst, live.total_created), (12, 22));
        assert!(live.active);

        // 2.0s after the last completion: STILL active at full alpha (no 500ms settling flip).
        let still_active = tracker
            .compilation_pill(b0 + ms(2300))
            .expect("pill active at 2s idle");
        assert_eq!(still_active.created_in_burst, 12);
        assert!(still_active.active);
        assert_eq!(still_active.fade_alpha, 1.0);

        // Inside the final 750ms fade tail: fading smoothly, count retained.
        let fade_start = COMPILATION_PILL_IDLE_GRACE - COMPILATION_PILL_FADE_DURATION;
        let fading = tracker
            .compilation_pill(b0 + ms(300) + fade_start + COMPILATION_PILL_FADE_DURATION / 2)
            .expect("fading pill");
        assert_eq!(fading.created_in_burst, 12);
        assert!(!fading.active);
        assert!((fading.fade_alpha - 0.5).abs() < 1e-5);

        // Hidden once the 3.5s grace elapses; no startup screen is re-armed.
        assert_eq!(
            tracker.compilation_pill(b0 + ms(300) + COMPILATION_PILL_IDLE_GRACE),
            None
        );
        assert!(!tracker.update(700, 22, 0, 0, b0 + ms(5000)));
        assert_eq!(tracker.compilation_pill(b0 + ms(5000)), None);

        // A later burst restarts the delta from the current total.
        let b1 = t0 + ms(20_000);
        assert!(!tracker.update(900, 25, 0, 0, b1));
        let second = tracker.compilation_pill(b1).expect("second burst pill");
        assert_eq!((second.created_in_burst, second.total_created), (3, 25));
    }

    #[test]
    fn slow_two_second_compile_and_in_flight_hold_pill_without_strobe_or_burst_reset() {
        let t0 = Instant::now();
        let ms = Duration::from_millis;
        let mut tracker = StartupPipelineTracker::new();

        // Settle past startup first.
        assert!(tracker.update(1, 10, 0, 0, t0));
        let start = t0 + ms(5000);
        assert!(!tracker.update(120, 10, 0, 0, start));
        assert_eq!(tracker.compilation_pill(start), None);

        // Start a burst with 1 host pipeline, then a 2.0s pause before the next completion.
        let b0 = start + ms(5000);
        assert!(!tracker.update(200, 11, 0, 0, b0));
        for elapsed_ms in [500u64, 1000, 1500, 2000] {
            let p = tracker
                .compilation_pill(b0 + ms(elapsed_ms))
                .expect("pill must stay visible across 2s compile");
            assert!(
                p.active,
                "pill must NOT flip out of active state at {elapsed_ms}ms"
            );
            assert_eq!(p.fade_alpha, 1.0);
            assert_eq!((p.created_in_burst, p.total_created), (1, 11));
        }
        // Next completion at +2.0s extends the same burst without resetting burst_base_count.
        assert!(!tracker.update(260, 12, 0, 0, b0 + ms(2000)));
        let p2 = tracker
            .compilation_pill(b0 + ms(2000))
            .expect("extended burst pill");
        assert_eq!((p2.created_in_burst, p2.total_created), (2, 12));
        assert!(p2.active);
        assert_eq!(p2.fade_alpha, 1.0);

        // A long single compile in flight holds the pill active at full alpha well past the 3.5s
        // grace window and preserves burst_base_count when it eventually completes.
        assert!(!tracker.update(261, 12, 0, 1, b0 + ms(2100)));
        let past_grace = b0 + ms(2100) + COMPILATION_PILL_IDLE_GRACE + ms(2500);
        assert!(!tracker.update(400, 12, 0, 1, past_grace));
        let held = tracker
            .compilation_pill(past_grace + ms(1000))
            .expect("in_flight > 0 must hold pill past 3.5s grace");
        assert!(held.active);
        assert_eq!(held.fade_alpha, 1.0);
        assert_eq!((held.created_in_burst, held.total_created), (2, 12));

        // Completion drops in_flight back to 0 without resetting burst_base_count.
        let done = past_grace + ms(1200);
        assert!(!tracker.update(401, 13, 0, 0, done));
        let after_done = tracker
            .compilation_pill(done)
            .expect("post-in-flight completion");
        assert_eq!(
            (after_done.created_in_burst, after_done.total_created),
            (3, 13)
        );
        assert!(after_done.active);
        assert_eq!(after_done.fade_alpha, 1.0);

        // Once completely idle and hidden, a new in-flight compile starts with 0 completed in the
        // new burst (never carrying stale counts from the prior burst).
        let later = done + COMPILATION_PILL_IDLE_GRACE + ms(1000);
        assert_eq!(tracker.compilation_pill(later), None);
        assert!(!tracker.update(600, 13, 0, 1, later));
        let fresh_in_flight = tracker
            .compilation_pill(later)
            .expect("fresh in-flight compile opens pill");
        assert!(fresh_in_flight.active);
        assert_eq!(fresh_in_flight.fade_alpha, 1.0);
        assert_eq!(
            (
                fresh_in_flight.created_in_burst,
                fresh_in_flight.total_created,
                fresh_in_flight.psos_prepared_in_burst,
            ),
            (0, 13, 0)
        );
    }

    #[test]
    fn pso_only_advancement_keeps_startup_screen_past_frame_two_and_drives_pill() {
        let t0 = Instant::now();
        let ms = Duration::from_millis;
        let running = RuntimeState::Running {
            adapter_name: "Test GPU".to_string(),
        };
        let mut tracker = StartupPipelineTracker::new();
        // Deferred pipelines: host count pinned at 0, global PSO counter has a nonzero baseline.
        let base = 5_000;
        assert!(tracker.update(0, 0, base, 0, t0));
        assert!(tracker.update(1, 0, base + 30, 0, t0 + ms(1500)));
        // Past frame 2 the PSO burst alone keeps the startup screen alive.
        for (i, frames) in [2u64, 3, 10, 40].into_iter().enumerate() {
            let at = t0 + ms(3000 + 1500 * i as u64);
            let compiling = tracker.update(frames, 0, base + 60 + 30 * i as u64, 0, at);
            assert!(compiling, "frame {frames} must stay on the startup screen");
            assert!(should_show_startup_screen(
                &running, false, false, frames, compiling
            ));
            assert_eq!(tracker.psos_prepared(), 60 + 30 * i as u64);
        }
        // Startup ends once both counters go idle; the host count never moved.
        let last = t0 + ms(3000 + 1500 * 3);
        assert!(!tracker.update(
            41,
            0,
            base + 150,
            0,
            last + STARTUP_PIPELINE_ACTIVITY_WINDOW
        ));

        // A later PSO-only burst after startup triggers the pill with prepared-PSO counts only.
        let b0 = t0 + ms(20_000);
        assert!(!tracker.update(900, 0, base + 160, 0, b0));
        let pill = tracker.compilation_pill(b0).expect("pso-driven pill");
        assert_eq!(
            (
                pill.psos_prepared_in_burst,
                pill.psos_prepared_total,
                pill.created_in_burst,
                pill.total_created
            ),
            (10, 160, 0, 0)
        );
        assert!(compilation_pill_visible(true, false, Some(pill)));
    }

    #[test]
    fn idle_expiry_hides_startup_screen_and_pill_when_both_counters_stop() {
        let t0 = Instant::now();
        let ms = Duration::from_millis;
        let mut tracker = StartupPipelineTracker::new();
        assert!(tracker.update(1, 3, 100, 0, t0));
        assert!(tracker.update(2, 5, 110, 0, t0 + ms(500)));
        assert!(tracker.update(2, 5, 120, 0, t0 + ms(1000)));
        // Neither counter moves for the startup window: startup latches off.
        let startup_idle = t0 + ms(1000) + STARTUP_PIPELINE_ACTIVITY_WINDOW;
        assert!(!tracker.update(3, 5, 120, 0, startup_idle));
        // Once the full 3.5s pill idle grace elapses, the pill hides too.
        let pill_idle = t0 + ms(1000) + COMPILATION_PILL_IDLE_GRACE;
        assert!(!tracker.update(3, 5, 120, 0, pill_idle));
        assert_eq!(tracker.compilation_pill(pill_idle), None);
        // Further polls with no advancement never re-arm either surface.
        assert!(!tracker.update(4, 5, 120, 0, pill_idle + ms(5000)));
        assert_eq!(tracker.compilation_pill(pill_idle + ms(5000)), None);
    }

    #[test]
    fn nonzero_first_poll_global_baseline_does_not_false_trigger() {
        let t0 = Instant::now();
        let ms = Duration::from_millis;
        // Second launch in the same process: global counter already at 12_345 at first poll.
        let mut tracker = StartupPipelineTracker::new();
        assert!(tracker.update(0, 0, 12_345, 0, t0));
        assert_eq!(tracker.psos_prepared(), 0);
        assert_eq!(tracker.compilation_pill(t0), None);
        assert!(tracker.update(1, 0, 12_345, 0, t0 + ms(100)));
        // Initial grace elapses with no real creations: startup over, pill never shown.
        assert!(!tracker.update(
            1,
            0,
            12_345,
            0,
            t0 + STARTUP_PIPELINE_ACTIVITY_WINDOW + ms(100)
        ));
        assert_eq!(
            tracker.compilation_pill(t0 + STARTUP_PIPELINE_ACTIVITY_WINDOW + ms(100)),
            None
        );
        assert_eq!(tracker.psos_prepared(), 0);
        // Seeding at a first poll with frames >= 1 behaves identically.
        let mut late = StartupPipelineTracker::new();
        assert!(late.update(2, 0, 777, 0, t0));
        assert!(!late.update(2, 0, 777, 0, t0 + STARTUP_PIPELINE_ACTIVITY_WINDOW));
        assert_eq!(
            late.compilation_pill(t0 + STARTUP_PIPELINE_ACTIVITY_WINDOW),
            None
        );
        // Real advancement is reported as a session delta.
        assert!(!late.update(2, 0, 780, 0, t0 + STARTUP_PIPELINE_ACTIVITY_WINDOW + ms(10)));
        let pill = late
            .compilation_pill(t0 + STARTUP_PIPELINE_ACTIVITY_WINDOW + ms(10))
            .expect("delta pill");
        assert_eq!(
            (pill.psos_prepared_in_burst, pill.psos_prepared_total),
            (3, 3)
        );
    }

    #[test]
    fn construction_time_baseline_counts_psos_created_before_first_poll() {
        let t0 = Instant::now();
        let ms = Duration::from_millis;
        // Global counter was 900 at session creation; 40 PSOs were prepared before the first poll.
        let mut tracker = StartupPipelineTracker::with_pso_baseline(900);
        assert!(tracker.update(0, 0, 940, 0, t0));
        assert_eq!(tracker.psos_prepared(), 40);
        assert!(tracker.update(1, 0, 940, 0, t0 + ms(1500)));
        let pill = tracker.compilation_pill(t0 + ms(1400)).expect("early psos");
        assert_eq!(pill.psos_prepared_total, 40);
        // A baseline equal to the first poll behaves like the lazily seeded tracker.
        let mut quiet = StartupPipelineTracker::with_pso_baseline(940);
        assert!(quiet.update(1, 0, 940, 0, t0));
        assert!(!quiet.update(1, 0, 940, 0, t0 + STARTUP_PIPELINE_ACTIVITY_WINDOW));
        assert_eq!(
            quiet.compilation_pill(t0 + STARTUP_PIPELINE_ACTIVITY_WINDOW),
            None
        );
    }

    #[test]
    fn host_only_advancement_still_refreshes_activity_with_pso_pinned() {
        let t0 = Instant::now();
        let ms = Duration::from_millis;
        let mut tracker = StartupPipelineTracker::new();
        assert!(tracker.update(0, 0, 50, 0, t0));
        // Frame 1: host-only advancement still holds the startup screen and refreshes activity.
        assert!(tracker.update(1, 7, 50, 0, t0 + ms(1500)));
        assert_eq!(tracker.idle_for(t0 + ms(1500)), Some(Duration::ZERO));
        // Frame >= 2: host-only advancement with guest PSOs pinned latches startup off and hands
        // off immediately to the in-game compilation pill while still refreshing activity.
        assert!(!tracker.update(3, 9, 50, 0, t0 + ms(2500)));
        assert_eq!(tracker.idle_for(t0 + ms(2500)), Some(Duration::ZERO));
        let pill = tracker.compilation_pill(t0 + ms(2500)).expect("host pill");
        assert!(pill.active);
        assert_eq!(pill.fade_alpha, 1.0);
        assert_eq!(
            (
                pill.created_in_burst,
                pill.total_created,
                pill.psos_prepared_in_burst,
                pill.psos_prepared_total
            ),
            (9, 9, 0, 0)
        );
        assert!(compilation_pill_visible(true, false, Some(pill)));
        // Once the full pill idle grace elapses with no more host work, the pill clears too.
        let pill_idle = t0 + ms(2500) + COMPILATION_PILL_IDLE_GRACE;
        assert!(!tracker.update(3, 9, 50, 0, pill_idle));
        assert_eq!(tracker.compilation_pill(pill_idle), None);
    }

    #[test]
    fn compilation_pill_shows_during_post_nonblack_burst_on_capture_launch() {
        let t0 = Instant::now();
        let running = RuntimeState::Running {
            adapter_name: "Test GPU".to_string(),
        };
        let mut tracker = StartupPipelineTracker::with_pso_baseline(0);
        // Capture launch: startup screen is held until the first non-black frame is latched.
        let compiling = tracker.update(3, 20, 20, 0, t0);
        assert!(compiling);
        let pill = tracker.compilation_pill(t0);
        assert!(should_show_startup_screen(
            &running, false, true, 3, compiling
        ));
        assert!(!compilation_pill_visible(true, true, pill));
        // First non-black frame lands while the burst is still advancing (no idle gap yet):
        // the startup screen hides and the pill takes over immediately.
        let t1 = t0 + Duration::from_millis(400);
        let compiling = tracker.update(4, 35, 35, 0, t1);
        let startup_visible = should_show_startup_screen(&running, true, true, 4, compiling);
        assert!(!startup_visible);
        let pill = tracker.compilation_pill(t1);
        assert!(compilation_pill_visible(true, startup_visible, pill));
        assert_eq!(pill.map(|p| p.total_created), Some(35));
    }

    #[test]
    fn compilation_pill_is_suppressed_when_disabled_but_startup_screen_stays() {
        let t0 = Instant::now();
        let ms = Duration::from_millis;
        let running = RuntimeState::Running {
            adapter_name: "Test GPU".to_string(),
        };
        let mut tracker = StartupPipelineTracker::new();
        // Frame 1: host-only activity still holds the startup screen regardless of pill toggle.
        let startup_f1 = tracker.update(1, 5, 0, 0, t0);
        assert!(startup_f1);
        assert!(should_show_startup_screen(
            &running, false, false, 1, startup_f1
        ));
        assert!(!compilation_pill_visible(
            false,
            startup_f1,
            tracker.compilation_pill(t0)
        ));
        assert!(!compilation_pill_visible(
            true,
            startup_f1,
            tracker.compilation_pill(t0)
        ));

        // Frame >= 2 with host-only activity (no guest PSO advance): startup latches off and
        // hands off to the pill (visible when enabled, suppressed when disabled).
        let t1 = t0 + ms(100);
        let startup_f2 = tracker.update(2, 7, 0, 0, t1);
        assert!(!startup_f2);
        assert!(!should_show_startup_screen(
            &running, false, false, 2, startup_f2
        ));
        let handoff_pill = tracker.compilation_pill(t1);
        assert!(handoff_pill.is_some());
        assert!(compilation_pill_visible(true, false, handoff_pill));
        assert!(!compilation_pill_visible(false, false, handoff_pill));

        // After settling: a later host burst still respects the pill toggle.
        let later = t0 + Duration::from_secs(5);
        assert!(!tracker.update(300, 7, 0, 0, later));
        assert!(!tracker.update(300, 9, 0, 0, later + ms(10)));
        let pill = tracker.compilation_pill(later + ms(10));
        assert!(pill.is_some());
        assert!(compilation_pill_visible(true, false, pill));
        assert!(!compilation_pill_visible(false, false, pill));
        // Startup screen stays active during a startup burst whatever the toggle says.
        assert!(should_show_startup_screen(
            &running, false, false, 300, true
        ));
    }

    #[test]
    fn frame_one_in_flight_compile_holds_startup_screen_without_recent_pso_advance() {
        let t0 = Instant::now();
        let ms = Duration::from_millis;
        let running = RuntimeState::Running {
            adapter_name: "Test GPU".to_string(),
        };
        let mut tracker = StartupPipelineTracker::new();
        assert!(tracker.update(0, 0, 100, 0, t0));
        assert!(tracker.update(1, 0, 110, 0, t0 + ms(100)));

        // Past the 2s PSO activity window while still on frame 1 with a synchronous compile in
        // flight: startup screen stays visible so the initial black frame never flashes through.
        let t_late = t0 + ms(100) + STARTUP_PIPELINE_ACTIVITY_WINDOW + ms(500);
        let compiling = tracker.update(1, 0, 110, 1, t_late);
        assert!(compiling);
        assert!(should_show_startup_screen(
            &running, false, false, 1, compiling
        ));
        assert!(tracker.update(1, 0, 110, 2, t_late + ms(5000)));

        // Once the in-flight compile completes with no recent activity, frame 1 clears startup.
        assert!(!tracker.update(1, 0, 110, 0, t_late + ms(5100)));
    }

    #[test]
    fn frame_two_plus_background_prewarm_latches_startup_and_hands_off_to_pill() {
        let t0 = Instant::now();
        let ms = Duration::from_millis;
        let running = RuntimeState::Running {
            adapter_name: "Test GPU".to_string(),
        };
        let mut tracker = StartupPipelineTracker::new();
        assert!(tracker.update(0, 0, 1000, 0, t0));
        assert!(tracker.update(1, 5, 1050, 2, t0 + ms(500)));
        assert!(tracker.update(2, 12, 1100, 4, t0 + ms(1500)));

        // Guest PSO creation settles at 1100 while frames advance and background prewarm keeps
        // compiling host pipelines in flight. Within the 2s settle window, startup stays up.
        assert!(tracker.update(30, 25, 1100, 4, t0 + ms(3400)));

        // Once STARTUP_PIPELINE_ACTIVITY_WINDOW elapses since the last guest PSO advance,
        // startup_over latches true and the calm bottom-left pill takes over on the same tick.
        let handoff = t0 + ms(1500) + STARTUP_PIPELINE_ACTIVITY_WINDOW;
        let compiling = tracker.update(60, 40, 1100, 4, handoff);
        assert!(!compiling);
        let startup_visible = should_show_startup_screen(&running, false, false, 60, compiling);
        assert!(!startup_visible);
        let pill = tracker
            .compilation_pill(handoff)
            .expect("same-tick handoff pill");
        assert!(pill.active);
        assert_eq!(pill.fade_alpha, 1.0);
        assert_eq!(
            (
                pill.created_in_burst,
                pill.total_created,
                pill.psos_prepared_in_burst,
                pill.psos_prepared_total,
            ),
            (40, 40, 100, 100)
        );
        assert!(compilation_pill_visible(true, startup_visible, Some(pill)));

        // Startup stays latched off permanently even if later guest PSOs arrive.
        let later = handoff + ms(500);
        assert!(!tracker.update(90, 55, 1120, 3, later));
        let continued = tracker
            .compilation_pill(later)
            .expect("pill continues seamlessly");
        assert!(continued.active);
        assert_eq!(continued.fade_alpha, 1.0);
        assert_eq!(
            (continued.total_created, continued.psos_prepared_total),
            (55, 120)
        );
    }

    #[test]
    fn frame_two_plus_active_pso_creation_keeps_startup_screen_until_settled() {
        let t0 = Instant::now();
        let ms = Duration::from_millis;
        let running = RuntimeState::Running {
            adapter_name: "Test GPU".to_string(),
        };
        let mut tracker = StartupPipelineTracker::new();
        assert!(tracker.update(0, 0, 500, 0, t0));
        assert!(tracker.update(1, 10, 550, 2, t0 + ms(500)));

        // While guest PSO creation continues advancing past frame 2, startup stays visible.
        assert!(tracker.update(2, 10, 600, 0, t0 + ms(1500)));
        assert!(tracker.update(15, 20, 650, 2, t0 + ms(3000)));
        assert!(tracker.update(45, 20, 700, 0, t0 + ms(4500)));
        let still_within = tracker.update(120, 20, 700, 0, t0 + ms(6400));
        assert!(still_within);
        let startup_visible = should_show_startup_screen(&running, false, false, 120, still_within);
        assert!(startup_visible);
        assert!(!compilation_pill_visible(
            true,
            startup_visible,
            tracker.compilation_pill(t0 + ms(6400))
        ));

        // Once guest PSO creation settles past STARTUP_PIPELINE_ACTIVITY_WINDOW, startup clears.
        let settled = t0 + ms(4500) + STARTUP_PIPELINE_ACTIVITY_WINDOW;
        let compiling = tracker.update(121, 20, 700, 0, settled);
        assert!(!compiling);
        assert!(!should_show_startup_screen(
            &running, false, false, 121, compiling
        ));
    }

    #[test]
    fn frame_two_plus_stalled_in_flight_compile_holds_startup_until_frames_resume() {
        let t0 = Instant::now();
        let ms = Duration::from_millis;
        let running = RuntimeState::Running {
            adapter_name: "Test GPU".to_string(),
        };

        // Case (a): Frame 2 arrives with the last PSO advance, then stalls across and well past
        // STARTUP_PIPELINE_ACTIVITY_WINDOW while a long synchronous compile stays in flight.
        let mut tracker = StartupPipelineTracker::new();
        assert!(tracker.update(0, 0, 1000, 0, t0));
        assert!(tracker.update(1, 0, 1050, 0, t0 + ms(100)));
        let t_stall = t0 + ms(500);
        assert!(tracker.update(2, 5, 1100, 1, t_stall));

        // Verify zero 1-tick gap across the exact window boundary and throughout the stall.
        for delta in [
            ms(1500),
            STARTUP_PIPELINE_ACTIVITY_WINDOW - ms(1),
            STARTUP_PIPELINE_ACTIVITY_WINDOW,
            STARTUP_PIPELINE_ACTIVITY_WINDOW + ms(1),
            ms(5000),
        ] {
            let now = t_stall + delta;
            let compiling = tracker.update(2, 5, 1100, 1, now);
            assert!(
                compiling,
                "stalled frame 2 with in-flight compile must hold startup at +{delta:?}"
            );
            assert!(should_show_startup_screen(
                &running, false, false, 2, compiling
            ));
        }

        // Once frames resume advancing while guest PSOs remain quiet and prewarm stays in flight,
        // startup_over latches true and hands off immediately to the active full-opacity pill.
        let t_resume = t_stall + ms(5500);
        let compiling = tracker.update(3, 12, 1100, 2, t_resume);
        assert!(!compiling);
        let startup_visible = should_show_startup_screen(&running, false, false, 3, compiling);
        assert!(!startup_visible);
        let pill = tracker
            .compilation_pill(t_resume)
            .expect("pill takes over when frames resume");
        assert!(pill.active);
        assert_eq!(pill.fade_alpha, 1.0);
        assert_eq!(
            (
                pill.created_in_burst,
                pill.total_created,
                pill.psos_prepared_in_burst,
                pill.psos_prepared_total,
            ),
            (12, 12, 100, 100)
        );
        assert!(compilation_pill_visible(true, startup_visible, Some(pill)));

        // Case (b): Frame 2 arrives at t0 with PSO at t0, stays frozen at 2 through +2.0s with
        // in_flight > 0, then advances to frame 3 at +2.5s while PSO stays quiet and in_flight > 0.
        let mut quick = StartupPipelineTracker::with_pso_baseline(0);
        assert!(quick.update(2, 0, 10, 1, t0));
        assert!(quick.update(2, 0, 10, 1, t0 + ms(1500)));
        assert!(quick.update(2, 0, 10, 1, t0 + STARTUP_PIPELINE_ACTIVITY_WINDOW));
        let handoff_at = t0 + ms(2500);
        let compiling = quick.update(3, 4, 10, 1, handoff_at);
        assert!(!compiling);
        let handoff_pill = quick
            .compilation_pill(handoff_at)
            .expect("immediate handoff pill on frame 3");
        assert!(handoff_pill.active);
        assert_eq!(handoff_pill.fade_alpha, 1.0);
        assert!(compilation_pill_visible(true, false, Some(handoff_pill)));
    }

    #[test]
    fn rolling_pso_rate_guards_zero_and_tiny_dt_and_prunes_window() {
        let t0 = Instant::now();
        let ms = Duration::from_millis;

        // Empty and single-sample deques return None.
        let mut samples = VecDeque::new();
        assert_eq!(rolling_pso_rate(&samples, t0), None);
        samples.push_back((t0, 10));
        assert_eq!(rolling_pso_rate(&samples, t0), None);

        // Zero elapsed dt and sub-threshold dt are guarded.
        samples.push_back((t0, 20));
        assert_eq!(rolling_pso_rate(&samples, t0), None);
        let tiny = VecDeque::from([(t0, 0), (t0 + ms(50), 20)]);
        assert_eq!(rolling_pso_rate(&tiny, t0 + ms(50)), None);

        // Zero progress across a valid interval returns None.
        let flat = VecDeque::from([(t0, 20), (t0 + ms(1000), 20)]);
        assert_eq!(rolling_pso_rate(&flat, t0 + ms(1000)), None);

        // Valid interval computes exact PSOs/s.
        let steady = VecDeque::from([(t0, 0), (t0 + ms(500), 25)]);
        let rate = rolling_pso_rate(&steady, t0 + ms(500)).expect("steady rate");
        assert!((rate - 50.0).abs() < 1e-6);

        // Samples older than PIPELINE_RATE_WINDOW (3s) are ignored.
        let sliding = VecDeque::from([(t0, 0), (t0 + ms(1000), 40), (t0 + ms(4000), 200)]);
        let pruned_rate = rolling_pso_rate(&sliding, t0 + ms(4000)).expect("pruned rate");
        assert!((pruned_rate - (160.0 / 3.0)).abs() < 1e-6);

        // Fully expired window returns None.
        assert_eq!(rolling_pso_rate(&steady, t0 + ms(4000)), None);
        // Non-monotonic timestamp before samples returns None safely.
        assert_eq!(rolling_pso_rate(&sliding, t0), None);
    }

    #[test]
    fn startup_pipeline_tracker_reports_rolling_rate_and_idle_for() {
        let t0 = Instant::now();
        let ms = Duration::from_millis;
        let mut tracker = StartupPipelineTracker::new();

        // Before any activity: no idle duration and no throughput.
        assert_eq!(tracker.idle_for(t0), None);
        assert_eq!(tracker.psos_per_sec(t0), None);

        assert!(tracker.update(0, 0, 100, 0, t0));
        assert_eq!(tracker.idle_for(t0), None);
        assert_eq!(tracker.psos_per_sec(t0), None);

        // Advance 40 PSOs in 1s -> 40.0 PSOs/s, idle = 0.
        assert!(tracker.update(0, 0, 140, 0, t0 + ms(1000)));
        assert_eq!(tracker.idle_for(t0 + ms(1000)), Some(Duration::ZERO));
        let r1 = tracker.psos_per_sec(t0 + ms(1000)).expect("rate at 1s");
        assert!((r1 - 40.0).abs() < 1e-6);

        // Advance 160 more PSOs by 4s -> t0 sample pruned (>3s old), window is [1s..4s] = 160 / 3s.
        assert!(tracker.update(0, 0, 300, 0, t0 + ms(4000)));
        let r2 = tracker.psos_per_sec(t0 + ms(4000)).expect("rate at 4s");
        assert!((r2 - (160.0 / 3.0)).abs() < 1e-6);

        // Go idle for 3.5s: idle_for reflects stall duration and stale rate drops to None.
        assert!(tracker.update(0, 0, 300, 0, t0 + ms(7500)));
        assert_eq!(tracker.idle_for(t0 + ms(7500)), Some(ms(3500)));
        assert_eq!(tracker.psos_per_sec(t0 + ms(7500)), None);
    }

    #[test]
    fn compilation_pill_fade_alpha_hits_exact_boundaries() {
        let ms = Duration::from_millis;
        assert_eq!(COMPILATION_PILL_IDLE_GRACE, ms(3500));
        assert_eq!(COMPILATION_PILL_FADE_DURATION, ms(750));
        let fade_start = COMPILATION_PILL_IDLE_GRACE - COMPILATION_PILL_FADE_DURATION;

        // Pure helper boundaries: active, pre-fade, fade start, quarter/mid/three-quarter fade, end.
        assert_eq!(compilation_pill_fade_alpha(Duration::ZERO), 1.0);
        assert_eq!(compilation_pill_fade_alpha(ms(2000)), 1.0);
        assert_eq!(compilation_pill_fade_alpha(fade_start), 1.0);
        let q1 = compilation_pill_fade_alpha(fade_start + ms(187));
        let mid = compilation_pill_fade_alpha(fade_start + COMPILATION_PILL_FADE_DURATION / 2);
        let q3 = compilation_pill_fade_alpha(COMPILATION_PILL_IDLE_GRACE - ms(187));
        assert!(q1 > mid && mid > q3 && q3 > 0.0);
        assert!((mid - 0.5).abs() < 1e-5);
        assert_eq!(
            compilation_pill_fade_alpha(COMPILATION_PILL_IDLE_GRACE),
            0.0
        );
        assert_eq!(
            compilation_pill_fade_alpha(COMPILATION_PILL_IDLE_GRACE + ms(500)),
            0.0
        );

        // Tracker integration across active -> fade start -> mid-fade -> hidden over 750ms.
        let t0 = Instant::now();
        let mut tracker = StartupPipelineTracker::new();
        assert!(tracker.update(0, 0, 0, 0, t0));
        assert!(tracker.update(1, 0, 20, 0, t0 + ms(500)));
        let active = tracker.compilation_pill(t0 + ms(500)).expect("active pill");
        assert!(active.active);
        assert_eq!(active.fade_alpha, 1.0);
        assert!((active.psos_per_sec.expect("active rate") - 40.0).abs() < 1e-6);

        let at_fade_start = tracker
            .compilation_pill(t0 + ms(500) + fade_start)
            .expect("pre-fade pill");
        assert!(at_fade_start.active);
        assert_eq!(at_fade_start.fade_alpha, 1.0);

        let mid_fade = tracker
            .compilation_pill(t0 + ms(500) + fade_start + COMPILATION_PILL_FADE_DURATION / 2)
            .expect("mid-fade pill");
        assert!(!mid_fade.active);
        assert!((mid_fade.fade_alpha - 0.5).abs() < 1e-5);

        let late_fade = tracker
            .compilation_pill(t0 + ms(500) + COMPILATION_PILL_IDLE_GRACE - ms(150))
            .expect("late-fade pill");
        assert!(!late_fade.active);
        assert!(late_fade.fade_alpha < mid_fade.fade_alpha && late_fade.fade_alpha > 0.0);

        assert_eq!(
            tracker.compilation_pill(t0 + ms(500) + COMPILATION_PILL_IDLE_GRACE),
            None
        );
    }

    #[test]
    fn aspect_letterbox_preserves_ratio_and_centers_with_black_bars() {
        // 16:9 frame inside 4:3 window -> pillarboxed horizontally? Wait: 16:9 inside 1000x1000 -> letterboxed top/bottom
        let avail = Rect::from_min_size(Pos2::ZERO, Vec2::new(1000.0, 1000.0));
        let dst = compute_aspect_letterbox_rect(avail, Vec2::new(1280.0, 720.0), true);
        assert!((dst.width() - 1000.0).abs() < 0.01);
        assert!((dst.height() - 562.5).abs() < 0.01);
        assert!((dst.center().x - 500.0).abs() < 0.01);
        assert!((dst.center().y - 500.0).abs() < 0.01);

        // 4:3 frame inside 1920x1080 window -> pillarboxed left/right
        let wide = Rect::from_min_size(Pos2::ZERO, Vec2::new(1920.0, 1080.0));
        let dst2 = compute_aspect_letterbox_rect(wide, Vec2::new(640.0, 480.0), true);
        assert!((dst2.height() - 1080.0).abs() < 0.01);
        assert!((dst2.width() - 1440.0).abs() < 0.01);
        assert!((dst2.left() - 240.0).abs() < 0.01);

        // preserve_aspect = false stretches to fill
        let stretched = compute_aspect_letterbox_rect(wide, Vec2::new(640.0, 480.0), false);
        assert_eq!(stretched, wide);

        // Zero frame size safely returns avail
        assert_eq!(compute_aspect_letterbox_rect(wide, Vec2::ZERO, true), wide);
    }

    #[test]
    fn screenshot_filename_and_utc_conversion_are_deterministic() {
        assert_eq!(
            format_screenshot_filename(0, 0),
            "nyxia_19700101_000000.png"
        );
        assert_eq!(
            format_screenshot_filename(1_700_000_000, 0),
            "nyxia_20231114_221320.png"
        );
        assert_eq!(
            format_screenshot_filename(1_700_000_000, 2),
            "nyxia_20231114_221320_2.png"
        );
    }

    #[test]
    fn save_frame_screenshot_atomic_writes_valid_png_and_avoids_overwrite() {
        let dir =
            std::env::temp_dir().join(format!("nyxia-screenshot-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let frame = PresentedFrame {
            frame_index: 1,
            width: 4,
            height: 4,
            elapsed_ms: 0.0,
            rgba8: vec![255u8; 4 * 4 * 4],
        };
        let mut seq = 0;
        let p1 = save_frame_screenshot_atomic(&dir, &frame, &mut seq).expect("first screenshot");
        let p2 = save_frame_screenshot_atomic(&dir, &frame, &mut seq).expect("second screenshot");
        assert_ne!(p1, p2);
        let bytes = std::fs::read(&p1).expect("read png");
        assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resolve_screenshots_dir_honors_override_and_portable_default() {
        let custom = Path::new("custom_shots");
        assert_eq!(resolve_screenshots_dir(Some(custom)), custom);
        let default = resolve_screenshots_dir(None);
        assert_eq!(
            default.file_name().and_then(|s| s.to_str()),
            Some("screenshots")
        );
    }

    #[test]
    fn keyboard_to_gamepad_maps_buttons_triggers_and_sticks() {
        fn state_with_keys(keys: &[Key], modifiers: egui::Modifiers) -> GamepadState {
            let mut input = egui::InputState::default();
            input.modifiers = modifiers;
            input.keys_down = keys.iter().copied().collect();
            keyboard_to_gamepad_state(&input)
        }

        // Idle keyboard returns connected neutral state.
        let idle = state_with_keys(&[], egui::Modifiers::NONE);
        assert!(idle.connected);
        assert_eq!(idle.buttons, 0);
        assert_eq!(idle.left_trigger, 0);
        assert_eq!(idle.right_trigger, 0);
        assert_eq!(
            (idle.thumb_lx, idle.thumb_ly, idle.thumb_rx, idle.thumb_ry),
            (0, 0, 0, 0)
        );

        // Digital buttons
        for (key, expected) in [
            (Key::Space, BTN_A),
            (Key::Enter, BTN_A),
            (Key::Backspace, BTN_B),
            (Key::X, BTN_X),
            (Key::Y, BTN_Y),
            (Key::Escape, BTN_START),
            (Key::Tab, BTN_BACK),
            (Key::ArrowUp, BTN_DPAD_UP),
            (Key::ArrowDown, BTN_DPAD_DOWN),
            (Key::ArrowLeft, BTN_DPAD_LEFT),
            (Key::ArrowRight, BTN_DPAD_RIGHT),
            (Key::Q, BTN_LEFT_SHOULDER),
            (Key::E, BTN_RIGHT_SHOULDER),
            (Key::F, BTN_LEFT_THUMB),
            (Key::H, BTN_RIGHT_THUMB),
        ] {
            let s = state_with_keys(&[key], egui::Modifiers::NONE);
            assert_eq!(s.buttons, expected, "unexpected mapping for {key:?}");
        }

        // Triggers
        assert_eq!(
            state_with_keys(&[Key::Z], egui::Modifiers::NONE).left_trigger,
            255
        );
        assert_eq!(
            state_with_keys(&[Key::C], egui::Modifiers::NONE).right_trigger,
            255
        );

        // Left stick axes and opposing-key cancellation
        assert_eq!(
            state_with_keys(&[Key::W], egui::Modifiers::NONE).thumb_ly,
            32_767
        );
        assert_eq!(
            state_with_keys(&[Key::S], egui::Modifiers::NONE).thumb_ly,
            -32_767
        );
        assert_eq!(
            state_with_keys(&[Key::W, Key::S], egui::Modifiers::NONE).thumb_ly,
            0
        );
        assert_eq!(
            state_with_keys(&[Key::D], egui::Modifiers::NONE).thumb_lx,
            32_767
        );
        assert_eq!(
            state_with_keys(&[Key::A], egui::Modifiers::NONE).thumb_lx,
            -32_767
        );
        assert_eq!(
            state_with_keys(&[Key::A, Key::D], egui::Modifiers::NONE).thumb_lx,
            0
        );

        // Right stick axes and opposing-key cancellation
        assert_eq!(
            state_with_keys(&[Key::I], egui::Modifiers::NONE).thumb_ry,
            32_767
        );
        assert_eq!(
            state_with_keys(&[Key::K], egui::Modifiers::NONE).thumb_ry,
            -32_767
        );
        assert_eq!(
            state_with_keys(&[Key::I, Key::K], egui::Modifiers::NONE).thumb_ry,
            0
        );
        assert_eq!(
            state_with_keys(&[Key::L], egui::Modifiers::NONE).thumb_rx,
            32_767
        );
        assert_eq!(
            state_with_keys(&[Key::J], egui::Modifiers::NONE).thumb_rx,
            -32_767
        );
        assert_eq!(
            state_with_keys(&[Key::J, Key::L], egui::Modifiers::NONE).thumb_rx,
            0
        );

        // Hotkey guards: Shift+Tab does not press View, Alt+Enter does not press A.
        assert_eq!(
            state_with_keys(&[Key::Tab], egui::Modifiers::SHIFT).buttons,
            0
        );
        assert_eq!(
            state_with_keys(&[Key::Enter], egui::Modifiers::ALT).buttons,
            0
        );
        // Reserved function keys never press gamepad buttons.
        assert_eq!(
            state_with_keys(&[Key::F3, Key::F11, Key::F12], egui::Modifiers::NONE).buttons,
            0
        );
    }

    #[test]
    fn hotkey_suppression_prevents_leak_until_key_released() {
        fn input_with(keys: &[Key], modifiers: egui::Modifiers) -> egui::InputState {
            let mut input = egui::InputState::default();
            input.modifiers = modifiers;
            input.keys_down = keys.iter().copied().collect();
            input
        }

        // Frame 1: Escape closes overlay -> latch Escape.
        let mut suppressed = SuppressedHotkeyKeys::default();
        let f1 = input_with(&[Key::Escape], egui::Modifiers::NONE);
        suppressed.release_inactive(&f1);
        suppressed.latch_from_transition(&f1, false, true, false, true);
        assert!(suppressed.escape);

        // Frame 2: Overlay is now closed, Escape is STILL held -> Start must NOT fire.
        let default_map = InputMapping::default();
        let f2 = input_with(&[Key::Escape], egui::Modifiers::NONE);
        suppressed.release_inactive(&f2);
        assert!(suppressed.escape);
        assert_eq!(
            keyboard_to_gamepad_state_suppressed(&f2, &default_map, suppressed).buttons,
            0
        );

        // Frame 3: Escape is released -> latch clears.
        let f3 = input_with(&[], egui::Modifiers::NONE);
        suppressed.release_inactive(&f3);
        assert!(!suppressed.escape);

        // Frame 4: Fresh Escape press -> Start now fires normally.
        let f4 = input_with(&[Key::Escape], egui::Modifiers::NONE);
        suppressed.release_inactive(&f4);
        assert_eq!(
            keyboard_to_gamepad_state_suppressed(&f4, &default_map, suppressed).buttons,
            BTN_START
        );

        // Shift+Tab close -> Shift released while Tab stays held -> View must NOT leak.
        let mut suppressed_tab = SuppressedHotkeyKeys::default();
        let t1 = input_with(&[Key::Tab], egui::Modifiers::SHIFT);
        suppressed_tab.latch_from_transition(&t1, true, false, false, true);
        let t2 = input_with(&[Key::Tab], egui::Modifiers::NONE);
        suppressed_tab.release_inactive(&t2);
        assert_eq!(
            keyboard_to_gamepad_state_suppressed(&t2, &default_map, suppressed_tab).buttons,
            0
        );
        let t3 = input_with(&[], egui::Modifiers::NONE);
        suppressed_tab.release_inactive(&t3);
        let t4 = input_with(&[Key::Tab], egui::Modifiers::NONE);
        assert_eq!(
            keyboard_to_gamepad_state_suppressed(&t4, &default_map, suppressed_tab).buttons,
            BTN_BACK
        );

        // Alt+Enter -> Alt released while Enter stays held -> Enter does not press A,
        // but Space still presses A.
        let mut suppressed_enter = SuppressedHotkeyKeys::default();
        let e1 = input_with(&[Key::Enter], egui::Modifiers::ALT);
        suppressed_enter.latch_from_transition(&e1, false, false, true, false);
        let e2 = input_with(&[Key::Enter], egui::Modifiers::NONE);
        suppressed_enter.release_inactive(&e2);
        assert_eq!(
            keyboard_to_gamepad_state_suppressed(&e2, &default_map, suppressed_enter).buttons,
            0
        );
        let e2_with_space = input_with(&[Key::Enter, Key::Space], egui::Modifiers::NONE);
        suppressed_enter.release_inactive(&e2_with_space);
        assert_eq!(
            keyboard_to_gamepad_state_suppressed(&e2_with_space, &default_map, suppressed_enter)
                .buttons,
            BTN_A
        );
        let e3 = input_with(&[], egui::Modifiers::NONE);
        suppressed_enter.release_inactive(&e3);
        let e4 = input_with(&[Key::Enter], egui::Modifiers::NONE);
        assert_eq!(
            keyboard_to_gamepad_state_suppressed(&e4, &default_map, suppressed_enter).buttons,
            BTN_A
        );

        // Hotkey guards still apply when Tab/Enter/Escape are rebound to other buttons.
        let mut custom = InputMapping::pc_action();
        custom.rebind_slot(crate::input_mapping::ControlSlot::B, BindableKey::Escape);
        custom.rebind_slot(crate::input_mapping::ControlSlot::X, BindableKey::Tab);
        custom.rebind_slot(crate::input_mapping::ControlSlot::Y, BindableKey::Enter);

        let guard_esc = input_with(&[Key::Escape], egui::Modifiers::NONE);
        assert_eq!(
            keyboard_to_gamepad_state_suppressed(
                &guard_esc,
                &custom,
                SuppressedHotkeyKeys {
                    escape: true,
                    ..Default::default()
                },
            )
            .buttons,
            0
        );
        assert_eq!(
            keyboard_to_gamepad_state_suppressed(
                &guard_esc,
                &custom,
                SuppressedHotkeyKeys::default(),
            )
            .buttons,
            BTN_B
        );
        let guard_tab = input_with(&[Key::Tab], egui::Modifiers::SHIFT);
        assert_eq!(
            keyboard_to_gamepad_state_suppressed(
                &guard_tab,
                &custom,
                SuppressedHotkeyKeys::default(),
            )
            .buttons,
            0
        );
        let guard_enter = input_with(&[Key::Enter], egui::Modifiers::ALT);
        assert_eq!(
            keyboard_to_gamepad_state_suppressed(
                &guard_enter,
                &custom,
                SuppressedHotkeyKeys::default(),
            )
            .buttons,
            0
        );
    }

    #[test]
    fn mapping_to_gamepad_honors_presets_rebinds_and_unbound_slots() {
        use crate::input_mapping::ControlSlot;

        let pc = InputMapping::pc_action();
        let state = mapping_to_gamepad(&pc, |k| {
            matches!(k, Key::R | Key::ArrowUp | Key::I | Key::Z | Key::X)
        });
        assert!(state.connected);
        assert_eq!(state.buttons, BTN_X | BTN_DPAD_UP);
        assert_eq!(state.left_trigger, 255);
        assert_eq!(state.right_trigger, 255);
        assert_eq!(state.thumb_ry, 32_767);
        assert_eq!(state.thumb_lx, 0);

        // Unbound slots never fire even when their former default key is held.
        let mut custom = InputMapping::standard_gamepad();
        custom.clear_slot(ControlSlot::A);
        custom.clear_slot(ControlSlot::AAlt);
        custom.rebind_slot(ControlSlot::A, BindableKey::G);
        let unbound_old = mapping_to_gamepad(&custom, |k| matches!(k, Key::Space | Key::Enter));
        assert_eq!(unbound_old.buttons, 0);
        let bound_new = mapping_to_gamepad(&custom, |k| k == Key::G);
        assert_eq!(bound_new.buttons, BTN_A);

        // Opposing digital stick directions cancel to 0.
        let cancelled = mapping_to_gamepad(&pc, |k| matches!(k, Key::A | Key::D | Key::W | Key::S));
        assert_eq!((cancelled.thumb_lx, cancelled.thumb_ly), (0, 0));
    }

    #[test]
    fn mouse_release_shortcut_matches_expected_inputs() {
        let mut input = egui::InputState::default();
        assert!(!mouse_release_shortcut_pressed(
            MouseReleaseShortcut::CtrlAlt,
            &input
        ));
        input.modifiers.ctrl = true;
        assert!(!mouse_release_shortcut_pressed(
            MouseReleaseShortcut::CtrlAlt,
            &input
        ));
        input.modifiers.alt = true;
        assert!(mouse_release_shortcut_pressed(
            MouseReleaseShortcut::CtrlAlt,
            &input
        ));
    }

    #[test]
    fn build_launch_probe_summary_maps_status_and_preserves_telemetry() {
        use crate::boot_summary::BootFaultSummary;
        let mut telemetry = LaunchSessionTelemetry {
            resolved_entry: Some("bin/app.exe".to_string()),
            exit_code: Some(0),
            faulted: false,
            gpu_initialized: true,
            faults: BootFaultSummary {
                host_fault_logs: 1,
                guest_faults: 2,
                guest_breakpoints: 1,
            },
            worker_fault_count: None,
            pipeline_cache_summary: None,
            shader_cache_load_outcome: None,
            shader_cache_summary: None,
            vk_pipeline_feedback: Some(crate::boot_summary::VkPipelineFeedbackSummary {
                physical_mesh_ok: 4,
                feedback_cache_hit_graphics: 9,
                feedback_duration_ns_graphics: 55_000,
                ..Default::default()
            }),
        };
        let nonblack = FirstNonBlackFrameDumpOutcome {
            frames_presented: 4,
            first_nonblack_frame_dumped: true,
            first_nonblack_frame_dimensions: Some([1280, 720]),
            first_nonblack_frame_index: Some(2),
            error: None,
        };
        let late = LateFrameDumpOutcome {
            frames_presented: 4,
            last_frame_dumped: true,
            last_frame_dimensions: Some([1280, 720]),
            last_frame_index: Some(3),
            last_frame_error: None,
            frame_at: vec![crate::boot_cli::FrameAtDumpOutcome {
                target_frame: 2,
                dumped: true,
                captured_frame_index: Some(2),
                dimensions: Some([1280, 720]),
                error: None,
            }],
        };

        let ok = build_launch_probe_summary(
            false,
            Some(5000),
            1234,
            &RuntimeState::Running {
                adapter_name: "Secret GPU Name".to_string(),
            },
            &telemetry,
            true,
            7,
            4,
            &nonblack,
            &late,
            BootGpuMilestonesSummary::default(),
            None,
            FssmShaderCompilationSummary::default(),
            UploadFlushSummary::default(),
            ResourceMemoryProfileSummary {
                buffers_created: 3,
                buffers_live_bytes: 4096,
                ..ResourceMemoryProfileSummary::default()
            },
            ExecuteIndirectSummary {
                draw_indexed: crate::boot_summary::ExecuteIndirectKindSummary {
                    recorded: 5,
                    rejected: 1,
                },
                ..ExecuteIndirectSummary::default()
            },
            vec![XboxExtSlotSummary {
                slot: 75,
                calls: 12,
            }],
            DStorageSummary {
                signal_enqueued: 2,
                signal_signaled: 2,
                ..DStorageSummary::default()
            },
        );
        assert_eq!(ok.stage, BootStage::Entry);
        assert_eq!(ok.status, BootProbeStatus::Exited);
        assert_eq!(ok.gpu_runtime, GpuRuntimeKind::Vulkan13);
        assert_eq!(ok.entry.as_deref(), Some("bin/app.exe"));
        assert_eq!(ok.exit_code, Some(0));
        assert_eq!(ok.timeout_ms, 5000);
        assert_eq!(ok.elapsed_ms, 1234);
        assert_eq!(ok.faults.host_fault_logs, 1);
        assert_eq!(ok.faults.guest_faults, 2);
        assert_eq!(ok.faults.guest_breakpoints, 1);
        assert!(ok.hle.trace_requested);
        assert_eq!(ok.hle.recent_calls_retained, 7);
        assert!(ok.first_nonblack_frame_dumped);
        assert_eq!(ok.first_nonblack_frame_index, Some(2));
        assert!(ok.last_frame_dumped);
        assert_eq!(ok.last_frame_index, Some(3));
        assert_eq!(ok.frame_at_dumps.len(), 1);
        assert_eq!(ok.resource_memory_profile.buffers_created, 3);
        assert_eq!(ok.execute_indirect.draw_indexed.recorded, 5);
        assert_eq!(ok.xbox_cmdlist_ext_slots.len(), 1);
        assert_eq!(ok.dstorage.signal_signaled, 2);
        assert_eq!(
            ok.vk_pipeline_feedback
                .expect("vk_pipeline_feedback preserved")
                .physical_mesh_ok,
            4
        );
        assert_eq!(
            ok.vk_pipeline_feedback.unwrap().feedback_cache_hit_graphics,
            9
        );
        assert_eq!(
            ok.vk_pipeline_feedback
                .unwrap()
                .feedback_duration_ns_graphics,
            55_000
        );
        let serialized = serde_json::to_string(&ok).unwrap();
        assert!(!serialized.contains("Secret GPU Name"));

        let timed_out = build_launch_probe_summary(
            true,
            Some(250),
            260,
            &RuntimeState::Starting,
            &telemetry,
            false,
            0,
            0,
            &FirstNonBlackFrameDumpOutcome::default(),
            &LateFrameDumpOutcome::default(),
            BootGpuMilestonesSummary::default(),
            None,
            FssmShaderCompilationSummary::default(),
            UploadFlushSummary::default(),
            ResourceMemoryProfileSummary::default(),
            ExecuteIndirectSummary::default(),
            Vec::new(),
            DStorageSummary::default(),
        );
        assert_eq!(timed_out.status, BootProbeStatus::Timeout);

        telemetry.faulted = true;
        let faulted = build_launch_probe_summary(
            false,
            None,
            40,
            &RuntimeState::Failed("boom".to_string()),
            &telemetry,
            false,
            0,
            0,
            &FirstNonBlackFrameDumpOutcome::default(),
            &LateFrameDumpOutcome::default(),
            BootGpuMilestonesSummary::default(),
            None,
            FssmShaderCompilationSummary::default(),
            UploadFlushSummary::default(),
            ResourceMemoryProfileSummary::default(),
            ExecuteIndirectSummary::default(),
            Vec::new(),
            DStorageSummary::default(),
        );
        assert_eq!(faulted.status, BootProbeStatus::Faulted);
        assert_eq!(faulted.timeout_ms, 0);

        telemetry.faulted = false;
        telemetry.gpu_initialized = false;
        let errored = build_launch_probe_summary(
            false,
            None,
            10,
            &RuntimeState::Failed("boom".to_string()),
            &telemetry,
            false,
            0,
            0,
            &FirstNonBlackFrameDumpOutcome::default(),
            &LateFrameDumpOutcome::default(),
            BootGpuMilestonesSummary::default(),
            None,
            FssmShaderCompilationSummary::default(),
            UploadFlushSummary::default(),
            ResourceMemoryProfileSummary::default(),
            ExecuteIndirectSummary::default(),
            Vec::new(),
            DStorageSummary::default(),
        );
        assert_eq!(errored.status, BootProbeStatus::Error);
        assert_eq!(errored.gpu_runtime, GpuRuntimeKind::Unknown);
    }
}
