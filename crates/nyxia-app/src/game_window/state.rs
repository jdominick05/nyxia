use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use egui::{Key, Pos2, Rect, Vec2};
use nyxia_d3d12::dxgi::{FrameSink, PresentIntervalCursor, PresentIntervalDrain, PresentedFrame};
use nyxia_d3d12::trace::{GpuExecutionMilestonesSnapshot, snapshot_gpu_execution_milestones};
use nyxia_d3d12::{FssmEmitCounters, fssm_emit_counters};
use nyxia_os::{GamepadState, merge_gamepad_with_keyboard};

use crate::boot_summary::write_bytes_atomic;
use crate::config::{GameWindowConfig, MouseReleaseShortcut};
use crate::headless_png::encode_rgba_png;
use crate::input_mapping::{BindableKey, InputMapping};
use crate::library::LibraryEntry;
use crate::overlay::{OverlayState, ToastNotification};
use crate::perf_hud::{FrameTimeHistory, VramSampleCache};
#[cfg(doc)]
use crate::ui::TitleWindowSession;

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
    pub present_cursor: PresentIntervalCursor,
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
    pub last_native_represent_at: Option<Instant>,
    pub diag_auto_press_a: DiagAutoPressA,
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
            present_cursor: PresentIntervalCursor::new(),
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
            last_native_represent_at: None,
            diag_auto_press_a: DiagAutoPressA::from_env(),
        }
    }

    /// Drain newly recorded present intervals from `frame_sink` into [`Self::frame_history`]
    /// without blocking the presenting thread.
    pub fn drain_present_intervals(&mut self, frame_sink: &FrameSink) -> PresentIntervalDrain {
        self.frame_history
            .drain_from_frame_sink(frame_sink, &mut self.present_cursor)
    }

    /// Clear accumulated frame-time history and reset the present-interval reader cursor (for
    /// example when restarting a session).
    #[allow(dead_code)]
    pub fn reset_frame_timing(&mut self) {
        self.frame_history.clear();
        self.present_cursor.reset();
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

pub(super) const BTN_DPAD_UP: u32 = 0x0001;
pub(super) const BTN_DPAD_DOWN: u32 = 0x0002;
pub(super) const BTN_DPAD_LEFT: u32 = 0x0004;
pub(super) const BTN_DPAD_RIGHT: u32 = 0x0008;
pub(super) const BTN_START: u32 = 0x0010;
pub(super) const BTN_BACK: u32 = 0x0020;
pub(super) const BTN_LEFT_THUMB: u32 = 0x0040;
pub(super) const BTN_RIGHT_THUMB: u32 = 0x0080;
pub(super) const BTN_LEFT_SHOULDER: u32 = 0x0100;
pub(super) const BTN_RIGHT_SHOULDER: u32 = 0x0200;
pub(super) const BTN_A: u32 = 0x1000;
pub(super) const BTN_B: u32 = 0x2000;
pub(super) const BTN_X: u32 = 0x4000;
pub(super) const BTN_Y: u32 = 0x8000;

/// Duration in milliseconds that each opt-in diagnostic `BTN_A` pulse stays asserted.
pub(super) const DIAG_AUTO_PRESS_A_HOLD_MS: u64 = 300;
/// Maximum number of pulse timestamps accepted from `NYXIA_DIAG_AUTO_PRESS_A_MS`.
pub(super) const DIAG_AUTO_PRESS_A_MAX_PULSES: usize = 8;

/// Parse comma-separated non-negative millisecond offsets for `NYXIA_DIAG_AUTO_PRESS_A_MS`.
///
/// Blank tokens are ignored. Fails closed (returns an empty `Vec`) if any non-empty token fails
/// to parse as a `u64`. Results are sorted, deduplicated, and capped at
/// [`DIAG_AUTO_PRESS_A_MAX_PULSES`].
#[must_use]
pub fn parse_diag_auto_press_a_ms(raw: Option<&str>) -> Vec<u64> {
    let Some(raw) = raw else {
        return Vec::new();
    };
    let mut pulses = Vec::new();
    for token in raw.split(',') {
        let trimmed = token.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(ms) = trimmed.parse::<u64>() else {
            return Vec::new();
        };
        pulses.push(ms);
    }
    pulses.sort_unstable();
    pulses.dedup();
    pulses.truncate(DIAG_AUTO_PRESS_A_MAX_PULSES);
    pulses
}

/// Opt-in schedule of virtual `BTN_A` pulses used for unattended diagnostic captures when the
/// game window lacks OS foreground focus.
#[derive(Debug, Clone)]
pub struct DiagAutoPressA {
    pulses_ms: Vec<u64>,
    started_at: Instant,
}

impl DiagAutoPressA {
    /// Initialize from `NYXIA_DIAG_AUTO_PRESS_A_MS` once at window creation.
    #[must_use]
    pub fn from_env() -> Self {
        Self::from_pulses(parse_diag_auto_press_a_ms(
            std::env::var("NYXIA_DIAG_AUTO_PRESS_A_MS").ok().as_deref(),
        ))
    }

    #[must_use]
    pub(super) fn from_pulses(pulses_ms: Vec<u64>) -> Self {
        Self {
            pulses_ms,
            started_at: Instant::now(),
        }
    }

    /// Return `true` iff `elapsed_ms` falls within `[t, t + DIAG_AUTO_PRESS_A_HOLD_MS)` for any
    /// configured pulse timestamp `t`.
    #[must_use]
    pub fn active_at(&self, elapsed_ms: u64) -> bool {
        self.pulses_ms
            .iter()
            .any(|&t| elapsed_ms >= t && elapsed_ms < t.saturating_add(DIAG_AUTO_PRESS_A_HOLD_MS))
    }

    /// Return `true` iff a diagnostic pulse is currently active.
    #[must_use]
    pub fn is_active(&self) -> bool {
        if self.pulses_ms.is_empty() {
            return false;
        }
        let elapsed_ms = self.started_at.elapsed().as_millis().min(u64::MAX as u128) as u64;
        self.active_at(elapsed_ms)
    }
}

/// Compute the slot-0 [`GamepadState`] to forward this frame, or `None` when all slots should be
/// cleared to `GamepadState::default()`.
#[must_use]
pub fn resolve_slot0_gamepad_input(
    single_window: bool,
    vp_focused: bool,
    overlay_open: bool,
    diag_auto_a: bool,
    hw_slot0: GamepadState,
    kb_state: GamepadState,
) -> Option<GamepadState> {
    if overlay_open {
        return None;
    }
    let accept_live_input = single_window || vp_focused;
    if !accept_live_input && !diag_auto_a {
        return None;
    }
    let mut merged = if accept_live_input {
        merge_gamepad_with_keyboard(hw_slot0, kb_state)
    } else {
        GamepadState {
            connected: true,
            ..Default::default()
        }
    };
    if diag_auto_a {
        merged.connected = true;
        merged.buttons |= BTN_A;
    }
    Some(merged)
}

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
