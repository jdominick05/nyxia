//! Chrome-free pop-out game window, hotkeys, aspect-ratio letterboxing, screenshot capture,
//! mouse capture management, and window-geometry persistence.

mod frame;
mod launch;
mod pill;
mod state;

#[cfg(test)]
mod tests;

#[allow(unused_imports)]
pub use frame::LaunchViewportOutcome;
pub use frame::{LaunchViewportEnv, show_launch_viewports};
#[allow(unused_imports)]
pub(crate) use launch::{
    CLI_LAUNCH_CACHE_FLUSH_TIMEOUT, PreStopRtDiagnostics, build_launch_probe_summary,
};
pub use launch::{CliLaunchState, LaunchRequest};
pub(crate) use launch::{finalize_cli_launch_on_close, flush_caches_before_exit};
#[allow(unused_imports)]
pub(crate) use pill::{
    COMPILATION_PILL_FADE_DURATION, COMPILATION_PILL_IDLE_GRACE, NATIVE_OVERLAY_REPRESENT_INTERVAL,
    NATIVE_OVERLAY_REPRESENT_STALL_THRESHOLD, PIPELINE_RATE_WINDOW,
    STARTUP_PIPELINE_ACTIVITY_WINDOW, compilation_pill_fade_alpha, compilation_pill_visible,
    rolling_pso_rate, should_represent_native_overlay, should_show_startup_screen,
};
pub(crate) use pill::{CompilationPillState, StartupPipelineTracker};
#[cfg(test)]
#[allow(unused_imports)]
pub use state::keyboard_to_gamepad_state;
pub use state::{GameWindowState, LaunchTarget};
#[allow(unused_imports)]
pub use state::{
    SuppressedHotkeyKeys, compute_aspect_letterbox_rect, format_screenshot_filename,
    keyboard_to_gamepad_state_suppressed, mapping_to_gamepad, mouse_release_shortcut_pressed,
    resolve_screenshots_dir, save_frame_screenshot_atomic,
};
