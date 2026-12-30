use std::collections::VecDeque;
use std::path::Path;
use std::time::{Duration, Instant};

use egui::{Key, Pos2, Rect, Vec2};
use nyxia_d3d12::dxgi::PresentedFrame;
use nyxia_os::GamepadState;

use crate::boot_cli::{BootStage, FirstNonBlackFrameDumpOutcome, LateFrameDumpOutcome};
use crate::boot_summary::{
    BootGpuMilestonesSummary, BootProbeStatus, DStorageSummary, ExecuteIndirectSummary,
    FssmShaderCompilationSummary, GpuRuntimeKind, ResourceMemoryProfileSummary, UploadFlushSummary,
    XboxExtSlotSummary,
};
use crate::config::MouseReleaseShortcut;
use crate::input_mapping::{BindableKey, InputMapping};
use crate::runtime::{LaunchSessionTelemetry, RuntimeState};

use super::frame::{
    capture_exit_requested, closes_the_process, poll_viewport_frame_upload,
    should_upload_viewport_frame, stop_reason,
};
use super::launch::{PreStopRebarTelemetry, PreStopRtDiagnostics, build_launch_probe_summary};
use super::pill::{
    COMPILATION_PILL_FADE_DURATION, COMPILATION_PILL_IDLE_GRACE, CompilationPillState,
    NATIVE_OVERLAY_REPRESENT_INTERVAL, NATIVE_OVERLAY_REPRESENT_STALL_THRESHOLD,
    STARTUP_PIPELINE_ACTIVITY_WINDOW, StartupPipelineTracker, compilation_pill_fade_alpha,
    compilation_pill_visible, rolling_pso_rate, should_represent_native_overlay,
    should_show_startup_screen,
};
use super::state::{
    BTN_A, BTN_B, BTN_BACK, BTN_DPAD_DOWN, BTN_DPAD_LEFT, BTN_DPAD_RIGHT, BTN_DPAD_UP,
    BTN_LEFT_SHOULDER, BTN_LEFT_THUMB, BTN_RIGHT_SHOULDER, BTN_RIGHT_THUMB, BTN_START, BTN_X,
    BTN_Y, DIAG_AUTO_PRESS_A_HOLD_MS, DIAG_AUTO_PRESS_A_MAX_PULSES, DiagAutoPressA,
    SuppressedHotkeyKeys, compute_aspect_letterbox_rect, format_screenshot_filename,
    keyboard_to_gamepad_state, keyboard_to_gamepad_state_suppressed, mapping_to_gamepad,
    mouse_release_shortcut_pressed, parse_diag_auto_press_a_ms, resolve_screenshots_dir,
    resolve_slot0_gamepad_input, save_frame_screenshot_atomic,
};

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
    let dir = std::env::temp_dir().join(format!("nyxia-screenshot-test-{}", std::process::id()));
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
        keyboard_to_gamepad_state_suppressed(&guard_esc, &custom, SuppressedHotkeyKeys::default(),)
            .buttons,
        BTN_B
    );
    let guard_tab = input_with(&[Key::Tab], egui::Modifiers::SHIFT);
    assert_eq!(
        keyboard_to_gamepad_state_suppressed(&guard_tab, &custom, SuppressedHotkeyKeys::default(),)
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
        fault_exception_code: None,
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
        rebar_allocator_summary: None,
        console_model: None,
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
        Some(crate::boot_summary::TimeToFirst3dSummary {
            startup_barrier_end_ms: Some(15),
            first_presented_frame_ms: Some(40),
            startup_to_first_present_ms: Some(25),
            ..crate::boot_summary::TimeToFirst3dSummary::default()
        }),
        Some(crate::boot_summary::PhaseTimersSummary::default()),
        None,
        PreStopRtDiagnostics::default(),
        PreStopRebarTelemetry::default(),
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
    assert_eq!(
        ok.time_to_first_3d
            .as_ref()
            .expect("time_to_first_3d preserved")
            .startup_to_first_present_ms,
        Some(25)
    );
    assert!(ok.phase_timers.is_some());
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
        None,
        None,
        None,
        PreStopRtDiagnostics::default(),
        PreStopRebarTelemetry::default(),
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
        None,
        None,
        None,
        PreStopRtDiagnostics::default(),
        PreStopRebarTelemetry::default(),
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
        None,
        None,
        None,
        PreStopRtDiagnostics::default(),
        PreStopRebarTelemetry::default(),
    );
    assert_eq!(errored.status, BootProbeStatus::Error);
    assert_eq!(errored.gpu_runtime, GpuRuntimeKind::Unknown);
}

#[test]
fn tracker_reports_time_since_last_frame_advance_across_stall_and_resume() {
    let t0 = Instant::now();
    let ms = Duration::from_millis;
    let mut tracker = StartupPipelineTracker::new();

    // Before any guest Present arrives, no frame advance timestamp exists.
    assert_eq!(tracker.time_since_last_frame_advance(t0), None);
    assert!(tracker.update(0, 0, 10, 0, t0));
    assert_eq!(tracker.time_since_last_frame_advance(t0 + ms(100)), None);

    // First frame advance stamps last_frame_advance_at.
    assert!(tracker.update(1, 5, 15, 0, t0 + ms(200)));
    assert_eq!(
        tracker.time_since_last_frame_advance(t0 + ms(200)),
        Some(Duration::ZERO)
    );
    assert_eq!(
        tracker.time_since_last_frame_advance(t0 + ms(550)),
        Some(ms(350))
    );

    // Stalled poll with same frame count does not reset the stall timer.
    assert!(tracker.update(1, 5, 15, 1, t0 + ms(700)));
    assert_eq!(
        tracker.time_since_last_frame_advance(t0 + ms(700)),
        Some(ms(500))
    );

    // Advancing frame_count resets stall duration back to zero.
    assert!(!tracker.update(2, 6, 15, 1, t0 + ms(3000)));
    assert_eq!(
        tracker.time_since_last_frame_advance(t0 + ms(3000)),
        Some(Duration::ZERO)
    );
    assert_eq!(
        tracker.time_since_last_frame_advance(t0 + ms(3250)),
        Some(ms(250))
    );
}

#[test]
fn native_overlay_represent_gate_enforces_stall_pill_cadence_and_close_guards() {
    let t0 = Instant::now();
    let ms = Duration::from_millis;
    assert_eq!(NATIVE_OVERLAY_REPRESENT_STALL_THRESHOLD, ms(250));
    assert_eq!(NATIVE_OVERLAY_REPRESENT_INTERVAL, ms(250));

    // Fresh Present (<= 250 ms, including exact boundary) suppresses non-interactive re-present.
    for fresh in [Duration::ZERO, ms(16), ms(120), ms(250)] {
        assert!(
            !should_represent_native_overlay(
                true,
                false,
                true,
                false,
                false,
                false,
                Some(fresh),
                None,
                t0,
            ),
            "fresh Present ({fresh:?}) must suppress re-present"
        );
    }

    // Stalled (> 250 ms) + visible pill + native surface shown fires at bounded 250 ms cadence.
    assert!(should_represent_native_overlay(
        true,
        false,
        true,
        false,
        false,
        false,
        Some(ms(251)),
        None,
        t0,
    ));
    assert!(!should_represent_native_overlay(
        true,
        false,
        true,
        false,
        false,
        false,
        Some(ms(400)),
        Some(t0),
        t0 + ms(100),
    ));
    assert!(!should_represent_native_overlay(
        true,
        false,
        true,
        false,
        false,
        false,
        Some(ms(500)),
        Some(t0),
        t0 + ms(249),
    ));
    assert!(should_represent_native_overlay(
        true,
        false,
        true,
        false,
        false,
        false,
        Some(ms(501)),
        Some(t0),
        t0 + ms(250),
    ));

    // Pre-first-frame stall (None) also fires at the bounded cadence when surface + pill are active.
    assert!(should_represent_native_overlay(
        true, false, true, false, false, false, None, None, t0
    ));
    assert!(!should_represent_native_overlay(
        true,
        false,
        true,
        false,
        false,
        false,
        None,
        Some(t0),
        t0 + ms(100),
    ));
    assert!(should_represent_native_overlay(
        true,
        false,
        true,
        false,
        false,
        false,
        None,
        Some(t0),
        t0 + ms(250),
    ));

    // Interactive Shift+Tab while paused/stalled (> 32 ms) fires at interactive 16 ms cadence
    // when dirty so clicks/hover remain responsive even when guest Present is paused.
    assert!(!should_represent_native_overlay(
        true,
        true,
        false,
        false,
        true,
        false,
        Some(ms(16)),
        None,
        t0,
    ));
    assert!(should_represent_native_overlay(
        true,
        true,
        false,
        false,
        true,
        false,
        Some(ms(40)),
        None,
        t0,
    ));
    assert!(!should_represent_native_overlay(
        true,
        true,
        false,
        false,
        true,
        false,
        Some(ms(60)),
        Some(t0),
        t0 + ms(10),
    ));
    assert!(should_represent_native_overlay(
        true,
        true,
        false,
        false,
        true,
        false,
        Some(ms(60)),
        Some(t0),
        t0 + ms(16),
    ));

    // Active toast or overlay change during > 250 ms stall triggers re-present so toasts/clears
    // appear and expire promptly even while guest Present is stalled.
    assert!(should_represent_native_overlay(
        true,
        false,
        false,
        true,
        false,
        false,
        Some(ms(300)),
        None,
        t0,
    ));
    assert!(should_represent_native_overlay(
        true,
        false,
        false,
        false,
        true,
        false,
        Some(ms(300)),
        None,
        t0,
    ));

    // Stalled + idle/hidden overlays suppresses re-present.
    assert!(!should_represent_native_overlay(
        true,
        false,
        false,
        false,
        false,
        false,
        Some(ms(1000)),
        None,
        t0,
    ));

    // Stalled + native surface hidden suppresses re-present.
    assert!(!should_represent_native_overlay(
        false,
        true,
        true,
        true,
        true,
        false,
        Some(ms(1000)),
        None,
        t0,
    ));

    // Closing window suppresses re-present even while stalled with active overlays.
    assert!(!should_represent_native_overlay(
        true,
        true,
        true,
        true,
        true,
        true,
        Some(ms(1000)),
        None,
        t0,
    ));
}

#[test]
fn parse_diag_auto_press_a_ms_validates_sorts_dedups_and_caps() {
    assert_eq!(parse_diag_auto_press_a_ms(None), Vec::<u64>::new());
    assert_eq!(parse_diag_auto_press_a_ms(Some("")), Vec::<u64>::new());
    assert_eq!(
        parse_diag_auto_press_a_ms(Some(" ,  , ")),
        Vec::<u64>::new()
    );
    assert_eq!(parse_diag_auto_press_a_ms(Some("12000")), vec![12_000]);
    assert_eq!(
        parse_diag_auto_press_a_ms(Some("20000, 12000, 12000")),
        vec![12_000, 20_000]
    );
    // Any invalid non-empty token fails closed.
    assert_eq!(
        parse_diag_auto_press_a_ms(Some("12000,bad")),
        Vec::<u64>::new()
    );
    assert_eq!(parse_diag_auto_press_a_ms(Some("-5")), Vec::<u64>::new());
    // Capped at DIAG_AUTO_PRESS_A_MAX_PULSES (8) after sorting and dedup.
    let many = (0..12)
        .rev()
        .map(|i| (i * 1000).to_string())
        .collect::<Vec<_>>()
        .join(",");
    let parsed = parse_diag_auto_press_a_ms(Some(&many));
    assert_eq!(parsed.len(), DIAG_AUTO_PRESS_A_MAX_PULSES);
    assert_eq!(parsed, vec![0, 1000, 2000, 3000, 4000, 5000, 6000, 7000]);
}

#[test]
fn diag_auto_press_a_active_at_enforces_half_open_window_and_saturates() {
    let empty = DiagAutoPressA::from_pulses(Vec::new());
    assert!(!empty.is_active());
    assert!(!empty.active_at(0));

    let schedule = DiagAutoPressA::from_pulses(vec![12_000, 20_000, u64::MAX]);
    assert!(!schedule.active_at(11_999));
    assert!(schedule.active_at(12_000));
    assert!(schedule.active_at(12_000 + DIAG_AUTO_PRESS_A_HOLD_MS - 1));
    assert!(!schedule.active_at(12_000 + DIAG_AUTO_PRESS_A_HOLD_MS));
    assert!(!schedule.active_at(19_999));
    assert!(schedule.active_at(20_000));
    assert!(!schedule.active_at(20_000 + DIAG_AUTO_PRESS_A_HOLD_MS));
    // u64::MAX does not overflow or panic.
    assert!(!schedule.active_at(u64::MAX - 1));
    assert!(!schedule.active_at(u64::MAX));
}

#[test]
fn resolve_slot0_gamepad_input_handles_unfocused_diag_pulse_and_overlay_guard() {
    let hw = GamepadState {
        connected: true,
        buttons: BTN_B,
        ..Default::default()
    };
    let kb = GamepadState::default();

    // Unfocused multi-window, overlay closed, pulse active -> only connected + BTN_A.
    assert_eq!(
        resolve_slot0_gamepad_input(false, false, false, true, hw, kb),
        Some(GamepadState {
            connected: true,
            buttons: BTN_A,
            ..Default::default()
        })
    );
    // Unfocused multi-window, overlay closed, pulse inactive -> cleared (buttons == 0).
    assert_eq!(
        resolve_slot0_gamepad_input(false, false, false, false, hw, kb).unwrap_or_default(),
        GamepadState::default()
    );
    // Overlay open always suppresses both live input and diagnostic pulse (buttons == 0).
    assert_eq!(
        resolve_slot0_gamepad_input(true, true, true, true, hw, kb).unwrap_or_default(),
        GamepadState::default()
    );
    assert_eq!(
        resolve_slot0_gamepad_input(false, false, true, true, hw, kb).unwrap_or_default(),
        GamepadState::default()
    );
    // Single-window or focused merges BTN_A onto live input.
    let merged =
        resolve_slot0_gamepad_input(true, false, false, true, hw, kb).expect("active slot 0");
    assert!(merged.connected);
    assert_eq!(merged.buttons, BTN_A | BTN_B);
    let released =
        resolve_slot0_gamepad_input(true, false, false, false, hw, kb).expect("live slot 0");
    assert_eq!(released.buttons, BTN_B);
}

#[test]
fn capture_exit_closes_only_cli_launches_that_requested_exit() {
    let sink = nyxia_d3d12::FrameSink::new();
    assert!(!capture_exit_requested(true, &sink));
    sink.request_stop();
    assert!(!capture_exit_requested(true, &sink), "plain stop");

    sink.request_exit();
    assert!(capture_exit_requested(true, &sink));
    assert!(!capture_exit_requested(false, &sink), "GUI launch");
}

#[test]
fn viewport_frame_upload_is_skipped_while_native_surface_is_shown_unless_screenshot_pending() {
    assert!(!should_upload_viewport_frame(true, false));
    assert!(should_upload_viewport_frame(true, true));
    assert!(should_upload_viewport_frame(false, false));
    assert!(should_upload_viewport_frame(false, true));

    let sink = nyxia_d3d12::FrameSink::new();
    let frame = |index: u64| PresentedFrame {
        width: 4,
        height: 4,
        rgba8: vec![0xAA; 4 * 4 * 4],
        frame_index: index,
        elapsed_ms: index as f64 * 16.0,
    };
    sink.publish(frame(1));

    let mut last_index = None;
    let mut uploaded = Vec::new();

    // Native surface shown and no screenshot pending: never clone or upload, and do not advance
    // `last_index`.
    assert!(!poll_viewport_frame_upload(
        &sink,
        &mut last_index,
        true,
        false,
        |f| uploaded.push(f.frame_index),
    ));
    assert_eq!(last_index, None);
    assert!(uploaded.is_empty());

    // Arming a pending screenshot allows the frame to be polled while native surface stays shown.
    assert!(poll_viewport_frame_upload(
        &sink,
        &mut last_index,
        true,
        true,
        |f| uploaded.push(f.frame_index),
    ));
    assert_eq!(last_index, Some(1));
    assert_eq!(uploaded, vec![1]);

    // Same frame is not re-uploaded even while screenshot stays pending.
    assert!(!poll_viewport_frame_upload(
        &sink,
        &mut last_index,
        true,
        true,
        |f| uploaded.push(f.frame_index),
    ));
    assert_eq!(uploaded, vec![1]);

    // Another frame arrives while native surface is shown without a pending screenshot: skipped.
    sink.publish(frame(2));
    assert!(!poll_viewport_frame_upload(
        &sink,
        &mut last_index,
        true,
        false,
        |f| uploaded.push(f.frame_index),
    ));
    assert_eq!(last_index, Some(1));
    assert_eq!(uploaded, vec![1]);

    // Leaving native mode immediately picks up the newer frame.
    assert!(poll_viewport_frame_upload(
        &sink,
        &mut last_index,
        false,
        false,
        |f| uploaded.push(f.frame_index),
    ));
    assert_eq!(last_index, Some(2));
    assert_eq!(uploaded, vec![1, 2]);
}

fn synthetic_presented_frame(index: u64) -> PresentedFrame {
    PresentedFrame {
        width: 2,
        height: 2,
        rgba8: vec![0x80; 2 * 2 * 4],
        frame_index: index,
        elapsed_ms: index as f64 * 16.0,
    }
}

#[test]
fn hud_source_33_333ms_observed_at_31ms_repaints_gives_flat_graph() {
    use std::sync::Arc;

    use crate::boot_summary::FrameTimeStatsTracker;
    use crate::config::GameWindowConfig;
    use crate::game_window::GameWindowState;

    let t0 = Instant::now();
    let present_period = Duration::from_micros(33_333);
    let repaint_period = Duration::from_millis(31);

    let sink_with_summary = Arc::new(nyxia_d3d12::FrameSink::new());
    let summary_tracker = Arc::new(FrameTimeStatsTracker::new());
    summary_tracker.attach_to_frame_sink(&sink_with_summary);

    let sink_without_summary = nyxia_d3d12::FrameSink::new();

    let mut state_with = GameWindowState::from_config(&GameWindowConfig::default());
    let mut state_without = GameWindowState::from_config(&GameWindowConfig::default());

    const TOTAL_INTERVALS: u32 = 90;
    let mut next_present = 0u32;
    let mut saw_first_interval = false;
    let mut empty_repaints_after_first = 0u32;

    for repaint_idx in 0..=100u32 {
        let repaint_at = t0 + repaint_period * repaint_idx;
        while next_present <= TOTAL_INTERVALS {
            let present_at = t0 + present_period * next_present;
            if present_at > repaint_at {
                break;
            }
            // Alternate zero-readback (native Vulkan) and readback publish paths.
            if next_present % 2 == 0 {
                sink_with_summary.advance_without_readback_at(present_at);
                sink_without_summary.advance_without_readback_at(present_at);
            } else {
                sink_with_summary.publish_at(
                    synthetic_presented_frame(u64::from(next_present)),
                    present_at,
                );
                sink_without_summary.publish_at(
                    synthetic_presented_frame(u64::from(next_present)),
                    present_at,
                );
            }
            next_present += 1;
        }

        let d_with = state_with.drain_present_intervals(&sink_with_summary);
        let d_without = state_without.drain_present_intervals(&sink_without_summary);
        assert_eq!(d_with, d_without);
        if d_with.drained > 0 {
            saw_first_interval = true;
        } else if saw_first_interval && next_present <= TOTAL_INTERVALS {
            empty_repaints_after_first += 1;
        }
    }

    assert_eq!(next_present, TOTAL_INTERVALS + 1);
    assert!(
        empty_repaints_after_first >= 5,
        "31 ms repaints against 33.333 ms presents must exercise empty-repaint beats"
    );

    for st in [&state_with, &state_without] {
        assert_eq!(st.frame_history.len(), TOTAL_INTERVALS as usize);
        assert_eq!(st.frame_history.dropped_intervals(), 0);
        for ms in st.frame_history.samples_vec() {
            assert!(
                (ms - 33.333).abs() < 0.002,
                "expected flat 33.333 ms graph, got {ms}"
            );
        }
        assert!((st.frame_history.latest_ms() - 33.333).abs() < 0.002);
        assert!((st.frame_history.windowed_fps() - 30.0).abs() < 0.05);
        assert!((st.frame_history.one_percent_low_fps() - 30.0).abs() < 0.05);
    }

    // The attached boot_summary tracker shares the same FrameSink timestamps.
    let summary = summary_tracker.snapshot();
    assert_eq!(summary.streaming.count, 60);
    assert_eq!(summary.steady_state.count, 30);
    assert!((summary.steady_state.p50_ms - 33.333).abs() < 1e-6);
    assert!((summary.steady_state.p95_ms - 33.333).abs() < 1e-6);
    assert!((summary.steady_state.p99_ms - 33.333).abs() < 1e-6);
}

#[test]
fn hud_source_120fps_observed_at_32hz_gives_every_interval() {
    use crate::config::GameWindowConfig;
    use crate::game_window::GameWindowState;

    let t0 = Instant::now();
    let frame_period = Duration::from_nanos(8_333_333);
    let repaint_period = Duration::from_micros(31_250);

    let sink = nyxia_d3d12::FrameSink::new();
    let mut state = GameWindowState::from_config(&GameWindowConfig::default());

    const TOTAL_INTERVALS: u32 = 180;
    let mut next_present = 0u32;
    let mut max_drained_in_repaint = 0usize;

    for repaint_idx in 0..=52u32 {
        let repaint_at = t0 + repaint_period * repaint_idx;
        while next_present <= TOTAL_INTERVALS {
            let present_at = t0 + frame_period * next_present;
            if present_at > repaint_at {
                break;
            }
            sink.advance_without_readback_at(present_at);
            next_present += 1;
        }
        let drain = state.drain_present_intervals(&sink);
        max_drained_in_repaint = max_drained_in_repaint.max(drain.drained);
    }

    assert_eq!(next_present, TOTAL_INTERVALS + 1);
    assert!(
        max_drained_in_repaint >= 4,
        "32 Hz repaint should observe multiple 120 FPS frames per repaint"
    );
    assert_eq!(state.frame_history.len(), TOTAL_INTERVALS as usize);
    assert_eq!(state.frame_history.dropped_intervals(), 0);
    for ms in state.frame_history.samples_vec() {
        assert!((ms - 8.333_333).abs() < 0.002, "got {ms}");
    }
    assert!((state.frame_history.windowed_fps() - 120.0).abs() < 0.1);
    assert!((state.frame_history.one_percent_low_fps() - 120.0).abs() < 0.1);

    // Multiple distinct intervals within one repaint appear as distinct points, not an average.
    let sink_var = nyxia_d3d12::FrameSink::new();
    let mut state_var = GameWindowState::from_config(&GameWindowConfig::default());
    let mut cur = t0;
    sink_var.advance_without_readback_at(cur);
    let expected_ms = [6.0_f32, 12.0, 7.0, 8.0];
    for &ms in &expected_ms {
        cur += Duration::from_millis(ms as u64);
        sink_var.advance_without_readback_at(cur);
    }
    let drain_var = state_var.drain_present_intervals(&sink_var);
    assert_eq!(drain_var.drained, 4);
    assert_eq!(drain_var.dropped, 0);
    let samples = state_var.frame_history.samples_vec();
    assert_eq!(samples.len(), expected_ms.len());
    for (got, want) in samples.iter().zip(expected_ms.iter()) {
        assert!((got - want).abs() < 0.01, "got {got}, want {want}");
    }
}

#[test]
fn hud_counts_dropped_intervals_when_ui_does_not_drain() {
    use crate::config::GameWindowConfig;
    use crate::game_window::GameWindowState;
    use crate::perf_hud::FRAME_HISTORY_CAPACITY;

    const OVERFLOW: usize = 75;
    const TOTAL_INTERVALS: usize = nyxia_d3d12::PRESENT_INTERVAL_RING_CAPACITY + OVERFLOW;

    let sink = nyxia_d3d12::FrameSink::new();
    let mut state = GameWindowState::from_config(&GameWindowConfig::default());

    let mut cur = Instant::now();
    sink.advance_without_readback_at(cur);
    for i in 1..=TOTAL_INTERVALS {
        cur += Duration::from_micros(10_000 + (i as u64) * 10);
        sink.advance_without_readback_at(cur);
    }

    let drain = state.drain_present_intervals(&sink);
    assert_eq!(drain.drained, nyxia_d3d12::PRESENT_INTERVAL_RING_CAPACITY);
    assert_eq!(drain.dropped, OVERFLOW as u64);
    assert_eq!(state.frame_history.dropped_intervals(), OVERFLOW as u64);
    assert_eq!(state.frame_history.len(), FRAME_HISTORY_CAPACITY);

    let samples = state.frame_history.samples_vec();
    let expected_oldest_ms = 10.0 + ((TOTAL_INTERVALS - FRAME_HISTORY_CAPACITY + 1) as f32) * 0.01;
    let expected_newest_ms = 10.0 + (TOTAL_INTERVALS as f32) * 0.01;
    assert!((samples[0] - expected_oldest_ms).abs() < 0.002);
    assert!((state.frame_history.latest_ms() - expected_newest_ms).abs() < 0.002);

    cur += Duration::from_millis(16);
    sink.advance_without_readback_at(cur);
    let drain2 = state.drain_present_intervals(&sink);
    assert_eq!(drain2.drained, 1);
    assert_eq!(drain2.dropped, 0);
    assert_eq!(state.frame_history.dropped_intervals(), OVERFLOW as u64);
}

#[test]
fn hud_restart_clears_history_and_dropped_count() {
    use crate::config::GameWindowConfig;
    use crate::game_window::GameWindowState;

    let sink1 = nyxia_d3d12::FrameSink::new();
    let mut state = GameWindowState::from_config(&GameWindowConfig::default());

    let mut cur = Instant::now();
    sink1.advance_without_readback_at(cur);
    for _ in 0..(nyxia_d3d12::PRESENT_INTERVAL_RING_CAPACITY + 20) {
        cur += Duration::from_micros(33_333);
        sink1.advance_without_readback_at(cur);
    }
    let _ = state.drain_present_intervals(&sink1);
    assert!(!state.frame_history.is_empty());
    assert_eq!(state.frame_history.dropped_intervals(), 20);
    assert!(state.frame_history.windowed_fps() > 0.0);

    // Restarting clears all history, cursor state, and counters before attaching to a new sink.
    state.reset_frame_timing();
    assert!(state.frame_history.is_empty());
    assert_eq!(state.frame_history.latest_ms(), 0.0);
    assert_eq!(state.frame_history.windowed_fps(), 0.0);
    assert_eq!(state.frame_history.one_percent_low_fps(), 0.0);
    assert_eq!(state.frame_history.dropped_intervals(), 0);
    assert_eq!(state.present_cursor.next_seq(), 0);

    let sink2 = nyxia_d3d12::FrameSink::new();
    let mut t2 = Instant::now();
    sink2.advance_without_readback_at(t2);
    for _ in 0..60 {
        t2 += Duration::from_micros(16_667);
        sink2.advance_without_readback_at(t2);
    }
    let drain2 = state.drain_present_intervals(&sink2);
    assert_eq!(drain2.drained, 60);
    assert_eq!(drain2.dropped, 0);
    assert_eq!(state.frame_history.len(), 60);
    assert_eq!(state.frame_history.dropped_intervals(), 0);
    assert!((state.frame_history.windowed_fps() - 60.0).abs() < 0.1);
    for ms in state.frame_history.samples_vec() {
        assert!((ms - 16.667).abs() < 0.002);
    }

    // A freshly created window state for a restarted session likewise starts empty.
    let fresh = GameWindowState::from_config(&GameWindowConfig::default());
    assert!(fresh.frame_history.is_empty());
    assert_eq!(fresh.frame_history.dropped_intervals(), 0);
    assert_eq!(fresh.present_cursor.next_seq(), 0);
}

#[test]
fn hud_leaves_out_a_pause_and_shows_a_standstill() {
    use crate::config::GameWindowConfig;
    use crate::game_window::GameWindowState;

    // 1. Explicit pause/resume via `FrameSink::note_present_pause` (short and long pauses).
    let sink_explicit = nyxia_d3d12::FrameSink::new();
    let mut state_explicit = GameWindowState::from_config(&GameWindowConfig::default());
    let mut cur = Instant::now();
    sink_explicit.advance_without_readback_at(cur);
    for _ in 0..30 {
        cur += Duration::from_micros(33_333);
        sink_explicit.advance_without_readback_at(cur);
    }
    let _ = state_explicit.drain_present_intervals(&sink_explicit);

    sink_explicit.note_present_pause();
    cur += Duration::from_millis(400);
    sink_explicit.advance_without_readback_at(cur);
    for _ in 0..15 {
        cur += Duration::from_micros(33_333);
        sink_explicit.advance_without_readback_at(cur);
    }
    let _ = state_explicit.drain_present_intervals(&sink_explicit);

    sink_explicit.note_present_pause();
    cur += Duration::from_secs(10);
    sink_explicit.advance_without_readback_at(cur);
    for _ in 0..15 {
        cur += Duration::from_micros(33_333);
        sink_explicit.advance_without_readback_at(cur);
    }
    let _ = state_explicit.drain_present_intervals(&sink_explicit);

    assert_eq!(state_explicit.frame_history.len(), 60);
    for ms in state_explicit.frame_history.samples_vec() {
        assert!((ms - 33.333).abs() < 0.002, "unexpected spike: {ms}");
    }
    assert!((state_explicit.frame_history.windowed_fps() - 30.0).abs() < 0.05);
    assert!((state_explicit.frame_history.one_percent_low_fps() - 30.0).abs() < 0.05);

    // 2. A standstill that nobody asked for is shown, cut at five seconds.
    let sink_implicit = nyxia_d3d12::FrameSink::new();
    let mut state_implicit = GameWindowState::from_config(&GameWindowConfig::default());
    let mut t = Instant::now();
    sink_implicit.advance_without_readback_at(t);
    for _ in 0..30 {
        t += Duration::from_micros(33_333);
        sink_implicit.advance_without_readback_at(t);
    }
    let _ = state_implicit.drain_present_intervals(&sink_implicit);

    t += Duration::from_secs(45);
    sink_implicit.advance_without_readback_at(t);
    for _ in 0..29 {
        t += Duration::from_micros(33_333);
        sink_implicit.advance_without_readback_at(t);
    }
    let _ = state_implicit.drain_present_intervals(&sink_implicit);

    let samples = state_implicit.frame_history.samples_vec();
    assert_eq!(samples.len(), 60);
    let long: Vec<f32> = samples.into_iter().filter(|ms| *ms > 34.0).collect();
    assert_eq!(long, [5000.0]);
    assert!((state_implicit.frame_history.one_percent_low_fps() - 0.2).abs() < 0.01);

    // 3. A short hitch is one point as well.
    t += Duration::from_millis(250);
    sink_implicit.advance_without_readback_at(t);
    let _ = state_implicit.drain_present_intervals(&sink_implicit);
    assert_eq!(state_implicit.frame_history.len(), 61);
    assert!((state_implicit.frame_history.latest_ms() - 250.0).abs() < 0.01);
}

#[test]
fn only_a_closed_or_finished_launch_window_ends_the_process() {
    // (cli launch, timed out, capture exit, to library, restart)
    assert!(
        closes_the_process(true, false, false, false, false),
        "window close"
    );
    assert!(
        closes_the_process(true, true, false, false, false),
        "timeout"
    );
    assert!(
        closes_the_process(true, false, true, false, false),
        "capture"
    );
    assert!(
        !closes_the_process(true, false, false, true, false),
        "library"
    );
    assert!(
        !closes_the_process(true, false, false, false, true),
        "restart"
    );
    assert!(
        !closes_the_process(false, false, false, false, false),
        "GUI title"
    );
}

#[test]
fn the_stop_line_names_what_closed_the_window() {
    assert_eq!(stop_reason(false, false, false, false), "window_close");
    assert_eq!(stop_reason(false, true, false, false), "timeout");
    assert_eq!(stop_reason(true, true, false, false), "capture_exit");
    assert_eq!(stop_reason(false, false, true, false), "restart_title");
    assert_eq!(stop_reason(false, false, false, true), "return_to_library");
}
