use std::path::Path;

use super::{NyxiaApp, Tab, prepare_local_folder_for_open, validate_https_url};
use crate::save_slots::SaveRootSource;
use crate::theme::ThemeId;

#[test]
fn validate_https_url_accepts_github_issue_url() {
    let url = "https://github.com/jdominick05/nyxia/issues/new?template=hardware_report.yml";
    assert_eq!(validate_https_url(url), Ok(url));
}

#[test]
fn validate_https_url_rejects_unsafe_or_malformed_urls() {
    assert!(validate_https_url("http://github.com/jdominick05/nyxia").is_err());
    assert!(validate_https_url("file:///C:/Windows/System32/calc.exe").is_err());
    assert!(validate_https_url("https://").is_err());
    assert!(validate_https_url("https://github.com/foo bar").is_err());
    assert!(validate_https_url("https://github.com/foo\"bar").is_err());
    assert!(validate_https_url("https://github.com/foo'bar").is_err());
    assert!(validate_https_url("https://github.com/foo`bar").is_err());
    assert!(validate_https_url("https://github.com/foo\\bar").is_err());
    assert!(validate_https_url("https://github.com/foo\nbar").is_err());
}

#[test]
fn prepare_local_folder_for_open_creates_dir_and_rejects_empty_or_file() {
    assert!(prepare_local_folder_for_open(Path::new("")).is_err());

    let base = std::env::temp_dir().join(format!("nyxia-open-folder-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let nested = base.join("slot-dir");
    assert_eq!(prepare_local_folder_for_open(&nested), Ok(()));
    assert!(nested.is_dir());

    let file_path = base.join("regular-file.txt");
    std::fs::write(&file_path, b"x").expect("write test file");
    let err = prepare_local_folder_for_open(&file_path).expect_err("file must be rejected");
    assert!(
        !err.contains(&file_path.display().to_string()),
        "error must stay privacy-safe: {err}"
    );
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn showcase_save_overview_is_deterministic_and_privacy_safe() {
    let app = NyxiaApp::new_showcase(Tab::Settings, ThemeId::EmeraldDark);
    assert_eq!(app.save_overview.display_root, "<default save folder>");
    assert_eq!(
        app.save_overview.location.source(),
        SaveRootSource::PlatformDefault
    );
    assert_eq!(app.save_overview.total_used_bytes, 262_144);
    assert_eq!(app.save_overview.total_containers, 2);
    assert_eq!(app.save_overview.total_blobs, 4);
}

#[test]
fn save_manager_modal_renders_deterministically_in_showcase_mode() {
    let mut app = NyxiaApp::new_showcase(Tab::Settings, ThemeId::EmeraldDark);
    app.open_save_manager_modal();
    assert!(app.save_manager.open);
    app.save_manager.inventory = Some(Ok(nyxia_hle::GameSaveInventory {
        partitions: vec![nyxia_hle::GameSavePartitionSummary {
            scid: "00000000-0000-0000-0000-000000000646".to_string(),
            xuid: nyxia_hle::DEFAULT_USER_XUID,
            containers: vec![nyxia_hle::GameSaveContainerSummary {
                name: "slot0".to_string(),
                display_name: "Main Progress".to_string(),
                total_size_bytes: 12_288,
                last_modified_unix_secs: 1_700_000_000,
                blobs: vec![nyxia_hle::GameSaveBlobSummary {
                    name: "profile.bin".to_string(),
                    size_bytes: 12_288,
                }],
            }],
            used_bytes: 12_288,
            quota_bytes: nyxia_hle::XGAMESAVE_DEFAULT_QUOTA_BYTES,
            remaining_quota_bytes: nyxia_hle::XGAMESAVE_DEFAULT_QUOTA_BYTES - 12_288,
            skipped_files: 0,
        }],
        used_bytes: 12_288,
        partition_quota_bytes: nyxia_hle::XGAMESAVE_DEFAULT_QUOTA_BYTES,
        skipped_files: 0,
    }));

    let ctx = egui::Context::default();
    let raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::Vec2::new(1120.0, 680.0),
        )),
        time: Some(0.0),
        focused: true,
        ..Default::default()
    };
    let mut out = ctx.run_pass(raw, |c| app.render_ui(c));
    out.textures_delta.clear();
    assert!(!out.shapes.is_empty());
}

#[test]
fn pending_session_teardown_keeps_save_slot_locked_until_reaper_completes() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    let mut app = NyxiaApp::new_showcase(Tab::Settings, ThemeId::EmeraldDark);
    assert!(!app.has_active_title_session());
    assert_eq!(app.locked_save_slot_id(), None);

    let teardown_done = Arc::new(AtomicBool::new(false));
    app.pending_session_teardowns
        .push(super::PendingSessionTeardown {
            locked_save_slot_id: Some("slot-1".to_string()),
            teardown_done: Arc::clone(&teardown_done),
        });

    assert!(app.has_active_title_session());
    assert_eq!(app.locked_save_slot_id(), Some("slot-1"));

    // Polling before the async reaper sets teardown_done keeps the lock held.
    let (completed, ready) = app.poll_pending_session_teardowns();
    assert!(!completed);
    assert!(ready.is_empty());
    assert!(app.has_active_title_session());
    assert_eq!(app.locked_save_slot_id(), Some("slot-1"));

    // Once the reaper joins and signals teardown_done, polling releases the lock.
    teardown_done.store(true, Ordering::Release);
    let (completed, ready) = app.poll_pending_session_teardowns();
    assert!(completed);
    assert!(ready.is_empty());
    assert!(!app.has_active_title_session());
    assert_eq!(app.locked_save_slot_id(), None);
}

#[test]
fn deferred_restart_waits_for_prior_session_teardown_before_launching() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    let mut app = NyxiaApp::new_showcase(Tab::Settings, ThemeId::EmeraldDark);
    let teardown_done = Arc::new(AtomicBool::new(false));
    app.pending_session_teardowns
        .push(super::PendingSessionTeardown {
            locked_save_slot_id: Some("default".to_string()),
            teardown_done: Arc::clone(&teardown_done),
        });
    app.pending_restarts.push(super::PendingRestartTarget {
        target: crate::game_window::LaunchTarget::HomebrewDemo,
        wait_for: Arc::clone(&teardown_done),
    });

    // Prior session is still tearing down: restart stays queued and lock remains active.
    let (completed, ready) = app.poll_pending_session_teardowns();
    assert!(!completed);
    assert!(ready.is_empty());
    assert!(app.has_active_title_session());
    assert_eq!(app.pending_restarts.len(), 1);

    // After prior reaper completes, restart target is released cleanly for launch.
    teardown_done.store(true, Ordering::Release);
    let (completed, ready) = app.poll_pending_session_teardowns();
    assert!(completed);
    assert_eq!(ready.len(), 1);
    assert!(matches!(
        ready[0],
        crate::game_window::LaunchTarget::HomebrewDemo
    ));
    assert!(app.pending_restarts.is_empty());
    assert!(!app.has_active_title_session());
}

#[test]
fn finalizing_a_cli_launch_keeps_the_answer_the_teardown_chose() {
    use crate::game_window::{CliLaunchState, LaunchRequest, LaunchTarget};

    // A close or `--timeout-ms` that ends the process asks for the quiet exit before finalizing
    // (`closes_the_process`), so that `Present` goes on succeeding. Going back to the library
    // does not: there `Present` answers `DXGI_ERROR_DEVICE_REMOVED` and the title's loop ends.
    for (ends_process, timed_out) in [(true, false), (true, true), (false, false)] {
        let session = crate::runtime::tests::empty_test_launch_session();
        let sink = std::sync::Arc::clone(&session.frame_sink);
        let mut win = super::TitleWindowSession::new(
            1,
            LaunchTarget::HomebrewDemo,
            session,
            None,
            &crate::config::GameWindowConfig::default(),
        );
        let request = LaunchRequest {
            path: "synthetic".into(),
            entry: None,
            device: None,
            validation: false,
            fullscreen: false,
            timeout_ms: timed_out.then_some(1),
            trace_hle: false,
            probe_summary_json: None,
            dump_first_nonblack_frame: None,
            dump_last_frame: None,
            dump_frame_at: Vec::new(),
            debug_channel: None,
        };
        win.launch_cli = Some(CliLaunchState::from_request(
            &request,
            std::sync::Arc::clone(&sink),
        ));

        if ends_process {
            sink.request_exit();
        }
        crate::game_window::finalize_cli_launch_on_close(&mut win, timed_out);

        assert!(sink.is_stop_requested());
        assert_eq!(sink.is_exit_requested(), ends_process);
    }
}

#[test]
fn a_click_on_the_settings_page_chooses_the_console_model() {
    use crate::config::ConsoleModelSetting;

    fn center_of(shape: &egui::Shape, label: &str) -> Option<egui::Pos2> {
        match shape {
            egui::Shape::Vec(shapes) => shapes.iter().find_map(|s| center_of(s, label)),
            egui::Shape::Text(text) if text.galley.text() == label => {
                Some(text.visual_bounding_rect().center())
            }
            _ => None,
        }
    }

    let mut app = NyxiaApp::new_showcase(Tab::Settings, ThemeId::EmeraldDark);
    app.settings_section = super::SettingsSection::Graphics;
    assert_eq!(app.config.console_model, ConsoleModelSetting::SeriesS);

    let ctx = egui::Context::default();
    let mut time = 0.0;
    let mut pass = |app: &mut NyxiaApp, events: Vec<egui::Event>| {
        time += 0.1;
        let raw = egui::RawInput {
            // High enough for the whole page.
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::Vec2::new(1120.0, 4000.0),
            )),
            time: Some(time),
            focused: true,
            events,
            ..Default::default()
        };
        let mut out = ctx.run_pass(raw, |c| app.render_ui(c));
        out.textures_delta.clear();
        out.shapes
    };
    pass(&mut app, Vec::new());
    let shapes = pass(&mut app, Vec::new());
    let series_s_at = shapes
        .iter()
        .find_map(|clipped| center_of(&clipped.shape, "Xbox Series S"))
        .expect("Xbox Series S choice is on the page");
    let series_x_at = shapes
        .iter()
        .find_map(|clipped| center_of(&clipped.shape, "Xbox Series X"))
        .expect("Xbox Series X choice is on the page");
    assert!(
        series_s_at.x < series_x_at.x,
        "Xbox Series S should appear first in the console model toggle"
    );
    let button = |pos, pressed| egui::Event::PointerButton {
        pos,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: egui::Modifiers::NONE,
    };
    pass(&mut app, vec![egui::Event::PointerMoved(series_x_at)]);
    pass(&mut app, vec![button(series_x_at, true)]);
    pass(&mut app, vec![button(series_x_at, false)]);
    assert_eq!(app.config.console_model, ConsoleModelSetting::SeriesX);

    pass(&mut app, vec![egui::Event::PointerMoved(series_s_at)]);
    pass(&mut app, vec![button(series_s_at, true)]);
    pass(&mut app, vec![button(series_s_at, false)]);
    assert_eq!(app.config.console_model, ConsoleModelSetting::SeriesS);
}
