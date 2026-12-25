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
