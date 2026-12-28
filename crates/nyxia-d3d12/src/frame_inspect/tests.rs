use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use gantry_host_api::command::{
    Barrier, BarrierTarget, BufferTextureCopy, ColorAttachment, CommandListKind, DepthAttachment,
    Extent3, LoadOp, Offset3, StoreOp, SubmitDesc, TextureCopy,
};
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
use gantry_host_api::mock::MockHost;
use gantry_host_api::resource::{
    Format, MemoryClass, ResourceState, TextureAspect, TextureDesc, TextureUsage, TextureViewDesc,
    TextureViewDimension,
};
use gantry_host_api::{
    CommandListId, FenceId, GpuResult, HostGpu, SwapchainId, TextureId, TextureViewId,
};

use super::decode::{
    DecodedStats, FormatClass, clamp_patch_region, convert_raw_to_export_rgba8,
    decode_r9g9b9e5_word, decode_region_stats, inspect_format_spec, merge_integer_stats,
    sample_patch_regions,
};
use super::graph::{
    CapturedSkipEvent, PassRecord, SkipCounterDeltas, build_producer_consumer_graph,
    serialize_report_json,
};
use super::png::{encode_rgba_png, estimate_rgba_png_bytes};
use super::state::FrameMilestoneState;
use super::{
    ActiveCapture, DEFAULT_MAX_BYTES, DEFAULT_PNG_TARGETS, FrameInspectConfig, InspectStateMachine,
    LocalSkipEvent, MachineAction, PsoInspectMeta, compute_skip_counter_deltas,
    consume_trigger_file, finalize_capture, harvest_into_capture, parse_frame_inspect_config,
    registries,
};
use crate::cmdlist::ReplayOp;
use crate::resource::{ResourceHandle, UploadTracker, new_resource};
use crate::trace::GpuExecutionMilestonesSnapshot;
use crate::types::{
    D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    DXGI_FORMAT_D24_UNORM_S8_UINT, DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM,
};

fn env_from<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
    let map: HashMap<&'a str, &'a str> = pairs.iter().copied().collect();
    move |key| map.get(key).map(|v| (*v).to_string())
}

fn unique_temp_dir(tag: &str) -> std::path::PathBuf {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "nyxia_frame_inspect_test_{}_{}_{}",
        std::process::id(),
        tag,
        id
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let raw_exp = (bits >> 23) & 0xFF;
    let mant = bits & 0x007F_FFFF;
    if raw_exp == 0xFF {
        return if mant != 0 {
            sign | 0x7E00
        } else {
            sign | 0x7C00
        };
    }
    let exp = raw_exp as i32 - 127 + 15;
    if exp >= 31 {
        return sign | 0x7C00;
    }
    if exp <= 0 {
        return sign;
    }
    sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
}

fn encode_r11g11b10_bits(
    r_exp: u32,
    r_mant: u32,
    g_exp: u32,
    g_mant: u32,
    b_exp: u32,
    b_mant: u32,
) -> u32 {
    ((r_exp & 0x1F) << 6)
        | (r_mant & 0x3F)
        | (((g_exp & 0x1F) << 6) | (g_mant & 0x3F)) << 11
        | (((b_exp & 0x1F) << 5) | (b_mant & 0x1F)) << 22
}

#[test]
fn env_config_parser_validates_required_and_optional_fields() {
    assert!(parse_frame_inspect_config(env_from(&[])).is_none());
    assert!(parse_frame_inspect_config(env_from(&[("NYXIA_FRAME_INSPECT_FRAME", "10")])).is_none());
    assert!(
        parse_frame_inspect_config(env_from(&[("NYXIA_FRAME_INSPECT_OUT", "inspect_out")]))
            .is_none()
    );
    assert!(
        parse_frame_inspect_config(env_from(&[
            ("NYXIA_FRAME_INSPECT_OUT", "   "),
            ("NYXIA_FRAME_INSPECT_FRAME", "5"),
        ]))
        .is_none()
    );
    assert!(
        parse_frame_inspect_config(env_from(&[
            ("NYXIA_FRAME_INSPECT_OUT", "bad\0dir"),
            ("NYXIA_FRAME_INSPECT_FRAME", "5"),
        ]))
        .is_none()
    );

    let defaults = parse_frame_inspect_config(env_from(&[
        ("NYXIA_FRAME_INSPECT_OUT", "out_dir"),
        ("NYXIA_FRAME_INSPECT_FRAME", "42"),
    ]))
    .expect("defaults parse");
    assert_eq!(defaults.out_dir, "out_dir");
    assert_eq!(defaults.trigger_frame, Some(42));
    assert_eq!(defaults.trigger_file, None);
    assert_eq!(defaults.trigger_after_3d_frames, None);
    assert_eq!(defaults.trigger_after_rt_frames, None);
    assert_eq!(defaults.trigger_after_rt_traversal_frames, None);
    assert_eq!(defaults.max_bytes, DEFAULT_MAX_BYTES);
    assert_eq!(defaults.png_targets, DEFAULT_PNG_TARGETS);
    assert!(!defaults.exit_after_capture);

    let custom = parse_frame_inspect_config(env_from(&[
        ("NYXIA_FRAME_INSPECT_OUT", " out2 "),
        ("NYXIA_FRAME_INSPECT_TRIGGER_FILE", " go.flag "),
        ("NYXIA_FRAME_INSPECT_MAX_BYTES", "12345"),
        ("NYXIA_FRAME_INSPECT_PNG_TARGETS", "3"),
        ("NYXIA_FRAME_INSPECT_EXIT_AFTER_CAPTURE", "true"),
    ]))
    .expect("custom parse");
    assert_eq!(custom.out_dir, "out2");
    assert_eq!(custom.trigger_file.as_deref(), Some("go.flag"));
    assert_eq!(custom.trigger_frame, None);
    assert_eq!(custom.trigger_after_3d_frames, None);
    assert_eq!(custom.trigger_after_rt_frames, None);
    assert_eq!(custom.trigger_after_rt_traversal_frames, None);
    assert_eq!(custom.max_bytes, 12_345);
    assert_eq!(custom.png_targets, 3);
    assert!(custom.exit_after_capture);

    let after_3d = parse_frame_inspect_config(env_from(&[
        ("NYXIA_FRAME_INSPECT_OUT", "out_3d"),
        ("NYXIA_FRAME_INSPECT_TRIGGER_AFTER_3D_FRAMES", " 0 "),
    ]))
    .expect("trigger_after_3d_frames alone must arm inspector");
    assert_eq!(after_3d.trigger_frame, None);
    assert_eq!(after_3d.trigger_file, None);
    assert_eq!(after_3d.trigger_after_3d_frames, Some(0));
    assert_eq!(after_3d.trigger_after_rt_frames, None);
    assert_eq!(after_3d.trigger_after_rt_traversal_frames, None);

    let after_rt = parse_frame_inspect_config(env_from(&[
        ("NYXIA_FRAME_INSPECT_OUT", "out_rt"),
        ("NYXIA_FRAME_INSPECT_TRIGGER_AFTER_RT_FRAMES", "5"),
    ]))
    .expect("trigger_after_rt_frames alone must arm inspector");
    assert_eq!(after_rt.trigger_frame, None);
    assert_eq!(after_rt.trigger_file, None);
    assert_eq!(after_rt.trigger_after_3d_frames, None);
    assert_eq!(after_rt.trigger_after_rt_frames, Some(5));
    assert_eq!(after_rt.trigger_after_rt_traversal_frames, None);

    let after_rt_trav = parse_frame_inspect_config(env_from(&[
        ("NYXIA_FRAME_INSPECT_OUT", "out_rt_trav"),
        (
            "NYXIA_FRAME_INSPECT_TRIGGER_AFTER_RT_TRAVERSAL_FRAMES",
            " 3 ",
        ),
    ]))
    .expect("trigger_after_rt_traversal_frames alone must arm inspector");
    assert_eq!(after_rt_trav.trigger_frame, None);
    assert_eq!(after_rt_trav.trigger_file, None);
    assert_eq!(after_rt_trav.trigger_after_3d_frames, None);
    assert_eq!(after_rt_trav.trigger_after_rt_frames, None);
    assert_eq!(after_rt_trav.trigger_after_rt_traversal_frames, Some(3));

    let combined_triggers = parse_frame_inspect_config(env_from(&[
        ("NYXIA_FRAME_INSPECT_OUT", "out_combo"),
        ("NYXIA_FRAME_INSPECT_FRAME", "120"),
        ("NYXIA_FRAME_INSPECT_TRIGGER_AFTER_RT_TRAVERSAL_FRAMES", "0"),
    ]))
    .expect("trigger_after_rt_traversal_frames combined with other triggers");
    assert_eq!(combined_triggers.trigger_frame, Some(120));
    assert_eq!(combined_triggers.trigger_after_rt_traversal_frames, Some(0));

    // Invalid/non-numeric milestone env values do not arm inspector when no other trigger is set.
    assert!(
        parse_frame_inspect_config(env_from(&[
            ("NYXIA_FRAME_INSPECT_OUT", "out_bad"),
            ("NYXIA_FRAME_INSPECT_TRIGGER_AFTER_3D_FRAMES", "abc"),
            ("NYXIA_FRAME_INSPECT_TRIGGER_AFTER_RT_FRAMES", "-1"),
            (
                "NYXIA_FRAME_INSPECT_TRIGGER_AFTER_RT_TRAVERSAL_FRAMES",
                "nan"
            ),
        ]))
        .is_none()
    );
}

#[test]
fn trigger_file_requires_regular_file_and_successful_removal() {
    let dir = unique_temp_dir("trigger");
    let missing = dir.join("missing.flag");
    assert!(!consume_trigger_file(&missing.to_string_lossy()));

    let subdir = dir.join("is_a_dir");
    std::fs::create_dir(&subdir).expect("create subdir");
    assert!(!consume_trigger_file(&subdir.to_string_lossy()));
    assert!(subdir.exists(), "directory trigger must not be removed");

    let file = dir.join("ready.flag");
    std::fs::write(&file, b"1").expect("write trigger file");
    assert!(consume_trigger_file(&file.to_string_lossy()));
    assert!(!file.exists(), "trigger file must be deleted on consume");
    assert!(!consume_trigger_file(&file.to_string_lossy()));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn state_machine_runs_single_frame_window_and_stops_polling_after_armed() {
    let cfg = FrameInspectConfig {
        out_dir: "out".to_string(),
        trigger_file: Some("sentinel".to_string()),
        trigger_frame: None,
        trigger_after_3d_frames: None,
        trigger_after_rt_frames: None,
        trigger_after_rt_traversal_frames: None,
        max_bytes: DEFAULT_MAX_BYTES,
        png_targets: DEFAULT_PNG_TARGETS,
        exit_after_capture: false,
        watch_tex_ids: Vec::new(),
        watch_desc_slots: Vec::new(),
        watch_psos: Vec::new(),
    };
    let mut sm = InspectStateMachine::new();
    let mut polls = 0usize;
    let none_ms = FrameMilestoneState::default();

    assert_eq!(
        sm.step(0, &cfg, none_ms, || {
            polls += 1;
            false
        }),
        MachineAction::None
    );
    assert_eq!(polls, 1);

    assert_eq!(
        sm.step(1, &cfg, none_ms, || {
            polls += 1;
            true
        }),
        MachineAction::Start { frame_index: 1 }
    );
    assert_eq!(polls, 2);

    assert_eq!(
        sm.step(2, &cfg, none_ms, || {
            polls += 1;
            true
        }),
        MachineAction::Finish {
            start_frame: 2,
            end_frame: 2
        }
    );
    assert_eq!(polls, 2, "must not poll trigger file while Capturing");

    assert_eq!(
        sm.step(3, &cfg, none_ms, || {
            polls += 1;
            true
        }),
        MachineAction::None
    );
    assert_eq!(polls, 2, "must not poll trigger file once Done");
}

#[test]
fn state_machine_triggers_on_frame_threshold() {
    let cfg = FrameInspectConfig {
        out_dir: "out".to_string(),
        trigger_file: None,
        trigger_frame: Some(5),
        trigger_after_3d_frames: None,
        trigger_after_rt_frames: None,
        trigger_after_rt_traversal_frames: None,
        max_bytes: DEFAULT_MAX_BYTES,
        png_targets: DEFAULT_PNG_TARGETS,
        exit_after_capture: true,
        watch_tex_ids: Vec::new(),
        watch_desc_slots: Vec::new(),
        watch_psos: Vec::new(),
    };
    let mut sm = InspectStateMachine::new();
    let none_ms = FrameMilestoneState::default();
    assert_eq!(sm.step(4, &cfg, none_ms, || true), MachineAction::None);
    assert_eq!(
        sm.step(5, &cfg, none_ms, || false),
        MachineAction::Start { frame_index: 5 }
    );
    assert_eq!(
        sm.step(6, &cfg, none_ms, || false),
        MachineAction::Finish {
            start_frame: 6,
            end_frame: 6
        }
    );
    assert_eq!(sm.step(7, &cfg, none_ms, || false), MachineAction::None);
}

#[test]
fn state_machine_trigger_after_3d_frames_waits_through_pre_3d_loading_and_fires_after_n_presents() {
    let base_cfg = FrameInspectConfig {
        out_dir: "out".to_string(),
        trigger_file: None,
        trigger_frame: None,
        trigger_after_3d_frames: Some(0),
        trigger_after_rt_frames: None,
        trigger_after_rt_traversal_frames: None,
        max_bytes: DEFAULT_MAX_BYTES,
        png_targets: DEFAULT_PNG_TARGETS,
        exit_after_capture: true,
        watch_tex_ids: Vec::new(),
        watch_desc_slots: Vec::new(),
        watch_psos: Vec::new(),
    };
    let pre_3d = FrameMilestoneState {
        has_3d: false,
        has_rt: false,
        has_rt_traversal: false,
    };
    let with_3d = FrameMilestoneState {
        has_3d: true,
        has_rt: false,
        has_rt_traversal: false,
    };

    // N = 0: 350 pre-3D loading/shader-compile presents do NOT fire prematurely; first 3D present fires immediately.
    let mut sm0 = InspectStateMachine::new();
    for frame in 0..350 {
        assert_eq!(
            sm0.step(frame, &base_cfg, pre_3d, || false),
            MachineAction::None
        );
        assert!(sm0.needs_3d_poll());
    }
    assert_eq!(
        sm0.step(350, &base_cfg, with_3d, || false),
        MachineAction::Start { frame_index: 350 }
    );
    assert!(!sm0.needs_3d_poll());
    assert_eq!(
        sm0.step(351, &base_cfg, with_3d, || false),
        MachineAction::Finish {
            start_frame: 351,
            end_frame: 351
        }
    );
    assert_eq!(
        sm0.step(352, &base_cfg, with_3d, || false),
        MachineAction::None
    );

    // N = 4: arms on first 3D present and fires after exactly 4 additional presents.
    let cfg_n4 = FrameInspectConfig {
        trigger_after_3d_frames: Some(4),
        ..base_cfg
    };
    let mut sm4 = InspectStateMachine::new();
    for frame in 0..250 {
        assert_eq!(
            sm4.step(frame, &cfg_n4, pre_3d, || false),
            MachineAction::None
        );
    }
    // Frame 250 observes first 3D -> frames_since_3d = 0 (does not fire yet).
    assert_eq!(
        sm4.step(250, &cfg_n4, with_3d, || false),
        MachineAction::None
    );
    assert!(
        !sm4.needs_3d_poll(),
        "milestone latch persists once observed"
    );
    // Even if subsequent presents pass has_3d = false (latched), counter keeps advancing.
    assert_eq!(
        sm4.step(251, &cfg_n4, pre_3d, || false),
        MachineAction::None
    );
    assert_eq!(
        sm4.step(252, &cfg_n4, with_3d, || false),
        MachineAction::None
    );
    assert_eq!(
        sm4.step(253, &cfg_n4, with_3d, || false),
        MachineAction::None
    );
    // 4th additional present after first 3D -> fires!
    assert_eq!(
        sm4.step(254, &cfg_n4, with_3d, || false),
        MachineAction::Start { frame_index: 254 }
    );
    assert_eq!(
        sm4.step(255, &cfg_n4, with_3d, || false),
        MachineAction::Finish {
            start_frame: 255,
            end_frame: 255
        }
    );
    assert_eq!(
        sm4.step(256, &cfg_n4, with_3d, || false),
        MachineAction::None
    );
}

#[test]
fn state_machine_trigger_after_rt_frames_waits_for_rt_activity_and_combines_with_other_triggers() {
    let cfg_rt = FrameInspectConfig {
        out_dir: "out".to_string(),
        trigger_file: None,
        trigger_frame: None,
        trigger_after_3d_frames: None,
        trigger_after_rt_frames: Some(2),
        trigger_after_rt_traversal_frames: None,
        max_bytes: DEFAULT_MAX_BYTES,
        png_targets: DEFAULT_PNG_TARGETS,
        exit_after_capture: false,
        watch_tex_ids: Vec::new(),
        watch_desc_slots: Vec::new(),
        watch_psos: Vec::new(),
    };
    let only_3d = FrameMilestoneState {
        has_3d: true,
        has_rt: false,
        has_rt_traversal: false,
    };
    let with_rt = FrameMilestoneState {
        has_3d: true,
        has_rt: true,
        has_rt_traversal: false,
    };

    let mut sm = InspectStateMachine::new();
    // 3D rendering without RT activity must not arm the RT trigger.
    for frame in 0..100 {
        assert_eq!(
            sm.step(frame, &cfg_rt, only_3d, || false),
            MachineAction::None
        );
        assert!(sm.needs_rt_poll());
    }
    // Frame 100 observes first RT activity -> counts 0, 1, then fires on 2 (frame 102).
    assert_eq!(
        sm.step(100, &cfg_rt, with_rt, || false),
        MachineAction::None
    );
    assert!(!sm.needs_rt_poll());
    assert_eq!(
        sm.step(101, &cfg_rt, with_rt, || false),
        MachineAction::None
    );
    assert_eq!(
        sm.step(102, &cfg_rt, with_rt, || false),
        MachineAction::Start { frame_index: 102 }
    );
    assert_eq!(
        sm.step(103, &cfg_rt, with_rt, || false),
        MachineAction::Finish {
            start_frame: 103,
            end_frame: 103
        }
    );

    // Combined with trigger_file and trigger_frame: whichever fires first wins, and
    // trigger_file polling is skipped when an in-memory trigger fires.
    let combined = FrameInspectConfig {
        trigger_file: Some("sentinel".to_string()),
        trigger_frame: Some(50),
        trigger_after_3d_frames: Some(10),
        trigger_after_rt_frames: Some(0),
        ..cfg_rt
    };
    let mut sm_combo = InspectStateMachine::new();
    let mut polls = 0usize;
    assert_eq!(
        sm_combo.step(0, &combined, only_3d, || {
            polls += 1;
            false
        }),
        MachineAction::None
    );
    assert_eq!(polls, 1);
    // RT milestone fires immediately (N = 0) before frame 50 or trigger_file, without polling file.
    assert_eq!(
        sm_combo.step(1, &combined, with_rt, || {
            polls += 1;
            true
        }),
        MachineAction::Start { frame_index: 1 }
    );
    assert_eq!(
        polls, 1,
        "must skip trigger_file poll when milestone trigger already fired"
    );

    // trigger_frame fallback still works if milestone has not fired yet.
    let mut sm_frame_fallback = InspectStateMachine::new();
    let no_ms = FrameMilestoneState::default();
    assert_eq!(
        sm_frame_fallback.step(49, &combined, no_ms, || false),
        MachineAction::None
    );
    assert_eq!(
        sm_frame_fallback.step(50, &combined, no_ms, || false),
        MachineAction::Start { frame_index: 50 }
    );

    // trigger_file still fires before milestone/frame thresholds if sentinel appears.
    let mut sm_file = InspectStateMachine::new();
    assert_eq!(
        sm_file.step(5, &combined, no_ms, || true),
        MachineAction::Start { frame_index: 5 }
    );
}

#[test]
fn state_machine_trigger_after_rt_traversal_ignores_builder_only_and_fires_after_n_presents() {
    let base_cfg = FrameInspectConfig {
        out_dir: "out".to_string(),
        trigger_file: None,
        trigger_frame: None,
        trigger_after_3d_frames: None,
        trigger_after_rt_frames: None,
        trigger_after_rt_traversal_frames: Some(0),
        max_bytes: DEFAULT_MAX_BYTES,
        png_targets: DEFAULT_PNG_TARGETS,
        exit_after_capture: true,
        watch_tex_ids: Vec::new(),
        watch_desc_slots: Vec::new(),
        watch_psos: Vec::new(),
    };
    let builder_only = FrameMilestoneState {
        has_3d: true,
        has_rt: true,
        has_rt_traversal: false,
    };
    let with_traversal = FrameMilestoneState {
        has_3d: true,
        has_rt: true,
        has_rt_traversal: true,
    };

    // N = 0: hundreds of builder-only RT presents MUST NOT trigger capture;
    // the first present with has_rt_traversal == true fires immediately.
    let mut sm0 = InspectStateMachine::new();
    for frame in 0..400 {
        assert_eq!(
            sm0.step(frame, &base_cfg, builder_only, || false),
            MachineAction::None
        );
        assert!(sm0.needs_rt_traversal_poll());
    }
    assert_eq!(
        sm0.step(400, &base_cfg, with_traversal, || false),
        MachineAction::Start { frame_index: 400 }
    );
    assert!(!sm0.needs_rt_traversal_poll());
    assert_eq!(
        sm0.step(401, &base_cfg, with_traversal, || false),
        MachineAction::Finish {
            start_frame: 401,
            end_frame: 401,
        }
    );
    assert_eq!(
        sm0.step(402, &base_cfg, with_traversal, || false),
        MachineAction::None
    );

    // N = 3: latches on first traversal present and fires after exactly 3 additional presents
    // even if subsequent presents report has_rt_traversal == false.
    let cfg_n3 = FrameInspectConfig {
        trigger_after_rt_traversal_frames: Some(3),
        ..base_cfg
    };
    let mut sm3 = InspectStateMachine::new();
    for frame in 0..250 {
        assert_eq!(
            sm3.step(frame, &cfg_n3, builder_only, || false),
            MachineAction::None
        );
        assert!(sm3.needs_rt_traversal_poll());
    }
    assert_eq!(
        sm3.step(250, &cfg_n3, with_traversal, || false),
        MachineAction::None
    );
    assert!(
        !sm3.needs_rt_traversal_poll(),
        "traversal milestone latch must persist once observed"
    );
    assert_eq!(
        sm3.step(251, &cfg_n3, builder_only, || false),
        MachineAction::None
    );
    assert_eq!(
        sm3.step(252, &cfg_n3, builder_only, || false),
        MachineAction::None
    );
    assert_eq!(
        sm3.step(253, &cfg_n3, builder_only, || false),
        MachineAction::Start { frame_index: 253 }
    );
    assert_eq!(
        sm3.step(254, &cfg_n3, builder_only, || false),
        MachineAction::Finish {
            start_frame: 254,
            end_frame: 254,
        }
    );
}

#[test]
fn frame_milestone_classifier_matches_3d_and_rt_counters() {
    let empty_gm = GpuExecutionMilestonesSnapshot::default();
    let empty_ei = crate::trace::ExecuteIndirectTelemetrySnapshot::default();
    assert_eq!(
        FrameMilestoneState::from_snapshots(&empty_gm, &empty_ei, None, None, 0),
        FrameMilestoneState {
            has_3d: false,
            has_rt: false,
            has_rt_traversal: false,
        }
    );

    // Direct draws, mesh draws, compute dispatches, and recorded ExecuteIndirect all mark has_3d.
    let mut gm = empty_gm;
    gm.draw_calls = 1;
    assert!(FrameMilestoneState::from_snapshots(&gm, &empty_ei, None, None, 0).has_3d);
    gm = empty_gm;
    gm.mesh_draws_recorded = 1;
    assert!(FrameMilestoneState::from_snapshots(&gm, &empty_ei, None, None, 0).has_3d);
    gm = empty_gm;
    gm.compute_dispatches = 1;
    assert!(FrameMilestoneState::from_snapshots(&gm, &empty_ei, None, None, 0).has_3d);
    let mut ei = empty_ei;
    ei.draw_indexed.recorded = 1;
    assert!(FrameMilestoneState::from_snapshots(&empty_gm, &ei, None, None, 0).has_3d);

    // Builder-only RT activity sets has_rt == true but MUST keep has_rt_traversal == false.
    gm = empty_gm;
    gm.diag_psb_uma_admitted = 1;
    let ms = FrameMilestoneState::from_snapshots(&gm, &empty_ei, None, None, 0);
    assert!(ms.has_rt);
    assert!(!ms.has_rt_traversal);
    gm = empty_gm;
    gm.diag_shadow_admitted = 1;
    let ms = FrameMilestoneState::from_snapshots(&gm, &empty_ei, None, None, 0);
    assert!(ms.has_rt);
    assert!(!ms.has_rt_traversal);

    let rt_builder = crate::rt_control::RtTimestampsSnapshot {
        builder_dispatches: 5,
        ..Default::default()
    };
    let ms_builder =
        FrameMilestoneState::from_snapshots(&empty_gm, &empty_ei, Some(&rt_builder), None, 0);
    assert!(ms_builder.has_rt);
    assert!(!ms_builder.has_rt_traversal);

    let bvh_val = crate::rt_control::BvhValidationSnapshot {
        subranges_checked: 1,
        ..Default::default()
    };
    let ms_val = FrameMilestoneState::from_snapshots(&empty_gm, &empty_ei, None, Some(&bvh_val), 0);
    assert!(ms_val.has_rt);
    assert!(!ms_val.has_rt_traversal);

    // Traversal sets BOTH has_rt and has_rt_traversal via either rt_timestamps OR the
    // uninstrumented observed_rt_bvh_traversal_dispatches atomic counter.
    let rt_trav = crate::rt_control::RtTimestampsSnapshot {
        traversal_dispatches: 1,
        ..Default::default()
    };
    let ms_trav_ts =
        FrameMilestoneState::from_snapshots(&empty_gm, &empty_ei, Some(&rt_trav), None, 0);
    assert!(ms_trav_ts.has_rt);
    assert!(ms_trav_ts.has_rt_traversal);

    let ms_trav_atomic = FrameMilestoneState::from_snapshots(&empty_gm, &empty_ei, None, None, 1);
    assert!(ms_trav_atomic.has_rt);
    assert!(ms_trav_atomic.has_rt_traversal);
}

#[test]
fn clamped_patch_regions_stay_in_bounds_for_large_and_tiny_textures() {
    let large = sample_patch_regions(1920, 1080);
    assert_eq!(large[0].name, "center");
    assert_eq!(large[1].name, "intermediate");
    assert_eq!(large[2].name, "outer_top");
    assert_eq!(large[3].name, "outer_left");
    for r in large {
        assert_eq!(r.extent.width, 16);
        assert_eq!(r.extent.height, 16);
        assert!(r.offset.x + r.extent.width <= 1920);
        assert!(r.offset.y + r.extent.height <= 1080);
    }

    for (w, h) in [(1, 1), (4, 4), (8, 32), (32, 5)] {
        for r in sample_patch_regions(w, h) {
            assert!(r.extent.width >= 1 && r.extent.width <= w);
            assert!(r.extent.height >= 1 && r.extent.height <= h);
            assert!(r.offset.x + r.extent.width <= w);
            assert!(r.offset.y + r.extent.height <= h);
        }
    }
    let edge = clamp_patch_region("edge", 10, 10, 99, 99);
    assert_eq!(edge.offset, Offset3::new(0, 0, 0));
    assert_eq!(edge.extent, Extent3::new(10, 10, 1));
}

#[test]
fn decoders_handle_ldr_formats_with_row_padding() {
    // 2x2 RGBA8 with 256-byte row pitch.
    let mut raw_rgba = vec![0u8; 512];
    raw_rgba[0..4].copy_from_slice(&[0, 0, 0, 0]);
    raw_rgba[4..8].copy_from_slice(&[255, 0, 0, 255]);
    raw_rgba[256..260].copy_from_slice(&[0, 255, 0, 255]);
    raw_rgba[260..264].copy_from_slice(&[0, 0, 255, 255]); // center (1, 1)

    let DecodedStats::Color(stats) =
        decode_region_stats(&raw_rgba, 2, 2, 256, Format::R8G8B8A8Unorm).expect("decode rgba8")
    else {
        panic!("expected color stats");
    };
    assert_eq!(stats.pixel_count, 4);
    assert_eq!(stats.center_px, [0.0, 0.0, 1.0, 1.0]);
    assert!((stats.nonzero_pct - 75.0).abs() < 1e-4);
    assert_eq!(stats.nan_count, 0);
    assert_eq!(stats.inf_count, 0);

    // BGRA8 swaps R and B.
    let mut raw_bgra = vec![0u8; 256];
    raw_bgra[0..4].copy_from_slice(&[10, 20, 200, 255]); // B=10, G=20, R=200
    let DecodedStats::Color(bstats) =
        decode_region_stats(&raw_bgra, 1, 1, 256, Format::B8G8R8A8Unorm).expect("decode bgra8")
    else {
        panic!("expected color stats");
    };
    assert!((bstats.center_px[0] - 200.0 / 255.0).abs() < 1e-5);
    assert!((bstats.center_px[2] - 10.0 / 255.0).abs() < 1e-5);

    // R10G10B10A2Unorm.
    let packed = 1023u32 | (512u32 << 10) | (256u32 << 20) | (3u32 << 30);
    let mut raw_10 = vec![0u8; 256];
    raw_10[0..4].copy_from_slice(&packed.to_le_bytes());
    let DecodedStats::Color(s10) =
        decode_region_stats(&raw_10, 1, 1, 256, Format::R10G10B10A2Unorm).expect("decode rgb10a2")
    else {
        panic!("expected color stats");
    };
    assert!((s10.center_px[0] - 1.0).abs() < 1e-5);
    assert!((s10.center_px[1] - 512.0 / 1023.0).abs() < 1e-5);
    assert!((s10.center_px[3] - 1.0).abs() < 1e-5);
}

#[test]
fn decoders_handle_hdr_f16_nan_inf_r11g11b10f_and_f32() {
    // 2x1 RGBA16F: pixel 0 has finite HDR (4.0, 2.0, 0.5, 1.0); pixel 1 has NaN, +Inf, -Inf, 1.0.
    let mut raw_f16 = vec![0u8; 256];
    let p0 = [
        f32_to_f16_bits(4.0),
        f32_to_f16_bits(2.0),
        f32_to_f16_bits(0.5),
        f32_to_f16_bits(1.0),
    ];
    let p1 = [0x7E00u16, 0x7C00u16, 0xFC00u16, f32_to_f16_bits(1.0)];
    for (i, w) in p0.iter().chain(p1.iter()).enumerate() {
        raw_f16[i * 2..i * 2 + 2].copy_from_slice(&w.to_le_bytes());
    }
    let DecodedStats::Color(h16) =
        decode_region_stats(&raw_f16, 2, 1, 256, Format::R16G16B16A16Float)
            .expect("decode rgba16f")
    else {
        panic!("expected color stats");
    };
    assert_eq!(h16.nan_count, 1);
    assert_eq!(h16.inf_count, 2);
    assert!((h16.min[0] - 4.0).abs() < 1e-4);
    assert!((h16.max[0] - 4.0).abs() < 1e-4);
    assert!((h16.nonzero_pct - 100.0).abs() < 1e-4);

    // R11G11B10F: pixel 0 = (1.0, 2.0, 0.5), pixel 1 = (NaN, +Inf, subnormal).
    let mut raw_11 = vec![0u8; 256];
    let w0 = encode_r11g11b10_bits(15, 0, 16, 0, 14, 0);
    let w1 = encode_r11g11b10_bits(31, 1, 31, 0, 0, 1);
    raw_11[0..4].copy_from_slice(&w0.to_le_bytes());
    raw_11[4..8].copy_from_slice(&w1.to_le_bytes());
    let DecodedStats::Color(h11) =
        decode_region_stats(&raw_11, 2, 1, 256, Format::R11G11B10Float).expect("decode r11g11b10f")
    else {
        panic!("expected color stats");
    };
    assert_eq!(h11.nan_count, 1);
    assert_eq!(h11.inf_count, 1);
    assert!((h11.min[0] - 1.0).abs() < 1e-4);
    assert!((h11.min[1] - 2.0).abs() < 1e-4);
    assert!(h11.min[2] > 0.0 && h11.min[2] < 0.01);

    // R32G32B32A32Float.
    let mut raw_f32 = vec![0u8; 256];
    let vals = [12.5f32, 0.25, 3.0, 1.0];
    for (i, v) in vals.iter().enumerate() {
        raw_f32[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    let DecodedStats::Color(h32) =
        decode_region_stats(&raw_f32, 1, 1, 256, Format::R32G32B32A32Float)
            .expect("decode rgba32f")
    else {
        panic!("expected color stats");
    };
    assert_eq!(h32.center_px, vals);
    assert_eq!(h32.nan_count, 0);
    assert_eq!(h32.inf_count, 0);

    // Ensure HDR tonemapping produces valid opaque RGBA8 without panicking on NaN/Inf.
    let tm =
        convert_raw_to_export_rgba8(&raw_f16, 2, 1, 256, Format::R16G16B16A16Float, None, None)
            .expect("tonemap rgba16f");
    assert_eq!(tm.len(), 8);
    assert_eq!(tm[3], 255);
    assert_eq!(tm[7], 255);
}

#[test]
fn decoders_handle_depth_formats_against_zero_and_one_clears() {
    // 4x1 D32Float: [0.0, 1.0, 0.5, 0.25] -> 75% non-clear vs 0, 75% non-clear vs 1.
    let mut raw_d32 = vec![0u8; 256];
    for (i, d) in [0.0f32, 1.0, 0.5, 0.25].iter().enumerate() {
        raw_d32[i * 4..i * 4 + 4].copy_from_slice(&d.to_le_bytes());
    }
    let DecodedStats::Depth(ds32) =
        decode_region_stats(&raw_d32, 4, 1, 256, Format::D32Float).expect("decode d32f")
    else {
        panic!("expected depth stats");
    };
    assert!((ds32.min_depth - 0.0).abs() < 1e-6);
    assert!((ds32.max_depth - 1.0).abs() < 1e-6);
    assert!((ds32.center_depth - 0.5).abs() < 1e-6);
    assert!((ds32.non_clear_vs_0_pct - 75.0).abs() < 1e-4);
    assert!((ds32.non_clear_vs_1_pct - 75.0).abs() < 1e-4);

    // 2x1 D16Unorm: [0, 65535] -> reverse-Z/standard-Z clears.
    let mut raw_d16 = vec![0u8; 256];
    raw_d16[0..2].copy_from_slice(&0u16.to_le_bytes());
    raw_d16[2..4].copy_from_slice(&65_535u16.to_le_bytes());
    let DecodedStats::Depth(ds16) =
        decode_region_stats(&raw_d16, 2, 1, 256, Format::D16Unorm).expect("decode d16")
    else {
        panic!("expected depth stats");
    };
    assert!((ds16.min_depth - 0.0).abs() < 1e-6);
    assert!((ds16.max_depth - 1.0).abs() < 1e-6);
    assert!((ds16.non_clear_vs_0_pct - 50.0).abs() < 1e-4);
    assert!((ds16.non_clear_vs_1_pct - 50.0).abs() < 1e-4);

    // 2x1 D24UnormS8Uint: high stencil byte ignored when decoding 24-bit depth plane.
    let mut raw_d24 = vec![0u8; 256];
    let p0 = 0xAA00_0000u32; // depth = 0.0, stencil = 0xAA
    let p1 = 0x55FF_FFFFu32; // depth = 1.0, stencil = 0x55
    raw_d24[0..4].copy_from_slice(&p0.to_le_bytes());
    raw_d24[4..8].copy_from_slice(&p1.to_le_bytes());
    let DecodedStats::Depth(ds24) =
        decode_region_stats(&raw_d24, 2, 1, 256, Format::D24UnormS8Uint).expect("decode d24s8")
    else {
        panic!("expected depth stats");
    };
    assert!((ds24.min_depth - 0.0).abs() < 1e-6);
    assert!((ds24.max_depth - 1.0).abs() < 1e-6);
    assert!((ds24.non_clear_vs_0_pct - 50.0).abs() < 1e-4);
    assert!((ds24.non_clear_vs_1_pct - 50.0).abs() < 1e-4);

    // Spec confirms combined depth-stencil uses single-aspect Depth copy with 4 bytes/texel.
    let spec = inspect_format_spec(Format::D32FloatS8Uint).expect("d32s8 spec");
    assert_eq!(spec.class, FormatClass::Depth);
    assert_eq!(spec.aspect, TextureAspect::Depth);
    assert_eq!(spec.bytes_per_texel, 4);
}

#[test]
fn png_encoder_produces_valid_ihdr_idat_iend_and_matches_estimate() {
    let rgba = vec![
        255u8, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
    ];
    let png = encode_rgba_png(2, 2, &rgba).expect("encode 2x2 png");
    let est = estimate_rgba_png_bytes(2, 2).expect("estimate png bytes");
    assert_eq!(png.len() as u64, est);
    assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));
    assert_eq!(&png[12..16], b"IHDR");
    assert_eq!(u32::from_be_bytes([png[16], png[17], png[18], png[19]]), 2);
    assert_eq!(u32::from_be_bytes([png[20], png[21], png[22], png[23]]), 2);
    assert_eq!(png[24], 8); // bit depth
    assert_eq!(png[25], 6); // RGBA
    assert_eq!(&png[37..41], b"IDAT");
    assert_eq!(&png[png.len() - 8..png.len() - 4], b"IEND");
}

#[test]
fn producer_consumer_graph_and_json_escape_non_finite_floats() {
    let passes = vec![
        PassRecord {
            pass_ordinal: 0,
            kind: "graphics_pass",
            submission_index: 0,
            rtvs: Vec::new(),
            dsv: None,
            writes: vec![10, 20],
            reads: Vec::new(),
            viewport: None,
            scissor: None,
            depth_test: Some(true),
            depth_write: Some(true),
            blend0_enabled: Some(false),
            write_mask0: Some(0xF),
            pso_ordinal: Some(7),
            pso_hash: None,
            pso_stage: Some("graphics"),
            draw_count: 3,
            indirect_count: 1,
            dispatch_count: 0,
            pso_draws: Vec::new(),
            pso_draws_truncated: false,
            indirect_args: Vec::new(),
        },
        PassRecord {
            pass_ordinal: 1,
            kind: "copy",
            submission_index: 0,
            rtvs: Vec::new(),
            dsv: None,
            writes: vec![30],
            reads: vec![10],
            viewport: None,
            scissor: None,
            depth_test: None,
            depth_write: None,
            blend0_enabled: None,
            write_mask0: None,
            pso_ordinal: None,
            pso_hash: None,
            pso_stage: None,
            draw_count: 0,
            indirect_count: 0,
            dispatch_count: 0,
            pso_draws: Vec::new(),
            pso_draws_truncated: false,
            indirect_args: Vec::new(),
        },
        PassRecord {
            pass_ordinal: 2,
            kind: "present",
            submission_index: 1,
            rtvs: Vec::new(),
            dsv: None,
            writes: Vec::new(),
            reads: vec![30],
            viewport: None,
            scissor: None,
            depth_test: None,
            depth_write: None,
            blend0_enabled: None,
            write_mask0: None,
            pso_ordinal: None,
            pso_hash: None,
            pso_stage: None,
            draw_count: 0,
            indirect_count: 0,
            dispatch_count: 0,
            pso_draws: Vec::new(),
            pso_draws_truncated: false,
            indirect_args: Vec::new(),
        },
    ];
    let graph = build_producer_consumer_graph(&passes);
    assert_eq!(graph.len(), 3);
    assert_eq!(graph[0].tex_id, 10);
    assert_eq!(graph[0].producers, vec![0]);
    assert_eq!(graph[0].consumers, vec![1]);
    assert_eq!(graph[1].tex_id, 20);
    assert_eq!(graph[1].producers, vec![0]);
    assert!(graph[1].consumers.is_empty());
    assert_eq!(graph[2].tex_id, 30);
    assert_eq!(graph[2].producers, vec![1]);
    assert_eq!(graph[2].consumers, vec![2]);

    let report = super::graph::FrameInspectReport {
        start_frame: 10,
        end_frame: 10,
        truncated: false,
        bytes_used: 4096,
        max_bytes: 8192,
        png_targets_limit: 2,
        png_exports_written: 0,
        skip_deltas: SkipCounterDeltas {
            unavailable_pso_draws: 1,
            unavailable_pso_dispatches: 2,
            inline_va_draws: 3,
            inline_va_dispatches: 4,
            unbounded_psb_bitcast_draws: 5,
            unbounded_psb_bitcast_dispatches: 6,
            rt_stage_gated_dispatches: 0,
        },
        skip_events: vec![CapturedSkipEvent {
            class: "inline_va_draws",
            pso_ordinal: Some(7),
            reason: "unrooted_bda",
            pso_hash: None,
            rt_kind: None,
            enclosing_pass_ordinal: Some(0),
            submission_index: 3,
            preceding_pass_ordinal: Some(0),
            bound_uavs: vec![11, 12],
            unclamped_root_params: Vec::new(),
            bound_root_buffers: Vec::new(),
            bound_table_buffers: Vec::new(),
            mutating_root_params: Vec::new(),
            mutating_unknown_root: false,
            dispatch_grid: None,
        }],
        passes,
        graph,
        targets: vec![super::graph::TargetReport {
            tex_id: 10,
            role: "hdr_color",
            width: 1,
            height: 1,
            sample_count: 1,
            format: Format::R16G16B16A16Float,
            tracked_state: ResourceState::Common,
            skip_reason: None,
            patches: vec![super::graph::PatchSampleReport {
                name: "center",
                offset: [0, 0],
                extent: [1, 1],
                stats: Some(DecodedStats::Color(super::decode::ColorStats {
                    pixel_count: 1,
                    min: [f32::NAN, f32::INFINITY, 0.0, 1.0],
                    max: [f32::NAN, f32::NEG_INFINITY, 0.0, 1.0],
                    mean: [f32::NAN, 0.0, 0.0, 1.0],
                    center_px: [f32::NAN, f32::INFINITY, 0.0, 1.0],
                    nonzero_pct: 100.0,
                    nan_count: 1,
                    inf_count: 1,
                })),
                skip_reason: None,
            }],
            depth_summary: None,
            integer_summary: None,
            png_file: None,
            png_skip_reason: Some("budget_exceeded"),
        }],
        pass_boundary_samples: Vec::new(),
        descriptor_slot_samples: Vec::new(),
        buffer_samples: Vec::new(),
        rt_timestamps: None,
        bvh_telemetry: None,
        bvh_rays: None,
        bvh_validation: None,
    };
    let json = serialize_report_json(&report);
    assert!(json.contains("\"pso_draws\":[]"));
    assert!(json.contains("\"pso_draws_truncated\":false"));
    assert!(json.contains("\"pass_boundary_samples\": []"));
    assert!(json.contains("\"descriptor_slot_samples\": []"));
    assert!(json.contains("\"buffer_samples\": []"));
    assert!(json.contains("\"sample_timing\": \"end_of_frame\""));
    assert!(json.contains("\"inline_va_draws\":3"));
    assert!(json.contains("\"enclosing_pass_ordinal\":0"));
    assert!(json.contains("\"submission_index\":3"));
    assert!(json.contains("\"preceding_pass_ordinal\":0"));
    assert!(json.contains("\"bound_uavs\":[11,12]"));
    assert!(json.contains("\"schema_version\": 1"));
    assert!(!json.contains("NaN"), "JSON must never contain literal NaN");
    assert!(
        !json.contains("Infinity"),
        "JSON must never contain literal Infinity"
    );
}

#[test]
fn skip_counter_deltas_use_saturating_sub() {
    let start = GpuExecutionMilestonesSnapshot {
        unavailable_pso_draws_skipped: 5,
        inline_va_dispatches_skipped: 10,
        ..Default::default()
    };
    let end = GpuExecutionMilestonesSnapshot {
        unavailable_pso_draws_skipped: 8,
        unavailable_pso_dispatches_skipped: 2,
        inline_va_draws_skipped: 3,
        inline_va_dispatches_skipped: 7, // smaller than start -> saturates to 0
        unbounded_psb_bitcast_draws_skipped: 4,
        unbounded_psb_bitcast_dispatches_skipped: 6,
        ..start
    };
    let d = compute_skip_counter_deltas(start, end);
    assert_eq!(d.unavailable_pso_draws, 3);
    assert_eq!(d.unavailable_pso_dispatches, 2);
    assert_eq!(d.inline_va_draws, 3);
    assert_eq!(d.inline_va_dispatches, 0);
    assert_eq!(d.unbounded_psb_bitcast_draws, 4);
    assert_eq!(d.unbounded_psb_bitcast_dispatches, 6);
}

/// `(width, bytes_per_texel, tightly packed rows)` of a texture's simulated contents.
type TextureFixture = (u32, u32, Vec<u8>);

/// Recording wrapper around `MockHost` that asserts zero transfers inside render passes and logs
/// texture barriers and fence waits.
struct TrackingMockHost {
    inner: MockHost,
    in_pass: AtomicBool,
    transfers_in_pass: AtomicUsize,
    fence_waits: AtomicUsize,
    barriers: Mutex<Vec<(TextureId, TextureAspect, ResourceState, ResourceState)>>,
    copy_aspects: Mutex<Vec<(TextureId, TextureAspect, Offset3, Extent3)>>,
    /// Texel contents (`width`, `bytes_per_texel`, tightly packed rows) injected into the staging
    /// buffer when a registered texture is copied out, simulating compute-written UAV data that
    /// `MockHost` does not model.
    fixtures: Mutex<HashMap<TextureId, TextureFixture>>,
    /// Ordered log of barrier/copy/render-pass/draw host calls (`barriers:<before>-><after>`,
    /// `copy_t2b`, `begin_pass`, `end_pass`, `draw`).
    events: Mutex<Vec<String>>,
    buffers_created: AtomicUsize,
    buffers_destroyed: AtomicUsize,
    /// Fixture swapped in for a texture when `end_render_pass` runs, simulating a pass that
    /// overwrote the render target.
    fixture_on_end_pass: Mutex<Option<(TextureId, TextureFixture)>>,
    /// Raw buffer contents injected on `copy_buffer` (flushed on `submit`) for readback tests.
    buffer_fixtures: Mutex<HashMap<gantry_host_api::BufferId, Vec<u8>>>,
    /// Deferred fixture writes recorded by `copy_buffer` and applied after `inner.submit`.
    pending_buffer_copies: Mutex<Vec<(gantry_host_api::BufferId, u64, Vec<u8>)>>,
    /// Optional host-BDA overrides returned by `buffer_address`.
    buffer_addrs: Mutex<HashMap<gantry_host_api::BufferId, u64>>,
}

impl TrackingMockHost {
    fn new() -> Self {
        Self {
            inner: MockHost::new(),
            in_pass: AtomicBool::new(false),
            transfers_in_pass: AtomicUsize::new(0),
            fence_waits: AtomicUsize::new(0),
            barriers: Mutex::new(Vec::new()),
            copy_aspects: Mutex::new(Vec::new()),
            fixtures: Mutex::new(HashMap::new()),
            events: Mutex::new(Vec::new()),
            buffers_created: AtomicUsize::new(0),
            buffers_destroyed: AtomicUsize::new(0),
            fixture_on_end_pass: Mutex::new(None),
            buffer_fixtures: Mutex::new(HashMap::new()),
            pending_buffer_copies: Mutex::new(Vec::new()),
            buffer_addrs: Mutex::new(HashMap::new()),
        }
    }
}

impl HostGpu for TrackingMockHost {
    fn adapter_info(&self) -> &AdapterInfo {
        self.inner.adapter_info()
    }
    fn device_info(&self) -> DeviceInfo {
        self.inner.device_info()
    }
    fn features(&self) -> &Features {
        self.inner.features()
    }
    fn create_buffer(
        &self,
        desc: &gantry_host_api::resource::BufferDesc,
    ) -> GpuResult<gantry_host_api::BufferId> {
        self.buffers_created.fetch_add(1, Ordering::Relaxed);
        self.inner.create_buffer(desc)
    }
    fn destroy_buffer(&self, id: gantry_host_api::BufferId) {
        self.buffers_destroyed.fetch_add(1, Ordering::Relaxed);
        self.inner.destroy_buffer(id)
    }
    fn buffer_desc(
        &self,
        id: gantry_host_api::BufferId,
    ) -> GpuResult<gantry_host_api::resource::BufferDesc> {
        self.inner.buffer_desc(id)
    }
    fn buffer_address(
        &self,
        id: gantry_host_api::BufferId,
    ) -> GpuResult<gantry_host_api::resource::GpuAddress> {
        if let Some(&addr) = self.buffer_addrs.lock().unwrap().get(&id) {
            // Confirm the buffer is still alive on `inner` (returns Err once destroyed).
            let _ = self.inner.buffer_desc(id)?;
            return Ok(addr);
        }
        self.inner.buffer_address(id)
    }
    fn map_buffer(
        &self,
        id: gantry_host_api::BufferId,
        offset: u64,
        size: u64,
    ) -> GpuResult<gantry_host_api::resource::MappedRange<'_>> {
        self.inner.map_buffer(id, offset, size)
    }
    fn unmap_buffer(&self, range: gantry_host_api::resource::MappedRange<'_>) {
        self.inner.unmap_buffer(range)
    }
    fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
        self.inner.create_texture(desc)
    }
    fn destroy_texture(&self, id: TextureId) {
        self.inner.destroy_texture(id)
    }
    fn texture_desc(&self, id: TextureId) -> GpuResult<TextureDesc> {
        self.inner.texture_desc(id)
    }
    fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
        self.inner.create_texture_view(desc)
    }
    fn destroy_texture_view(&self, id: TextureViewId) {
        self.inner.destroy_texture_view(id)
    }
    fn create_descriptor_heap(
        &self,
        desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
    ) -> GpuResult<gantry_host_api::DescriptorHeapId> {
        self.inner.create_descriptor_heap(desc)
    }
    fn destroy_descriptor_heap(&self, id: gantry_host_api::DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(id)
    }
    fn write_descriptors(
        &self,
        heap: gantry_host_api::DescriptorHeapId,
        first: u32,
        descs: &[gantry_host_api::descriptor::Descriptor],
    ) -> GpuResult<()> {
        self.inner.write_descriptors(heap, first, descs)
    }
    fn copy_descriptors(
        &self,
        copies: &[gantry_host_api::descriptor::DescriptorCopy],
    ) -> GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }
    fn descriptors_written(&self, range: gantry_host_api::descriptor::DescriptorRange) {
        self.inner.descriptors_written(range)
    }
    fn create_root_signature(
        &self,
        desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
    ) -> GpuResult<gantry_host_api::RootSignatureId> {
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, id: gantry_host_api::RootSignatureId) {
        self.inner.destroy_root_signature(id)
    }
    fn create_graphics_pipeline(
        &self,
        desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
    ) -> GpuResult<gantry_host_api::GraphicsPipelineId> {
        self.inner.create_graphics_pipeline(desc)
    }
    fn destroy_graphics_pipeline(&self, id: gantry_host_api::GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(id)
    }
    fn create_compute_pipeline(
        &self,
        desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
    ) -> GpuResult<gantry_host_api::ComputePipelineId> {
        self.inner.create_compute_pipeline(desc)
    }
    fn destroy_compute_pipeline(&self, id: gantry_host_api::ComputePipelineId) {
        self.inner.destroy_compute_pipeline(id)
    }
    fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
        self.inner.create_command_list(kind)
    }
    fn destroy_command_list(&self, id: CommandListId) {
        self.inner.destroy_command_list(id)
    }
    fn begin_command_list(&self, id: CommandListId) -> GpuResult<()> {
        self.inner.begin_command_list(id)
    }
    fn end_command_list(&self, id: CommandListId) -> GpuResult<()> {
        self.inner.end_command_list(id)
    }
    fn reset_command_list(&self, id: CommandListId) -> GpuResult<()> {
        self.inner.reset_command_list(id)
    }
    fn barriers(&self, id: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
        for b in barriers {
            if let BarrierTarget::Texture {
                texture,
                subresource,
            } = b.target
            {
                self.barriers.lock().unwrap().push((
                    texture,
                    subresource.aspect,
                    b.before,
                    b.after,
                ));
                self.events
                    .lock()
                    .unwrap()
                    .push(format!("barriers:{:?}->{:?}", b.before, b.after));
            }
        }
        self.inner.barriers(id, barriers)
    }
    fn copy_buffer(
        &self,
        id: CommandListId,
        copy: &gantry_host_api::command::BufferCopy,
    ) -> GpuResult<()> {
        if self.in_pass.load(Ordering::Relaxed) {
            self.transfers_in_pass.fetch_add(1, Ordering::Relaxed);
        }
        self.inner.copy_buffer(id, copy)?;
        if let Some(data) = self
            .buffer_fixtures
            .lock()
            .unwrap()
            .get(&copy.src.buffer)
            .cloned()
        {
            let start = copy.src.offset as usize;
            let len = copy.src.size as usize;
            if let Some(slice) = data.get(start..start + len) {
                self.pending_buffer_copies.lock().unwrap().push((
                    copy.dst_buffer,
                    copy.dst_offset,
                    slice.to_vec(),
                ));
            }
        }
        Ok(())
    }
    fn copy_texture(&self, id: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
        if self.in_pass.load(Ordering::Relaxed) {
            self.transfers_in_pass.fetch_add(1, Ordering::Relaxed);
        }
        self.inner.copy_texture(id, copy)
    }
    fn copy_buffer_to_texture(&self, id: CommandListId, copy: &BufferTextureCopy) -> GpuResult<()> {
        if self.in_pass.load(Ordering::Relaxed) {
            self.transfers_in_pass.fetch_add(1, Ordering::Relaxed);
        }
        self.inner.copy_buffer_to_texture(id, copy)
    }
    fn copy_texture_to_buffer(&self, id: CommandListId, copy: &BufferTextureCopy) -> GpuResult<()> {
        if self.in_pass.load(Ordering::Relaxed) {
            self.transfers_in_pass.fetch_add(1, Ordering::Relaxed);
        }
        self.copy_aspects.lock().unwrap().push((
            copy.texture.texture,
            copy.texture.subresource.aspect,
            copy.texture.offset,
            copy.extent,
        ));
        self.events.lock().unwrap().push("copy_t2b".to_string());
        self.inner.copy_texture_to_buffer(id, copy)?;
        if let Some((tex_w, bpt, data)) = self
            .fixtures
            .lock()
            .unwrap()
            .get(&copy.texture.texture)
            .cloned()
        {
            let row_bytes = (copy.extent.width * bpt) as usize;
            let total = u64::from(copy.slice_pitch);
            let mut mapped = self.inner.map_buffer(copy.buffer, 0, total)?;
            for y in 0..copy.extent.height {
                let src =
                    (((copy.texture.offset.y + y) * tex_w + copy.texture.offset.x) * bpt) as usize;
                let dst = copy.buffer_offset + u64::from(y) * u64::from(copy.row_pitch);
                mapped.write(dst, &data[src..src + row_bytes])?;
            }
            self.inner.unmap_buffer(mapped);
        }
        Ok(())
    }
    fn clear_render_target(
        &self,
        id: CommandListId,
        view: TextureViewId,
        color: [f32; 4],
    ) -> GpuResult<()> {
        self.inner.clear_render_target(id, view, color)
    }
    fn clear_depth_stencil(
        &self,
        id: CommandListId,
        view: TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> GpuResult<()> {
        self.inner.clear_depth_stencil(id, view, depth, stencil)
    }
    fn begin_render_pass(
        &self,
        id: CommandListId,
        desc: &gantry_host_api::command::RenderPassDesc<'_>,
    ) -> GpuResult<()> {
        self.in_pass.store(true, Ordering::Relaxed);
        self.events.lock().unwrap().push("begin_pass".to_string());
        self.inner.begin_render_pass(id, desc)
    }
    fn end_render_pass(&self, id: CommandListId) -> GpuResult<()> {
        self.in_pass.store(false, Ordering::Relaxed);
        self.events.lock().unwrap().push("end_pass".to_string());
        if let Some((tex, fixture)) = self.fixture_on_end_pass.lock().unwrap().take() {
            self.fixtures.lock().unwrap().insert(tex, fixture);
        }
        self.inner.end_render_pass(id)
    }
    fn set_descriptor_heaps(
        &self,
        id: CommandListId,
        heaps: &[gantry_host_api::DescriptorHeapId],
    ) -> GpuResult<()> {
        self.inner.set_descriptor_heaps(id, heaps)
    }
    fn bind_graphics_pipeline(
        &self,
        id: CommandListId,
        pipe: gantry_host_api::GraphicsPipelineId,
    ) -> GpuResult<()> {
        self.inner.bind_graphics_pipeline(id, pipe)
    }
    fn bind_compute_pipeline(
        &self,
        id: CommandListId,
        pipe: gantry_host_api::ComputePipelineId,
    ) -> GpuResult<()> {
        self.inner.bind_compute_pipeline(id, pipe)
    }
    fn set_root_constants(
        &self,
        id: CommandListId,
        constants: gantry_host_api::command::RootConstants<'_>,
    ) -> GpuResult<()> {
        self.inner.set_root_constants(id, constants)
    }
    fn set_root_descriptor(
        &self,
        id: CommandListId,
        desc: gantry_host_api::command::RootDescriptor,
    ) -> GpuResult<()> {
        self.inner.set_root_descriptor(id, desc)
    }
    fn set_descriptor_table(
        &self,
        id: CommandListId,
        table: gantry_host_api::command::DescriptorTable<'_>,
    ) -> GpuResult<()> {
        self.inner.set_descriptor_table(id, table)
    }
    fn set_viewports(
        &self,
        id: CommandListId,
        viewports: &[gantry_host_api::command::Viewport],
    ) -> GpuResult<()> {
        self.inner.set_viewports(id, viewports)
    }
    fn set_scissors(
        &self,
        id: CommandListId,
        scissors: &[gantry_host_api::command::ScissorRect],
    ) -> GpuResult<()> {
        self.inner.set_scissors(id, scissors)
    }
    fn set_vertex_buffers(
        &self,
        id: CommandListId,
        first: u32,
        views: &[gantry_host_api::command::VertexBufferView],
    ) -> GpuResult<()> {
        self.inner.set_vertex_buffers(id, first, views)
    }
    fn set_index_buffer(
        &self,
        id: CommandListId,
        view: gantry_host_api::command::IndexBufferView,
    ) -> GpuResult<()> {
        self.inner.set_index_buffer(id, view)
    }
    fn draw(&self, id: CommandListId, args: gantry_host_api::command::DrawArgs) -> GpuResult<()> {
        self.events.lock().unwrap().push("draw".to_string());
        self.inner.draw(id, args)
    }
    fn draw_indexed(
        &self,
        id: CommandListId,
        args: gantry_host_api::command::DrawIndexedArgs,
    ) -> GpuResult<()> {
        self.inner.draw_indexed(id, args)
    }
    fn dispatch(
        &self,
        id: CommandListId,
        args: gantry_host_api::command::DispatchArgs,
    ) -> GpuResult<()> {
        self.events.lock().unwrap().push("dispatch".to_string());
        self.inner.dispatch(id, args)
    }
    fn dispatch_indirect(
        &self,
        id: CommandListId,
        addr: gantry_host_api::GpuAddress,
    ) -> GpuResult<()> {
        self.events
            .lock()
            .unwrap()
            .push("dispatch_indirect".to_string());
        self.inner.dispatch_indirect(id, addr)
    }
    fn dispatch_indirect_ex(
        &self,
        _id: CommandListId,
        _args: gantry_host_api::command::IndirectArgs,
    ) -> GpuResult<()> {
        self.events
            .lock()
            .unwrap()
            .push("dispatch_indirect_ex".to_string());
        Ok(())
    }
    fn create_fence(&self, initial: u64) -> GpuResult<FenceId> {
        self.inner.create_fence(initial)
    }
    fn destroy_fence(&self, id: FenceId) {
        self.inner.destroy_fence(id)
    }
    fn fence_value(&self, id: FenceId) -> GpuResult<u64> {
        self.inner.fence_value(id)
    }
    fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
        self.inner.submit(desc)?;
        let pending = std::mem::take(&mut *self.pending_buffer_copies.lock().unwrap());
        for (dst_buffer, dst_offset, bytes) in pending {
            let mut mapped = self
                .inner
                .map_buffer(dst_buffer, dst_offset, bytes.len() as u64)?;
            mapped.write(0, &bytes)?;
            self.inner.unmap_buffer(mapped);
        }
        Ok(())
    }
    fn wait_fence(&self, id: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
        self.fence_waits.fetch_add(1, Ordering::Relaxed);
        self.inner.wait_fence(id, value, timeout_ns)
    }
    fn wait_idle(&self) -> GpuResult<()> {
        self.inner.wait_idle()
    }
    fn create_swapchain(
        &self,
        desc: &gantry_host_api::swapchain::SwapchainDesc,
    ) -> GpuResult<SwapchainId> {
        self.inner.create_swapchain(desc)
    }
    fn destroy_swapchain(&self, swapchain: SwapchainId) {
        self.inner.destroy_swapchain(swapchain)
    }
    fn swapchain_info(
        &self,
        swapchain: SwapchainId,
    ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
        self.inner.swapchain_info(swapchain)
    }
    fn acquire_next_image(
        &self,
        swapchain: SwapchainId,
        timeout_ns: Option<u64>,
    ) -> GpuResult<gantry_host_api::swapchain::AcquiredImage> {
        self.inner.acquire_next_image(swapchain, timeout_ns)
    }
    fn present(
        &self,
        swapchain: SwapchainId,
        image: gantry_host_api::swapchain::AcquiredImage,
    ) -> GpuResult<gantry_host_api::swapchain::PresentResult> {
        self.inner.present(swapchain, image)
    }
    fn resize_swapchain(
        &self,
        swapchain: SwapchainId,
        width: u32,
        height: u32,
    ) -> GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
        self.inner.resize_swapchain(swapchain, width, height)
    }
}

#[test]
fn mock_host_end_to_end_capture_barriers_depth_skips_and_budget() {
    let tracking = Arc::new(TrackingMockHost::new());
    let host: Arc<dyn HostGpu> = tracking.clone();
    let tracker = UploadTracker::default();

    let color_desc = TextureDesc::texture_2d(
        32,
        32,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            render_target: true,
            copy_source: true,
            copy_dest: true,
            ..TextureUsage::NONE
        },
    )
    .in_memory(MemoryClass::Device)
    .starting_in(ResourceState::Undefined);
    let color_tex = host.create_texture(&color_desc).expect("color tex");
    let color_view = host
        .create_texture_view(&TextureViewDesc {
            texture: color_tex,
            format: Format::R8G8B8A8Unorm,
            dimension: TextureViewDimension::D2,
            aspect: TextureAspect::Color,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        })
        .expect("color view");
    let color_res = new_resource(
        Arc::clone(&host),
        ResourceHandle::Texture {
            id: color_tex,
            format: Format::R8G8B8A8Unorm,
        },
        D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            32,
            32,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        0,
        &tracker,
    );
    color_res
        .state
        .inner
        .set_tracked_texture_state(ResourceState::Undefined);

    let d24_desc = TextureDesc::texture_2d(
        16,
        16,
        Format::D24UnormS8Uint,
        TextureUsage {
            depth_stencil: true,
            copy_source: true,
            ..TextureUsage::NONE
        },
    )
    .in_memory(MemoryClass::Device)
    .starting_in(ResourceState::DepthStencilWrite);
    let d24_tex = host.create_texture(&d24_desc).expect("d24 tex");
    let d24_view = host
        .create_texture_view(&TextureViewDesc {
            texture: d24_tex,
            format: Format::D24UnormS8Uint,
            dimension: TextureViewDimension::D2,
            aspect: TextureAspect::DepthStencil,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        })
        .expect("d24 view");
    let d24_res = new_resource(
        Arc::clone(&host),
        ResourceHandle::Texture {
            id: d24_tex,
            format: Format::D24UnormS8Uint,
        },
        D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_D24_UNORM_S8_UINT,
            16,
            16,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        ),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        0,
        &tracker,
    );
    d24_res
        .state
        .inner
        .set_tracked_texture_state(ResourceState::DepthStencilWrite);

    let nocopy_tex = host
        .create_texture(
            &TextureDesc::texture_2d(
                16,
                16,
                Format::D32Float,
                TextureUsage {
                    depth_stencil: true,
                    copy_source: false,
                    ..TextureUsage::NONE
                },
            )
            .in_memory(MemoryClass::Device),
        )
        .expect("nocopy tex");
    let nocopy_res = new_resource(
        Arc::clone(&host),
        ResourceHandle::Texture {
            id: nocopy_tex,
            format: Format::D32Float,
        },
        D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_D32_FLOAT,
            16,
            16,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        ),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        0,
        &tracker,
    );

    let msaa_tex = host
        .create_texture(&{
            let mut d = TextureDesc::texture_2d(
                16,
                16,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    render_target: true,
                    copy_source: true,
                    ..TextureUsage::NONE
                },
            )
            .in_memory(MemoryClass::Device);
            d.sample_count = 4;
            d
        })
        .expect("msaa tex");
    let mut msaa_d3d = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        16,
        16,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    );
    msaa_d3d.sample_desc.count = 4;
    let msaa_res = new_resource(
        Arc::clone(&host),
        ResourceHandle::Texture {
            id: msaa_tex,
            format: Format::R8G8B8A8Unorm,
        },
        msaa_d3d,
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        0,
        &tracker,
    );

    // Populate a synthetic capture directly (avoids touching global OnceLock PHASE).
    let hkey = super::host_key(&host);
    let foreign_mock: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let foreign_tex = foreign_mock
        .create_texture(
            &TextureDesc::texture_2d(
                8,
                8,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    render_target: true,
                    copy_source: true,
                    ..TextureUsage::NONE
                },
            )
            .in_memory(MemoryClass::Device),
        )
        .expect("foreign tex");
    let foreign_res = new_resource(
        Arc::clone(&foreign_mock),
        ResourceHandle::Texture {
            id: foreign_tex,
            format: Format::R8G8B8A8Unorm,
        },
        D3D12_RESOURCE_DESC::texture_2d(
            DXGI_FORMAT_R8G8B8A8_UNORM,
            8,
            8,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        0,
        &tracker,
    );
    let foreign_hkey = super::host_key(&foreign_mock);

    let mut cap = ActiveCapture::new(3, GpuExecutionMilestonesSnapshot::default());
    cap.retain_texture_inner(hkey, color_tex, &color_res.state.inner, true, false);
    cap.retain_texture_inner(hkey, d24_tex, &d24_res.state.inner, false, true);
    cap.retain_texture_inner(hkey, nocopy_tex, &nocopy_res.state.inner, false, true);
    cap.retain_texture_inner(hkey, msaa_tex, &msaa_res.state.inner, false, false);
    // Foreign-host texture with overlapping numeric TextureId must stay isolated and skipped
    // during finalization for `host`.
    cap.retain_texture_inner(
        foreign_hkey,
        foreign_tex,
        &foreign_res.state.inner,
        false,
        false,
    );
    cap.passes.push(PassRecord {
        pass_ordinal: 0,
        kind: "graphics_pass",
        submission_index: 0,
        rtvs: Vec::new(),
        dsv: None,
        writes: vec![crate::trace::opaque_texture_id(color_tex)],
        reads: Vec::new(),
        viewport: None,
        scissor: None,
        depth_test: Some(true),
        depth_write: Some(true),
        blend0_enabled: Some(false),
        write_mask0: Some(0xF),
        pso_ordinal: Some(1),
        pso_hash: None,
        pso_stage: Some("graphics"),
        draw_count: 1,
        indirect_count: 0,
        dispatch_count: 0,
        pso_draws: Vec::new(),
        pso_draws_truncated: false,
        indirect_args: Vec::new(),
    });
    let _ = (color_view, d24_view);
    // Simulate mid-frame release of `color_res` COM object while capture retains `Arc<ResourceInner>`.
    drop(color_res);

    let dir = unique_temp_dir("mock_e2e");
    let cfg = FrameInspectConfig {
        out_dir: dir.to_string_lossy().into_owned(),
        trigger_file: None,
        trigger_frame: Some(2),
        trigger_after_3d_frames: None,
        trigger_after_rt_frames: None,
        trigger_after_rt_traversal_frames: None,
        max_bytes: DEFAULT_MAX_BYTES,
        png_targets: 4,
        exit_after_capture: false,
        watch_tex_ids: Vec::new(),
        watch_desc_slots: Vec::new(),
        watch_psos: Vec::new(),
    };
    let report = finalize_capture(&host, &cfg, cap, 3, None);

    assert_eq!(
        report.targets.len(),
        4,
        "foreign-host texture must not be read back by finalizing host"
    );

    assert_eq!(tracking.transfers_in_pass.load(Ordering::Relaxed), 0);
    assert!(tracking.fence_waits.load(Ordering::Relaxed) >= 4);
    assert!(report.bytes_used <= cfg.max_bytes);
    assert!(
        report.png_exports_written >= 2,
        "expected >= 2 PNGs, got {}: {:?}",
        report.png_exports_written,
        report.targets
    );
    assert!(dir.join("frame_inspect.json").exists());

    // Verify barrier save/restore and Undefined -> Common promotion + DepthStencil barrier on D24S8.
    let barriers = tracking.barriers.lock().unwrap();
    assert!(barriers.iter().any(|&(t, a, before, after)| {
        t == color_tex
            && a == TextureAspect::Color
            && before == ResourceState::Undefined
            && after == ResourceState::CopySource
    }));
    assert!(barriers.iter().any(|&(t, a, before, after)| {
        t == color_tex
            && a == TextureAspect::Color
            && before == ResourceState::CopySource
            && after == ResourceState::Common
    }));
    assert!(barriers.iter().any(|&(t, a, before, after)| {
        t == d24_tex
            && a == TextureAspect::DepthStencil
            && before == ResourceState::DepthStencilWrite
            && after == ResourceState::CopySource
    }));
    assert!(barriers.iter().any(|&(t, a, before, after)| {
        t == d24_tex
            && a == TextureAspect::DepthStencil
            && before == ResourceState::CopySource
            && after == ResourceState::DepthStencilWrite
    }));
    assert_eq!(
        d24_res.state.inner.current_texture_state(),
        ResourceState::DepthStencilWrite
    );

    // Depth copy used single-aspect TextureAspect::Depth.
    let copies = tracking.copy_aspects.lock().unwrap();
    assert!(
        copies
            .iter()
            .any(|&(t, aspect, _, _)| t == d24_tex && aspect == TextureAspect::Depth)
    );
    drop(copies);
    drop(barriers);

    let nocopy_rep = report
        .targets
        .iter()
        .find(|t| t.tex_id == crate::trace::opaque_texture_id(nocopy_tex))
        .expect("nocopy report");
    assert_eq!(nocopy_rep.skip_reason, Some("not_copy_source"));

    let msaa_rep = report
        .targets
        .iter()
        .find(|t| t.tex_id == crate::trace::opaque_texture_id(msaa_tex))
        .expect("msaa report");
    assert_eq!(msaa_rep.skip_reason, Some("msaa"));

    // Hard budget ceiling test: max_bytes = 5000 allows at most 1 patch (4096B) and 0 PNGs.
    let mut cap_small = ActiveCapture::new(3, GpuExecutionMilestonesSnapshot::default());
    cap_small.retain_texture_inner(hkey, d24_tex, &d24_res.state.inner, false, true);
    let cfg_small = FrameInspectConfig {
        out_dir: dir.to_string_lossy().into_owned(),
        trigger_file: None,
        trigger_frame: Some(2),
        trigger_after_3d_frames: None,
        trigger_after_rt_frames: None,
        trigger_after_rt_traversal_frames: None,
        max_bytes: 5000,
        png_targets: 4,
        exit_after_capture: false,
        watch_tex_ids: Vec::new(),
        watch_desc_slots: Vec::new(),
        watch_psos: Vec::new(),
    };
    let report_small = finalize_capture(&host, &cfg_small, cap_small, 3, None);
    assert!(report_small.bytes_used <= 5000);
    assert_eq!(report_small.png_exports_written, 0);
    assert_eq!(
        report_small.targets[0].png_skip_reason,
        Some("budget_exceeded")
    );
    assert!(
        report_small.targets[0]
            .patches
            .iter()
            .any(|p| p.skip_reason == Some("budget_exceeded"))
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn harvest_attributes_pass_ordinal_and_local_skips() {
    // Exercise `harvest_submitted_command_list` directly through `ActiveCapture` logic
    // without touching process-global `PHASE`.
    let mock = Arc::new(MockHost::new());
    let host: Arc<dyn HostGpu> = mock.clone();
    let tex = host
        .create_texture(
            &TextureDesc::texture_2d(
                8,
                8,
                Format::R8G8B8A8Unorm,
                TextureUsage {
                    render_target: true,
                    copy_source: true,
                    ..TextureUsage::NONE
                },
            )
            .in_memory(MemoryClass::Device),
        )
        .expect("tex");
    let view = host
        .create_texture_view(&TextureViewDesc {
            texture: tex,
            format: Format::R8G8B8A8Unorm,
            dimension: TextureViewDimension::D2,
            aspect: TextureAspect::Color,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        })
        .expect("view");
    let hkey = super::host_key(&host);
    registries().views.write().unwrap().insert(
        (hkey, view),
        super::TextureViewMeta {
            kind: super::TextureViewKind::Rtv,
            tex_id: tex,
            width: 8,
            height: 8,
            format: Format::R8G8B8A8Unorm,
            base_mip: 2,
            base_layer: 1,
            is_depth: false,
        },
    );
    let rs = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs");
    let vs_code = gantry_host_api::pipeline::ShaderCode::Spirv(&[0x0723_0203]);
    let ps_code = gantry_host_api::pipeline::ShaderCode::Spirv(&[0x0723_0203]);
    let pipe_id = host
        .create_graphics_pipeline(&gantry_host_api::pipeline::GraphicsPipelineDesc {
            root_signature: rs,
            vertex: gantry_host_api::pipeline::ShaderDesc {
                stage: gantry_host_api::pipeline::ShaderStage::Vertex,
                code: vs_code,
                entry_point: "main",
            },
            fragment: gantry_host_api::pipeline::ShaderDesc {
                stage: gantry_host_api::pipeline::ShaderStage::Fragment,
                code: ps_code,
                entry_point: "main",
            },
            vertices: &[],
            topology: gantry_host_api::pipeline::PrimitiveTopology::TriangleList,
            render_targets: &[gantry_host_api::pipeline::RenderTargetState {
                format: Format::R8G8B8A8Unorm,
                blend: gantry_host_api::pipeline::BlendState::default(),
                write_mask: gantry_host_api::pipeline::ColorWriteMask::ALL,
            }],
            depth_format: None,
            depth: gantry_host_api::pipeline::DepthState::default(),
            raster: gantry_host_api::pipeline::RasterState::default(),
            sample_count: 1,
        })
        .expect("gfx pipe");
    registries().gfx_psos.write().unwrap().insert(
        (hkey, pipe_id),
        PsoInspectMeta {
            ordinal: Some(12),
            stage: "graphics",
            depth_test: Some(true),
            depth_write: Some(false),
            blend0_enabled: Some(true),
            write_mask0: Some(0xF),
        },
    );

    let ops = [
        ReplayOp::BindGraphicsPipeline(pipe_id),
        ReplayOp::BeginRenderPass {
            colors: vec![ColorAttachment {
                view,
                load: LoadOp::Load,
                store: StoreOp::Store,
                clear: [0.0; 4],
            }],
            depth: Option::<DepthAttachment>::None,
            area: None,
        },
        ReplayOp::Draw(gantry_host_api::command::DrawArgs {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0,
        }),
        ReplayOp::EndRenderPass,
    ];
    let skips = [LocalSkipEvent {
        class: "unavailable_pso_draws",
        pso_ordinal: Some(12),
        reason: "unsupported_shader",
        pso_hash: None,
        rt_kind: None,
        local_pass_index: Some(0),
        replay_op_index: 3,
        bound_uav_views: Vec::new(),
        unclamped_root_params: Vec::new(),
        bound_root_buffers: Vec::new(),
        bound_table_buffers: Vec::new(),
        mutating_root_params: Vec::new(),
        mutating_unknown_root: false,
        dispatch_grid: None,
    }];

    // Guarded directly via `harvest_into_capture` so parallel tests never fight over global PHASE.
    let mut cap = ActiveCapture::new(0, GpuExecutionMilestonesSnapshot::default());
    harvest_into_capture(&mut cap, &host, &ops, &skips, &super::HeapLookup::new());
    assert_eq!(cap.passes.len(), 1);
    assert_eq!(cap.passes[0].kind, "graphics_pass");
    assert_eq!(cap.passes[0].pso_ordinal, Some(12));
    assert_eq!(cap.passes[0].pso_stage, Some("graphics"));
    assert_eq!(cap.passes[0].rtvs.len(), 1);
    assert_eq!(cap.passes[0].rtvs[0].mip_level, 2);
    assert_eq!(cap.passes[0].rtvs[0].array_layer, 1);
    assert_eq!(cap.passes[0].draw_count, 1);
    assert_eq!(cap.passes[0].depth_test, Some(true));
    assert_eq!(cap.passes[0].depth_write, Some(false));
    assert_eq!(cap.passes[0].blend0_enabled, Some(true));
    assert_eq!(cap.passes[0].write_mask0, Some(0xF));
    assert_eq!(cap.skip_events.len(), 1);
    assert_eq!(cap.skip_events[0].class, "unavailable_pso_draws");
    assert_eq!(cap.skip_events[0].pso_ordinal, Some(12));
    assert_eq!(cap.skip_events[0].reason, "unsupported_shader");
    assert_eq!(cap.skip_events[0].enclosing_pass_ordinal, Some(0));
    assert_eq!(cap.skip_events[0].submission_index, 0);
    assert_eq!(cap.skip_events[0].preceding_pass_ordinal, None);
    assert!(cap.skip_events[0].bound_uavs.is_empty());

    registries().views.write().unwrap().remove(&(hkey, view));
    registries()
        .gfx_psos
        .write()
        .unwrap()
        .remove(&(hkey, pipe_id));
}

#[test]
fn metadata_registry_cap_prunes_dead_weaks_and_admits_priority_textures() {
    assert_eq!(super::MAX_METADATA_REGISTRY_ENTRIES, 131_072);

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let tracker = UploadTracker::default();
    let make_tex = || {
        let id = host
            .create_texture(
                &TextureDesc::texture_2d(
                    4,
                    4,
                    Format::R8G8B8A8Unorm,
                    TextureUsage {
                        render_target: true,
                        copy_source: true,
                        ..TextureUsage::NONE
                    },
                )
                .in_memory(MemoryClass::Device),
            )
            .expect("tex");
        let res = new_resource(
            Arc::clone(&host),
            ResourceHandle::Texture {
                id,
                format: Format::R8G8B8A8Unorm,
            },
            D3D12_RESOURCE_DESC::texture_2d(
                DXGI_FORMAT_R8G8B8A8_UNORM,
                4,
                4,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ),
            D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            MemoryClass::Device,
            0,
            &tracker,
        );
        (id, res)
    };

    let (id1, live1) = make_tex();
    let (id2, dead2) = make_tex();
    let (id3, live3) = make_tex();
    let (id4, live4) = make_tex();
    let (id_prio, prio) = make_tex();

    let hkey = super::host_key(&host);
    let mut map = HashMap::new();
    super::insert_texture_entry_with_cap(&mut map, (hkey, id1), &live1.state.inner, 2, false);
    super::insert_texture_entry_with_cap(&mut map, (hkey, id2), &dead2.state.inner, 2, false);
    assert_eq!(map.len(), 2);

    // Dead entry is pruned, making room for a new non-priority texture.
    drop(dead2);
    super::insert_texture_entry_with_cap(&mut map, (hkey, id3), &live3.state.inner, 2, false);
    assert_eq!(map.len(), 2);
    assert!(map.contains_key(&(hkey, id1)));
    assert!(!map.contains_key(&(hkey, id2)));
    assert!(map.contains_key(&(hkey, id3)));

    // Full of live entries: non-priority insert is dropped, priority insert is admitted.
    super::insert_texture_entry_with_cap(&mut map, (hkey, id4), &live4.state.inner, 2, false);
    assert!(!map.contains_key(&(hkey, id4)));
    super::insert_texture_entry_with_cap(&mut map, (hkey, id_prio), &prio.state.inner, 2, true);
    assert!(map.contains_key(&(hkey, id_prio)));
    assert_eq!(map.len(), 3);
}

// ---------------------------------------------------------------------------------------------
// Compute descriptor-table attribution and skip-event timeline fields (#782).
// ---------------------------------------------------------------------------------------------

use crate::heap::{CpuDescriptorSlot, HeapEntry, new_test_heap_entry};
use crate::trace::opaque_texture_id;
use gantry_host_api::DescriptorHeapId;
use gantry_host_api::command::DispatchArgs;
use gantry_host_api::descriptor::{Descriptor, DescriptorRange};

fn compute_test_texture(host: &Arc<dyn HostGpu>, usage: TextureUsage) -> TextureId {
    host.create_texture(
        &TextureDesc::texture_2d(8, 8, Format::R8G8B8A8Unorm, usage).in_memory(MemoryClass::Device),
    )
    .expect("tex")
}

/// Create a texture + view and register the view as `kind` in the inspector registry.
fn compute_test_view(
    host: &Arc<dyn HostGpu>,
    kind: super::TextureViewKind,
) -> (TextureId, TextureViewId) {
    let usage = TextureUsage {
        sampled: true,
        unordered_access: true,
        copy_source: true,
        ..TextureUsage::NONE
    };
    let tex = compute_test_texture(host, usage);
    let view = host
        .create_texture_view(&TextureViewDesc {
            texture: tex,
            format: Format::R8G8B8A8Unorm,
            dimension: TextureViewDimension::D2,
            aspect: TextureAspect::Color,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        })
        .expect("view");
    registries().views.write().unwrap().insert(
        (super::host_key(host), view),
        super::TextureViewMeta {
            kind,
            tex_id: tex,
            width: 8,
            height: 8,
            format: Format::R8G8B8A8Unorm,
            base_mip: 0,
            base_layer: 0,
            is_depth: false,
        },
    );
    (tex, view)
}

fn compute_test_heap(
    host: &Arc<dyn HostGpu>,
    descs: &[Descriptor],
) -> (DescriptorHeapId, Arc<HeapEntry>, super::HeapLookup) {
    let entry = new_test_heap_entry(host, u32::try_from(descs.len()).unwrap().max(1));
    {
        let mut slots = entry.slots.write().unwrap();
        for (slot, desc) in slots.iter_mut().zip(descs) {
            *slot = CpuDescriptorSlot::Shader(*desc);
        }
    }
    let id = entry.host_heap_id().expect("host heap");
    let mut lookup = super::HeapLookup::new();
    lookup.insert(id, Arc::clone(&entry));
    (id, entry, lookup)
}

fn compute_test_cleanup(host: &Arc<dyn HostGpu>, views: &[TextureViewId]) {
    let hkey = super::host_key(host);
    let mut map = registries().views.write().unwrap();
    for v in views {
        map.remove(&(hkey, *v));
    }
}

fn dispatch_op() -> ReplayOp {
    ReplayOp::Dispatch(DispatchArgs::new(1, 1, 1))
}

fn set_table(parameter: u32, heap: DescriptorHeapId, first: u32, count: u32) -> ReplayOp {
    ReplayOp::SetDescriptorTable {
        parameter,
        ranges: vec![DescriptorRange::new(heap, first, count)],
    }
}

#[test]
fn compute_pass_attributes_srv_and_uav_bindings_and_graph_edges() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let hkey = super::host_key(&host);
    let tracker = UploadTracker::default();
    let (srv_tex, srv_view) = compute_test_view(&host, super::TextureViewKind::Srv);
    let (uav_tex, uav_view) = compute_test_view(&host, super::TextureViewKind::Uav);
    // Register the UAV texture so compute-only outputs are retained; leave the SRV texture
    // registered too, to prove reads are NOT retained.
    let mut keep = Vec::new();
    for id in [srv_tex, uav_tex] {
        let res = new_resource(
            Arc::clone(&host),
            ResourceHandle::Texture {
                id,
                format: Format::R8G8B8A8Unorm,
            },
            D3D12_RESOURCE_DESC::texture_2d(
                DXGI_FORMAT_R8G8B8A8_UNORM,
                8,
                8,
                D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ),
            D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
            D3D12_HEAP_FLAG_NONE,
            MemoryClass::Device,
            0,
            &tracker,
        );
        super::insert_texture_entry(&host, id, &res.state.inner, false);
        keep.push(res);
    }
    let (heap_id, _entry, heaps) = compute_test_heap(
        &host,
        &[
            Descriptor::Texture(srv_view),
            Descriptor::StorageTexture(uav_view),
        ],
    );

    // Second dispatch re-flushes identical tables (as a dirty root flush does) and must merge.
    let ops = [
        set_table(0, heap_id, 0, 2),
        dispatch_op(),
        set_table(0, heap_id, 0, 2),
        dispatch_op(),
        // A later pass sampling the compute output.
        ReplayOp::DispatchIndirect(0),
    ];
    let mut cap = ActiveCapture::new(0, GpuExecutionMilestonesSnapshot::default());
    harvest_into_capture(&mut cap, &host, &ops, &[], &heaps);

    assert_eq!(
        cap.passes.len(),
        2,
        "identical re-flush must not split the pass"
    );
    let p0 = &cap.passes[0];
    assert_eq!(p0.kind, "compute");
    assert_eq!(p0.dispatch_count, 2);
    assert_eq!(p0.reads, vec![opaque_texture_id(srv_tex)]);
    assert_eq!(p0.writes, vec![opaque_texture_id(uav_tex)]);
    // The indirect dispatch inherits the still-bound tables.
    assert_eq!(cap.passes[1].reads, p0.reads);
    assert_eq!(cap.passes[1].writes, p0.writes);

    assert!(cap.retained_textures.contains_key(&(hkey, uav_tex)));
    assert!(
        !cap.retained_textures.contains_key(&(hkey, srv_tex)),
        "SRV reads must not consume the retained-texture budget"
    );

    let graph = build_producer_consumer_graph(&cap.passes);
    let uav_node = graph
        .iter()
        .find(|n| n.tex_id == opaque_texture_id(uav_tex))
        .expect("uav node");
    assert_eq!(uav_node.producers, vec![0, 1]);
    let srv_node = graph
        .iter()
        .find(|n| n.tex_id == opaque_texture_id(srv_tex))
        .expect("srv node");
    assert_eq!(srv_node.consumers, vec![0, 1]);
    assert!(srv_node.producers.is_empty());

    compute_test_cleanup(&host, &[srv_view, uav_view]);
    let mut map = registries().textures.write().unwrap();
    map.remove(&(hkey, srv_tex));
    map.remove(&(hkey, uav_tex));
}

#[test]
fn compute_table_overwrite_replaces_bindings_and_splits_dispatches() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let (tex_a, view_a) = compute_test_view(&host, super::TextureViewKind::Uav);
    let (tex_b, view_b) = compute_test_view(&host, super::TextureViewKind::Uav);
    let (srv_tex, srv_view) = compute_test_view(&host, super::TextureViewKind::Srv);
    let (heap_id, _entry, heaps) = compute_test_heap(
        &host,
        &[
            Descriptor::StorageTexture(view_a),
            Descriptor::StorageTexture(view_b),
            Descriptor::Texture(srv_view),
        ],
    );

    let ops = [
        set_table(0, heap_id, 0, 1),
        set_table(1, heap_id, 2, 1),
        dispatch_op(),
        // Rebind parameter 0 to a different slot: new pass, stale `a` replaced by `b`.
        set_table(0, heap_id, 1, 1),
        dispatch_op(),
        // Unchanged rebind and a second dispatch merge into the same pass.
        set_table(0, heap_id, 1, 1),
        dispatch_op(),
    ];
    let mut cap = ActiveCapture::new(0, GpuExecutionMilestonesSnapshot::default());
    harvest_into_capture(&mut cap, &host, &ops, &[], &heaps);

    assert_eq!(cap.passes.len(), 2);
    assert_eq!(cap.passes[0].writes, vec![opaque_texture_id(tex_a)]);
    assert_eq!(cap.passes[0].reads, vec![opaque_texture_id(srv_tex)]);
    assert_eq!(cap.passes[0].dispatch_count, 1);
    assert_eq!(cap.passes[1].writes, vec![opaque_texture_id(tex_b)]);
    assert_eq!(cap.passes[1].reads, vec![opaque_texture_id(srv_tex)]);
    assert_eq!(cap.passes[1].dispatch_count, 2);

    compute_test_cleanup(&host, &[view_a, view_b, srv_view]);
}

#[test]
fn compute_bindings_ignore_graphics_tables_wrong_kinds_and_cap_ids() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let (_gtex, gview) = compute_test_view(&host, super::TextureViewKind::Srv);
    // An SRV-kind view stored in a StorageTexture slot must not be attributed as a write.
    let (_wtex, wrong_kind_view) = compute_test_view(&host, super::TextureViewKind::Srv);

    // Graphics table bound inside a render pass is not a compute binding.
    let (gheap, _g, gheaps) = compute_test_heap(&host, &[Descriptor::Texture(gview)]);
    let ops = [
        ReplayOp::BeginRenderPass {
            colors: Vec::new(),
            depth: None,
            area: None,
        },
        set_table(0, gheap, 0, 1),
        ReplayOp::EndRenderPass,
        dispatch_op(),
    ];
    let mut cap = ActiveCapture::new(0, GpuExecutionMilestonesSnapshot::default());
    harvest_into_capture(&mut cap, &host, &ops, &[], &gheaps);
    let compute: Vec<_> = cap.passes.iter().filter(|p| p.kind == "compute").collect();
    assert_eq!(compute.len(), 1);
    assert!(compute[0].reads.is_empty() && compute[0].writes.is_empty());

    // Wrong-kind registration and empty / unknown-heap ranges are skipped.
    let (wheap, _w, wheaps) =
        compute_test_heap(&host, &[Descriptor::StorageTexture(wrong_kind_view)]);
    let ops = [set_table(0, wheap, 0, 1), dispatch_op()];
    let mut cap = ActiveCapture::new(0, GpuExecutionMilestonesSnapshot::default());
    harvest_into_capture(&mut cap, &host, &ops, &[], &wheaps);
    assert!(cap.passes[0].writes.is_empty());
    let mut cap = ActiveCapture::new(0, GpuExecutionMilestonesSnapshot::default());
    harvest_into_capture(&mut cap, &host, &ops, &[], &super::HeapLookup::new());
    assert!(cap.passes[0].reads.is_empty() && cap.passes[0].writes.is_empty());

    // Wide bindless-style table: IDs are capped per list.
    let mut views = Vec::new();
    let mut descs = Vec::new();
    for _ in 0..(super::MAX_COMPUTE_BINDING_IDS + 6) {
        let (_t, v) = compute_test_view(&host, super::TextureViewKind::Srv);
        descs.push(Descriptor::Texture(v));
        views.push(v);
    }
    let (bheap, _b, bheaps) = compute_test_heap(&host, &descs);
    let count = u32::try_from(descs.len()).unwrap();
    let ops = [set_table(0, bheap, 0, count), dispatch_op()];
    let mut cap = ActiveCapture::new(0, GpuExecutionMilestonesSnapshot::default());
    harvest_into_capture(&mut cap, &host, &ops, &[], &bheaps);
    assert_eq!(cap.passes[0].reads.len(), super::MAX_COMPUTE_BINDING_IDS);
    assert!(cap.passes[0].writes.is_empty());

    views.extend([gview, wrong_kind_view]);
    compute_test_cleanup(&host, &views);
}

#[test]
fn skip_events_record_submission_preceding_pass_and_bound_uavs() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let (uav_tex, uav_view) = compute_test_view(&host, super::TextureViewKind::Uav);
    let (tex2, view2) = compute_test_view(&host, super::TextureViewKind::Uav);
    let skip = |idx: u32, views: Vec<TextureViewId>| LocalSkipEvent {
        class: "unavailable_pso_dispatches",
        pso_ordinal: Some(5),
        reason: "unsupported_shader",
        pso_hash: None,
        rt_kind: None,
        local_pass_index: None,
        replay_op_index: idx,
        bound_uav_views: views,
        unclamped_root_params: Vec::new(),
        bound_root_buffers: Vec::new(),
        bound_table_buffers: Vec::new(),
        mutating_root_params: Vec::new(),
        mutating_unknown_root: false,
        dispatch_grid: None,
    };
    let ops = [dispatch_op(), ReplayOp::EndRenderPass, dispatch_op()];
    let skips = [
        skip(0, Vec::new()),
        skip(1, vec![uav_view, view2, uav_view]),
        skip(ops.len() as u32, vec![view2]),
    ];

    let mut cap = ActiveCapture::new(0, GpuExecutionMilestonesSnapshot::default());
    cap.next_submission_index = 4;
    harvest_into_capture(&mut cap, &host, &ops, &skips, &super::HeapLookup::new());
    assert_eq!(cap.skip_events.len(), 3);
    assert!(cap.skip_events.iter().all(|e| e.submission_index == 4));
    assert_eq!(cap.skip_events[0].preceding_pass_ordinal, None);
    assert!(cap.skip_events[0].bound_uavs.is_empty());
    assert_eq!(cap.skip_events[1].preceding_pass_ordinal, Some(0));
    assert_eq!(
        cap.skip_events[1].bound_uavs,
        vec![opaque_texture_id(uav_tex), opaque_texture_id(tex2)]
    );
    assert_eq!(cap.skip_events[2].preceding_pass_ordinal, Some(0));
    assert_eq!(cap.skip_events[2].bound_uavs, vec![opaque_texture_id(tex2)]);

    // `bound_uavs` is capped at MAX_SKIP_BOUND_UAVS.
    let mut many = Vec::new();
    let mut ids = Vec::new();
    for _ in 0..(super::MAX_SKIP_BOUND_UAVS + 4) {
        let (_t, v) = compute_test_view(&host, super::TextureViewKind::Uav);
        many.push(v);
        ids.push(v);
    }
    let mut cap = ActiveCapture::new(0, GpuExecutionMilestonesSnapshot::default());
    harvest_into_capture(
        &mut cap,
        &host,
        &[],
        &[skip(0, many)],
        &super::HeapLookup::new(),
    );
    assert_eq!(
        cap.skip_events[0].bound_uavs.len(),
        super::MAX_SKIP_BOUND_UAVS
    );

    ids.extend([uav_view, view2]);
    compute_test_cleanup(&host, &ids);
}

#[test]
fn collect_bound_uav_views_caps_and_bounds_scan() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let mut views = Vec::new();
    let mut descs = Vec::new();
    for _ in 0..(super::MAX_SKIP_BOUND_UAVS + 8) {
        let (_t, v) = compute_test_view(&host, super::TextureViewKind::Uav);
        descs.push(Descriptor::StorageTexture(v));
        views.push(v);
    }
    // Huge table with the UAVs far beyond the per-range scan cap: never reached.
    let mut big = vec![Descriptor::Buffer(gantry_host_api::descriptor::BufferView::raw(0, 0)); 1];
    big.extend(descs.iter().copied());
    let (_id, entry, _heaps) = compute_test_heap(&host, &big);
    let ranges = [DescriptorRange::new(
        entry.host_heap_id().unwrap(),
        0,
        u32::MAX,
    )];
    let found = super::collect_bound_uav_views([(&*entry, &ranges[..])]);
    assert_eq!(found.len(), super::MAX_SKIP_BOUND_UAVS);
    assert_eq!(found[0], views[0]);

    let empty = super::collect_bound_uav_views(std::iter::empty());
    assert!(empty.is_empty());
    compute_test_cleanup(&host, &views);
}

#[test]
fn guarded_psb_skip_event_json_and_table_buffer_scan_are_redacted_and_bounded() {
    use super::graph::{
        FrameInspectReport, MAX_SKIP_BOUND_ROOT_BUFFERS, MAX_SKIP_BOUND_TABLE_BUFFERS,
        MAX_SKIP_MUTATING_ROOT_PARAMS, MAX_SKIP_UNCLAMPED_ROOT_PARAMS, SkipBoundRootBuffer,
        SkipBoundTableBuffer, SkipUnclampedRootParam,
    };

    // 1. Table buffer scan: capped at MAX_SKIP_BOUND_TABLE_BUFFERS and records exact slot_index,
    //    size_bytes, and stride without exposing raw device addresses.
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let mut descs = Vec::new();
    for i in 0..(MAX_SKIP_BOUND_TABLE_BUFFERS + 5) {
        descs.push(Descriptor::Buffer(
            gantry_host_api::descriptor::BufferView {
                address: 0xDEAD_BEEF_0000_0000 + (i as u64) * 256,
                size: 1024 + i as u64,
                stride: 16,
                format: None,
            },
        ));
    }
    let (_id, entry, _heaps) = compute_test_heap(&host, &descs);
    let ranges = [DescriptorRange::new(
        entry.host_heap_id().unwrap(),
        0,
        u32::MAX,
    )];
    let table_bufs = super::collect_bound_table_buffers([(3, &*entry, &ranges[..])]);
    assert_eq!(table_bufs.len(), MAX_SKIP_BOUND_TABLE_BUFFERS);
    assert_eq!(
        table_bufs[0],
        SkipBoundTableBuffer {
            param_index: 3,
            slot_index: 0,
            size_bytes: 1024,
            stride: 16,
        }
    );
    assert_eq!(
        table_bufs[MAX_SKIP_BOUND_TABLE_BUFFERS - 1],
        SkipBoundTableBuffer {
            param_index: 3,
            slot_index: (MAX_SKIP_BOUND_TABLE_BUFFERS - 1) as u32,
            size_bytes: 1024 + (MAX_SKIP_BOUND_TABLE_BUFFERS - 1) as u64,
            stride: 16,
        }
    );

    // 2. Harvest enforces defensive caps on all three new vectors and forwards dispatch_grid.
    let oversized_skip = LocalSkipEvent {
        class: "unbounded_psb_bitcast_dispatches",
        pso_ordinal: Some(42),
        reason: "guarded_mutating_psb_unclamped_uma",
        pso_hash: None,
        rt_kind: None,
        local_pass_index: None,
        replay_op_index: 0,
        bound_uav_views: Vec::new(),
        unclamped_root_params: (0..(MAX_SKIP_UNCLAMPED_ROOT_PARAMS + 4) as u32)
            .map(|i| SkipUnclampedRootParam {
                param_index: i,
                kind: "uav",
                bound_size_bytes: 4096,
            })
            .collect(),
        bound_root_buffers: (0..(MAX_SKIP_BOUND_ROOT_BUFFERS + 4) as u32)
            .map(|i| SkipBoundRootBuffer {
                param_index: i,
                kind: "cbv",
                opaque_buffer_id: if i == 0 { Some(999) } else { None },
                size_bytes: 2048,
                clamped: i != 0,
                guest_extent_source: if i == 0 { Some("virtual_region") } else { None },
                guest_extent_remaining_bytes: if i == 0 { Some(8192) } else { None },
            })
            .collect(),
        bound_table_buffers: (0..(MAX_SKIP_BOUND_TABLE_BUFFERS + 4) as u32)
            .map(|i| SkipBoundTableBuffer {
                param_index: 3,
                slot_index: i,
                size_bytes: 512,
                stride: 8,
            })
            .collect(),
        mutating_root_params: (0..(MAX_SKIP_MUTATING_ROOT_PARAMS + 4) as u32).collect(),
        mutating_unknown_root: false,
        dispatch_grid: Some([4, 2, 1]),
    };
    let mut cap = ActiveCapture::new(0, GpuExecutionMilestonesSnapshot::default());
    harvest_into_capture(
        &mut cap,
        &host,
        &[],
        &[oversized_skip],
        &super::HeapLookup::new(),
    );
    assert_eq!(cap.skip_events.len(), 1);
    let harvested = &cap.skip_events[0];
    assert_eq!(
        harvested.unclamped_root_params.len(),
        MAX_SKIP_UNCLAMPED_ROOT_PARAMS
    );
    assert_eq!(
        harvested.bound_root_buffers.len(),
        MAX_SKIP_BOUND_ROOT_BUFFERS
    );
    assert_eq!(
        harvested.bound_table_buffers.len(),
        MAX_SKIP_BOUND_TABLE_BUFFERS
    );
    assert_eq!(
        harvested.mutating_root_params.len(),
        MAX_SKIP_MUTATING_ROOT_PARAMS
    );
    assert!(
        harvested.mutating_unknown_root,
        "truncating mutating_root_params must fail closed with mutating_unknown_root = true"
    );
    assert_eq!(harvested.dispatch_grid, Some([4, 2, 1]));

    // 3. JSON serialization preserves schema_version 1, omits opaque_buffer_id when None, omits
    //    `clamped` on bound_table_buffers, and never leaks raw addresses.
    let report = FrameInspectReport {
        start_frame: 1,
        end_frame: 1,
        truncated: false,
        bytes_used: 0,
        max_bytes: 4096,
        png_targets_limit: 0,
        png_exports_written: 0,
        skip_deltas: SkipCounterDeltas::default(),
        skip_events: vec![CapturedSkipEvent {
            class: "unbounded_psb_bitcast_dispatches",
            pso_ordinal: Some(42),
            reason: "guarded_mutating_psb_unclamped_uma",
            pso_hash: None,
            rt_kind: None,
            enclosing_pass_ordinal: None,
            submission_index: 0,
            preceding_pass_ordinal: None,
            bound_uavs: Vec::new(),
            unclamped_root_params: vec![SkipUnclampedRootParam {
                param_index: 0,
                kind: "cbv",
                bound_size_bytes: 61_440,
            }],
            bound_root_buffers: vec![
                SkipBoundRootBuffer {
                    param_index: 0,
                    kind: "cbv",
                    opaque_buffer_id: Some(777),
                    size_bytes: 61_440,
                    clamped: false,
                    guest_extent_source: Some("virtual_region"),
                    guest_extent_remaining_bytes: Some(131_072),
                },
                SkipBoundRootBuffer {
                    param_index: 1,
                    kind: "srv",
                    opaque_buffer_id: None,
                    size_bytes: 1_792,
                    clamped: true,
                    guest_extent_source: Some("placed"),
                    guest_extent_remaining_bytes: Some(1_792),
                },
            ],
            bound_table_buffers: vec![SkipBoundTableBuffer {
                param_index: 3,
                slot_index: 2,
                size_bytes: 1024,
                stride: 16,
            }],
            mutating_root_params: vec![2, 5],
            mutating_unknown_root: false,
            dispatch_grid: Some([4, 2, 1]),
        }],
        passes: Vec::new(),
        graph: Vec::new(),
        targets: Vec::new(),
        pass_boundary_samples: Vec::new(),
        descriptor_slot_samples: Vec::new(),
        buffer_samples: Vec::new(),
        rt_timestamps: None,
        bvh_telemetry: None,
        bvh_rays: None,
        bvh_validation: None,
    };
    let json = serialize_report_json(&report);
    assert!(json.contains("\"schema_version\": 1"));
    assert!(json.contains(
        "\"unclamped_root_params\":[{\"param_index\":0,\"kind\":\"cbv\",\"bound_size_bytes\":61440}]"
    ));
    assert!(json.contains(
        "\"bound_root_buffers\":[{\"param_index\":0,\"kind\":\"cbv\",\"opaque_buffer_id\":777,\"span\":61440,\"clamped\":false,\"guest_extent_source\":\"virtual_region\",\"guest_extent_remaining_bytes\":131072},{\"param_index\":1,\"kind\":\"srv\",\"span\":1792,\"clamped\":true,\"guest_extent_source\":\"placed\",\"guest_extent_remaining_bytes\":1792}]"
    ));
    assert!(json.contains(
        "\"bound_table_buffers\":[{\"param_index\":3,\"slot_index\":2,\"size_bytes\":1024,\"stride\":16}]"
    ));
    assert!(json.contains("\"mutating_root_params\":[2,5],\"mutating_unknown_root\":false"));
    assert!(json.contains("\"dispatch_grid\":[4,2,1]"));
}

// ---------------------------------------------------------------------------------------------
// Packed, shared-exponent and integer lighting-buffer formats (#785).
// ---------------------------------------------------------------------------------------------

fn pack_r9g9b9e5(r: u32, g: u32, b: u32, e: u32) -> u32 {
    (r & 0x1FF) | ((g & 0x1FF) << 9) | ((b & 0x1FF) << 18) | ((e & 0x1F) << 27)
}

/// Lay out `texels` (one byte slice per texel, row-major) into a `pitch`-padded buffer.
fn padded_rows(texels: &[&[u8]], width: usize, pitch: usize) -> Vec<u8> {
    let height = texels.len() / width;
    let bpt = texels[0].len();
    let mut raw = vec![0xEEu8; pitch * height];
    for (i, t) in texels.iter().enumerate() {
        let (x, y) = (i % width, i / width);
        raw[y * pitch + x * bpt..y * pitch + (x + 1) * bpt].copy_from_slice(t);
    }
    raw
}

fn expect_integer_stats(
    raw: &[u8],
    w: u32,
    h: u32,
    pitch: usize,
    format: Format,
) -> super::decode::IntegerStats {
    match decode_region_stats(raw, w, h, pitch, format).expect("integer stats") {
        DecodedStats::Integer(s) => s,
        other => panic!("expected integer stats, got {other:?}"),
    }
}

#[test]
fn r9g9b9e5_decode_follows_vulkan_shared_exponent_rules() {
    assert_eq!(decode_r9g9b9e5_word(0), [0.0, 0.0, 0.0, 1.0]);

    // E == 0 is the linear range `mantissa * 2^-24`, including the smallest non-zero value.
    let tiny = decode_r9g9b9e5_word(pack_r9g9b9e5(1, 0, 511, 0));
    assert_eq!(f64::from(tiny[0]), 2f64.powi(-24));
    assert_eq!(tiny[1], 0.0);
    assert_eq!(f64::from(tiny[2]), 511.0 * 2f64.powi(-24));
    assert_eq!(tiny[3], 1.0);

    // Exponent bias 15 with 9 mantissa bits: E == 15 -> `mantissa * 2^-9`.
    let mid = decode_r9g9b9e5_word(pack_r9g9b9e5(256, 511, 1, 15));
    assert_eq!(&mid[..3], &[0.5, 511.0 / 512.0, 1.0 / 512.0]);

    // E == 24 -> scale 1: mantissas read back as integers.
    assert_eq!(
        decode_r9g9b9e5_word(pack_r9g9b9e5(1, 2, 3, 24)),
        [1.0, 2.0, 3.0, 1.0]
    );

    // E == 31 is finite (`mantissa * 2^7`): this format has no infinity or NaN encodings.
    let top = decode_r9g9b9e5_word(pack_r9g9b9e5(511, 0, 1, 31));
    assert_eq!(&top[..3], &[65_408.0, 0.0, 128.0]);
    assert_eq!(
        decode_r9g9b9e5_word(u32::MAX),
        [65_408.0, 65_408.0, 65_408.0, 1.0]
    );

    for e in 0..32u32 {
        for m in [0u32, 1, 255, 256, 511] {
            let d = decode_r9g9b9e5_word(pack_r9g9b9e5(m, m, m, e));
            let expect = f64::from(m) * 2f64.powi(e as i32 - 24);
            for c in &d[..3] {
                assert!(c.is_finite());
                assert_eq!(f64::from(*c), expect, "E={e} m={m}");
            }
        }
    }
}

#[test]
fn inspect_specs_cover_packed_integer_and_float_formats_but_not_block_compressed() {
    use FormatClass::{HdrFloat, Integer, Ldr};
    let cases: &[(Format, FormatClass, u32, u8)] = &[
        (Format::R9G9B9E5Ufloat, HdrFloat, 4, 3),
        (Format::R32G32Float, HdrFloat, 8, 2),
        (Format::R32G32B32Float, HdrFloat, 12, 3),
        (Format::R8Unorm, Ldr, 1, 1),
        (Format::A8Unorm, Ldr, 1, 4),
        (Format::R8Snorm, Ldr, 1, 1),
        (Format::R8G8Unorm, Ldr, 2, 2),
        (Format::R8G8Snorm, Ldr, 2, 2),
        (Format::R8G8B8A8Snorm, Ldr, 4, 4),
        (Format::R16Unorm, Ldr, 2, 1),
        (Format::R16Snorm, Ldr, 2, 1),
        (Format::R16G16Unorm, Ldr, 4, 2),
        (Format::R16G16Snorm, Ldr, 4, 2),
        (Format::R16G16B16A16Unorm, Ldr, 8, 4),
        (Format::R16G16B16A16Snorm, Ldr, 8, 4),
        (Format::B5G6R5Unorm, Ldr, 2, 3),
        (Format::B5G5R5A1Unorm, Ldr, 2, 4),
        (Format::R8Uint, Integer, 1, 1),
        (Format::R8Sint, Integer, 1, 1),
        (Format::R8G8Uint, Integer, 2, 2),
        (Format::R8G8Sint, Integer, 2, 2),
        (Format::R8G8B8A8Uint, Integer, 4, 4),
        (Format::R8G8B8A8Sint, Integer, 4, 4),
        (Format::R16Uint, Integer, 2, 1),
        (Format::R16Sint, Integer, 2, 1),
        (Format::R16G16Uint, Integer, 4, 2),
        (Format::R16G16Sint, Integer, 4, 2),
        (Format::R16G16B16A16Uint, Integer, 8, 4),
        (Format::R16G16B16A16Sint, Integer, 8, 4),
        (Format::R32Uint, Integer, 4, 1),
        (Format::R32Sint, Integer, 4, 1),
        (Format::R32G32Uint, Integer, 8, 2),
        (Format::R32G32Sint, Integer, 8, 2),
        (Format::R32G32B32A32Uint, Integer, 16, 4),
        (Format::R32G32B32A32Sint, Integer, 16, 4),
        (Format::R10G10B10A2Uint, Integer, 4, 4),
    ];
    for &(format, class, bpt, channels) in cases {
        let spec = inspect_format_spec(format).unwrap_or_else(|| panic!("{format:?} unsupported"));
        assert_eq!(spec.class, class, "{format:?}");
        assert_eq!(spec.aspect, TextureAspect::Color, "{format:?}");
        assert_eq!(spec.bytes_per_texel, bpt, "{format:?}");
        assert_eq!(spec.channel_count, channels, "{format:?}");
    }
    for format in [
        Format::Bc1Unorm,
        Format::Bc3UnormSrgb,
        Format::Bc5Snorm,
        Format::Bc6hUfloat,
        Format::Bc7UnormSrgb,
    ] {
        assert!(inspect_format_spec(format).is_none(), "{format:?}");
        // Block-compressed formats keep their exact token in JSON and file names.
        assert_eq!(super::decode::format_token(format), format!("{format:?}"));
    }
    assert_eq!(
        super::decode::format_token(Format::R9G9B9E5Ufloat),
        "R9G9B9E5Ufloat"
    );
    assert_eq!(super::decode::format_token(Format::R32Uint), "R32Uint");
}

#[test]
fn integer_decoders_are_exact_beyond_f32_precision() {
    // 2^24 + 1 is not representable as f32: an f32 stats path would corrupt it.
    assert_ne!(16_777_217i64 as f32 as i64, 16_777_217);

    // R32Uint with row padding; center texel is (1, 1).
    let vals: [u32; 4] = [0, 16_777_217, u32::MAX, 7];
    let bytes: Vec<[u8; 4]> = vals.iter().map(|v| v.to_le_bytes()).collect();
    let texels: Vec<&[u8]> = bytes.iter().map(|b| &b[..]).collect();
    let raw = padded_rows(&texels, 2, 256);
    let s = expect_integer_stats(&raw, 2, 2, 256, Format::R32Uint);
    assert_eq!(s.pixel_count, 4);
    assert_eq!(s.min, [0, 0, 0, 0]);
    assert_eq!(s.max, [i64::from(u32::MAX), 0, 0, 0]);
    assert_eq!(s.center_px, [7, 0, 0, 0]);
    assert_eq!(s.nonzero_count, 3);
    assert_eq!(s.nonzero_pct, 75.0);
    assert_eq!(s.mean[0], (16_777_217.0 + f64::from(u32::MAX) + 7.0) / 4.0);
    assert_eq!(s.max_abs(), [u64::from(u32::MAX), 0, 0, 0]);

    // R32Sint sign-extends.
    let neg = [i32::MIN.to_le_bytes(), (-5i32).to_le_bytes()];
    let texels: Vec<&[u8]> = neg.iter().map(|b| &b[..]).collect();
    let raw = padded_rows(&texels, 2, 256);
    let s = expect_integer_stats(&raw, 2, 1, 256, Format::R32Sint);
    assert_eq!(s.min[0], i64::from(i32::MIN));
    assert_eq!(s.max[0], -5);
    assert_eq!(s.max_abs()[0], 1 << 31);

    // R32G32Uint.
    let mut a = [0u8; 8];
    a[..4].copy_from_slice(&1u32.to_le_bytes());
    a[4..].copy_from_slice(&2u32.to_le_bytes());
    let mut b = [0u8; 8];
    b[..4].copy_from_slice(&3u32.to_le_bytes());
    b[4..].copy_from_slice(&4_000_000_000u32.to_le_bytes());
    let raw = padded_rows(&[&a, &b], 2, 256);
    let s = expect_integer_stats(&raw, 2, 1, 256, Format::R32G32Uint);
    assert_eq!(s.min, [1, 2, 0, 0]);
    assert_eq!(s.max, [3, 4_000_000_000, 0, 0]);
    assert_eq!(s.center_px, [3, 4_000_000_000, 0, 0]);

    // R16G16B16A16Uint.
    let mut px = [0u8; 8];
    for (i, v) in [1u16, 65_535, 0, 40_000].iter().enumerate() {
        px[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
    }
    let s = expect_integer_stats(&px, 1, 1, 8, Format::R16G16B16A16Uint);
    assert_eq!(s.center_px, [1, 65_535, 0, 40_000]);
    assert_eq!(s.nonzero_pct, 100.0);

    // R10G10B10A2Uint packed fields: R 0..10, G 10..20, B 20..30, A 30..32.
    let word: u32 = 1023 | (5 << 10) | (512 << 20) | (3 << 30);
    let s = expect_integer_stats(&word.to_le_bytes(), 1, 1, 4, Format::R10G10B10A2Uint);
    assert_eq!(s.center_px, [1023, 5, 512, 3]);

    // R8G8B8A8Sint sign-extends each byte.
    let s = expect_integer_stats(&[0x80, 0x7F, 0xFF, 0x01], 1, 1, 4, Format::R8G8B8A8Sint);
    assert_eq!(s.center_px, [-128, 127, -1, 1]);
    assert_eq!(s.min, [-128, 127, -1, 1]);

    // An all-zero integer region reports zero non-zero texels.
    let s = expect_integer_stats(&[0u8; 8], 2, 1, 8, Format::R32Uint);
    assert_eq!((s.nonzero_count, s.nonzero_pct), (0, 0.0));
}

#[test]
fn integer_stats_merge_exactly_across_patches() {
    let a = expect_integer_stats(&1u32.to_le_bytes(), 1, 1, 4, Format::R32Uint);
    let b = expect_integer_stats(&[0u8; 4], 1, 1, 4, Format::R32Uint);
    let c = expect_integer_stats(&u32::MAX.to_le_bytes(), 1, 1, 4, Format::R32Uint);
    let m = merge_integer_stats(&[&a, &b, &c]).expect("merged");
    assert_eq!(m.pixel_count, 3);
    assert_eq!(m.min[0], 0);
    assert_eq!(m.max[0], i64::from(u32::MAX));
    assert_eq!(m.nonzero_count, 2);
    assert!(merge_integer_stats(&[]).is_none());
}

#[test]
fn unorm_snorm_packed_and_wide_float_decoders_follow_graphics_api_conversions() {
    use super::decode::decode_color_texel as dec;

    // R16G16Unorm: (r/65535, g/65535, 0, 1).
    assert_eq!(
        dec(Format::R16G16Unorm, &[0xFF, 0xFF, 0x00, 0x80]),
        [1.0, 32_768.0 / 65_535.0, 0.0, 1.0]
    );
    // R8G8B8A8Snorm: max(c/127, -1), so -128 clamps to exactly -1.
    assert_eq!(
        dec(Format::R8G8B8A8Snorm, &[0x80, 0x81, 0x7F, 0x00]),
        [-1.0, -1.0, 1.0, 0.0]
    );
    assert_eq!(
        dec(Format::R8G8B8A8Snorm, &[0xC0, 0, 0, 0])[0],
        -64.0 / 127.0
    );
    // B5G6R5Unorm: blue bits 0..5, green 5..11, red 11..16.
    assert_eq!(
        dec(Format::B5G6R5Unorm, &0xF800u16.to_le_bytes()),
        [1.0, 0.0, 0.0, 1.0]
    );
    assert_eq!(
        dec(Format::B5G6R5Unorm, &0x07E0u16.to_le_bytes()),
        [0.0, 1.0, 0.0, 1.0]
    );
    assert_eq!(
        dec(Format::B5G6R5Unorm, &0x001Fu16.to_le_bytes()),
        [0.0, 0.0, 1.0, 1.0]
    );
    let mixed: u16 = (16 << 11) | (32 << 5) | 8;
    assert_eq!(
        dec(Format::B5G6R5Unorm, &mixed.to_le_bytes()),
        [16.0 / 31.0, 32.0 / 63.0, 8.0 / 31.0, 1.0]
    );
    // B5G5R5A1Unorm: blue 0..5, green 5..10, red 10..15, alpha bit 15.
    assert_eq!(
        dec(Format::B5G5R5A1Unorm, &0x8000u16.to_le_bytes()),
        [0.0, 0.0, 0.0, 1.0]
    );
    assert_eq!(
        dec(Format::B5G5R5A1Unorm, &0x7C00u16.to_le_bytes()),
        [1.0, 0.0, 0.0, 0.0]
    );
    assert_eq!(
        dec(Format::B5G5R5A1Unorm, &0x03E0u16.to_le_bytes()),
        [0.0, 1.0, 0.0, 0.0]
    );
    assert_eq!(
        dec(Format::B5G5R5A1Unorm, &0x001Fu16.to_le_bytes()),
        [0.0, 0.0, 1.0, 0.0]
    );
    // A8Unorm: only alpha is stored.
    assert_eq!(dec(Format::A8Unorm, &[255]), [0.0, 0.0, 0.0, 1.0]);
    assert_eq!(dec(Format::A8Unorm, &[51]), [0.0, 0.0, 0.0, 51.0 / 255.0]);
    // R32G32Float / R32G32B32Float (12-byte texel).
    let mut rg = Vec::new();
    rg.extend_from_slice(&1.5f32.to_le_bytes());
    rg.extend_from_slice(&(-2.0f32).to_le_bytes());
    assert_eq!(dec(Format::R32G32Float, &rg), [1.5, -2.0, 0.0, 1.0]);
    let mut rgb = rg.clone();
    rgb.extend_from_slice(&1.0e6f32.to_le_bytes());
    assert_eq!(dec(Format::R32G32B32Float, &rgb), [1.5, -2.0, 1.0e6, 1.0]);
    // R9G9B9E5Ufloat goes through the shared-exponent decoder.
    assert_eq!(
        dec(
            Format::R9G9B9E5Ufloat,
            &pack_r9g9b9e5(1, 2, 3, 24).to_le_bytes()
        ),
        [1.0, 2.0, 3.0, 1.0]
    );

    // Row-padded stats over a three-channel packed format use only the three real channels.
    let w = pack_r9g9b9e5(0, 0, 0, 0).to_le_bytes();
    let v = pack_r9g9b9e5(1, 2, 3, 24).to_le_bytes();
    let raw = padded_rows(&[&w, &v], 2, 256);
    let DecodedStats::Color(c) =
        decode_region_stats(&raw, 2, 1, 256, Format::R9G9B9E5Ufloat).expect("rgb9e5 stats")
    else {
        panic!("expected color stats");
    };
    assert_eq!(c.max[..3], [1.0, 2.0, 3.0]);
    assert_eq!(c.min[..3], [0.0, 0.0, 0.0]);
    assert_eq!(c.nonzero_pct, 50.0);
}

#[test]
fn integer_png_log_scales_against_observed_range_and_other_new_formats_export() {
    // Zero stays black, any non-zero value is visible, and the observed maximum is full white.
    let mut raw = Vec::new();
    for v in [0u32, 1, 4_000_000, u32::MAX] {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    let rgba = convert_raw_to_export_rgba8(&raw, 4, 1, 16, Format::R32Uint, None, None)
        .expect("integer png");
    assert_eq!(rgba.len(), 16);
    assert_eq!(&rgba[0..4], &[0, 0, 0, 255]);
    let (g1, g2, g3) = (rgba[4], rgba[8], rgba[12]);
    assert!(
        g1 >= 16,
        "single non-zero texel must stay visible, got {g1}"
    );
    assert!(g1 < g2 && g2 < g3);
    assert_eq!(&rgba[12..16], &[255, 255, 255, 255]);
    // An explicit observed range is honoured: a lower maximum brightens the same value.
    let narrow = convert_raw_to_export_rgba8(
        &raw,
        4,
        1,
        16,
        Format::R32Uint,
        None,
        Some([4_000_000, 0, 0, 0]),
    )
    .expect("integer png narrow");
    assert!(narrow[4] > g1);
    assert_eq!(&narrow[8..12], &[255, 255, 255, 255]);

    // Two-channel formats map R/G; four-channel packed formats map R/G/B.
    let mut rg = Vec::new();
    rg.extend_from_slice(&9u32.to_le_bytes());
    rg.extend_from_slice(&0u32.to_le_bytes());
    let rgba = convert_raw_to_export_rgba8(&rg, 1, 1, 8, Format::R32G32Uint, None, None).unwrap();
    assert_eq!(rgba, vec![255, 0, 0, 255]);
    let mut packed = Vec::new();
    packed.extend_from_slice(&(1023u32 | (1 << 10) | (512 << 20) | (3 << 30)).to_le_bytes());
    packed.extend_from_slice(&1023u32.to_le_bytes());
    let rgba =
        convert_raw_to_export_rgba8(&packed, 2, 1, 8, Format::R10G10B10A2Uint, None, None).unwrap();
    assert_eq!(rgba, vec![255, 255, 255, 255, 255, 0, 0, 255]);
    // All-zero integer data is all black with opaque alpha.
    let rgba =
        convert_raw_to_export_rgba8(&[0u8; 4], 1, 1, 4, Format::R32Uint, None, None).unwrap();
    assert_eq!(rgba, vec![0, 0, 0, 255]);

    // Newly supported normalized formats export as viewable RGBA8 too.
    let rgba = convert_raw_to_export_rgba8(&[255], 1, 1, 1, Format::R8Unorm, None, None).unwrap();
    assert_eq!(rgba, vec![255, 255, 255, 255]);
    let rgba = convert_raw_to_export_rgba8(&[255], 1, 1, 1, Format::A8Unorm, None, None).unwrap();
    assert_eq!(rgba, vec![255, 255, 255, 255]);
    let rgba = convert_raw_to_export_rgba8(
        &[0x80, 0x7F, 0x00, 0x7F],
        1,
        1,
        4,
        Format::R8G8B8A8Snorm,
        None,
        None,
    )
    .unwrap();
    assert_eq!(rgba, vec![0, 255, 0, 255]);
    // HDR shared exponent gets Reinhard tonemapping: finite non-zero maps above black.
    let rgba = convert_raw_to_export_rgba8(
        &pack_r9g9b9e5(1, 0, 0, 24).to_le_bytes(),
        1,
        1,
        4,
        Format::R9G9B9E5Ufloat,
        None,
        None,
    )
    .unwrap();
    assert!(rgba[0] > 0 && rgba[1] == 0 && rgba[3] == 255);
}

fn decode_test_png(bytes: &[u8]) -> (u32, u32, Vec<u8>) {
    use std::io::Read;
    assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
    let mut pos = 8;
    let (mut w, mut h) = (0u32, 0u32);
    let mut idat = Vec::new();
    while pos + 8 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let tag = &bytes[pos + 4..pos + 8];
        let payload = &bytes[pos + 8..pos + 8 + len];
        match tag {
            b"IHDR" => {
                w = u32::from_be_bytes(payload[0..4].try_into().unwrap());
                h = u32::from_be_bytes(payload[4..8].try_into().unwrap());
                assert_eq!(&payload[8..13], &[8, 6, 0, 0, 0]);
            }
            b"IDAT" => idat.extend_from_slice(payload),
            _ => {}
        }
        pos += 12 + len;
    }
    let mut raw = Vec::new();
    flate2::read::ZlibDecoder::new(&idat[..])
        .read_to_end(&mut raw)
        .expect("inflate idat");
    let stride = w as usize * 4;
    let mut rgba = Vec::new();
    for row in raw.chunks(stride + 1) {
        assert_eq!(row[0], 0, "encoder emits filter type 0");
        rgba.extend_from_slice(&row[1..]);
    }
    assert_eq!(rgba.len(), stride * h as usize);
    (w, h, rgba)
}

/// A UAV-capable texture plus its D3D12 resource; the opaque third element keeps the COM resource
/// alive for the duration of the test.
fn uav_test_resource(
    host: &Arc<dyn HostGpu>,
    tracker: &UploadTracker,
    width: u32,
    height: u32,
    format: Format,
    dxgi: crate::types::DXGI_FORMAT,
    uav: bool,
) -> (TextureId, Arc<crate::resource::ResourceInner>, impl Sized) {
    let usage = TextureUsage {
        unordered_access: uav,
        render_target: !uav,
        copy_source: true,
        ..TextureUsage::NONE
    };
    let tex = host
        .create_texture(
            &TextureDesc::texture_2d(width, height, format, usage)
                .in_memory(MemoryClass::Device)
                .starting_in(ResourceState::Common),
        )
        .expect("create texture");
    let flags = if uav {
        crate::types::D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
    } else {
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET
    };
    let res = new_resource(
        Arc::clone(host),
        ResourceHandle::Texture { id: tex, format },
        D3D12_RESOURCE_DESC::texture_2d(dxgi, u64::from(width), height, flags),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        0,
        tracker,
    );
    res.state
        .inner
        .set_tracked_texture_state(ResourceState::Common);
    let inner = Arc::clone(&res.state.inner);
    (tex, inner, res)
}

#[test]
fn compute_written_integer_and_shared_exponent_uavs_are_inspected_end_to_end() {
    const W: u32 = 64;
    const H: u32 = 32;
    let tracking = Arc::new(TrackingMockHost::new());
    let host: Arc<dyn HostGpu> = tracking.clone();
    let tracker = UploadTracker::default();

    let (int_tex, int_inner, _int_res) = uav_test_resource(
        &host,
        &tracker,
        W,
        H,
        Format::R32Uint,
        crate::types::DXGI_FORMAT_R32_UINT,
        true,
    );
    let (hdr_tex, hdr_inner, _hdr_res) = uav_test_resource(
        &host,
        &tracker,
        W,
        H,
        Format::R9G9B9E5Ufloat,
        crate::types::DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
        true,
    );
    // A larger LDR render target that would win the area ordering if it shared the HDR tier.
    let (ldr_tex, ldr_inner, _ldr_res) = uav_test_resource(
        &host,
        &tracker,
        128,
        128,
        Format::R8G8B8A8Unorm,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        false,
    );

    // Compute-written contents: every fourth texel holds a value above 2^24, the rest are zero.
    let value = |x: u32, y: u32| 16_777_217u32 + x + W * y;
    let mut int_data = Vec::new();
    let (mut nonzero, mut sum, mut max_v) = (0u64, 0u128, 0u32);
    for y in 0..H {
        for x in 0..W {
            let v = if x % 4 == 0 { value(x, y) } else { 0 };
            if v != 0 {
                nonzero += 1;
                sum += u128::from(v);
                max_v = max_v.max(v);
            }
            int_data.extend_from_slice(&v.to_le_bytes());
        }
    }
    let hdr_word = pack_r9g9b9e5(1, 2, 3, 24);
    let hdr_data: Vec<u8> = (0..W * H).flat_map(|_| hdr_word.to_le_bytes()).collect();
    {
        let mut f = tracking.fixtures.lock().unwrap();
        f.insert(int_tex, (W, 4, int_data));
        f.insert(hdr_tex, (W, 4, hdr_data));
    }

    let hkey = super::host_key(&host);
    let mut cap = ActiveCapture::new(3, GpuExecutionMilestonesSnapshot::default());
    // Retain the LDR target first so insertion order cannot explain the tiering.
    cap.retain_texture_inner(hkey, ldr_tex, &ldr_inner, false, false);
    cap.retain_texture_inner(hkey, int_tex, &int_inner, false, false);
    cap.retain_texture_inner(hkey, hdr_tex, &hdr_inner, false, false);
    cap.passes.push(PassRecord {
        pass_ordinal: 0,
        kind: "compute",
        submission_index: 0,
        rtvs: Vec::new(),
        dsv: None,
        writes: vec![
            crate::trace::opaque_texture_id(int_tex),
            crate::trace::opaque_texture_id(hdr_tex),
        ],
        reads: Vec::new(),
        viewport: None,
        scissor: None,
        depth_test: None,
        depth_write: None,
        blend0_enabled: None,
        write_mask0: None,
        pso_ordinal: Some(1),
        pso_hash: None,
        pso_stage: Some("compute"),
        draw_count: 0,
        indirect_count: 0,
        dispatch_count: 1,
        pso_draws: Vec::new(),
        pso_draws_truncated: false,
        indirect_args: Vec::new(),
    });

    let dir = unique_temp_dir("integer_uav_e2e");
    let cfg = FrameInspectConfig {
        out_dir: dir.to_string_lossy().into_owned(),
        trigger_file: None,
        trigger_frame: Some(2),
        trigger_after_3d_frames: None,
        trigger_after_rt_frames: None,
        trigger_after_rt_traversal_frames: None,
        max_bytes: DEFAULT_MAX_BYTES,
        // Only two PNG slots: the two lighting UAVs must take them, not the larger LDR target.
        png_targets: 2,
        exit_after_capture: false,
        watch_tex_ids: Vec::new(),
        watch_desc_slots: Vec::new(),
        watch_psos: Vec::new(),
    };
    let report = finalize_capture(&host, &cfg, cap, 3, None);
    assert_eq!(report.targets.len(), 3);

    // Priority tiering: HDR-tier integer/shared-exponent UAVs sort ahead of the LDR target.
    let find = |t: TextureId| {
        report
            .targets
            .iter()
            .position(|r| r.tex_id == crate::trace::opaque_texture_id(t))
            .expect("target report")
    };
    assert_eq!(find(ldr_tex), 2, "LDR target must sort last");
    let int_rep = &report.targets[find(int_tex)];
    let hdr_rep = &report.targets[find(hdr_tex)];
    let ldr_rep = &report.targets[find(ldr_tex)];
    assert_eq!(int_rep.role, "integer");
    assert_eq!(hdr_rep.role, "hdr_color");
    assert_eq!(ldr_rep.role, "color");
    assert_eq!(int_rep.skip_reason, None);
    assert_eq!(hdr_rep.skip_reason, None);
    assert_eq!(ldr_rep.png_skip_reason, Some("png_target_limit"));
    assert_eq!(report.png_exports_written, 2);

    // Exact full-frame integer stats (no f32 rounding of values above 2^24).
    let full = int_rep.integer_summary.as_ref().expect("integer summary");
    assert_eq!(full.pixel_count, u64::from(W * H));
    assert_eq!(full.min, [0, 0, 0, 0]);
    assert_eq!(full.max, [i64::from(max_v), 0, 0, 0]);
    assert_eq!(full.nonzero_count, nonzero);
    assert_eq!(full.center_px, [i64::from(value(W / 2, H / 2)), 0, 0, 0]);
    assert_eq!(full.mean[0], sum as f64 / f64::from(W * H));
    assert!(full.nonzero_pct > 24.9 && full.nonzero_pct < 25.1);
    assert!(
        int_rep
            .patches
            .iter()
            .all(|p| matches!(p.stats, Some(DecodedStats::Integer(_))))
    );
    assert!(hdr_rep.integer_summary.is_none());
    let DecodedStats::Color(hdr_center) = hdr_rep.patches[0].stats.clone().expect("hdr patch")
    else {
        panic!("shared exponent targets use color stats");
    };
    assert_eq!(hdr_center.max[..3], [1.0, 2.0, 3.0]);
    assert_eq!(hdr_center.nonzero_pct, 100.0);

    // JSON: additive `kind: "integer"`, schema stays v1, other targets keep `integer_summary: null`.
    let json = std::fs::read_to_string(dir.join("frame_inspect.json")).expect("json");
    assert!(json.contains("\"schema_version\": 1"));
    assert!(json.contains("\"format\":\"R32Uint\""));
    assert!(json.contains("\"format\":\"R9G9B9E5Ufloat\""));
    assert!(json.contains("\"role\":\"integer\""));
    assert!(json.contains("\"kind\":\"integer\""));
    assert!(json.contains(&format!("\"max\":[{max_v},0,0,0]")));
    assert!(json.contains(&format!("\"nonzero_count\":{nonzero}")));
    assert!(json.contains("\"integer_summary\":null"));
    assert!(!json.contains("NaN") && !json.contains("Infinity"));

    // PNG: valid, non-black, zero texels black and non-zero texels visible.
    let png_name = int_rep.png_file.as_ref().expect("integer png");
    assert!(png_name.contains("_integer_") && png_name.ends_with("_R32Uint.png"));
    let (pw, ph, rgba) = decode_test_png(&std::fs::read(dir.join(png_name)).expect("png"));
    assert_eq!((pw, ph), (W, H));
    let px = |x: u32, y: u32| &rgba[((y * W + x) * 4) as usize..((y * W + x) * 4 + 4) as usize];
    assert_eq!(px(1, 0), &[0, 0, 0, 255]);
    assert!(px(0, 0)[0] >= 16, "non-zero texel must be visible");
    assert!(rgba.chunks(4).any(|p| p[0] > 0));
    let brightest = rgba.chunks(4).map(|p| p[0]).max().unwrap();
    assert_eq!(brightest, 255, "observed maximum maps to full scale");

    let hdr_png = hdr_rep.png_file.as_ref().expect("shared exponent png");
    let (_, _, hdr_rgba) = decode_test_png(&std::fs::read(dir.join(hdr_png)).expect("png"));
    assert!(
        hdr_rgba
            .chunks(4)
            .all(|p| p[0] > 0 && p[1] > p[0] && p[2] > p[1])
    );

    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------------------------
// #791: per-PSO draw breakdown, watch-id parsing, and pass-boundary pre/post patch samples.
// ---------------------------------------------------------------------------------------------

use super::graph::{FrameInspectReport, PassPsoDrawSummary};
use super::{
    BoundaryInjector, HeapLookup, MAX_WATCH_TEX_IDS, PendingBoundaryGuard, TextureViewKind,
    TextureViewMeta, harvest_into_capture_impl, parse_watch_tex_ids,
};
use gantry_host_api::command::{DrawArgs, DrawIndexedArgs, IndirectArgs};
use gantry_host_api::resource::SubresourceRange;
use gantry_host_api::{GraphicsPipelineId, RootSignatureId};

/// Serializes tests that install a capture in the process-global `ACTIVE_CAPTURE` (without ever
/// touching `PHASE`, so unrelated tests never harvest into it).
static ACTIVE_CAPTURE_TEST_LOCK: Mutex<()> = Mutex::new(());

fn mock_gfx_pipeline(host: &Arc<dyn HostGpu>, rs: RootSignatureId) -> GraphicsPipelineId {
    let vs_code = gantry_host_api::pipeline::ShaderCode::Spirv(&[0x0723_0203]);
    let ps_code = gantry_host_api::pipeline::ShaderCode::Spirv(&[0x0723_0203]);
    host.create_graphics_pipeline(&gantry_host_api::pipeline::GraphicsPipelineDesc {
        root_signature: rs,
        vertex: gantry_host_api::pipeline::ShaderDesc {
            stage: gantry_host_api::pipeline::ShaderStage::Vertex,
            code: vs_code,
            entry_point: "main",
        },
        fragment: gantry_host_api::pipeline::ShaderDesc {
            stage: gantry_host_api::pipeline::ShaderStage::Fragment,
            code: ps_code,
            entry_point: "main",
        },
        vertices: &[],
        topology: gantry_host_api::pipeline::PrimitiveTopology::TriangleList,
        render_targets: &[gantry_host_api::pipeline::RenderTargetState {
            format: Format::R8G8B8A8Unorm,
            blend: gantry_host_api::pipeline::BlendState::default(),
            write_mask: gantry_host_api::pipeline::ColorWriteMask::ALL,
        }],
        depth_format: None,
        depth: gantry_host_api::pipeline::DepthState::default(),
        raster: gantry_host_api::pipeline::RasterState::default(),
        sample_count: 1,
    })
    .expect("gfx pipe")
}

fn register_gfx_meta(
    hkey: usize,
    pipe: GraphicsPipelineId,
    ordinal: Option<u64>,
    (depth_test, depth_write): (bool, bool),
    blend: bool,
    mask: u8,
) {
    registries().gfx_psos.write().unwrap().insert(
        (hkey, pipe),
        PsoInspectMeta {
            ordinal,
            stage: "graphics",
            depth_test: Some(depth_test),
            depth_write: Some(depth_write),
            blend0_enabled: Some(blend),
            write_mask0: Some(mask),
        },
    );
}

fn draw_op() -> ReplayOp {
    ReplayOp::Draw(DrawArgs {
        vertex_count: 3,
        instance_count: 1,
        first_vertex: 0,
        first_instance: 0,
    })
}

fn indexed_draw_op() -> ReplayOp {
    ReplayOp::DrawIndexed(DrawIndexedArgs::new(3))
}

fn indirect_draw_op() -> ReplayOp {
    ReplayOp::DrawIndirect(IndirectArgs::draws(0x1000, 1))
}

fn empty_begin_pass_op() -> ReplayOp {
    ReplayOp::BeginRenderPass {
        colors: Vec::new(),
        depth: None,
        area: None,
    }
}

fn report_with(
    passes: Vec<PassRecord>,
    samples: Vec<super::graph::PassBoundarySampleReport>,
) -> FrameInspectReport {
    FrameInspectReport {
        start_frame: 0,
        end_frame: 1,
        truncated: false,
        bytes_used: 0,
        max_bytes: DEFAULT_MAX_BYTES,
        png_targets_limit: 0,
        png_exports_written: 0,
        skip_deltas: SkipCounterDeltas::default(),
        skip_events: Vec::new(),
        graph: build_producer_consumer_graph(&passes),
        passes,
        targets: Vec::new(),
        pass_boundary_samples: samples,
        descriptor_slot_samples: Vec::new(),
        buffer_samples: Vec::new(),
        rt_timestamps: None,
        bvh_telemetry: None,
        bvh_rays: None,
        bvh_validation: None,
    }
}

fn pso_summary(
    pso_ordinal: Option<u64>,
    draws: u32,
    indirect: u32,
    (depth_test, depth_write): (bool, bool),
    blend: bool,
    mask: u8,
) -> PassPsoDrawSummary {
    PassPsoDrawSummary {
        pso_ordinal,
        pso_stage: Some("graphics"),
        draw_count: draws,
        indirect_count: indirect,
        depth_test: Some(depth_test),
        depth_write: Some(depth_write),
        blend0_enabled: Some(blend),
        write_mask0: Some(mask),
    }
}

#[test]
fn per_pso_draw_breakdown_attributes_seed_rebinds_and_unregistered_states() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let hkey = super::host_key(&host);
    let rs = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs");
    let pipes: Vec<GraphicsPipelineId> = (0..6).map(|_| mock_gfx_pipeline(&host, rs)).collect();
    let (seed, a, b, c, d, unregistered) =
        (pipes[0], pipes[1], pipes[2], pipes[3], pipes[4], pipes[5]);
    register_gfx_meta(hkey, seed, Some(1), (false, false), false, 0xF);
    register_gfx_meta(hkey, a, Some(2), (true, true), false, 0xF);
    register_gfx_meta(hkey, b, Some(3), (true, false), true, 0x7);
    // Two unregistered-ordinal PSOs with distinct fixed-function state must not collapse.
    register_gfx_meta(hkey, c, None, (true, false), true, 0xF);
    register_gfx_meta(hkey, d, None, (true, false), false, 0x0);

    let ops = vec![
        // Bound before the pass: becomes the seeded PSO.
        ReplayOp::BindGraphicsPipeline(seed),
        empty_begin_pass_op(),
        draw_op(),
        draw_op(),
        ReplayOp::BindGraphicsPipeline(a),
        draw_op(),
        indirect_draw_op(),
        ReplayOp::BindGraphicsPipeline(b),
        indexed_draw_op(),
        indirect_draw_op(),
        indirect_draw_op(),
        // Rebinding `a` aggregates into its existing entry.
        ReplayOp::BindGraphicsPipeline(a),
        draw_op(),
        ReplayOp::BindGraphicsPipeline(c),
        draw_op(),
        ReplayOp::BindGraphicsPipeline(d),
        draw_op(),
        ReplayOp::BindGraphicsPipeline(unregistered),
        draw_op(),
        ReplayOp::EndRenderPass,
        // Second pass: no in-pass bind, so draws attribute to the seeded PSO (`a`).
        ReplayOp::BindGraphicsPipeline(a),
        empty_begin_pass_op(),
        draw_op(),
        draw_op(),
        indexed_draw_op(),
        ReplayOp::EndRenderPass,
        dispatch_op(),
    ];
    let mut cap = ActiveCapture::new(0, GpuExecutionMilestonesSnapshot::default());
    harvest_into_capture(&mut cap, &host, &ops, &[], &HeapLookup::new());
    assert_eq!(cap.passes.len(), 3);

    let p0 = &cap.passes[0];
    assert_eq!(p0.kind, "graphics_pass");
    assert_eq!(
        p0.pso_draws,
        vec![
            pso_summary(Some(1), 2, 0, (false, false), false, 0xF),
            pso_summary(Some(2), 2, 1, (true, true), false, 0xF),
            pso_summary(Some(3), 1, 2, (true, false), true, 0x7),
            pso_summary(None, 1, 0, (true, false), true, 0xF),
            pso_summary(None, 1, 0, (true, false), false, 0x0),
            PassPsoDrawSummary {
                pso_ordinal: None,
                pso_stage: None,
                draw_count: 1,
                indirect_count: 0,
                depth_test: None,
                depth_write: None,
                blend0_enabled: None,
                write_mask0: None,
            },
        ]
    );
    assert!(!p0.pso_draws_truncated);
    assert_eq!(p0.draw_count, 8);
    assert_eq!(p0.indirect_count, 3);
    // Top-level scalars keep last-bound-PSO semantics (an unregistered bind leaves the last
    // registered PSO's fixed-function summary in place).
    assert_eq!(p0.pso_ordinal, None);
    assert_eq!(p0.depth_test, Some(true));
    assert_eq!(p0.blend0_enabled, Some(false));
    assert_eq!(p0.write_mask0, Some(0));

    let p1 = &cap.passes[1];
    assert_eq!(
        p1.pso_draws,
        vec![pso_summary(Some(2), 3, 0, (true, true), false, 0xF)]
    );
    assert_eq!(p1.pso_ordinal, Some(2));
    assert_eq!(p1.draw_count, 3);

    let p2 = &cap.passes[2];
    assert_eq!(p2.kind, "compute");
    assert!(p2.pso_draws.is_empty());
    assert!(!p2.pso_draws_truncated);

    let json = serialize_report_json(&report_with(cap.passes.clone(), Vec::new()));
    assert!(json.contains(
        "\"pso_draws\":[{\"pso_ordinal\":1,\"pso_stage\":\"graphics\",\"draw_count\":2,\"indirect_count\":0,\"depth_test\":false,\"depth_write\":false,\"blend0_enabled\":false,\"write_mask0\":15}"
    ));
    assert!(json.contains(
        "{\"pso_ordinal\":null,\"pso_stage\":null,\"draw_count\":1,\"indirect_count\":0,\"depth_test\":null,\"depth_write\":null,\"blend0_enabled\":null,\"write_mask0\":null}"
    ));
    assert!(json.contains("\"pso_draws_truncated\":false,\"indirect_args\":[]}"));
    assert!(json.contains(
        "\"dispatch_count\":1,\"pso_draws\":[],\"pso_draws_truncated\":false,\"indirect_args\":[]}"
    ));
    assert!(json.contains("\"schema_version\": 1"));

    for pipe in pipes {
        registries().gfx_psos.write().unwrap().remove(&(hkey, pipe));
    }
}

#[test]
fn per_pso_draw_breakdown_caps_at_64_entries_and_flags_truncation() {
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let hkey = super::host_key(&host);
    let rs = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs");
    let pipes: Vec<GraphicsPipelineId> = (0..66).map(|_| mock_gfx_pipeline(&host, rs)).collect();
    for (i, pipe) in pipes.iter().enumerate() {
        register_gfx_meta(hkey, *pipe, Some(i as u64), (true, true), false, 0xF);
    }

    let mut ops = vec![empty_begin_pass_op()];
    for pipe in &pipes {
        ops.push(ReplayOp::BindGraphicsPipeline(*pipe));
        ops.push(draw_op());
    }
    ops.push(ReplayOp::EndRenderPass);
    // A following pass starts with fresh per-pass state, seeded from the last bound PSO.
    ops.push(ReplayOp::BindGraphicsPipeline(pipes[0]));
    ops.push(empty_begin_pass_op());
    ops.push(draw_op());
    ops.push(ReplayOp::EndRenderPass);
    // Exactly 64 distinct PSOs plus a rebind of an existing one must not truncate.
    ops.push(empty_begin_pass_op());
    for pipe in &pipes[..64] {
        ops.push(ReplayOp::BindGraphicsPipeline(*pipe));
        ops.push(draw_op());
    }
    ops.push(ReplayOp::BindGraphicsPipeline(pipes[0]));
    ops.push(draw_op());
    ops.push(ReplayOp::EndRenderPass);

    let mut cap = ActiveCapture::new(0, GpuExecutionMilestonesSnapshot::default());
    harvest_into_capture(&mut cap, &host, &ops, &[], &HeapLookup::new());
    assert_eq!(cap.passes.len(), 3);

    let over = &cap.passes[0];
    assert_eq!(over.pso_draws.len(), 64);
    assert!(over.pso_draws_truncated);
    assert_eq!(over.draw_count, 66, "top-level counts are never capped");
    assert_eq!(over.pso_draws[0].pso_ordinal, Some(0));
    assert_eq!(over.pso_draws[63].pso_ordinal, Some(63));
    assert_eq!(over.pso_draws.iter().map(|e| e.draw_count).sum::<u32>(), 64);
    assert_eq!(over.pso_ordinal, Some(65), "scalar fields stay last-bound");

    let seeded = &cap.passes[1];
    assert_eq!(seeded.pso_draws.len(), 1);
    assert_eq!(seeded.pso_draws[0].pso_ordinal, Some(0));
    assert!(!seeded.pso_draws_truncated);

    let exact = &cap.passes[2];
    assert_eq!(exact.pso_draws.len(), 64);
    assert!(!exact.pso_draws_truncated);
    assert_eq!(exact.pso_draws[0].draw_count, 2);

    for pipe in pipes {
        registries().gfx_psos.write().unwrap().remove(&(hkey, pipe));
    }
}

#[test]
fn watch_tex_ids_parser_dedupes_trims_skips_invalid_and_caps() {
    assert_eq!(parse_watch_tex_ids("1,2,3"), vec![1, 2, 3]);
    assert_eq!(
        parse_watch_tex_ids(" 4294967307 , 9 ,\t9, 4294967307"),
        vec![4_294_967_307, 9]
    );
    assert!(parse_watch_tex_ids("").is_empty());
    assert!(parse_watch_tex_ids("   ").is_empty());
    assert!(parse_watch_tex_ids(",,,").is_empty());
    assert_eq!(
        parse_watch_tex_ids("x,-1,1.5,0x10,18446744073709551616,7,,"),
        vec![7]
    );
    let many = (0..40).map(|i| i.to_string()).collect::<Vec<_>>().join(",");
    let capped = parse_watch_tex_ids(&many);
    assert_eq!(capped.len(), MAX_WATCH_TEX_IDS);
    assert_eq!(capped, (0..MAX_WATCH_TEX_IDS as u64).collect::<Vec<_>>());

    let base = [
        ("NYXIA_FRAME_INSPECT_OUT", "out"),
        ("NYXIA_FRAME_INSPECT_FRAME", "1"),
    ];
    let off = parse_frame_inspect_config(env_from(&base)).expect("config");
    assert!(off.watch_tex_ids.is_empty());
    let on = parse_frame_inspect_config(env_from(&[
        base[0],
        base[1],
        ("NYXIA_FRAME_INSPECT_WATCH_TEX_IDS", " 11, 12 ,11,bad"),
    ]))
    .expect("config");
    assert_eq!(on.watch_tex_ids, vec![11, 12]);
    // The selector alone never enables the inspector.
    assert!(
        parse_frame_inspect_config(env_from(&[("NYXIA_FRAME_INSPECT_WATCH_TEX_IDS", "1")]))
            .is_none()
    );
}

struct BoundaryTexOpts {
    copy_source: bool,
    unordered_access: bool,
    msaa: bool,
    dimension_3d: bool,
    handle_format: Format,
}

impl Default for BoundaryTexOpts {
    fn default() -> Self {
        Self {
            copy_source: true,
            unordered_access: false,
            msaa: false,
            dimension_3d: false,
            handle_format: Format::R8G8B8A8Unorm,
        }
    }
}

struct BoundaryTex {
    tex: TextureId,
    view: TextureViewId,
    opaque: u64,
    _res: Box<dyn std::any::Any>,
}

fn make_boundary_tex(
    host: &Arc<dyn HostGpu>,
    tracker: &UploadTracker,
    size: u32,
    state: ResourceState,
    opts: BoundaryTexOpts,
) -> BoundaryTex {
    let desc = TextureDesc::texture_2d(
        size,
        size,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            render_target: true,
            unordered_access: opts.unordered_access,
            copy_source: opts.copy_source,
            copy_dest: true,
            ..TextureUsage::NONE
        },
    )
    .in_memory(MemoryClass::Device)
    .starting_in(state);
    let tex = host.create_texture(&desc).expect("boundary tex");
    let view = host
        .create_texture_view(&TextureViewDesc {
            texture: tex,
            format: Format::R8G8B8A8Unorm,
            dimension: TextureViewDimension::D2,
            aspect: TextureAspect::Color,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        })
        .expect("boundary view");
    let mut d3d = D3D12_RESOURCE_DESC::texture_2d(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        u64::from(size),
        size,
        D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    );
    if opts.msaa {
        d3d.sample_desc.count = 4;
    }
    if opts.dimension_3d {
        d3d.dimension = crate::types::D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    }
    let res = new_resource(
        Arc::clone(host),
        ResourceHandle::Texture {
            id: tex,
            format: opts.handle_format,
        },
        d3d,
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        0,
        tracker,
    );
    let inner = Arc::clone(&res.state.inner);
    inner.set_tracked_texture_state(state);
    super::insert_texture_entry(host, tex, &inner, true);
    registries().views.write().unwrap().insert(
        (super::host_key(host), view),
        TextureViewMeta {
            kind: TextureViewKind::Rtv,
            tex_id: tex,
            width: size,
            height: size,
            format: opts.handle_format,
            base_mip: 0,
            base_layer: 0,
            is_depth: false,
        },
    );
    BoundaryTex {
        tex,
        view,
        opaque: crate::trace::opaque_texture_id(tex),
        _res: Box::new(res),
    }
}

fn forget_boundary_tex(host: &Arc<dyn HostGpu>, t: &BoundaryTex) {
    let hkey = super::host_key(host);
    registries().views.write().unwrap().remove(&(hkey, t.view));
    registries()
        .textures
        .write()
        .unwrap()
        .remove(&(hkey, t.tex));
}

fn begin_pass_for(view: TextureViewId) -> ReplayOp {
    ReplayOp::BeginRenderPass {
        colors: vec![ColorAttachment {
            view,
            load: LoadOp::Load,
            store: StoreOp::Store,
            clear: [0.0; 4],
        }],
        depth: Option::<DepthAttachment>::None,
        area: None,
    }
}

fn rt_range() -> SubresourceRange {
    SubresourceRange::whole(TextureAspect::Color, 1, 1)
}

fn tex_barrier(tex: TextureId, before: ResourceState, after: ResourceState) -> ReplayOp {
    ReplayOp::Barriers(vec![Barrier::texture(tex, rt_range(), before, after)])
}

fn solid_rgba8(size: u32, px: [u8; 4]) -> TextureFixture {
    let mut data = Vec::with_capacity((size * size * 4) as usize);
    for _ in 0..size * size {
        data.extend_from_slice(&px);
    }
    (size, 4, data)
}

fn install_test_capture() {
    *super::ACTIVE_CAPTURE.lock().unwrap() = Some(ActiveCapture::new(
        0,
        GpuExecutionMilestonesSnapshot::default(),
    ));
}

fn take_test_capture() -> ActiveCapture {
    super::ACTIVE_CAPTURE
        .lock()
        .unwrap()
        .take()
        .expect("test capture installed")
}

fn replay_for_test(
    host: &Arc<dyn HostGpu>,
    ops: &[ReplayOp],
    injector: &mut Option<BoundaryInjector>,
) -> GpuResult<()> {
    let cmd = host
        .create_command_list(CommandListKind::Graphics)
        .expect("cmdlist");
    let res = crate::cmdlist::replay_ops_with_boundary(&**host, cmd, ops, injector);
    host.destroy_command_list(cmd);
    res
}

fn events_of(tracking: &TrackingMockHost) -> Vec<String> {
    tracking.events.lock().unwrap().clone()
}

#[test]
fn boundary_injection_brackets_the_pass_and_decodes_pre_and_post_patches() {
    let _lock = ACTIVE_CAPTURE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let tracking = Arc::new(TrackingMockHost::new());
    let host: Arc<dyn HostGpu> = tracking.clone();
    let tracker = UploadTracker::default();
    let t = make_boundary_tex(
        &host,
        &tracker,
        32,
        ResourceState::Common,
        Default::default(),
    );
    tracking
        .fixtures
        .lock()
        .unwrap()
        .insert(t.tex, solid_rgba8(32, [10, 20, 30, 255]));
    *tracking.fixture_on_end_pass.lock().unwrap() =
        Some((t.tex, solid_rgba8(32, [200, 100, 50, 255])));

    install_test_capture();
    let mut injector = BoundaryInjector::begin(&host, &[t.opaque], DEFAULT_MAX_BYTES);
    assert!(injector.is_some());
    let ops = vec![
        tex_barrier(t.tex, ResourceState::Common, ResourceState::RenderTarget),
        begin_pass_for(t.view),
        ReplayOp::EndRenderPass,
        tex_barrier(
            t.tex,
            ResourceState::RenderTarget,
            ResourceState::ShaderResource,
        ),
    ];
    replay_for_test(&host, &ops, &mut injector).expect("replay");
    let group = injector.take().expect("injector").finish();

    let copy_cycle = |state: &str| {
        [
            format!("barriers:{state}->CopySource"),
            "copy_t2b".to_string(),
            format!("barriers:CopySource->{state}"),
        ]
    };
    let mut expected: Vec<String> = vec!["barriers:Common->RenderTarget".to_string()];
    // 32x32 produces two distinct patches (`center` at (8,8) and `outer_top` at (8,0)).
    expected.extend(copy_cycle("RenderTarget"));
    expected.extend(copy_cycle("RenderTarget"));
    expected.push("begin_pass".to_string());
    expected.push("end_pass".to_string());
    expected.extend(copy_cycle("RenderTarget"));
    expected.extend(copy_cycle("RenderTarget"));
    expected.push("barriers:RenderTarget->ShaderResource".to_string());
    assert_eq!(events_of(&tracking), expected);
    assert_eq!(
        tracking.transfers_in_pass.load(Ordering::Relaxed),
        0,
        "no copy may be recorded inside the render pass"
    );
    assert_eq!(tracking.buffers_created.load(Ordering::Relaxed), 4);
    // Matching center and outer_top patch regions pre and post.
    let copies = tracking.copy_aspects.lock().unwrap().clone();
    assert_eq!(copies.len(), 4);
    assert_eq!(copies[0], copies[2]);
    assert_eq!(copies[1], copies[3]);
    assert_eq!(copies[0].2, Offset3::new(8, 8, 0));
    assert_eq!(copies[0].3, Extent3::new(16, 16, 1));
    assert_eq!(copies[1].2, Offset3::new(8, 0, 0));
    assert_eq!(copies[1].3, Extent3::new(16, 16, 1));

    // Harvest binds the FIFO samples to the harvested pass and submission.
    let mut cap = take_test_capture();
    harvest_into_capture_impl(
        &mut cap,
        &host,
        &ops,
        &[],
        &[],
        &HeapLookup::new(),
        Some(group),
    );
    assert_eq!(cap.passes.len(), 1);
    assert_eq!(cap.boundary.bound_len(), 4);
    assert_eq!(cap.boundary.pending_len(), 0);
    let staged_buffers = cap.boundary.bound_staged_buffers();
    assert_eq!(staged_buffers.len(), 4);

    let dir = unique_temp_dir("boundary_e2e");
    let cfg = FrameInspectConfig {
        out_dir: dir.to_string_lossy().into_owned(),
        trigger_file: None,
        trigger_frame: Some(0),
        trigger_after_3d_frames: None,
        trigger_after_rt_frames: None,
        trigger_after_rt_traversal_frames: None,
        max_bytes: DEFAULT_MAX_BYTES,
        png_targets: 0,
        exit_after_capture: false,
        watch_tex_ids: vec![t.opaque],
        watch_desc_slots: Vec::new(),
        watch_psos: Vec::new(),
    };
    let report = finalize_capture(&host, &cfg, cap, 1, None);
    assert_eq!(report.pass_boundary_samples.len(), 4);
    let (before_center, before_top, after_center, after_top) = (
        &report.pass_boundary_samples[0],
        &report.pass_boundary_samples[1],
        &report.pass_boundary_samples[2],
        &report.pass_boundary_samples[3],
    );
    for s in [before_center, before_top, after_center, after_top] {
        assert_eq!(s.pass_ordinal, Some(0));
        assert_eq!(s.submission_index, 0);
        assert_eq!(s.tex_id, t.opaque);
        assert_eq!(s.extent, [16, 16]);
        assert_eq!(s.skip_reason, None);
    }
    assert_eq!(
        (before_center.phase, before_center.patch),
        ("before", "center")
    );
    assert_eq!(
        (before_top.phase, before_top.patch),
        ("before", "outer_top")
    );
    assert_eq!(
        (after_center.phase, after_center.patch),
        ("after", "center")
    );
    assert_eq!((after_top.phase, after_top.patch), ("after", "outer_top"));
    assert_eq!(before_center.offset, [8, 8]);
    assert_eq!(before_top.offset, [8, 0]);
    assert_eq!(after_center.offset, [8, 8]);
    assert_eq!(after_top.offset, [8, 0]);
    let Some(DecodedStats::Color(pre)) = &before_center.stats else {
        panic!("expected decoded pre stats");
    };
    let Some(DecodedStats::Color(post)) = &after_center.stats else {
        panic!("expected decoded post stats");
    };
    assert_eq!(pre.pixel_count, 256);
    assert!((pre.center_px[0] - 10.0 / 255.0).abs() < 1e-5);
    assert!((pre.center_px[1] - 20.0 / 255.0).abs() < 1e-5);
    assert!((post.center_px[0] - 200.0 / 255.0).abs() < 1e-5);
    assert!((post.center_px[2] - 50.0 / 255.0).abs() < 1e-5);
    // Four 16x16 RGBA8 patches (4096 bytes each at 256-byte row pitch) were charged up front.
    assert!(report.bytes_used >= 16_384);
    // Every boundary staging buffer was released after decode.
    for buf in staged_buffers {
        assert!(
            host.buffer_desc(buf).is_err(),
            "staging buffer must be destroyed"
        );
    }

    let json = serialize_report_json(&report);
    assert!(json.contains("\"pass_boundary_samples\": ["));
    assert!(json.contains("\"phase\":\"before\""));
    assert!(json.contains("\"phase\":\"after\""));
    assert!(json.contains("\"patch\":\"center\""));
    assert!(json.contains("\"patch\":\"outer_top\""));
    assert!(json.contains(&format!("\"tex_id\":{}", t.opaque)));
    assert!(json.contains("\"schema_version\": 1"));

    forget_boundary_tex(&host, &t);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn boundary_injection_promotes_undefined_to_common_and_tracks_barriers() {
    let _lock = ACTIVE_CAPTURE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let tracking = Arc::new(TrackingMockHost::new());
    let host: Arc<dyn HostGpu> = tracking.clone();
    let tracker = UploadTracker::default();
    let t = make_boundary_tex(
        &host,
        &tracker,
        8,
        ResourceState::Undefined,
        Default::default(),
    );

    install_test_capture();
    let mut injector = BoundaryInjector::begin(&host, &[t.opaque], DEFAULT_MAX_BYTES);
    let ops = vec![
        // Pass 0 starts from the seeded `Undefined` state.
        begin_pass_for(t.view),
        ReplayOp::EndRenderPass,
        // Replayed barriers move the effective state, so pass 1 restores to `CopyDest`.
        tex_barrier(t.tex, ResourceState::Common, ResourceState::CopyDest),
        begin_pass_for(t.view),
        ReplayOp::EndRenderPass,
    ];
    replay_for_test(&host, &ops, &mut injector).expect("replay");
    let _group = injector.take().expect("injector").finish();

    let events = events_of(&tracking);
    let expected: Vec<&str> = vec![
        "barriers:Undefined->CopySource",
        "copy_t2b",
        "barriers:CopySource->Common",
        "begin_pass",
        "end_pass",
        "barriers:Common->CopySource",
        "copy_t2b",
        "barriers:CopySource->Common",
        "barriers:Common->CopyDest",
        "barriers:CopyDest->CopySource",
        "copy_t2b",
        "barriers:CopySource->CopyDest",
        "begin_pass",
        "end_pass",
        "barriers:CopyDest->CopySource",
        "copy_t2b",
        "barriers:CopySource->CopyDest",
    ];
    assert_eq!(events, expected);

    // The next materialized list continues from the tracked state, not the stale tracked one.
    let mut next = BoundaryInjector::begin(&host, &[t.opaque], DEFAULT_MAX_BYTES);
    let before_len = events_of(&tracking).len();
    replay_for_test(
        &host,
        &[begin_pass_for(t.view), ReplayOp::EndRenderPass],
        &mut next,
    )
    .expect("replay next");
    let events = events_of(&tracking);
    assert_eq!(events[before_len], "barriers:CopyDest->CopySource");
    let _ = next.take().map(BoundaryInjector::finish);

    take_test_capture();
    forget_boundary_tex(&host, &t);
}

#[test]
fn boundary_injection_adds_zero_host_ops_without_an_injector() {
    let tracking = Arc::new(TrackingMockHost::new());
    let host: Arc<dyn HostGpu> = tracking.clone();
    let tracker = UploadTracker::default();
    let t = make_boundary_tex(
        &host,
        &tracker,
        8,
        ResourceState::Common,
        Default::default(),
    );
    let ops = vec![
        tex_barrier(t.tex, ResourceState::Common, ResourceState::RenderTarget),
        begin_pass_for(t.view),
        ReplayOp::EndRenderPass,
    ];

    // Empty watch list: no injector at all (and no capture lookup).
    let mut none = BoundaryInjector::begin(&host, &[], DEFAULT_MAX_BYTES);
    assert!(none.is_none());
    replay_for_test(&host, &ops, &mut none).expect("replay");
    assert_eq!(
        events_of(&tracking),
        vec!["barriers:Common->RenderTarget", "begin_pass", "end_pass"]
    );
    assert_eq!(tracking.buffers_created.load(Ordering::Relaxed), 0);

    // No active capture: the injector is not created either.
    let _lock = ACTIVE_CAPTURE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    assert!(BoundaryInjector::begin(&host, &[t.opaque], DEFAULT_MAX_BYTES).is_none());

    // A watched texture that no pass writes adds nothing either.
    let other = make_boundary_tex(
        &host,
        &tracker,
        8,
        ResourceState::Common,
        Default::default(),
    );
    install_test_capture();
    let mut unrelated = BoundaryInjector::begin(&host, &[other.opaque], DEFAULT_MAX_BYTES);
    let before = events_of(&tracking).len();
    replay_for_test(&host, &ops, &mut unrelated).expect("replay");
    assert_eq!(
        events_of(&tracking)[before..],
        ["barriers:Common->RenderTarget", "begin_pass", "end_pass"]
    );
    assert_eq!(tracking.buffers_created.load(Ordering::Relaxed), 0);
    let _ = unrelated.take().map(BoundaryInjector::finish);
    let cap = take_test_capture();
    assert_eq!(cap.boundary.pending_len(), 0);

    forget_boundary_tex(&host, &t);
    forget_boundary_tex(&host, &other);
}

#[test]
fn boundary_injection_records_skip_reasons_without_copying() {
    let _lock = ACTIVE_CAPTURE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let tracking = Arc::new(TrackingMockHost::new());
    let host: Arc<dyn HostGpu> = tracking.clone();
    let tracker = UploadTracker::default();
    let msaa = make_boundary_tex(
        &host,
        &tracker,
        8,
        ResourceState::Common,
        BoundaryTexOpts {
            msaa: true,
            ..Default::default()
        },
    );
    let volume = make_boundary_tex(
        &host,
        &tracker,
        8,
        ResourceState::Common,
        BoundaryTexOpts {
            dimension_3d: true,
            ..Default::default()
        },
    );
    let block_compressed = make_boundary_tex(
        &host,
        &tracker,
        8,
        ResourceState::Common,
        BoundaryTexOpts {
            handle_format: Format::Bc1Unorm,
            ..Default::default()
        },
    );
    let no_copy = make_boundary_tex(
        &host,
        &tracker,
        8,
        ResourceState::Common,
        BoundaryTexOpts {
            copy_source: false,
            ..Default::default()
        },
    );
    let all = [&msaa, &volume, &block_compressed, &no_copy];
    let watch: Vec<u64> = all.iter().map(|t| t.opaque).collect();

    install_test_capture();
    let mut injector = BoundaryInjector::begin(&host, &watch, DEFAULT_MAX_BYTES);
    let mut ops = Vec::new();
    for t in all {
        ops.push(begin_pass_for(t.view));
        ops.push(ReplayOp::EndRenderPass);
    }
    replay_for_test(&host, &ops, &mut injector).expect("replay");
    let group = injector.take().expect("injector").finish();

    // Only the begin/end pass events: skipped samples never emit barriers or copies.
    assert_eq!(
        events_of(&tracking),
        ["begin_pass", "end_pass"].repeat(all.len())
    );
    assert_eq!(tracking.buffers_created.load(Ordering::Relaxed), 0);

    let mut cap = take_test_capture();
    let reasons: Vec<(usize, &str, &str)> = cap
        .boundary
        .pending_view()
        .into_iter()
        .map(|(pass, phase, reason)| (pass as usize, phase, reason.expect("skip record")))
        .collect();
    assert_eq!(
        reasons,
        vec![
            (0, "before", "msaa"),
            (0, "after", "msaa"),
            (1, "before", "not_2d_texture"),
            (1, "after", "not_2d_texture"),
            (2, "before", "unsupported_format"),
            (2, "after", "unsupported_format"),
            (3, "before", "not_copy_source"),
            (3, "after", "not_copy_source"),
        ]
    );
    // Skipped samples charge no staging bytes.
    assert_eq!(cap.boundary.reserved_bytes(), 0);

    harvest_into_capture_impl(
        &mut cap,
        &host,
        &ops,
        &[],
        &[],
        &HeapLookup::new(),
        Some(group),
    );
    let dir = unique_temp_dir("boundary_skips");
    let cfg = FrameInspectConfig {
        out_dir: dir.to_string_lossy().into_owned(),
        trigger_file: None,
        trigger_frame: Some(0),
        trigger_after_3d_frames: None,
        trigger_after_rt_frames: None,
        trigger_after_rt_traversal_frames: None,
        max_bytes: DEFAULT_MAX_BYTES,
        png_targets: 0,
        exit_after_capture: false,
        watch_tex_ids: watch,
        watch_desc_slots: Vec::new(),
        watch_psos: Vec::new(),
    };
    let report = finalize_capture(&host, &cfg, cap, 1, None);
    assert_eq!(report.pass_boundary_samples.len(), 8);
    for (i, s) in report.pass_boundary_samples.iter().enumerate() {
        assert!(s.stats.is_none());
        assert_eq!(s.pass_ordinal, Some((i / 2) as u32));
        assert!(s.skip_reason.is_some());
    }
    assert!(serialize_report_json(&report).contains("\"skip_reason\":\"not_copy_source\""));

    for t in all {
        forget_boundary_tex(&host, t);
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn boundary_injection_enforces_sample_cap_and_byte_budget() {
    let _lock = ACTIVE_CAPTURE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let tracking = Arc::new(TrackingMockHost::new());
    let host: Arc<dyn HostGpu> = tracking.clone();
    let tracker = UploadTracker::default();
    let t = make_boundary_tex(
        &host,
        &tracker,
        32,
        ResourceState::RenderTarget,
        Default::default(),
    );

    // Hard cap: 48 samples (12 passes * 2 distinct patches * 2 phases on 32x32);
    // later passes record `cap_exceeded` skips.
    install_test_capture();
    let mut injector = BoundaryInjector::begin(&host, &[t.opaque], DEFAULT_MAX_BYTES);
    let mut ops = Vec::new();
    for _ in 0..14 {
        ops.push(begin_pass_for(t.view));
        ops.push(ReplayOp::EndRenderPass);
    }
    replay_for_test(&host, &ops, &mut injector).expect("replay");
    let copies = events_of(&tracking)
        .iter()
        .filter(|e| *e == "copy_t2b")
        .count();
    assert_eq!(copies, super::boundary::MAX_BOUNDARY_SAMPLES);
    assert_eq!(
        tracking.buffers_created.load(Ordering::Relaxed),
        super::boundary::MAX_BOUNDARY_SAMPLES
    );
    let _ = injector.take().expect("injector").finish();
    let cap = take_test_capture();
    let skipped = cap
        .boundary
        .pending_view()
        .into_iter()
        .filter(|(_, _, reason)| *reason == Some("cap_exceeded"))
        .count();
    assert_eq!(skipped, 8, "passes 12 and 13 skip both patches and phases");
    assert_eq!(cap.boundary.pending_len(), 56);
    assert_eq!(cap.boundary.reserved_bytes(), 48 * 4096);

    // Byte budget: one pair needs 2 * 4096 bytes; 8191 cannot hold it, so both patches skip.
    let tracking2 = Arc::new(TrackingMockHost::new());
    let host2: Arc<dyn HostGpu> = tracking2.clone();
    let t2 = make_boundary_tex(
        &host2,
        &tracker,
        32,
        ResourceState::RenderTarget,
        Default::default(),
    );
    install_test_capture();
    let mut tight = BoundaryInjector::begin(&host2, &[t2.opaque], 8191);
    replay_for_test(
        &host2,
        &[begin_pass_for(t2.view), ReplayOp::EndRenderPass],
        &mut tight,
    )
    .expect("replay");
    assert_eq!(events_of(&tracking2), ["begin_pass", "end_pass"]);
    assert_eq!(tracking2.buffers_created.load(Ordering::Relaxed), 0);
    let _ = tight.take().expect("injector").finish();
    let cap2 = take_test_capture();
    assert_eq!(cap2.boundary.pending_len(), 4);
    assert!(
        cap2.boundary
            .pending_view()
            .iter()
            .all(|(_, _, reason)| *reason == Some("budget_exceeded"))
    );
    assert_eq!(cap2.boundary.reserved_bytes(), 0);

    forget_boundary_tex(&host, &t);
    forget_boundary_tex(&host2, &t2);
}

#[test]
fn boundary_samples_are_released_when_the_replay_or_submit_fails() {
    let _lock = ACTIVE_CAPTURE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let tracking = Arc::new(TrackingMockHost::new());
    let host: Arc<dyn HostGpu> = tracking.clone();
    let tracker = UploadTracker::default();
    let t = make_boundary_tex(
        &host,
        &tracker,
        16,
        ResourceState::RenderTarget,
        Default::default(),
    );
    let ops = vec![begin_pass_for(t.view), ReplayOp::EndRenderPass];

    // Replay failure: dropping the unfinished injector destroys its never-submitted buffers and
    // returns its cap reservation.
    install_test_capture();
    let mut aborted = BoundaryInjector::begin(&host, &[t.opaque], DEFAULT_MAX_BYTES);
    replay_for_test(&host, &ops, &mut aborted).expect("replay");
    assert_eq!(tracking.buffers_created.load(Ordering::Relaxed), 2);
    assert_eq!(tracking.buffers_destroyed.load(Ordering::Relaxed), 0);
    drop(aborted);
    assert_eq!(tracking.buffers_destroyed.load(Ordering::Relaxed), 2);
    let cap = take_test_capture();
    assert_eq!(cap.boundary.pending_len(), 0);
    assert_eq!(cap.boundary.reserved_bytes(), 0);

    // Submit failure: the batch guard discards still-pending groups and frees their buffers.
    install_test_capture();
    let mut injector = BoundaryInjector::begin(&host, &[t.opaque], DEFAULT_MAX_BYTES);
    replay_for_test(&host, &ops, &mut injector).expect("replay");
    let group = injector.take().expect("injector").finish();
    {
        let cap = super::ACTIVE_CAPTURE.lock().unwrap();
        assert_eq!(cap.as_ref().expect("capture").boundary.pending_len(), 2);
    }
    let destroyed_before = tracking.buffers_destroyed.load(Ordering::Relaxed);
    {
        let mut guard = PendingBoundaryGuard::new(Arc::clone(&host));
        guard.push(group);
    }
    assert_eq!(
        tracking.buffers_destroyed.load(Ordering::Relaxed),
        destroyed_before + 2
    );
    let cap = take_test_capture();
    assert_eq!(cap.boundary.pending_len(), 0);
    assert_eq!(cap.boundary.bound_len(), 0);
    assert_eq!(cap.boundary.reserved_bytes(), 0);

    // Successful submit: harvested groups are bound, so the guard leaves them alone.
    install_test_capture();
    let mut injector = BoundaryInjector::begin(&host, &[t.opaque], DEFAULT_MAX_BYTES);
    replay_for_test(&host, &ops, &mut injector).expect("replay");
    let group = injector.take().expect("injector").finish();
    let mut cap = take_test_capture();
    harvest_into_capture_impl(
        &mut cap,
        &host,
        &ops,
        &[],
        &[],
        &HeapLookup::new(),
        Some(group),
    );
    *super::ACTIVE_CAPTURE.lock().unwrap() = Some(cap);
    let destroyed_before = tracking.buffers_destroyed.load(Ordering::Relaxed);
    {
        let mut guard = PendingBoundaryGuard::new(Arc::clone(&host));
        guard.push(group);
    }
    assert_eq!(
        tracking.buffers_destroyed.load(Ordering::Relaxed),
        destroyed_before
    );
    let cap = take_test_capture();
    assert_eq!(cap.boundary.bound_len(), 2);

    forget_boundary_tex(&host, &t);
}

#[test]
fn watch_desc_slots_and_psos_parsers_dedup_trim_skip_invalid_and_cap() {
    use super::{MAX_WATCH_DESC_SLOTS, MAX_WATCH_PSOS, parse_watch_desc_slots, parse_watch_psos};

    assert_eq!(
        parse_watch_desc_slots(
            "0:21, 1:0 , 1:1 , 0 : 21 , bad, 1:, :2, 1:2:3, -1:0, 99999999999:0"
        ),
        vec![(0, 21), (1, 0), (1, 1)]
    );
    assert!(parse_watch_desc_slots("").is_empty());
    assert!(parse_watch_desc_slots(",,,").is_empty());
    let many_slots = (0..30)
        .map(|i| format!("1:{i}"))
        .collect::<Vec<_>>()
        .join(",");
    let capped_slots = parse_watch_desc_slots(&many_slots);
    assert_eq!(capped_slots.len(), MAX_WATCH_DESC_SLOTS);
    assert_eq!(
        capped_slots,
        (0..MAX_WATCH_DESC_SLOTS as u32)
            .map(|i| (1, i))
            .collect::<Vec<_>>()
    );

    assert_eq!(
        parse_watch_psos(" 50614, 50612 , 50614, 4294967300 , bad, -1, 0x10,,"),
        vec![50_614, 50_612, 4_294_967_300]
    );
    assert!(parse_watch_psos("").is_empty());
    let many_psos = (0..50).map(|i| i.to_string()).collect::<Vec<_>>().join(",");
    let capped_psos = parse_watch_psos(&many_psos);
    assert_eq!(capped_psos.len(), MAX_WATCH_PSOS);
    assert_eq!(capped_psos, (0..MAX_WATCH_PSOS as u64).collect::<Vec<_>>());

    let base = [
        ("NYXIA_FRAME_INSPECT_OUT", "out"),
        ("NYXIA_FRAME_INSPECT_FRAME", "1"),
    ];
    let off = parse_frame_inspect_config(env_from(&base)).expect("config");
    assert!(off.watch_desc_slots.is_empty());
    assert!(off.watch_psos.is_empty());
    let on = parse_frame_inspect_config(env_from(&[
        base[0],
        base[1],
        ("NYXIA_FRAME_INSPECT_WATCH_DESC_SLOTS", "0:21, 1:2, 0:21"),
        ("NYXIA_FRAME_INSPECT_WATCH_PSOS", "100, 200, 100"),
    ]))
    .expect("config");
    assert_eq!(on.watch_desc_slots, vec![(0, 21), (1, 2)]);
    assert_eq!(on.watch_psos, vec![100, 200]);

    // Watch selectors alone must not enable the inspector.
    assert!(
        parse_frame_inspect_config(env_from(&[
            ("NYXIA_FRAME_INSPECT_WATCH_DESC_SLOTS", "0:1"),
            ("NYXIA_FRAME_INSPECT_WATCH_PSOS", "100"),
        ]))
        .is_none()
    );
}

#[test]
fn descriptor_slot_snapshot_covers_all_kinds_and_consumption_time_invalidation() {
    use gantry_host_api::descriptor::{BufferView, Descriptor, DescriptorRange, SamplerDesc};

    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let hkey = super::host_key(&host);
    let rs = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs");
    let pso_watched = mock_gfx_pipeline(&host, rs);
    let pso_other = mock_gfx_pipeline(&host, rs);
    register_gfx_meta(hkey, pso_watched, Some(50_614), (true, true), false, 0xF);
    register_gfx_meta(hkey, pso_other, Some(99_999), (true, true), false, 0xF);

    let tex_desc = TextureDesc::texture_2d(
        16,
        16,
        Format::R8G8B8A8Unorm,
        TextureUsage {
            unordered_access: true,
            ..TextureUsage::NONE
        },
    )
    .in_memory(MemoryClass::Device);
    let tex_srv = host.create_texture(&tex_desc).expect("srv tex");
    let tex_uav = host.create_texture(&tex_desc).expect("uav tex");
    let srv_view = host
        .create_texture_view(&TextureViewDesc {
            texture: tex_srv,
            format: Format::R8G8B8A8Unorm,
            dimension: TextureViewDimension::D2,
            aspect: TextureAspect::Color,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        })
        .expect("srv view");
    let uav_view = host
        .create_texture_view(&TextureViewDesc {
            texture: tex_uav,
            format: Format::R8G8B8A8Unorm,
            dimension: TextureViewDimension::D2,
            aspect: TextureAspect::Color,
            base_mip: 0,
            mip_count: 1,
            base_layer: 0,
            layer_count: 1,
        })
        .expect("uav view");
    registries().views.write().unwrap().insert(
        (hkey, srv_view),
        TextureViewMeta {
            kind: TextureViewKind::Srv,
            tex_id: tex_srv,
            width: 16,
            height: 16,
            format: Format::R8G8B8A8Unorm,
            base_mip: 0,
            base_layer: 0,
            is_depth: false,
        },
    );
    registries().views.write().unwrap().insert(
        (hkey, uav_view),
        TextureViewMeta {
            kind: TextureViewKind::Uav,
            tex_id: tex_uav,
            width: 16,
            height: 16,
            format: Format::R8G8B8A8Unorm,
            base_mip: 0,
            base_layer: 0,
            is_depth: false,
        },
    );

    let srv_heap = new_test_heap_entry(&host, 8);
    let srv_heap_id = srv_heap.host_heap_id().expect("srv heap");
    let smp_heap = new_test_heap_entry(&host, 4);
    let smp_heap_id = smp_heap.host_heap_id().expect("smp heap");
    let bv = BufferView {
        address: 0x2_0000_0000,
        size: 64,
        stride: 16,
        format: Some(Format::R32G32B32A32Float),
    };
    {
        let mut slots = srv_heap.slots.write().unwrap();
        slots[0] = CpuDescriptorSlot::Shader(Descriptor::Buffer(bv));
        slots[1] = CpuDescriptorSlot::Shader(Descriptor::Texture(srv_view));
        slots[2] = CpuDescriptorSlot::Shader(Descriptor::StorageTexture(uav_view));
        slots[3] = CpuDescriptorSlot::Empty;
        // Rebound table starting at offset 4 with a different buffer view (never drawn after).
        slots[4] =
            CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(0x3_0000_0000, 32)));
    }
    {
        let mut slots = smp_heap.slots.write().unwrap();
        slots[0] = CpuDescriptorSlot::Shader(Descriptor::Sampler(SamplerDesc::default()));
    }
    let mut heaps = HeapLookup::new();
    heaps.insert(srv_heap_id, srv_heap);
    heaps.insert(smp_heap_id, smp_heap);

    let tbl0 = DescriptorRange::new(srv_heap_id, 0, 4);
    let tbl0_unused = DescriptorRange::new(srv_heap_id, 4, 4);
    let tbl1 = DescriptorRange::new(smp_heap_id, 0, 1);

    let ops = vec![
        // Pass 0: watched PSO binds tables and issues two draws -> snapshot ONCE.
        empty_begin_pass_op(),
        ReplayOp::BindGraphicsPipeline(pso_watched),
        ReplayOp::SetDescriptorTable {
            parameter: 0,
            ranges: vec![tbl0],
        },
        ReplayOp::SetDescriptorTable {
            parameter: 1,
            ranges: vec![tbl1],
        },
        draw_op(),
        draw_op(),
        // Rebind table without drawing -> must NOT snapshot at pass end.
        ReplayOp::SetDescriptorTable {
            parameter: 0,
            ranges: vec![tbl0_unused],
        },
        // Rebind watched PSO without drawing -> still no unused snapshot.
        ReplayOp::BindGraphicsPipeline(pso_other),
        ReplayOp::EndRenderPass,
        // Pass 1: unwatched PSO -> NO snapshots.
        empty_begin_pass_op(),
        ReplayOp::BindGraphicsPipeline(pso_other),
        ReplayOp::SetDescriptorTable {
            parameter: 0,
            ranges: vec![tbl0],
        },
        draw_op(),
        ReplayOp::EndRenderPass,
    ];

    let mut cap = ActiveCapture::new(0, GpuExecutionMilestonesSnapshot::default());
    cap.watch_desc_slots = vec![(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (9, 0)];
    cap.watch_psos = vec![50_614];
    harvest_into_capture(&mut cap, &host, &ops, &[], &heaps);

    assert_eq!(cap.descriptor_slot_samples.len(), 6);
    for s in &cap.descriptor_slot_samples {
        assert_eq!(s.pass_ordinal, Some(0));
        assert_eq!(s.pso_ordinal, Some(50_614));
        assert_eq!(s.submission_index, 0);
    }
    let s_buf = &cap.descriptor_slot_samples[0];
    assert_eq!(s_buf.kind, "buffer");
    assert_eq!(s_buf.address, Some(0x2_0000_0000));
    assert_eq!(s_buf.size, Some(64));
    assert_eq!(s_buf.stride, Some(16));
    assert_eq!(s_buf.format, Some("R32G32B32A32Float"));
    assert_eq!(cap.descriptor_slot_samples[1].kind, "texture");
    assert_eq!(
        cap.descriptor_slot_samples[1].tex_id,
        Some(opaque_texture_id(tex_srv))
    );
    assert_eq!(cap.descriptor_slot_samples[2].kind, "storage_texture");
    assert_eq!(
        cap.descriptor_slot_samples[2].tex_id,
        Some(opaque_texture_id(tex_uav))
    );
    assert_eq!(cap.descriptor_slot_samples[3].kind, "empty");
    assert_eq!(cap.descriptor_slot_samples[4].kind, "sampler");
    assert_eq!(cap.descriptor_slot_samples[5].kind, "unbound");
    assert_eq!(cap.watched_buffer_views, vec![(0x2_0000_0000, 64)]);

    // Cleanup global registries.
    registries()
        .gfx_psos
        .write()
        .unwrap()
        .remove(&(hkey, pso_watched));
    registries()
        .gfx_psos
        .write()
        .unwrap()
        .remove(&(hkey, pso_other));
    registries()
        .views
        .write()
        .unwrap()
        .remove(&(hkey, srv_view));
    registries()
        .views
        .write()
        .unwrap()
        .remove(&(hkey, uav_view));
}

#[test]
fn buffer_readback_resolves_host_bda_rejects_guest_va_decodes_nan_inf_and_caps() {
    use gantry_host_api::descriptor::BufferView;
    use gantry_host_api::resource::{BufferDesc, BufferUsage};

    let _lock = ACTIVE_CAPTURE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let tracking = Arc::new(TrackingMockHost::new());
    let host: Arc<dyn HostGpu> = tracking.clone();
    let hkey = super::host_key(&host);

    let buf_desc = BufferDesc::new(
        256,
        BufferUsage {
            copy_source: true,
            shader_read: true,
            ..Default::default()
        },
    )
    .in_memory(MemoryClass::Device);
    let live_buf = host.create_buffer(&buf_desc).expect("live buf");
    let gone_buf = host.create_buffer(&buf_desc).expect("gone buf");
    let host_bda = 0x1_0000_0000u64;
    let gone_bda = 0x1_0001_0000u64;
    let guest_va = 0x0000_0000_8000_1000u64;

    tracking
        .buffer_addrs
        .lock()
        .unwrap()
        .insert(live_buf, host_bda);
    tracking
        .buffer_addrs
        .lock()
        .unwrap()
        .insert(gone_buf, gone_bda);

    // Prepare 256 bytes; at offset 16 write 4 words: 1.5f, NaN, +Inf, -Inf.
    let mut raw = vec![0u8; 256];
    let words: [u32; 4] = [
        1.5_f32.to_bits(),
        f32::NAN.to_bits(),
        f32::INFINITY.to_bits(),
        f32::NEG_INFINITY.to_bits(),
    ];
    for (i, w) in words.iter().enumerate() {
        let base = 16 + i * 4;
        raw[base..base + 4].copy_from_slice(&w.to_le_bytes());
    }
    tracking
        .buffer_fixtures
        .lock()
        .unwrap()
        .insert(live_buf, raw);

    // Exercise `register_buffer_if_enabled` while capturing.
    super::with_capturing_phase_for_test(|| {
        super::register_buffer_if_enabled(&host, live_buf);
        super::register_buffer_if_enabled(&host, gone_buf);
    });
    // Destroy `gone_buf` before finalize to verify live re-verification rejects it.
    host.destroy_buffer(gone_buf);

    let heap = new_test_heap_entry(&host, 8);
    let heap_id = heap.host_heap_id().expect("heap");
    {
        let mut slots = heap.slots.write().unwrap();
        // Valid host-BDA view at offset 16 with size 18 (rounds down to 16 bytes = 4 words).
        slots[0] =
            CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(host_bda + 16, 18)));
        // Guest-VA address (must NOT resolve in host-BDA domain).
        slots[1] = CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(guest_va, 64)));
        // Destroyed buffer view (must fail re-verification).
        slots[2] = CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(gone_bda, 64)));
        // Tiny size (< 4 bytes -> zero_length after rounding down).
        slots[3] = CpuDescriptorSlot::Shader(Descriptor::Buffer(BufferView::raw(host_bda, 3)));
    }
    let mut heaps = HeapLookup::new();
    heaps.insert(heap_id, heap);
    let rs = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs");
    let pso = mock_gfx_pipeline(&host, rs);
    register_gfx_meta(hkey, pso, Some(77), (true, true), false, 0xF);

    let ops = vec![
        empty_begin_pass_op(),
        ReplayOp::BindGraphicsPipeline(pso),
        ReplayOp::SetDescriptorTable {
            parameter: 0,
            ranges: vec![DescriptorRange::new(heap_id, 0, 4)],
        },
        draw_op(),
        ReplayOp::EndRenderPass,
    ];
    let mut cap = ActiveCapture::new(0, GpuExecutionMilestonesSnapshot::default());
    cap.watch_desc_slots = vec![(0, 0), (0, 1), (0, 2), (0, 3)];
    cap.watch_psos = vec![77];
    harvest_into_capture(&mut cap, &host, &ops, &[], &heaps);

    let dir = unique_temp_dir("buf_readback");
    let cfg = FrameInspectConfig {
        out_dir: dir.to_string_lossy().into_owned(),
        trigger_file: None,
        trigger_frame: Some(0),
        trigger_after_3d_frames: None,
        trigger_after_rt_frames: None,
        trigger_after_rt_traversal_frames: None,
        max_bytes: DEFAULT_MAX_BYTES,
        png_targets: 0,
        exit_after_capture: false,
        watch_tex_ids: Vec::new(),
        watch_desc_slots: vec![(0, 0), (0, 1), (0, 2), (0, 3)],
        watch_psos: vec![77],
    };
    let report = finalize_capture(&host, &cfg, cap, 1, None);
    assert_eq!(report.buffer_samples.len(), 4);

    let ok_sample = &report.buffer_samples[0];
    assert_eq!(ok_sample.skip_reason, None);
    assert_eq!(ok_sample.address, host_bda + 16);
    assert_eq!(ok_sample.offset, 16);
    assert_eq!(ok_sample.byte_len, 16);
    assert_eq!(ok_sample.words_u32, words);
    assert_eq!(ok_sample.nan_mask, 0b0010);
    assert_eq!(ok_sample.inf_mask, 0b1100);
    assert_eq!(
        report.descriptor_slot_samples[0].buffer_sample_index,
        Some(0)
    );

    assert_eq!(
        report.buffer_samples[1].skip_reason,
        Some("buffer_unresolved"),
        "guest VA must not resolve in host-BDA domain"
    );
    assert_eq!(
        report.buffer_samples[2].skip_reason,
        Some("buffer_unresolved"),
        "destroyed buffer must fail re-verification"
    );
    assert_eq!(report.buffer_samples[3].skip_reason, Some("zero_length"));
    assert_eq!(report.bytes_used, 16);

    let json = serialize_report_json(&report);
    assert!(json.contains("\"schema_version\": 1"));
    assert!(json.contains("\"words_f32\":[1.5,null,null,null]"));
    assert!(json.contains("\"nan_mask\":2,\"inf_mask\":12"));
    assert!(json.contains("\"buffer_sample_index\":0"));
    assert!(json.contains("\"skip_reason\":\"buffer_unresolved\""));

    // Budget cap: max_bytes = 8 cannot hold a 16-byte buffer read.
    // Re-register PSO + buffer because the prior `finalize_capture` clears registries.
    register_gfx_meta(hkey, pso, Some(77), (true, true), false, 0xF);
    let mut cap_tight = ActiveCapture::new(0, GpuExecutionMilestonesSnapshot::default());
    cap_tight.watch_desc_slots = vec![(0, 0)];
    cap_tight.watch_psos = vec![77];
    super::with_capturing_phase_for_test(|| {
        super::register_buffer_if_enabled(&host, live_buf);
    });
    harvest_into_capture(&mut cap_tight, &host, &ops, &[], &heaps);
    let cfg_tight = FrameInspectConfig {
        max_bytes: 8,
        ..cfg.clone()
    };
    let rep_tight = finalize_capture(&host, &cfg_tight, cap_tight, 1, None);
    assert_eq!(
        rep_tight.buffer_samples[0].skip_reason,
        Some("budget_exceeded")
    );
    assert_eq!(rep_tight.bytes_used, 0);

    // 64-read unique cap: pushing 66 unique views truncates at MAX_BUFFER_SAMPLES.
    let mut cap_many = ActiveCapture::new(0, GpuExecutionMilestonesSnapshot::default());
    for i in 0..66u64 {
        cap_many.record_watched_buffer_view(host_bda + i * 4, 4);
    }
    assert_eq!(
        cap_many.watched_buffer_views.len(),
        super::MAX_BUFFER_SAMPLES
    );
    assert!(cap_many.truncated);

    registries().gfx_psos.write().unwrap().remove(&(hkey, pso));
    registries()
        .buffers
        .write()
        .unwrap()
        .remove(&(hkey, live_buf));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn boundary_multi_patch_deduplicates_small_textures() {
    let _lock = ACTIVE_CAPTURE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let tracking = Arc::new(TrackingMockHost::new());
    let host: Arc<dyn HostGpu> = tracking.clone();
    let tracker = UploadTracker::default();
    let small = make_boundary_tex(
        &host,
        &tracker,
        16,
        ResourceState::RenderTarget,
        Default::default(),
    );

    install_test_capture();
    let mut injector = BoundaryInjector::begin(&host, &[small.opaque], DEFAULT_MAX_BYTES);
    let ops = vec![begin_pass_for(small.view), ReplayOp::EndRenderPass];
    replay_for_test(&host, &ops, &mut injector).expect("replay");
    let group = injector.take().expect("injector").finish();
    assert_eq!(
        tracking.buffers_created.load(Ordering::Relaxed),
        2,
        "16x16 clamps center and outer_top to the same patch, so only 2 copies are emitted"
    );
    let mut cap = take_test_capture();
    harvest_into_capture_impl(
        &mut cap,
        &host,
        &ops,
        &[],
        &[],
        &HeapLookup::new(),
        Some(group),
    );
    let dir = unique_temp_dir("boundary_dedup");
    let cfg = FrameInspectConfig {
        out_dir: dir.to_string_lossy().into_owned(),
        trigger_file: None,
        trigger_frame: Some(0),
        trigger_after_3d_frames: None,
        trigger_after_rt_frames: None,
        trigger_after_rt_traversal_frames: None,
        max_bytes: DEFAULT_MAX_BYTES,
        png_targets: 0,
        exit_after_capture: false,
        watch_tex_ids: vec![small.opaque],
        watch_desc_slots: Vec::new(),
        watch_psos: Vec::new(),
    };
    let report = finalize_capture(&host, &cfg, cap, 1, None);
    assert_eq!(report.pass_boundary_samples.len(), 2);
    assert!(
        report
            .pass_boundary_samples
            .iter()
            .all(|s| s.patch == "center")
    );
    forget_boundary_tex(&host, &small);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn indirect_args_plan_and_decode_bounds_stride_and_count_clamping() {
    use super::{
        IndirectDrawKind, IndirectTuplePlan, MAX_INDIRECT_TUPLES_PER_CAPTURE,
        decode_indirect_tuples, plan_indirect_tuples,
    };

    // Stride smaller than record size fails closed per kind.
    assert_eq!(
        plan_indirect_tuples(IndirectDrawKind::Draw, 12, 1, None, 64, 64),
        Err("stride_smaller_than_record")
    );
    assert_eq!(
        plan_indirect_tuples(IndirectDrawKind::DrawIndexed, 16, 1, None, 64, 64),
        Err("stride_smaller_than_record")
    );
    assert_eq!(
        plan_indirect_tuples(IndirectDrawKind::DispatchMesh, 8, 1, None, 64, 64),
        Err("stride_smaller_than_record")
    );
    // Unaligned stride fails closed.
    assert_eq!(
        plan_indirect_tuples(IndirectDrawKind::Draw, 18, 1, None, 64, 64),
        Err("unaligned_stride")
    );
    // Buffer smaller than one record fails closed.
    assert_eq!(
        plan_indirect_tuples(IndirectDrawKind::DrawIndexed, 20, 2, None, 16, 64),
        Err("buffer_too_small")
    );
    // Buffer bounds clamping: 48 bytes at stride 24 fits 2 Draw (16 B) records: [0..16), [24..40).
    assert_eq!(
        plan_indirect_tuples(IndirectDrawKind::Draw, 24, 5, None, 48, 64),
        Ok(IndirectTuplePlan {
            tuple_count: 2,
            read_bytes: 40,
            truncated: true,
            truncation_reason: Some("buffer_bounds_clamped"),
        })
    );
    // Count-buffer clamping: count_override = 2 clamps max_command_count = 8 with no truncation.
    assert_eq!(
        plan_indirect_tuples(IndirectDrawKind::DrawIndexed, 20, 8, Some(2), 256, 64),
        Ok(IndirectTuplePlan {
            tuple_count: 2,
            read_bytes: 40,
            truncated: false,
            truncation_reason: None,
        })
    );
    // Count-buffer zero produces 0 tuples and 0 read bytes cleanly.
    assert_eq!(
        plan_indirect_tuples(IndirectDrawKind::DispatchMesh, 12, 8, Some(0), 256, 64),
        Ok(IndirectTuplePlan {
            tuple_count: 0,
            read_bytes: 0,
            truncated: false,
            truncation_reason: None,
        })
    );
    // Tuple cap truncation when buffer fits more than MAX_INDIRECT_TUPLES_PER_CAPTURE.
    assert_eq!(
        plan_indirect_tuples(
            IndirectDrawKind::DispatchMesh,
            12,
            100,
            None,
            4096,
            MAX_INDIRECT_TUPLES_PER_CAPTURE
        ),
        Ok(IndirectTuplePlan {
            tuple_count: MAX_INDIRECT_TUPLES_PER_CAPTURE,
            read_bytes: u64::from(MAX_INDIRECT_TUPLES_PER_CAPTURE) * 12,
            truncated: true,
            truncation_reason: Some("tuple_cap_exceeded"),
        })
    );

    // Decode Draw (4 u32s), DrawIndexed (5 u32s with negative i32 base vertex), and DispatchMesh
    // (3 u32s) across padded stride.
    let mut raw_draw = vec![0u8; 40];
    for (i, w) in [3u32, 1, 0, 0].iter().enumerate() {
        raw_draw[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    for (i, w) in [6u32, 2, 3, 1].iter().enumerate() {
        raw_draw[24 + i * 4..24 + i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    assert_eq!(
        decode_indirect_tuples(IndirectDrawKind::Draw, 24, 2, &raw_draw),
        vec![vec![3, 1, 0, 0], vec![6, 2, 3, 1]]
    );

    let mut raw_idx = vec![0u8; 20];
    let neg_base = (-5i32) as u32;
    for (i, w) in [36u32, 1, 0, neg_base, 2].iter().enumerate() {
        raw_idx[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    assert_eq!(
        decode_indirect_tuples(IndirectDrawKind::DrawIndexed, 20, 1, &raw_idx),
        vec![vec![36, 1, 0, neg_base, 2]]
    );

    let mut raw_mesh = vec![0u8; 12];
    for (i, w) in [8u32, 2, 1].iter().enumerate() {
        raw_mesh[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    assert_eq!(
        decode_indirect_tuples(IndirectDrawKind::DispatchMesh, 12, 1, &raw_mesh),
        vec![vec![8, 2, 1]]
    );
}

#[test]
fn indirect_args_gpu_readback_count_clamp_budget_cap_and_json_serialization() {
    use super::{
        IndirectCaptureSource, IndirectDrawKind, LocalIndirectCapture, MAX_INDIRECT_ARG_CAPTURES,
        harvest_into_capture_with_indirect, host_key,
    };
    use crate::resource::{ResourceHandle, ResourceInner, UploadTracker, new_resource};
    use crate::types::{
        D3D12_HEAP_FLAG_NONE, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_DESC,
    };
    use gantry_host_api::BufferId;
    use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass};

    let tracking = Arc::new(TrackingMockHost::new());
    let host: Arc<dyn HostGpu> = tracking.clone();
    let hkey = host_key(&host);
    let tracker = UploadTracker::default();

    let make_res =
        |size: u64, usage: BufferUsage, bytes: Vec<u8>| -> (Arc<ResourceInner>, BufferId, u64) {
            let buf_id = host
                .create_buffer(&BufferDesc::new(size, usage).in_memory(MemoryClass::Device))
                .expect("create buffer");
            let bda = host.buffer_address(buf_id).expect("bda");
            tracking
                .buffer_fixtures
                .lock()
                .unwrap()
                .insert(buf_id, bytes);
            let com_res = new_resource(
                Arc::clone(&host),
                ResourceHandle::Buffer(buf_id),
                D3D12_RESOURCE_DESC::buffer(size, 0),
                D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
                D3D12_HEAP_FLAG_NONE,
                MemoryClass::Device,
                bda,
                &tracker,
            );
            (Arc::clone(&com_res.state.inner), buf_id, bda)
        };

    let copy_usage = BufferUsage {
        indirect: true,
        copy_source: true,
        ..Default::default()
    };

    // DrawIndexed arg buffer with 3 tuples (stride 24, offset 8), clamped to 2 by count buffer.
    let mut arg_bytes = vec![0u8; 128];
    let t0 = [36u32, 1, 0, (-2i32) as u32, 0];
    let t1 = [12u32, 4, 36, 10, 1];
    let t2 = [99u32, 9, 0, 0, 0];
    for (ti, tuple) in [t0, t1, t2].iter().enumerate() {
        let base = 8 + ti * 24;
        for (wi, &w) in tuple.iter().enumerate() {
            arg_bytes[base + wi * 4..base + wi * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
    }
    let (arg_res, arg_buf, arg_bda) = make_res(128, copy_usage, arg_bytes);

    let mut cnt_bytes = vec![0u8; 16];
    cnt_bytes[4..8].copy_from_slice(&2u32.to_le_bytes());
    let (cnt_res, cnt_buf, cnt_bda) = make_res(16, copy_usage, cnt_bytes);

    // Non-copy-source buffer must report explicit skip_reason = "not_copy_source".
    let (nocopy_res, nocopy_buf, nocopy_bda) = make_res(
        64,
        BufferUsage {
            indirect: true,
            ..Default::default()
        },
        vec![0u8; 64],
    );

    let rs = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs");
    let watched_pso = mock_gfx_pipeline(&host, rs);
    let unwatched_pso = mock_gfx_pipeline(&host, rs);
    register_gfx_meta(hkey, watched_pso, Some(91), (true, true), false, 0xF);
    register_gfx_meta(hkey, unwatched_pso, Some(92), (true, true), false, 0xF);

    let ops = vec![
        empty_begin_pass_op(),
        ReplayOp::BindGraphicsPipeline(watched_pso),
        ReplayOp::DrawIndexedIndirect(
            gantry_host_api::command::IndirectArgs::indexed_draws(arg_bda + 8, 3)
                .with_stride(24)
                .counted_by(cnt_bda + 4),
        ),
        ReplayOp::EndRenderPass,
        empty_begin_pass_op(),
        ReplayOp::BindGraphicsPipeline(unwatched_pso),
        ReplayOp::DrawIndirect(gantry_host_api::command::IndirectArgs::draws(arg_bda, 1)),
        ReplayOp::EndRenderPass,
    ];
    let local_indirects = vec![
        // Watched GPU readback with count_address clamping.
        LocalIndirectCapture {
            kind: IndirectDrawKind::DrawIndexed,
            pso_ordinal: Some(91),
            local_pass_index: Some(0),
            replay_op_index: None,
            max_command_count: 3,
            stride: 24,
            source: IndirectCaptureSource::GpuBuffer {
                arg_resource: Arc::clone(&arg_res),
                arg_buf_id: arg_buf,
                arg_host_offset: 8,
                arg_address: arg_bda + 8,
                count_resource: Some(Arc::clone(&cnt_res)),
                count_buf_id: Some(cnt_buf),
                count_host_offset: Some(4),
                count_address: Some(cnt_bda + 4),
            },
        },
        // Watched GPU capture with stride < record_bytes (16 < 20) -> skip_reason.
        LocalIndirectCapture {
            kind: IndirectDrawKind::DrawIndexed,
            pso_ordinal: Some(91),
            local_pass_index: Some(0),
            replay_op_index: None,
            max_command_count: 1,
            stride: 16,
            source: IndirectCaptureSource::GpuBuffer {
                arg_resource: Arc::clone(&arg_res),
                arg_buf_id: arg_buf,
                arg_host_offset: 0,
                arg_address: arg_bda,
                count_resource: None,
                count_buf_id: None,
                count_host_offset: None,
                count_address: None,
            },
        },
        // Watched GPU capture whose buffer lacks copy_source -> skip_reason.
        LocalIndirectCapture {
            kind: IndirectDrawKind::Draw,
            pso_ordinal: Some(91),
            local_pass_index: Some(0),
            replay_op_index: None,
            max_command_count: 1,
            stride: 16,
            source: IndirectCaptureSource::GpuBuffer {
                arg_resource: Arc::clone(&nocopy_res),
                arg_buf_id: nocopy_buf,
                arg_host_offset: 0,
                arg_address: nocopy_bda,
                count_resource: None,
                count_buf_id: None,
                count_host_offset: None,
                count_address: None,
            },
        },
        // Watched CPU-expanded multi-arg capture (DispatchMesh).
        LocalIndirectCapture {
            kind: IndirectDrawKind::DispatchMesh,
            pso_ordinal: Some(91),
            local_pass_index: Some(0),
            replay_op_index: None,
            max_command_count: 2,
            stride: 28,
            source: IndirectCaptureSource::CpuSnapshot {
                arg_address: arg_bda,
                arg_host_offset: 0,
                tuples: vec![vec![4, 1, 1], vec![8, 2, 1]],
                truncated: false,
                truncation_reason: None,
            },
        },
        // Unwatched pass/PSO must be completely ignored.
        LocalIndirectCapture {
            kind: IndirectDrawKind::Draw,
            pso_ordinal: Some(92),
            local_pass_index: Some(1),
            replay_op_index: None,
            max_command_count: 1,
            stride: 16,
            source: IndirectCaptureSource::GpuBuffer {
                arg_resource: Arc::clone(&arg_res),
                arg_buf_id: arg_buf,
                arg_host_offset: 0,
                arg_address: arg_bda,
                count_resource: None,
                count_buf_id: None,
                count_host_offset: None,
                count_address: None,
            },
        },
    ];

    let mut cap = ActiveCapture::new(0, GpuExecutionMilestonesSnapshot::default());
    cap.watch_psos = vec![91];
    harvest_into_capture_with_indirect(
        &mut cap,
        &host,
        &ops,
        &[],
        &local_indirects,
        &HeapLookup::new(),
    );

    let dir = unique_temp_dir("indirect_args_capture");
    let cfg = FrameInspectConfig {
        out_dir: dir.to_string_lossy().into_owned(),
        trigger_file: None,
        trigger_frame: Some(0),
        trigger_after_3d_frames: None,
        trigger_after_rt_frames: None,
        trigger_after_rt_traversal_frames: None,
        max_bytes: DEFAULT_MAX_BYTES,
        png_targets: 0,
        exit_after_capture: false,
        watch_tex_ids: Vec::new(),
        watch_desc_slots: Vec::new(),
        watch_psos: vec![91],
    };
    let report = finalize_capture(&host, &cfg, cap, 1, None);
    assert_eq!(report.passes.len(), 2);
    assert_eq!(report.passes[0].indirect_args.len(), 4);
    assert!(
        report.passes[1].indirect_args.is_empty(),
        "unwatched PSO must not attach indirect_args"
    );

    let r0 = &report.passes[0].indirect_args[0];
    assert_eq!(r0.kind, "draw_indexed");
    assert_eq!(r0.source, "gpu_readback");
    assert_eq!(r0.count_word, Some(2));
    assert_eq!(r0.tuples, vec![t0.to_vec(), t1.to_vec()]);
    assert!(!r0.truncated);
    assert_eq!(r0.skip_reason, None);
    // 4 bytes count word + (1 * 24 + 20) = 48 bytes charged.
    assert_eq!(report.bytes_used, 48);

    assert_eq!(
        report.passes[0].indirect_args[1].skip_reason,
        Some("stride_smaller_than_record")
    );
    assert_eq!(
        report.passes[0].indirect_args[2].skip_reason,
        Some("not_copy_source")
    );
    let r3 = &report.passes[0].indirect_args[3];
    assert_eq!(r3.kind, "dispatch_mesh");
    assert_eq!(r3.source, "cpu_expanded");
    assert_eq!(r3.tuples, vec![vec![4, 1, 1], vec![8, 2, 1]]);

    let json = serialize_report_json(&report);
    assert!(json.contains("\"schema_version\": 1"));
    assert!(json.contains("\"indirect_args\":["));
    assert!(json.contains("\"kind\":\"draw_indexed\""));
    assert!(json.contains("\"count_word\":2"));
    assert!(json.contains("\"tuples\":[[36,1,0,4294967294,0],[12,4,36,10,1]]"));
    assert!(json.contains("\"skip_reason\":\"stride_smaller_than_record\""));
    assert!(json.contains("\"skip_reason\":\"not_copy_source\""));
    assert!(json.contains("\"source\":\"cpu_expanded\""));

    // Budget enforcement: max_bytes = 8 allows count word (4 B) but skips 44 B arg buffer read.
    register_gfx_meta(hkey, watched_pso, Some(91), (true, true), false, 0xF);
    let mut cap_tight = ActiveCapture::new(0, GpuExecutionMilestonesSnapshot::default());
    cap_tight.watch_psos = vec![91];
    harvest_into_capture_with_indirect(
        &mut cap_tight,
        &host,
        &ops[..4],
        &[],
        &local_indirects[..1],
        &HeapLookup::new(),
    );
    let rep_tight = finalize_capture(
        &host,
        &FrameInspectConfig {
            max_bytes: 8,
            ..cfg.clone()
        },
        cap_tight,
        1,
        None,
    );
    assert_eq!(
        rep_tight.passes[0].indirect_args[0].skip_reason,
        Some("budget_exceeded")
    );
    assert!(rep_tight.truncated);
    assert_eq!(rep_tight.bytes_used, 4);

    // 64-capture frame cap: submitting 66 captures retains exactly 64 and sets truncated = true.
    register_gfx_meta(hkey, watched_pso, Some(91), (true, true), false, 0xF);
    let many_indirects: Vec<LocalIndirectCapture> = (0..66)
        .map(|_| LocalIndirectCapture {
            kind: IndirectDrawKind::Draw,
            pso_ordinal: Some(91),
            local_pass_index: Some(0),
            replay_op_index: None,
            max_command_count: 1,
            stride: 16,
            source: IndirectCaptureSource::CpuSnapshot {
                arg_address: arg_bda,
                arg_host_offset: 0,
                tuples: vec![vec![3, 1, 0, 0]],
                truncated: false,
                truncation_reason: None,
            },
        })
        .collect();
    let mut cap_many = ActiveCapture::new(0, GpuExecutionMilestonesSnapshot::default());
    cap_many.watch_psos = vec![91];
    harvest_into_capture_with_indirect(
        &mut cap_many,
        &host,
        &ops[..4],
        &[],
        &many_indirects,
        &HeapLookup::new(),
    );
    assert_eq!(
        cap_many.passes[0].indirect_args.len(),
        MAX_INDIRECT_ARG_CAPTURES
    );
    assert!(cap_many.truncated);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn compute_pso_hash_emitted_on_dispatch_and_indirect_and_omitted_when_absent_or_graphics() {
    use super::registry::record_compute_pso_digest_if_enabled;
    use super::{host_key, with_capturing_phase_for_test};
    use crate::rt_control::format_pso_hash_prefix;

    let _lock = ACTIVE_CAPTURE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
    let hkey = host_key(&host);
    registries().clear_host(hkey);

    let rs = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs");
    let cs_spv = [0x0723_0203u32, 0x0001_0300, 0, 1, 0];
    let make_cs = || {
        host.create_compute_pipeline(&gantry_host_api::pipeline::ComputePipelineDesc::new(
            rs,
            gantry_host_api::pipeline::ShaderDesc::new(
                gantry_host_api::pipeline::ShaderStage::Compute,
                gantry_host_api::pipeline::ShaderCode::Spirv(&cs_spv),
                "main",
            ),
        ))
        .expect("cs")
    };
    let cs_with_digest = make_cs();
    let cs_without_digest = make_cs();
    let gfx_pso = mock_gfx_pipeline(&host, rs);

    let digest: [u8; 32] = [
        0xde, 0xad, 0xbe, 0xef, 0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0x10, 0x32, 0x54,
        0x76, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ];
    let expected_hash = format_pso_hash_prefix(digest);

    // Must not record while inspector is Off.
    record_compute_pso_digest_if_enabled(&host, cs_with_digest, Some(digest));
    assert!(
        !registries()
            .compute_pso_digests
            .read()
            .unwrap()
            .contains_key(&(hkey, cs_with_digest))
    );

    with_capturing_phase_for_test(|| {
        record_compute_pso_digest_if_enabled(&host, cs_with_digest, Some(digest));
        record_compute_pso_digest_if_enabled(&host, cs_without_digest, None);
    });
    registries().compute_psos.write().unwrap().insert(
        (hkey, cs_with_digest),
        PsoInspectMeta {
            ordinal: Some(201),
            stage: "compute",
            depth_test: None,
            depth_write: None,
            blend0_enabled: None,
            write_mask0: None,
        },
    );
    register_gfx_meta(hkey, gfx_pso, Some(202), (true, true), false, 0xF);

    let ops = vec![
        ReplayOp::BindComputePipeline(cs_with_digest),
        dispatch_op(),
        ReplayOp::DispatchIndirect(0x1000),
        ReplayOp::BindComputePipeline(cs_without_digest),
        dispatch_op(),
        empty_begin_pass_op(),
        ReplayOp::BindGraphicsPipeline(gfx_pso),
        ReplayOp::EndRenderPass,
    ];
    let mut cap = ActiveCapture::new(0, GpuExecutionMilestonesSnapshot::default());
    harvest_into_capture(&mut cap, &host, &ops, &[], &HeapLookup::new());

    assert_eq!(cap.passes.len(), 4);
    assert_eq!(
        cap.passes[0].pso_hash.as_deref(),
        Some(expected_hash.as_str())
    );
    assert_eq!(
        cap.passes[1].pso_hash.as_deref(),
        Some(expected_hash.as_str())
    );
    assert_eq!(cap.passes[2].pso_hash, None);
    assert_eq!(cap.passes[3].pso_hash, None);

    let report = FrameInspectReport {
        start_frame: 0,
        end_frame: 1,
        truncated: false,
        bytes_used: 0,
        max_bytes: DEFAULT_MAX_BYTES,
        png_targets_limit: 0,
        png_exports_written: 0,
        skip_deltas: SkipCounterDeltas::default(),
        skip_events: Vec::new(),
        passes: cap.passes,
        graph: Vec::new(),
        targets: Vec::new(),
        pass_boundary_samples: Vec::new(),
        descriptor_slot_samples: Vec::new(),
        buffer_samples: Vec::new(),
        rt_timestamps: None,
        bvh_telemetry: None,
        bvh_rays: None,
        bvh_validation: None,
    };
    let json = serialize_report_json(&report);
    assert!(json.contains("\"schema_version\": 1"));
    assert_eq!(
        json.matches(&format!("\"pso_hash\":\"{expected_hash}\""))
            .count(),
        2
    );
    assert!(!json.contains("0000000000000000"));
    registries().clear_host(hkey);
}

#[test]
fn indirect_dispatch_plan_decode_harvest_and_cap_enforcement() {
    use super::indirect::{
        IndirectCaptureSource, IndirectDrawKind, LocalIndirectCapture, decode_indirect_tuples,
        plan_indirect_tuples,
    };
    use super::{MAX_INDIRECT_ARG_CAPTURES, harvest_into_capture_with_indirect, host_key};
    use crate::types::D3D12_HEAP_TYPE_DEFAULT;

    let _lock = ACTIVE_CAPTURE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    assert_eq!(IndirectDrawKind::Dispatch.as_str(), "dispatch");
    assert_eq!(IndirectDrawKind::Dispatch.word_count(), 3);
    assert_eq!(IndirectDrawKind::Dispatch.record_bytes(), 12);

    assert_eq!(
        plan_indirect_tuples(IndirectDrawKind::Dispatch, 8, 1, None, 64, 16),
        Err("stride_smaller_than_record")
    );
    assert_eq!(
        plan_indirect_tuples(IndirectDrawKind::Dispatch, 14, 1, None, 64, 16),
        Err("unaligned_stride")
    );
    let plan = plan_indirect_tuples(IndirectDrawKind::Dispatch, 16, 4, None, 32, 16).expect("plan");
    assert_eq!(plan.tuple_count, 2);
    assert_eq!(plan.read_bytes, 28);
    assert!(plan.truncated);
    assert_eq!(plan.truncation_reason, Some("buffer_bounds_clamped"));

    let mut raw = vec![0u8; 32];
    for (i, w) in [4u32, 2, 1, 0xdead_beef, 0, 1, 1, 0].iter().enumerate() {
        raw[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }
    assert_eq!(
        decode_indirect_tuples(IndirectDrawKind::Dispatch, 16, 2, &raw),
        vec![vec![4, 2, 1], vec![0, 1, 1]]
    );

    let tracking = Arc::new(TrackingMockHost::new());
    let host: Arc<dyn HostGpu> = tracking.clone();
    let hkey = host_key(&host);
    registries().clear_host(hkey);
    let arg_buf = host
        .create_buffer(
            &gantry_host_api::resource::BufferDesc::new(
                64,
                gantry_host_api::resource::BufferUsage {
                    indirect: true,
                    copy_source: true,
                    ..Default::default()
                },
            )
            .in_memory(MemoryClass::Device),
        )
        .expect("arg buf");
    let arg_bda = host.buffer_address(arg_buf).expect("arg bda");
    tracking
        .buffer_fixtures
        .lock()
        .unwrap()
        .insert(arg_buf, raw.clone());
    let tracker = UploadTracker::default();
    let arg_com = new_resource(
        Arc::clone(&host),
        ResourceHandle::Buffer(arg_buf),
        D3D12_RESOURCE_DESC::buffer(64, 0),
        D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT),
        D3D12_HEAP_FLAG_NONE,
        MemoryClass::Device,
        arg_bda,
        &tracker,
    );
    let arg_res = Arc::clone(&arg_com.state.inner);
    let rs = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs");
    let cs_spv = [0x0723_0203u32, 0x0001_0300, 0, 1, 0];
    let cs_pso = host
        .create_compute_pipeline(&gantry_host_api::pipeline::ComputePipelineDesc::new(
            rs,
            gantry_host_api::pipeline::ShaderDesc::new(
                gantry_host_api::pipeline::ShaderStage::Compute,
                gantry_host_api::pipeline::ShaderCode::Spirv(&cs_spv),
                "main",
            ),
        ))
        .expect("cs");
    registries().compute_psos.write().unwrap().insert(
        (hkey, cs_pso),
        PsoInspectMeta {
            ordinal: Some(301),
            stage: "compute",
            depth_test: None,
            depth_write: None,
            blend0_enabled: None,
            write_mask0: None,
        },
    );

    // Consecutive `Dispatch` ops (indices 1 & 2) merge into pass 0; `DispatchIndirect` (index 3)
    // becomes pass 1.
    let ops = vec![
        ReplayOp::BindComputePipeline(cs_pso),
        dispatch_op(),
        dispatch_op(),
        ReplayOp::DispatchIndirect(arg_bda),
    ];
    let local_indirects = vec![
        LocalIndirectCapture {
            kind: IndirectDrawKind::Dispatch,
            pso_ordinal: Some(301),
            local_pass_index: None,
            replay_op_index: Some(2),
            max_command_count: 2,
            stride: 16,
            source: IndirectCaptureSource::CpuSnapshot {
                arg_address: arg_bda,
                arg_host_offset: 0,
                tuples: vec![vec![0, 1, 1], vec![4, 1, 1]],
                truncated: false,
                truncation_reason: None,
            },
        },
        LocalIndirectCapture {
            kind: IndirectDrawKind::Dispatch,
            pso_ordinal: Some(301),
            local_pass_index: None,
            replay_op_index: Some(3),
            max_command_count: 2,
            stride: 16,
            source: IndirectCaptureSource::GpuBuffer {
                arg_resource: Arc::clone(&arg_res),
                arg_buf_id: arg_buf,
                arg_host_offset: 0,
                arg_address: arg_bda,
                count_resource: None,
                count_buf_id: None,
                count_host_offset: None,
                count_address: None,
            },
        },
    ];
    let mut cap = ActiveCapture::new(0, GpuExecutionMilestonesSnapshot::default());
    cap.watch_psos = vec![301];
    harvest_into_capture_with_indirect(
        &mut cap,
        &host,
        &ops,
        &[],
        &local_indirects,
        &HeapLookup::new(),
    );
    let dir = unique_temp_dir("indirect_dispatch_capture");
    let cfg = FrameInspectConfig {
        out_dir: dir.to_string_lossy().into_owned(),
        trigger_file: None,
        trigger_frame: Some(0),
        trigger_after_3d_frames: None,
        trigger_after_rt_frames: None,
        trigger_after_rt_traversal_frames: None,
        max_bytes: DEFAULT_MAX_BYTES,
        png_targets: 0,
        exit_after_capture: false,
        watch_tex_ids: Vec::new(),
        watch_desc_slots: Vec::new(),
        watch_psos: vec![301],
    };
    let report = finalize_capture(&host, &cfg, cap, 1, None);
    assert_eq!(report.passes.len(), 2);
    assert_eq!(report.passes[0].dispatch_count, 2);
    assert_eq!(report.passes[0].indirect_args.len(), 1);
    assert_eq!(report.passes[0].indirect_args[0].kind, "dispatch");
    assert_eq!(
        report.passes[0].indirect_args[0].tuples,
        vec![vec![0, 1, 1], vec![4, 1, 1]]
    );
    assert_eq!(report.passes[1].indirect_args.len(), 1);
    assert_eq!(report.passes[1].indirect_args[0].kind, "dispatch");
    assert_eq!(report.passes[1].indirect_args[0].source, "gpu_readback");
    assert_eq!(
        report.passes[1].indirect_args[0].tuples,
        vec![vec![4, 2, 1], vec![0, 1, 1]]
    );

    // Frame cap enforcement for compute captures.
    let many: Vec<LocalIndirectCapture> = (0..66)
        .map(|_| LocalIndirectCapture {
            kind: IndirectDrawKind::Dispatch,
            pso_ordinal: Some(301),
            local_pass_index: None,
            replay_op_index: Some(3),
            max_command_count: 1,
            stride: 12,
            source: IndirectCaptureSource::CpuSnapshot {
                arg_address: arg_bda,
                arg_host_offset: 0,
                tuples: vec![vec![1, 1, 1]],
                truncated: false,
                truncation_reason: None,
            },
        })
        .collect();
    let mut cap_many = ActiveCapture::new(0, GpuExecutionMilestonesSnapshot::default());
    cap_many.watch_psos = vec![301];
    harvest_into_capture_with_indirect(&mut cap_many, &host, &ops, &[], &many, &HeapLookup::new());
    assert_eq!(
        cap_many.passes[1].indirect_args.len(),
        MAX_INDIRECT_ARG_CAPTURES
    );
    assert!(cap_many.truncated);

    let _ = std::fs::remove_dir_all(&dir);
    registries().clear_host(hkey);
}

#[test]
fn compute_boundary_injection_restores_unordered_access_and_binds_pass_ordinals() {
    use super::{host_key, register_shader_view_if_enabled, with_capturing_phase_for_test};
    use crate::heap::{CpuDescriptorSlot, new_test_heap_entry};
    use gantry_host_api::command::IndirectArgs;
    use gantry_host_api::descriptor::{Descriptor, DescriptorRange};

    let _lock = ACTIVE_CAPTURE_TEST_LOCK
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let tracking = Arc::new(TrackingMockHost::new());
    let host: Arc<dyn HostGpu> = tracking.clone();
    let hkey = host_key(&host);
    registries().clear_host(hkey);
    let tracker = UploadTracker::default();

    let uav_opts = BoundaryTexOpts {
        unordered_access: true,
        ..Default::default()
    };
    let uav_tex = make_boundary_tex(&host, &tracker, 32, ResourceState::Common, uav_opts);
    tracking
        .fixtures
        .lock()
        .unwrap()
        .insert(uav_tex.tex, solid_rgba8(32, [10, 20, 30, 255]));
    with_capturing_phase_for_test(|| {
        register_shader_view_if_enabled(
            &host,
            uav_tex.view,
            uav_tex.tex,
            32,
            32,
            Format::R8G8B8A8Unorm,
            0,
            0,
            true,
        );
    });

    let other_tex = make_boundary_tex(
        &host,
        &tracker,
        16,
        ResourceState::Common,
        BoundaryTexOpts {
            unordered_access: true,
            ..Default::default()
        },
    );

    let heap = new_test_heap_entry(&host, 1);
    heap.slots.write().unwrap()[0] =
        CpuDescriptorSlot::Shader(Descriptor::StorageTexture(uav_tex.view));
    let heap_id = heap.host_heap_id().expect("heap id");
    host.write_descriptors(heap_id, 0, &[Descriptor::StorageTexture(uav_tex.view)])
        .expect("write uav descriptor");
    let mut heaps = HeapLookup::new();
    heaps.insert(heap_id, Arc::clone(&heap));

    // Distinct unwatched graphics table heap to prove unwatched render passes do not clobber
    // `compute_tables`.
    let gfx_heap = new_test_heap_entry(&host, 1);
    let gfx_heap_id = gfx_heap.host_heap_id().expect("gfx heap id");
    host.write_descriptors(
        gfx_heap_id,
        0,
        &[Descriptor::StorageTexture(other_tex.view)],
    )
    .expect("write gfx descriptor");
    heaps.insert(gfx_heap_id, Arc::clone(&gfx_heap));

    let rs = host
        .create_root_signature(&gantry_host_api::pipeline::RootSignatureDesc::new(&[]))
        .expect("rs");
    let cs_spv = [0x0723_0203u32, 0x0001_0300, 0, 1, 0];
    let cs_pso = host
        .create_compute_pipeline(&gantry_host_api::pipeline::ComputePipelineDesc::new(
            rs,
            gantry_host_api::pipeline::ShaderDesc::new(
                gantry_host_api::pipeline::ShaderStage::Compute,
                gantry_host_api::pipeline::ShaderCode::Spirv(&cs_spv),
                "main",
            ),
        ))
        .expect("cs");

    let indirect_buf = host
        .create_buffer(
            &gantry_host_api::resource::BufferDesc::new(
                64,
                gantry_host_api::resource::BufferUsage {
                    indirect: true,
                    ..Default::default()
                },
            )
            .in_memory(MemoryClass::Device),
        )
        .expect("indirect buf");
    let indirect_bda = host.buffer_address(indirect_buf).expect("indirect bda");

    let ops = vec![
        // 0: barrier Common -> UnorderedAccess
        tex_barrier(
            uav_tex.tex,
            ResourceState::Common,
            ResourceState::UnorderedAccess,
        ),
        // 1: compute descriptor table binding watched UAV on param 0
        ReplayOp::SetDescriptorTable {
            parameter: 0,
            ranges: vec![DescriptorRange::new(heap_id, 0, 1)],
        },
        // 2: unwatched render pass whose table on param 0 must NOT overwrite compute_tables
        begin_pass_for(other_tex.view),
        ReplayOp::SetDescriptorTable {
            parameter: 0,
            ranges: vec![DescriptorRange::new(gfx_heap_id, 0, 1)],
        },
        ReplayOp::EndRenderPass,
        // 5: BindComputePipeline must preserve compute_tables
        ReplayOp::BindComputePipeline(cs_pso),
        // 6: Dispatch (compute pass 1)
        dispatch_op(),
        // 7: DispatchIndirectEx (compute pass 2)
        ReplayOp::DispatchIndirectEx(IndirectArgs::dispatches(indirect_bda, 2, 16)),
        // 8: final transition
        tex_barrier(
            uav_tex.tex,
            ResourceState::UnorderedAccess,
            ResourceState::ShaderResource,
        ),
    ];

    install_test_capture();
    let mut injector = BoundaryInjector::begin_with_heaps(
        &host,
        &[uav_tex.opaque],
        DEFAULT_MAX_BYTES,
        heaps.clone(),
    );
    assert!(injector.is_some());
    // Replay as two segments (Graphics for ops[..5], Compute for ops[5..]), mirroring
    // `materialize_replay_segments_impl` sharing one `BoundaryInjector` across segments.
    replay_for_test(&host, &ops[..5], &mut injector).expect("replay graphics segment");
    let compute_cmd = host
        .create_command_list(CommandListKind::Compute)
        .expect("compute cmdlist");
    let compute_res =
        crate::cmdlist::replay_ops_with_boundary(&*host, compute_cmd, &ops[5..], &mut injector);
    host.destroy_command_list(compute_cmd);
    compute_res.expect("replay compute segment");
    let group = injector.take().expect("injector").finish();

    let copy_cycle = |state: &str| {
        [
            format!("barriers:{state}->CopySource"),
            "copy_t2b".to_string(),
            format!("barriers:CopySource->{state}"),
        ]
    };
    let mut expected: Vec<String> = vec![
        "barriers:Common->UnorderedAccess".to_string(),
        "begin_pass".to_string(),
        "end_pass".to_string(),
    ];
    // 32x32 produces two patches (`center` and `outer_top`), both before and after each dispatch.
    expected.extend(copy_cycle("UnorderedAccess"));
    expected.extend(copy_cycle("UnorderedAccess"));
    expected.push("dispatch".to_string());
    expected.extend(copy_cycle("UnorderedAccess"));
    expected.extend(copy_cycle("UnorderedAccess"));
    expected.extend(copy_cycle("UnorderedAccess"));
    expected.extend(copy_cycle("UnorderedAccess"));
    expected.push("dispatch_indirect_ex".to_string());
    expected.extend(copy_cycle("UnorderedAccess"));
    expected.extend(copy_cycle("UnorderedAccess"));
    expected.push("barriers:UnorderedAccess->ShaderResource".to_string());
    assert_eq!(events_of(&tracking), expected);

    let mut cap = take_test_capture();
    harvest_into_capture_impl(&mut cap, &host, &ops, &[], &[], &heaps, Some(group));
    // Pass 0: unwatched graphics pass; Pass 1: Dispatch; Pass 2: DispatchIndirectEx.
    assert_eq!(cap.passes.len(), 3);
    assert_eq!(cap.passes[1].kind, "compute");
    assert_eq!(cap.passes[2].kind, "compute");

    let dir = unique_temp_dir("compute_boundary_e2e");
    let cfg = FrameInspectConfig {
        out_dir: dir.to_string_lossy().into_owned(),
        trigger_file: None,
        trigger_frame: Some(0),
        trigger_after_3d_frames: None,
        trigger_after_rt_frames: None,
        trigger_after_rt_traversal_frames: None,
        max_bytes: DEFAULT_MAX_BYTES,
        png_targets: 0,
        exit_after_capture: false,
        watch_tex_ids: vec![uav_tex.opaque],
        watch_desc_slots: Vec::new(),
        watch_psos: Vec::new(),
    };
    let report = finalize_capture(&host, &cfg, cap, 1, None);
    // 2 dispatches * 2 phases * 2 patches = 8 samples.
    assert_eq!(report.pass_boundary_samples.len(), 8);
    assert!(
        report.pass_boundary_samples[..4]
            .iter()
            .all(|s| s.pass_ordinal == Some(1))
    );
    assert!(
        report.pass_boundary_samples[4..]
            .iter()
            .all(|s| s.pass_ordinal == Some(2))
    );
    assert!(
        report
            .pass_boundary_samples
            .iter()
            .all(|s| s.skip_reason.is_none())
    );
    let _ = std::fs::remove_dir_all(&dir);
    registries().clear_host(hkey);
}

#[test]
fn frame_inspect_bvh_telemetry_json_serialization() {
    let make_report = |rt_timestamps, bvh_telemetry| FrameInspectReport {
        start_frame: 0,
        end_frame: 0,
        truncated: false,
        bytes_used: 0,
        max_bytes: DEFAULT_MAX_BYTES,
        png_targets_limit: 0,
        png_exports_written: 0,
        skip_deltas: SkipCounterDeltas::default(),
        skip_events: Vec::new(),
        passes: Vec::new(),
        graph: Vec::new(),
        targets: Vec::new(),
        pass_boundary_samples: Vec::new(),
        descriptor_slot_samples: Vec::new(),
        buffer_samples: Vec::new(),
        rt_timestamps,
        bvh_telemetry,
        bvh_rays: None,
        bvh_validation: None,
    };

    let json_none = serialize_report_json(&make_report(None, None));
    assert!(json_none.contains("\"schema_version\": 1"));
    assert!(!json_none.contains("\"rt_timestamps\""));
    assert!(!json_none.contains("\"bvh_telemetry\""));
    assert!(!json_none.contains("\"bvh_validation\""));
    assert!(json_none.contains("\"buffer_samples\": [\n  ]\n}\n") || json_none.ends_with("]\n}\n"));

    let mut bvh = crate::rt_control::BvhTelemetrySnapshot {
        box16_tests: 10,
        box32_tests: 20,
        tri_tests: 30,
        tri_hits: 4,
        box_hits: 15,
        invalid_nodes: 1,
        tri_bad_or_degenerate: 5,
        translate_invalid_nodes: 2,
        box_inverted_bounds_rejected: 3,
        box_hit_child_box: 6,
        box_hit_child_tri: 7,
        box_hit_child_instance: 8,
        box_hit_child_other: 9,
        box_nan_bounds_rejected: 11,
        box_ray_bad_rejected: 12,
        box_miss_slab: 13,
        fva_all_read_misses: 17,
        fva_wp_dropped_writes: 18,
        fva_write_misses_unmapped: 19,
        fva_null_read_misses: 6,
        ..Default::default()
    };
    let expected_bvh_json = "\"bvh_telemetry\": {\"box16_tests\":10,\"box32_tests\":20,\"tri_tests\":30,\"tri_hits\":4,\"box_hits\":15,\"invalid_nodes\":1,\"tri_bad_or_degenerate\":5,\"translate_invalid_nodes\":2,\"box_inverted_bounds_rejected\":3,\"box_hit_child_box\":6,\"box_hit_child_tri\":7,\"box_hit_child_instance\":8,\"box_hit_child_other\":9,\"box_nan_bounds_rejected\":11,\"box_ray_bad_rejected\":12,\"box_miss_slab\":13,\"fva_all_read_misses\":17,\"fva_null_read_misses\":6,\"fva_nonzero_read_misses\":11,\"fva_read_misses_non_bvh\":15,\"fva_wp_dropped_writes\":18,\"fva_write_misses_unmapped\":19,\"fva_path_misses\":{\"dxil_read\":0,\"dxil_write\":0,\"fssm_read\":0,\"fssm_write\":0}}";
    let json_bvh_only = serialize_report_json(&make_report(None, Some(bvh)));
    assert!(!json_bvh_only.contains("\"rt_timestamps\""));
    assert!(json_bvh_only.contains(expected_bvh_json));
    assert!(json_bvh_only.ends_with("}\n}\n"));

    bvh.fva_path_misses.fssm_read = 21;
    bvh.fva_miss_sample_count = 1;
    bvh.fva_miss_samples[0] = crate::rt_control::FvaMissSample {
        path: crate::rt_control::FvaSamplePath::Dxil,
        guest_va: 0x0000_0001_0020_0040,
        kind: crate::rt_control::FVA_MISS_KIND_NONZERO_READ_MISS,
        access_bytes: 16,
        site: 5,
        shader_tag: 0x0BAD_F00D,
    };
    let expected_bvh_with_samples = "\"bvh_telemetry\": {\"box16_tests\":10,\"box32_tests\":20,\"tri_tests\":30,\"tri_hits\":4,\"box_hits\":15,\"invalid_nodes\":1,\"tri_bad_or_degenerate\":5,\"translate_invalid_nodes\":2,\"box_inverted_bounds_rejected\":3,\"box_hit_child_box\":6,\"box_hit_child_tri\":7,\"box_hit_child_instance\":8,\"box_hit_child_other\":9,\"box_nan_bounds_rejected\":11,\"box_ray_bad_rejected\":12,\"box_miss_slab\":13,\"fva_all_read_misses\":17,\"fva_null_read_misses\":6,\"fva_nonzero_read_misses\":11,\"fva_read_misses_non_bvh\":15,\"fva_wp_dropped_writes\":18,\"fva_write_misses_unmapped\":19,\"fva_path_misses\":{\"dxil_read\":0,\"dxil_write\":0,\"fssm_read\":21,\"fssm_write\":0},\"fva_miss_samples\":[{\"path\":\"dxil\",\"kind\":\"nonzero_read_miss\",\"guest_va\":\"0x0000000100200040\",\"access_bytes\":16,\"shader_tag\":\"0badf00d\",\"pso_hash\":\"unknown\",\"site\":5}]}";
    let json_both = serialize_report_json(&make_report(
        Some(crate::rt_control::RtTimestampsSnapshot::default()),
        Some(bvh),
    ));
    assert!(json_both.contains("\"rt_timestamps\": {"));
    assert!(json_both.contains("]},\n  \"bvh_telemetry\": {"));
    assert!(json_both.contains(expected_bvh_with_samples));
    assert!(json_both.ends_with("}\n}\n"));
}

#[test]
fn frame_inspect_bvh_validation_json_omitted_and_emitted() {
    let mut report = FrameInspectReport {
        start_frame: 1,
        end_frame: 1,
        truncated: false,
        bytes_used: 0,
        max_bytes: DEFAULT_MAX_BYTES,
        png_targets_limit: 0,
        png_exports_written: 0,
        skip_deltas: SkipCounterDeltas::default(),
        skip_events: Vec::new(),
        passes: Vec::new(),
        graph: Vec::new(),
        targets: Vec::new(),
        pass_boundary_samples: Vec::new(),
        descriptor_slot_samples: Vec::new(),
        buffer_samples: Vec::new(),
        rt_timestamps: None,
        bvh_telemetry: None,
        bvh_rays: None,
        bvh_validation: None,
    };

    // Absent by default when disabled.
    let base_json = serialize_report_json(&report);
    assert!(!base_json.contains("\"bvh_validation\""));
    assert!(!base_json.contains("\"bvh_telemetry\""));
    assert!(!base_json.contains("\"rt_timestamps\""));

    // Emitted cleanly alone.
    report.bvh_validation = Some(crate::rt_control::BvhValidationSnapshot {
        subranges_checked: 2,
        subranges_unchecked: 1,
        mutated_bytes: 128,
        populated_granules: 3,
        nonzero_after_bytes: 96,
        box16_child_ptrs: 4,
        box32_child_ptrs: 2,
        tri_child_ptrs: 5,
        valid_child_ptrs: 10,
        valid_box16_child_ptrs: 4,
        valid_box32_child_ptrs: 1,
        valid_tri_child_ptrs: 5,
        invalid_child_ptrs: 5,
        invalid_unsupported_tag: 1,
        invalid_outside_sampled_window: 2,
        invalid_arithmetic_overflow: 1,
        invalid_outside_allocation: 1,
        header_subranges: 0,
    });
    let only_bvh = serialize_report_json(&report);
    assert!(only_bvh.contains("\"bvh_validation\": {\"subranges_checked\":2,\"subranges_unchecked\":1,\"mutated_bytes\":128,\"populated_granules\":3,\"nonzero_after_bytes\":96,\"box16_child_ptrs\":4,\"box32_child_ptrs\":2,\"tri_child_ptrs\":5,\"valid_child_ptrs\":10,\"valid_box16_child_ptrs\":4,\"valid_box32_child_ptrs\":1,\"valid_tri_child_ptrs\":5,\"invalid_child_ptrs\":5,\"invalid_unsupported_tag\":1,\"invalid_outside_sampled_window\":2,\"invalid_arithmetic_overflow\":1,\"invalid_outside_allocation\":1,\"header_subranges\":0}"));
    assert!(only_bvh.contains("],\n  \"bvh_validation\": {"));

    // Emitted cleanly alongside `rt_timestamps` with a valid JSON comma separator.
    report.rt_timestamps = Some(crate::rt_control::RtTimestampsSnapshot::default());
    let both = serialize_report_json(&report);
    assert!(both.contains("\"rt_timestamps\": {"));
    assert!(both.contains("},\n  \"bvh_validation\": {"));
    assert!(both.ends_with("}\n}\n"));
}
