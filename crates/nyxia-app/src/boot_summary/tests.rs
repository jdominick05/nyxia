use std::fs;
use std::path::Path;

use gantry_host::vkhost::PipelineCacheInitStatus;

use crate::boot_cli::BootStage;
use crate::pipeline_cache::PipelineCacheLoadOutcome;

use super::io::{MAX_TEMP_ATTEMPTS, temp_sibling_path};
use super::render::render_boot_summary_json;
use super::*;

fn sample_summary(
    stage: BootStage,
    status: BootProbeStatus,
    exit_code: Option<i32>,
    entry: Option<&str>,
) -> BootProbeSummary {
    BootProbeSummary {
        schema_version: BOOT_SUMMARY_SCHEMA_VERSION,
        stage,
        status,
        exit_code,
        timeout_ms: 5000,
        elapsed_ms: 17,
        entry: entry.map(str::to_string),
        gpu_runtime: GpuRuntimeKind::CpuOnlyHle,
        faults: BootFaultSummary {
            host_fault_logs: 1,
            guest_faults: 2,
            guest_breakpoints: 3,
        },
        hle: BootHleSummary {
            trace_requested: true,
            recent_calls_retained: 5,
        },
        d3d12: BootD3d12Summary {
            trace_enabled: true,
        },
        frames_presented: 0,
        first_frame_dumped: false,
        first_frame_dimensions: None,
        first_nonblack_frame_dumped: false,
        first_nonblack_frame_dimensions: None,
        first_nonblack_frame_index: None,
        last_frame_dumped: false,
        last_frame_dimensions: None,
        last_frame_index: None,
        frame_at_dumps: Vec::new(),
        gpu_milestones: BootGpuMilestonesSummary::default(),
        host_resources: None,
        fssm_shader_compilation: FssmShaderCompilationSummary::default(),
        upload_flush: UploadFlushSummary::default(),
        resource_memory_profile: ResourceMemoryProfileSummary::default(),
        execute_indirect: ExecuteIndirectSummary::default(),
        xbox_cmdlist_ext_slots: Vec::new(),
        dstorage: DStorageSummary::default(),
        pipeline_cache: None,
        shader_cache: None,
        vk_pipeline_feedback: None,
        time_to_first_3d: None,
        phase_timers: None,
        rt_timestamps: None,
        bvh_telemetry: None,
        bvh_validation: None,
        bvh_traversal_validate: None,
        frame_time_stats: None,
        rebar_allocator: None,
        rebar_d3d12: None,
        shadow_slabs_by_origin: None,
        vram_residency: None,
        shadow_ownership: None,
        same_root_signature_sets: None,
        direct_mesh_dispatch: None,
        guest_cpu: None,
        console_model: None,
        pso_lead_time: None,
        memory_ledger: None,
        frame_cost: None,
    }
}

fn sorted_object_keys(value: &serde_json::Value) -> Vec<&str> {
    let mut keys: Vec<&str> = value
        .as_object()
        .expect("JSON object")
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    keys
}

#[test]
fn summary_json_schema_statuses_and_key_order() {
    let cases = [
        (
            BootStage::Map,
            BootProbeStatus::MapOk,
            None,
            Some("app.exe"),
            "map",
            "MAP_OK",
        ),
        (
            BootStage::Init,
            BootProbeStatus::InitOk,
            None,
            Some("bin/app.exe"),
            "init",
            "INIT_OK",
        ),
        (
            BootStage::Entry,
            BootProbeStatus::Exited,
            Some(42),
            Some("app.exe"),
            "entry",
            "EXITED",
        ),
        (
            BootStage::Entry,
            BootProbeStatus::Timeout,
            None,
            Some("block_app.exe"),
            "entry",
            "TIMEOUT",
        ),
        (
            BootStage::Entry,
            BootProbeStatus::Faulted,
            None,
            Some("fault_app.exe"),
            "entry",
            "FAULTED",
        ),
    ];
    for (stage, status, exit_code, entry, expected_stage, expected_status) in cases {
        let summary = sample_summary(stage, status, exit_code, entry);
        let json = render_boot_summary_json(&summary).unwrap();
        assert!(json.ends_with('\n'), "missing trailing newline: {json}");
        let value: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(value["schema_version"], 1);
        assert_eq!(value["stage"], expected_stage);
        assert_eq!(value["status"], expected_status);
        match exit_code {
            Some(code) => assert_eq!(value["exit_code"], code),
            None => assert!(value["exit_code"].is_null()),
        }
        assert_eq!(value["timeout_ms"], 5000);
        assert_eq!(value["elapsed_ms"], 17);
        assert_eq!(value["entry"], entry.unwrap());
        assert_eq!(value["gpu_runtime"], "cpu_only_hle");
        assert_eq!(value["faults"]["host_fault_logs"], 1);
        assert_eq!(value["faults"]["guest_faults"], 2);
        assert_eq!(value["faults"]["guest_breakpoints"], 3);
        assert_eq!(value["hle"]["trace_requested"], true);
        assert_eq!(value["hle"]["recent_calls_retained"], 5);
        assert_eq!(value["d3d12"]["trace_enabled"], true);
        assert_eq!(value["frames_presented"], 0);
        assert_eq!(value["first_frame_dumped"], false);
        assert!(value["first_frame_dimensions"].is_null());
        assert_eq!(value["first_nonblack_frame_dumped"], false);
        assert!(value["first_nonblack_frame_dimensions"].is_null());
        assert!(value["first_nonblack_frame_index"].is_null());
        assert_eq!(value["last_frame_dumped"], false);
        assert!(value["last_frame_dimensions"].is_null());
        assert!(value["last_frame_index"].is_null());
        assert_eq!(value["frame_at_dumps"], serde_json::json!([]));
        assert_eq!(value["gpu_milestones"]["successful_compute_psos"], 0);
        assert_eq!(value["gpu_milestones"]["successful_graphics_psos"], 0);
        assert_eq!(value["gpu_milestones"]["compute_dispatches"], 0);
        assert_eq!(value["gpu_milestones"]["draw_calls"], 0);
        assert_eq!(value["gpu_milestones"]["command_list_submissions"], 0);
        assert_eq!(value["gpu_milestones"]["completed_gpu_submissions"], 0);
        assert_eq!(value["gpu_milestones"]["presented_frames"], 0);
        assert_eq!(value["gpu_milestones"]["draw_calls_attempted"], 0);
        assert_eq!(value["gpu_milestones"]["draw_calls_rejected"], 0);
        assert_eq!(value["gpu_milestones"]["compute_dispatches_attempted"], 0);
        assert_eq!(value["gpu_milestones"]["compute_dispatches_rejected"], 0);
        assert_eq!(value["gpu_milestones"]["execute_indirect_calls"], 0);
        assert_eq!(value["gpu_milestones"]["render_target_clears"], 0);
        assert_eq!(value["gpu_milestones"]["cmdlist_close_errors"], 0);
        assert_eq!(value["gpu_milestones"]["cmdlist_reset_errors"], 0);
        assert!(value["host_resources"].is_null());
        assert_eq!(value["fssm_shader_compilation"]["strict_ok"], 0);
        assert_eq!(value["fssm_shader_compilation"]["approx_fallback_ok"], 0);
        assert_eq!(value["fssm_shader_compilation"]["bvh_software_ok"], 0);
        assert_eq!(
            value["fssm_shader_compilation"]["approx_and_bvh_software_ok"],
            0
        );
        assert_eq!(value["fssm_shader_compilation"]["bvh_stub_fallback_ok"], 0);
        assert_eq!(
            value["fssm_shader_compilation"]["approx_and_bvh_stub_ok"],
            0
        );
        assert_eq!(
            sorted_object_keys(&value),
            vec![
                "d3d12",
                "dstorage",
                "elapsed_ms",
                "entry",
                "execute_indirect",
                "exit_code",
                "faults",
                "first_frame_dimensions",
                "first_frame_dumped",
                "first_nonblack_frame_dimensions",
                "first_nonblack_frame_dumped",
                "first_nonblack_frame_index",
                "frame_at_dumps",
                "frames_presented",
                "fssm_shader_compilation",
                "gpu_milestones",
                "gpu_runtime",
                "hle",
                "host_resources",
                "last_frame_dimensions",
                "last_frame_dumped",
                "last_frame_index",
                "resource_memory_profile",
                "schema_version",
                "stage",
                "status",
                "timeout_ms",
                "upload_flush",
                "xbox_cmdlist_ext_slots",
            ]
        );
        assert_eq!(
            sorted_object_keys(&value["upload_flush"]),
            vec![
                "buffer_sync_us",
                "clean_scan_us",
                "guest_va_sync_bytes",
                "latency_buckets",
                "max_submission_flush_buffers",
                "max_submission_flush_bytes",
                "max_submission_flush_us",
                "shadow_bytes",
                "submit_flush_calls",
                "submit_flush_us",
                "texture_prepare_us",
                "texture_staging_submit_us",
                "unmap_flush_calls",
                "unmap_flush_us",
                "upload_flush_buffers",
                "upload_flush_bytes",
                "upload_flush_calls",
                "upload_flush_skipped_clean",
                "upload_flush_us",
                "worst_flush_buffers",
                "worst_flush_bytes",
                "worst_flush_us",
                "worst_single_buffer_bytes",
            ]
        );
        assert_eq!(
            sorted_object_keys(&value["resource_memory_profile"]),
            vec![
                "buffer_cpu_shadow_bytes",
                "buffer_cpu_shadow_peak_bytes",
                "buffers_created",
                "buffers_destroyed",
                "buffers_live_bytes",
                "buffers_peak_bytes",
                "reserved_created",
                "reserved_destroyed",
                "texture_cpu_shadow_bytes",
                "texture_cpu_shadow_peak_bytes",
                "textures_created",
                "textures_destroyed",
                "textures_live_bytes",
                "textures_peak_bytes",
            ]
        );
        assert_eq!(
            sorted_object_keys(&value["execute_indirect"]),
            vec![
                "dispatch",
                "dispatch_mesh",
                "dispatch_rays",
                "draw",
                "draw_indexed",
                "unknown",
                "xbox_ext",
            ]
        );
        assert_eq!(value["xbox_cmdlist_ext_slots"], serde_json::json!([]));
        assert_eq!(
            sorted_object_keys(&value["dstorage"]),
            vec![
                "bcpack_distinct_destinations",
                "bcpack_distinct_destinations_saturated",
                "bcpack_modes",
                "event_enqueued",
                "event_failed",
                "event_signaled",
                "signal_enqueued",
                "signal_failed",
                "signal_signaled",
                "status_completed_err",
                "status_completed_ok",
                "status_enqueued",
            ]
        );
        assert_eq!(
            sorted_object_keys(&value["fssm_shader_compilation"]),
            vec![
                "approx_and_bvh_software_ok",
                "approx_and_bvh_stub_ok",
                "approx_fallback_ok",
                "bvh_software_ok",
                "bvh_stub_fallback_ok",
                "strict_ok",
            ]
        );
        assert_eq!(
            sorted_object_keys(&value["gpu_milestones"]),
            vec![
                "cmdlist_close_errors",
                "cmdlist_reset_errors",
                "command_list_submissions",
                "completed_gpu_submissions",
                "compute_dispatches",
                "compute_dispatches_attempted",
                "compute_dispatches_rejected",
                "copy_tiles_unsupported",
                "diag_psb_uma_admitted",
                "diag_psb_uma_gpu_faults",
                "diag_psb_uma_rejected_unknown",
                "diag_shadow_admitted",
                "diag_shadow_bytes_allocated",
                "diag_shadow_copy_hybrid_splits",
                "diag_shadow_copy_src_guest_fallbacks",
                "diag_shadow_copy_src_shadow_hits",
                "diag_shadow_initial_fill_submits",
                "diag_shadow_initial_fill_us_max",
                "diag_shadow_initial_fill_us_total",
                "diag_shadow_overshoot_writes",
                "diag_shadow_refreshes",
                "diag_shadow_slabs_created",
                "diag_shadow_submit_scan_addresses_found",
                "diag_shadow_submit_scan_bytes_allocated",
                "diag_shadow_submit_scan_cpu_us",
                "diag_shadow_submit_scan_failures",
                "diag_shadow_submit_scan_lists_replayed",
                "diag_shadow_submit_scan_memory_refusals",
                "diag_shadow_submit_scan_ranges_promoted",
                "diag_shadow_submit_scan_records_dropped",
                "diag_shadow_submit_scan_refusals",
                "diag_shadow_submit_scan_scans",
                "diag_shadow_submit_scan_stale_lists",
                "diag_shadow_submit_scan_still_zero",
                "discard_resource_unsupported",
                "draw_calls",
                "draw_calls_attempted",
                "draw_calls_rejected",
                "execute_indirect_calls",
                "host_create_duration_hist_buckets",
                "host_create_duration_us_max_compute",
                "host_create_duration_us_max_graphics",
                "host_create_duration_us_max_mesh",
                "host_create_inflight_peak_compute",
                "host_create_inflight_peak_graphics",
                "host_create_inflight_peak_mesh",
                "host_create_inflight_peak_total",
                "host_create_overlapping_calls_compute",
                "host_create_overlapping_calls_graphics",
                "host_create_overlapping_calls_mesh",
                "host_create_us_demand_compute",
                "host_create_us_demand_graphics",
                "host_create_us_demand_mesh",
                "host_create_us_eager_compute",
                "host_create_us_eager_graphics",
                "host_create_us_eager_mesh",
                "host_create_us_prewarm_compute",
                "host_create_us_prewarm_graphics",
                "host_create_us_prewarm_mesh",
                "host_pipeline_create_us_compute",
                "host_pipeline_create_us_graphics",
                "host_pipeline_create_us_mesh",
                "ia_vertex_buffer_unbind_unsupported",
                "inline_va_dispatches_skipped",
                "inline_va_draws_skipped",
                "mesh_draws_recorded",
                "mesh_draws_skipped",
                "mesh_pso_binds",
                "mesh_pso_unique_as_hashes",
                "mesh_pso_unique_ms_hashes",
                "null_root_views_bound",
                "null_root_views_dropped",
                "presented_frames",
                "pso_bound_unique_compute",
                "pso_bound_unique_graphics",
                "pso_bound_unique_mesh",
                "pso_calls_compute_desc",
                "pso_calls_compute_x",
                "pso_calls_graphics_desc",
                "pso_calls_stream",
                "pso_calls_stream_x",
                "pso_created_total_compute",
                "pso_created_total_graphics",
                "pso_created_total_mesh",
                "pso_deferred_create_errors",
                "pso_demand_compile_count",
                "pso_demand_compile_hist_buckets",
                "pso_demand_compile_us_max",
                "pso_demand_compile_us_total",
                "pso_materialized_compute",
                "pso_materialized_demand_compute",
                "pso_materialized_demand_graphics",
                "pso_materialized_demand_mesh",
                "pso_materialized_eager_compute",
                "pso_materialized_eager_graphics",
                "pso_materialized_eager_mesh",
                "pso_materialized_graphics",
                "pso_materialized_mesh",
                "pso_materialized_prewarm_compute",
                "pso_materialized_prewarm_graphics",
                "pso_materialized_prewarm_mesh",
                "pso_prewarm_active_workers_peak",
                "pso_prewarm_cold_compute_mode",
                "pso_prewarm_completed",
                "pso_prewarm_deduped_or_already_ready",
                "pso_prewarm_dropped",
                "pso_prewarm_effective_limit",
                "pso_prewarm_enqueued",
                "pso_prewarm_failed",
                "pso_prewarm_queue_depth_peak",
                "pso_prewarm_throttled_waits",
                "pso_prewarm_worker_busy_us_total",
                "pso_prewarm_worker_count",
                "pso_stream_rejects",
                "pso_stream_rejects_amp_mesh",
                "pso_stream_rejects_depth_bounds",
                "pso_stream_rejects_mesh_only",
                "pso_stream_rejects_mesh_stage",
                "pso_stream_rejects_missing_ps",
                "pso_unique_canonical_compute",
                "pso_unique_canonical_graphics",
                "pso_unique_canonical_mesh",
                "render_target_clears",
                "root_constants_empty",
                "root_constants_no_parameter",
                "root_constants_no_root_signature",
                "root_constants_null_source",
                "root_constants_offset_past_end",
                "root_constants_parameter_size",
                "root_constants_truncated",
                "rt_stage_gated_dispatches_skipped",
                "shader_translate_us_compute",
                "shader_translate_us_graphics",
                "shader_translate_us_mesh",
                "sparse_render_target_unsupported",
                "successful_compute_psos",
                "successful_graphics_psos",
                "successful_mesh_psos",
                "unavailable_pso_dispatches_skipped",
                "unavailable_pso_draws_skipped",
                "unavailable_psos_created",
                "unbounded_psb_bitcast_dispatches_skipped",
                "unbounded_psb_bitcast_draws_skipped",
                "usage_journal_loaded",
                "usage_journal_matched_on_create",
                "usage_journal_prewarm_enqueued",
                "usage_journal_prewarmed_before_bind",
                "usage_journal_prewarmed_unused",
                "usage_journal_unexpected_demand_compiles",
                "windows_execute_bundle_calls",
                "xbox_pre_heaps_slot_calls",
            ]
        );
        assert_eq!(
            sorted_object_keys(&value["faults"]),
            vec!["guest_breakpoints", "guest_faults", "host_fault_logs"]
        );
        assert_eq!(
            sorted_object_keys(&value["hle"]),
            vec!["recent_calls_retained", "trace_requested"]
        );
        assert_eq!(sorted_object_keys(&value["d3d12"]), vec!["trace_enabled"]);
    }

    // ERROR summary constructor fields.
    let err = BootProbeSummary::error(BootStage::Entry, 300, 9, true, true);
    let err_json = render_boot_summary_json(&err).unwrap();
    let err_value: serde_json::Value = serde_json::from_str(&err_json).unwrap();
    assert_eq!(err_value["schema_version"], 1);
    assert_eq!(err_value["stage"], "entry");
    assert_eq!(err_value["status"], "ERROR");
    assert!(err_value["exit_code"].is_null());
    assert!(err_value["entry"].is_null());
    assert_eq!(err_value["timeout_ms"], 300);
    assert_eq!(err_value["elapsed_ms"], 9);
    assert_eq!(err_value["gpu_runtime"], "unknown");
    assert_eq!(err_value["faults"]["host_fault_logs"], 0);
    assert_eq!(err_value["faults"]["guest_faults"], 0);
    assert_eq!(err_value["faults"]["guest_breakpoints"], 0);
    assert_eq!(err_value["hle"]["trace_requested"], true);
    assert_eq!(err_value["hle"]["recent_calls_retained"], 0);
    assert_eq!(err_value["d3d12"]["trace_enabled"], true);
    assert_eq!(err_value["frames_presented"], 0);
    assert_eq!(err_value["first_frame_dumped"], false);
    assert!(err_value["first_frame_dimensions"].is_null());
    assert_eq!(err_value["first_nonblack_frame_dumped"], false);
    assert!(err_value["first_nonblack_frame_dimensions"].is_null());
    assert!(err_value["first_nonblack_frame_index"].is_null());
    assert_eq!(err_value["last_frame_dumped"], false);
    assert!(err_value["last_frame_dimensions"].is_null());
    assert!(err_value["last_frame_index"].is_null());
    assert_eq!(err_value["frame_at_dumps"], serde_json::json!([]));
    assert_eq!(err_value["gpu_milestones"]["successful_compute_psos"], 0);
    assert_eq!(err_value["gpu_milestones"]["successful_graphics_psos"], 0);
    assert_eq!(err_value["gpu_milestones"]["compute_dispatches"], 0);
    assert_eq!(err_value["gpu_milestones"]["draw_calls"], 0);
    assert_eq!(err_value["gpu_milestones"]["command_list_submissions"], 0);
    assert_eq!(err_value["gpu_milestones"]["completed_gpu_submissions"], 0);
    assert_eq!(err_value["gpu_milestones"]["presented_frames"], 0);
    assert!(err_value["host_resources"].is_null());
    assert_eq!(err_value["fssm_shader_compilation"]["strict_ok"], 0);
    assert_eq!(
        err_value["fssm_shader_compilation"]["approx_fallback_ok"],
        0
    );
    assert_eq!(err_value["fssm_shader_compilation"]["bvh_software_ok"], 0);
    assert_eq!(
        err_value["fssm_shader_compilation"]["approx_and_bvh_software_ok"],
        0
    );
    assert_eq!(
        err_value["fssm_shader_compilation"]["bvh_stub_fallback_ok"],
        0
    );
    assert_eq!(
        err_value["fssm_shader_compilation"]["approx_and_bvh_stub_ok"],
        0
    );

    // Legacy v1 JSON lacking the three additive frame fields still deserializes cleanly.
    let legacy_json = r#"{
  "schema_version": 1,
  "stage": "map",
  "status": "MAP_OK",
  "exit_code": null,
  "timeout_ms": 5000,
  "elapsed_ms": 12,
  "entry": "app.exe",
  "gpu_runtime": "skipped_map_stage",
  "faults": {
    "host_fault_logs": 0,
    "guest_faults": 0,
    "guest_breakpoints": 0
  },
  "hle": {
    "trace_requested": false,
    "recent_calls_retained": 0
  },
  "d3d12": {
    "trace_enabled": false
  }
}
"#;
    let legacy: BootProbeSummary = serde_json::from_str(legacy_json).unwrap();
    assert_eq!(legacy.frames_presented, 0);
    assert!(!legacy.first_frame_dumped);
    assert_eq!(legacy.first_frame_dimensions, None);
    assert!(!legacy.first_nonblack_frame_dumped);
    assert_eq!(legacy.first_nonblack_frame_dimensions, None);
    assert_eq!(legacy.first_nonblack_frame_index, None);
    assert!(!legacy.last_frame_dumped);
    assert_eq!(legacy.last_frame_dimensions, None);
    assert_eq!(legacy.last_frame_index, None);
    assert!(legacy.frame_at_dumps.is_empty());
    assert_eq!(legacy.gpu_milestones, BootGpuMilestonesSummary::default());
    assert_eq!(legacy.host_resources, None);
    assert_eq!(
        legacy.fssm_shader_compilation,
        FssmShaderCompilationSummary::default()
    );
    assert_eq!(legacy.upload_flush, UploadFlushSummary::default());
    assert_eq!(
        legacy.resource_memory_profile,
        ResourceMemoryProfileSummary::default()
    );
    assert_eq!(legacy.execute_indirect, ExecuteIndirectSummary::default());
    assert!(legacy.xbox_cmdlist_ext_slots.is_empty());
    assert_eq!(legacy.dstorage, DStorageSummary::default());

    // Legacy v1 JSON with the original 7 gpu_milestones fields still deserializes cleanly.
    let legacy_milestones_json = r#"{
  "schema_version": 1,
  "stage": "entry",
  "status": "EXITED",
  "exit_code": 0,
  "timeout_ms": 5000,
  "elapsed_ms": 12,
  "entry": "app.exe",
  "gpu_runtime": "cpu_only_hle",
  "faults": {
    "host_fault_logs": 0,
    "guest_faults": 0,
    "guest_breakpoints": 0
  },
  "hle": {
    "trace_requested": false,
    "recent_calls_retained": 0
  },
  "d3d12": {
    "trace_enabled": false
  },
  "gpu_milestones": {
    "successful_compute_psos": 1,
    "successful_graphics_psos": 2,
    "compute_dispatches": 3,
    "draw_calls": 4,
    "command_list_submissions": 5,
    "completed_gpu_submissions": 5,
    "presented_frames": 6
  }
}
"#;
    let legacy_m: BootProbeSummary = serde_json::from_str(legacy_milestones_json).unwrap();
    assert_eq!(
        legacy_m.gpu_milestones,
        BootGpuMilestonesSummary {
            successful_compute_psos: 1,
            successful_graphics_psos: 2,
            compute_dispatches: 3,
            draw_calls: 4,
            command_list_submissions: 5,
            completed_gpu_submissions: 5,
            presented_frames: 6,
            ..BootGpuMilestonesSummary::default()
        }
    );

    // Legacy v1 JSON with prior pso_prewarm_* fields and without the memory-throttle fields
    // still deserializes cleanly with both additive fields defaulting to 0.
    let legacy_prewarm_json = r#"{
  "schema_version": 1,
  "stage": "entry",
  "status": "EXITED",
  "exit_code": 0,
  "timeout_ms": 5000,
  "elapsed_ms": 12,
  "entry": "app.exe",
  "gpu_runtime": "cpu_only_hle",
  "faults": {
    "host_fault_logs": 0,
    "guest_faults": 0,
    "guest_breakpoints": 0
  },
  "hle": {
    "trace_requested": false,
    "recent_calls_retained": 0
  },
  "d3d12": {
    "trace_enabled": false
  },
  "gpu_milestones": {
    "successful_compute_psos": 1,
    "successful_graphics_psos": 2,
    "compute_dispatches": 3,
    "draw_calls": 4,
    "command_list_submissions": 5,
    "completed_gpu_submissions": 5,
    "presented_frames": 6,
    "pso_prewarm_enqueued": 9,
    "pso_prewarm_completed": 5,
    "pso_prewarm_deduped_or_already_ready": 3,
    "pso_prewarm_dropped": 1,
    "pso_prewarm_failed": 0,
    "pso_prewarm_worker_count": 4,
    "pso_prewarm_active_workers_peak": 3,
    "pso_prewarm_worker_busy_us_total": 9876,
    "pso_prewarm_queue_depth_peak": 15
  }
}"#;
    let legacy_prewarm: BootProbeSummary = serde_json::from_str(legacy_prewarm_json).unwrap();
    assert_eq!(legacy_prewarm.gpu_milestones.pso_prewarm_enqueued, 9);
    assert_eq!(legacy_prewarm.gpu_milestones.pso_prewarm_worker_count, 4);
    assert_eq!(legacy_prewarm.gpu_milestones.pso_prewarm_throttled_waits, 0);
    assert_eq!(legacy_prewarm.gpu_milestones.pso_prewarm_effective_limit, 0);
    assert_eq!(
        legacy_prewarm.gpu_milestones.pso_prewarm_cold_compute_mode,
        0
    );

    // Non-zero values for all 8 new gpu_milestones fields round-trip cleanly.
    let mut rich = sample_summary(
        BootStage::Entry,
        BootProbeStatus::Exited,
        Some(0),
        Some("app.exe"),
    );
    rich.gpu_milestones = BootGpuMilestonesSummary {
        successful_compute_psos: 1,
        successful_graphics_psos: 2,
        compute_dispatches: 3,
        draw_calls: 4,
        command_list_submissions: 5,
        completed_gpu_submissions: 6,
        presented_frames: 7,
        draw_calls_attempted: 8,
        draw_calls_rejected: 9,
        compute_dispatches_attempted: 10,
        compute_dispatches_rejected: 11,
        execute_indirect_calls: 12,
        render_target_clears: 13,
        cmdlist_close_errors: 14,
        cmdlist_reset_errors: 15,
        unavailable_psos_created: 16,
        unavailable_pso_draws_skipped: 17,
        unavailable_pso_dispatches_skipped: 18,
        inline_va_dispatches_skipped: 19,
        inline_va_draws_skipped: 20,
        unbounded_psb_bitcast_dispatches_skipped: 21,
        unbounded_psb_bitcast_draws_skipped: 22,
        null_root_views_bound: 0,
        null_root_views_dropped: 0,
        diag_psb_uma_admitted: 36,
        diag_psb_uma_rejected_unknown: 37,
        diag_psb_uma_gpu_faults: 38,
        diag_shadow_admitted: 39,
        diag_shadow_slabs_created: 40,
        diag_shadow_bytes_allocated: 41,
        diag_shadow_refreshes: 42,
        diag_shadow_overshoot_writes: 43,
        diag_shadow_initial_fill_submits: 44,
        diag_shadow_initial_fill_us_total: 45,
        diag_shadow_initial_fill_us_max: 46,
        diag_shadow_copy_src_shadow_hits: 47,
        diag_shadow_copy_src_guest_fallbacks: 48,
        diag_shadow_copy_hybrid_splits: 49,
        diag_shadow_submit_scan_scans: 100,
        diag_shadow_submit_scan_addresses_found: 101,
        diag_shadow_submit_scan_ranges_promoted: 102,
        diag_shadow_submit_scan_lists_replayed: 103,
        diag_shadow_submit_scan_still_zero: 104,
        diag_shadow_submit_scan_refusals: 105,
        diag_shadow_submit_scan_memory_refusals: 110,
        diag_shadow_submit_scan_stale_lists: 111,
        diag_shadow_submit_scan_records_dropped: 106,
        diag_shadow_submit_scan_failures: 107,
        diag_shadow_submit_scan_bytes_allocated: 108,
        diag_shadow_submit_scan_cpu_us: 109,
        rt_stage_gated_dispatches_skipped: 35,
        xbox_pre_heaps_slot_calls: [301, 302, 303, 304, 305],
        root_constants_truncated: 201,
        root_constants_no_root_signature: 202,
        root_constants_no_parameter: 203,
        root_constants_parameter_size: 204,
        root_constants_empty: 205,
        root_constants_offset_past_end: 206,
        root_constants_null_source: 207,
        windows_execute_bundle_calls: 208,
        ia_vertex_buffer_unbind_unsupported: 209,
        sparse_render_target_unsupported: 210,
        copy_tiles_unsupported: 211,
        discard_resource_unsupported: 212,
        pso_stream_rejects: 23,
        pso_stream_rejects_mesh_stage: 24,
        pso_stream_rejects_mesh_only: 27,
        pso_stream_rejects_amp_mesh: 28,
        pso_stream_rejects_depth_bounds: 25,
        pso_stream_rejects_missing_ps: 26,
        pso_calls_compute_desc: 213,
        pso_calls_compute_x: 214,
        pso_calls_graphics_desc: 215,
        pso_calls_stream: 216,
        pso_calls_stream_x: 217,
        successful_mesh_psos: 29,
        mesh_pso_unique_ms_hashes: 30,
        mesh_pso_unique_as_hashes: 31,
        mesh_pso_binds: 32,
        mesh_draws_recorded: 33,
        mesh_draws_skipped: 34,
        shader_translate_us_graphics: 101,
        shader_translate_us_mesh: 102,
        shader_translate_us_compute: 103,
        host_pipeline_create_us_graphics: 104,
        host_pipeline_create_us_mesh: 105,
        host_pipeline_create_us_compute: 106,
        pso_created_total_graphics: 107,
        pso_created_total_mesh: 108,
        pso_created_total_compute: 109,
        pso_unique_canonical_graphics: 110,
        pso_unique_canonical_mesh: 111,
        pso_unique_canonical_compute: 112,
        pso_materialized_graphics: 113,
        pso_materialized_mesh: 114,
        pso_materialized_compute: 115,
        pso_materialized_demand_graphics: 201,
        pso_materialized_demand_mesh: 202,
        pso_materialized_demand_compute: 203,
        pso_materialized_prewarm_graphics: 204,
        pso_materialized_prewarm_mesh: 205,
        pso_materialized_prewarm_compute: 206,
        pso_materialized_eager_graphics: 207,
        pso_materialized_eager_mesh: 208,
        pso_materialized_eager_compute: 209,
        host_create_us_demand_graphics: 301,
        host_create_us_demand_mesh: 302,
        host_create_us_demand_compute: 303,
        host_create_us_prewarm_graphics: 304,
        host_create_us_prewarm_mesh: 305,
        host_create_us_prewarm_compute: 306,
        host_create_us_eager_graphics: 307,
        host_create_us_eager_mesh: 308,
        host_create_us_eager_compute: 309,
        host_create_inflight_peak_total: 6,
        host_create_inflight_peak_graphics: 4,
        host_create_inflight_peak_mesh: 2,
        host_create_inflight_peak_compute: 5,
        host_create_overlapping_calls_graphics: 11,
        host_create_overlapping_calls_mesh: 12,
        host_create_overlapping_calls_compute: 13,
        host_create_duration_us_max_graphics: 40_001,
        host_create_duration_us_max_mesh: 40_002,
        host_create_duration_us_max_compute: 40_003,
        host_create_duration_hist_buckets: [1, 2, 3, 4, 5, 6, 7, 8],
        pso_bound_unique_graphics: 116,
        pso_bound_unique_mesh: 117,
        pso_bound_unique_compute: 118,
        pso_demand_compile_count: 7,
        pso_demand_compile_us_total: 8_000,
        pso_demand_compile_us_max: 3_000,
        pso_demand_compile_hist_buckets: std::array::from_fn(|i| i as u64),
        pso_deferred_create_errors: 2,
        pso_prewarm_enqueued: 9,
        pso_prewarm_completed: 5,
        pso_prewarm_deduped_or_already_ready: 3,
        pso_prewarm_dropped: 1,
        pso_prewarm_failed: 0,
        pso_prewarm_worker_count: 4,
        pso_prewarm_active_workers_peak: 3,
        pso_prewarm_worker_busy_us_total: 9_876,
        pso_prewarm_queue_depth_peak: 15,
        pso_prewarm_throttled_waits: 6,
        pso_prewarm_effective_limit: 2,
        pso_prewarm_cold_compute_mode: 2,
        usage_journal_loaded: 40,
        usage_journal_matched_on_create: 12,
        usage_journal_prewarm_enqueued: 14,
        usage_journal_prewarmed_before_bind: 10,
        usage_journal_prewarmed_unused: 3,
        usage_journal_unexpected_demand_compiles: 2,
    };
    let rich_json = render_boot_summary_json(&rich).unwrap();
    let rich_decoded: BootProbeSummary = serde_json::from_str(&rich_json).unwrap();
    assert_eq!(rich_decoded.gpu_milestones, rich.gpu_milestones);

    // Non-zero values for upload_flush round-trip cleanly.
    let mut with_upload = sample_summary(
        BootStage::Entry,
        BootProbeStatus::Exited,
        Some(0),
        Some("app.exe"),
    );
    with_upload.upload_flush = UploadFlushSummary {
        upload_flush_calls: 10,
        submit_flush_calls: 7,
        unmap_flush_calls: 3,
        upload_flush_buffers: 8,
        upload_flush_bytes: 32768,
        shadow_bytes: 28672,
        guest_va_sync_bytes: 4096,
        upload_flush_us: 42,
        max_submission_flush_bytes: 8192,
        max_submission_flush_buffers: 2,
        max_submission_flush_us: 11,
        upload_flush_skipped_clean: 4,
        submit_flush_us: 30,
        unmap_flush_us: 12,
        latency_buckets: [5, 3, 1, 1, 0, 0],
        worst_flush_us: 15_000,
        worst_flush_bytes: 16_384,
        worst_flush_buffers: 3,
        worst_single_buffer_bytes: 8_192,
        clean_scan_us: 11,
        texture_prepare_us: 19,
        texture_staging_submit_us: 7,
        buffer_sync_us: 5,
    };
    let upload_json = render_boot_summary_json(&with_upload).unwrap();
    let upload_decoded: BootProbeSummary = serde_json::from_str(&upload_json).unwrap();
    assert_eq!(upload_decoded.upload_flush, with_upload.upload_flush);

    // All GPU runtime enum tokens serialize exactly.
    for (kind, token) in [
        (GpuRuntimeKind::Vulkan13, "vulkan_1_3"),
        (GpuRuntimeKind::CpuOnlyHle, "cpu_only_hle"),
        (GpuRuntimeKind::SkippedMapStage, "skipped_map_stage"),
        (GpuRuntimeKind::Unknown, "unknown"),
    ] {
        assert_eq!(serde_json::to_value(kind).unwrap(), token);
        assert_eq!(kind.as_str(), token);
    }

    // Deterministic top-level field order for a fixed summary.
    let fixed = render_boot_summary_json(&sample_summary(
        BootStage::Entry,
        BootProbeStatus::Exited,
        Some(42),
        Some("app.exe"),
    ))
    .unwrap();
    let positions: Vec<usize> = [
        "schema_version",
        "stage",
        "status",
        "exit_code",
        "timeout_ms",
        "elapsed_ms",
        "entry",
        "gpu_runtime",
        "faults",
        "hle",
        "d3d12",
        "frames_presented",
        "first_frame_dumped",
        "first_frame_dimensions",
        "first_nonblack_frame_dumped",
        "first_nonblack_frame_dimensions",
        "first_nonblack_frame_index",
        "last_frame_dumped",
        "last_frame_dimensions",
        "last_frame_index",
        "frame_at_dumps",
        "gpu_milestones",
        "host_resources",
        "fssm_shader_compilation",
        "upload_flush",
        "resource_memory_profile",
        "execute_indirect",
        "xbox_cmdlist_ext_slots",
        "dstorage",
    ]
    .iter()
    .map(|key| fixed.find(&format!("  \"{key}\":")).unwrap())
    .collect();
    assert!(positions.windows(2).all(|pair| pair[0] < pair[1]));
}

#[test]
fn summary_json_escapes_weird_entry_and_excludes_host_paths() {
    let weird_entry = "dir/weird\"name\\sub\nfile.exe";
    let summary = sample_summary(
        BootStage::Entry,
        BootProbeStatus::Exited,
        Some(42),
        Some(weird_entry),
    );
    let json = render_boot_summary_json(&summary).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed["entry"], weird_entry);
    assert!(json.contains("\\\""), "quote not escaped: {json}");
    assert!(json.contains("\\\\"), "backslash not escaped: {json}");
    assert!(json.contains("\\n"), "newline not escaped: {json}");

    // Host-side only test locals must never appear in summary JSON.
    let host_temp_dir = std::env::temp_dir();
    let host_archive_name = "synthetic-host-archive.szvd";
    assert!(!json.contains(&host_temp_dir.to_string_lossy().to_string()));
    assert!(!json.contains(host_archive_name));
    assert!(!json.contains(".szvd"));
    assert!(json.contains(weird_entry.split('"').next().unwrap()));
}

#[test]
fn rendering_normal_quiet_verbose_and_error() {
    let exited = sample_summary(
        BootStage::Entry,
        BootProbeStatus::Exited,
        Some(42),
        Some("app.exe"),
    );
    let report_with_newline = "Boot Probe (Stage: entry):\nStatus: EXITED\n";
    let report_without_newline = "Boot Probe (Stage: entry):\nStatus: EXITED";

    assert_eq!(
        render_boot_probe_stdout(report_with_newline, &exited, BootVerbosity::Normal),
        report_with_newline
    );
    assert_eq!(
        render_boot_probe_stdout(report_without_newline, &exited, BootVerbosity::Normal),
        report_without_newline
    );
    assert_eq!(
        render_boot_probe_stdout(report_with_newline, &exited, BootVerbosity::Quiet),
        "[nyxia-boot] stage=entry status=EXITED exit_code=42 timeout_ms=5000 elapsed_ms=17\n"
    );
    let footer = "[nyxia-boot] diagnostic stage=entry status=EXITED exit_code=42 timeout_ms=5000 elapsed_ms=17 gpu_runtime=cpu_only_hle host_fault_logs=1 guest_faults=2 guest_breakpoints=3 d3d12_trace_enabled=true hle_trace_requested=true hle_recent_calls_retained=5 frames_presented=0 first_frame_dumped=false\n";
    assert_eq!(
        render_boot_probe_stdout(report_with_newline, &exited, BootVerbosity::Verbose),
        format!("{report_with_newline}{footer}")
    );
    assert_eq!(
        render_boot_probe_stdout(report_without_newline, &exited, BootVerbosity::Verbose),
        format!("{report_without_newline}\n{footer}")
    );
    assert_eq!(
        render_boot_probe_stdout("", &exited, BootVerbosity::Verbose),
        footer
    );

    let mut dumped = exited.clone();
    dumped.frames_presented = 3;
    dumped.first_frame_dumped = true;
    dumped.first_frame_dimensions = Some([64, 32]);
    let dumped_footer = "[nyxia-boot] diagnostic stage=entry status=EXITED exit_code=42 timeout_ms=5000 elapsed_ms=17 gpu_runtime=cpu_only_hle host_fault_logs=1 guest_faults=2 guest_breakpoints=3 d3d12_trace_enabled=true hle_trace_requested=true hle_recent_calls_retained=5 frames_presented=3 first_frame_dumped=true first_frame_dims=64x32\n";
    assert_eq!(
        render_boot_probe_stdout("", &dumped, BootVerbosity::Verbose),
        dumped_footer
    );

    let mut dumped_nb = dumped.clone();
    dumped_nb.first_nonblack_frame_dumped = true;
    dumped_nb.first_nonblack_frame_dimensions = Some([64, 32]);
    dumped_nb.first_nonblack_frame_index = Some(2);
    let dumped_nb_footer = "[nyxia-boot] diagnostic stage=entry status=EXITED exit_code=42 timeout_ms=5000 elapsed_ms=17 gpu_runtime=cpu_only_hle host_fault_logs=1 guest_faults=2 guest_breakpoints=3 d3d12_trace_enabled=true hle_trace_requested=true hle_recent_calls_retained=5 frames_presented=3 first_frame_dumped=true first_frame_dims=64x32 first_nonblack_frame_dumped=true first_nonblack_frame_dims=64x32 first_nonblack_frame_index=2\n";
    assert_eq!(
        render_boot_probe_stdout("", &dumped_nb, BootVerbosity::Verbose),
        dumped_nb_footer
    );

    let mut dumped_late = dumped_nb.clone();
    dumped_late.last_frame_dumped = true;
    dumped_late.last_frame_dimensions = Some([128, 64]);
    dumped_late.last_frame_index = Some(42);
    dumped_late.frame_at_dumps = vec![
        FrameAtDumpSummary {
            target_frame: 10,
            dumped: true,
            captured_frame_index: Some(12),
            dimensions: Some([128, 64]),
        },
        FrameAtDumpSummary {
            target_frame: 50,
            dumped: false,
            captured_frame_index: None,
            dimensions: None,
        },
    ];
    let dumped_late_footer = "[nyxia-boot] diagnostic stage=entry status=EXITED exit_code=42 timeout_ms=5000 elapsed_ms=17 gpu_runtime=cpu_only_hle host_fault_logs=1 guest_faults=2 guest_breakpoints=3 d3d12_trace_enabled=true hle_trace_requested=true hle_recent_calls_retained=5 frames_presented=3 first_frame_dumped=true first_frame_dims=64x32 first_nonblack_frame_dumped=true first_nonblack_frame_dims=64x32 first_nonblack_frame_index=2 last_frame_dumped=true last_frame_dims=128x64 last_frame_index=42 frame_at_dumped=1/2\n";
    assert_eq!(
        render_boot_probe_stdout("", &dumped_late, BootVerbosity::Verbose),
        dumped_late_footer
    );

    // Timeout/Map omit exit_code and render exact field order.
    let timeout = sample_summary(
        BootStage::Entry,
        BootProbeStatus::Timeout,
        None,
        Some("block_app.exe"),
    );
    assert_eq!(
        render_boot_probe_stdout("body", &timeout, BootVerbosity::Quiet),
        "[nyxia-boot] stage=entry status=TIMEOUT timeout_ms=5000 elapsed_ms=17\n"
    );
    let faulted = sample_summary(
        BootStage::Entry,
        BootProbeStatus::Faulted,
        None,
        Some("fault_app.exe"),
    );
    assert_eq!(
        render_boot_probe_stdout("body", &faulted, BootVerbosity::Quiet),
        "[nyxia-boot] stage=entry status=FAULTED timeout_ms=5000 elapsed_ms=17\n"
    );
    let map_ok = sample_summary(
        BootStage::Map,
        BootProbeStatus::MapOk,
        None,
        Some("app.exe"),
    );
    assert_eq!(
        render_boot_probe_stdout("body", &map_ok, BootVerbosity::Quiet),
        "[nyxia-boot] stage=map status=MAP_OK timeout_ms=5000 elapsed_ms=17\n"
    );

    // ERROR summary via constructor renders the quiet line without exit_code.
    let error = BootProbeSummary::error(BootStage::Map, 5000, 9, true, true);
    assert_eq!(
        render_boot_probe_stdout("body", &error, BootVerbosity::Quiet),
        "[nyxia-boot] stage=map status=ERROR timeout_ms=5000 elapsed_ms=9\n"
    );
}

#[test]
fn write_summary_json_creates_parents_replaces_and_cleans_up_on_failure() {
    let tmp = std::env::temp_dir().join(format!(
        "nyxia-boot-summary-write-test-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    // Nested parent dirs are created; output ends with newline and parses.
    let target = tmp.join("nested").join("deeper").join("summary.json");
    let first = sample_summary(
        BootStage::Map,
        BootProbeStatus::MapOk,
        None,
        Some("app.exe"),
    );
    write_summary_json(&target, &first).unwrap();
    assert!(target.exists());
    let first_raw = fs::read_to_string(&target).unwrap();
    assert!(first_raw.ends_with('\n'));
    let first_value: serde_json::Value = serde_json::from_str(&first_raw).unwrap();
    assert_eq!(first_value["status"], "MAP_OK");

    // Second write atomically replaces the existing destination.
    let second = sample_summary(
        BootStage::Entry,
        BootProbeStatus::Exited,
        Some(42),
        Some("bin/app.exe"),
    );
    write_summary_json(&target, &second).unwrap();
    let second_raw = fs::read_to_string(&target).unwrap();
    let second_value: serde_json::Value = serde_json::from_str(&second_raw).unwrap();
    assert_eq!(second_value["status"], "EXITED");
    assert_eq!(second_value["exit_code"], 42);
    assert_eq!(second_value["entry"], "bin/app.exe");
    assert!(!second_raw.contains("\"MAP_OK\""));
    // No temp sibling left behind on success.
    let parent = target.parent().unwrap();
    assert!(fs::read_dir(parent).unwrap().all(|entry| {
        !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".summary.json.tmp-")
    }));

    // Parent component that is a regular file fails cleanly without panicking.
    let blocker = tmp.join("blocker");
    fs::write(&blocker, b"not a directory").unwrap();
    let blocked_target = blocker.join("out.json");
    let err = write_summary_json(&blocked_target, &first).unwrap_err();
    assert!(!err.to_string().is_empty());
    assert!(!blocked_target.exists());

    // Rename failure (destination is a directory) leaves no temp sibling.
    let dir_target = tmp.join("target_dir");
    fs::create_dir_all(&dir_target).unwrap();
    let err = write_summary_json(&dir_target, &first).unwrap_err();
    assert!(!err.to_string().is_empty());
    assert!(dir_target.is_dir());
    let leftover_tmp = fs::read_dir(&tmp)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .any(|name| name.starts_with(".target_dir.tmp-"));
    assert!(
        !leftover_tmp,
        "temp sibling should be cleaned up on failure"
    );

    // Empty path and root/no-file-name paths are rejected with the exact message.
    let err = write_summary_json(Path::new(""), &first).unwrap_err();
    assert!(
        err.to_string()
            .contains("--probe-summary-json path must name a file"),
        "{err}"
    );
    let err = write_summary_json(Path::new(std::path::MAIN_SEPARATOR_STR), &first).unwrap_err();
    assert!(
        err.to_string()
            .contains("--probe-summary-json path must name a file"),
        "{err}"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn write_summary_json_retries_on_temp_collision_without_touching_existing_files() {
    let tmp = std::env::temp_dir().join(format!(
        "nyxia-boot-summary-collision-test-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let target = tmp.join("out.json");
    let file_name = target.file_name().unwrap();
    let planted = temp_sibling_path(&target, file_name, 0);
    let planted_retry = temp_sibling_path(&target, file_name, 1);
    fs::write(&planted, b"pre-planted collision").unwrap();
    fs::write(&planted_retry, b"pre-planted retry collision").unwrap();

    let summary = sample_summary(
        BootStage::Map,
        BootProbeStatus::MapOk,
        None,
        Some("app.exe"),
    );
    write_summary_json(&target, &summary).unwrap();

    assert_eq!(fs::read(&planted).unwrap(), b"pre-planted collision");
    assert_eq!(
        fs::read(&planted_retry).unwrap(),
        b"pre-planted retry collision"
    );
    let written: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&target).unwrap()).unwrap();
    assert_eq!(written["status"], "MAP_OK");
    let planted_names: Vec<String> = [&planted, &planted_retry]
        .iter()
        .map(|path| path.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    let remaining_temp_names: Vec<String> = fs::read_dir(&tmp)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with(".out.json.tmp-"))
        .collect();
    assert_eq!(remaining_temp_names.len(), 2);
    assert!(
        remaining_temp_names
            .iter()
            .all(|name| planted_names.contains(name))
    );

    // Exhausting the bounded retry range fails closed without overwriting planted files.
    let exhausted_target = tmp.join("exhaust.json");
    let exhaust_name = exhausted_target.file_name().unwrap();
    for attempt in 0..MAX_TEMP_ATTEMPTS {
        let path = temp_sibling_path(&exhausted_target, exhaust_name, attempt);
        fs::write(&path, format!("planted-{attempt}")).unwrap();
    }
    let err = write_summary_json(&exhausted_target, &summary).unwrap_err();
    assert!(err.to_string().contains("after 32 attempts"), "{err}");
    assert!(!exhausted_target.exists());
    assert_eq!(
        fs::read(temp_sibling_path(&exhausted_target, exhaust_name, 0)).unwrap(),
        b"planted-0"
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[cfg(unix)]
#[test]
fn write_summary_json_does_not_follow_planted_temp_symlink() {
    use std::os::unix::fs::symlink;

    let tmp = std::env::temp_dir().join(format!(
        "nyxia-boot-summary-symlink-test-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let target = tmp.join("out.json");
    let victim = tmp.join("victim.txt");
    fs::write(&victim, b"victim original").unwrap();
    let planted = temp_sibling_path(&target, target.file_name().unwrap(), 0);
    symlink(&victim, &planted).unwrap();

    let summary = sample_summary(
        BootStage::Map,
        BootProbeStatus::MapOk,
        None,
        Some("app.exe"),
    );
    write_summary_json(&target, &summary).unwrap();

    assert_eq!(fs::read(&victim).unwrap(), b"victim original");
    assert!(
        fs::symlink_metadata(&planted)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    let written: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&target).unwrap()).unwrap();
    assert_eq!(written["status"], "MAP_OK");
    let planted_name = planted.file_name().unwrap().to_string_lossy().into_owned();
    let remaining_temp_names: Vec<String> = fs::read_dir(&tmp)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| name.starts_with(".out.json.tmp-"))
        .collect();
    assert_eq!(remaining_temp_names, vec![planted_name]);

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn d3d12_trace_env_assignment_is_pure() {
    assert_eq!(d3d12_trace_env_assignment(false), None);
    assert_eq!(
        d3d12_trace_env_assignment(true),
        Some(("NYXIA_TRACE_D3D12", "1"))
    );
    assert_eq!(D3D12_TRACE_ENV, "NYXIA_TRACE_D3D12");
}

#[test]
fn write_bytes_atomic_syncs_rejects_trailing_separators_and_cleans_up() {
    let tmp = std::env::temp_dir().join(format!(
        "nyxia-write-bytes-atomic-test-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();

    for bad in ["", "out/dir/", "out\\dir\\", "/"] {
        let err =
            write_bytes_atomic(Path::new(bad), b"abc", "--dump-first-frame", true).unwrap_err();
        assert!(
            err.to_string()
                .contains("--dump-first-frame path must name a file"),
            "for {bad:?}: {err}"
        );
    }

    let target = tmp.join("nested").join("payload.bin");
    write_bytes_atomic(&target, b"frame-bytes", "--dump-first-frame", true).unwrap();
    assert_eq!(fs::read(&target).unwrap(), b"frame-bytes");
    let parent = target.parent().unwrap();
    assert!(fs::read_dir(parent).unwrap().all(|entry| {
        !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".payload.bin.tmp-")
    }));

    let dir_target = tmp.join("existing_dir");
    fs::create_dir_all(&dir_target).unwrap();
    let err =
        write_bytes_atomic(&dir_target, b"frame-bytes", "--dump-first-frame", true).unwrap_err();
    assert!(!err.to_string().is_empty());
    assert!(dir_target.is_dir());
    assert!(fs::read_dir(&tmp).unwrap().all(|entry| {
        !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .starts_with(".existing_dir.tmp-")
    }));

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn apply_d3d12_trace_env_false_only_reads_presence() {
    let before = std::env::var_os(D3D12_TRACE_ENV).is_some();
    assert_eq!(apply_d3d12_trace_env(false), before);
    assert_eq!(std::env::var_os(D3D12_TRACE_ENV).is_some(), before);
}

#[test]
fn pipeline_cache_summary_json_is_backward_compatible_and_privacy_safe() {
    use gantry_host::vkhost::PipelineCacheRejectReason;

    // Omitted when `None` (backward compatibility).
    let without_cache = sample_summary(
        BootStage::Entry,
        BootProbeStatus::Exited,
        Some(0),
        Some("app.exe"),
    );
    let without_json = render_boot_summary_json(&without_cache).unwrap();
    let without_value: serde_json::Value = serde_json::from_str(&without_json).unwrap();
    assert!(without_value.get("pipeline_cache").is_none());
    let decoded_without: BootProbeSummary = serde_json::from_str(&without_json).unwrap();
    assert_eq!(decoded_without.pipeline_cache, None);

    // Present with warm accepted status; omits optional reject_reason / vk_result.
    let mut with_warm = without_cache.clone();
    with_warm.pipeline_cache = Some(PipelineCacheSummary::from_init_status(
        PipelineCacheInitStatus::Accepted {
            supplied_bytes: 4096,
            post_init_bytes: Some(4096),
            empty_baseline_bytes: Some(52),
        },
        PipelineCacheLoadOutcome::Loaded,
    ));
    let warm_json = render_boot_summary_json(&with_warm).unwrap();
    let warm_value: serde_json::Value = serde_json::from_str(&warm_json).unwrap();
    let pc = &warm_value["pipeline_cache"];
    assert_eq!(pc["status"], "accepted");
    assert_eq!(pc["load_outcome"], "loaded");
    assert_eq!(pc["supplied_bytes"], 4096);
    assert_eq!(pc["post_init_bytes"], 4096);
    assert_eq!(pc["empty_baseline_bytes"], 52);
    assert_eq!(pc["driver_retained_data"], true);
    assert_eq!(pc["replaced_with_empty"], false);
    assert!(pc.get("reject_reason").is_none());
    assert!(pc.get("vk_result").is_none());
    let decoded_warm: BootProbeSummary = serde_json::from_str(&warm_json).unwrap();
    assert_eq!(decoded_warm.pipeline_cache, with_warm.pipeline_cache);

    // Header rejection round-trips `reject_reason`.
    let mut with_header_reject = without_cache.clone();
    with_header_reject.pipeline_cache = Some(PipelineCacheSummary::from_init_status(
        PipelineCacheInitStatus::HeaderRejectedFallback {
            supplied_bytes: 16,
            reason: PipelineCacheRejectReason::UuidMismatch,
            post_init_bytes: Some(52),
        },
        PipelineCacheLoadOutcome::Loaded,
    ));
    let header_json = render_boot_summary_json(&with_header_reject).unwrap();
    let header_value: serde_json::Value = serde_json::from_str(&header_json).unwrap();
    assert_eq!(
        header_value["pipeline_cache"]["status"],
        "header_rejected_fallback"
    );
    assert_eq!(
        header_value["pipeline_cache"]["reject_reason"],
        "uuid_mismatch"
    );
    assert!(header_value["pipeline_cache"].get("vk_result").is_none());
    assert_eq!(header_value["pipeline_cache"]["replaced_with_empty"], true);
    let decoded_header: BootProbeSummary = serde_json::from_str(&header_json).unwrap();
    assert_eq!(
        decoded_header.pipeline_cache,
        with_header_reject.pipeline_cache
    );

    // Driver rejection round-trips `vk_result`.
    let mut with_driver_reject = without_cache;
    with_driver_reject.pipeline_cache = Some(PipelineCacheSummary::from_init_status(
        PipelineCacheInitStatus::DriverRejectedFallback {
            supplied_bytes: 2048,
            vk_result: -1,
            post_init_bytes: Some(52),
        },
        PipelineCacheLoadOutcome::Loaded,
    ));
    let driver_json = render_boot_summary_json(&with_driver_reject).unwrap();
    let driver_value: serde_json::Value = serde_json::from_str(&driver_json).unwrap();
    assert_eq!(
        driver_value["pipeline_cache"]["status"],
        "driver_rejected_fallback"
    );
    assert_eq!(driver_value["pipeline_cache"]["vk_result"], -1);
    assert!(
        driver_value["pipeline_cache"]
            .get("reject_reason")
            .is_none()
    );
    let decoded_driver: BootProbeSummary = serde_json::from_str(&driver_json).unwrap();
    assert_eq!(
        decoded_driver.pipeline_cache,
        with_driver_reject.pipeline_cache
    );

    // Verify no host path leakage in serialized JSON.
    let host_temp_dir = std::env::temp_dir().to_string_lossy().to_string();
    for json in [&warm_json, &header_json, &driver_json] {
        assert!(!json.contains(&host_temp_dir));
        assert!(!json.contains("vk_pipeline_cache.bin"));
    }
}

#[test]
fn shader_cache_summary_json_is_backward_compatible_and_privacy_safe() {
    let without = sample_summary(BootStage::Entry, BootProbeStatus::Exited, Some(0), None);
    let without_value = serde_json::to_value(&without).expect("serialize without");
    assert!(without_value.get("shader_cache").is_none());
    let decoded_without: BootProbeSummary =
        serde_json::from_value(without_value).expect("deserialize without");
    assert_eq!(decoded_without.shader_cache, None);

    let mut with_sc = sample_summary(BootStage::Entry, BootProbeStatus::Exited, Some(0), None);
    let load = nyxia_d3d12::ShaderDiskCacheLoadOutcome {
        status: nyxia_d3d12::ShaderDiskCacheLoadStatus::Loaded,
        loaded_compiled: 4,
        loaded_exceeded_budget: 1,
        loaded_failed: 2,
        loaded_by_bucket: [1, 0, 2, 1, 3],
        dropped_by_bucket: [0, 0, 1, 0, 0],
        file_bytes: 1024,
    };
    let stats = nyxia_d3d12::ShaderCacheStats {
        loaded_compiled: 4,
        loaded_exceeded_budget: 1,
        loaded_failed: 2,
        hits: 10,
        misses: 3,
        negative_hits: 2,
        budget_hits: 1,
        entries: 10,
        dirty: false,
        in_memory_compressed_bytes: 0,
        in_memory_uncompressed_bytes: 0,
    };
    let save = nyxia_d3d12::ShaderDiskCacheSaveOutcome {
        saved: true,
        saved_entries: 10,
        saved_bytes: 2048,
        truncated_at_cap: false,
    };
    with_sc.shader_cache = Some(ShaderCacheSummary::from_outcomes(load, stats, Some(save)));
    let sc_json = serde_json::to_string(&with_sc).expect("serialize with shader_cache");
    let sc_value: serde_json::Value = serde_json::from_str(&sc_json).expect("parse");
    let sc = &sc_value["shader_cache"];
    assert_eq!(sc["load_outcome"], "loaded");
    assert_eq!(sc["loaded_compiled"], 4);
    assert_eq!(sc["loaded_exceeded_budget"], 1);
    assert_eq!(sc["loaded_failed"], 2);
    assert_eq!(sc["loaded_by_bucket"], serde_json::json!([1, 0, 2, 1, 3]));
    assert_eq!(sc["dropped_by_bucket"], serde_json::json!([0, 0, 1, 0, 0]));
    assert_eq!(sc["hits"], 10);
    assert_eq!(sc["misses"], 3);
    assert_eq!(sc["negative_hits"], 2);
    assert_eq!(sc["budget_hits"], 1);
    assert_eq!(sc["saved"], true);
    assert_eq!(sc["saved_entries"], 10);
    assert_eq!(sc["saved_bytes"], 2048);
    assert!(!sc_json.contains(".spvcache"));
    let decoded: BootProbeSummary =
        serde_json::from_str(&sc_json).expect("round-trip shader_cache summary");
    assert_eq!(decoded.shader_cache, with_sc.shader_cache);

    // Pre-v5 summary JSON without per-bucket arrays still deserializes cleanly.
    let mut legacy_value = sc_value.clone();
    legacy_value["shader_cache"]
        .as_object_mut()
        .expect("shader_cache object")
        .remove("loaded_by_bucket");
    legacy_value["shader_cache"]
        .as_object_mut()
        .expect("shader_cache object")
        .remove("dropped_by_bucket");
    let legacy_decoded: BootProbeSummary =
        serde_json::from_value(legacy_value).expect("deserialize legacy shader_cache summary");
    let legacy_sc = legacy_decoded.shader_cache.expect("shader_cache present");
    assert_eq!(legacy_sc.loaded_by_bucket, [0; 5]);
    assert_eq!(legacy_sc.dropped_by_bucket, [0; 5]);
}

#[test]
fn vk_pipeline_feedback_summary_json_is_backward_compatible_and_privacy_safe() {
    let without = sample_summary(BootStage::Entry, BootProbeStatus::Exited, Some(0), None);
    let without_value = serde_json::to_value(&without).expect("serialize without");
    assert!(without_value.get("vk_pipeline_feedback").is_none());
    let decoded_without: BootProbeSummary =
        serde_json::from_value(without_value).expect("deserialize without");
    assert_eq!(decoded_without.vk_pipeline_feedback, None);

    // Old JSON omitting `vk_pipeline_feedback` deserializes cleanly to defaults.
    let legacy_json = r#"{
  "schema_version": 1,
  "stage": "entry",
  "status": "EXITED",
  "exit_code": 0,
  "timeout_ms": 5000,
  "elapsed_ms": 17,
  "entry": "app.exe",
  "gpu_runtime": "vulkan_1_3",
  "faults": { "host_fault_logs": 0, "guest_faults": 0, "guest_breakpoints": 0 },
  "hle": { "trace_requested": false, "recent_calls_retained": 0 },
  "d3d12": { "trace_enabled": false }
}"#;
    let legacy: BootProbeSummary = serde_json::from_str(legacy_json).expect("deserialize legacy");
    assert_eq!(legacy.vk_pipeline_feedback, None);

    let metrics = gantry_host::vkhost::PipelineMetricsSnapshot {
        physical_mesh_ok: 11,
        physical_mesh_err: 2,
        vk_create_mesh_pipelines_ns: 33_000,
        feedback_valid_graphics: 44,
        feedback_valid_mesh: 13,
        feedback_valid_compute: 55,
        feedback_cache_hit_graphics: 30,
        feedback_cache_hit_mesh: 9,
        feedback_cache_hit_compute: 40,
        feedback_cache_miss_graphics: 14,
        feedback_cache_miss_mesh: 4,
        feedback_cache_miss_compute: 15,
        feedback_base_accel_count: 6,
        feedback_duration_ns_graphics: 120_000,
        feedback_duration_ns_mesh: 29_000,
        feedback_duration_ns_compute: 80_000,
        vk_create_in_flight_graphics: 1,
        vk_create_in_flight_mesh: 2,
        vk_create_in_flight_compute: 3,
        vk_create_in_flight_total: 6,
        vk_create_peak_in_flight_graphics: 4,
        vk_create_peak_in_flight_mesh: 5,
        vk_create_peak_in_flight_compute: 7,
        vk_create_peak_in_flight_total: 9,
        vk_create_overlapping_calls_graphics: 10,
        vk_create_overlapping_calls_mesh: 11,
        vk_create_overlapping_calls_compute: 12,
        vk_create_overlapping_calls_total: 15,
        vk_create_max_ns_graphics: 250_000,
        vk_create_max_ns_mesh: 175_000,
        vk_create_max_ns_compute: 95_000,
        vk_create_duration_hist_graphics: [1, 2, 3, 4, 5, 6, 7],
        vk_create_duration_hist_mesh: [7, 6, 5, 4, 3, 2, 1],
        vk_create_duration_hist_compute: [2, 4, 6, 8, 10, 12, 14],
        ..Default::default()
    };
    let mut with_fb = without;
    with_fb.vk_pipeline_feedback = Some(VkPipelineFeedbackSummary::from_metrics(metrics));
    let fb_json = render_boot_summary_json(&with_fb).expect("serialize with feedback");
    let fb_value: serde_json::Value = serde_json::from_str(&fb_json).expect("parse");
    let fb = &fb_value["vk_pipeline_feedback"];
    assert_eq!(fb["physical_mesh_ok"], 11);
    assert_eq!(fb["physical_mesh_err"], 2);
    assert_eq!(fb["vk_create_mesh_pipelines_ns"], 33_000);
    assert_eq!(fb["feedback_valid_graphics"], 44);
    assert_eq!(fb["feedback_valid_mesh"], 13);
    assert_eq!(fb["feedback_valid_compute"], 55);
    assert_eq!(fb["feedback_cache_hit_graphics"], 30);
    assert_eq!(fb["feedback_cache_hit_mesh"], 9);
    assert_eq!(fb["feedback_cache_hit_compute"], 40);
    assert_eq!(fb["feedback_cache_miss_graphics"], 14);
    assert_eq!(fb["feedback_cache_miss_mesh"], 4);
    assert_eq!(fb["feedback_cache_miss_compute"], 15);
    assert_eq!(fb["feedback_base_accel_count"], 6);
    assert_eq!(fb["feedback_duration_ns_graphics"], 120_000);
    assert_eq!(fb["feedback_duration_ns_mesh"], 29_000);
    assert_eq!(fb["feedback_duration_ns_compute"], 80_000);
    assert_eq!(fb["vk_create_in_flight_graphics"], 1);
    assert_eq!(fb["vk_create_in_flight_mesh"], 2);
    assert_eq!(fb["vk_create_in_flight_compute"], 3);
    assert_eq!(fb["vk_create_in_flight_total"], 6);
    assert_eq!(fb["vk_create_peak_in_flight_graphics"], 4);
    assert_eq!(fb["vk_create_peak_in_flight_mesh"], 5);
    assert_eq!(fb["vk_create_peak_in_flight_compute"], 7);
    assert_eq!(fb["vk_create_peak_in_flight_total"], 9);
    assert_eq!(fb["vk_create_overlapping_calls_graphics"], 10);
    assert_eq!(fb["vk_create_overlapping_calls_mesh"], 11);
    assert_eq!(fb["vk_create_overlapping_calls_compute"], 12);
    assert_eq!(fb["vk_create_overlapping_calls_total"], 15);
    assert_eq!(fb["vk_create_max_ns_graphics"], 250_000);
    assert_eq!(fb["vk_create_max_ns_mesh"], 175_000);
    assert_eq!(fb["vk_create_max_ns_compute"], 95_000);
    assert_eq!(
        fb["vk_create_duration_hist_graphics"],
        serde_json::json!([1, 2, 3, 4, 5, 6, 7])
    );
    assert_eq!(
        fb["vk_create_duration_hist_mesh"],
        serde_json::json!([7, 6, 5, 4, 3, 2, 1])
    );
    assert_eq!(
        fb["vk_create_duration_hist_compute"],
        serde_json::json!([2, 4, 6, 8, 10, 12, 14])
    );
    assert_eq!(
        sorted_object_keys(fb),
        vec![
            "feedback_base_accel_count",
            "feedback_cache_hit_compute",
            "feedback_cache_hit_graphics",
            "feedback_cache_hit_mesh",
            "feedback_cache_miss_compute",
            "feedback_cache_miss_graphics",
            "feedback_cache_miss_mesh",
            "feedback_duration_ns_compute",
            "feedback_duration_ns_graphics",
            "feedback_duration_ns_mesh",
            "feedback_valid_compute",
            "feedback_valid_graphics",
            "feedback_valid_mesh",
            "physical_mesh_err",
            "physical_mesh_ok",
            "vk_create_duration_hist_compute",
            "vk_create_duration_hist_graphics",
            "vk_create_duration_hist_mesh",
            "vk_create_in_flight_compute",
            "vk_create_in_flight_graphics",
            "vk_create_in_flight_mesh",
            "vk_create_in_flight_total",
            "vk_create_max_ns_compute",
            "vk_create_max_ns_graphics",
            "vk_create_max_ns_mesh",
            "vk_create_mesh_pipelines_ns",
            "vk_create_overlapping_calls_compute",
            "vk_create_overlapping_calls_graphics",
            "vk_create_overlapping_calls_mesh",
            "vk_create_overlapping_calls_total",
            "vk_create_peak_in_flight_compute",
            "vk_create_peak_in_flight_graphics",
            "vk_create_peak_in_flight_mesh",
            "vk_create_peak_in_flight_total",
        ]
    );
    let decoded: BootProbeSummary =
        serde_json::from_str(&fb_json).expect("round-trip vk_pipeline_feedback");
    assert_eq!(decoded.vk_pipeline_feedback, with_fb.vk_pipeline_feedback);

    // Legacy JSON containing `vk_pipeline_feedback` without the concurrency/histogram fields
    // deserializes cleanly with zeros via `#[serde(default)]`.
    let legacy_fb_json = r#"{
  "schema_version": 1,
  "stage": "entry",
  "status": "EXITED",
  "exit_code": 0,
  "timeout_ms": 5000,
  "elapsed_ms": 17,
  "entry": "app.exe",
  "gpu_runtime": "vulkan_1_3",
  "faults": { "host_fault_logs": 0, "guest_faults": 0, "guest_breakpoints": 0 },
  "hle": { "trace_requested": false, "recent_calls_retained": 0 },
  "d3d12": { "trace_enabled": false },
  "vk_pipeline_feedback": {
    "physical_mesh_ok": 3,
    "physical_mesh_err": 1,
    "vk_create_mesh_pipelines_ns": 9000,
    "feedback_valid_graphics": 2,
    "feedback_valid_mesh": 3,
    "feedback_valid_compute": 4,
    "feedback_cache_hit_graphics": 1,
    "feedback_cache_hit_mesh": 2,
    "feedback_cache_hit_compute": 3,
    "feedback_cache_miss_graphics": 1,
    "feedback_cache_miss_mesh": 1,
    "feedback_cache_miss_compute": 1,
    "feedback_base_accel_count": 0,
    "feedback_duration_ns_graphics": 5000,
    "feedback_duration_ns_mesh": 6000,
    "feedback_duration_ns_compute": 7000
  }
}"#;
    let legacy_fb: BootProbeSummary =
        serde_json::from_str(legacy_fb_json).expect("deserialize legacy vk_pipeline_feedback");
    assert_eq!(
        legacy_fb.vk_pipeline_feedback,
        Some(VkPipelineFeedbackSummary {
            physical_mesh_ok: 3,
            physical_mesh_err: 1,
            vk_create_mesh_pipelines_ns: 9_000,
            feedback_valid_graphics: 2,
            feedback_valid_mesh: 3,
            feedback_valid_compute: 4,
            feedback_cache_hit_graphics: 1,
            feedback_cache_hit_mesh: 2,
            feedback_cache_hit_compute: 3,
            feedback_cache_miss_graphics: 1,
            feedback_cache_miss_mesh: 1,
            feedback_cache_miss_compute: 1,
            feedback_base_accel_count: 0,
            feedback_duration_ns_graphics: 5_000,
            feedback_duration_ns_mesh: 6_000,
            feedback_duration_ns_compute: 7_000,
            ..Default::default()
        })
    );
}

#[test]
fn time_to_first_3d_tracker_captures_ordered_milestones_deltas_and_host_commit() {
    let t0 = std::time::Instant::now();
    let tracker = TimeToFirst3dTracker::new(t0, Some(100_000));

    // Before any milestone fires, all timings and derived deltas are None while start commit is set.
    let initial = tracker.snapshot();
    assert_eq!(initial.startup_barrier_end_ms, None);
    assert_eq!(initial.first_presented_frame_ms, None);
    assert_eq!(initial.first_frame_with_draws_or_dispatches_ms, None);
    assert_eq!(initial.first_nonblack_frame_ms, None);
    assert_eq!(initial.startup_to_first_present_ms, None);
    assert_eq!(initial.startup_to_first_3d_ms, None);
    assert_eq!(initial.first_present_to_first_3d_ms, None);
    assert_eq!(initial.startup_to_first_nonblack_ms, None);
    assert_eq!(initial.session_start_host_commit_bytes, Some(100_000));
    assert_eq!(initial.host_commit_delta_startup_bytes, None);

    // Record ordered boundaries + verify first-write-wins idempotence.
    tracker.record_startup_barrier_end(t0 + std::time::Duration::from_millis(120), Some(150_000));
    tracker.record_startup_barrier_end(t0 + std::time::Duration::from_millis(999), Some(999_999));

    tracker.record_first_presented_frame(t0 + std::time::Duration::from_millis(200), Some(140_000));
    tracker.record_first_presented_frame(t0 + std::time::Duration::from_millis(999), Some(999_999));

    tracker.record_first_frame_with_draws_or_dispatches(
        t0 + std::time::Duration::from_millis(350),
        Some(260_000),
    );
    tracker.record_first_frame_with_draws_or_dispatches(
        t0 + std::time::Duration::from_millis(999),
        Some(999_999),
    );

    tracker.record_first_nonblack_frame(t0 + std::time::Duration::from_millis(410), Some(280_000));
    tracker.record_first_nonblack_frame(t0 + std::time::Duration::from_millis(999), Some(999_999));

    let snap = tracker.snapshot();
    assert_eq!(snap.startup_barrier_end_ms, Some(120));
    assert_eq!(snap.first_presented_frame_ms, Some(200));
    assert_eq!(snap.first_frame_with_draws_or_dispatches_ms, Some(350));
    assert_eq!(snap.first_nonblack_frame_ms, Some(410));

    assert_eq!(snap.startup_to_first_present_ms, Some(80));
    assert_eq!(snap.startup_to_first_3d_ms, Some(230));
    assert_eq!(snap.first_present_to_first_3d_ms, Some(150));
    assert_eq!(snap.startup_to_first_nonblack_ms, Some(290));

    assert_eq!(snap.session_start_host_commit_bytes, Some(100_000));
    assert_eq!(snap.startup_barrier_end_host_commit_bytes, Some(150_000));
    assert_eq!(snap.first_presented_frame_host_commit_bytes, Some(140_000));
    assert_eq!(
        snap.first_frame_with_draws_or_dispatches_host_commit_bytes,
        Some(260_000)
    );
    assert_eq!(snap.first_nonblack_frame_host_commit_bytes, Some(280_000));

    assert_eq!(snap.host_commit_delta_startup_bytes, Some(50_000));
    assert_eq!(snap.host_commit_delta_first_present_bytes, Some(40_000));
    assert_eq!(snap.host_commit_delta_first_3d_bytes, Some(160_000));
    assert_eq!(snap.host_commit_delta_first_nonblack_bytes, Some(180_000));
}

#[test]
fn time_to_first_3d_and_phase_timers_json_roundtrip_and_backward_compatibility() {
    let without = sample_summary(BootStage::Entry, BootProbeStatus::Exited, Some(0), None);
    let without_value = serde_json::to_value(&without).expect("serialize without");
    assert!(without_value.get("time_to_first_3d").is_none());
    assert!(without_value.get("phase_timers").is_none());
    let decoded_without: BootProbeSummary =
        serde_json::from_value(without_value).expect("deserialize without");
    assert_eq!(decoded_without.time_to_first_3d, None);
    assert_eq!(decoded_without.phase_timers, None);

    // Legacy JSON lacking both additive fields deserializes cleanly to None.
    let legacy_json = r#"{
  "schema_version": 1,
  "stage": "entry",
  "status": "EXITED",
  "exit_code": 0,
  "timeout_ms": 5000,
  "elapsed_ms": 17,
  "entry": "app.exe",
  "gpu_runtime": "vulkan_1_3",
  "faults": { "host_fault_logs": 0, "guest_faults": 0, "guest_breakpoints": 0 },
  "hle": { "trace_requested": false, "recent_calls_retained": 0 },
  "d3d12": { "trace_enabled": false }
}"#;
    let legacy: BootProbeSummary = serde_json::from_str(legacy_json).expect("deserialize legacy");
    assert_eq!(legacy.time_to_first_3d, None);
    assert_eq!(legacy.phase_timers, None);

    let ds_snap = nyxia_hle::dstorage::DStoragePhaseTimersSnapshot {
        submit_segment: nyxia_hle::dstorage::DStoragePhaseTimerSnapshot {
            count: 3,
            total_us: 1_250,
            max_us: 600,
        },
        decompress_zlib: nyxia_hle::dstorage::DStoragePhaseTimerSnapshot {
            count: 2,
            total_us: 400,
            max_us: 250,
        },
        decompress_bcpack: nyxia_hle::dstorage::DStoragePhaseTimerSnapshot {
            count: 1,
            total_us: 320,
            max_us: 320,
        },
        peak_queue_depth: 12,
        submit_to_completion: nyxia_hle::dstorage::DStoragePhaseTimerSnapshot {
            count: 2,
            total_us: 1_500,
            max_us: 900,
        },
    };
    let d3d12_snap = nyxia_d3d12::trace::D3d12PhaseTimersSnapshot {
        spvcache_load: nyxia_d3d12::trace::D3d12PhaseTimerSnapshot {
            count: 1,
            total_us: 4_200,
            max_us: 4_200,
        },
        vk_pipeline_cache_init: nyxia_d3d12::trace::D3d12PhaseTimerSnapshot {
            count: 1,
            total_us: 8_100,
            max_us: 8_100,
        },
        guest_pso_create: nyxia_d3d12::trace::D3d12PhaseTimerSnapshot {
            count: 5,
            total_us: 15_000,
            max_us: 6_000,
        },
        guest_pso_create_by_stage: [
            nyxia_d3d12::trace::D3d12PhaseTimerSnapshot {
                count: 2,
                total_us: 7_000,
                max_us: 4_000,
            },
            nyxia_d3d12::trace::D3d12PhaseTimerSnapshot {
                count: 1,
                total_us: 6_000,
                max_us: 6_000,
            },
            nyxia_d3d12::trace::D3d12PhaseTimerSnapshot {
                count: 2,
                total_us: 2_000,
                max_us: 1_200,
            },
        ],
        queue_submit: nyxia_d3d12::trace::D3d12PhaseTimerSnapshot {
            count: 9,
            total_us: 1_800,
            max_us: 500,
        },
    };

    let mut with_both = without;
    with_both.time_to_first_3d = Some(TimeToFirst3dSummary {
        startup_barrier_end_ms: Some(100),
        first_presented_frame_ms: Some(250),
        first_frame_with_draws_or_dispatches_ms: Some(400),
        first_nonblack_frame_ms: None,
        startup_to_first_present_ms: Some(150),
        startup_to_first_3d_ms: Some(300),
        first_present_to_first_3d_ms: Some(150),
        startup_to_first_nonblack_ms: None,
        session_start_host_commit_bytes: Some(50_000),
        startup_barrier_end_host_commit_bytes: Some(75_000),
        first_presented_frame_host_commit_bytes: Some(90_000),
        first_frame_with_draws_or_dispatches_host_commit_bytes: Some(120_000),
        first_nonblack_frame_host_commit_bytes: None,
        host_commit_delta_startup_bytes: Some(25_000),
        host_commit_delta_first_present_bytes: Some(40_000),
        host_commit_delta_first_3d_bytes: Some(70_000),
        host_commit_delta_first_nonblack_bytes: None,
    });
    with_both.phase_timers = Some(PhaseTimersSummary::from_snapshots(ds_snap, d3d12_snap));

    let json = render_boot_summary_json(&with_both).expect("serialize with timeline + timers");
    let value: serde_json::Value = serde_json::from_str(&json).expect("parse json");

    assert_eq!(value["time_to_first_3d"]["startup_barrier_end_ms"], 100);
    assert_eq!(value["time_to_first_3d"]["first_presented_frame_ms"], 250);
    assert_eq!(
        value["time_to_first_3d"]["first_frame_with_draws_or_dispatches_ms"],
        400
    );
    assert!(value["time_to_first_3d"]["first_nonblack_frame_ms"].is_null());
    assert_eq!(value["time_to_first_3d"]["startup_to_first_3d_ms"], 300);
    assert_eq!(
        value["time_to_first_3d"]["host_commit_delta_first_3d_bytes"],
        70_000
    );

    assert_eq!(
        value["phase_timers"]["dstorage"]["submit_segment"]["total_us"],
        1_250
    );
    assert_eq!(
        value["phase_timers"]["dstorage"]["decompress"]["zlib"]["max_us"],
        250
    );
    assert_eq!(
        value["phase_timers"]["dstorage"]["decompress"]["bcpack"]["count"],
        1
    );
    assert_eq!(value["phase_timers"]["dstorage"]["peak_queue_depth"], 12);
    assert_eq!(
        value["phase_timers"]["dstorage"]["submit_to_completion"]["max_us"],
        900
    );

    assert_eq!(
        value["phase_timers"]["d3d12"]["spvcache_load"]["total_us"],
        4_200
    );
    assert_eq!(
        value["phase_timers"]["d3d12"]["vk_pipeline_cache_init"]["total_us"],
        8_100
    );
    assert_eq!(
        value["phase_timers"]["d3d12"]["guest_pso_create"]["max_us"],
        6_000
    );
    assert_eq!(
        value["phase_timers"]["d3d12"]["guest_pso_create_by_stage"]["mesh"]["total_us"],
        6_000
    );
    assert_eq!(
        value["phase_timers"]["d3d12"]["queue_submit"]["max_us"],
        500
    );

    let decoded: BootProbeSummary =
        serde_json::from_str(&json).expect("round-trip time_to_first_3d + phase_timers");
    assert_eq!(decoded.time_to_first_3d, with_both.time_to_first_3d);
    assert_eq!(decoded.phase_timers, with_both.phase_timers);
}

#[test]
fn rt_stage_gate_and_timestamps_summary_serde_defaults_and_roundtrip() {
    // 1. Default summary omits `rt_timestamps` and defaults `rt_stage_gated_dispatches_skipped` to 0.
    let base = sample_summary(
        BootStage::Entry,
        BootProbeStatus::Exited,
        Some(0),
        Some("app.exe"),
    );
    let base_json = render_boot_summary_json(&base).expect("serialize base");
    let base_val: serde_json::Value = serde_json::from_str(&base_json).expect("parse base");
    assert!(base_val.get("rt_timestamps").is_none());
    assert_eq!(
        base_val["gpu_milestones"]["rt_stage_gated_dispatches_skipped"],
        0
    );

    // 2. Legacy JSON missing both new fields deserializes cleanly via `#[serde(default)]`.
    let mut legacy_val = base_val.clone();
    legacy_val["gpu_milestones"]
        .as_object_mut()
        .unwrap()
        .remove("rt_stage_gated_dispatches_skipped");
    let legacy_decoded: BootProbeSummary =
        serde_json::from_value(legacy_val).expect("legacy JSON without RT fields must deserialize");
    assert_eq!(
        legacy_decoded
            .gpu_milestones
            .rt_stage_gated_dispatches_skipped,
        0
    );
    assert!(legacy_decoded.rt_timestamps.is_none());

    // 3. Populated RT stage-gate milestone + RT timestamps summary round-trips losslessly.
    let mut populated = base;
    populated.gpu_milestones.rt_stage_gated_dispatches_skipped = 7;
    populated.rt_timestamps = Some(RtTimestampsSummary {
        builder_dispatches: 3,
        builder_gpu_ms_total: 1.75,
        builder_gpu_ms_max: 0.9,
        builder_p50_us: 400.0,
        builder_p95_us: 750.0,
        builder_p99_us: 890.0,
        traversal_dispatches: 5,
        traversal_gpu_ms_total: 6.25,
        traversal_gpu_ms_max: 2.1,
        traversal_p50_us: 900.0,
        traversal_p95_us: 1800.0,
        traversal_p99_us: 2050.0,
        dropped_samples: 1,
        top_psos: vec![
            RtTimestampPsoSummary {
                pso_hash: "bbbb444455556666".to_string(),
                kind: "rt_bvh_traversal".to_string(),
                dispatches: 5,
                gpu_ms_total: 6.25,
                gpu_ms_max: 2.1,
            },
            RtTimestampPsoSummary {
                pso_hash: "aaaa111122223333".to_string(),
                kind: "rt_va_builder".to_string(),
                dispatches: 3,
                gpu_ms_total: 1.75,
                gpu_ms_max: 0.9,
            },
        ],
    });
    let pop_json = render_boot_summary_json(&populated).expect("serialize populated");
    let pop_val: serde_json::Value = serde_json::from_str(&pop_json).expect("parse populated");
    assert_eq!(
        pop_val["gpu_milestones"]["rt_stage_gated_dispatches_skipped"],
        7
    );
    assert_eq!(pop_val["rt_timestamps"]["builder_dispatches"], 3);
    assert_eq!(pop_val["rt_timestamps"]["traversal_dispatches"], 5);
    assert_eq!(pop_val["rt_timestamps"]["dropped_samples"], 1);
    assert_eq!(
        pop_val["rt_timestamps"]["top_psos"][0]["kind"],
        "rt_bvh_traversal"
    );
    assert_eq!(
        pop_val["rt_timestamps"]["top_psos"][1]["kind"],
        "rt_va_builder"
    );

    let roundtrip: BootProbeSummary =
        serde_json::from_str(&pop_json).expect("round-trip populated RT summary");
    assert_eq!(roundtrip, populated);
}

#[test]
fn frame_time_stats_json_roundtrip_legacy_decode_and_frame_sink_attach() {
    use std::sync::Arc;

    let base = sample_summary(
        BootStage::Entry,
        BootProbeStatus::Exited,
        Some(0),
        Some("bin/app.exe"),
    );
    let base_json = render_boot_summary_json(&base).expect("serialize base");
    let base_val: serde_json::Value = serde_json::from_str(&base_json).expect("parse base");
    assert_eq!(base_val["schema_version"], BOOT_SUMMARY_SCHEMA_VERSION);
    assert!(base_val.get("frame_time_stats").is_none());

    // Legacy schema without `frame_time_stats` decodes cleanly to `None`.
    let legacy: BootProbeSummary =
        serde_json::from_str(&base_json).expect("deserialize legacy without frame_time_stats");
    assert_eq!(legacy.frame_time_stats, None);

    // Populated `frame_time_stats` preserves exact schema shape and round-trips cleanly.
    let mut populated = base;
    populated.frame_time_stats = Some(FrameTimeStatsSummary {
        warmup_frames: FRAME_TIME_WARMUP_INTERVALS,
        streaming: FrameTimeBucketSummary {
            count: 60,
            p50_ms: 16.5,
            p95_ms: 33.25,
            p99_ms: 50.0,
            max_ms: 66.75,
        },
        steady_state: FrameTimeBucketSummary {
            count: 120,
            p50_ms: 8.25,
            p95_ms: 16.0,
            p99_ms: 17.5,
            max_ms: 21.0,
        },
        peak_host_commit_bytes: Some(512_000_000),
    });
    let pop_json = render_boot_summary_json(&populated).expect("serialize populated");
    let pop_val: serde_json::Value = serde_json::from_str(&pop_json).expect("parse populated");
    assert_eq!(pop_val["schema_version"], 1);
    assert_eq!(pop_val["frame_time_stats"]["warmup_frames"], 60);
    assert_eq!(pop_val["frame_time_stats"]["streaming"]["count"], 60);
    assert_eq!(pop_val["frame_time_stats"]["streaming"]["p50_ms"], 16.5);
    assert_eq!(pop_val["frame_time_stats"]["streaming"]["p95_ms"], 33.25);
    assert_eq!(pop_val["frame_time_stats"]["streaming"]["p99_ms"], 50.0);
    assert_eq!(pop_val["frame_time_stats"]["streaming"]["max_ms"], 66.75);
    assert_eq!(pop_val["frame_time_stats"]["steady_state"]["count"], 120);
    assert_eq!(pop_val["frame_time_stats"]["steady_state"]["p50_ms"], 8.25);
    assert_eq!(pop_val["frame_time_stats"]["steady_state"]["p95_ms"], 16.0);
    assert_eq!(pop_val["frame_time_stats"]["steady_state"]["p99_ms"], 17.5);
    assert_eq!(pop_val["frame_time_stats"]["steady_state"]["max_ms"], 21.0);
    assert_eq!(
        pop_val["frame_time_stats"]["peak_host_commit_bytes"],
        512_000_000
    );
    let decoded: BootProbeSummary =
        serde_json::from_str(&pop_json).expect("round-trip frame_time_stats");
    assert_eq!(decoded, populated);

    // End-to-end `FrameSink` attachment covers both zero-readback and readback paths.
    let sink = nyxia_d3d12::FrameSink::new();
    let tracker = Arc::new(FrameTimeStatsTracker::with_params(2, 16));
    tracker.attach_to_frame_sink(&sink);
    sink.advance_without_readback();
    sink.publish(nyxia_d3d12::PresentedFrame {
        width: 1,
        height: 1,
        rgba8: vec![0, 0, 0, 255],
        frame_index: 1,
        elapsed_ms: 1.0,
    });
    sink.advance_without_readback();
    sink.advance_without_readback();
    let snap = tracker.snapshot();
    assert_eq!(snap.warmup_frames, 2);
    assert_eq!(snap.streaming.count, 2);
    assert_eq!(snap.steady_state.count, 1);
}

#[test]
fn bvh_telemetry_summary_round_trip_and_legacy_decode() {
    let base = sample_summary(
        BootStage::Entry,
        BootProbeStatus::Exited,
        Some(0),
        Some("bin/app.exe"),
    );
    let json = render_boot_summary_json(&base).expect("serialize base");
    let val: serde_json::Value = serde_json::from_str(&json).expect("parse base");
    assert_eq!(val["schema_version"], 1);
    assert!(val.get("bvh_telemetry").is_none());

    // Legacy decode with `bvh_telemetry` absent yields `None`.
    let legacy: BootProbeSummary = serde_json::from_str(&json).expect("decode legacy");
    assert_eq!(legacy.bvh_telemetry, None);

    let mut populated = base.clone();
    let mut bvh_snap = nyxia_d3d12::BvhTelemetrySnapshot {
        box16_tests: 12,
        box32_tests: 34,
        tri_tests: 56,
        tri_hits: 7,
        box_hits: 18,
        invalid_nodes: 2,
        tri_bad_or_degenerate: 5,
        translate_invalid_nodes: 1,
        box_inverted_bounds_rejected: 9,
        box_hit_child_box: 10,
        box_hit_child_tri: 11,
        box_hit_child_instance: 13,
        box_hit_child_other: 14,
        box_nan_bounds_rejected: 15,
        box_ray_bad_rejected: 16,
        box_miss_slab: 17,
        fva_all_read_misses: 20,
        fva_wp_dropped_writes: 3,
        fva_write_misses_unmapped: 4,
        fva_null_read_misses: 12,
        ..Default::default()
    };
    bvh_snap.fva_miss_sample_count = 1;
    bvh_snap.fva_miss_samples[0] = nyxia_d3d12::FvaMissSample {
        guest_va: 0x0000_0001_0020_0040,
        kind: nyxia_d3d12::FVA_MISS_KIND_WP_DROPPED_WRITE,
        access_bytes: 4,
    };
    populated.bvh_telemetry = Some(BvhTelemetrySummary::from_snapshot(bvh_snap));
    let pop_json = render_boot_summary_json(&populated).expect("serialize populated");
    let pop_val: serde_json::Value = serde_json::from_str(&pop_json).expect("parse populated");
    assert_eq!(pop_val["schema_version"], 1);
    assert_eq!(pop_val["bvh_telemetry"]["box16_tests"], 12);
    assert_eq!(pop_val["bvh_telemetry"]["box32_tests"], 34);
    assert_eq!(pop_val["bvh_telemetry"]["tri_tests"], 56);
    assert_eq!(pop_val["bvh_telemetry"]["tri_hits"], 7);
    assert_eq!(pop_val["bvh_telemetry"]["box_hits"], 18);
    assert_eq!(pop_val["bvh_telemetry"]["invalid_nodes"], 2);
    assert_eq!(pop_val["bvh_telemetry"]["tri_bad_or_degenerate"], 5);
    assert_eq!(pop_val["bvh_telemetry"]["translate_invalid_nodes"], 1);
    assert_eq!(pop_val["bvh_telemetry"]["box_inverted_bounds_rejected"], 9);
    assert_eq!(pop_val["bvh_telemetry"]["box_hit_child_box"], 10);
    assert_eq!(pop_val["bvh_telemetry"]["box_hit_child_tri"], 11);
    assert_eq!(pop_val["bvh_telemetry"]["box_hit_child_instance"], 13);
    assert_eq!(pop_val["bvh_telemetry"]["box_hit_child_other"], 14);
    assert_eq!(pop_val["bvh_telemetry"]["box_nan_bounds_rejected"], 15);
    assert_eq!(pop_val["bvh_telemetry"]["box_ray_bad_rejected"], 16);
    assert_eq!(pop_val["bvh_telemetry"]["box_miss_slab"], 17);
    assert_eq!(pop_val["bvh_telemetry"]["fva_all_read_misses"], 20);
    assert_eq!(pop_val["bvh_telemetry"]["fva_null_read_misses"], 12);
    assert_eq!(pop_val["bvh_telemetry"]["fva_nonzero_read_misses"], 8);
    assert_eq!(pop_val["bvh_telemetry"]["fva_read_misses_non_bvh"], 19);
    assert_eq!(pop_val["bvh_telemetry"]["fva_wp_dropped_writes"], 3);
    assert_eq!(pop_val["bvh_telemetry"]["fva_write_misses_unmapped"], 4);
    assert_eq!(
        pop_val["bvh_telemetry"]["fva_miss_samples"],
        serde_json::json!([
            {
                "kind": "wp_dropped_write",
                "guest_va": "0x0000000100200040",
                "access_bytes": 4
            }
        ])
    );
    let decoded: BootProbeSummary =
        serde_json::from_str(&pop_json).expect("round-trip bvh_telemetry");
    assert_eq!(decoded, populated);

    // Legacy `bvh_telemetry` JSON lacking slots [6..20] and samples still deserializes cleanly.
    let mut legacy_6slot_val = pop_val;
    let obj = legacy_6slot_val["bvh_telemetry"]
        .as_object_mut()
        .expect("bvh_telemetry object");
    for key in [
        "tri_bad_or_degenerate",
        "translate_invalid_nodes",
        "box_inverted_bounds_rejected",
        "box_hit_child_box",
        "box_hit_child_tri",
        "box_hit_child_instance",
        "box_hit_child_other",
        "box_nan_bounds_rejected",
        "box_ray_bad_rejected",
        "box_miss_slab",
        "fva_all_read_misses",
        "fva_null_read_misses",
        "fva_nonzero_read_misses",
        "fva_read_misses_non_bvh",
        "fva_wp_dropped_writes",
        "fva_write_misses_unmapped",
        "fva_miss_samples",
    ] {
        obj.remove(key);
    }
    let legacy_6slot: BootProbeSummary =
        serde_json::from_value(legacy_6slot_val).expect("decode 6-slot legacy bvh_telemetry");
    assert_eq!(
        legacy_6slot.bvh_telemetry,
        Some(BvhTelemetrySummary {
            box16_tests: 12,
            box32_tests: 34,
            tri_tests: 56,
            tri_hits: 7,
            box_hits: 18,
            invalid_nodes: 2,
            ..Default::default()
        })
    );

    // `bvh_traversal_validate` is omitted when None and round-trips cleanly when Some.
    let base_json = render_boot_summary_json(&base).expect("serialize base");
    let base_val: serde_json::Value = serde_json::from_str(&base_json).expect("parse base");
    assert!(base_val.get("bvh_traversal_validate").is_none());
    let mut trav = base;
    trav.bvh_traversal_validate = Some(BvhTraversalValidateSummary::from_snapshot(
        &nyxia_d3d12::BvhTraversalValidateSnapshot {
            tlas_roots_inspected: 2,
            tlas_box32_nodes: 3,
            tlas_child_tag_counts: [1, 2, 3, 4, 5, 6, 7, 8],
            instance_nodes_inspected: 5,
            unique_blas_reached: 4,
            blas_reachable_tri_nodes: 12,
            ..Default::default()
        },
    ));
    let trav_json = render_boot_summary_json(&trav).expect("serialize trav");
    let trav_val: serde_json::Value = serde_json::from_str(&trav_json).expect("parse trav");
    assert_eq!(
        trav_val["bvh_traversal_validate"]["tlas_roots_inspected"],
        2
    );
    assert_eq!(
        trav_val["bvh_traversal_validate"]["blas_reachable_tri_nodes"],
        12
    );
    let trav_decoded: BootProbeSummary =
        serde_json::from_str(&trav_json).expect("round-trip bvh_traversal_validate");
    assert_eq!(trav_decoded, trav);
}

#[test]
fn bvh_validation_summary_json_roundtrip_and_legacy_decode() {
    let base = sample_summary(
        BootStage::Entry,
        BootProbeStatus::Exited,
        Some(0),
        Some("app.exe"),
    );
    let base_json = render_boot_summary_json(&base).expect("serialize base");
    let base_val: serde_json::Value = serde_json::from_str(&base_json).expect("parse base");
    assert_eq!(base_val["schema_version"], BOOT_SUMMARY_SCHEMA_VERSION);
    assert!(base_val.get("bvh_validation").is_none());

    // Legacy summary missing `bvh_validation` decodes cleanly to `None`.
    let legacy_decoded: BootProbeSummary =
        serde_json::from_value(base_val).expect("legacy JSON without bvh_validation must decode");
    assert!(legacy_decoded.bvh_validation.is_none());

    // Legacy summary with the pre-#1043 `bvh_validation` schema (missing the 7 taxonomy fields)
    // still deserializes cleanly with all additive fields defaulting to 0.
    let mut legacy_bvh_val: serde_json::Value = serde_json::from_str(&base_json).unwrap();
    legacy_bvh_val["bvh_validation"] = serde_json::json!({
        "subranges_checked": 2,
        "subranges_unchecked": 1,
        "mutated_bytes": 128,
        "populated_granules": 3,
        "nonzero_after_bytes": 96,
        "box16_child_ptrs": 2,
        "box32_child_ptrs": 1,
        "tri_child_ptrs": 5,
        "valid_child_ptrs": 7,
        "invalid_child_ptrs": 1
    });
    let legacy_bvh: BootProbeSummary = serde_json::from_value(legacy_bvh_val)
        .expect("legacy bvh_validation JSON without taxonomy fields must decode");
    let legacy_bvh_summary = legacy_bvh.bvh_validation.expect("bvh_validation present");
    assert_eq!(legacy_bvh_summary.valid_child_ptrs, 7);
    assert_eq!(legacy_bvh_summary.invalid_child_ptrs, 1);
    assert_eq!(legacy_bvh_summary.valid_box16_child_ptrs, 0);
    assert_eq!(legacy_bvh_summary.valid_box32_child_ptrs, 0);
    assert_eq!(legacy_bvh_summary.valid_tri_child_ptrs, 0);
    assert_eq!(legacy_bvh_summary.invalid_unsupported_tag, 0);
    assert_eq!(legacy_bvh_summary.invalid_outside_sampled_window, 0);
    assert_eq!(legacy_bvh_summary.invalid_arithmetic_overflow, 0);
    assert_eq!(legacy_bvh_summary.invalid_outside_allocation, 0);

    // Populated summary round-trips losslessly with schema_version preserved.
    let mut populated = base;
    populated.bvh_validation = Some(BvhValidationSummary::from_snapshot(
        &nyxia_d3d12::BvhValidationSnapshot {
            subranges_checked: 3,
            subranges_unchecked: 1,
            mutated_bytes: 256,
            populated_granules: 4,
            nonzero_after_bytes: 180,
            box16_child_ptrs: 4,
            box32_child_ptrs: 3,
            tri_child_ptrs: 8,
            valid_child_ptrs: 8,
            valid_box16_child_ptrs: 2,
            valid_box32_child_ptrs: 1,
            valid_tri_child_ptrs: 5,
            invalid_child_ptrs: 10,
            invalid_unsupported_tag: 3,
            invalid_outside_sampled_window: 4,
            invalid_arithmetic_overflow: 1,
            invalid_outside_allocation: 2,
            header_subranges: 0,
        },
    ));
    let pop_json = render_boot_summary_json(&populated).expect("serialize populated");
    let pop_val: serde_json::Value = serde_json::from_str(&pop_json).expect("parse populated");
    assert_eq!(pop_val["schema_version"], BOOT_SUMMARY_SCHEMA_VERSION);
    assert_eq!(pop_val["bvh_validation"]["subranges_checked"], 3);
    assert_eq!(pop_val["bvh_validation"]["subranges_unchecked"], 1);
    assert_eq!(pop_val["bvh_validation"]["mutated_bytes"], 256);
    assert_eq!(pop_val["bvh_validation"]["populated_granules"], 4);
    assert_eq!(pop_val["bvh_validation"]["nonzero_after_bytes"], 180);
    assert_eq!(pop_val["bvh_validation"]["box16_child_ptrs"], 4);
    assert_eq!(pop_val["bvh_validation"]["box32_child_ptrs"], 3);
    assert_eq!(pop_val["bvh_validation"]["tri_child_ptrs"], 8);
    assert_eq!(pop_val["bvh_validation"]["valid_child_ptrs"], 8);
    assert_eq!(pop_val["bvh_validation"]["valid_box16_child_ptrs"], 2);
    assert_eq!(pop_val["bvh_validation"]["valid_box32_child_ptrs"], 1);
    assert_eq!(pop_val["bvh_validation"]["valid_tri_child_ptrs"], 5);
    assert_eq!(pop_val["bvh_validation"]["invalid_child_ptrs"], 10);
    assert_eq!(pop_val["bvh_validation"]["invalid_unsupported_tag"], 3);
    assert_eq!(
        pop_val["bvh_validation"]["invalid_outside_sampled_window"],
        4
    );
    assert_eq!(pop_val["bvh_validation"]["invalid_arithmetic_overflow"], 1);
    assert_eq!(pop_val["bvh_validation"]["invalid_outside_allocation"], 2);
    assert_eq!(
        sorted_object_keys(&pop_val["bvh_validation"]),
        vec![
            "box16_child_ptrs",
            "box32_child_ptrs",
            "header_subranges",
            "invalid_arithmetic_overflow",
            "invalid_child_ptrs",
            "invalid_outside_allocation",
            "invalid_outside_sampled_window",
            "invalid_unsupported_tag",
            "mutated_bytes",
            "nonzero_after_bytes",
            "populated_granules",
            "subranges_checked",
            "subranges_unchecked",
            "tri_child_ptrs",
            "valid_box16_child_ptrs",
            "valid_box32_child_ptrs",
            "valid_child_ptrs",
            "valid_tri_child_ptrs",
        ]
    );

    let roundtrip: BootProbeSummary =
        serde_json::from_str(&pop_json).expect("round-trip bvh_validation");
    assert_eq!(roundtrip, populated);
}

#[test]
fn rebar_and_shadow_origin_summaries_serialize_with_exact_keys() {
    let mut summary = sample_summary(
        BootStage::Entry,
        BootProbeStatus::Exited,
        Some(0),
        Some("app.exe"),
    );
    summary.rebar_allocator = Some(RebarAllocatorSummary {
        enabled: true,
        mode: RebarModeSummary::Wide,
        budget_bytes: 4096 << 20,
        attempts: 18,
        allocs: 3,
        bytes_allocated: 6 << 20,
        live_bytes: 2 << 20,
        peak_bytes: 4 << 20,
        fallbacks_budget: 1,
        fallbacks_headroom: 2,
        fallbacks_va_ceiling: 3,
        fallbacks_small: 4,
        fallbacks_driver: 5,
        retires: 1,
        destroyed: 0,
    });
    summary.rebar_d3d12 = Some(RebarD3d12Summary {
        uma_direct_hits: 7,
        placed_alias_hits: 2,
        shadow_bypasses: 9,
        slabs_registered: 3,
        bytes_registered: 6 << 20,
    });
    summary.shadow_slabs_by_origin = Some(ShadowSlabsByOriginSummary {
        xmem_graphics: ShadowOriginBucketSummary {
            count: 1,
            bytes: 1 << 20,
        },
        xmem_virtual_alloc: ShadowOriginBucketSummary {
            count: 2,
            bytes: 2 << 20,
        },
        virtual_alloc: ShadowOriginBucketSummary {
            count: 3,
            bytes: 3 << 20,
        },
        xmem_alloc_default: ShadowOriginBucketSummary {
            count: 4,
            bytes: 4 << 20,
        },
        mem_physical: ShadowOriginBucketSummary {
            count: 5,
            bytes: 5 << 20,
        },
        unknown: ShadowOriginBucketSummary {
            count: 6,
            bytes: 6 << 20,
        },
    });
    let json = render_boot_summary_json(&summary).expect("serialize rebar telemetry");
    let value: serde_json::Value = serde_json::from_str(&json).expect("parse rebar telemetry");
    assert_eq!(
        sorted_object_keys(&value["rebar_allocator"]),
        vec![
            "allocs",
            "attempts",
            "budget_bytes",
            "bytes_allocated",
            "destroyed",
            "enabled",
            "fallbacks_budget",
            "fallbacks_driver",
            "fallbacks_headroom",
            "fallbacks_small",
            "fallbacks_va_ceiling",
            "live_bytes",
            "mode",
            "peak_bytes",
            "retires",
        ]
    );
    assert_eq!(
        sorted_object_keys(&value["rebar_d3d12"]),
        vec![
            "bytes_registered",
            "placed_alias_hits",
            "shadow_bypasses",
            "slabs_registered",
            "uma_direct_hits",
        ]
    );
    assert_eq!(
        sorted_object_keys(&value["shadow_slabs_by_origin"]),
        vec![
            "mem_physical",
            "unknown",
            "virtual_alloc",
            "xmem_alloc_default",
            "xmem_graphics",
            "xmem_virtual_alloc",
        ]
    );
    let roundtrip: BootProbeSummary =
        serde_json::from_str(&json).expect("round-trip rebar telemetry");
    assert_eq!(roundtrip, summary);

    // Pre-#1081 summaries without `attempts` / `live_bytes` still deserialize with defaults.
    let legacy_rebar_json = r#"{
        "enabled": true,
        "budget_bytes": 1048576,
        "allocs": 1,
        "bytes_allocated": 1048576,
        "peak_bytes": 1048576,
        "fallbacks_budget": 0,
        "fallbacks_headroom": 0,
        "fallbacks_va_ceiling": 0,
        "fallbacks_small": 0,
        "fallbacks_driver": 0,
        "retires": 0,
        "destroyed": 0
    }"#;
    let legacy_rebar: RebarAllocatorSummary =
        serde_json::from_str(legacy_rebar_json).expect("legacy rebar_allocator");
    assert_eq!(legacy_rebar.attempts, 0);
    assert_eq!(legacy_rebar.live_bytes, 0);
    assert_eq!(legacy_rebar.mode, RebarModeSummary::Graphics);

    // Stderr formatter includes attempts, live_mib, and mode when ReBAR is enabled.
    let stderr_lines = format_rebar_telemetry_stderr_lines(
        summary.rebar_allocator,
        summary.rebar_d3d12,
        summary.shadow_slabs_by_origin,
        false,
    );
    assert_eq!(stderr_lines.len(), 3);
    assert!(stderr_lines[0].contains("mode=wide"));
    assert!(stderr_lines[0].contains("attempts=18"));
    assert!(stderr_lines[0].contains("live_mib=2"));
    assert!(stderr_lines[1].starts_with("[nyxia-d3d12] rebar_d3d12:"));
    assert!(stderr_lines[2].starts_with("[nyxia-d3d12] shadow_slabs_by_origin:"));

    let xmem_line = format_xmem_flags_stderr_line(nyxia_hle::XMemVirtualAllocStatsSnapshot {
        total_calls: 10,
        total_bytes: 16 << 20,
        mem_graphics_calls: 2,
        mem_graphics_bytes: 4 << 20,
        mem_physical_calls: 1,
        mem_physical_bytes: 2 << 20,
        reserve_only_calls: 3,
        reserve_only_bytes: 6 << 20,
        commit_calls: 7,
        commit_bytes: 10 << 20,
        preferred_nonzero_calls: 1,
        preferred_nonzero_bytes: 1 << 20,
        mem_large_pages_calls: 2,
        mem_large_pages_bytes: 4 << 20,
        mem_4mb_pages_calls: 1,
        mem_4mb_pages_bytes: 4 << 20,
        mem_title_calls: 1,
        mem_title_bytes: 2 << 20,
        commit_plain_calls: 4,
        commit_plain_bytes: 5 << 20,
        rebar_eligible_calls: 2,
        rebar_eligible_bytes: 4 << 20,
    });
    assert!(xmem_line.starts_with("[nyxia-xmem-flags] total=(10,16MiB)"));
    assert!(xmem_line.contains("graphics=(2,4MiB)"));
    assert!(xmem_line.contains("commit_plain=(4,5MiB)"));
    assert!(xmem_line.contains("rebar_eligible=(2,4MiB)"));
}

#[test]
fn vram_residency_summary_serialization_and_legacy_deserialization() {
    let mut summary = sample_summary(
        BootStage::Entry,
        BootProbeStatus::Exited,
        Some(0),
        Some("vfs:/default.exe"),
    );
    summary.vram_residency = Some(VramResidencySummary {
        inline_textures: InlineTextureResidencySummary {
            created: 10,
            cache_hits: 25,
            cache_misses: 10,
            texture_addr_hits: 4,
            texture_addr_miss_untracked: 6,
            texture_addr_miss_desc_mismatch: 2,
            texture_addr_miss_uav_unsupported: 1,
            live_count: 6,
            live_estimated_bytes: 6 * 4096,
            peak_live_count: 8,
            peak_live_estimated_bytes: 8 * 4096,
            evicted_count: 4,
            evicted_bytes: 4 * 4096,
            retired_destroyed_count: 3,
            retired_destroyed_bytes: 3 * 4096,
            pending_retire_count: 1,
            pending_retire_bytes: 4096,
            views_live_count: 6,
            views_purged_count: 4,
            budget_bytes: 2 * 1024 * 1024 * 1024,
            max_entries: 8192,
            ..InlineTextureResidencySummary::default()
        },
        buffer_residency: BufferResidencySummary {
            imported_host_buffers_live_count: 12,
            imported_host_buffers_live_bytes: 64 * 1024 * 1024,
            allocated_buffers_live_count: 5,
            allocated_buffers_live_bytes: 16 * 1024 * 1024,
            descriptor_heaps_live_count: 3,
            descriptor_heaps_live_bytes: 32 * 1024,
        },
    });
    let json = serde_json::to_string_pretty(&summary).expect("serialize summary");
    let value: serde_json::Value = serde_json::from_str(&json).expect("parse json");
    assert_eq!(value["vram_residency"]["inline_textures"]["created"], 10);
    assert_eq!(
        value["vram_residency"]["inline_textures"]["evicted_count"],
        4
    );
    assert_eq!(
        value["vram_residency"]["inline_textures"]["texture_addr_miss_uav_unsupported"],
        1
    );
    assert_eq!(
        value["vram_residency"]["buffer_residency"]["imported_host_buffers_live_bytes"],
        64 * 1024 * 1024
    );
    assert_eq!(
        value["vram_residency"]["buffer_residency"]["descriptor_heaps_live_bytes"],
        32 * 1024
    );

    // Round-trip deserialization matches exactly.
    let decoded: BootProbeSummary = serde_json::from_str(&json).expect("decode summary");
    assert_eq!(decoded.vram_residency, summary.vram_residency);

    // Legacy summary.json lacking `vram_residency` deserializes cleanly via `#[serde(default)]`.
    let mut legacy_value = value;
    legacy_value
        .as_object_mut()
        .unwrap()
        .remove("vram_residency");
    let legacy: BootProbeSummary =
        serde_json::from_value(legacy_value).expect("legacy summary without vram_residency");
    assert_eq!(legacy.vram_residency, None);

    // Partial inner object deserializes missing fields to defaults.
    let partial: VramResidencySummary =
        serde_json::from_str(r#"{"inline_textures":{"created":3}}"#).expect("partial vram");
    assert_eq!(partial.inline_textures.created, 3);
    assert_eq!(partial.inline_textures.evicted_count, 0);
    assert_eq!(partial.buffer_residency.imported_host_buffers_live_count, 0);
}

#[test]
fn pso_lead_time_summary_round_trips_and_omits_when_none() {
    let base = sample_summary(
        BootStage::Entry,
        BootProbeStatus::Exited,
        Some(0),
        Some("a.exe"),
    );
    let base_json = serde_json::to_value(&base).expect("serialize base");
    assert!(base_json.get("pso_lead_time").is_none());

    let mut summary = base;
    summary.pso_lead_time = Some(PsoLeadTimeSummary {
        created_by_stage: PsoStageCountsSummary {
            graphics: 10,
            mesh: 4,
            compute: 20,
        },
        created_heavy_by_stage: PsoStageCountsSummary {
            graphics: 1,
            mesh: 2,
            compute: 3,
        },
        first_bound_by_stage: PsoStageCountsSummary {
            graphics: 8,
            mesh: 3,
            compute: 18,
        },
        first_bound_heavy_by_stage: PsoStageCountsSummary {
            graphics: 1,
            mesh: 1,
            compute: 2,
        },
        blocked_guest_count: 5,
        blocked_guest_heavy_count: 2,
        blocked_guest_us_total: 2_500_000,
        prewarm_ready_hits: 24,
        demand_wall_lead_ms: LeadTimePercentilesSummary {
            count: 29,
            min: 0.5,
            p50: 12.0,
            p95: 90.0,
            max: 250.0,
        },
        demand_adj_lead_ms: LeadTimePercentilesSummary {
            count: 29,
            min: 0.5,
            p50: 10.0,
            p95: 75.0,
            max: 200.0,
        },
        slow_demand_wall_lead_ms: LeadTimePercentilesSummary {
            count: 2,
            min: 50.0,
            p50: 50.0,
            p95: 250.0,
            max: 250.0,
        },
        slow_demand_adj_lead_ms: LeadTimePercentilesSummary {
            count: 2,
            min: 40.0,
            p50: 40.0,
            p95: 200.0,
            max: 200.0,
        },
        heavy_gate: HeavyGateSummary {
            heavy_bytecode_threshold_bytes: 32_768,
            heavy_max_inflight: 2,
            reserved_peak_bytes: 2 * 1024 * 1024 * 1024,
            speculative_memory_deferrals: 3,
            speculative_heavy_deferrals: 4,
            speculative_demand_yields: 5,
            demand_heavy_compiles: 2,
            journal_cold_miss_fallbacks: 1,
            warm_journal_heavy_parallel_hits: 42,
        },
        slow_demand_journal_flushes: 1,
        top_slow_first_binds: vec![SlowFirstBindSummary {
            stage: "compute".to_string(),
            key_prefix: "0123456789abcdef".to_string(),
            create_seq: 7,
            first_bind_seq: 3,
            raw_bytecode_bytes: 40_000,
            spirv_words: 300_000,
            translate_us: 200_000,
            driver_compile_us: 1_100_000,
            wall_lead_us: 50_000,
            stall_adjusted_lead_us: 40_000,
            blocked_guest: true,
            guest_wait_us: 1_300_000,
            materialize_kind: "demand".to_string(),
        }],
    });
    let json = serde_json::to_string(&summary).expect("serialize pso_lead_time");
    let decoded: BootProbeSummary = serde_json::from_str(&json).expect("decode pso_lead_time");
    assert_eq!(decoded.pso_lead_time, summary.pso_lead_time);
    let legacy: BootProbeSummary = serde_json::from_value(base_json).expect("legacy decode");
    assert_eq!(legacy.pso_lead_time, None);

    // Pre-#1102 HeavyGateSummary JSON lacking warm-probe counters defaults both to 0.
    let legacy_gate: HeavyGateSummary = serde_json::from_str(
        r#"{
            "heavy_bytecode_threshold_bytes": 32768,
            "heavy_max_inflight": 1,
            "reserved_peak_bytes": 2147483648,
            "speculative_memory_deferrals": 2801,
            "speculative_heavy_deferrals": 2418,
            "speculative_demand_yields": 12,
            "demand_heavy_compiles": 39
        }"#,
    )
    .expect("legacy heavy_gate decode");
    assert_eq!(legacy_gate.journal_cold_miss_fallbacks, 0);
    assert_eq!(legacy_gate.warm_journal_heavy_parallel_hits, 0);
}

#[test]
fn memory_ledger_summary_round_trips_and_old_summaries_still_parse() {
    let base = sample_summary(
        BootStage::Entry,
        BootProbeStatus::Exited,
        Some(0),
        Some("a.exe"),
    );
    let base_json = serde_json::to_value(&base).expect("serialize base");
    assert!(base_json.get("memory_ledger").is_none());

    let sample = |t_ms, private| MemoryLedgerSample {
        t_ms,
        unexplained_bytes: Some(-5),
        values: [("private_bytes".to_owned(), private)].into(),
    };
    let mut summary = base.clone();
    summary.memory_ledger = Some(MemoryLedgerSummary {
        samples: 3,
        final_sample: sample(4000, 10),
        peak_private: sample(2000, 20),
    });
    let json = render_boot_summary_json(&summary).expect("render");
    let parsed: BootProbeSummary = serde_json::from_str(&json).expect("round trip");
    assert_eq!(parsed, summary);

    // A summary written before the section existed, and a section missing newer fields.
    let legacy: BootProbeSummary = serde_json::from_value(base_json).expect("legacy");
    assert_eq!(legacy.memory_ledger, None);
    let partial: MemoryLedgerSummary =
        serde_json::from_str(r#"{"samples":1}"#).expect("partial section");
    assert_eq!(partial.final_sample, MemoryLedgerSample::default());
}

#[test]
fn console_model_summary_serializes_tokens_and_round_trips() {
    use nyxia_hle::console_model::{ConsoleModel, ConsoleModelReport};

    let base = sample_summary(
        BootStage::Entry,
        BootProbeStatus::Exited,
        Some(0),
        Some("app.exe"),
    );
    let base_val = serde_json::to_value(&base).expect("serialize base");
    assert!(base_val.get("console_model").is_none());

    let mut summary_x = base.clone();
    summary_x.console_model = Some(ConsoleModelSummary::from_report(
        ConsoleModelReport::from_model(ConsoleModel::SeriesX, false),
    ));
    let val_x = serde_json::to_value(&summary_x).expect("serialize Series X");
    assert_eq!(val_x["console_model"]["model"], "series_x");
    assert_eq!(val_x["console_model"]["env_override"], false);
    assert_eq!(val_x["console_model"]["memory_total_mib"], 16_384);
    assert_eq!(val_x["console_model"]["memory_available_mib"], 12_288);

    let mut summary_s = base;
    summary_s.console_model = Some(ConsoleModelSummary::from_report(
        ConsoleModelReport::from_model(ConsoleModel::SeriesS, true),
    ));
    let json_s = render_boot_summary_json(&summary_s).expect("render Series S");
    let val_s: serde_json::Value = serde_json::from_str(&json_s).expect("parse Series S");
    assert_eq!(val_s["console_model"]["model"], "series_s");
    assert_eq!(val_s["console_model"]["env_override"], true);
    assert_eq!(val_s["console_model"]["memory_total_mib"], 10_240);
    assert_eq!(val_s["console_model"]["memory_available_mib"], 7_680);
    let parsed: BootProbeSummary = serde_json::from_str(&json_s).expect("round-trip Series S");
    assert_eq!(parsed.console_model, summary_s.console_model);
    assert_eq!(
        parsed.console_model.unwrap().model,
        ConsoleModelToken::SeriesS
    );
}
