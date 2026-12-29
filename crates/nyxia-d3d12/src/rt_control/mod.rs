//! Incremental RT bringup stage gating, PSO allow/deny filtering, opt-in internal per-pass
//! GPU timestamp ring (`#937`), and opt-in bounded BVH shadow-subrange validator (`#1016`).

mod bvh_counter_delta;
pub(crate) mod bvh_rays;
mod bvh_telemetry;
mod bvh_validate;
mod config;
mod telemetry_layout;
mod timestamps;
mod va_sites;

pub use telemetry_layout::{
    VA_MISS_GRANULE_SHIFT, VA_MISS_READ_SLOTS_OFFSET, VA_MISS_RECORD_BYTES, VA_MISS_RECORD_OFFSET,
    VA_MISS_SLOTS, VA_MISS_WRITE_COUNT_OFFSET, VA_MISS_WRITE_SLOTS_OFFSET,
};

#[cfg(test)]
pub(crate) mod tests;

pub(crate) use bvh_counter_delta::{
    TelemetryShader, add_telemetry_shader, begin_bvh_counter_capture_window,
};
pub(crate) use bvh_rays::note_unrewritten_bvh_module;
pub(crate) use bvh_rays::rays_json;
pub use bvh_rays::{
    BvhRayRecord, BvhRayReport, BvhRaySummary, NodeOwner, RootRelation, snapshot_global_bvh_rays,
    unrewritten_bvh_modules,
};
pub use bvh_telemetry::{
    BVH_RAY_SAMPLE_OFFSET, BVH_TELEMETRY_BINDING_DWORDS, BVH_TELEMETRY_BUFFER_BYTES,
    BVH_TELEMETRY_COUNTER_COUNT, BvhTelemetryBuffer, BvhTelemetrySnapshot,
    FVA_MISS_KIND_NONZERO_READ_MISS, FVA_MISS_KIND_UNMAPPED_WRITE_MISS,
    FVA_MISS_KIND_WP_DROPPED_WRITE, FVA_SAMPLE_BUCKETS, FVA_TELEMETRY_OFFSET_ALL_READ_MISSES,
    FVA_TELEMETRY_OFFSET_NULL_READ_MISSES, FVA_TELEMETRY_OFFSET_SAMPLE_CURSORS,
    FVA_TELEMETRY_OFFSET_SAMPLES_BASE, FVA_TELEMETRY_OFFSET_WP_DROPPED_WRITES,
    FVA_TELEMETRY_OFFSET_WRITE_MISSES_UNMAPPED, FVA_TELEMETRY_SAMPLE_COUNT,
    FVA_TELEMETRY_SAMPLE_STRIDE, FVA_TELEMETRY_SUBRING_COUNT, FvaMissSample, FvaPathMisses,
    FvaSamplePath, GANTRY_BVH_TELEMETRY_BUFFER_BYTES, GANTRY_BVH_TELEMETRY_COUNTER_COUNT,
    begin_bvh_telemetry_session, resolve_shader_tag, snapshot_global_bvh_telemetry,
};
pub(crate) use bvh_telemetry::{
    FVA_SAMPLE_ACCESS_MASK, FVA_SAMPLE_SITE_MAX, FVA_SAMPLE_SITE_SHIFT, FvaSampleRings,
    fva_sample_bucket, register_shader_tag, shader_sample_tag,
};
pub use bvh_validate::{
    BvhTraversalValidateSnapshot, BvhValidationSnapshot, GuestBvhReader, MAX_BLAS_NODES,
    MAX_BLAS_WALKS, MAX_TLAS_NODES, MAX_TRAVERSAL_ROOTS, MAX_VALIDATE_READBACK_BYTES,
    TlasBuilderOverlapSnapshot, TraversalRootOrigin, begin_bvh_validation_session,
    snapshot_global_bvh_traversal_validation, snapshot_global_bvh_validation,
    snapshot_tlas_builder_overlap, validate_bvh_subrange, validate_bvh_subrange_with_extent,
    walk_tlas_to_triangles,
};
pub(crate) use bvh_validate::{
    BvhValidationCaptureGuard, arm_capture_root_dump, read_shadow_subranges,
    record_recent_builder_subranges, record_recent_builder_subranges_from_rt_builder,
    record_tlas_builder_overlap_with_rt_builders, record_traversal_root_origin,
    record_traversal_root_pso, take_capture_root_dump_request, validate_and_record_subranges,
    validate_and_record_traversal_roots_with_overlap,
};
pub(crate) use config::DIAG_READBACK_TIMEOUT_NS;
pub use config::{
    DIAG_PSB_UMA_MODE_ENV, DIAG_SHADOW_ANCHORS_ENV, DIAG_SHADOW_LOOP3_ENV,
    DIAG_SHADOW_ORDINARY_UAV_ENV, DiagPsbUmaMode, RT_ALLOW_PSO_ENV, RT_BVH_TELEMETRY_ENV,
    RT_DENY_PSO_ENV, RT_DIAG_VALIDATE_ENV, RT_STAGE_ENV, RT_TIMESTAMPS_ENV, RtControlConfig,
    RtControlState, RtGateDecision, RtGateSkipReason, RtPassKind, RtStage,
    digest_matches_hex_prefix, env_diag_psb_uma_mode, env_diag_shadow_anchors_enabled,
    env_diag_shadow_loop3_enabled, env_diag_shadow_ordinary_uav_enabled, env_rt_control_config,
    format_pso_hash_prefix, observed_rt_bvh_traversal_dispatches, parse_diag_psb_uma_mode,
    parse_diag_shadow_anchors_enabled, parse_diag_shadow_loop3_enabled,
    parse_diag_shadow_ordinary_uav_enabled, parse_pso_hex_prefix_list,
    parse_rt_bvh_telemetry_enabled, parse_rt_diag_validate_enabled, parse_rt_stage,
    parse_rt_timestamps_enabled, record_observed_rt_bvh_traversal_dispatch,
    reset_observed_rt_bvh_traversal_dispatches, rt_bvh_telemetry_env_enabled,
    rt_diag_validate_env_enabled, rt_timestamps_env_enabled,
};
pub(crate) use timestamps::{
    AcquiredRtTimestampSlot, RecordedRtTimestamp, RtTimestampCaptureGuard,
};
pub use timestamps::{
    DEFAULT_RT_TIMESTAMP_RING_SLOTS, RT_TIMESTAMP_TOP_PSOS_LIMIT, RtTimestampCollector,
    RtTimestampDispatchTag, RtTimestampPsoStats, RtTimestampsSnapshot, begin_rt_timestamps_session,
    snapshot_global_rt_timestamps, timestamp_delta_to_ms_f64,
};
pub(crate) use va_sites::{MAX_LOGGED_VA_SITES, va_site_lines};
