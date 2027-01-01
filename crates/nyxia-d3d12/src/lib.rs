//! Clean-room Win64 COM & D3D12-family bridge backed by public MIT Gantry (`HostGpu` + `gfx10-spv`).
//!
//! This crate provides:
//! - [`com`]: `#[repr(C)]` `extern "win64"` COM vtable ABI (`GUID`, `HRESULT`, `ComObject`, `ComPtr`).
//! - [`shader`]: Raw SPIR-V and clean-room `NYXS` GFX10.3 shader package compilation via `gfx10-spv` with BLAKE3 caching.
//! - [`types`]: Clean-room D3D12 POD structs, enums, and `gantry-host-api` conversions.
//! - [`device`], [`resource`], [`heap`], [`root_sig`], [`pipeline`], [`cmdlist`], [`queue`], [`fence`], [`allocator`]:
//!   Core D3D12 object model over `Arc<dyn gantry_host_api::HostGpu>`.

#![allow(non_camel_case_types)]

#[macro_use]
mod guest_abi;

pub mod allocator;
pub mod blob;
pub(crate) mod bytecode_intern;
pub(crate) mod canonical_registry;
pub mod cmdlist;
pub mod com;
pub mod command_signature;
pub(crate) mod compute_translation;
pub mod device;
mod device_child;
mod device_registry;
mod device_stubs;
pub mod dxbc;
pub mod dxgi;
pub mod dxil;
mod dxil_cfg;
mod dxil_console_alu;
mod dxil_console_mem;
mod dxil_i64;
mod dxil_ops;
pub mod dxil_scan;
pub mod enhanced_barriers;
pub mod exports;
pub mod fence;
mod format_name;
pub mod frame_cost;
pub mod frame_inspect;
pub mod frame_pacer;
pub(crate) mod graphics_pso_registry;
pub(crate) mod graphics_translation;
pub mod heap;
pub mod host_handle;
pub mod mem_ledger;
pub(crate) mod mesh_compute_templates;
pub(crate) mod mesh_translation;
pub mod native_present;
pub mod nobc_fssm;
pub mod pipeline;
pub(crate) mod pipeline_flight;
pub mod pipeline_lead_time;
pub(crate) mod pipeline_prewarm;
pub mod pipeline_usage;
mod pipeline_wait;
pub use pipeline_wait::{PIPELINE_WAIT_ENV, PipelineWaitSnapshot, pipeline_wait_snapshot};
mod placement;
pub mod query_heap;
pub mod queue;
mod renderdoc;
pub mod resource;
pub mod root_sig;
pub mod root_sig_container;
pub(crate) mod root_sig_host;
pub mod rt_control;
pub mod session_host;
pub mod shader;
pub mod shader_cache;
pub mod shader_capture;
mod shader_cold_blocks;
pub mod shader_disk_cache;
mod shader_mem_cache;
pub(crate) mod shader_word_store;
pub(crate) mod short_views;
pub mod skip_ledger;
pub(crate) mod spirv_mesh_compact;
pub(crate) mod spirv_module;
pub(crate) mod spirv_rt_adapt;
pub mod trace;
pub mod types;
mod vtable_guard;
pub mod xbox_device;

pub use blob::{ID3DBlob, create_blob};
pub use cmdlist::shadow_arena::{
    ShadowOwnershipTelemetry, snapshot_global_shadow_ownership_telemetry,
};
pub use cmdlist::try_query_shadowed_guest_va;
pub use com::{ComVtable, ComVtableSlotWrapper, set_com_vtable_slot_wrapper};
pub use device::{
    ID3D12Device, create_device, create_device_with_callbacks, create_device_with_event_signaler,
    d3d12_create_device,
};
pub use dxgi::{
    FrameSink, FrameSinkMilestone, IDXGIFactory4, IDXGISwapChain3, PRESENT_INTERVAL_RING_CAPACITY,
    PresentIntervalCursor, PresentIntervalDrain, PresentIntervalRing, PresentedFrame,
    create_dxgi_factory4,
};
pub use exports::{
    BackingAlias, BackingAliasResolver, D3D12RuntimeContext, D3D12RuntimeGuard,
    EventSignalerCallback, GuestAllocationOrigin, GuestAllocationOriginQueryCallback,
    GuestAllocationOutcome, GuestLogicalExtent, GuestLogicalExtentQueryCallback,
    GuestLogicalExtentSource, GuestMemoryPin, GuestMemoryPinner, GuestResourceAllocator,
    GuestVirtualAllocation, PinReleaser, RebarBackingResolver, RebarSlabBacking,
    SparseAliasClearer, VirtualAllocationQueryCallback, WeakPinReleaser, WeakSparseAliasClearer,
    XboxPageMappingOp, XboxPageMappingOutcome, XboxVirtualMemoryMapper, d3d12_export_table,
    win64_create_dxgi_factory1, win64_create_dxgi_factory2, win64_d3d12_create_device,
    win64_d3d12_create_root_signature_deserializer,
    win64_d3d12_create_versioned_root_signature_deserializer, win64_d3d12_get_debug_interface,
    win64_d3d12_serialize_root_signature, win64_d3d12_serialize_versioned_root_signature,
    win64_d3d12_xbox_create_device,
};
pub use frame_inspect::{
    DEFAULT_MAX_BYTES as FRAME_INSPECT_DEFAULT_MAX_BYTES,
    DEFAULT_PNG_TARGETS as FRAME_INSPECT_DEFAULT_PNG_TARGETS, init_frame_inspector,
    is_capturing as is_frame_inspect_capturing, is_enabled as is_frame_inspect_enabled,
};
pub use native_present::{
    MAX_OVERLAY_MESH_DRAWS, NativeSwapchainPresenter, OverlayAtlasUpdate, OverlayMeshDraw,
    OverlayMeshFrame, OverlayTextureId, OverlayVertex, compute_letterbox_viewport,
};
pub use nobc_fssm::{
    FssmEmitCounters, fssm_bvh_float_mode_requested, fssm_emit_counters,
    fssm_f32_denorm_mode_override, fssm_force_bvh_stub_enabled, parse_bvh_float_mode,
    parse_f32_denorm_mode_override, parse_force_bvh_stub, resolve_bvh_float_mode,
    resolve_f32_denorm_mode,
};
pub use pipeline_lead_time::{
    DEFAULT_HEAVY_BYTECODE_BYTES, FirstBindRecord, HeavyGateSnapshot, LeadTimeMaterializeKind,
    LeadTimePercentilesMs, LeadTimeStage, PsoLeadTimeSnapshot, SLOW_DEMAND_COMPILE_US, StageCounts,
    begin_pso_lead_time_session, snapshot_global_pso_lead_time,
};
pub use pipeline_prewarm::{demand_compile_in_flight, host_memory_headroom};
pub use pipeline_usage::{
    MAX_USAGE_ENTRIES, MAX_USAGE_FILE_BYTES, PipelineUsageJournal, PipelineUsageKey,
    UsageLoadOutcome, UsageLoadStatus, UsageStage, decode_usage_file, prewarm_usage_cap_from_env,
    sibling_pipeline_usage_path, usage_journal_disabled,
};
pub use renderdoc::{
    RenderDocVulkanTargetGuard, clear_renderdoc_vulkan_target, init_renderdoc_capture_hook,
    register_renderdoc_vulkan_target,
};
pub use rt_control::{
    BVH_TELEMETRY_BINDING_DWORDS, BVH_TELEMETRY_BUFFER_BYTES, BVH_TELEMETRY_COUNTER_COUNT,
    BvhTelemetryBuffer, BvhTelemetrySnapshot, BvhTraversalValidateSnapshot, BvhValidationSnapshot,
    DEFAULT_RT_TIMESTAMP_RING_SLOTS, DIAG_PSB_UMA_MODE_ENV, DiagPsbUmaMode,
    FVA_MISS_KIND_NONZERO_READ_MISS, FVA_MISS_KIND_UNMAPPED_WRITE_MISS,
    FVA_MISS_KIND_WP_DROPPED_WRITE, FVA_TELEMETRY_OFFSET_ALL_READ_MISSES,
    FVA_TELEMETRY_OFFSET_NULL_READ_MISSES, FVA_TELEMETRY_OFFSET_READ_SAMPLE_CURSOR,
    FVA_TELEMETRY_OFFSET_SAMPLE_CURSOR, FVA_TELEMETRY_OFFSET_SAMPLES_BASE,
    FVA_TELEMETRY_OFFSET_WP_DROPPED_WRITES, FVA_TELEMETRY_OFFSET_WRITE_MISSES_UNMAPPED,
    FVA_TELEMETRY_OFFSET_WRITE_SAMPLE_CURSOR, FVA_TELEMETRY_OFFSET_WRITE_SAMPLES_BASE,
    FVA_TELEMETRY_SAMPLE_COUNT, FVA_TELEMETRY_SAMPLE_STRIDE, FVA_TELEMETRY_SUBRING_COUNT,
    FvaMissSample, GANTRY_BVH_TELEMETRY_BUFFER_BYTES, GANTRY_BVH_TELEMETRY_COUNTER_COUNT,
    GuestBvhReader, MAX_BLAS_NODES, MAX_BLAS_WALKS, MAX_TLAS_NODES, MAX_TRAVERSAL_ROOTS,
    MAX_VALIDATE_READBACK_BYTES, RT_ALLOW_PSO_ENV, RT_BVH_TELEMETRY_ENV, RT_DENY_PSO_ENV,
    RT_DIAG_VALIDATE_ENV, RT_STAGE_ENV, RT_TIMESTAMP_TOP_PSOS_LIMIT, RT_TIMESTAMPS_ENV,
    RtControlConfig, RtControlState, RtGateDecision, RtGateSkipReason, RtPassKind, RtStage,
    RtTimestampCollector, RtTimestampDispatchTag, RtTimestampPsoStats, RtTimestampsSnapshot,
    begin_bvh_telemetry_session, begin_bvh_validation_session, begin_rt_timestamps_session,
    env_diag_psb_uma_mode, parse_diag_psb_uma_mode, parse_rt_bvh_telemetry_enabled,
    parse_rt_diag_validate_enabled, rt_bvh_telemetry_env_enabled, rt_diag_validate_env_enabled,
    rt_timestamps_env_enabled, snapshot_global_bvh_telemetry,
    snapshot_global_bvh_traversal_validation, snapshot_global_bvh_validation,
    snapshot_global_rt_timestamps, validate_bvh_subrange, validate_bvh_subrange_with_extent,
    walk_tlas_to_triangles,
};
pub use session_host::{ResourceCounterSnapshot, SessionHostGpu, SessionHostResourceStats};
pub use shader::{
    CachedShaderErrorKind, InlineStaticSampler, NYXS_MAGIC, NYXS_VERSION, NyxsExport,
    NyxsExportTarget, NyxsInput, NyxsInputKind, NyxsRootShape, NyxsSgprBinding, NyxsShaderPackage,
    ParamWidthsSpec, SPIRV_MAGIC, ShaderBridgeError, ShaderCache, ShaderCacheKey, ShaderCacheStats,
    ShaderCompileOptions, ShaderCompileResult, TRANSLATOR_BUCKET_COUNT, TranslatorBucket,
    classify_shader_bucket, decode_sq_img_samp,
};
pub use shader_cold_blocks::{
    ShaderCacheColdMove, StagedShaderModules, remove_shader_scratch_leftovers,
};
pub use shader_disk_cache::{
    MAX_SHADER_CACHE_BYTES, MAX_SHADER_CACHE_UNCOMPRESSED_BYTES, SHADER_CACHE_FORMAT_VERSION,
    SHADER_CACHE_HEADER_LEN, SHADER_CACHE_MAGIC, SHADER_CACHE_WAL_COMPACT_THRESHOLD_BYTES,
    SHADER_CACHE_WAL_MAGIC, ShaderCacheHeaderInfo, ShaderDiskCacheLoadOutcome,
    ShaderDiskCacheLoadStatus, ShaderDiskCacheSaveOutcome, checkpoint_shader_cache_to_path,
    inspect_shader_cache_header, load_shader_cache_from_path, save_shader_cache_to_path,
    sibling_shader_cache_path, sibling_shader_cache_wal_path,
};
pub use shader_mem_cache::{ShaderCacheCompiledSnapshot, ShaderCacheEntriesSnapshot};
