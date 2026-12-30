use serde::{Deserialize, Serialize};

/// Environment variable that enables bounded `nyxia-d3d12` stderr trace lines (presence-only).
pub(crate) const D3D12_TRACE_ENV: &str = "NYXIA_TRACE_D3D12";
/// Schema version emitted in `--probe-summary-json` files.
pub(crate) const BOOT_SUMMARY_SCHEMA_VERSION: u32 = 1;

/// Presentation mode for `--boot-probe` stdout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BootVerbosity {
    /// Existing full report, byte-for-byte unchanged.
    Normal,
    /// Single machine-parseable `[nyxia-boot]` status line.
    Quiet,
    /// Full report plus one appended `[nyxia-boot] diagnostic ...` footer line.
    Verbose,
}

/// Stable terminal status identifier for boot-probe summaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub(crate) enum BootProbeStatus {
    /// `--stage map` completed after mapping modules and clean shutdown.
    MapOk,
    /// `--stage init` completed and cleanly detached modules.
    InitOk,
    /// `--stage entry` completed with a guest exit code.
    Exited,
    /// `--stage entry` timed out before the guest worker returned an exit code.
    Timeout,
    /// `--stage entry` recovered from an unhandled OS exception on a guest RIP.
    Faulted,
    /// The probe returned an error before reaching a completed terminal state.
    Error,
    /// The session was still running when the summary was written; see `frame_cost.snapshot`.
    Running,
}

impl BootProbeStatus {
    /// Return the exact status token used in JSON and `[nyxia-boot]` stdout lines.
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            BootProbeStatus::Running => "RUNNING",
            BootProbeStatus::MapOk => "MAP_OK",
            BootProbeStatus::InitOk => "INIT_OK",
            BootProbeStatus::Exited => "EXITED",
            BootProbeStatus::Timeout => "TIMEOUT",
            BootProbeStatus::Faulted => "FAULTED",
            BootProbeStatus::Error => "ERROR",
        }
    }
}

/// Privacy-safe classification of the GPU runtime outcome for a boot probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum GpuRuntimeKind {
    /// Vulkan 1.3 runtime was initialized successfully.
    #[serde(rename = "vulkan_1_3")]
    Vulkan13,
    /// Vulkan was unavailable and the probe fell back to CPU-only HLE mode.
    #[serde(rename = "cpu_only_hle")]
    CpuOnlyHle,
    /// `--stage map` skips GPU runtime initialization entirely.
    #[serde(rename = "skipped_map_stage")]
    SkippedMapStage,
    /// GPU runtime outcome is unknown (for example, an error occurred before it was determined).
    #[serde(rename = "unknown")]
    Unknown,
}

impl GpuRuntimeKind {
    /// Return the exact `snake_case` token used in JSON and `[nyxia-boot]` stdout lines.
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            GpuRuntimeKind::Vulkan13 => "vulkan_1_3",
            GpuRuntimeKind::CpuOnlyHle => "cpu_only_hle",
            GpuRuntimeKind::SkippedMapStage => "skipped_map_stage",
            GpuRuntimeKind::Unknown => "unknown",
        }
    }
}

/// Fault counters captured from the diagnostic VEH for a boot probe.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct BootFaultSummary {
    /// Host/external fatal guest-context faults claimed/logged by VEH (capped at 4).
    pub(crate) host_fault_logs: u32,
    /// Recognized VEH faults at guest module addresses.
    pub(crate) guest_faults: u32,
    /// Subset of `guest_faults` whose exception code is `EXCEPTION_BREAKPOINT`.
    pub(crate) guest_breakpoints: u32,
}

/// HLE trace summary fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct BootHleSummary {
    /// Whether `--trace-hle` was requested for the probe.
    pub(crate) trace_requested: bool,
    /// Number of entries retained in the bounded process-global HLE ring at probe completion.
    pub(crate) recent_calls_retained: usize,
}

/// D3D12 trace summary fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct BootD3d12Summary {
    /// Effective `NYXIA_TRACE_D3D12` presence after CLI env setup.
    pub(crate) trace_enabled: bool,
}

/// GPU execution milestone counters captured during a boot probe.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct BootGpuMilestonesSummary {
    /// Number of compute pipeline state objects created successfully.
    pub(crate) successful_compute_psos: u64,
    /// Number of graphics pipeline state objects created successfully (including mesh PSOs).
    pub(crate) successful_graphics_psos: u64,
    /// Number of MS-only mesh pipeline state objects created successfully.
    #[serde(default)]
    pub(crate) successful_mesh_psos: u64,
    /// Number of recorded compute dispatches that succeeded on the host command list.
    pub(crate) compute_dispatches: u64,
    /// Number of recorded draw and indexed-draw calls that succeeded on the host command list.
    pub(crate) draw_calls: u64,
    /// Number of non-empty `ExecuteCommandLists` submissions attempted on the host queue.
    pub(crate) command_list_submissions: u64,
    /// Host-accepted `ExecuteCommandLists` submissions (`HostGpu::submit` returned `Ok(())`).
    ///
    /// Not fence-retired GPU executions; deliberately excludes fence signal/wait submits and
    /// staging-readback submits so `completed_gpu_submissions <= command_list_submissions` holds.
    pub(crate) completed_gpu_submissions: u64,
    /// Frames presented via `IDXGISwapChain3::Present`/`Present1` or `CommandQueueState::present_resource`.
    pub(crate) presented_frames: u64,
    /// Number of `DrawInstanced` / `DrawIndexedInstanced` calls entered.
    #[serde(default)]
    pub(crate) draw_calls_attempted: u64,
    /// Number of `DrawInstanced` / `DrawIndexedInstanced` calls rejected or returning a host error.
    #[serde(default)]
    pub(crate) draw_calls_rejected: u64,
    /// Number of `Dispatch` calls entered.
    #[serde(default)]
    pub(crate) compute_dispatches_attempted: u64,
    /// Number of `Dispatch` calls rejected or returning a host error.
    #[serde(default)]
    pub(crate) compute_dispatches_rejected: u64,
    /// Number of `ExecuteIndirect` calls entered.
    #[serde(default)]
    pub(crate) execute_indirect_calls: u64,
    /// Number of `ClearRenderTargetView` calls that succeeded on the host command list.
    #[serde(default)]
    pub(crate) render_target_clears: u64,
    /// Number of command-list `Close` calls that returned `E_INVALIDARG` or `E_FAIL`.
    #[serde(default)]
    pub(crate) cmdlist_close_errors: u64,
    /// Number of command-list `Reset` / `ResetX` calls that returned `E_INVALIDARG` or `E_FAIL`.
    #[serde(default)]
    pub(crate) cmdlist_reset_errors: u64,
    /// Number of Xbox-origin `PipelineKind::Unavailable` fallback PSOs created.
    #[serde(default)]
    pub(crate) unavailable_psos_created: u64,
    /// Number of draw calls (including indirect draws) cleanly skipped under an unavailable PSO.
    #[serde(default)]
    pub(crate) unavailable_pso_draws_skipped: u64,
    /// Number of compute dispatches (including indirect dispatches) cleanly skipped under an unavailable PSO.
    #[serde(default)]
    pub(crate) unavailable_pso_dispatches_skipped: u64,
    /// Number of unrooted-BDA compute dispatches cleanly skipped by the Xbox guard.
    #[serde(default)]
    pub(crate) inline_va_dispatches_skipped: u64,
    /// Number of unrooted-BDA graphics draws cleanly skipped by the Xbox guard.
    #[serde(default)]
    pub(crate) inline_va_draws_skipped: u64,
    /// Number of rooted compute dispatches with unbounded `OpBitcast -> PhysicalStorageBuffer`
    /// cleanly skipped by the Xbox guard.
    #[serde(default)]
    pub(crate) unbounded_psb_bitcast_dispatches_skipped: u64,
    /// Number of rooted graphics draws with unbounded `OpBitcast -> PhysicalStorageBuffer`
    /// cleanly skipped by the Xbox guard.
    #[serde(default)]
    pub(crate) unbounded_psb_bitcast_draws_skipped: u64,
    /// Root views set to address 0.
    #[serde(default)]
    pub(crate) null_root_views_bound: u64,
    /// Null root views an Xbox list did not record, for want of a page.
    #[serde(default)]
    pub(crate) null_root_views_dropped: u64,
    /// Guarded mutating PSB draws/dispatches admitted by `NYXIA_DIAG_PSB_UMA_MODE=verified_extent`.
    #[serde(default)]
    pub(crate) diag_psb_uma_admitted: u64,
    /// Guarded mutating PSB draws/dispatches rejected as unknown/coarse/unbound under
    /// `NYXIA_DIAG_PSB_UMA_MODE=verified_extent`.
    #[serde(default)]
    pub(crate) diag_psb_uma_rejected_unknown: u64,
    /// `DeviceLost` GPU faults observed on queues carrying a `verified_extent`-admitted list.
    #[serde(default)]
    pub(crate) diag_psb_uma_gpu_faults: u64,
    /// Guarded mutating compute dispatches admitted via isolated GPU shadow arena (`#1015`).
    #[serde(default)]
    pub(crate) diag_shadow_admitted: u64,
    /// Total GPU-only shadow slab entries created (`#1015`).
    #[serde(default)]
    pub(crate) diag_shadow_slabs_created: u64,
    /// Cumulative GPU-only shadow buffer bytes allocated (`#1015`).
    #[serde(default)]
    pub(crate) diag_shadow_bytes_allocated: u64,
    /// Number of in-place shadow slab refreshes replacing an existing shadow entry (`#1015`, `#1046`).
    #[serde(default)]
    pub(crate) diag_shadow_refreshes: u64,
    /// Out-of-span writes detected strictly in synthetic bounded canary verification (`#1015`).
    #[serde(default)]
    pub(crate) diag_shadow_overshoot_writes: u64,
    /// Number of immediate shadow initial-fill copy submissions executed (`#1046`).
    #[serde(default)]
    pub(crate) diag_shadow_initial_fill_submits: u64,
    /// Cumulative wall-clock microseconds spent submitting and waiting on immediate shadow initial-fill copies (`#1046`).
    #[serde(default)]
    pub(crate) diag_shadow_initial_fill_us_total: u64,
    /// Largest single immediate shadow initial-fill submit+wait duration in microseconds (`#1046`).
    #[serde(default)]
    pub(crate) diag_shadow_initial_fill_us_max: u64,
    /// Shadow-aware buffer copies whose `src` read at least one sub-span from `S_shadow` (`#1062`).
    #[serde(default)]
    pub(crate) diag_shadow_copy_src_shadow_hits: u64,
    /// Shadow-aware buffer copies from a shadowed `src` slab that read at least one sub-span from
    /// live guest memory (`#1062`).
    #[serde(default)]
    pub(crate) diag_shadow_copy_src_guest_fallbacks: u64,
    /// Shadow-aware buffer copies whose `src` split across both `S_shadow` and live guest memory
    /// (`#1064`).
    #[serde(default)]
    pub(crate) diag_shadow_copy_hybrid_splits: u64,
    /// Submit-time Loop 3 scan: scans (`#1157`).
    #[serde(default)]
    pub(crate) diag_shadow_submit_scan_scans: u64,
    /// Submit-time Loop 3 scan: addresses found (`#1157`).
    #[serde(default)]
    pub(crate) diag_shadow_submit_scan_addresses_found: u64,
    /// Submit-time Loop 3 scan: ranges promoted (`#1157`).
    #[serde(default)]
    pub(crate) diag_shadow_submit_scan_ranges_promoted: u64,
    /// Submit-time Loop 3 scan: lists replayed (`#1157`).
    #[serde(default)]
    pub(crate) diag_shadow_submit_scan_lists_replayed: u64,
    /// Submit-time Loop 3 scan: still zero (`#1157`).
    #[serde(default)]
    pub(crate) diag_shadow_submit_scan_still_zero: u64,
    /// Submit-time Loop 3 scan: refusals (`#1157`).
    #[serde(default)]
    pub(crate) diag_shadow_submit_scan_refusals: u64,
    /// The part of `refusals` caused by the shadow memory bound. (`#1157`)
    #[serde(default)]
    pub(crate) diag_shadow_submit_scan_memory_refusals: u64,
    /// Command lists replayed because their VA table predated a submit-time promotion. (`#1157`)
    #[serde(default)]
    pub(crate) diag_shadow_submit_scan_stale_lists: u64,
    /// Submit-time Loop 3 scan: records dropped (`#1157`).
    #[serde(default)]
    pub(crate) diag_shadow_submit_scan_records_dropped: u64,
    /// Submit-time Loop 3 scan: failures (`#1157`).
    #[serde(default)]
    pub(crate) diag_shadow_submit_scan_failures: u64,
    /// Submit-time Loop 3 scan: bytes allocated (`#1157`).
    #[serde(default)]
    pub(crate) diag_shadow_submit_scan_bytes_allocated: u64,
    /// Submit-time Loop 3 scan: cpu us (`#1157`).
    #[serde(default)]
    pub(crate) diag_shadow_submit_scan_cpu_us: u64,
    /// Number of VA-translated compute dispatches cleanly skipped by `NYXIA_RT_STAGE` /
    /// `NYXIA_RT_ALLOW_PSO` / `NYXIA_RT_DENY_PSO`.
    #[serde(default)]
    pub(crate) rt_stage_gated_dispatches_skipped: u64,
    /// Calls to each Xbox-origin command-list slot `27..=31`, in slot order. What these
    /// slots do is not identified, so a call records nothing.
    #[serde(default)]
    pub(crate) xbox_pre_heaps_slot_calls: [u64; 5],
    /// Root constant calls that carried more words than their parameter holds.
    #[serde(default)]
    pub(crate) root_constants_truncated: u64,
    /// Root constant calls made before a root signature was set for that bind point.
    #[serde(default)]
    pub(crate) root_constants_no_root_signature: u64,
    /// Root constant calls whose index names no root constants parameter.
    #[serde(default)]
    pub(crate) root_constants_no_parameter: u64,
    /// Root constant calls to a parameter of zero or too many dwords.
    #[serde(default)]
    pub(crate) root_constants_parameter_size: u64,
    /// Root constant calls that carried no words.
    #[serde(default)]
    pub(crate) root_constants_empty: u64,
    /// Root constant calls whose offset is at or past the end of the parameter.
    #[serde(default)]
    pub(crate) root_constants_offset_past_end: u64,
    /// Root constant calls with a null source pointer.
    #[serde(default)]
    pub(crate) root_constants_null_source: u64,
    /// `ExecuteBundle` calls on Windows-origin lists, which are not executed. Xbox-origin
    /// lists are not covered: which of their slots takes the call is not identified.
    #[serde(default)]
    pub(crate) windows_execute_bundle_calls: u64,
    /// `IASetVertexBuffers` calls that unbound a bound slot, which keeps its binding.
    #[serde(default)]
    pub(crate) ia_vertex_buffer_unbind_unsupported: u64,
    /// `OMSetRenderTargets` calls ignored because a null slot comes before a bound one.
    #[serde(default)]
    pub(crate) sparse_render_target_unsupported: u64,
    /// `CopyTiles` calls that did nothing.
    #[serde(default)]
    pub(crate) copy_tiles_unsupported: u64,
    /// `DiscardResource` calls that did nothing.
    #[serde(default)]
    pub(crate) discard_resource_unsupported: u64,
    /// Total `CreatePipelineState` / graphics PSO stream rejections recorded (always-on).
    #[serde(default)]
    pub(crate) pso_stream_rejects: u64,
    /// `CreatePipelineState` rejections for non-empty `AS`/`MS` mesh-stage subobjects (`24`/`25`).
    #[serde(default)]
    pub(crate) pso_stream_rejects_mesh_stage: u64,
    /// `CreatePipelineState` rejections for MS-only mesh streams (e.g. host lacks `mesh_shaders`).
    #[serde(default)]
    pub(crate) pso_stream_rejects_mesh_only: u64,
    /// `CreatePipelineState` rejections for AS+MS or AS-only streams (`E_NOTIMPL`).
    #[serde(default)]
    pub(crate) pso_stream_rejects_amp_mesh: u64,
    /// `CreatePipelineState` rejections for `unsupported_depth_bounds`.
    #[serde(default)]
    pub(crate) pso_stream_rejects_depth_bounds: u64,
    /// `CreatePipelineState` / graphics PSO rejections for `missing_ps`.
    #[serde(default)]
    pub(crate) pso_stream_rejects_missing_ps: u64,
    /// Calls of CreateGraphicsPipelineState (slot 10), whatever their result.
    #[serde(default)]
    pub(crate) pso_calls_graphics_desc: u64,
    /// Calls of CreateComputePipelineState (slot 11), whatever their result.
    #[serde(default)]
    pub(crate) pso_calls_compute_desc: u64,
    /// Calls of CreatePipelineState (slot 47), whatever their result.
    #[serde(default)]
    pub(crate) pso_calls_stream: u64,
    /// Calls of CreateComputePipelineStateX (slot 62), whatever their result.
    #[serde(default)]
    pub(crate) pso_calls_compute_x: u64,
    /// Calls of the console stream entry (slot 86), whatever their result.
    #[serde(default)]
    pub(crate) pso_calls_stream_x: u64,
    /// Count of distinct MS bytecode digests seen at `CreatePipelineState` (bounded; count only).
    #[serde(default)]
    pub(crate) mesh_pso_unique_ms_hashes: u64,
    /// Count of distinct AS bytecode digests seen at `CreatePipelineState` (bounded; count only).
    #[serde(default)]
    pub(crate) mesh_pso_unique_as_hashes: u64,
    /// Number of `SetPipelineState` binds targeting a mesh PSO (live or unavailable).
    #[serde(default)]
    pub(crate) mesh_pso_binds: u64,
    /// Number of `ExecuteIndirect(DispatchMesh)` draws recorded.
    #[serde(default)]
    pub(crate) mesh_draws_recorded: u64,
    /// Number of `ExecuteIndirect(DispatchMesh)` draws skipped or rejected.
    #[serde(default)]
    pub(crate) mesh_draws_skipped: u64,
    /// Microseconds spent translating guest shader bytecode to SPIR-V inside `Create*PipelineState` for graphics PSOs (includes shader-cache hits).
    #[serde(default)]
    pub(crate) shader_translate_us_graphics: u64,
    /// Microseconds spent translating guest shader bytecode to SPIR-V inside `Create*PipelineState` for mesh PSOs (includes shader-cache hits).
    #[serde(default)]
    pub(crate) shader_translate_us_mesh: u64,
    /// Microseconds spent translating guest shader bytecode to SPIR-V inside `Create*PipelineState` for compute PSOs (includes shader-cache hits).
    #[serde(default)]
    pub(crate) shader_translate_us_compute: u64,
    /// Microseconds spent inside host Vulkan pipeline creation for graphics PSOs (eager at `Create*` or on demand at first bind).
    #[serde(default)]
    pub(crate) host_pipeline_create_us_graphics: u64,
    /// Microseconds spent inside host Vulkan pipeline creation for mesh PSOs (eager at `Create*` or on demand at first bind).
    #[serde(default)]
    pub(crate) host_pipeline_create_us_mesh: u64,
    /// Microseconds spent inside host Vulkan pipeline creation for compute PSOs (eager at `Create*` or on demand at first bind).
    #[serde(default)]
    pub(crate) host_pipeline_create_us_compute: u64,
    /// Successful guest `Create*PipelineState` calls returning a live graphics PSO (independent of host materialization).
    #[serde(default)]
    pub(crate) pso_created_total_graphics: u64,
    /// Successful guest `Create*PipelineState` calls returning a live mesh PSO (independent of host materialization).
    #[serde(default)]
    pub(crate) pso_created_total_mesh: u64,
    /// Successful guest `Create*PipelineState` calls returning a live compute PSO (independent of host materialization).
    #[serde(default)]
    pub(crate) pso_created_total_compute: u64,
    /// Distinct canonical graphics pipeline templates created (canonical-registry misses).
    #[serde(default)]
    pub(crate) pso_unique_canonical_graphics: u64,
    /// Distinct canonical mesh pipeline templates created (canonical-registry misses).
    #[serde(default)]
    pub(crate) pso_unique_canonical_mesh: u64,
    /// Distinct canonical compute pipeline templates created (canonical-registry misses).
    #[serde(default)]
    pub(crate) pso_unique_canonical_compute: u64,
    /// Host pipeline objects created for graphics PSOs (one per materialized topology variant).
    #[serde(default)]
    pub(crate) pso_materialized_graphics: u64,
    /// Host pipeline objects created for mesh PSOs (one per materialized topology variant).
    #[serde(default)]
    pub(crate) pso_materialized_mesh: u64,
    /// Host pipeline objects created for compute PSOs (one per materialized topology variant).
    #[serde(default)]
    pub(crate) pso_materialized_compute: u64,
    /// Host graphics pipelines materialized on demand (leader only).
    #[serde(default)]
    pub(crate) pso_materialized_demand_graphics: u64,
    /// Host mesh pipelines materialized on demand (leader only).
    #[serde(default)]
    pub(crate) pso_materialized_demand_mesh: u64,
    /// Host compute pipelines materialized on demand (leader only).
    #[serde(default)]
    pub(crate) pso_materialized_demand_compute: u64,
    /// Host graphics pipelines materialized by background prewarm (leader only).
    #[serde(default)]
    pub(crate) pso_materialized_prewarm_graphics: u64,
    /// Host mesh pipelines materialized by background prewarm (leader only).
    #[serde(default)]
    pub(crate) pso_materialized_prewarm_mesh: u64,
    /// Host compute pipelines materialized by background prewarm (leader only).
    #[serde(default)]
    pub(crate) pso_materialized_prewarm_compute: u64,
    /// Host graphics pipelines materialized eagerly inside `Create*PipelineState`.
    #[serde(default)]
    pub(crate) pso_materialized_eager_graphics: u64,
    /// Host mesh pipelines materialized eagerly inside `Create*PipelineState`.
    #[serde(default)]
    pub(crate) pso_materialized_eager_mesh: u64,
    /// Host compute pipelines materialized eagerly inside `Create*PipelineState`.
    #[serde(default)]
    pub(crate) pso_materialized_eager_compute: u64,
    /// Microseconds spent in demand host graphics pipeline creation (leader only).
    #[serde(default)]
    pub(crate) host_create_us_demand_graphics: u64,
    /// Microseconds spent in demand host mesh pipeline creation (leader only).
    #[serde(default)]
    pub(crate) host_create_us_demand_mesh: u64,
    /// Microseconds spent in demand host compute pipeline creation (leader only).
    #[serde(default)]
    pub(crate) host_create_us_demand_compute: u64,
    /// Microseconds spent in prewarm host graphics pipeline creation (leader only).
    #[serde(default)]
    pub(crate) host_create_us_prewarm_graphics: u64,
    /// Microseconds spent in prewarm host mesh pipeline creation (leader only).
    #[serde(default)]
    pub(crate) host_create_us_prewarm_mesh: u64,
    /// Microseconds spent in prewarm host compute pipeline creation (leader only).
    #[serde(default)]
    pub(crate) host_create_us_prewarm_compute: u64,
    /// Microseconds spent in eager host graphics pipeline creation.
    #[serde(default)]
    pub(crate) host_create_us_eager_graphics: u64,
    /// Microseconds spent in eager host mesh pipeline creation.
    #[serde(default)]
    pub(crate) host_create_us_eager_mesh: u64,
    /// Microseconds spent in eager host compute pipeline creation.
    #[serde(default)]
    pub(crate) host_create_us_eager_compute: u64,
    /// High-water mark of concurrent host pipeline creation calls across all stages.
    #[serde(default)]
    pub(crate) host_create_inflight_peak_total: u64,
    /// High-water mark of concurrent host graphics pipeline creation calls.
    #[serde(default)]
    pub(crate) host_create_inflight_peak_graphics: u64,
    /// High-water mark of concurrent host mesh pipeline creation calls.
    #[serde(default)]
    pub(crate) host_create_inflight_peak_mesh: u64,
    /// High-water mark of concurrent host compute pipeline creation calls.
    #[serde(default)]
    pub(crate) host_create_inflight_peak_compute: u64,
    /// Host graphics pipeline creation calls that overlapped another in-flight graphics call.
    #[serde(default)]
    pub(crate) host_create_overlapping_calls_graphics: u64,
    /// Host mesh pipeline creation calls that overlapped another in-flight mesh call.
    #[serde(default)]
    pub(crate) host_create_overlapping_calls_mesh: u64,
    /// Host compute pipeline creation calls that overlapped another in-flight compute call.
    #[serde(default)]
    pub(crate) host_create_overlapping_calls_compute: u64,
    /// Largest single host graphics pipeline creation call duration in microseconds.
    #[serde(default)]
    pub(crate) host_create_duration_us_max_graphics: u64,
    /// Largest single host mesh pipeline creation call duration in microseconds.
    #[serde(default)]
    pub(crate) host_create_duration_us_max_mesh: u64,
    /// Largest single host compute pipeline creation call duration in microseconds.
    #[serde(default)]
    pub(crate) host_create_duration_us_max_compute: u64,
    /// Compact log4-ms duration histogram across all host pipeline creation calls
    /// (`<1, 1-4, 4-16, 16-64, 64-256, 256-1024, 1024-4096, >=4096 ms`).
    #[serde(default)]
    pub(crate) host_create_duration_hist_buckets: [u64; 8],
    /// Distinct graphics templates/PSOs bound at least once.
    #[serde(default)]
    pub(crate) pso_bound_unique_graphics: u64,
    /// Distinct mesh templates/PSOs bound at least once.
    #[serde(default)]
    pub(crate) pso_bound_unique_mesh: u64,
    /// Distinct compute templates/PSOs bound at least once.
    #[serde(default)]
    pub(crate) pso_bound_unique_compute: u64,
    /// Host pipeline materializations performed on demand at first bind/draw.
    #[serde(default)]
    pub(crate) pso_demand_compile_count: u64,
    /// Total caller-observed demand-compile stall in microseconds.
    #[serde(default)]
    pub(crate) pso_demand_compile_us_total: u64,
    /// Largest caller-observed demand-compile stall in microseconds.
    #[serde(default)]
    pub(crate) pso_demand_compile_us_max: u64,
    /// Log2 microsecond histogram of demand-compile stalls (bucket i is [2^i, 2^(i+1)) us;
    /// the last bucket is unbounded) for computing first-use stall percentiles.
    #[serde(default)]
    pub(crate) pso_demand_compile_hist_buckets: [u64; 24],
    /// Deferred host materialization failures latched as command-list recording errors.
    #[serde(default)]
    pub(crate) pso_deferred_create_errors: u64,
    /// Background prewarm jobs accepted into the bounded queue.
    #[serde(default)]
    pub(crate) pso_prewarm_enqueued: u64,
    /// Background prewarm jobs that led a host pipeline compile.
    #[serde(default)]
    pub(crate) pso_prewarm_completed: u64,
    /// Prewarm requests that found the pipeline already materialized or in flight (coalesced).
    #[serde(default)]
    pub(crate) pso_prewarm_deduped_or_already_ready: u64,
    /// Prewarm requests dropped because the bounded queue was full or shut down.
    #[serde(default)]
    pub(crate) pso_prewarm_dropped: u64,
    /// Prewarm jobs whose host compile failed.
    #[serde(default)]
    pub(crate) pso_prewarm_failed: u64,
    /// Configured prewarm worker thread count (gauge).
    #[serde(default)]
    pub(crate) pso_prewarm_worker_count: u64,
    /// High-water mark of simultaneously executing prewarm workers.
    #[serde(default)]
    pub(crate) pso_prewarm_active_workers_peak: u64,
    /// Cumulative prewarm worker busy time in microseconds across all workers.
    #[serde(default)]
    pub(crate) pso_prewarm_worker_busy_us_total: u64,
    /// High-water mark of queued prewarm jobs waiting for a worker.
    #[serde(default)]
    pub(crate) pso_prewarm_queue_depth_peak: u64,
    /// Times a prewarm worker waited because memory pressure capped concurrency (including pause at 0).
    #[serde(default)]
    pub(crate) pso_prewarm_throttled_waits: u64,
    /// Most recent dynamic prewarm worker concurrency limit derived from memory headroom (gauge).
    #[serde(default)]
    pub(crate) pso_prewarm_effective_limit: u64,
    /// Active tri-state `NYXIA_PREWARM_COLD_COMPUTE` policy gauge (`0` = auto, `1` = force off,
    /// `2` = force on).
    #[serde(default)]
    pub(crate) pso_prewarm_cold_compute_mode: u64,
    /// Persistent usage-journal entries loaded at device attach (count only).
    #[serde(default)]
    pub(crate) usage_journal_loaded: u64,
    /// Newly created canonical templates the usage journal had a record for.
    #[serde(default)]
    pub(crate) usage_journal_matched_on_create: u64,
    /// Journal-driven prewarm jobs accepted into the bounded queue.
    #[serde(default)]
    pub(crate) usage_journal_prewarm_enqueued: u64,
    /// Journal-prewarmed pipelines already compiled when first bound.
    #[serde(default)]
    pub(crate) usage_journal_prewarmed_before_bind: u64,
    /// Journal-prewarmed pipelines compiled but not (yet) bound (live gauge).
    #[serde(default)]
    pub(crate) usage_journal_prewarmed_unused: u64,
    /// Demand compiles of pipelines the loaded (non-empty) journal did not predict.
    #[serde(default)]
    pub(crate) usage_journal_unexpected_demand_compiles: u64,
}
