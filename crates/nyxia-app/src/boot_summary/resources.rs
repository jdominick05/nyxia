use serde::{Deserialize, Serialize};

/// Live, peak, and cumulative lifecycle counters for a single host resource kind.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ResourceCounterSummary {
    /// Currently live handles tracked by `SessionHostGpu`.
    pub(crate) live: u64,
    /// High-water mark of simultaneously live handles.
    pub(crate) peak: u64,
    /// Cumulative successful creations tracked.
    pub(crate) created: u64,
    /// Cumulative destructions of tracked live handles.
    pub(crate) destroyed: u64,
}

/// Host GPU resource telemetry snapshot captured from `SessionHostGpu`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct HostResourcesSummary {
    /// Tracked command lists.
    pub(crate) command_lists: ResourceCounterSummary,
    /// Tracked buffers (committed, imported, reserved, and placed).
    pub(crate) buffers: ResourceCounterSummary,
    /// Tracked textures (committed, reserved, and placed).
    pub(crate) textures: ResourceCounterSummary,
    /// Tracked texture views.
    pub(crate) texture_views: ResourceCounterSummary,
    /// Tracked graphics and mesh pipelines.
    pub(crate) graphics_pipelines: ResourceCounterSummary,
    /// Tracked compute pipelines.
    pub(crate) compute_pipelines: ResourceCounterSummary,
    /// Tracked explicit memory heaps.
    pub(crate) heaps: ResourceCounterSummary,
    /// Tracked descriptor heaps.
    pub(crate) descriptor_heaps: ResourceCounterSummary,
    /// Tracked fences.
    pub(crate) fences: ResourceCounterSummary,
    /// Tracked root signatures.
    pub(crate) root_signatures: ResourceCounterSummary,
    /// Live dedicated/virtual buffer bytes (excluding placed buffers).
    pub(crate) live_buffer_bytes: u64,
    /// Peak dedicated/virtual buffer bytes (excluding placed buffers).
    pub(crate) peak_buffer_bytes: u64,
    /// Live estimated mip-chain texture bytes (excluding placed textures).
    pub(crate) live_texture_estimated_bytes: u64,
    /// Peak estimated mip-chain texture bytes (excluding placed textures).
    pub(crate) peak_texture_estimated_bytes: u64,
    /// Live explicit memory heap bytes.
    pub(crate) live_heap_bytes: u64,
    /// Peak explicit memory heap bytes.
    pub(crate) peak_heap_bytes: u64,
}

/// `NOBC+FSSM` shader emission counts by strict vs fallback policy during a boot probe.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct FssmShaderCompilationSummary {
    /// Successful emissions under default `Strict` + `BvhMode::Refuse`.
    pub(crate) strict_ok: u64,
    /// Successful emissions that required `HelperLanePolicy::Approximate`.
    pub(crate) approx_fallback_ok: u64,
    /// Successful emissions that lowered `image_bvh*_intersect_ray` via
    /// `BvhMode::Software` under `HelperLanePolicy::Strict`.
    #[serde(default)]
    pub(crate) bvh_software_ok: u64,
    /// Successful emissions that required `HelperLanePolicy::Approximate` and
    /// lowered `image_bvh*_intersect_ray` via `BvhMode::Software`.
    #[serde(default)]
    pub(crate) approx_and_bvh_software_ok: u64,
    /// Successful emissions that required `BvhMode::StubMiss` (traversal not performed).
    pub(crate) bvh_stub_fallback_ok: u64,
    /// Successful emissions that required both `Approximate` and `BvhMode::StubMiss`.
    pub(crate) approx_and_bvh_stub_ok: u64,
}

const _: () = assert!(nyxia_d3d12::trace::UPLOAD_FLUSH_LATENCY_BUCKET_COUNT == 6);

/// Mapped upload buffer flush telemetry counters captured during a boot probe.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct UploadFlushSummary {
    /// Total upload flush calls (`submit_flush_calls + unmap_flush_calls`).
    pub(crate) upload_flush_calls: u64,
    /// Upload flush batch calls triggered by `ExecuteCommandLists`.
    pub(crate) submit_flush_calls: u64,
    /// Upload flush calls triggered by `ID3D12Resource::Unmap`.
    pub(crate) unmap_flush_calls: u64,
    /// Total individual buffer host writes performed.
    pub(crate) upload_flush_buffers: u64,
    /// Total bytes written to host upload buffers (`shadow_bytes + guest_va_sync_bytes`).
    pub(crate) upload_flush_bytes: u64,
    /// Bytes flushed from shadow-buffered `Upload` resources.
    pub(crate) shadow_bytes: u64,
    /// Bytes flushed from `GuestVaSync` UMA upload resources.
    pub(crate) guest_va_sync_bytes: u64,
    /// Cumulative wall microseconds spent flushing upload buffers.
    pub(crate) upload_flush_us: u64,
    /// Peak bytes flushed in a single `ExecuteCommandLists` submission.
    pub(crate) max_submission_flush_bytes: u64,
    /// Peak buffers flushed in a single `ExecuteCommandLists` submission.
    pub(crate) max_submission_flush_buffers: u64,
    /// Peak wall microseconds spent flushing in a single `ExecuteCommandLists` submission.
    pub(crate) max_submission_flush_us: u64,
    /// Upload buffers skipped because zero dirty bytes were pending.
    pub(crate) upload_flush_skipped_clean: u64,
    /// Cumulative wall microseconds spent in `ExecuteCommandLists` submit-batch upload flushes.
    #[serde(default)]
    pub(crate) submit_flush_us: u64,
    /// Cumulative wall microseconds spent in `ID3D12Resource::Unmap` upload flushes.
    #[serde(default)]
    pub(crate) unmap_flush_us: u64,
    /// Flush call counts bucketed by duration (`<100us`, `100us..1ms`, `1ms..10ms`,
    /// `10ms..100ms`, `100ms..500ms`, `>=500ms`).
    #[serde(default)]
    pub(crate) latency_buckets: [u64; 6],
    /// Longest single flush duration observed (microseconds) exceeding baseline (`0` otherwise).
    #[serde(default)]
    pub(crate) worst_flush_us: u64,
    /// Total bytes flushed during the worst-duration flush event (`0` if baseline not exceeded).
    #[serde(default)]
    pub(crate) worst_flush_bytes: u64,
    /// Number of buffers flushed during the worst-duration flush event (`0` if baseline not exceeded).
    #[serde(default)]
    pub(crate) worst_flush_buffers: u64,
    /// Largest single buffer flushed during the worst-duration flush event (`0` if baseline not exceeded).
    #[serde(default)]
    pub(crate) worst_single_buffer_bytes: u64,
    /// Cumulative wall microseconds spent on clean-only upload-flush scans.
    #[serde(default)]
    pub(crate) clean_scan_us: u64,
    /// Cumulative wall microseconds spent preparing/detiling dirty Xbox UMA textures (measured
    /// once around the prepare phase, never summed across parallel workers).
    #[serde(default)]
    pub(crate) texture_prepare_us: u64,
    /// Cumulative wall microseconds spent mapping staging buffers and submitting texture upload
    /// batches.
    #[serde(default)]
    pub(crate) texture_staging_submit_us: u64,
    /// Cumulative wall microseconds spent synchronizing shadow and `GuestVaSync` upload buffers.
    #[serde(default)]
    pub(crate) buffer_sync_us: u64,
}

/// Guest resource lifecycle, live/peak residency, and CPU shadow duplication profile.
///
/// Distinct from `HostResourcesSummary` (`SessionHostResourceStats`): do not sum byte totals
/// across the two structures. Peak fields report `0` when the session did not exceed baseline.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ResourceMemoryProfileSummary {
    /// Cumulative guest buffer resources created.
    pub(crate) buffers_created: u64,
    /// Cumulative guest buffer resources destroyed.
    pub(crate) buffers_destroyed: u64,
    /// Current live logical buffer bytes (aliased views contribute `0`).
    pub(crate) buffers_live_bytes: u64,
    /// Peak observed live logical buffer bytes exceeding baseline (`0` otherwise).
    pub(crate) buffers_peak_bytes: u64,
    /// Current live host-side CPU shadow/snapshot bytes allocated for buffers.
    pub(crate) buffer_cpu_shadow_bytes: u64,
    /// Peak observed host-side CPU shadow/snapshot bytes for buffers exceeding baseline.
    pub(crate) buffer_cpu_shadow_peak_bytes: u64,
    /// Cumulative guest texture resources created.
    pub(crate) textures_created: u64,
    /// Cumulative guest texture resources destroyed.
    pub(crate) textures_destroyed: u64,
    /// Current live estimated mip-chain bytes across guest textures.
    pub(crate) textures_live_bytes: u64,
    /// Peak observed live estimated mip-chain bytes across guest textures exceeding baseline.
    pub(crate) textures_peak_bytes: u64,
    /// Current live host-side CPU shadow/snapshot bytes allocated for textures.
    pub(crate) texture_cpu_shadow_bytes: u64,
    /// Peak observed host-side CPU shadow/snapshot bytes for textures exceeding baseline.
    pub(crate) texture_cpu_shadow_peak_bytes: u64,
    /// Cumulative reserved (`CreateReservedResource*`) guest resources created.
    pub(crate) reserved_created: u64,
    /// Cumulative reserved guest resources destroyed.
    pub(crate) reserved_destroyed: u64,
}

impl ResourceMemoryProfileSummary {
    /// Construct a summary from a `ResourceMemoryProfileSnapshot` (or delta snapshot).
    pub(crate) fn from_snapshot(
        snapshot: nyxia_d3d12::trace::ResourceMemoryProfileSnapshot,
    ) -> Self {
        Self {
            buffers_created: snapshot.buffers_created,
            buffers_destroyed: snapshot.buffers_destroyed,
            buffers_live_bytes: snapshot.buffers_live_bytes,
            buffers_peak_bytes: snapshot.buffers_peak_bytes,
            buffer_cpu_shadow_bytes: snapshot.buffer_cpu_shadow_bytes,
            buffer_cpu_shadow_peak_bytes: snapshot.buffer_cpu_shadow_peak_bytes,
            textures_created: snapshot.textures_created,
            textures_destroyed: snapshot.textures_destroyed,
            textures_live_bytes: snapshot.textures_live_bytes,
            textures_peak_bytes: snapshot.textures_peak_bytes,
            texture_cpu_shadow_bytes: snapshot.texture_cpu_shadow_bytes,
            texture_cpu_shadow_peak_bytes: snapshot.texture_cpu_shadow_peak_bytes,
            reserved_created: snapshot.reserved_created,
            reserved_destroyed: snapshot.reserved_destroyed,
        }
    }
}
