//! Revocable [`HostGpu`] proxy for deterministic session teardown.
//!
//! [`SessionHostGpu`] wraps a session's `Arc<dyn HostGpu>` so a session owner
//! (such as `--boot-probe` or a future GUI launcher) can revoke future GPU calls,
//! optionally quiesce via `wait_idle()`, and drop the underlying `VkHost`
//! (`vkDestroyDevice`) on every exit path — even if guest code leaks D3D12 COM
//! objects that hold `Arc<SessionHostGpu>` references.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

#[cfg(doc)]
use gantry_host_api::MappedRange;
use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
use gantry_host_api::{BufferId, CommandListId, FenceId, GpuError, GpuResult, HostGpu, HostToken};

mod counters;
mod host_gpu_impl;
#[cfg(test)]
mod tests;

use counters::ResourceTracker;

use crate::frame_cost::{
    self, Breakdown,
    gpu::{GpuCounts, GpuTimer, SpanKind},
};
pub(crate) use counters::estimate_texture_bytes;
pub use counters::{ResourceCounterSnapshot, SessionHostResourceStats};

/// Whether `error`, returned by a call on `host`, can only be a closed session's refusal.
///
/// The kind alone does not say so: a live host's loss, or a queue that failed for another reason,
/// is `DeviceLost` too. So the host is asked about a fence that cannot exist: a closed
/// [`SessionHostGpu`] refuses every call with `DeviceLost`, a live host answers otherwise.
pub(crate) fn refused_by_closed_session(host: &dyn HostGpu, error: &GpuError) -> bool {
    matches!(error, GpuError::DeviceLost)
        && matches!(
            host.fence_value(CLOSED_PROBE_FENCE),
            Err(GpuError::DeviceLost)
        )
}

/// A fence no host creates. Asking a closed session about it is not worth one of its lines.
const CLOSED_PROBE_FENCE: FenceId = FenceId::new(u32::MAX, u32::MAX);

/// Most `session_host closed` lines printed per session.
const MAX_CLOSED_CALL_LINES: u64 = 8;

static NEXT_SESSION_HOST_TOKEN: AtomicU64 = AtomicU64::new(0x5345_5353_0000_0001);

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct MappingKey {
    buffer: BufferId,
    offset: u64,
    len: u64,
    address: usize,
}

struct ActiveMapping {
    inner: Arc<dyn HostGpu>,
    inner_token: HostToken,
}

/// Revocable wrapper around an `Arc<dyn HostGpu>`.
///
/// While active, every [`HostGpu`] method forwards directly to the inner host
/// without holding any internal mutex across the forwarded call. Once
/// [`shutdown`](Self::shutdown) or [`shutdown_quiesce`](Self::shutdown_quiesce)
/// is called:
/// - metadata getters (`adapter_info`, `features`, `device_info`) return cached
///   snapshots without failing or panicking;
/// - `host_memory_import_alignment`, `memory_budget_usage` and `memory_stats` return `None`;
/// - `destroy_*` and `descriptors_written` become no-ops;
/// - every `GpuResult<T>` method returns `Err(GpuError::DeviceLost)`;
/// - [`resource_stats`](Self::resource_stats) continues returning the final
///   live, peak, and cumulative handle counters and byte estimates;
/// - any previously returned [`MappedRange`] keeps its inner `Arc<dyn HostGpu>`
///   alive until `unmap_buffer` completes, preventing use-after-free across a
///   concurrent shutdown.
pub struct SessionHostGpu {
    revoked: AtomicBool,
    inner: Mutex<Option<Arc<dyn HostGpu>>>,
    adapter_info: AdapterInfo,
    features: Features,
    cached_device_info: DeviceInfo,
    session_token: HostToken,
    active_mappings: Mutex<HashMap<MappingKey, ActiveMapping>>,
    resources: Mutex<ResourceTracker>,
    /// Lists submitted since their last begin, to count the begins that may need a new pool.
    submitted_lists: Mutex<HashSet<CommandListId>>,
    pipeline_creations: Arc<AtomicU64>,
    in_flight_compiles: Arc<AtomicU64>,
    refused_after_close: AtomicU64,
    /// Created on first use when GPU frame timing is on.
    gpu_timer: OnceLock<Arc<GpuTimer>>,
}

impl SessionHostGpu {
    /// Wrap `inner`, caching static metadata (`adapter_info`, `features`, and
    /// fallback `device_info`) and assigning a unique [`HostToken`].
    #[must_use]
    pub fn new(inner: Arc<dyn HostGpu>) -> Self {
        let adapter_info = inner.adapter_info().clone();
        let features = *inner.features();
        let cached_device_info = inner.device_info();
        let session_token = HostToken::new(NEXT_SESSION_HOST_TOKEN.fetch_add(1, Ordering::Relaxed));
        Self {
            revoked: AtomicBool::new(false),
            inner: Mutex::new(Some(inner)),
            adapter_info,
            features,
            cached_device_info,
            session_token,
            active_mappings: Mutex::new(HashMap::new()),
            resources: Mutex::new(ResourceTracker::default()),
            submitted_lists: Mutex::default(),
            pipeline_creations: Arc::new(AtomicU64::new(0)),
            in_flight_compiles: Arc::new(AtomicU64::new(0)),
            refused_after_close: AtomicU64::new(0),
            gpu_timer: OnceLock::new(),
        }
    }

    /// Return a shared counter incremented on every successful host pipeline creation.
    ///
    /// Used by persistent `VkPipelineCache` savers to skip redundant multi-GiB
    /// `vkGetPipelineCacheData` serialization on clean exits where no new
    /// pipelines were created since seeding.
    #[must_use]
    pub fn pipeline_creations_counter(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.pipeline_creations)
    }

    /// Return a shared counter of host pipeline creations currently in flight for this session.
    #[must_use]
    pub fn in_flight_compiles_counter(&self) -> Arc<AtomicU64> {
        Arc::clone(&self.in_flight_compiles)
    }

    /// Return the number of host pipeline creations currently in flight for this session.
    #[must_use]
    pub fn in_flight_compiles(&self) -> u64 {
        self.in_flight_compiles.load(Ordering::Acquire)
    }

    /// Return a snapshot of live, peak, and cumulative host resource counters
    /// and byte estimates tracked by this session.
    ///
    /// Remains readable after [`shutdown`](Self::shutdown) or
    /// [`shutdown_quiesce`](Self::shutdown_quiesce).
    #[must_use]
    pub fn resource_stats(&self) -> SessionHostResourceStats {
        self.resources
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stats
    }

    /// Non-blocking variant of [`Self::resource_stats`]. Returns `None` immediately when another
    /// thread currently holds the session resource tracker lock.
    #[must_use]
    pub fn try_resource_stats(&self) -> Option<SessionHostResourceStats> {
        let guard = match self.resources.try_lock() {
            Ok(guard) => guard,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => return None,
        };
        Some(guard.stats)
    }

    fn gpu_timer(&self, inner: &Arc<dyn HostGpu>) -> Option<&Arc<GpuTimer>> {
        frame_cost::gpu_timing_enabled()
            .then(|| self.gpu_timer.get_or_init(|| GpuTimer::new(inner)))
    }

    /// Run `record`, a copy, clear or barrier on `list`, through the GPU timer when the
    /// breakdown is on.
    fn gpu_command(
        &self,
        inner: &Arc<dyn HostGpu>,
        list: CommandListId,
        kind: SpanKind,
        tag: &'static str,
        count: impl FnOnce(&mut GpuCounts),
        record: impl FnOnce() -> GpuResult<()>,
    ) -> GpuResult<()> {
        match self.gpu_timer(inner) {
            Some(timer) if frame_cost::gpu_breakdown() != Breakdown::Off => {
                timer.command(&**inner, list, kind, tag, count, record)
            }
            _ => record(),
        }
    }

    fn track_resources<F>(&self, f: F)
    where
        F: FnOnce(&mut ResourceTracker),
    {
        let mut tracker = self.resources.lock().unwrap_or_else(|e| e.into_inner());
        f(&mut tracker);
    }

    /// Returns `true` after [`shutdown`](Self::shutdown) or
    /// [`shutdown_quiesce`](Self::shutdown_quiesce) has revoked the session.
    #[must_use]
    pub fn is_revoked(&self) -> bool {
        self.revoked.load(Ordering::Acquire)
    }

    /// Revoke future calls, attempt `wait_idle()` (ignoring errors), and drop
    /// the session's reference to the inner [`HostGpu`].
    ///
    /// Returns `true` on the first call that revoked the session, `false` on
    /// subsequent calls.
    pub fn shutdown(&self) -> bool {
        self.shutdown_quiesce(true)
    }

    /// Revoke future calls and drop the session's reference to the inner
    /// [`HostGpu`].
    ///
    /// When `quiesce` is `true`, calls `inner.wait_idle()` (ignoring any `Err`)
    /// before dropping `inner`. When `quiesce` is `false` (for example on a
    /// timeout or when a detached worker may still be blocked inside `inner`),
    /// skips `wait_idle()` so shutdown is strictly non-blocking.
    ///
    /// Returns `true` on the first call that revoked the session, `false` on
    /// subsequent calls.
    pub fn shutdown_quiesce(&self, quiesce: bool) -> bool {
        let taken = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let inner = guard.take();
            if inner.is_some() {
                self.revoked.store(true, Ordering::Release);
            }
            inner
        };
        let Some(inner) = taken else {
            return false;
        };
        if quiesce {
            let _ = inner.wait_idle();
            if let Some(timer) = self.gpu_timer.get() {
                timer.harvest();
                timer.destroy(&*inner);
            }
        }
        drop(inner);
        true
    }

    /// Revoke future calls, release tracked opaque GPU-only objects directly on
    /// the inner [`HostGpu`], and drop the session's reference to `inner`.
    ///
    /// Used before persisting a `VkPipelineCache` while another holder still
    /// keeps `Arc<VkHost>` alive: destroying live pipelines, texture views, and
    /// textures reclaims driver commit memory before `vkGetPipelineCacheData`
    /// allocates its output buffer while keeping compiled pipeline cache blobs
    /// intact.
    ///
    /// - When `quiesce` is `true`, calls `inner.wait_idle()` (ignoring any
    ///   `Err`) first so completed submissions allow immediate driver
    ///   reclamation rather than deferred retirement.
    /// - Drains only `graphics_pipelines`, `compute_pipelines`,
    ///   `texture_views`, and `textures` without mutating
    ///   [`resource_stats`](Self::resource_stats), preserving exact
    ///   pre-teardown live, peak, and cumulative counts and byte estimates.
    /// - Leaves `buffers` and `heaps` untouched because detached guest CPU
    ///   threads may still hold mapped pointers.
    /// - Destroys drained handles in strict dependency order:
    ///   `graphics_pipelines`, `compute_pipelines`, `texture_views`, then
    ///   `textures`.
    ///
    /// Returns `true` on the first call that revoked the session, `false` on
    /// subsequent calls.
    pub fn shutdown_and_release_resources(&self, quiesce: bool) -> bool {
        let taken = {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let inner = guard.take();
            if inner.is_some() {
                self.revoked.store(true, Ordering::Release);
            }
            inner
        };
        let Some(inner) = taken else {
            return false;
        };
        if quiesce {
            let _ = inner.wait_idle();
            if let Some(timer) = self.gpu_timer.get() {
                timer.harvest();
                timer.destroy(&*inner);
            }
        }
        let (graphics_pipelines, compute_pipelines, texture_views, textures) = {
            let mut tracker = self.resources.lock().unwrap_or_else(|e| e.into_inner());
            (
                std::mem::take(&mut tracker.graphics_pipelines),
                std::mem::take(&mut tracker.compute_pipelines),
                std::mem::take(&mut tracker.texture_views),
                std::mem::take(&mut tracker.textures),
            )
        };
        for pipeline in graphics_pipelines {
            inner.destroy_graphics_pipeline(pipeline);
        }
        for pipeline in compute_pipelines {
            inner.destroy_compute_pipeline(pipeline);
        }
        for view in texture_views {
            inner.destroy_texture_view(view);
        }
        for texture in textures.into_keys() {
            inner.destroy_texture(texture);
        }
        drop(inner);
        true
    }

    #[cfg(test)]
    pub(crate) fn active_mapping_count(&self) -> usize {
        self.active_mappings
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .len()
    }

    fn submitted_lists(&self) -> std::sync::MutexGuard<'_, HashSet<CommandListId>> {
        self.submitted_lists
            .lock()
            .unwrap_or_else(|p| p.into_inner())
    }

    fn inner_arc(&self) -> Option<Arc<dyn HostGpu>> {
        if self.revoked.load(Ordering::Acquire) {
            return None;
        }
        self.inner.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn require_inner(&self, call: &'static str) -> GpuResult<Arc<dyn HostGpu>> {
        self.inner_arc().ok_or_else(|| {
            if let Some(line) = self.closed_call_line(call) {
                eprintln!("{line}");
            }
            GpuError::DeviceLost
        })
    }

    /// The line for a call this wrapper refuses because the session is closed, or `None` when
    /// the line budget is spent. Only reached once the inner host is gone, so a `DeviceLost` the
    /// inner host returns itself never produces it. Printed in every run: without it a refusal
    /// reads like a lost GPU.
    fn closed_call_line(&self, call: &'static str) -> Option<String> {
        let refused = self.refused_after_close.fetch_add(1, Ordering::Relaxed) + 1;
        (refused <= MAX_CLOSED_CALL_LINES).then(|| {
            format!(
                "[nyxia-d3d12] session_host closed: call refused call={call} refused={refused} \
                 (the session was already shut down; this DeviceLost comes from the session \
                 wrapper, not from the GPU)"
            )
        })
    }
}
