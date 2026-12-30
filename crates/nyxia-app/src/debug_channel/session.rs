//! Session telemetry snapshots served by `ping`, `run_state`, and `counters`.
//!
//! All live reads use lock-free atomics or short leaf-lock snapshots and never acquire hot-path
//! command-recording, submission, or presentation locks.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::Instant;

use nyxia_d3d12::{FrameSink, SessionHostGpu, ShaderCache};
use nyxia_hle::{GuestMemoryLedger, KernelContext};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::boot_cli::{
    fault_exception_name, host_resources_summary_from_stats, milestones_summary_from_snapshot,
};
use crate::boot_summary::{
    BootFaultSummary, BootGpuMilestonesSummary, DStorageSummary, FrameCostReadOnly,
    FrameCostSummary, HostResourcesSummary, MemoryLedgerSample, SummarySnapshot,
    dstorage_telemetry_delta,
};
use crate::runtime::{LaunchSession, LaunchSessionTelemetry, RuntimeState};

use super::protocol::{PROTOCOL_VERSION, SUPPORTED_METHODS};

/// Result payload of the `ping` request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PingResult {
    pub(crate) protocol_version: u32,
    pub(crate) pid: u32,
    pub(crate) uptime_ms: u64,
    pub(crate) session_mode: String,
    pub(crate) methods: Vec<String>,
}

/// Result payload of the `run_state` request.
///
/// Fields that are unknown without adding a new lock on a hot path are omitted rather than filled
/// with placeholder values:
/// - `ms_since_last_present` is omitted before the first presented frame.
/// - `pipelines_compiling` and `shaders_translating` are omitted before the host/cache attach.
/// - Oldest compiling pipeline age/start time is not tracked today without a new hot-path lock,
///   so no field is emitted for it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct RunStateResult {
    pub(crate) state: String,
    pub(crate) session_mode: String,
    pub(crate) sampled_at_ms: u64,
    pub(crate) frame_count: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) ms_since_last_present: Option<u64>,
    pub(crate) device_lost: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) pipelines_compiling: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) shaders_translating: Option<u64>,
    pub(crate) demand_compile_in_flight: bool,
    pub(crate) faulted: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) fault_exception: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) fault_exception_code: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) exit_code: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) worker_fault_count: Option<u64>,
}

/// Live `ShaderCache` counter snapshot inside `counters.shader_cache`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ShaderCacheCounters {
    pub(crate) loaded_compiled: u64,
    pub(crate) loaded_exceeded_budget: u64,
    pub(crate) loaded_failed: u64,
    pub(crate) hits: u64,
    pub(crate) misses: u64,
    pub(crate) negative_hits: u64,
    pub(crate) budget_hits: u64,
    pub(crate) entries: u64,
    pub(crate) dirty: bool,
    pub(crate) in_memory_compressed_bytes: u64,
    pub(crate) in_memory_uncompressed_bytes: u64,
    pub(crate) in_flight_compiles: u64,
}

impl ShaderCacheCounters {
    fn try_from_cache(cache: &ShaderCache) -> Option<Self> {
        let stats = cache.try_stats()?;
        Some(Self {
            loaded_compiled: stats.loaded_compiled,
            loaded_exceeded_budget: stats.loaded_exceeded_budget,
            loaded_failed: stats.loaded_failed,
            hits: stats.hits,
            misses: stats.misses,
            negative_hits: stats.negative_hits,
            budget_hits: stats.budget_hits,
            entries: u64::try_from(stats.entries).unwrap_or(u64::MAX),
            dirty: stats.dirty,
            in_memory_compressed_bytes: stats.in_memory_compressed_bytes,
            in_memory_uncompressed_bytes: stats.in_memory_uncompressed_bytes,
            in_flight_compiles: cache.in_flight_compiles(),
        })
    }
}

/// State of one optional section in [`CountersResult`].
///
/// - [`Self::Omitted`]: section was not requested (or is disabled/unattached) and is omitted from
///   the serialized JSON object.
/// - [`Self::Null`]: section was requested and live, but a required lock was held (`try_lock`
///   returned `WouldBlock`); serialized as JSON `null` alongside an entry in
///   [`CountersResult::unavailable_reasons`].
/// - [`Self::Present`]: section payload.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) enum CounterValue<T> {
    #[default]
    Omitted,
    Null,
    Present(T),
}

impl<T> CounterValue<T> {
    pub(crate) const fn is_omitted(&self) -> bool {
        matches!(self, Self::Omitted)
    }

    pub(crate) fn from_option(opt: Option<T>) -> Self {
        match opt {
            Some(v) => Self::Present(v),
            None => Self::Omitted,
        }
    }
}

impl<T: Serialize> Serialize for CounterValue<T> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Omitted | Self::Null => serializer.serialize_none(),
            Self::Present(v) => serializer.serialize_some(v),
        }
    }
}

impl<'de, T: Deserialize<'de>> Deserialize<'de> for CounterValue<T> {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match Option::<T>::deserialize(deserializer)? {
            Some(v) => Ok(Self::Present(v)),
            None => Ok(Self::Null),
        }
    }
}

/// Fault counter snapshot inside `counters.faults`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct FaultCountersSummary {
    pub(crate) host_fault_logs: u32,
    pub(crate) guest_faults: u32,
    pub(crate) guest_breakpoints: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) worker_fault_count: Option<u64>,
    pub(crate) device_lost: bool,
}

/// Requested counter sections parsed from `counters` request `params`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CounterSections {
    pub(crate) gpu: bool,
    pub(crate) shader_cache: bool,
    pub(crate) host_resources: bool,
    pub(crate) frame_cost: bool,
    pub(crate) dstorage: bool,
    pub(crate) faults: bool,
    pub(crate) memory: bool,
}

impl CounterSections {
    pub(crate) const fn default_sections() -> Self {
        Self {
            gpu: true,
            shader_cache: true,
            host_resources: true,
            frame_cost: true,
            dstorage: true,
            faults: true,
            memory: false,
        }
    }

    pub(crate) fn from_params(params: &Value) -> Result<Self, &'static str> {
        if params.is_null() {
            return Ok(Self::default_sections());
        }
        let Some(obj) = params.as_object() else {
            return Err("counters params must be an object or null");
        };
        let Some(sections_val) = obj.get("sections") else {
            return Ok(Self::default_sections());
        };
        if sections_val.is_null() {
            return Ok(Self::default_sections());
        }
        let Some(list) = sections_val.as_array() else {
            return Err("counters 'sections' must be an array of section names");
        };
        let mut out = Self {
            gpu: false,
            shader_cache: false,
            host_resources: false,
            frame_cost: false,
            dstorage: false,
            faults: false,
            memory: false,
        };
        for item in list {
            let Some(name) = item.as_str() else {
                return Err("counters 'sections' entries must be strings");
            };
            match name {
                "gpu" => out.gpu = true,
                "shader_cache" => out.shader_cache = true,
                "host_resources" => out.host_resources = true,
                "frame_cost" => out.frame_cost = true,
                "dstorage" => out.dstorage = true,
                "faults" => out.faults = true,
                "memory" => out.memory = true,
                _ => return Err("unknown counters section name"),
            }
        }
        Ok(out)
    }
}

/// Result payload of the `counters` request.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct CountersResult {
    pub(crate) sampled_at_ms: u64,
    pub(crate) frame_count: u64,
    #[serde(default, skip_serializing_if = "CounterValue::is_omitted")]
    pub(crate) gpu: CounterValue<BootGpuMilestonesSummary>,
    #[serde(default, skip_serializing_if = "CounterValue::is_omitted")]
    pub(crate) shader_cache: CounterValue<ShaderCacheCounters>,
    #[serde(default, skip_serializing_if = "CounterValue::is_omitted")]
    pub(crate) host_resources: CounterValue<HostResourcesSummary>,
    #[serde(default, skip_serializing_if = "CounterValue::is_omitted")]
    pub(crate) frame_cost: CounterValue<FrameCostSummary>,
    #[serde(default, skip_serializing_if = "CounterValue::is_omitted")]
    pub(crate) dstorage: CounterValue<DStorageSummary>,
    #[serde(default, skip_serializing_if = "CounterValue::is_omitted")]
    pub(crate) faults: CounterValue<FaultCountersSummary>,
    #[serde(default, skip_serializing_if = "CounterValue::is_omitted")]
    pub(crate) memory: CounterValue<MemoryLedgerSample>,
    /// Why any requested section was returned as `null` instead of blocking on a held lock.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub(crate) unavailable_reasons: BTreeMap<String, String>,
}

/// Read-only data provider queried by [`super::DebugChannelServer`].
///
/// Implemented by [`DebugSessionView`] for live sessions and by synthetic fakes in tests.
pub(crate) trait DebugDataProvider: Send + Sync {
    fn ping(&self) -> PingResult;
    fn run_state(&self) -> RunStateResult;
    fn counters(&self, sections: CounterSections) -> CountersResult;
}

/// Lifecycle phase of a `--boot-probe` session observed by the debug channel.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BootProbePhase {
    Starting,
    Running,
    Faulted,
    Exited,
    Timeout,
    Error,
    ShuttingDown,
}

impl BootProbePhase {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Starting => "starting",
            Self::Running => "running",
            Self::Faulted => "faulted",
            Self::Exited => "exited",
            Self::Timeout => "timeout",
            Self::Error => "error",
            Self::ShuttingDown => "shutting_down",
        }
    }
}

struct BootProbeDebugInner {
    phase: BootProbePhase,
    host: Option<Weak<SessionHostGpu>>,
    shader_cache: Option<Weak<ShaderCache>>,
    kernel: Option<Weak<KernelContext>>,
    guest_ledger: Option<Arc<GuestMemoryLedger>>,
    faulted: bool,
    fault_exception_code: Option<u32>,
    exit_code: Option<i32>,
    worker_fault_count: Option<u64>,
    stored_faults: BootFaultSummary,
}

/// Shared state handle updated by `--boot-probe` ONLY when `--debug-channel` is active.
pub(crate) struct BootProbeDebugState {
    session_started_at: Instant,
    baseline_gpu_milestones: nyxia_d3d12::trace::GpuExecutionMilestonesSnapshot,
    baseline_dstorage: nyxia_hle::dstorage::DStorageTelemetrySnapshot,
    inner: Mutex<BootProbeDebugInner>,
}

#[allow(dead_code)]
impl BootProbeDebugState {
    pub(crate) fn new(session_started_at: Instant) -> Arc<Self> {
        Arc::new(Self {
            session_started_at,
            baseline_gpu_milestones: nyxia_d3d12::trace::snapshot_gpu_execution_milestones(),
            baseline_dstorage: nyxia_hle::dstorage::dstorage_telemetry_snapshot(),
            inner: Mutex::new(BootProbeDebugInner {
                phase: BootProbePhase::Starting,
                host: None,
                shader_cache: None,
                kernel: None,
                guest_ledger: None,
                faulted: false,
                fault_exception_code: None,
                exit_code: None,
                worker_fault_count: None,
                stored_faults: BootFaultSummary::default(),
            }),
        })
    }

    pub(crate) fn attach_host(&self, host: &Arc<SessionHostGpu>) {
        self.inner.lock().unwrap_or_else(|p| p.into_inner()).host = Some(Arc::downgrade(host));
    }

    pub(crate) fn attach_shader_cache(&self, cache: &Arc<ShaderCache>) {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .shader_cache = Some(Arc::downgrade(cache));
    }

    pub(crate) fn attach_kernel(&self, kernel: &Arc<KernelContext>) {
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        guard.guest_ledger = Some(kernel.guest_memory_ledger());
        guard.kernel = Some(Arc::downgrade(kernel));
    }

    pub(crate) fn set_phase(&self, phase: BootProbePhase) {
        self.inner.lock().unwrap_or_else(|p| p.into_inner()).phase = phase;
    }

    pub(crate) fn note_fault(&self, exception_code: u32, worker_fault_count: Option<u64>) {
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        guard.phase = BootProbePhase::Faulted;
        guard.faulted = true;
        guard.fault_exception_code = Some(exception_code);
        if let Some(count) = worker_fault_count {
            guard.worker_fault_count = Some(count);
        }
        guard.stored_faults = LaunchSession::merge_veh_faults(
            guard.stored_faults,
            LaunchSession::live_veh_faults_snapshot(),
        );
    }

    pub(crate) fn note_exited(&self, exit_code: i32, worker_fault_count: Option<u64>) {
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        guard.phase = BootProbePhase::Exited;
        guard.exit_code = Some(exit_code);
        if let Some(count) = worker_fault_count {
            guard.worker_fault_count = Some(count);
        }
        guard.stored_faults = LaunchSession::merge_veh_faults(
            guard.stored_faults,
            LaunchSession::live_veh_faults_snapshot(),
        );
    }

    pub(crate) fn note_shutting_down(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        guard.phase = BootProbePhase::ShuttingDown;
        guard.stored_faults = LaunchSession::merge_veh_faults(
            guard.stored_faults,
            LaunchSession::live_veh_faults_snapshot(),
        );
    }
}

/// Live session telemetry source for `--launch` sessions.
pub(crate) struct LaunchDebugHandles {
    pub(crate) session_started_at: Instant,
    pub(crate) frame_sink: Arc<FrameSink>,
    pub(crate) state: Arc<Mutex<RuntimeState>>,
    pub(crate) telemetry: Arc<Mutex<LaunchSessionTelemetry>>,
    pub(crate) session_host: Arc<Mutex<Option<Arc<SessionHostGpu>>>>,
    pub(crate) shader_cache: Arc<Mutex<Option<Arc<ShaderCache>>>>,
    pub(crate) kernel: Arc<Mutex<Option<Weak<KernelContext>>>>,
    pub(crate) native_teardown_done: Arc<AtomicBool>,
    pub(crate) stopping: Arc<AtomicBool>,
    pub(crate) baseline_gpu_milestones: nyxia_d3d12::trace::GpuExecutionMilestonesSnapshot,
    pub(crate) baseline_dstorage: nyxia_hle::dstorage::DStorageTelemetrySnapshot,
}

enum ViewKind {
    Launch(LaunchDebugHandles),
    BootProbe(Arc<BootProbeDebugState>),
}

/// Weak/`Arc` read-only view of either a `--launch` or `--boot-probe` session.
pub(crate) struct DebugSessionView {
    kind: ViewKind,
}

impl DebugSessionView {
    pub(crate) fn from_launch(handles: LaunchDebugHandles) -> Arc<Self> {
        Arc::new(Self {
            kind: ViewKind::Launch(handles),
        })
    }

    pub(crate) fn from_boot_probe(state: Arc<BootProbeDebugState>) -> Arc<Self> {
        Arc::new(Self {
            kind: ViewKind::BootProbe(state),
        })
    }

    /// Mark a `--launch` or `--boot-probe` session as entering shutdown so concurrent `run_state`
    /// queries immediately report `"shutting_down"`.
    pub(crate) fn mark_shutting_down(&self) {
        match &self.kind {
            ViewKind::Launch(h) => h.stopping.store(true, Ordering::Release),
            ViewKind::BootProbe(bp) => bp.note_shutting_down(),
        }
    }

    fn elapsed_ms(&self) -> u64 {
        let started = match &self.kind {
            ViewKind::Launch(h) => h.session_started_at,
            ViewKind::BootProbe(bp) => bp.session_started_at,
        };
        u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
    }

    fn session_mode(&self) -> &'static str {
        match &self.kind {
            ViewKind::Launch(_) => "launch",
            ViewKind::BootProbe(_) => "boot_probe",
        }
    }

    fn snapshot_gpu_delta(&self) -> nyxia_d3d12::trace::GpuExecutionMilestonesSnapshot {
        let baseline = match &self.kind {
            ViewKind::Launch(h) => h.baseline_gpu_milestones,
            ViewKind::BootProbe(bp) => bp.baseline_gpu_milestones,
        };
        nyxia_d3d12::trace::snapshot_gpu_execution_milestones().saturating_sub(baseline)
    }

    fn snapshot_frame_count(
        &self,
        gpu_delta: &nyxia_d3d12::trace::GpuExecutionMilestonesSnapshot,
    ) -> u64 {
        match &self.kind {
            ViewKind::Launch(h) => h.frame_sink.frame_count(),
            ViewKind::BootProbe(_) => gpu_delta.presented_frames,
        }
    }

    fn upgrade_host(&self) -> Option<Arc<SessionHostGpu>> {
        match &self.kind {
            ViewKind::Launch(h) => h
                .session_host
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .as_ref()
                .map(Arc::clone),
            ViewKind::BootProbe(bp) => bp
                .inner
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .host
                .as_ref()
                .and_then(Weak::upgrade),
        }
    }

    fn upgrade_shader_cache(&self) -> Option<Arc<ShaderCache>> {
        match &self.kind {
            ViewKind::Launch(h) => h
                .shader_cache
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .as_ref()
                .map(Arc::clone),
            ViewKind::BootProbe(bp) => bp
                .inner
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .shader_cache
                .as_ref()
                .and_then(Weak::upgrade),
        }
    }

    fn upgrade_kernel(&self) -> Option<Arc<KernelContext>> {
        match &self.kind {
            ViewKind::Launch(h) => h
                .kernel
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .as_ref()
                .and_then(Weak::upgrade),
            ViewKind::BootProbe(bp) => bp
                .inner
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .kernel
                .as_ref()
                .and_then(Weak::upgrade),
        }
    }

    fn guest_memory_ledger(&self) -> Option<Arc<GuestMemoryLedger>> {
        match &self.kind {
            ViewKind::Launch(h) => h
                .kernel
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .as_ref()
                .and_then(Weak::upgrade)
                .map(|k| k.guest_memory_ledger()),
            ViewKind::BootProbe(bp) => bp
                .inner
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .guest_ledger
                .clone(),
        }
    }

    fn session_started_at(&self) -> Instant {
        match &self.kind {
            ViewKind::Launch(h) => h.session_started_at,
            ViewKind::BootProbe(bp) => bp.session_started_at,
        }
    }

    fn snapshot_fault_counters(&self) -> FaultCountersSummary {
        let live_veh = LaunchSession::live_veh_faults_snapshot();
        let (stored_faults, worker_fault_count) = match &self.kind {
            ViewKind::Launch(h) => {
                let tel = h
                    .telemetry
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .clone();
                let live_worker = h
                    .kernel
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .as_ref()
                    .and_then(Weak::upgrade)
                    .map(|k| k.worker_fault_count());
                (tel.faults, live_worker.or(tel.worker_fault_count))
            }
            ViewKind::BootProbe(bp) => {
                let guard = bp.inner.lock().unwrap_or_else(|p| p.into_inner());
                let live_worker = guard
                    .kernel
                    .as_ref()
                    .and_then(Weak::upgrade)
                    .map(|k| k.worker_fault_count());
                (
                    guard.stored_faults,
                    live_worker.or(guard.worker_fault_count),
                )
            }
        };
        let merged = LaunchSession::merge_veh_faults(stored_faults, live_veh);
        FaultCountersSummary {
            host_fault_logs: merged.host_fault_logs,
            guest_faults: merged.guest_faults,
            guest_breakpoints: merged.guest_breakpoints,
            worker_fault_count,
            device_lost: nyxia_d3d12::frame_cost::device_lost(),
        }
    }
}

impl DebugDataProvider for DebugSessionView {
    fn ping(&self) -> PingResult {
        PingResult {
            protocol_version: PROTOCOL_VERSION,
            pid: std::process::id(),
            uptime_ms: self.elapsed_ms(),
            session_mode: self.session_mode().to_string(),
            methods: SUPPORTED_METHODS.iter().map(|s| (*s).to_string()).collect(),
        }
    }

    fn run_state(&self) -> RunStateResult {
        let sampled_at_ms = self.elapsed_ms();
        let gpu_delta = self.snapshot_gpu_delta();
        let frame_count = self.snapshot_frame_count(&gpu_delta);
        // Gate `ms_since_last_present` on `frame_count > 0` so early startup before frame 0 never
        // reports a stale value from a prior session in the same process.
        let ms_since_last_present = if frame_count > 0 {
            nyxia_d3d12::trace::ms_since_last_present()
        } else {
            None
        };
        let pipelines_compiling = self.upgrade_host().map(|h| h.in_flight_compiles());
        let shaders_translating = self
            .upgrade_shader_cache()
            .map(|sc| sc.in_flight_compiles());
        let demand_compile_in_flight = nyxia_d3d12::demand_compile_in_flight();
        let device_lost = nyxia_d3d12::frame_cost::device_lost();

        match &self.kind {
            ViewKind::Launch(h) => {
                let stopping = h.stopping.load(Ordering::Acquire);
                let stop_requested = h.frame_sink.is_stop_requested();
                let teardown_done = h.native_teardown_done.load(Ordering::Acquire);
                let rt_state = h.state.lock().unwrap_or_else(|p| p.into_inner()).clone();
                let tel = h
                    .telemetry
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .clone();
                let live_worker = h
                    .kernel
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .as_ref()
                    .and_then(Weak::upgrade)
                    .map(|k| k.worker_fault_count());
                let worker_fault_count = live_worker.or(tel.worker_fault_count);
                let state = if stopping {
                    "shutting_down"
                } else if tel.faulted {
                    "faulted"
                } else if tel.exit_code.is_some() {
                    "exited"
                } else {
                    match rt_state {
                        RuntimeState::Starting => "starting",
                        RuntimeState::Running { .. } => {
                            if stop_requested && !teardown_done {
                                "shutting_down"
                            } else {
                                "running"
                            }
                        }
                        RuntimeState::Diagnostics(_) => "diagnostics",
                        RuntimeState::Failed(_) => "failed",
                        RuntimeState::Stopped => "stopped",
                    }
                };
                RunStateResult {
                    state: state.to_string(),
                    session_mode: "launch".to_string(),
                    sampled_at_ms,
                    frame_count,
                    ms_since_last_present,
                    device_lost,
                    pipelines_compiling,
                    shaders_translating,
                    demand_compile_in_flight,
                    faulted: tel.faulted,
                    fault_exception: tel
                        .fault_exception_code
                        .map(|c| fault_exception_name(c).to_string()),
                    fault_exception_code: tel.fault_exception_code,
                    exit_code: tel.exit_code,
                    worker_fault_count,
                }
            }
            ViewKind::BootProbe(bp) => {
                let guard = bp.inner.lock().unwrap_or_else(|p| p.into_inner());
                let live_worker = guard
                    .kernel
                    .as_ref()
                    .and_then(Weak::upgrade)
                    .map(|k| k.worker_fault_count());
                let worker_fault_count = live_worker.or(guard.worker_fault_count);
                RunStateResult {
                    state: guard.phase.as_str().to_string(),
                    session_mode: "boot_probe".to_string(),
                    sampled_at_ms,
                    frame_count,
                    ms_since_last_present,
                    device_lost,
                    pipelines_compiling,
                    shaders_translating,
                    demand_compile_in_flight,
                    faulted: guard.faulted,
                    fault_exception: guard
                        .fault_exception_code
                        .map(|c| fault_exception_name(c).to_string()),
                    fault_exception_code: guard.fault_exception_code,
                    exit_code: guard.exit_code,
                    worker_fault_count,
                }
            }
        }
    }

    fn counters(&self, sections: CounterSections) -> CountersResult {
        let sampled_at_ms = self.elapsed_ms();
        let gpu_delta = self.snapshot_gpu_delta();
        let frame_count = self.snapshot_frame_count(&gpu_delta);
        let mut unavailable_reasons = BTreeMap::new();

        let gpu = CounterValue::from_option(
            sections
                .gpu
                .then(|| milestones_summary_from_snapshot(gpu_delta)),
        );
        let shader_cache = if sections.shader_cache {
            match self.upgrade_shader_cache() {
                Some(sc) => match ShaderCacheCounters::try_from_cache(&sc) {
                    Some(counters) => CounterValue::Present(counters),
                    None => {
                        unavailable_reasons.insert(
                            "shader_cache".to_string(),
                            "busy: shader_cache modules lock held".to_string(),
                        );
                        CounterValue::Null
                    }
                },
                None => CounterValue::Omitted,
            }
        } else {
            CounterValue::Omitted
        };
        let host_resources = if sections.host_resources {
            match self.upgrade_host() {
                Some(h) => match h.try_resource_stats() {
                    Some(stats) => CounterValue::Present(host_resources_summary_from_stats(stats)),
                    None => {
                        unavailable_reasons.insert(
                            "host_resources".to_string(),
                            "busy: session_host resources lock held".to_string(),
                        );
                        CounterValue::Null
                    }
                },
                None => CounterValue::Omitted,
            }
        } else {
            CounterValue::Omitted
        };
        let frame_cost = if sections.frame_cost {
            match FrameCostSummary::try_capture_read_only(SummarySnapshot::Periodic) {
                FrameCostReadOnly::Ready(summary) => CounterValue::Present(*summary),
                FrameCostReadOnly::Disabled => CounterValue::Omitted,
                FrameCostReadOnly::Busy => {
                    unavailable_reasons.insert(
                        "frame_cost".to_string(),
                        "busy: frame_cost session lock held".to_string(),
                    );
                    CounterValue::Null
                }
            }
        } else {
            CounterValue::Omitted
        };
        let dstorage = if sections.dstorage {
            let baseline = match &self.kind {
                ViewKind::Launch(h) => &h.baseline_dstorage,
                ViewKind::BootProbe(bp) => &bp.baseline_dstorage,
            };
            match nyxia_hle::dstorage::try_dstorage_telemetry_snapshot() {
                Some(current) => {
                    let delta = dstorage_telemetry_delta(&current, baseline);
                    CounterValue::Present(DStorageSummary::from_snapshot(&delta))
                }
                None => {
                    unavailable_reasons.insert(
                        "dstorage".to_string(),
                        "busy: dstorage telemetry lock held".to_string(),
                    );
                    CounterValue::Null
                }
            }
        } else {
            CounterValue::Omitted
        };
        let faults =
            CounterValue::from_option(sections.faults.then(|| self.snapshot_fault_counters()));
        let memory = if sections.memory {
            let host_arc = self.upgrade_host();
            let host_weak = host_arc.as_ref().map(Arc::downgrade);
            let guest_ledger = self.guest_memory_ledger();
            let kernel = self.upgrade_kernel();
            match crate::mem_ledger::try_snapshot_once(
                self.session_started_at(),
                host_weak.as_ref(),
                guest_ledger.as_deref(),
                kernel.as_deref(),
            ) {
                Ok(sample) => CounterValue::Present(sample),
                Err(reason) => {
                    unavailable_reasons.insert("memory".to_string(), format!("busy: {reason}"));
                    CounterValue::Null
                }
            }
        } else {
            CounterValue::Omitted
        };

        CountersResult {
            sampled_at_ms,
            frame_count,
            gpu,
            shader_cache,
            host_resources,
            frame_cost,
            dstorage,
            faults,
            memory,
            unavailable_reasons,
        }
    }
}
