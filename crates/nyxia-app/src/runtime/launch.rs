use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::boot_summary::{
    BootFaultSummary, PhaseTimersSummary, PipelineCacheSummary, RebarAllocatorSummary,
    ShaderCacheSummary, TimeToFirst3dSummary, TimeToFirst3dTracker, VkPipelineFeedbackSummary,
};
use crate::native_surface::{NativePresentStatus, NativeWindowTarget};
use crate::pipeline_cache::resolve_gui_cache_paths;
use gantry_host_api::HostGpu;
use gantry_host_api::device::MemoryBudgetUsage;
use nyxia_d3d12::trace::snapshot_gpu_execution_milestones;
use nyxia_d3d12::{FrameSink, NativeSwapchainPresenter, SessionHostGpu};
use nyxia_hle::KernelContext;
use nyxia_os::{AudioPlaybackStream, HighResTimerGuard, RingBufferAudio, VirtualInput};

use crate::bench::{BENCH_DISPLAY_TITLE, BenchSessionSettings, run_bench_session_thread};
use crate::demo3d::{Demo3dSettings, run_3d_session_thread};
use crate::save_slots::SaveSlotPaths;
use crate::upscale::FrameCapMode;

use super::cache::CacheSaverSlots;
use super::context::NativePresentWiring;
use super::session::{ensure_guest_stack_guarantee, run_session_thread};

pub(super) const fn frame_cap_to_u8(mode: FrameCapMode) -> u8 {
    match mode {
        FrameCapMode::Uncapped => 0,
        FrameCapMode::Fps60 => 1,
        FrameCapMode::Fps120 => 2,
    }
}

/// Summary of a guest PE32+ executable when imports are missing or unsupported.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PeImportDiagnostics {
    /// Guest executable VFS path.
    pub executable_path: String,
    /// Optional header entry-point RVA.
    pub entry_point_rva: u32,
    /// Preferred image base.
    pub image_base: u64,
    /// Section table summary `(name, virtual_address, virtual_size)`.
    pub sections: Vec<(String, u32, u32)>,
    /// Imported DLLs and their imported symbols.
    pub imported_dlls: Vec<(String, Vec<String>)>,
    /// Unresolved `(dll, symbol)` pairs.
    pub unresolved: Vec<(String, String)>,
}

/// Live status of a [`LaunchSession`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RuntimeState {
    Starting,
    Running { adapter_name: String },
    Diagnostics(PeImportDiagnostics),
    Failed(String),
    Stopped,
}

/// Privacy-safe runtime telemetry retained for `--launch` summary reporting.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct LaunchSessionTelemetry {
    pub(crate) resolved_entry: Option<String>,
    pub(crate) exit_code: Option<i32>,
    pub(crate) faulted: bool,
    pub(crate) fault_exception_code: Option<u32>,
    pub(crate) gpu_initialized: bool,
    pub(crate) faults: BootFaultSummary,
    pub(crate) worker_fault_count: Option<u64>,
    pub(crate) pipeline_cache_summary: Option<PipelineCacheSummary>,
    pub(crate) shader_cache_load_outcome: Option<nyxia_d3d12::ShaderDiskCacheLoadOutcome>,
    pub(crate) shader_cache_summary: Option<ShaderCacheSummary>,
    pub(crate) vk_pipeline_feedback: Option<VkPipelineFeedbackSummary>,
    pub(crate) rebar_allocator_summary: Option<RebarAllocatorSummary>,
    pub(crate) console_model: Option<nyxia_hle::console_model::ConsoleModelReport>,
}

/// Handle to a running (or completed) guest emulation session.
pub struct LaunchSession {
    pub title_name: String,
    pub locked_save_slot_id: Option<String>,
    pub frame_sink: Arc<FrameSink>,
    pub input_target: Arc<Mutex<Option<Arc<VirtualInput>>>>,
    pub logs: Arc<Mutex<Vec<String>>>,
    pub state: Arc<Mutex<RuntimeState>>,
    pub validation_errors: Arc<AtomicUsize>,
    pub frame_cap: Arc<AtomicU8>,
    pub demo3d_settings: Option<Arc<Mutex<Demo3dSettings>>>,
    pub bench_settings: Option<Arc<Mutex<BenchSessionSettings>>>,
    pub bench_paused: Option<Arc<AtomicBool>>,
    pub audio_muted: Arc<AtomicBool>,
    pub audio_volume: Arc<AtomicU32>,
    pub(super) session_host: Arc<Mutex<Option<Arc<SessionHostGpu>>>>,
    pub(super) kernel: Arc<Mutex<Option<Weak<KernelContext>>>>,
    pub(super) shader_cache: Arc<Mutex<Option<Arc<nyxia_d3d12::ShaderCache>>>>,
    pub(super) rebar_allocator: Arc<Mutex<Option<Weak<super::rebar::RebarGpuHeapAllocator>>>>,
    pub(super) cache_savers: Arc<CacheSaverSlots>,
    pub(crate) telemetry: Arc<Mutex<LaunchSessionTelemetry>>,
    pub(super) native_presenter: Arc<Mutex<Option<Weak<NativeSwapchainPresenter>>>>,
    pub(super) native_presenter_dropped: Arc<AtomicBool>,
    pub(super) native_presenter_attached: Arc<AtomicBool>,
    pub(super) native_present_fallback: Arc<Mutex<Option<NativePresentStatus>>>,
    pub(super) native_teardown_done: Arc<AtomicBool>,
    pub(super) presence_title: Arc<Mutex<Option<String>>>,
    pub(super) capture_first_nonblack: bool,
    pub(super) stop_initiated: AtomicBool,
    /// Why the session is being stopped, for the line [`Self::stop`] prints.
    pub(super) stop_reason: Option<&'static str>,
    pub(super) session_started_at: Instant,
    pub(super) session_started_at_unix: u64,
    pub(super) timeline: Arc<TimeToFirst3dTracker>,
    pub(super) startup_barrier_recorded: AtomicBool,
    pub(super) baseline_dstorage_phase_timers: nyxia_hle::dstorage::DStoragePhaseTimersSnapshot,
    pub(super) baseline_d3d12_phase_timers: nyxia_d3d12::trace::D3d12PhaseTimersSnapshot,
    pub(super) high_res_timer: Option<HighResTimerGuard>,
    pub(super) audio_stream: Option<AudioPlaybackStream>,
    pub(super) join_handle: Option<JoinHandle<()>>,
}

impl LaunchSession {
    /// Launch the built-in clean-room D3D12 + GFX10.3 homebrew demo on a background thread.
    #[must_use]
    pub fn start_homebrew_demo(
        device: Option<usize>,
        validation: bool,
        frame_cap_mode: FrameCapMode,
        pipeline_cache_override: Option<PathBuf>,
        shader_cache_override: Option<PathBuf>,
        shader_cache_enabled: bool,
        native_window: Option<NativeWindowTarget>,
    ) -> Self {
        Self::spawn_session(
            "Nyxia D3D12 Homebrew Demo".to_string(),
            None,
            None,
            device,
            validation,
            frame_cap_mode,
            pipeline_cache_override,
            shader_cache_override,
            shader_cache_enabled,
            None,
            native_window,
            false,
            false,
            nyxia_hle::console_model::ConsoleModel::SeriesX,
        )
    }

    /// Launch the built-in 3D rotating-geometry GFX10.3 temporal homebrew demo.
    #[must_use]
    pub fn start_homebrew_3d_demo(
        device: Option<usize>,
        validation: bool,
        settings: Arc<Mutex<Demo3dSettings>>,
    ) -> Self {
        let session_started_at = Instant::now();
        let session_started_at_unix = crate::discord_presence::current_unix_timestamp();
        let baseline_dstorage_phase_timers =
            nyxia_hle::dstorage::begin_dstorage_phase_timers_session();
        let baseline_d3d12_phase_timers = nyxia_d3d12::trace::begin_d3d12_phase_timers_session();
        let timeline = Arc::new(TimeToFirst3dTracker::new(
            session_started_at,
            crate::perf_hud::query_host_commit_bytes(),
        ));
        let frame_sink = Arc::new(FrameSink::new());
        frame_sink.enable_first_nonblack_frame_capture();
        timeline.attach_to_frame_sink(&frame_sink);
        let input_target = Arc::new(Mutex::new(None));
        let logs = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::new(Mutex::new(RuntimeState::Starting));
        let val_errs = Arc::new(AtomicUsize::new(0));
        let initial_cap = settings.lock().unwrap_or_else(|p| p.into_inner()).frame_cap;
        let frame_cap = Arc::new(AtomicU8::new(frame_cap_to_u8(initial_cap)));

        let sink_bg = Arc::clone(&frame_sink);
        let input_bg = Arc::clone(&input_target);
        let logs_bg = Arc::clone(&logs);
        let state_bg = Arc::clone(&state);
        let val_bg = Arc::clone(&val_errs);
        let settings_bg = Arc::clone(&settings);

        let handle = std::thread::Builder::new()
            .name("nyxia-3d-runtime".to_string())
            .spawn(move || {
                run_3d_session_thread(
                    device,
                    validation,
                    None,
                    sink_bg,
                    input_bg,
                    logs_bg,
                    state_bg,
                    val_bg,
                    settings_bg,
                );
            })
            .expect("spawn 3d temporal runtime thread");

        Self {
            title_name: "Nyxia 3D Temporal Demo".to_string(),
            locked_save_slot_id: None,
            frame_sink,
            input_target,
            logs,
            state,
            validation_errors: val_errs,
            frame_cap,
            demo3d_settings: Some(settings),
            bench_settings: None,
            bench_paused: None,
            audio_muted: Arc::new(AtomicBool::new(false)),
            audio_volume: Arc::new(AtomicU32::new(1.0f32.to_bits())),
            session_host: Arc::new(Mutex::new(None)),
            kernel: Arc::new(Mutex::new(None)),
            shader_cache: Arc::new(Mutex::new(None)),
            rebar_allocator: Arc::new(Mutex::new(None)),
            cache_savers: CacheSaverSlots::new(),
            telemetry: Arc::new(Mutex::new(LaunchSessionTelemetry::default())),
            native_presenter: Arc::new(Mutex::new(None)),
            native_presenter_dropped: Arc::new(AtomicBool::new(true)),
            native_presenter_attached: Arc::new(AtomicBool::new(false)),
            native_present_fallback: Arc::new(Mutex::new(Some(
                NativePresentStatus::FallbackNoWindowTarget,
            ))),
            native_teardown_done: Arc::new(AtomicBool::new(false)),
            presence_title: Arc::new(Mutex::new(Some("Nyxia 3D Temporal Demo".to_string()))),
            capture_first_nonblack: true,
            stop_initiated: AtomicBool::new(false),
            stop_reason: None,
            session_started_at,
            session_started_at_unix,
            timeline,
            startup_barrier_recorded: AtomicBool::new(false),
            baseline_dstorage_phase_timers,
            baseline_d3d12_phase_timers,
            high_res_timer: Some(HighResTimerGuard::acquire()),
            audio_stream: None,
            join_handle: Some(handle),
        }
    }

    /// Launch the bundled 6-page `nyxia-bench.szvd` interactive capability bench.
    #[must_use]
    pub fn start_bench(
        device: Option<usize>,
        validation: bool,
        settings: Arc<Mutex<BenchSessionSettings>>,
    ) -> Self {
        let session_started_at = Instant::now();
        let session_started_at_unix = crate::discord_presence::current_unix_timestamp();
        let baseline_dstorage_phase_timers =
            nyxia_hle::dstorage::begin_dstorage_phase_timers_session();
        let baseline_d3d12_phase_timers = nyxia_d3d12::trace::begin_d3d12_phase_timers_session();
        let timeline = Arc::new(TimeToFirst3dTracker::new(
            session_started_at,
            crate::perf_hud::query_host_commit_bytes(),
        ));
        let frame_sink = Arc::new(FrameSink::new());
        frame_sink.enable_first_nonblack_frame_capture();
        timeline.attach_to_frame_sink(&frame_sink);
        let input_target = Arc::new(Mutex::new(None));
        let logs = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::new(Mutex::new(RuntimeState::Starting));
        let val_errs = Arc::new(AtomicUsize::new(0));
        let initial_cap = settings.lock().unwrap_or_else(|p| p.into_inner()).frame_cap;
        let frame_cap = Arc::new(AtomicU8::new(frame_cap_to_u8(initial_cap)));
        let pause_flag = Arc::new(AtomicBool::new(false));
        let audio_ring = Arc::new(
            RingBufferAudio::new(48_000, 2, 16_384).expect("valid 48kHz stereo ring buffer"),
        );
        let audio_muted = Arc::new(AtomicBool::new(false));
        let audio_volume = Arc::new(AtomicU32::new(1.0f32.to_bits()));
        let audio_stream = Some(AudioPlaybackStream::start_with_volume(
            Arc::clone(&audio_ring),
            Arc::clone(&audio_muted),
            Arc::clone(&audio_volume),
        ));

        let sink_bg = Arc::clone(&frame_sink);
        let input_bg = Arc::clone(&input_target);
        let logs_bg = Arc::clone(&logs);
        let state_bg = Arc::clone(&state);
        let val_bg = Arc::clone(&val_errs);
        let settings_bg = Arc::clone(&settings);
        let pause_bg = Arc::clone(&pause_flag);
        let audio_bg = Some(Arc::clone(&audio_ring));

        let handle = std::thread::Builder::new()
            .name("nyxia-bench-runtime".to_string())
            .spawn(move || {
                run_bench_session_thread(
                    device,
                    validation,
                    sink_bg,
                    input_bg,
                    logs_bg,
                    state_bg,
                    val_bg,
                    settings_bg,
                    pause_bg,
                    audio_bg,
                );
            })
            .expect("spawn bench runtime thread");

        Self {
            title_name: BENCH_DISPLAY_TITLE.to_string(),
            locked_save_slot_id: None,
            frame_sink,
            input_target,
            logs,
            state,
            validation_errors: val_errs,
            frame_cap,
            demo3d_settings: None,
            bench_settings: Some(settings),
            bench_paused: Some(pause_flag),
            audio_muted,
            audio_volume,
            session_host: Arc::new(Mutex::new(None)),
            kernel: Arc::new(Mutex::new(None)),
            shader_cache: Arc::new(Mutex::new(None)),
            rebar_allocator: Arc::new(Mutex::new(None)),
            cache_savers: CacheSaverSlots::new(),
            telemetry: Arc::new(Mutex::new(LaunchSessionTelemetry::default())),
            native_presenter: Arc::new(Mutex::new(None)),
            native_presenter_dropped: Arc::new(AtomicBool::new(true)),
            native_presenter_attached: Arc::new(AtomicBool::new(false)),
            native_present_fallback: Arc::new(Mutex::new(Some(
                NativePresentStatus::FallbackNoWindowTarget,
            ))),
            native_teardown_done: Arc::new(AtomicBool::new(false)),
            presence_title: Arc::new(Mutex::new(Some(BENCH_DISPLAY_TITLE.to_string()))),
            capture_first_nonblack: true,
            stop_initiated: AtomicBool::new(false),
            stop_reason: None,
            session_started_at,
            session_started_at_unix,
            timeline,
            startup_barrier_recorded: AtomicBool::new(false),
            baseline_dstorage_phase_timers,
            baseline_d3d12_phase_timers,
            high_res_timer: Some(HighResTimerGuard::acquire()),
            audio_stream,
            join_handle: Some(handle),
        }
    }

    /// Launch a library title (`.szvd` archive or loose directory) on a background thread.
    ///
    /// `save_slot_paths` locks the resolved active save slot for the lifetime of this session.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn start_title(
        title_name: String,
        path: PathBuf,
        entry_override: Option<String>,
        device: Option<usize>,
        validation: bool,
        frame_cap_mode: FrameCapMode,
        pipeline_cache_override: Option<PathBuf>,
        shader_cache_override: Option<PathBuf>,
        shader_cache_enabled: bool,
        save_slot_paths: Option<SaveSlotPaths>,
        native_window: Option<NativeWindowTarget>,
        trace_hle: bool,
        capture_first_nonblack: bool,
        console_model: nyxia_hle::console_model::ConsoleModel,
    ) -> Self {
        Self::spawn_session(
            title_name,
            Some(path),
            entry_override,
            device,
            validation,
            frame_cap_mode,
            pipeline_cache_override,
            shader_cache_override,
            shader_cache_enabled,
            save_slot_paths,
            native_window,
            trace_hle,
            capture_first_nonblack,
            console_model,
        )
    }

    /// Update the live frame pacing mode for this running session.
    pub fn set_frame_cap(&self, mode: FrameCapMode) {
        self.frame_cap
            .store(frame_cap_to_u8(mode), Ordering::Release);
        if let Some(settings) = &self.demo3d_settings {
            settings.lock().unwrap_or_else(|p| p.into_inner()).frame_cap = mode;
        }
        if let Some(settings) = &self.bench_settings {
            settings.lock().unwrap_or_else(|p| p.into_inner()).frame_cap = mode;
        }
    }

    /// Return a handle to the running guest's [`VirtualInput`] if initialized.
    #[must_use]
    pub fn input(&self) -> Option<Arc<VirtualInput>> {
        self.input_target
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .map(Arc::clone)
    }

    /// Return whether this session has an active host audio playback stream.
    #[must_use]
    pub fn has_audio(&self) -> bool {
        self.audio_stream.is_some()
    }

    /// Return whether host audio output is currently muted for this session.
    #[must_use]
    pub fn is_audio_muted(&self) -> bool {
        self.audio_muted.load(Ordering::Acquire)
    }

    /// Set whether host audio output is muted for this session.
    pub fn set_audio_muted(&self, muted: bool) {
        self.audio_muted.store(muted, Ordering::Release);
    }

    /// Return the master host audio volume in `0.0..=1.0`.
    #[must_use]
    pub fn audio_volume(&self) -> f32 {
        let v = f32::from_bits(self.audio_volume.load(Ordering::Acquire));
        if v.is_finite() {
            v.clamp(0.0, 1.0)
        } else {
            1.0
        }
    }

    /// Set the master host audio volume, clamping finite values into `0.0..=1.0`.
    pub fn set_audio_volume(&self, volume: f32) {
        let norm = if volume.is_finite() {
            volume.clamp(0.0, 1.0)
        } else {
            1.0
        };
        self.audio_volume.store(norm.to_bits(), Ordering::Release);
    }

    /// Say why the session is about to be stopped. The first reason stays.
    pub(crate) fn note_stop_reason(&mut self, reason: &'static str) {
        self.stop_reason.get_or_insert(reason);
    }

    /// Instant when this session was spawned (used for startup elapsed timer).
    #[must_use]
    pub fn session_started_at(&self) -> Instant {
        self.session_started_at
    }

    /// Record the one-shot `startup_barrier_end_ms` milestone once the session is running and the
    /// startup barrier / startup screen has dismissed.
    pub(crate) fn record_startup_barrier_end(&self) {
        if !self.startup_barrier_recorded.swap(true, Ordering::AcqRel) {
            self.timeline.record_startup_barrier_end(
                Instant::now(),
                crate::perf_hud::query_host_commit_bytes(),
            );
        }
    }

    /// Snapshot the additive `time_to_first_3d` milestone timeline for `--probe-summary-json`.
    #[must_use]
    pub(crate) fn time_to_first_3d_snapshot(&self) -> TimeToFirst3dSummary {
        self.timeline.snapshot()
    }

    /// Snapshot the session-scoped delta of bounded DirectStorage and D3D12 phase timers.
    #[must_use]
    pub(crate) fn phase_timers_delta(&self) -> PhaseTimersSummary {
        let ds_delta = nyxia_hle::dstorage::dstorage_phase_timers_snapshot()
            .saturating_sub(self.baseline_dstorage_phase_timers);
        let d3d12_delta = nyxia_d3d12::trace::snapshot_d3d12_phase_timers()
            .saturating_sub(self.baseline_d3d12_phase_timers);
        PhaseTimersSummary::from_snapshots(ds_delta, d3d12_delta)
    }

    /// Return whether safe pause/resume is supported for this session kind.
    #[must_use]
    pub fn can_pause(&self) -> bool {
        self.bench_paused.is_some()
    }

    /// Return whether this session is currently paused (always `false` if unsupported).
    #[must_use]
    pub fn is_paused(&self) -> bool {
        self.bench_paused
            .as_ref()
            .is_some_and(|p| p.load(Ordering::Acquire))
    }

    /// Request pause or resume when safely supported; returns `false` if unsupported.
    pub fn set_paused(&self, paused: bool) -> bool {
        if let Some(flag) = &self.bench_paused {
            if paused {
                flag.store(true, Ordering::Release);
                self.frame_sink.note_present_pause();
            } else {
                // Clear the present anchor before unpausing so the first resumed frame
                // re-anchors timing instead of recording the pause span as one giant frame.
                self.frame_sink.note_present_pause();
                flag.store(false, Ordering::Release);
            }
            true
        } else {
            false
        }
    }

    /// Snapshot live/peak [`nyxia_d3d12::SessionHostResourceStats`] if the host proxy is active.
    #[must_use]
    pub fn resource_stats(&self) -> Option<nyxia_d3d12::SessionHostResourceStats> {
        self.session_host
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .map(|h| h.resource_stats())
    }

    /// Query live device-local VRAM usage and budget (`VK_EXT_memory_budget`) from the active
    /// session host, returning `None` when unsupported, uninitialized, or revoked.
    #[must_use]
    pub fn memory_budget_usage(&self) -> Option<MemoryBudgetUsage> {
        let host = self
            .session_host
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .map(Arc::clone)?;
        host.memory_budget_usage()
    }

    /// Return the static device-local memory budget reported by `DeviceInfo::memory_budget`
    /// (in bytes) when a session host is active and reports a non-zero budget.
    #[must_use]
    pub fn device_memory_budget(&self) -> Option<u64> {
        let host = self
            .session_host
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .map(Arc::clone)?;
        let budget = host.device_info().memory_budget;
        (budget > 0).then_some(budget)
    }

    /// Return the live unhandled guest worker-thread fault count from the active
    /// [`KernelContext::worker_fault_count`], preserving the final count after guest teardown and
    /// returning `None` for non-PE sessions or before kernel initialization.
    #[must_use]
    pub fn guest_faults(&self) -> Option<u64> {
        let live_kernel = self
            .kernel
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .and_then(Weak::upgrade);
        if let Some(kernel) = live_kernel {
            return Some(kernel.worker_fault_count());
        }
        self.telemetry
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .worker_fault_count
    }

    /// Return total graphics and compute pipelines created through this session's host proxy.
    #[must_use]
    pub fn pipeline_creations_count(&self) -> u64 {
        self.session_host
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .map_or(0, |h| {
                h.pipeline_creations_counter().load(Ordering::Acquire)
            })
    }

    /// Return the total number of host pipeline creations and shader-cache translations
    /// currently in flight for this session.
    #[must_use]
    pub fn in_flight_shader_compiles(&self) -> u64 {
        let host_in_flight = self
            .session_host
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .map_or(0, |h| h.in_flight_compiles());
        let cache_in_flight = self
            .shader_cache
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .map_or(0, |sc| sc.in_flight_compiles());
        host_in_flight.saturating_add(cache_in_flight)
    }

    /// Return the process-global count of guest `Create*PipelineState` calls that translated and
    /// validated successfully (graphics + mesh + compute `pso.created_total`).
    ///
    /// Unlike [`Self::pipeline_creations_count`] this advances during deferred (Option B)
    /// pipeline creation, when host pipeline creation is postponed to first bind. The counter is
    /// process-global, not per-session: callers must subtract a baseline seeded at their first
    /// poll. It deliberately avoids `successful_*_psos`, which double-counts mesh PSOs.
    #[must_use]
    pub fn pso_created_count(&self) -> u64 {
        snapshot_gpu_execution_milestones()
            .pso
            .created_total
            .iter()
            .fold(0u64, |acc, n| acc.saturating_add(*n))
    }

    /// Snapshot live [`nyxia_d3d12::ShaderCacheStats`] if the session's shader cache is attached.
    #[must_use]
    pub fn shader_cache_stats(&self) -> Option<nyxia_d3d12::ShaderCacheStats> {
        self.shader_cache
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .map(|sc| sc.stats())
    }

    /// Return the persistent `.spvcache` load outcome recorded when this session initialized,
    /// or `None` when persistent shader caching is disabled or not applicable to the session.
    #[must_use]
    pub fn shader_cache_load_outcome(&self) -> Option<nyxia_d3d12::ShaderDiskCacheLoadOutcome> {
        self.telemetry
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .shader_cache_load_outcome
    }

    /// Return the latest background checkpoint (or teardown save) outcome for the persistent
    /// `.spvcache`, if a checkpoint has completed during this session.
    #[must_use]
    pub fn shader_cache_checkpoint(&self) -> Option<nyxia_d3d12::ShaderDiskCacheSaveOutcome> {
        self.cache_savers.last_shader_checkpoint()
    }

    /// Return `true` if this session armed one-shot first-nonblack startup readback capture.
    #[must_use]
    pub fn captures_first_nonblack(&self) -> bool {
        self.capture_first_nonblack
    }

    /// Return `true` while a GPU-resident [`NativeSwapchainPresenter`] is attached.
    #[must_use]
    pub fn has_native_presenter(&self) -> bool {
        self.native_presenter_attached.load(Ordering::Acquire)
    }

    /// Return the latest asynchronously measured GPU presentation pass duration in milliseconds
    /// from the attached [`NativeSwapchainPresenter`], or `None` when unavailable.
    #[must_use]
    pub fn gpu_frame_ms(&self) -> Option<f32> {
        self.native_presenter
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .and_then(Weak::upgrade)
            .and_then(|presenter| presenter.last_gpu_frame_ms())
    }

    /// Queue a non-blocking swapchain resize on the attached native presenter, if any.
    pub fn request_native_resize(&self, width: u32, height: u32) {
        if let Some(weak) = self
            .native_presenter
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            && let Some(presenter) = weak.upgrade()
        {
            presenter.request_resize(width, height);
        }
    }

    /// Return `true` when the attached [`NativeSwapchainPresenter`] has an initialized GPU
    /// overlay compositor ready to alpha-blend unified `egui` overlay meshes directly onto the
    /// swapchain.
    #[must_use]
    pub fn overlay_compositor_ready(&self) -> bool {
        self.native_presenter
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .and_then(Weak::upgrade)
            .is_some_and(|presenter| presenter.overlay_compositor_ready())
    }

    /// Append FIFO RGBA8 atlas texture deltas to the attached [`NativeSwapchainPresenter`], if any.
    /// Non-blocking. Returns `true` when `updates` was empty or delivered to an attached live
    /// presenter, and `false` if no live presenter was attached to receive the batch.
    pub fn enqueue_overlay_atlas_updates(
        &self,
        updates: Vec<nyxia_d3d12::OverlayAtlasUpdate>,
    ) -> bool {
        if updates.is_empty() {
            return true;
        }
        if let Some(weak) = self
            .native_presenter
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            && let Some(presenter) = weak.upgrade()
        {
            presenter.enqueue_overlay_atlas_updates(updates);
            return true;
        }
        false
    }

    /// Replace the staged indexed-mesh overlay frame snapshot on the attached
    /// [`NativeSwapchainPresenter`] (or `None` to hide overlays). Non-blocking.
    pub fn set_overlay_mesh_frame(&self, frame: Option<nyxia_d3d12::OverlayMeshFrame>) {
        if let Some(weak) = self
            .native_presenter
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            && let Some(presenter) = weak.upgrade()
        {
            presenter.set_overlay_mesh_frame(frame);
        }
    }

    /// Re-present the presenter-owned retained frame with the currently staged native overlay
    /// layers so animated overlays (such as the shader compilation pill) keep updating while guest
    /// `Present` calls are stalled.
    ///
    /// Returns `true` when an attached native presenter re-presented cleanly; errors are absorbed
    /// without poisoning normal presentation.
    pub fn represent_native_overlay(&self) -> bool {
        let Some(presenter) = self
            .native_presenter
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .and_then(Weak::upgrade)
        else {
            return false;
        };
        presenter.represent_last_frame().is_ok()
    }

    /// Return the current physical `(width, height)` extent of the attached native swapchain,
    /// if any and non-empty.
    #[must_use]
    pub fn native_swapchain_extent(&self) -> Option<(u32, u32)> {
        let info = self
            .native_presenter
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .and_then(Weak::upgrade)?
            .info();
        (info.width > 0 && info.height > 0).then_some((info.width, info.height))
    }

    /// Return the reason why native swapchain presentation fell back to readback, if any.
    #[must_use]
    pub fn native_present_fallback(&self) -> Option<NativePresentStatus> {
        *self
            .native_present_fallback
            .lock()
            .unwrap_or_else(|p| p.into_inner())
    }

    /// Return the completion flag flipped to `true` after the runtime thread exits and all
    /// Vulkan surface/swapchain handles have been destroyed.
    #[must_use]
    pub fn native_teardown_done(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.native_teardown_done)
    }

    /// Return the sanitized Rich Presence title resolved from `MicrosoftGame.config` (or built-in
    /// clean-room demo title), or `None` when absent/unresolved. Never returns folder-derived names.
    #[must_use]
    pub fn presence_title(&self) -> Option<String> {
        self.presence_title
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// Unix timestamp (seconds) recorded when this session was launched.
    #[must_use]
    pub const fn session_started_at_unix(&self) -> u64 {
        self.session_started_at_unix
    }

    /// Snapshot privacy-safe runtime telemetry retained for `--launch` summary reporting.
    #[must_use]
    pub(crate) fn telemetry_snapshot(&self) -> LaunchSessionTelemetry {
        self.telemetry
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// Build a weak/`Arc` read-only view for the opt-in local debug channel (`--debug-channel`).
    #[must_use]
    pub(crate) fn debug_session_view(&self) -> Arc<crate::debug_channel::DebugSessionView> {
        crate::debug_channel::DebugSessionView::from_launch(
            crate::debug_channel::LaunchDebugHandles {
                session_started_at: self.session_started_at,
                frame_sink: Arc::clone(&self.frame_sink),
                state: Arc::clone(&self.state),
                telemetry: Arc::clone(&self.telemetry),
                session_host: Arc::clone(&self.session_host),
                shader_cache: Arc::clone(&self.shader_cache),
                kernel: Arc::clone(&self.kernel),
                native_teardown_done: Arc::clone(&self.native_teardown_done),
                stopping: Arc::new(AtomicBool::new(self.stop_initiated.load(Ordering::Acquire))),
                baseline_gpu_milestones: snapshot_gpu_execution_milestones(),
                baseline_dstorage: nyxia_hle::dstorage::dstorage_telemetry_snapshot(),
            },
        )
    }

    /// Return whether a ReBAR guest graphics slab allocator was installed for this session.
    #[must_use]
    pub(crate) fn has_rebar_allocator(&self) -> bool {
        if self
            .rebar_allocator
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .and_then(Weak::upgrade)
            .is_some()
        {
            return true;
        }
        self.telemetry
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .rebar_allocator_summary
            .is_some_and(|s| s.enabled)
    }

    /// Snapshot the session's ReBAR slab allocator summary, preferring the live allocator while
    /// active and falling back to the final teardown snapshot recorded when the runtime thread
    /// released the allocator (or [`RebarAllocatorSummary::disabled`] when inactive).
    #[must_use]
    pub(crate) fn rebar_allocator_summary(&self) -> RebarAllocatorSummary {
        if let Some(alloc) = self
            .rebar_allocator
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .and_then(Weak::upgrade)
        {
            return RebarAllocatorSummary::from_allocator(&alloc);
        }
        self.telemetry
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .rebar_allocator_summary
            .unwrap_or_else(RebarAllocatorSummary::disabled)
    }

    /// Wait (bounded) until the reaper thread finishes shutdown, cache flushing, and runtime join.
    pub(crate) fn wait_for_teardown(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        while !self.native_teardown_done.load(Ordering::Acquire) {
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        true
    }

    /// Flush any pending pipeline/shader cache savers idempotently and wait (bounded) for any
    /// in-flight flush started by the reaper or guest thread to finish before reading telemetry.
    pub(crate) fn flush_caches(&self, timeout: Duration) -> bool {
        self.cache_savers
            .flush_and_wait(Some(&self.telemetry), timeout)
    }

    /// Return `true` if this session renders through a CPU/egui upscaler path rather than
    /// direct guest backbuffer presentation.
    #[must_use]
    pub fn uses_cpu_upscaler(&self) -> bool {
        use crate::upscale::UpscalerBackend;
        if let Some(s) = &self.demo3d_settings {
            return s.lock().unwrap_or_else(|p| p.into_inner()).backend != UpscalerBackend::Off;
        }
        if let Some(s) = &self.bench_settings {
            return s.lock().unwrap_or_else(|p| p.into_inner()).backend != UpscalerBackend::Off;
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_session(
        title_name: String,
        title_path: Option<PathBuf>,
        entry_override: Option<String>,
        device: Option<usize>,
        validation: bool,
        frame_cap_mode: FrameCapMode,
        pipeline_cache_override: Option<PathBuf>,
        shader_cache_override: Option<PathBuf>,
        shader_cache_enabled: bool,
        save_slot_paths: Option<SaveSlotPaths>,
        native_window: Option<NativeWindowTarget>,
        trace_hle: bool,
        capture_first_nonblack: bool,
        console_model: nyxia_hle::console_model::ConsoleModel,
    ) -> Self {
        let save_slot_paths = if title_path.is_some() {
            save_slot_paths
        } else {
            None
        };
        let locked_save_slot_id = save_slot_paths.as_ref().map(|s| s.slot_id.clone());
        let config_path = crate::config::resolve_portable_config_path();
        let (cfg, cfg_status) = crate::config::load_config(&config_path);
        if matches!(
            cfg_status,
            crate::config::ConfigStorageStatus::PortableLoaded(_)
        ) {
            nyxia_hle::set_local_user_profile(nyxia_hle::LocalUserProfile {
                gamertag: cfg.user_profile.gamertag,
                xuid: cfg.user_profile.xuid,
                local_id: nyxia_hle::DEFAULT_USER_LOCAL_ID,
            });
        }
        let console_report = nyxia_hle::console_model::resolve_report(console_model);
        if title_path.is_some() {
            nyxia_hle::console_model::set_configured_console_model(console_model);
            eprintln!(
                "[nyxia-console] {}",
                nyxia_hle::console_model::describe_model(console_report.model)
            );
        }
        let (pipeline_cache_path, shader_cache_path) = resolve_gui_cache_paths(
            shader_cache_enabled,
            pipeline_cache_override,
            shader_cache_override,
        );
        let session_started_at = Instant::now();
        let session_started_at_unix = crate::discord_presence::current_unix_timestamp();
        let baseline_dstorage_phase_timers =
            nyxia_hle::dstorage::begin_dstorage_phase_timers_session();
        let baseline_d3d12_phase_timers = nyxia_d3d12::trace::begin_d3d12_phase_timers_session();
        let timeline = Arc::new(TimeToFirst3dTracker::new(
            session_started_at,
            crate::perf_hud::query_host_commit_bytes(),
        ));
        let frame_sink = Arc::new(FrameSink::new());
        // Latch the first non-black frame only when requested (frame dump / diagnostic probe)
        // so normal native GUI launches show immediately without a startup readback drain.
        if capture_first_nonblack {
            frame_sink.enable_first_nonblack_frame_capture();
        }
        timeline.attach_to_frame_sink(&frame_sink);
        let input_target = Arc::new(Mutex::new(None));
        let logs = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::new(Mutex::new(RuntimeState::Starting));
        let val_errs = Arc::new(AtomicUsize::new(0));
        let frame_cap = Arc::new(AtomicU8::new(frame_cap_to_u8(frame_cap_mode)));
        let session_host = Arc::new(Mutex::new(None));
        let kernel = Arc::new(Mutex::new(None));
        let shader_cache_slot = Arc::new(Mutex::new(None));
        let rebar_allocator_slot = Arc::new(Mutex::new(None));
        let cache_savers = CacheSaverSlots::new();
        let telemetry = Arc::new(Mutex::new(LaunchSessionTelemetry {
            console_model: Some(console_report),
            ..LaunchSessionTelemetry::default()
        }));
        let native_presenter = Arc::new(Mutex::new(None));
        let native_presenter_dropped = Arc::new(AtomicBool::new(true));
        let native_presenter_attached = Arc::new(AtomicBool::new(false));
        let initial_fallback = native_window
            .is_none()
            .then_some(NativePresentStatus::FallbackNoWindowTarget);
        let native_present_fallback = Arc::new(Mutex::new(initial_fallback));
        let native_teardown_done = Arc::new(AtomicBool::new(false));
        let native_wiring = Some(NativePresentWiring {
            target: Arc::new(Mutex::new(native_window)),
            presenter_slot: Arc::clone(&native_presenter),
            presenter_dropped: Arc::clone(&native_presenter_dropped),
            attached_flag: Arc::clone(&native_presenter_attached),
            fallback_slot: Arc::clone(&native_present_fallback),
        });

        let sink_bg = Arc::clone(&frame_sink);
        let input_bg = Arc::clone(&input_target);
        let logs_bg = Arc::clone(&logs);
        let state_bg = Arc::clone(&state);
        let val_bg = Arc::clone(&val_errs);
        let cap_bg = Arc::clone(&frame_cap);
        let session_host_bg = Arc::clone(&session_host);
        let kernel_bg = Arc::clone(&kernel);
        let shader_cache_bg = Arc::clone(&shader_cache_slot);
        let rebar_allocator_bg = Arc::clone(&rebar_allocator_slot);
        let cache_savers_bg = Arc::clone(&cache_savers);
        cache_savers.set_mem_ledger(crate::mem_ledger::MemLedger::from_env(session_started_at));
        let initial_presence_title = if title_path.is_none() {
            Some("Nyxia D3D12 Homebrew Demo".to_string())
        } else {
            None
        };
        let presence_title = Arc::new(Mutex::new(initial_presence_title));
        let presence_title_bg = Arc::clone(&presence_title);
        let telemetry_bg = Arc::clone(&telemetry);

        let handle = std::thread::Builder::new()
            .name("nyxia-guest-runtime".to_string())
            .stack_size(8 * 1024 * 1024)
            .spawn(move || {
                ensure_guest_stack_guarantee();
                run_session_thread(
                    title_path,
                    entry_override,
                    device,
                    validation,
                    trace_hle,
                    pipeline_cache_path,
                    shader_cache_path,
                    save_slot_paths,
                    native_wiring,
                    sink_bg,
                    input_bg,
                    logs_bg,
                    state_bg,
                    val_bg,
                    cap_bg,
                    session_host_bg,
                    kernel_bg,
                    shader_cache_bg,
                    rebar_allocator_bg,
                    cache_savers_bg,
                    telemetry_bg,
                    presence_title_bg,
                );
            })
            .expect("spawn guest runtime thread");

        Self {
            title_name,
            locked_save_slot_id,
            frame_sink,
            input_target,
            logs,
            state,
            validation_errors: val_errs,
            frame_cap,
            demo3d_settings: None,
            bench_settings: None,
            bench_paused: None,
            audio_muted: Arc::new(AtomicBool::new(false)),
            audio_volume: Arc::new(AtomicU32::new(1.0f32.to_bits())),
            session_host,
            kernel,
            shader_cache: shader_cache_slot,
            rebar_allocator: rebar_allocator_slot,
            cache_savers,
            telemetry,
            native_presenter,
            native_presenter_dropped,
            native_presenter_attached,
            native_present_fallback,
            native_teardown_done,
            presence_title,
            capture_first_nonblack,
            stop_initiated: AtomicBool::new(false),
            stop_reason: None,
            session_started_at,
            session_started_at_unix,
            timeline,
            startup_barrier_recorded: AtomicBool::new(false),
            baseline_dstorage_phase_timers,
            baseline_d3d12_phase_timers,
            high_res_timer: Some(HighResTimerGuard::acquire()),
            audio_stream: None,
            join_handle: Some(handle),
        }
    }

    /// Request a clean cooperative guest exit without blocking the UI thread.
    ///
    /// Idempotent: only the first invocation takes handles, spawns the reaper thread, and owns
    /// flipping `native_teardown_done` to `true` after teardown finishes (subsequent calls from
    /// `Drop` return immediately without signalling early).
    ///
    /// When a [`NativeSwapchainPresenter`] is attached, detaches it from [`FrameSink`] first and
    /// lets the reaper wait (bounded) for any in-flight `Present` clone to drop so
    /// `destroy_swapchain` runs while [`SessionHostGpu`] is still live. Whenever persistent cache
    /// savers are registered (for both native and non-native sessions), hands `session_host` to
    /// `nyxia-guest-reaper` under a [`super::cache::TeardownFlushGuard`] so the reaper runs
    /// [`SessionHostGpu::shutdown_and_release_resources`] off the UI thread strictly before
    /// flushing caches, then joins the runtime thread and flips `native_teardown_done` so the UI
    /// thread can safely call `DestroyWindow`.
    pub fn stop(&mut self) {
        if self.stop_initiated.swap(true, Ordering::AcqRel) {
            return;
        }
        // Calls the guest makes from here on are refused, so say first why.
        eprintln!(
            "[nyxia-app] session stop reason={} elapsed_ms={}",
            self.stop_reason.unwrap_or("session_dropped"),
            self.session_started_at().elapsed().as_millis()
        );
        // Final memory sample before anything is revoked.
        self.cache_savers.mem_ledger().stop();
        self.frame_sink.request_stop();
        self.audio_muted.store(true, Ordering::Release);
        if let Some(stream) = &self.audio_stream {
            stream.request_stop();
        }
        let presenter_dropped = Arc::clone(&self.native_presenter_dropped);
        let weak_presenter = self
            .native_presenter
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        let had_native = self.native_presenter_attached.swap(false, Ordering::AcqRel)
            || weak_presenter.is_some();
        if had_native {
            // Stop any new Present calls from cloning the presenter while existing clones drain.
            self.frame_sink.set_native_presenter(None);
        }
        let mut session_host = self
            .session_host
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        let audio_stream = self.audio_stream.take();
        let high_res_timer = self.high_res_timer.take();
        let join_handle = self.join_handle.take();
        let cache_savers = Arc::clone(&self.cache_savers);
        let telemetry = Arc::clone(&self.telemetry);
        let has_savers = !cache_savers.is_empty();
        // The guest of a quiet exit goes on calling and does not return: the process ends under
        // it, so its thread is left alone.
        let ending_process = self.frame_sink.is_exit_requested();
        if !had_native
            && !has_savers
            && let Some(host) = session_host.take()
        {
            host.shutdown_quiesce(false);
        }
        let teardown_done = Arc::clone(&self.native_teardown_done);
        if audio_stream.is_some() || join_handle.is_some() || session_host.is_some() || has_savers {
            let teardown_guard_slot = Arc::new(Mutex::new(
                has_savers.then(|| cache_savers.begin_teardown_flush()),
            ));
            let teardown_guard_reaper = Arc::clone(&teardown_guard_slot);
            let session_host_fallback = session_host.clone();
            let teardown_done_fallback = Arc::clone(&teardown_done);
            let cache_savers_fallback = Arc::clone(&cache_savers);
            let telemetry_fallback = Arc::clone(&telemetry);
            let spawn_res = std::thread::Builder::new()
                .name("nyxia-guest-reaper".to_string())
                .spawn(move || {
                    let teardown_guard = teardown_guard_reaper
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .take();
                    if had_native {
                        // Wait until `NativeSwapchainPresenter::drop` has COMPLETELY returned
                        // (tracked via `TrackedPresenterHost::drop`, which runs strictly after
                        // `destroy_swapchain`) — NOT just `Weak::strong_count() == 0`, which
                        // flips before `Drop::drop` finishes executing.
                        let deadline = Instant::now() + Duration::from_secs(2);
                        while !presenter_dropped.load(Ordering::Acquire)
                            && Instant::now() < deadline
                        {
                            std::thread::sleep(Duration::from_millis(2));
                        }
                        if !presenter_dropped.load(Ordering::Acquire) {
                            eprintln!(
                                "[nyxia-app] teardown: the presenter was not dropped after 2 s, \
                                 going on"
                            );
                        }
                    }
                    if let Some(host) = session_host {
                        if has_savers {
                            host.shutdown_and_release_resources(true);
                        } else {
                            host.shutdown_quiesce(false);
                        }
                    }
                    // Flush before `join()` so live guest loops that cannot unwind still persist
                    // `VkPipelineCache` and `ShaderCache` and populate `shader_cache_summary`.
                    cache_savers.flush(Some(&telemetry));
                    drop(teardown_guard);
                    drop(audio_stream);
                    drop(high_res_timer);
                    if let Some(handle) = join_handle.filter(|_| !ending_process) {
                        let _ = handle.join();
                    }
                    teardown_done.store(true, Ordering::Release);
                });
            if spawn_res.is_err() {
                if let Some(host) = session_host_fallback {
                    if has_savers {
                        host.shutdown_and_release_resources(true);
                    } else {
                        host.shutdown_quiesce(false);
                    }
                }
                drop(
                    teardown_guard_slot
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .take(),
                );
                cache_savers_fallback.flush(Some(&telemetry_fallback));
                teardown_done_fallback.store(true, Ordering::Release);
            }
        } else {
            cache_savers.flush(Some(&telemetry));
            teardown_done.store(true, Ordering::Release);
        }
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if matches!(*st, RuntimeState::Running { .. } | RuntimeState::Starting) {
            *st = RuntimeState::Stopped;
        }
    }
}

impl Drop for LaunchSession {
    fn drop(&mut self) {
        self.stop();
    }
}

pub(super) fn push_log(logs: &Mutex<Vec<String>>, msg: impl Into<String>) {
    let msg = msg.into();
    if std::env::var_os("NYXIA_TRACE").is_some() {
        eprintln!("[nyxia-runtime] {msg}");
    }
    let mut guard = logs.lock().unwrap_or_else(|p| p.into_inner());
    guard.push(msg);
    if guard.len() > 256 {
        let drain = guard.len() - 256;
        guard.drain(0..drain);
    }
}
