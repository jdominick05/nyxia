//! Clean-room guest PE32+ runtime launcher, retail import diagnostics,
//! and built-in D3D12 + GFX10.3 homebrew demo.

use nyxia_hle::nyxia_guest_fn;
use std::cell::RefCell;
use std::ffi::c_void;
use std::fs;
use std::mem::offset_of;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::boot_summary::{PipelineCacheSummary, ShaderCacheSummary};
use crate::native_surface::{
    NativePresentStatus, NativeWindowTarget, present_mode_candidates_for_cap, present_mode_label,
};
use crate::pipeline_cache::{
    PipelineCacheLoadOutcome, PipelineCacheSaver, ShaderCacheSaver,
    format_pipeline_cache_init_diagnostic, format_shader_cache_load_diagnostic,
    load_pipeline_cache_bytes_with_outcome, resolve_gui_cache_paths,
};
use anyhow::{Context as AnyhowContext, Result, anyhow, ensure};
use gantry_host::context::{Context as GantryContext, validation_errors};
use gantry_host::vkhost::VkHost;
use gantry_host_api::pipeline::ShaderStage;
use gantry_host_api::swapchain::PresentMode;
use gantry_host_api::{GpuError, HostGpu};
use nyxia_d3d12::com::{
    IID_ID3D12COMMAND_ALLOCATOR, IID_ID3D12COMMAND_QUEUE, IID_ID3D12DEVICE, IID_ID3D12FENCE,
    IID_ID3D12GRAPHICS_COMMAND_LIST, IID_ID3D12PIPELINE_STATE, IID_ID3D12RESOURCE,
    IID_ID3D12ROOT_SIGNATURE, IID_IDXGI_FACTORY4, IID_IDXGI_SWAP_CHAIN3, IUnknownVtbl,
};
use nyxia_d3d12::device::ID3D12DeviceVtbl;
use nyxia_d3d12::dxgi::{
    DXGI_ALPHA_MODE_UNSPECIFIED, DXGI_SCALING_STRETCH, DXGI_SWAP_CHAIN_DESC1,
    DXGI_SWAP_EFFECT_FLIP_DISCARD, DXGI_USAGE_RENDER_TARGET_OUTPUT, IDXGIFactory4Vtbl,
    IDXGISwapChain3Vtbl,
};
use nyxia_d3d12::fence::ID3D12FenceVtbl;
use nyxia_d3d12::queue::ID3D12CommandQueueVtbl;
use nyxia_d3d12::resource::ID3D12ResourceVtbl;
use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
use nyxia_d3d12::shader::{
    NyxsInput, NyxsInputKind, NyxsRootShape, NyxsSgprBinding, NyxsShaderPackage,
};
use nyxia_d3d12::types::{
    D3D12_COMMAND_LIST_TYPE_DIRECT, D3D12_COMMAND_QUEUE_DESC, D3D12_COMPUTE_PIPELINE_STATE_DESC,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_SHADER_BYTECODE, D3D12_TEXTURE_COPY_LOCATION,
    DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC,
};
use nyxia_d3d12::{
    D3D12RuntimeContext, EventSignalerCallback, FrameSink, GuestAllocationOutcome, GuestMemoryPin,
    GuestMemoryPinner, GuestResourceAllocator, GuestVirtualAllocation, NativeSwapchainPresenter,
    SessionHostGpu, VirtualAllocationQueryCallback, d3d12_export_table,
};
use nyxia_d3d12::{allocator::ID3D12CommandAllocatorVtbl, cmdlist::ID3D12GraphicsCommandListVtbl};
use nyxia_hle::pe::{
    IMAGE_DIRECTORY_ENTRY_BASERELOC, IMAGE_DIRECTORY_ENTRY_IAT, IMAGE_DIRECTORY_ENTRY_IMPORT,
    IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC, IMAGE_SCN_MEM_EXECUTE,
    IMAGE_SCN_MEM_READ, IMAGE_SCN_MEM_WRITE, ImportSymbol, PeImage,
};
use nyxia_hle::{
    ExportRegistry, GuestEntryOutcome, KernelContext, LoadOptions, XMemTitleHookAllocOutcome,
    lookup_module_base_for_pc, xmem_alloc_through_title_hooks, xmem_free_guest,
};
use nyxia_os::{
    AudioPlaybackStream, HostClock, HostMemory, RingBufferAudio, VirtualInput, default_clock,
    default_memory,
};
use nyxia_vfs::{LayeredVfs, LooseDirVfs, SzvdOptions, SzvdReader, SzvdWriter, TitleVfs};

use crate::bench::{BENCH_DISPLAY_TITLE, BenchSessionSettings, run_bench_session_thread};
use crate::demo3d::{Demo3dSettings, run_3d_session_thread};
use crate::upscale::FrameCapMode;

const fn frame_cap_to_u8(mode: FrameCapMode) -> u8 {
    match mode {
        FrameCapMode::Uncapped => 0,
        FrameCapMode::Fps60 => 1,
        FrameCapMode::Fps120 => 2,
    }
}

const fn frame_cap_from_u8(v: u8) -> FrameCapMode {
    match v {
        0 => FrameCapMode::Uncapped,
        2 => FrameCapMode::Fps120,
        _ => FrameCapMode::Fps60,
    }
}

thread_local! {
    static PACED_CLOCK: RefCell<Option<(Arc<dyn HostClock>, Arc<AtomicU8>, u64)>> =
        const { RefCell::new(None) };
}

nyxia_guest_fn! {
extern "win64" fn guest_paced_sleep(ms: u32) {
    if ms != 16 {
        if ms > 0 {
            std::thread::sleep(Duration::from_millis(u64::from(ms)));
        }
        return;
    }
    let handled = PACED_CLOCK.with(|slot| {
        let mut guard = slot.borrow_mut();
        let Some((clock, cap_atomic, next_deadline)) = guard.as_mut() else {
            return false;
        };
        let mode = frame_cap_from_u8(cap_atomic.load(Ordering::Acquire));
        let interval = mode.target_interval_ns();
        if interval == 0 {
            return true;
        }
        *next_deadline += interval;
        let now = clock.now_nanos();
        if now < *next_deadline {
            let rem = *next_deadline - now;
            if rem > 2_000_000 {
                std::thread::sleep(Duration::from_nanos(rem - 2_000_000));
            }
            while clock.now_nanos() < *next_deadline {
                std::hint::spin_loop();
            }
        } else {
            *next_deadline = now;
        }
        true
    });
    if !handled && ms > 0 {
        std::thread::sleep(Duration::from_millis(u64::from(ms)));
    }
}
}

pub const DEMO_WIDTH: u32 = 256;
pub const DEMO_HEIGHT: u32 = 256;
const DEMO_UAV_BYTES: u64 = (DEMO_WIDTH as u64) * (DEMO_HEIGHT as u64) * 4;
const NULL_SOFFSET: u32 = gfx10_spv::gfx10::NULL as u32;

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
    pub(crate) gpu_initialized: bool,
    pub(crate) pipeline_cache_summary: Option<PipelineCacheSummary>,
    pub(crate) shader_cache_summary: Option<ShaderCacheSummary>,
}

/// Handle to a running (or completed) guest emulation session.
pub struct LaunchSession {
    pub title_name: String,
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
    session_host: Arc<Mutex<Option<Arc<SessionHostGpu>>>>,
    shader_cache: Arc<Mutex<Option<Arc<nyxia_d3d12::ShaderCache>>>>,
    cache_savers: Arc<CacheSaverSlots>,
    telemetry: Arc<Mutex<LaunchSessionTelemetry>>,
    native_presenter: Arc<Mutex<Option<Weak<NativeSwapchainPresenter>>>>,
    native_presenter_dropped: Arc<AtomicBool>,
    native_presenter_attached: Arc<AtomicBool>,
    native_present_fallback: Arc<Mutex<Option<NativePresentStatus>>>,
    native_teardown_done: Arc<AtomicBool>,
    stop_initiated: AtomicBool,
    session_started_at: Instant,
    audio_stream: Option<AudioPlaybackStream>,
    join_handle: Option<JoinHandle<()>>,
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
            native_window,
        )
    }

    /// Launch the built-in 3D rotating-geometry GFX10.3 temporal homebrew demo.
    #[must_use]
    pub fn start_homebrew_3d_demo(
        device: Option<usize>,
        validation: bool,
        settings: Arc<Mutex<Demo3dSettings>>,
    ) -> Self {
        let frame_sink = Arc::new(FrameSink::new());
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
            shader_cache: Arc::new(Mutex::new(None)),
            cache_savers: CacheSaverSlots::new(),
            telemetry: Arc::new(Mutex::new(LaunchSessionTelemetry::default())),
            native_presenter: Arc::new(Mutex::new(None)),
            native_presenter_dropped: Arc::new(AtomicBool::new(true)),
            native_presenter_attached: Arc::new(AtomicBool::new(false)),
            native_present_fallback: Arc::new(Mutex::new(Some(
                NativePresentStatus::FallbackNoWindowTarget,
            ))),
            native_teardown_done: Arc::new(AtomicBool::new(false)),
            stop_initiated: AtomicBool::new(false),
            session_started_at: Instant::now(),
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
        let frame_sink = Arc::new(FrameSink::new());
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
            shader_cache: Arc::new(Mutex::new(None)),
            cache_savers: CacheSaverSlots::new(),
            telemetry: Arc::new(Mutex::new(LaunchSessionTelemetry::default())),
            native_presenter: Arc::new(Mutex::new(None)),
            native_presenter_dropped: Arc::new(AtomicBool::new(true)),
            native_presenter_attached: Arc::new(AtomicBool::new(false)),
            native_present_fallback: Arc::new(Mutex::new(Some(
                NativePresentStatus::FallbackNoWindowTarget,
            ))),
            native_teardown_done: Arc::new(AtomicBool::new(false)),
            stop_initiated: AtomicBool::new(false),
            session_started_at: Instant::now(),
            audio_stream,
            join_handle: Some(handle),
        }
    }

    /// Launch a library title (`.szvd` archive or loose directory) on a background thread.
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
        native_window: Option<NativeWindowTarget>,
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
            native_window,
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

    /// Instant when this session was spawned (used for startup elapsed timer).
    #[must_use]
    pub fn session_started_at(&self) -> Instant {
        self.session_started_at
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
            flag.store(paused, Ordering::Release);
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

    /// Snapshot live [`nyxia_d3d12::ShaderCacheStats`] if the session's shader cache is attached.
    #[must_use]
    pub fn shader_cache_stats(&self) -> Option<nyxia_d3d12::ShaderCacheStats> {
        self.shader_cache
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_ref()
            .map(|sc| sc.stats())
    }

    /// Return `true` while a GPU-resident [`NativeSwapchainPresenter`] is attached.
    #[must_use]
    pub fn has_native_presenter(&self) -> bool {
        self.native_presenter_attached.load(Ordering::Acquire)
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

    /// Snapshot privacy-safe runtime telemetry retained for `--launch` summary reporting.
    #[must_use]
    pub(crate) fn telemetry_snapshot(&self) -> LaunchSessionTelemetry {
        self.telemetry
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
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
        native_window: Option<NativeWindowTarget>,
    ) -> Self {
        let (pipeline_cache_path, shader_cache_path) = resolve_gui_cache_paths(
            shader_cache_enabled,
            pipeline_cache_override,
            shader_cache_override,
        );
        let frame_sink = Arc::new(FrameSink::new());
        let input_target = Arc::new(Mutex::new(None));
        let logs = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::new(Mutex::new(RuntimeState::Starting));
        let val_errs = Arc::new(AtomicUsize::new(0));
        let frame_cap = Arc::new(AtomicU8::new(frame_cap_to_u8(frame_cap_mode)));
        let session_host = Arc::new(Mutex::new(None));
        let shader_cache_slot = Arc::new(Mutex::new(None));
        let cache_savers = CacheSaverSlots::new();
        let telemetry = Arc::new(Mutex::new(LaunchSessionTelemetry::default()));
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
        let shader_cache_bg = Arc::clone(&shader_cache_slot);
        let cache_savers_bg = Arc::clone(&cache_savers);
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
                    pipeline_cache_path,
                    shader_cache_path,
                    native_wiring,
                    sink_bg,
                    input_bg,
                    logs_bg,
                    state_bg,
                    val_bg,
                    cap_bg,
                    session_host_bg,
                    shader_cache_bg,
                    cache_savers_bg,
                    telemetry_bg,
                );
            })
            .expect("spawn guest runtime thread");

        Self {
            title_name,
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
            shader_cache: shader_cache_slot,
            cache_savers,
            telemetry,
            native_presenter,
            native_presenter_dropped,
            native_presenter_attached,
            native_present_fallback,
            native_teardown_done,
            stop_initiated: AtomicBool::new(false),
            session_started_at: Instant::now(),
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
    /// `destroy_swapchain` runs while [`SessionHostGpu`] is still live, then revokes the host,
    /// flushes persistent pipeline/shader caches idempotently (even if the guest thread never
    /// unwinds), joins the runtime thread, and flips `native_teardown_done` so the UI thread can
    /// safely call `DestroyWindow`.
    pub fn stop(&mut self) {
        if self.stop_initiated.swap(true, Ordering::AcqRel) {
            return;
        }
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
        let session_host = self
            .session_host
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .take();
        if !had_native && let Some(ref host) = session_host {
            host.shutdown_quiesce(false);
        }
        let audio_stream = self.audio_stream.take();
        let join_handle = self.join_handle.take();
        let cache_savers = Arc::clone(&self.cache_savers);
        let telemetry = Arc::clone(&self.telemetry);
        let has_savers = !cache_savers.is_empty();
        let teardown_done = Arc::clone(&self.native_teardown_done);
        if audio_stream.is_some()
            || join_handle.is_some()
            || (had_native && session_host.is_some())
            || has_savers
        {
            let teardown_done_fallback = Arc::clone(&teardown_done);
            let cache_savers_fallback = Arc::clone(&cache_savers);
            let telemetry_fallback = Arc::clone(&telemetry);
            let spawn_res = std::thread::Builder::new()
                .name("nyxia-guest-reaper".to_string())
                .spawn(move || {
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
                        if let Some(host) = session_host {
                            host.shutdown_quiesce(false);
                        }
                    }
                    // Flush before `join()` so live guest loops that cannot unwind still persist
                    // `VkPipelineCache` and `ShaderCache` and populate `shader_cache_summary`.
                    cache_savers.flush(Some(&telemetry));
                    drop(audio_stream);
                    if let Some(handle) = join_handle {
                        let _ = handle.join();
                    }
                    teardown_done.store(true, Ordering::Release);
                });
            if spawn_res.is_err() {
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

fn push_log(logs: &Mutex<Vec<String>>, msg: impl Into<String>) {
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

/// Adapt `KernelContext`'s tracked guest virtual allocations to the `nyxia-d3d12` query callback.
pub(crate) fn kernel_virtual_allocation_query(
    kernel: &Arc<KernelContext>,
) -> VirtualAllocationQueryCallback {
    let kernel = Arc::clone(kernel);
    Arc::new(move |addr: usize| {
        kernel
            .query_virtual_allocation(addr)
            .map(|info| GuestVirtualAllocation {
                allocation_base: info.allocation_base,
                allocation_size: info.allocation_size,
                region_base: info.region_base,
                region_size: info.region_size,
                committed: info.committed,
                protection: info.protection,
            })
    })
}

struct KernelGuestResourceAllocator {
    kernel: Arc<KernelContext>,
}

impl GuestResourceAllocator for KernelGuestResourceAllocator {
    fn allocate(&self, size: usize, attributes: u64) -> GuestAllocationOutcome {
        match xmem_alloc_through_title_hooks(&self.kernel, size, attributes) {
            XMemTitleHookAllocOutcome::Absent => GuestAllocationOutcome::Skipped,
            XMemTitleHookAllocOutcome::Allocated(address) => {
                GuestAllocationOutcome::Allocated(address)
            }
            XMemTitleHookAllocOutcome::Failed => GuestAllocationOutcome::Failed,
        }
    }

    fn free(&self, address: usize, attributes: u64) {
        xmem_free_guest(&self.kernel, address as *mut c_void, attributes);
    }
}

/// Adapt `KernelContext`'s guest `XMem` title hooks to the `nyxia-d3d12` committed-resource
/// allocator interface.
pub(crate) fn kernel_guest_resource_allocator(
    kernel: &Arc<KernelContext>,
) -> Arc<dyn GuestResourceAllocator> {
    Arc::new(KernelGuestResourceAllocator {
        kernel: Arc::clone(kernel),
    })
}

struct KernelGuestMemoryPin(#[allow(dead_code)] nyxia_hle::kernel::VirtualRangePin);

impl GuestMemoryPin for KernelGuestMemoryPin {}

struct KernelGuestMemoryPinner {
    kernel: Arc<KernelContext>,
}

impl GuestMemoryPinner for KernelGuestMemoryPinner {
    fn pin_readable(&self, addr: usize, size: usize) -> Option<Box<dyn GuestMemoryPin>> {
        self.kernel
            .pin_virtual_range(addr, size)
            .map(|pin| Box::new(KernelGuestMemoryPin(pin)) as Box<dyn GuestMemoryPin>)
    }

    fn pin_writable(&self, addr: usize, size: usize) -> Option<Box<dyn GuestMemoryPin>> {
        self.kernel
            .pin_virtual_range_writable(addr, size)
            .map(|pin| Box::new(KernelGuestMemoryPin(pin)) as Box<dyn GuestMemoryPin>)
    }
}

/// Adapt `KernelContext`'s tracked guest virtual-memory pinning to the `nyxia-d3d12` pinner
/// interface gating zero-copy host buffer imports.
pub(crate) fn kernel_guest_memory_pinner(
    kernel: &Arc<KernelContext>,
) -> Arc<dyn GuestMemoryPinner> {
    Arc::new(KernelGuestMemoryPinner {
        kernel: Arc::clone(kernel),
    })
}

/// Build a D3D12 runtime context with the guest virtual-allocation query, the HLE-backed
/// committed-resource guest allocator, and the guest virtual-memory pinner installed.
pub(crate) fn build_d3d12_runtime_context(
    host: Arc<dyn HostGpu>,
    frame_sink: Arc<FrameSink>,
    event_signaler: Option<EventSignalerCallback>,
    kernel: &Arc<KernelContext>,
) -> Arc<D3D12RuntimeContext> {
    D3D12RuntimeContext::new(host, frame_sink, event_signaler)
        .with_virtual_allocation_query(kernel_virtual_allocation_query(kernel))
        .with_guest_resource_allocator(kernel_guest_resource_allocator(kernel))
        .with_guest_memory_pinner(kernel_guest_memory_pinner(kernel))
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Result<Self> {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("nyxia-rt-{prefix}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct NativePresentWiring {
    target: Arc<Mutex<Option<NativeWindowTarget>>>,
    presenter_slot: Arc<Mutex<Option<Weak<NativeSwapchainPresenter>>>>,
    presenter_dropped: Arc<AtomicBool>,
    attached_flag: Arc<AtomicBool>,
    fallback_slot: Arc<Mutex<Option<NativePresentStatus>>>,
}

/// Thin `HostGpu` forwarding wrapper held by `NativeSwapchainPresenter`.
///
/// Rust drops struct fields strictly **after** `Drop::drop` returns, so setting `dropped` in
/// `TrackedPresenterHost::drop` guarantees `destroy_swapchain` has fully completed before the
/// reaper thread revokes [`SessionHostGpu`] — eliminating the `Weak::strong_count() == 0` race.
struct TrackedPresenterHost {
    inner: Arc<SessionHostGpu>,
    dropped: Arc<AtomicBool>,
}

impl Drop for TrackedPresenterHost {
    fn drop(&mut self) {
        self.dropped.store(true, Ordering::Release);
    }
}

impl HostGpu for TrackedPresenterHost {
    fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
        self.inner.adapter_info()
    }
    fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
        self.inner.device_info()
    }
    fn features(&self) -> &gantry_host_api::device::Features {
        self.inner.features()
    }
    fn create_buffer(
        &self,
        desc: &gantry_host_api::resource::BufferDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::BufferId> {
        self.inner.create_buffer(desc)
    }
    fn destroy_buffer(&self, buffer: gantry_host_api::BufferId) {
        self.inner.destroy_buffer(buffer);
    }
    fn buffer_desc(
        &self,
        buffer: gantry_host_api::BufferId,
    ) -> gantry_host_api::GpuResult<gantry_host_api::resource::BufferDesc> {
        self.inner.buffer_desc(buffer)
    }
    fn buffer_address(
        &self,
        buffer: gantry_host_api::BufferId,
    ) -> gantry_host_api::GpuResult<gantry_host_api::resource::GpuAddress> {
        self.inner.buffer_address(buffer)
    }
    fn map_buffer(
        &self,
        buffer: gantry_host_api::BufferId,
        offset: u64,
        size: u64,
    ) -> gantry_host_api::GpuResult<gantry_host_api::resource::MappedRange<'_>> {
        self.inner.map_buffer(buffer, offset, size)
    }
    fn unmap_buffer(&self, range: gantry_host_api::resource::MappedRange<'_>) {
        self.inner.unmap_buffer(range);
    }
    fn create_texture(
        &self,
        desc: &gantry_host_api::resource::TextureDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::TextureId> {
        self.inner.create_texture(desc)
    }
    fn destroy_texture(&self, texture: gantry_host_api::TextureId) {
        self.inner.destroy_texture(texture);
    }
    fn texture_desc(
        &self,
        texture: gantry_host_api::TextureId,
    ) -> gantry_host_api::GpuResult<gantry_host_api::resource::TextureDesc> {
        self.inner.texture_desc(texture)
    }
    fn create_texture_view(
        &self,
        desc: &gantry_host_api::resource::TextureViewDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::TextureViewId> {
        self.inner.create_texture_view(desc)
    }
    fn destroy_texture_view(&self, view: gantry_host_api::TextureViewId) {
        self.inner.destroy_texture_view(view);
    }
    fn create_descriptor_heap(
        &self,
        desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::DescriptorHeapId> {
        self.inner.create_descriptor_heap(desc)
    }
    fn destroy_descriptor_heap(&self, heap: gantry_host_api::DescriptorHeapId) {
        self.inner.destroy_descriptor_heap(heap);
    }
    fn write_descriptors(
        &self,
        heap: gantry_host_api::DescriptorHeapId,
        first: u32,
        descriptors: &[gantry_host_api::descriptor::Descriptor],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.write_descriptors(heap, first, descriptors)
    }
    fn copy_descriptors(
        &self,
        copies: &[gantry_host_api::descriptor::DescriptorCopy],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.copy_descriptors(copies)
    }
    fn descriptors_written(&self, range: gantry_host_api::descriptor::DescriptorRange) {
        self.inner.descriptors_written(range);
    }
    fn create_root_signature(
        &self,
        desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
    ) -> gantry_host_api::GpuResult<gantry_host_api::RootSignatureId> {
        self.inner.create_root_signature(desc)
    }
    fn destroy_root_signature(&self, signature: gantry_host_api::RootSignatureId) {
        self.inner.destroy_root_signature(signature);
    }
    fn create_graphics_pipeline(
        &self,
        desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
    ) -> gantry_host_api::GpuResult<gantry_host_api::GraphicsPipelineId> {
        self.inner.create_graphics_pipeline(desc)
    }
    fn destroy_graphics_pipeline(&self, pipeline: gantry_host_api::GraphicsPipelineId) {
        self.inner.destroy_graphics_pipeline(pipeline);
    }
    fn create_compute_pipeline(
        &self,
        desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
    ) -> gantry_host_api::GpuResult<gantry_host_api::ComputePipelineId> {
        self.inner.create_compute_pipeline(desc)
    }
    fn destroy_compute_pipeline(&self, pipeline: gantry_host_api::ComputePipelineId) {
        self.inner.destroy_compute_pipeline(pipeline);
    }
    fn create_command_list(
        &self,
        kind: gantry_host_api::command::CommandListKind,
    ) -> gantry_host_api::GpuResult<gantry_host_api::CommandListId> {
        self.inner.create_command_list(kind)
    }
    fn destroy_command_list(&self, list: gantry_host_api::CommandListId) {
        self.inner.destroy_command_list(list);
    }
    fn begin_command_list(
        &self,
        list: gantry_host_api::CommandListId,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.begin_command_list(list)
    }
    fn end_command_list(
        &self,
        list: gantry_host_api::CommandListId,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.end_command_list(list)
    }
    fn reset_command_list(
        &self,
        list: gantry_host_api::CommandListId,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.reset_command_list(list)
    }
    fn barriers(
        &self,
        list: gantry_host_api::CommandListId,
        barriers: &[gantry_host_api::command::Barrier],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.barriers(list, barriers)
    }
    fn copy_buffer(
        &self,
        list: gantry_host_api::CommandListId,
        copy: &gantry_host_api::command::BufferCopy,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.copy_buffer(list, copy)
    }
    fn copy_texture(
        &self,
        list: gantry_host_api::CommandListId,
        copy: &gantry_host_api::command::TextureCopy,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.copy_texture(list, copy)
    }
    fn copy_buffer_to_texture(
        &self,
        list: gantry_host_api::CommandListId,
        copy: &gantry_host_api::command::BufferTextureCopy,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.copy_buffer_to_texture(list, copy)
    }
    fn copy_texture_to_buffer(
        &self,
        list: gantry_host_api::CommandListId,
        copy: &gantry_host_api::command::BufferTextureCopy,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.copy_texture_to_buffer(list, copy)
    }
    fn clear_render_target(
        &self,
        list: gantry_host_api::CommandListId,
        view: gantry_host_api::TextureViewId,
        color: [f32; 4],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.clear_render_target(list, view, color)
    }
    fn clear_depth_stencil(
        &self,
        list: gantry_host_api::CommandListId,
        view: gantry_host_api::TextureViewId,
        depth: f32,
        stencil: u8,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.clear_depth_stencil(list, view, depth, stencil)
    }
    fn begin_render_pass(
        &self,
        list: gantry_host_api::CommandListId,
        desc: &gantry_host_api::command::RenderPassDesc<'_>,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.begin_render_pass(list, desc)
    }
    fn end_render_pass(
        &self,
        list: gantry_host_api::CommandListId,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.end_render_pass(list)
    }
    fn set_viewports(
        &self,
        list: gantry_host_api::CommandListId,
        viewports: &[gantry_host_api::command::Viewport],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_viewports(list, viewports)
    }
    fn set_scissors(
        &self,
        list: gantry_host_api::CommandListId,
        scissors: &[gantry_host_api::command::ScissorRect],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_scissors(list, scissors)
    }
    fn bind_graphics_pipeline(
        &self,
        list: gantry_host_api::CommandListId,
        pipeline: gantry_host_api::GraphicsPipelineId,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.bind_graphics_pipeline(list, pipeline)
    }
    fn bind_compute_pipeline(
        &self,
        list: gantry_host_api::CommandListId,
        pipeline: gantry_host_api::ComputePipelineId,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.bind_compute_pipeline(list, pipeline)
    }
    fn set_root_constants(
        &self,
        list: gantry_host_api::CommandListId,
        constants: gantry_host_api::command::RootConstants<'_>,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_root_constants(list, constants)
    }
    fn set_root_descriptor(
        &self,
        list: gantry_host_api::CommandListId,
        descriptor: gantry_host_api::command::RootDescriptor,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_root_descriptor(list, descriptor)
    }
    fn set_descriptor_table(
        &self,
        list: gantry_host_api::CommandListId,
        table: gantry_host_api::command::DescriptorTable<'_>,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_descriptor_table(list, table)
    }
    fn set_vertex_buffers(
        &self,
        list: gantry_host_api::CommandListId,
        first_slot: u32,
        views: &[gantry_host_api::command::VertexBufferView],
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_vertex_buffers(list, first_slot, views)
    }
    fn set_index_buffer(
        &self,
        list: gantry_host_api::CommandListId,
        view: gantry_host_api::command::IndexBufferView,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.set_index_buffer(list, view)
    }
    fn draw(
        &self,
        list: gantry_host_api::CommandListId,
        args: gantry_host_api::command::DrawArgs,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.draw(list, args)
    }
    fn draw_indexed(
        &self,
        list: gantry_host_api::CommandListId,
        args: gantry_host_api::command::DrawIndexedArgs,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.draw_indexed(list, args)
    }
    fn dispatch(
        &self,
        list: gantry_host_api::CommandListId,
        args: gantry_host_api::command::DispatchArgs,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.dispatch(list, args)
    }
    fn create_fence(
        &self,
        initial_value: u64,
    ) -> gantry_host_api::GpuResult<gantry_host_api::FenceId> {
        self.inner.create_fence(initial_value)
    }
    fn destroy_fence(&self, fence: gantry_host_api::FenceId) {
        self.inner.destroy_fence(fence);
    }
    fn fence_value(&self, fence: gantry_host_api::FenceId) -> gantry_host_api::GpuResult<u64> {
        self.inner.fence_value(fence)
    }
    fn submit(
        &self,
        desc: &gantry_host_api::command::SubmitDesc<'_>,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.submit(desc)
    }
    fn wait_fence(
        &self,
        fence: gantry_host_api::FenceId,
        value: u64,
        timeout_ns: Option<u64>,
    ) -> gantry_host_api::GpuResult<()> {
        self.inner.wait_fence(fence, value, timeout_ns)
    }
    fn wait_idle(&self) -> gantry_host_api::GpuResult<()> {
        self.inner.wait_idle()
    }
    fn create_swapchain(
        &self,
        desc: &gantry_host_api::swapchain::SwapchainDesc,
    ) -> gantry_host_api::GpuResult<gantry_host_api::SwapchainId> {
        self.inner.create_swapchain(desc)
    }
    fn destroy_swapchain(&self, swapchain: gantry_host_api::SwapchainId) {
        self.inner.destroy_swapchain(swapchain);
    }
    fn swapchain_info(
        &self,
        swapchain: gantry_host_api::SwapchainId,
    ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
        self.inner.swapchain_info(swapchain)
    }
    fn acquire_next_image(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        timeout_ns: Option<u64>,
    ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::AcquiredImage> {
        self.inner.acquire_next_image(swapchain, timeout_ns)
    }
    fn present(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        image: gantry_host_api::swapchain::AcquiredImage,
    ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::PresentResult> {
        self.inner.present(swapchain, image)
    }
    fn resize_swapchain(
        &self,
        swapchain: gantry_host_api::SwapchainId,
        width: u32,
        height: u32,
    ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
        self.inner.resize_swapchain(swapchain, width, height)
    }
}

/// Try creating a [`NativeSwapchainPresenter`] using the ordered `PresentMode` candidates for
/// `frame_cap`, retrying only on `GpuError::Unsupported("present mode")`.
fn try_create_native_presenter(
    host: Arc<dyn HostGpu>,
    target: NativeWindowTarget,
    frame_cap: FrameCapMode,
) -> std::result::Result<(Arc<NativeSwapchainPresenter>, PresentMode), GpuError> {
    let mut last_err = GpuError::Unsupported("present mode");
    let width = target.initial_width.max(1);
    let height = target.initial_height.max(1);
    let surface = target.to_surface_target();
    for &mode in present_mode_candidates_for_cap(frame_cap) {
        match NativeSwapchainPresenter::new(Arc::clone(&host), surface, width, height, mode) {
            Ok(presenter) => return Ok((Arc::new(presenter), mode)),
            Err(err @ GpuError::Unsupported("present mode")) => {
                last_err = err;
            }
            Err(err) => return Err(err),
        }
    }
    Err(last_err)
}

#[derive(Default)]
struct CacheSaverState {
    pipeline: Option<PipelineCacheSaver>,
    shader: Option<ShaderCacheSaver>,
    active_flushes: usize,
}

/// Shared one-shot slots coordinating [`PipelineCacheSaver`] and [`ShaderCacheSaver`] teardown
/// between [`LaunchSession::stop`] (and its reaper thread) and [`SessionHostShutdownGuard`].
///
/// The mutex is held only to move savers out and track `active_flushes`; disk I/O and telemetry
/// locking always happen after releasing the mutex.
pub(crate) struct CacheSaverSlots {
    state: Mutex<CacheSaverState>,
    cv: Condvar,
}

impl CacheSaverSlots {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(CacheSaverState::default()),
            cv: Condvar::new(),
        })
    }

    pub(crate) fn is_empty(&self) -> bool {
        let state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        state.pipeline.is_none() && state.shader.is_none()
    }

    pub(crate) fn set_pipeline(&self, saver: PipelineCacheSaver) {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .pipeline = Some(saver);
    }

    pub(crate) fn set_shader(&self, saver: ShaderCacheSaver) {
        self.state.lock().unwrap_or_else(|p| p.into_inner()).shader = Some(saver);
    }

    /// Take and run each pending saver at most once without holding the slot mutex across I/O.
    pub(crate) fn flush(&self, telemetry: Option<&Arc<Mutex<LaunchSessionTelemetry>>>) {
        let (pipeline_saver, shader_saver) = {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            let pipeline = state.pipeline.take();
            let shader = state.shader.take();
            if pipeline.is_none() && shader.is_none() {
                return;
            }
            state.active_flushes += 1;
            (pipeline, shader)
        };
        struct ActiveFlushGuard<'a>(&'a CacheSaverSlots);
        impl Drop for ActiveFlushGuard<'_> {
            fn drop(&mut self) {
                let mut state = self.0.state.lock().unwrap_or_else(|p| p.into_inner());
                state.active_flushes -= 1;
                if state.active_flushes == 0 {
                    self.0.cv.notify_all();
                }
            }
        }
        let _active_guard = ActiveFlushGuard(self);
        if let Some(mut saver) = pipeline_saver {
            saver.save_once();
        }
        if let Some(mut saver) = shader_saver {
            saver.save_once();
            if let Some(telemetry) = telemetry {
                telemetry
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .shader_cache_summary = Some(saver.summary());
            }
        }
    }

    /// Wait (bounded) until all in-flight [`Self::flush`] calls complete.
    pub(crate) fn wait_for_active_flush(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        while state.active_flushes > 0 {
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                return false;
            };
            let (next, res) = self
                .cv
                .wait_timeout(state, remaining)
                .unwrap_or_else(|p| p.into_inner());
            state = next;
            if res.timed_out() && state.active_flushes > 0 {
                return false;
            }
        }
        true
    }

    /// Flush any pending savers and wait (bounded) for any concurrent in-flight flush to finish.
    pub(crate) fn flush_and_wait(
        &self,
        telemetry: Option<&Arc<Mutex<LaunchSessionTelemetry>>>,
        timeout: Duration,
    ) -> bool {
        self.flush(telemetry);
        self.wait_for_active_flush(timeout)
    }
}

struct SessionHostShutdownGuard {
    host: Option<Arc<SessionHostGpu>>,
    slot: Arc<Mutex<Option<Arc<SessionHostGpu>>>>,
    frame_sink: Option<Arc<FrameSink>>,
    native_attached: Option<Arc<AtomicBool>>,
    cache_savers: Arc<CacheSaverSlots>,
    telemetry: Option<Arc<Mutex<LaunchSessionTelemetry>>>,
    quiesce: bool,
}

impl SessionHostShutdownGuard {
    fn shutdown_now(&mut self, quiesce: bool) {
        // Detach and drop any attached NativeSwapchainPresenter BEFORE revoking SessionHostGpu
        // so `destroy_swapchain` executes against a live host instead of becoming a no-op.
        if let Some(sink) = &self.frame_sink {
            let presenter = sink.native_presenter();
            sink.set_native_presenter(None);
            drop(presenter);
        }
        if let Some(attached) = &self.native_attached {
            attached.store(false, Ordering::Release);
        }
        if let Some(host) = self.host.take() {
            host.shutdown_quiesce(quiesce);
            let mut slot = self.slot.lock().unwrap_or_else(|p| p.into_inner());
            if slot.as_ref().is_some_and(|cur| Arc::ptr_eq(cur, &host)) {
                *slot = None;
            }
        }
        self.cache_savers.flush(self.telemetry.as_ref());
    }
}

impl Drop for SessionHostShutdownGuard {
    fn drop(&mut self) {
        self.shutdown_now(self.quiesce);
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn ensure_guest_stack_guarantee() {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetThreadStackGuarantee(stack_size_in_bytes: *mut u32) -> i32;
    }
    let mut guarantee: u32 = 20_480;
    // SAFETY: `guarantee` is a valid mutable `u32` out-parameter reserving stack headroom for VEH handling.
    unsafe {
        let _ = SetThreadStackGuarantee(&mut guarantee);
    }
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
fn ensure_guest_stack_guarantee() {}

/// Run the built-in clean-room D3D12 + GFX10.3 homebrew demo headlessly for CLI / CI.
pub fn run_homebrew_demo_cli(
    device: Option<usize>,
    validation: bool,
    dump_png: Option<&Path>,
) -> Result<()> {
    let started = Instant::now();
    let baseline = validation_errors();
    let frame_sink = Arc::new(FrameSink::new());
    frame_sink.enable_first_frame_capture();
    let input_target = Arc::new(Mutex::new(None));
    let logs = Arc::new(Mutex::new(Vec::new()));
    let state = Arc::new(Mutex::new(RuntimeState::Starting));
    let val_errs = Arc::new(AtomicUsize::new(0));

    let sink_bg = Arc::clone(&frame_sink);
    let input_bg = Arc::clone(&input_target);
    let logs_bg = Arc::clone(&logs);
    let state_bg = Arc::clone(&state);
    let val_bg = Arc::clone(&val_errs);

    let cap = Arc::new(AtomicU8::new(frame_cap_to_u8(FrameCapMode::Uncapped)));
    let session_host = Arc::new(Mutex::new(None));
    let shader_cache_slot = Arc::new(Mutex::new(None));
    let cache_savers = CacheSaverSlots::new();
    let telemetry = Arc::new(Mutex::new(LaunchSessionTelemetry::default()));
    let handle = std::thread::Builder::new()
        .name("nyxia-homebrew-cli".to_string())
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            ensure_guest_stack_guarantee();
            run_session_thread(
                None,
                None,
                device,
                validation,
                None,
                None,
                None,
                sink_bg,
                input_bg,
                logs_bg,
                state_bg,
                val_bg,
                cap,
                session_host,
                shader_cache_slot,
                cache_savers,
                telemetry,
            );
        })
        .context("spawn headless homebrew thread")?;

    let frame = frame_sink.wait_for_frame(1, Duration::from_secs(15));
    frame_sink.request_stop();
    let _ = handle.join();

    let st = state.lock().unwrap_or_else(|p| p.into_inner()).clone();
    let adapter = match st {
        RuntimeState::Running { adapter_name } => adapter_name,
        RuntimeState::Stopped => "Vulkan".to_string(),
        RuntimeState::Failed(err) => {
            let log_dump = logs.lock().unwrap_or_else(|p| p.into_inner()).join("\n");
            return Err(anyhow!("homebrew demo failed: {err}\n{log_dump}"));
        }
        RuntimeState::Diagnostics(diag) => {
            return Err(anyhow!(
                "homebrew demo reported unresolved imports: {:?}",
                diag.unresolved
            ));
        }
        RuntimeState::Starting => "Vulkan".to_string(),
    };

    let frame = frame.ok_or_else(|| {
        let log_dump = logs.lock().unwrap_or_else(|p| p.into_inner()).join("\n");
        anyhow!("homebrew demo timed out waiting for frame 0\n{log_dump}")
    })?;

    let total_val_errs = val_errs
        .load(Ordering::Acquire)
        .max(validation_errors().saturating_sub(baseline));
    ensure!(
        total_val_errs == 0,
        "Vulkan validation reported {total_val_errs} error(s)"
    );

    if let Some(out_path) = dump_png {
        if let Some(parent) = out_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        let img = image::RgbaImage::from_raw(frame.width, frame.height, frame.rgba8.clone())
            .ok_or_else(|| anyhow!("invalid RGBA8 frame buffer dimensions"))?;
        img.save(out_path)
            .with_context(|| format!("save PNG {}", out_path.display()))?;
    }

    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    println!(
        "nyxia homebrew PASS: device={adapter} | size={}x{} | frames={} | validation_errors={total_val_errs} | elapsed_ms={elapsed_ms:.2}",
        frame.width,
        frame.height,
        frame_sink.frame_count(),
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_session_thread(
    title_path: Option<PathBuf>,
    entry_override: Option<String>,
    device: Option<usize>,
    validation: bool,
    pipeline_cache_path: Option<PathBuf>,
    shader_cache_path: Option<PathBuf>,
    native_wiring: Option<NativePresentWiring>,
    frame_sink: Arc<FrameSink>,
    input_target: Arc<Mutex<Option<Arc<VirtualInput>>>>,
    logs: Arc<Mutex<Vec<String>>>,
    state: Arc<Mutex<RuntimeState>>,
    val_errs: Arc<AtomicUsize>,
    frame_cap: Arc<AtomicU8>,
    session_host_slot: Arc<Mutex<Option<Arc<SessionHostGpu>>>>,
    shader_cache_slot: Arc<Mutex<Option<Arc<nyxia_d3d12::ShaderCache>>>>,
    cache_savers: Arc<CacheSaverSlots>,
    telemetry: Arc<Mutex<LaunchSessionTelemetry>>,
) {
    let logs_for_cache = Arc::clone(&logs);
    let logs_for_shader_cache = Arc::clone(&logs);
    let telemetry_for_pipeline = Arc::clone(&telemetry);
    let shader_cache_setup = shader_cache_path.map(|sp| {
        let (loaded, outcome) = nyxia_d3d12::ShaderCache::load_from_path(&sp);
        let diag = format_shader_cache_load_diagnostic(outcome);
        if std::env::var_os("NYXIA_TRACE").is_none() {
            eprintln!("{diag}");
        }
        push_log(&logs_for_shader_cache, diag);
        let cache = Arc::new(loaded);
        let logs_for_saver = Arc::clone(&logs_for_shader_cache);
        let saver = ShaderCacheSaver::with_warn(sp, Arc::clone(&cache), outcome, move |msg| {
            push_log(&logs_for_saver, format!("Shader cache warning: {msg}"));
        });
        (cache, saver)
    });
    let (shader_cache, shader_cache_saver) = match shader_cache_setup {
        Some((cache, saver)) => (Some(cache), Some(saver)),
        None => (None, None),
    };
    let wiring_target = native_wiring.as_ref().map(|w| Arc::clone(&w.target));
    let wiring_fallback = native_wiring.as_ref().map(|w| Arc::clone(&w.fallback_slot));
    run_session_thread_with_init_and_shader_cache(
        title_path,
        entry_override,
        move || {
            let requested_target = wiring_target
                .as_ref()
                .and_then(|slot| *slot.lock().unwrap_or_else(|p| p.into_inner()));
            let vk_ctx = match requested_target {
                #[cfg(windows)]
                Some(target) => {
                    match GantryContext::new(
                        validation,
                        device,
                        Some(target.to_gantry_window_target()),
                    ) {
                        Ok(ctx) => ctx,
                        Err(err) => {
                            push_log(
                                &logs_for_cache,
                                format!(
                                    "Native Vulkan surface init failed ({err}); falling back to readback."
                                ),
                            );
                            if let Some(slot) = &wiring_target {
                                *slot.lock().unwrap_or_else(|p| p.into_inner()) = None;
                            }
                            if let Some(slot) = &wiring_fallback {
                                *slot.lock().unwrap_or_else(|p| p.into_inner()) =
                                    Some(NativePresentStatus::FallbackCreateFailed);
                            }
                            GantryContext::new(validation, device, None)
                                .map_err(|e| anyhow!("Vulkan 1.3 initialization failed: {e}"))?
                        }
                    }
                }
                #[cfg(not(windows))]
                Some(_) => {
                    if let Some(slot) = &wiring_target {
                        *slot.lock().unwrap_or_else(|p| p.into_inner()) = None;
                    }
                    if let Some(slot) = &wiring_fallback {
                        *slot.lock().unwrap_or_else(|p| p.into_inner()) =
                            Some(NativePresentStatus::FallbackNoWindowTarget);
                    }
                    GantryContext::new(validation, device, None)
                        .map_err(|e| anyhow!("Vulkan 1.3 initialization failed: {e}"))?
                }
                None => GantryContext::new(validation, device, None)
                    .map_err(|e| anyhow!("Vulkan 1.3 initialization failed: {e}"))?,
            };
            if let Some(cache_path) = pipeline_cache_path {
                let (initial_bytes, load_outcome, load_warn) =
                    load_pipeline_cache_bytes_with_outcome(&cache_path);
                if let Some(warn) = load_warn {
                    push_log(&logs_for_cache, format!("Pipeline cache warning: {warn}"));
                }
                let vk_host = Arc::new(
                    VkHost::with_pipeline_cache(vk_ctx, &initial_bytes)
                        .map_err(|e| anyhow!("Gantry VkHost creation failed: {e}"))?,
                );
                let cache_init_status = vk_host.pipeline_cache_init_status();
                let cache_summary =
                    PipelineCacheSummary::from_init_status(cache_init_status, load_outcome);
                let diag = format_pipeline_cache_init_diagnostic(&cache_summary);
                telemetry_for_pipeline
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .pipeline_cache_summary = Some(cache_summary);
                if std::env::var_os("NYXIA_TRACE").is_none() {
                    eprintln!("{diag}");
                }
                push_log(&logs_for_cache, diag);
                let logs_for_saver = Arc::clone(&logs_for_cache);
                let saver = PipelineCacheSaver::for_vk_host_with_warn(
                    cache_path,
                    Arc::clone(&vk_host),
                    move |msg| {
                        push_log(&logs_for_saver, format!("Pipeline cache warning: {msg}"));
                    },
                );
                Ok((vk_host as Arc<dyn HostGpu>, Some(saver)))
            } else {
                let vk_host = Arc::new(
                    VkHost::new(vk_ctx)
                        .map_err(|e| anyhow!("Gantry VkHost creation failed: {e}"))?,
                );
                let cache_init_status = vk_host.pipeline_cache_init_status();
                if cache_init_status.was_replaced_with_empty() {
                    let cache_summary = PipelineCacheSummary::from_init_status(
                        cache_init_status,
                        PipelineCacheLoadOutcome::Missing,
                    );
                    let diag = format_pipeline_cache_init_diagnostic(&cache_summary);
                    telemetry_for_pipeline
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .pipeline_cache_summary = Some(cache_summary);
                    if std::env::var_os("NYXIA_TRACE").is_none() {
                        eprintln!("{diag}");
                    }
                    push_log(&logs_for_cache, diag);
                }
                Ok((vk_host as Arc<dyn HostGpu>, None))
            }
        },
        shader_cache,
        shader_cache_saver,
        native_wiring,
        frame_sink,
        input_target,
        logs,
        state,
        val_errs,
        frame_cap,
        session_host_slot,
        shader_cache_slot,
        cache_savers,
        telemetry,
    );
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn run_session_with_host(
    title_path: Option<PathBuf>,
    raw_host: Arc<dyn HostGpu>,
    frame_sink: Arc<FrameSink>,
    input_target: Arc<Mutex<Option<Arc<VirtualInput>>>>,
    logs: Arc<Mutex<Vec<String>>>,
    state: Arc<Mutex<RuntimeState>>,
    val_errs: Arc<AtomicUsize>,
    frame_cap: Arc<AtomicU8>,
    session_host_slot: Arc<Mutex<Option<Arc<SessionHostGpu>>>>,
) {
    let shader_cache_slot = Arc::new(Mutex::new(None));
    let cache_savers = CacheSaverSlots::new();
    let telemetry = Arc::new(Mutex::new(LaunchSessionTelemetry::default()));
    run_session_thread_with_init_and_shader_cache(
        title_path,
        None,
        move || Ok((raw_host, None)),
        None,
        None,
        None,
        frame_sink,
        input_target,
        logs,
        state,
        val_errs,
        frame_cap,
        session_host_slot,
        shader_cache_slot,
        cache_savers,
        telemetry,
    );
}

#[allow(clippy::too_many_arguments)]
fn run_session_thread_with_init_and_shader_cache<F>(
    title_path: Option<PathBuf>,
    entry_override: Option<String>,
    init_host: F,
    shader_cache: Option<Arc<nyxia_d3d12::ShaderCache>>,
    shader_cache_saver: Option<ShaderCacheSaver>,
    native_wiring: Option<NativePresentWiring>,
    frame_sink: Arc<FrameSink>,
    input_target: Arc<Mutex<Option<Arc<VirtualInput>>>>,
    logs: Arc<Mutex<Vec<String>>>,
    state: Arc<Mutex<RuntimeState>>,
    val_errs: Arc<AtomicUsize>,
    frame_cap: Arc<AtomicU8>,
    session_host_slot: Arc<Mutex<Option<Arc<SessionHostGpu>>>>,
    shader_cache_slot: Arc<Mutex<Option<Arc<nyxia_d3d12::ShaderCache>>>>,
    cache_savers: Arc<CacheSaverSlots>,
    telemetry: Arc<Mutex<LaunchSessionTelemetry>>,
) where
    F: FnOnce() -> Result<(Arc<dyn HostGpu>, Option<PipelineCacheSaver>)>,
{
    let baseline = validation_errors();
    let res = run_session_inner(
        title_path,
        entry_override,
        init_host,
        shader_cache,
        shader_cache_saver,
        native_wiring,
        &frame_sink,
        &input_target,
        &logs,
        &state,
        &frame_cap,
        &session_host_slot,
        &shader_cache_slot,
        &cache_savers,
        &telemetry,
    );
    let errs = validation_errors().saturating_sub(baseline);
    val_errs.store(errs, Ordering::Release);
    if errs > 0 {
        push_log(&logs, format!("Vulkan validation errors detected: {errs}"));
    }

    match res {
        Ok(()) => {
            push_log(&logs, "Guest exited cleanly.");
        }
        Err(err) => {
            push_log(&logs, format!("Runtime error: {err:#}"));
            let mut st = state.lock().unwrap_or_else(|p| p.into_inner());
            if !matches!(*st, RuntimeState::Diagnostics(_)) {
                *st = RuntimeState::Failed(format!("{err:#}"));
            }
        }
    }
    frame_sink.request_stop();
}

#[allow(clippy::too_many_arguments)]
fn teardown_after_fault<G>(
    has_live_threads: bool,
    session_host_guard: &mut SessionHostShutdownGuard,
    tls_guard: nyxia_hle::GuestStaticTlsGuard,
    d3d_guard: G,
    kernel_guard: nyxia_hle::KernelGuard,
    #[cfg(all(windows, target_arch = "x86_64"))]
    guest_exception_dispatch: nyxia_hle::HostExceptionDispatchGuard,
    loaded: Arc<nyxia_hle::LoadedImage>,
    d3d_ctx: Arc<D3D12RuntimeContext>,
    kernel: Arc<KernelContext>,
) {
    if has_live_threads {
        session_host_guard.shutdown_now(false);
        drop(tls_guard);
        std::mem::forget(d3d_guard);
        drop(kernel_guard);
        #[cfg(all(windows, target_arch = "x86_64"))]
        std::mem::forget(guest_exception_dispatch);
        std::mem::forget(loaded);
        std::mem::forget(d3d_ctx);
        std::mem::forget(kernel);
    } else {
        // Never invoke `DllMain(DLL_PROCESS_DETACH)` or TLS detach callbacks
        // after an unhandled guest fault; unregister `.pdata` and unmap safely.
        kernel.unload_without_detach();
        drop(loaded);
        drop(tls_guard);
        #[cfg(all(windows, target_arch = "x86_64"))]
        drop(guest_exception_dispatch);
        drop(d3d_guard);
        drop(kernel_guard);
        drop(d3d_ctx);
        drop(kernel);
        session_host_guard.shutdown_now(true);
    }
}

#[allow(clippy::too_many_arguments)]
fn run_session_inner<F>(
    title_path: Option<PathBuf>,
    entry_override: Option<String>,
    init_host: F,
    shader_cache: Option<Arc<nyxia_d3d12::ShaderCache>>,
    shader_cache_saver: Option<ShaderCacheSaver>,
    native_wiring: Option<NativePresentWiring>,
    frame_sink: &Arc<FrameSink>,
    input_target: &Mutex<Option<Arc<VirtualInput>>>,
    logs: &Arc<Mutex<Vec<String>>>,
    state: &Arc<Mutex<RuntimeState>>,
    frame_cap: &Arc<AtomicU8>,
    session_host_slot: &Arc<Mutex<Option<Arc<SessionHostGpu>>>>,
    shader_cache_slot: &Arc<Mutex<Option<Arc<nyxia_d3d12::ShaderCache>>>>,
    cache_savers: &Arc<CacheSaverSlots>,
    telemetry: &Arc<Mutex<LaunchSessionTelemetry>>,
) -> Result<()>
where
    F: FnOnce() -> Result<(Arc<dyn HostGpu>, Option<PipelineCacheSaver>)>,
{
    let is_homebrew = title_path.is_none();
    let _temp_guard: Option<TempDir>;
    let vfs: Arc<LayeredVfs> = if let Some(path) = title_path {
        _temp_guard = None;
        push_log(logs, format!("Mounting title: {}", path.display()));
        let layer: Arc<dyn TitleVfs> = if path.is_dir() {
            Arc::new(
                LooseDirVfs::open(&path)
                    .with_context(|| format!("open loose directory {}", path.display()))?,
            )
        } else {
            Arc::new(
                SzvdReader::open(&path)
                    .with_context(|| format!("open .szvd archive {}", path.display()))?,
            )
        };
        Arc::new(LayeredVfs::new(vec![layer])?)
    } else {
        let tmp = TempDir::new("homebrew")?;
        let szvd_path = tmp.path().join("nyxia_homebrew.szvd");
        build_homebrew_szvd(&szvd_path)?;
        push_log(logs, "Mounted built-in clean-room D3D12 homebrew .szvd");
        let reader: Arc<dyn TitleVfs> = Arc::new(SzvdReader::open(&szvd_path)?);
        _temp_guard = Some(tmp);
        Arc::new(LayeredVfs::new(vec![reader])?)
    };

    let exe_vfs_path = resolve_guest_executable(&*vfs, entry_override.as_deref())?;
    telemetry
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .resolved_entry = Some(exe_vfs_path.clone());
    push_log(logs, format!("Resolved guest executable: {exe_vfs_path}"));

    let exe_bytes = read_vfs_all(&*vfs, &exe_vfs_path)
        .with_context(|| format!("read {exe_vfs_path} from VFS"))?;

    let registry = crate::boot_cli::build_full_hle_registry();

    // Check full PE32+ load plan before initializing Vulkan so unsupported retail titles get rich diagnostics.
    if let Some(diag) =
        inspect_unresolved_imports(&exe_vfs_path, &exe_bytes, &registry, &*vfs, logs)?
    {
        push_log(
            logs,
            format!(
                "PE32+ diagnostics: {} unresolved eager import(s) across {} DLL(s)",
                diag.unresolved.len(),
                diag.imported_dlls.len()
            ),
        );
        *state.lock().unwrap_or_else(|p| p.into_inner()) = RuntimeState::Diagnostics(diag);
        return Ok(());
    }

    nyxia_d3d12::set_com_vtable_slot_wrapper(nyxia_hle::tls_bridge::wrap_host_thunk);

    push_log(logs, "Initializing GPU host...");
    let (raw_host, pipeline_cache_saver) = init_host()?;
    telemetry
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .gpu_initialized = true;
    let session_host = Arc::new(SessionHostGpu::new(raw_host));
    // Populate shared cache savers BEFORE publishing `session_host_slot` so any `stop()` that
    // observes the host also observes both savers.
    if let Some(saver) = pipeline_cache_saver {
        cache_savers.set_pipeline(saver);
    }
    if let Some(saver) = shader_cache_saver {
        cache_savers.set_shader(saver);
    }
    *session_host_slot.lock().unwrap_or_else(|p| p.into_inner()) = Some(Arc::clone(&session_host));
    let native_attached = native_wiring.as_ref().map(|w| Arc::clone(&w.attached_flag));
    let mut session_host_guard = SessionHostShutdownGuard {
        host: Some(Arc::clone(&session_host)),
        slot: Arc::clone(session_host_slot),
        frame_sink: Some(Arc::clone(frame_sink)),
        native_attached,
        cache_savers: Arc::clone(cache_savers),
        telemetry: Some(Arc::clone(telemetry)),
        quiesce: true,
    };

    if let Some(wiring) = &native_wiring {
        let maybe_target = *wiring.target.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(target) = maybe_target {
            if !session_host.features().single_plane_swapchain {
                *wiring
                    .fallback_slot
                    .lock()
                    .unwrap_or_else(|p| p.into_inner()) =
                    Some(NativePresentStatus::FallbackUnsupported);
                push_log(
                    logs,
                    "Native swapchain unavailable (single_plane_swapchain=false); using readback.",
                );
            } else {
                let cap_mode = frame_cap_from_u8(frame_cap.load(Ordering::Acquire));
                wiring.presenter_dropped.store(false, Ordering::Release);
                let tracked_host: Arc<dyn HostGpu> = Arc::new(TrackedPresenterHost {
                    inner: Arc::clone(&session_host),
                    dropped: Arc::clone(&wiring.presenter_dropped),
                });
                match try_create_native_presenter(tracked_host, target, cap_mode) {
                    Ok((presenter, mode)) => {
                        *wiring
                            .presenter_slot
                            .lock()
                            .unwrap_or_else(|p| p.into_inner()) = Some(Arc::downgrade(&presenter));
                        *wiring
                            .fallback_slot
                            .lock()
                            .unwrap_or_else(|p| p.into_inner()) = None;
                        wiring.attached_flag.store(true, Ordering::Release);
                        frame_sink.set_native_presenter(Some(presenter));
                        push_log(
                            logs,
                            format!(
                                "Native GPU swapchain presenter ready ({}x{}, {})",
                                target.initial_width,
                                target.initial_height,
                                present_mode_label(mode)
                            ),
                        );
                    }
                    Err(err) => {
                        let status = if matches!(err, GpuError::Unsupported(_)) {
                            NativePresentStatus::FallbackUnsupported
                        } else {
                            NativePresentStatus::FallbackCreateFailed
                        };
                        *wiring
                            .fallback_slot
                            .lock()
                            .unwrap_or_else(|p| p.into_inner()) = Some(status);
                        push_log(
                            logs,
                            format!(
                                "Native swapchain creation failed ({}); using readback.",
                                err.message()
                            ),
                        );
                    }
                }
            }
        }
    }

    let adapter_name = session_host.adapter_info().name.clone();
    push_log(logs, format!("GPU adapter ready: {adapter_name}"));
    *state.lock().unwrap_or_else(|p| p.into_inner()) = RuntimeState::Running { adapter_name };

    let memory: Arc<dyn HostMemory> = Arc::from(default_memory());
    let clock: Arc<dyn HostClock> = Arc::from(default_clock());
    let kernel = KernelContext::new(
        Arc::clone(&vfs) as Arc<dyn TitleVfs>,
        memory,
        Arc::clone(&clock),
    );
    for &(module, symbol, addr) in d3d12_export_table() {
        kernel.modules().register_export(module, symbol, addr);
    }
    if is_homebrew {
        kernel.modules().register_export(
            "kernelbase.dll",
            "Sleep",
            guest_paced_sleep as *const () as usize,
        );
    }
    let entry_dir = crate::boot_cli::parent_dir(&exe_vfs_path);
    if !entry_dir.is_empty() {
        kernel
            .modules()
            .add_search_dir(entry_dir)
            .map_err(|e| anyhow!("add module search dir '{entry_dir}': {e}"))?;
    }
    PACED_CLOCK.with(|slot| {
        *slot.borrow_mut() = Some((Arc::clone(&clock), Arc::clone(frame_cap), clock.now_nanos()));
    });
    struct PacedReset;
    impl Drop for PacedReset {
        fn drop(&mut self) {
            PACED_CLOCK.with(|slot| *slot.borrow_mut() = None);
        }
    }
    let _paced_reset = PacedReset;
    *input_target.lock().unwrap_or_else(|p| p.into_inner()) = Some(Arc::clone(kernel.input()));

    let kernel_for_events = Arc::clone(&kernel);
    let event_signaler = Arc::new(move |handle_val: u64| {
        let _ = kernel_for_events.set_event(handle_val);
    });

    let mut d3d_ctx = build_d3d12_runtime_context(
        Arc::clone(&session_host) as Arc<dyn HostGpu>,
        Arc::clone(frame_sink),
        Some(event_signaler),
        &kernel,
    );
    let active_shader_cache =
        shader_cache.unwrap_or_else(|| Arc::new(nyxia_d3d12::ShaderCache::new()));
    *shader_cache_slot.lock().unwrap_or_else(|p| p.into_inner()) =
        Some(Arc::clone(&active_shader_cache));
    d3d_ctx = d3d_ctx.with_shader_cache(active_shader_cache);

    let _kernel_guard = KernelContext::enter(&kernel);
    let _d3d_guard = d3d_ctx.enter();

    #[cfg(all(windows, target_arch = "x86_64"))]
    let guest_exception_dispatch = nyxia_hle::HostExceptionDispatchGuard::install();
    #[cfg(all(windows, target_arch = "x86_64"))]
    kernel.set_worker_fault_recovery(true);

    let _tls_guard = kernel
        .modules()
        .enter_guest_static_tls()
        .with_context(|| format!("enter guest static TLS for '{exe_vfs_path}'"))?;

    let load_opts = LoadOptions {
        resolve_delay_imports: true,
        ..LoadOptions::default()
    };
    // SAFETY: Guest PE32+ image is validated and bound to active KernelContext, D3D12RuntimeContext,
    // static TLS guard, and (on Windows x86-64) HostExceptionDispatchGuard.
    let loaded = match unsafe { kernel.load_module(&exe_vfs_path, Some(load_opts)) } {
        Ok(img) => img,
        Err(e) => {
            // SAFETY: This thread owns module lifecycle; clean up any partially loaded modules.
            unsafe { kernel.unload_modules() };
            return Err(e).with_context(|| format!("load PE32+ executable {exe_vfs_path}"));
        }
    };

    if loaded.entry_point_rva() == 0 {
        // SAFETY: This thread owns module lifecycle; no guest entry point will run.
        unsafe { kernel.unload_modules() };
        return Err(anyhow!(
            "entry executable '{exe_vfs_path}' has no entry point (AddressOfEntryPoint == 0)"
        ));
    }

    push_log(logs, "Executing native Win64 guest entry point...");
    let entry_base = loaded.base() as u64;
    // SAFETY: Entry point is a valid Win64 function inside the loaded PE32+ image;
    // `call_entry_u64_catching_faults` installs the landing pad for `ExitProcess` and
    // unhandled guest-fault recovery, passing `entry_base` in RCX per Win64 convention.
    match unsafe { loaded.call_entry_u64_catching_faults(entry_base) } {
        Ok(GuestEntryOutcome::Exited(code)) => {
            let worker_fault_count = kernel.worker_fault_count();
            if worker_fault_count > 0 {
                if let Some(wf) = kernel.first_worker_fault() {
                    push_log(
                        logs,
                        crate::boot_cli::format_worker_fault_line(worker_fault_count, wf),
                    );
                }
                let thread_summary = kernel.handles().try_thread_summary();
                let has_live_threads =
                    crate::boot_cli::thread_summary_has_live_threads(&thread_summary);
                push_log(
                    logs,
                    format!(
                        "Thread summary: created={} running={} suspended={} exited={} table_contended={}",
                        thread_summary.created,
                        thread_summary.running,
                        thread_summary.suspended,
                        thread_summary.exited,
                        thread_summary.table_contended,
                    ),
                );
                teardown_after_fault(
                    has_live_threads,
                    &mut session_host_guard,
                    _tls_guard,
                    _d3d_guard,
                    _kernel_guard,
                    #[cfg(all(windows, target_arch = "x86_64"))]
                    guest_exception_dispatch,
                    loaded,
                    d3d_ctx,
                    kernel,
                );
            } else {
                // SAFETY: Guest entry returned cleanly on this thread with zero worker faults;
                // detach and unload all modules before `_tls_guard` drops.
                unsafe { kernel.unload_modules() };
            }
            telemetry
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .exit_code = Some(code as i32);
            push_log(logs, format!("Guest returned exit code {code}"));
            Ok(())
        }
        Ok(GuestEntryOutcome::Faulted {
            exception_code,
            rip,
        }) => {
            telemetry.lock().unwrap_or_else(|p| p.into_inner()).faulted = true;
            let fault_rva = lookup_module_base_for_pc(rip).map(|base| rip.saturating_sub(base));
            let thread_summary = kernel.handles().try_thread_summary();
            let has_live_threads =
                crate::boot_cli::thread_summary_has_live_threads(&thread_summary);
            let exc_name = crate::boot_cli::fault_exception_name(exception_code);
            let fault_msg = match fault_rva {
                Some(rva) => format!(
                    "Guest faulted (exception=0x{exception_code:08X} [{exc_name}], rva=0x{rva:X})"
                ),
                None => format!("Guest faulted (exception=0x{exception_code:08X} [{exc_name}])"),
            };
            push_log(logs, fault_msg.clone());
            let worker_fault_count = kernel.worker_fault_count();
            if worker_fault_count > 0
                && let Some(wf) = kernel.first_worker_fault()
            {
                push_log(
                    logs,
                    crate::boot_cli::format_worker_fault_line(worker_fault_count, wf),
                );
            }
            push_log(
                logs,
                format!(
                    "Thread summary: created={} running={} suspended={} exited={} table_contended={}",
                    thread_summary.created,
                    thread_summary.running,
                    thread_summary.suspended,
                    thread_summary.exited,
                    thread_summary.table_contended,
                ),
            );
            teardown_after_fault(
                has_live_threads,
                &mut session_host_guard,
                _tls_guard,
                _d3d_guard,
                _kernel_guard,
                #[cfg(all(windows, target_arch = "x86_64"))]
                guest_exception_dispatch,
                loaded,
                d3d_ctx,
                kernel,
            );
            Err(anyhow!("{fault_msg}"))
        }
        Err(e) => {
            // SAFETY: This thread owns module lifecycle; clean up after invocation failure.
            unsafe { kernel.unload_modules() };
            Err(e).with_context(|| format!("execute {exe_vfs_path}"))
        }
    }
}

fn read_vfs_all(vfs: &dyn TitleVfs, path: &str) -> Result<Vec<u8>> {
    let stat = vfs.stat(path)?;
    let handle = vfs.open(path)?;
    let mut buf = vec![0u8; usize::try_from(stat.size).unwrap_or(0)];
    let mut offset = 0usize;
    while offset < buf.len() {
        let n = vfs.read_at(&handle, offset as u64, &mut buf[offset..])?;
        if n == 0 {
            break;
        }
        offset += n;
    }
    buf.truncate(offset);
    Ok(buf)
}

fn resolve_guest_executable(vfs: &dyn TitleVfs, entry_override: Option<&str>) -> Result<String> {
    let all_files = crate::boot_cli::collect_vfs_files_sorted(vfs)?;
    crate::boot_cli::resolve_entry_executable(vfs, &all_files, entry_override)
}

fn inspect_unresolved_imports(
    exe_path: &str,
    exe_bytes: &[u8],
    registry: &ExportRegistry,
    vfs: &dyn TitleVfs,
    logs: &Mutex<Vec<String>>,
) -> Result<Option<PeImportDiagnostics>> {
    let search_dirs = crate::boot_cli::collect_search_dirs(exe_path);
    let plan = nyxia_hle::dry_run_load_plan_from_vfs(vfs, exe_path, registry, &search_dirs)?;
    let pe = PeImage::parse(exe_bytes)?;
    let sections = pe
        .sections
        .iter()
        .map(|s| (s.name.clone(), s.virtual_address, s.virtual_size))
        .collect();
    let imported_dlls = pe
        .imports
        .iter()
        .map(|module| {
            let syms = module
                .entries
                .iter()
                .map(|entry| match &entry.symbol {
                    ImportSymbol::Name { name, .. } => name.clone(),
                    ImportSymbol::Ordinal(ord) => format!("#{ord}"),
                })
                .collect();
            (module.name.clone(), syms)
        })
        .collect();

    if plan.delay_missing_count > 0 {
        push_log(
            logs,
            format!(
                "Note: {} missing delay-load import(s) (non-fatal)",
                plan.delay_missing_count
            ),
        );
    }

    if plan.is_ready() {
        Ok(None)
    } else {
        let unresolved = plan
            .missing_eager_imports
            .into_iter()
            .map(|(importer, dll, symbol)| {
                let label = if importer == plan.entry_module_name {
                    dll
                } else {
                    format!("{dll} (via {importer})")
                };
                (label, symbol)
            })
            .collect();
        Ok(Some(PeImportDiagnostics {
            executable_path: exe_path.to_string(),
            entry_point_rva: pe.optional.address_of_entry_point,
            image_base: pe.optional.image_base,
            sections,
            imported_dlls,
            unresolved,
        }))
    }
}

// ============================================================================
// Built-in Clean-Room D3D12 + GFX10.3 Homebrew .szvd Builder
// ============================================================================

/// Encode GFX10.3 VOP1 instruction.
const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

/// Encode GFX10.3 VOP2 instruction.
const fn vop2(op: u32, vdst: u32, vsrc1: u32, src0: u32) -> u32 {
    (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

/// Encode GFX10.3 VOPC instruction (writes `VCC`).
const fn vopc(op: u32, vsrc1: u32, src0: u32) -> u32 {
    0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0
}

/// Encode GFX10.3 MUBUF instruction with `offen`.
const fn mubuf(opcode: u32, vdata: u32, vaddr: u32, srsrc_base: u32, offen: bool) -> [u32; 2] {
    let w0 = 0xE000_0000 | (opcode << 18) | if offen { 1 << 12 } else { 0 };
    let w1 = (NULL_SOFFSET << 24) | ((srsrc_base / 4) << 16) | (vdata << 8) | vaddr;
    [w0, w1]
}

#[inline]
const fn vgpr(n: u32) -> u32 {
    256 + n
}

#[inline]
const fn inline_u32(val: u32) -> u32 {
    128 + val
}

const LITERAL: u32 = 255;

/// Clean-room hand-assembled GFX10.3 compute shader rendering a crisp 256x256
/// Nyxia geometric emblem + grid + gradient into UAV buffer `s[4:7]`.
///
/// Inputs:
/// - `v0`: `ThreadIdInGroup(0)` (`0..7`)
/// - `v1`: `ThreadIdInGroup(1)` (`0..7`)
/// - `s0`: `offset_x` (`0` when neutral)
/// - `s1`: `offset_y` (`0` when neutral)
/// - `s2`: `WorkgroupId(0)` (`0..31`)
/// - `s3`: `WorkgroupId(1)` (`0..31`)
/// - `s[4:7]`: UAV buffer (`256 * 256 * 4` bytes)
pub fn build_homebrew_compute_nyxs() -> Vec<u8> {
    let mut w: Vec<u32> = Vec::new();

    // v2 = x = (s2 << 3) | v0
    w.push(vop1(0x01, 2, 2)); // v_mov_b32 v2, s2
    w.push(vop2(0x1A, 2, 2, inline_u32(3))); // v_lshlrev_b32 v2, 3, v2
    w.push(vop2(0x1C, 2, 2, vgpr(0))); // v_or_b32 v2, v0, v2

    // v3 = y = (s3 << 3) | v1
    w.push(vop1(0x01, 3, 3)); // v_mov_b32 v3, s3
    w.push(vop2(0x1A, 3, 3, inline_u32(3))); // v_lshlrev_b32 v3, 3, v3
    w.push(vop2(0x1C, 3, 3, vgpr(1))); // v_or_b32 v3, v1, v3

    // v4 = byte_offset = ((y << 8) | x) << 2
    w.push(vop2(0x1A, 4, 3, inline_u32(8))); // v_lshlrev_b32 v4, 8, v3
    w.push(vop2(0x1C, 4, 4, vgpr(2))); // v_or_b32 v4, v2, v4
    w.push(vop2(0x1A, 4, 4, inline_u32(2))); // v_lshlrev_b32 v4, 2, v4

    // v5 = cx = 128 + s0; v6 = cy = 128 + s1
    w.push(vop1(0x01, 5, LITERAL));
    w.push(128);
    w.push(vop2(0x25, 5, 5, 0)); // v_add_nc_u32 v5, s0, v5

    w.push(vop1(0x01, 6, LITERAL));
    w.push(128);
    w.push(vop2(0x25, 6, 6, 1)); // v_add_nc_u32 v6, s1, v6

    // v7 = dist = |x - cx| + |y - cy|
    w.push(vop2(0x26, 7, 5, vgpr(2))); // v7 = x - cx
    w.push(vop2(0x26, 8, 2, vgpr(5))); // v8 = cx - x
    w.push(vopc(0xC9, 5, vgpr(2))); // vcc = (x < cx)
    w.push(vop2(0x01, 7, 8, vgpr(7))); // v7 = |x - cx|

    w.push(vop2(0x26, 8, 6, vgpr(3))); // v8 = y - cy
    w.push(vop2(0x26, 9, 3, vgpr(6))); // v9 = cy - y
    w.push(vopc(0xC9, 6, vgpr(3))); // vcc = (y < cy)
    w.push(vop2(0x01, 8, 9, vgpr(8))); // v8 = |y - cy|
    w.push(vop2(0x25, 7, 8, vgpr(7))); // v7 = |x - cx| + |y - cy|

    // Background gradient:
    // r = 12 + (x >> 4), g = 16 + (y >> 4), b = 28 + ((x + y) >> 4), a = 255
    w.push(vop2(0x18, 11, 2, inline_u32(4))); // v_lshrrev_b32 v11, 4, v2 (x>>4)
    w.push(vop2(0x25, 11, 11, inline_u32(12))); // v_add_nc_u32 v11, 12, v11 (R)

    w.push(vop2(0x18, 12, 3, inline_u32(4))); // v_lshrrev_b32 v12, 4, v3 (y>>4)
    w.push(vop2(0x25, 12, 12, inline_u32(16))); // v_add_nc_u32 v12, 16, v12 (G)

    w.push(vop2(0x25, 13, 3, vgpr(2))); // v_add_nc_u32 v13, v2, v3 (x+y)
    w.push(vop2(0x18, 13, 13, inline_u32(4))); // v_lshrrev_b32 v13, 4, v13
    w.push(vop2(0x25, 13, 13, inline_u32(28))); // v_add_nc_u32 v13, 28, v13 (B)

    // Pack v10 = 0xFF000000 | (B << 16) | (G << 8) | R
    w.push(vop1(0x01, 10, LITERAL));
    w.push(0xFF00_0000);
    w.push(vop2(0x1A, 13, 13, inline_u32(16))); // B << 16
    w.push(vop2(0x1A, 12, 12, inline_u32(8))); // G << 8
    w.push(vop2(0x1C, 10, 10, vgpr(13)));
    w.push(vop2(0x1C, 10, 10, vgpr(12)));
    w.push(vop2(0x1C, 10, 10, vgpr(11)));

    // 32px grid lines: (x & 31) == 0 || (y & 31) == 0 -> #1A2C36 (0xFF362C1A)
    w.push(vop1(0x01, 14, LITERAL));
    w.push(0xFF36_2C1A);
    w.push(vop2(0x1B, 11, 2, inline_u32(31))); // v_and_b32 v11, 31, v2
    w.push(vopc(0xCA, 11, inline_u32(0))); // v_cmp_eq_u32 vcc, 0, v11
    w.push(vop2(0x01, 10, 14, vgpr(10))); // v_cndmask_b32 v10, v10, v14, vcc

    w.push(vop2(0x1B, 11, 3, inline_u32(31))); // v_and_b32 v11, 31, v3
    w.push(vopc(0xCA, 11, inline_u32(0))); // v_cmp_eq_u32 vcc, 0, v11
    w.push(vop2(0x01, 10, 14, vgpr(10))); // v_cndmask_b32 v10, v10, v14, vcc

    // Outer cyan diamond ring: dist < 80 -> #18D8C0 (0xFFC0D818)
    w.push(vop1(0x01, 14, LITERAL));
    w.push(0xFFC0_D818);
    w.push(vopc(0xC9, 7, LITERAL)); // v_cmp_lt_u32 vcc, 80, v7 -> wait: src0 < vsrc1!
    // NOTE: VOPC encodes (src0 OP vsrc1), so v_cmp_lt_u32(src0, vsrc1) checks src0 < vsrc1!
    // To check v7 < 80, use v_cmp_gt_u32(80, v7) -> 80 > v7!
    w.pop();
    w.push(vopc(0xCC, 7, LITERAL)); // v_cmp_gt_u32 vcc, 80, v7
    w.push(80);
    w.push(vop2(0x01, 10, 14, vgpr(10)));

    // Cutout between ring and inner diamond: dist < 68 -> restore dark #0E161E (0xFF1E160E)
    w.push(vop1(0x01, 14, LITERAL));
    w.push(0xFF1E_160E);
    w.push(vopc(0xCC, 7, LITERAL)); // 68 > v7
    w.push(68);
    w.push(vop2(0x01, 10, 14, vgpr(10)));

    // Inner emerald diamond: dist < 56 -> #10B981 (0xFF81B910)
    w.push(vop1(0x01, 14, LITERAL));
    w.push(0xFF81_B910);
    w.push(vopc(0xCC, 7, LITERAL)); // 56 > v7
    w.push(56);
    w.push(vop2(0x01, 10, 14, vgpr(10)));

    // Center amber diamond: dist < 22 -> #F5A623 (0xFF23A6F5)
    w.push(vop1(0x01, 14, LITERAL));
    w.push(0xFF23_A6F5);
    w.push(vopc(0xCC, 7, inline_u32(22))); // 22 > v7
    w.push(vop2(0x01, 10, 14, vgpr(10)));

    // Crisp 2px outer border: x < 2 || x >= 254 || y < 2 || y >= 254 -> #10B981
    w.push(vop1(0x01, 14, LITERAL));
    w.push(0xFF81_B910);
    w.push(vopc(0xCC, 2, inline_u32(2))); // 2 > x
    w.push(vop2(0x01, 10, 14, vgpr(10)));
    w.push(vopc(0xCC, 3, inline_u32(2))); // 2 > y
    w.push(vop2(0x01, 10, 14, vgpr(10)));
    w.push(vopc(0xC9, 2, LITERAL)); // 253 < x (x >= 254)
    w.push(253);
    w.push(vop2(0x01, 10, 14, vgpr(10)));
    w.push(vopc(0xC9, 3, LITERAL)); // 253 < y (y >= 254)
    w.push(253);
    w.push(vop2(0x01, 10, 14, vgpr(10)));

    // Store RGBA8 pixel to UAV buffer s[4:7] at byte offset v4
    w.extend(mubuf(0x1C, 10, 4, 4, true)); // buffer_store_dword v10, v4, s[4:7] offen
    w.push(0xBF81_0000); // s_endpgm

    let code: Vec<u8> = w.into_iter().flat_map(u32::to_le_bytes).collect();
    NyxsShaderPackage {
        stage: ShaderStage::Compute,
        workgroup: [8, 8, 1],
        code,
        inputs: vec![
            NyxsInput {
                is_sgpr: false,
                reg: 0,
                kind: NyxsInputKind::ThreadIdInGroup(0),
            },
            NyxsInput {
                is_sgpr: false,
                reg: 1,
                kind: NyxsInputKind::ThreadIdInGroup(1),
            },
            NyxsInput {
                is_sgpr: true,
                reg: 2,
                kind: NyxsInputKind::GroupId(0),
            },
            NyxsInput {
                is_sgpr: true,
                reg: 3,
                kind: NyxsInputKind::GroupId(1),
            },
        ],
        exports: Vec::new(),
        root_shapes: vec![NyxsRootShape::Constants(2), NyxsRootShape::Descriptor],
        sgpr_bindings: vec![
            (0, NyxsSgprBinding::Constant { field: 0, dword: 0 }),
            (1, NyxsSgprBinding::Constant { field: 0, dword: 1 }),
            (4, NyxsSgprBinding::Descriptor { field: 1, dword: 0 }),
            (5, NyxsSgprBinding::Descriptor { field: 1, dword: 1 }),
            (6, NyxsSgprBinding::Descriptor { field: 1, dword: 2 }),
            (7, NyxsSgprBinding::Descriptor { field: 1, dword: 3 }),
        ],
        initialized_sgprs: None,
        lds_dwords: 0,
        wave64: false,
        has_static_samplers: false,
    }
    .encode()
}

struct CodeEmitter {
    base_rva: u32,
    bytes: Vec<u8>,
    rip32_fixups: Vec<(usize, u32)>,
    rel32_patches: Vec<(usize, usize)>,
}

impl CodeEmitter {
    fn new(base_rva: u32) -> Self {
        Self {
            base_rva,
            bytes: Vec::new(),
            rip32_fixups: Vec::new(),
            rel32_patches: Vec::new(),
        }
    }

    fn pos(&self) -> usize {
        self.bytes.len()
    }

    fn emit(&mut self, slice: &[u8]) {
        self.bytes.extend_from_slice(slice);
    }

    fn emit_rip_disp32(&mut self, target_rva: u32) {
        let patch_pos = self.bytes.len();
        self.bytes.extend_from_slice(&0i32.to_le_bytes());
        self.rip32_fixups.push((patch_pos, target_rva));
    }

    fn emit_rel32_placeholder(&mut self) -> usize {
        let patch_pos = self.bytes.len();
        self.bytes.extend_from_slice(&0i32.to_le_bytes());
        patch_pos
    }

    fn patch_rel32_to(&mut self, patch_pos: usize, target_pos: usize) {
        self.rel32_patches.push((patch_pos, target_pos));
    }

    fn finish(mut self) -> Vec<u8> {
        for (patch_pos, target_rva) in self.rip32_fixups {
            let next_ip_rva = self.base_rva + (patch_pos as u32) + 4;
            let disp = (target_rva as i64) - (next_ip_rva as i64);
            let disp32 = i32::try_from(disp).expect("RIP disp32 overflow");
            self.bytes[patch_pos..patch_pos + 4].copy_from_slice(&disp32.to_le_bytes());
        }
        for (patch_pos, target_pos) in self.rel32_patches {
            let next_ip = (patch_pos as i64) + 4;
            let disp = (target_pos as i64) - next_ip;
            let disp32 = i32::try_from(disp).expect("rel32 jump overflow");
            self.bytes[patch_pos..patch_pos + 4].copy_from_slice(&disp32.to_le_bytes());
        }
        self.bytes
    }
}

fn pod_bytes<T>(val: &T) -> &[u8] {
    // SAFETY: Caller passes a `#[repr(C)]` POD struct with no uninitialized padding read issues.
    unsafe { std::slice::from_raw_parts((val as *const T).cast::<u8>(), size_of::<T>()) }
}

/// Assemble the clean-room Win64 PE32+ executable for the built-in D3D12 homebrew demo.
pub fn build_homebrew_guest_pe() -> Vec<u8> {
    const IMAGE_BASE: u64 = 0x0000_0001_4000_0000;
    const TEXT_RVA: u32 = 0x1000;
    const RDATA_RVA: u32 = 0x3000;
    const IMAGE_SIZE: u32 = 0x5000;

    let nyrs = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 2,
            },
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
        ],
        static_samplers: Vec::new(),
    }
    .encode();
    let nyxs = build_homebrew_compute_nyxs();

    // Build `.rdata`:
    // 0x00..0x64: 4 IMAGE_IMPORT_DESCRIPTORs (d3d12, dxgi, kernelbase, xinput1_4) + null terminator
    // 0x64..: INT & IAT tables + Hint/Names + GUIDs + D3D12/DXGI descs + NYRS + NYXS
    let mut rdata = vec![0u8; 0x2000];
    let mut cursor = 0x100usize;

    let push_align = |cur: &mut usize, align: usize| {
        *cur = (*cur + align - 1) & !(align - 1);
    };
    let push_bytes = |buf: &mut Vec<u8>, cur: &mut usize, data: &[u8]| -> u32 {
        let start = *cur;
        buf[start..start + data.len()].copy_from_slice(data);
        *cur += data.len();
        RDATA_RVA + (start as u32)
    };

    struct DllSpec<'a> {
        name: &'a [u8],
        funcs: &'a [&'a str],
    }
    let specs = [
        DllSpec {
            name: b"d3d12.dll\0",
            funcs: &["D3D12CreateDevice"],
        },
        DllSpec {
            name: b"dxgi.dll\0",
            funcs: &["CreateDXGIFactory2"],
        },
        DllSpec {
            name: b"kernelbase.dll\0",
            funcs: &["CreateEventA", "WaitForSingleObject", "Sleep"],
        },
        DllSpec {
            name: b"xinput1_4.dll\0",
            funcs: &["XInputGetState"],
        },
    ];

    let mut iat_map: Vec<u32> = Vec::new();
    for (dll_idx, spec) in specs.iter().enumerate() {
        let dll_name_rva = push_bytes(&mut rdata, &mut cursor, spec.name);
        push_align(&mut cursor, 8);
        let int_off = cursor;
        cursor += (spec.funcs.len() + 1) * 8;
        let iat_off = cursor;
        cursor += (spec.funcs.len() + 1) * 8;

        for (fn_idx, fn_name) in spec.funcs.iter().enumerate() {
            push_align(&mut cursor, 2);
            let hn_rva = RDATA_RVA + (cursor as u32);
            rdata[cursor..cursor + 2].copy_from_slice(&0u16.to_le_bytes());
            cursor += 2;
            rdata[cursor..cursor + fn_name.len()].copy_from_slice(fn_name.as_bytes());
            cursor += fn_name.len();
            rdata[cursor] = 0;
            cursor += 1;

            let int_slot = int_off + fn_idx * 8;
            let iat_slot = iat_off + fn_idx * 8;
            rdata[int_slot..int_slot + 8].copy_from_slice(&u64::from(hn_rva).to_le_bytes());
            rdata[iat_slot..iat_slot + 8].copy_from_slice(&u64::from(hn_rva).to_le_bytes());
            iat_map.push(RDATA_RVA + (iat_slot as u32));
        }

        let desc_off = dll_idx * 20;
        rdata[desc_off..desc_off + 4].copy_from_slice(&(RDATA_RVA + int_off as u32).to_le_bytes());
        rdata[desc_off + 12..desc_off + 16].copy_from_slice(&dll_name_rva.to_le_bytes());
        rdata[desc_off + 16..desc_off + 20]
            .copy_from_slice(&(RDATA_RVA + iat_off as u32).to_le_bytes());
    }

    let iat_d3d12_create_device = iat_map[0];
    let iat_create_dxgi_factory2 = iat_map[1];
    let iat_create_event_a = iat_map[2];
    let iat_wait_for_single_object = iat_map[3];
    let iat_sleep = iat_map[4];
    let iat_xinput_get_state = iat_map[5];

    // Static POD data in `.rdata`
    push_align(&mut cursor, 16);
    let iid_device_rva = push_bytes(&mut rdata, &mut cursor, pod_bytes(&IID_ID3D12DEVICE));
    let iid_factory4_rva = push_bytes(&mut rdata, &mut cursor, pod_bytes(&IID_IDXGI_FACTORY4));
    let iid_queue_rva = push_bytes(&mut rdata, &mut cursor, pod_bytes(&IID_ID3D12COMMAND_QUEUE));
    let iid_alloc_rva = push_bytes(
        &mut rdata,
        &mut cursor,
        pod_bytes(&IID_ID3D12COMMAND_ALLOCATOR),
    );
    let iid_cmdlist_rva = push_bytes(
        &mut rdata,
        &mut cursor,
        pod_bytes(&IID_ID3D12GRAPHICS_COMMAND_LIST),
    );
    let iid_fence_rva = push_bytes(&mut rdata, &mut cursor, pod_bytes(&IID_ID3D12FENCE));
    let iid_sc3_rva = push_bytes(&mut rdata, &mut cursor, pod_bytes(&IID_IDXGI_SWAP_CHAIN3));
    let iid_res_rva = push_bytes(&mut rdata, &mut cursor, pod_bytes(&IID_ID3D12RESOURCE));
    let iid_rs_rva = push_bytes(
        &mut rdata,
        &mut cursor,
        pod_bytes(&IID_ID3D12ROOT_SIGNATURE),
    );
    let iid_pso_rva = push_bytes(
        &mut rdata,
        &mut cursor,
        pod_bytes(&IID_ID3D12PIPELINE_STATE),
    );

    push_align(&mut cursor, 8);
    let qdesc = D3D12_COMMAND_QUEUE_DESC {
        ty: D3D12_COMMAND_LIST_TYPE_DIRECT,
        ..Default::default()
    };
    let qdesc_rva = push_bytes(&mut rdata, &mut cursor, pod_bytes(&qdesc));

    push_align(&mut cursor, 8);
    let sc_desc = DXGI_SWAP_CHAIN_DESC1 {
        width: DEMO_WIDTH,
        height: DEMO_HEIGHT,
        format: DXGI_FORMAT_R8G8B8A8_UNORM,
        stereo: 0,
        sample_desc: DXGI_SAMPLE_DESC::default(),
        buffer_usage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
        buffer_count: 2,
        scaling: DXGI_SCALING_STRETCH,
        swap_effect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
        alpha_mode: DXGI_ALPHA_MODE_UNSPECIFIED,
        flags: 0,
    };
    let sc_desc_rva = push_bytes(&mut rdata, &mut cursor, pod_bytes(&sc_desc));

    push_align(&mut cursor, 8);
    let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
    let default_hp_rva = push_bytes(&mut rdata, &mut cursor, pod_bytes(&default_hp));

    push_align(&mut cursor, 8);
    let uav_desc =
        D3D12_RESOURCE_DESC::buffer(DEMO_UAV_BYTES, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    let uav_desc_rva = push_bytes(&mut rdata, &mut cursor, pod_bytes(&uav_desc));

    let nyrs_rva = push_bytes(&mut rdata, &mut cursor, &nyrs);
    let nyrs_len = nyrs.len() as u32;
    push_align(&mut cursor, 8);
    let nyxs_rva = push_bytes(&mut rdata, &mut cursor, &nyxs);
    let nyxs_len = nyxs.len() as u32;
    // Minimal 0-entry base relocation block so PeLoader allows relocation when ImageBase is occupied.
    push_align(&mut cursor, 4);
    let mut reloc_block = [0u8; 8];
    reloc_block[0..4].copy_from_slice(&TEXT_RVA.to_le_bytes());
    reloc_block[4..8].copy_from_slice(&8u32.to_le_bytes());
    let reloc_rva = push_bytes(&mut rdata, &mut cursor, &reloc_block);
    assert!(cursor <= 0x2000, ".rdata exceeded 0x2000 bytes");
    rdata.truncate(0x2000);

    // Build `.text` (Win64 ABI native x86-64)
    let mut c = CodeEmitter::new(TEXT_RVA);
    // Save 8 callee-saved regs (64B) + sub rsp, 0x1E8 => RSP % 16 == 0.
    // Stack slots:
    // [rsp + 0x20]..[rsp + 0x38]: Win64 stack args 5..8
    // [rsp + 0x40]: tmp_ptr (8B)
    // [rsp + 0x48]: cmd_alloc (8B)
    // [rsp + 0x50]: root_sig (8B)
    // [rsp + 0x58]: pso (8B)
    // [rsp + 0x60]: bb_ptr (8B)
    // [rsp + 0x68]: fence_val (8B)
    // [rsp + 0x70]: uav_gpu_va (8B)
    // [rsp + 0x78]: consts[2] (8B)
    // [rsp + 0x80]: xinput_state (16B)
    // [rsp + 0x90]: pso_desc (48B)
    // [rsp + 0xC0]: barrier (24B)
    // [rsp + 0xE0]: dst_copy_loc (48B)
    // [rsp + 0x110]: src_copy_loc (48B)
    c.emit(&[
        0x53, 0x55, 0x56, 0x57, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57,
    ]);
    c.emit(&[0x48, 0x81, 0xEC, 0xE8, 0x01, 0x00, 0x00]); // sub rsp, 0x1E8

    // Helper closures for x86-64 emission:
    let emit_lea_rip = |c: &mut CodeEmitter, reg: u8, rva: u32| {
        // lea r64, [rip + disp32] (reg in 0..7 -> REX.W = 0x48, reg in 8..15 -> 0x4C)
        let rex = if reg >= 8 { 0x4C } else { 0x48 };
        let modrm = 0x05 | ((reg & 7) << 3);
        c.emit(&[rex, 0x8D, modrm]);
        c.emit_rip_disp32(rva);
    };
    let emit_call_iat = |c: &mut CodeEmitter, iat_rva: u32| {
        c.emit(&[0xFF, 0x15]);
        c.emit_rip_disp32(iat_rva);
    };
    let emit_lea_rsp = |c: &mut CodeEmitter, reg: u8, off: u32| {
        let rex = if reg >= 8 { 0x4C } else { 0x48 };
        let modrm = 0x84 | ((reg & 7) << 3);
        c.emit(&[rex, 0x8D, modrm, 0x24]);
        c.emit(&off.to_le_bytes());
    };
    let emit_mov_rsp_load = |c: &mut CodeEmitter, reg: u8, off: u32| {
        let rex = if reg >= 8 { 0x4C } else { 0x48 };
        let modrm = 0x84 | ((reg & 7) << 3);
        c.emit(&[rex, 0x8B, modrm, 0x24]);
        c.emit(&off.to_le_bytes());
    };
    let emit_mov_rsp_store = |c: &mut CodeEmitter, off: u32, reg: u8| {
        let rex = if reg >= 8 { 0x4C } else { 0x48 };
        let modrm = 0x84 | ((reg & 7) << 3);
        c.emit(&[rex, 0x89, modrm, 0x24]);
        c.emit(&off.to_le_bytes());
    };
    // Call COM method on `obj_reg` (one of r12..r15, rbx, rbp, rsi) at vtable byte offset `vt_off`:
    // mov rax, [obj_reg]; call [rax + vt_off]
    let emit_com_call = |c: &mut CodeEmitter, obj_reg: u8, vt_off: usize| {
        let rex = if obj_reg >= 8 { 0x49 } else { 0x48 };
        let rm = obj_reg & 7;
        match rm {
            4 => c.emit(&[rex, 0x8B, 0x04, 0x24]), // [rsp] / [r12] needs SIB
            5 => c.emit(&[rex, 0x8B, 0x45, 0x00]), // [rbp+0] / [r13+0] needs disp8=0
            _ => c.emit(&[rex, 0x8B, rm]),
        }
        c.emit(&[0xFF, 0x90]); // call [rax + disp32]
        c.emit(&(vt_off as u32).to_le_bytes());
    };

    // 1. D3D12CreateDevice(NULL, 0xB000, &IID_ID3D12Device, &tmp_ptr) -> r12
    c.emit(&[0x31, 0xC9]); // xor ecx, ecx
    c.emit(&[0xBA, 0x00, 0xB0, 0x00, 0x00]); // mov edx, 0xB000
    emit_lea_rip(&mut c, 8, iid_device_rva); // r8 = &IID_ID3D12Device
    emit_lea_rsp(&mut c, 9, 0x40); // r9 = &tmp_ptr
    emit_call_iat(&mut c, iat_d3d12_create_device);
    emit_mov_rsp_load(&mut c, 12, 0x40); // r12 = device

    // 2. CreateDXGIFactory2(0, &IID_IDXGIFactory4, &tmp_ptr) -> rbp (factory)
    c.emit(&[0x31, 0xC9]); // xor ecx, ecx
    emit_lea_rip(&mut c, 2, iid_factory4_rva); // rdx
    emit_lea_rsp(&mut c, 8, 0x40); // r8 = &tmp_ptr
    emit_call_iat(&mut c, iat_create_dxgi_factory2);
    emit_mov_rsp_load(&mut c, 5, 0x40); // rbp = factory

    // 3. device->CreateCommandQueue(&qdesc, &IID_ID3D12CommandQueue, &tmp_ptr) -> r13
    c.emit(&[0x4C, 0x89, 0xE1]); // mov rcx, r12
    emit_lea_rip(&mut c, 2, qdesc_rva); // rdx
    emit_lea_rip(&mut c, 8, iid_queue_rva); // r8
    emit_lea_rsp(&mut c, 9, 0x40); // r9
    emit_com_call(
        &mut c,
        12,
        offset_of!(ID3D12DeviceVtbl, create_command_queue),
    );
    emit_mov_rsp_load(&mut c, 13, 0x40); // r13 = queue

    // 4. factory->CreateSwapChainForHwnd(queue, NULL, &sc_desc, NULL, NULL, &tmp_ptr) -> r14
    c.emit(&[0x48, 0x89, 0xE9]); // mov rcx, rbp
    c.emit(&[0x4C, 0x89, 0xEA]); // mov rdx, r13 (queue)
    c.emit(&[0x45, 0x31, 0xC0]); // xor r8d, r8d (hwnd = NULL)
    emit_lea_rip(&mut c, 9, sc_desc_rva); // r9 = &sc_desc
    c.emit(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0, 0, 0, 0]); // [rsp+0x20] = NULL
    c.emit(&[0x48, 0xC7, 0x44, 0x24, 0x28, 0, 0, 0, 0]); // [rsp+0x28] = NULL
    emit_lea_rsp(&mut c, 0, 0x40); // rax = &tmp_ptr
    c.emit(&[0x48, 0x89, 0x44, 0x24, 0x30]); // [rsp+0x30] = &tmp_ptr
    emit_com_call(
        &mut c,
        5,
        offset_of!(IDXGIFactory4Vtbl, create_swap_chain_for_hwnd),
    );
    // QueryInterface(&IID_IDXGISwapChain3, &tmp_ptr) -> r14
    emit_mov_rsp_load(&mut c, 1, 0x40); // rcx = sc
    emit_lea_rip(&mut c, 2, iid_sc3_rva); // rdx
    emit_lea_rsp(&mut c, 8, 0x40); // r8
    emit_com_call(&mut c, 1, offset_of!(IUnknownVtbl, query_interface));
    emit_mov_rsp_load(&mut c, 14, 0x40); // r14 = IDXGISwapChain3

    // 5. device->CreateCommandAllocator(DIRECT, &IID, &cmd_alloc)
    c.emit(&[0x4C, 0x89, 0xE1]); // mov rcx, r12
    c.emit(&[0x31, 0xD2]); // xor edx, edx (DIRECT = 0)
    emit_lea_rip(&mut c, 8, iid_alloc_rva);
    emit_lea_rsp(&mut c, 9, 0x48);
    emit_com_call(
        &mut c,
        12,
        offset_of!(ID3D12DeviceVtbl, create_command_allocator),
    );

    // 6. device->CreateRootSignature(0, nyrs, nyrs_len, &IID, &root_sig)
    c.emit(&[0x4C, 0x89, 0xE1]); // mov rcx, r12
    c.emit(&[0x31, 0xD2]); // xor edx, edx
    emit_lea_rip(&mut c, 8, nyrs_rva);
    c.emit(&[0x41, 0xB9]); // mov r9d, nyrs_len
    c.emit(&nyrs_len.to_le_bytes());
    emit_lea_rip(&mut c, 0, iid_rs_rva);
    c.emit(&[0x48, 0x89, 0x44, 0x24, 0x20]);
    emit_lea_rsp(&mut c, 0, 0x50);
    c.emit(&[0x48, 0x89, 0x44, 0x24, 0x28]);
    emit_com_call(
        &mut c,
        12,
        offset_of!(ID3D12DeviceVtbl, create_root_signature),
    );

    // 7. Fill D3D12_COMPUTE_PIPELINE_STATE_DESC at [rsp + 0x90] and CreateComputePipelineState
    // Zero 48 bytes at [rsp+0x90]
    for off in (0x90..0xC0).step_by(8) {
        c.emit(&[0x48, 0xC7, 0x84, 0x24]);
        c.emit(&(off as u32).to_le_bytes());
        c.emit(&0u32.to_le_bytes());
    }
    emit_mov_rsp_load(&mut c, 0, 0x50); // rax = root_sig
    emit_mov_rsp_store(
        &mut c,
        0x90 + offset_of!(D3D12_COMPUTE_PIPELINE_STATE_DESC, root_signature) as u32,
        0,
    );
    emit_lea_rip(&mut c, 0, nyxs_rva);
    emit_mov_rsp_store(
        &mut c,
        0x90 + offset_of!(D3D12_COMPUTE_PIPELINE_STATE_DESC, cs) as u32
            + offset_of!(D3D12_SHADER_BYTECODE, shader_bytecode) as u32,
        0,
    );
    c.emit(&[0xB8]); // mov eax, nyxs_len
    c.emit(&nyxs_len.to_le_bytes());
    emit_mov_rsp_store(
        &mut c,
        0x90 + offset_of!(D3D12_COMPUTE_PIPELINE_STATE_DESC, cs) as u32
            + offset_of!(D3D12_SHADER_BYTECODE, byte_length) as u32,
        0,
    );
    c.emit(&[0x4C, 0x89, 0xE1]); // mov rcx, r12
    emit_lea_rsp(&mut c, 2, 0x90); // rdx = &pso_desc
    emit_lea_rip(&mut c, 8, iid_pso_rva); // r8
    emit_lea_rsp(&mut c, 9, 0x58); // r9 = &pso
    emit_com_call(
        &mut c,
        12,
        offset_of!(ID3D12DeviceVtbl, create_compute_pipeline_state),
    );

    // 8. device->CreateCommandList(0, DIRECT, cmd_alloc, pso, &IID, &tmp_ptr) -> r15
    c.emit(&[0x4C, 0x89, 0xE1]); // mov rcx, r12
    c.emit(&[0x31, 0xD2]); // xor edx, edx (node_mask = 0)
    c.emit(&[0x45, 0x31, 0xC0]); // xor r8d, r8d (DIRECT = 0)
    emit_mov_rsp_load(&mut c, 9, 0x48); // r9 = cmd_alloc
    emit_mov_rsp_load(&mut c, 0, 0x58); // rax = pso
    c.emit(&[0x48, 0x89, 0x44, 0x24, 0x20]); // [rsp+0x20] = pso
    emit_lea_rip(&mut c, 0, iid_cmdlist_rva);
    c.emit(&[0x48, 0x89, 0x44, 0x24, 0x28]); // [rsp+0x28] = &IID
    emit_lea_rsp(&mut c, 0, 0x40);
    c.emit(&[0x48, 0x89, 0x44, 0x24, 0x30]); // [rsp+0x30] = &tmp_ptr
    emit_com_call(
        &mut c,
        12,
        offset_of!(ID3D12DeviceVtbl, create_command_list),
    );
    emit_mov_rsp_load(&mut c, 15, 0x40); // r15 = cmd_list
    // Close initial command list so loop starts cleanly with Reset
    c.emit(&[0x4C, 0x89, 0xF9]); // mov rcx, r15
    emit_com_call(&mut c, 15, offset_of!(ID3D12GraphicsCommandListVtbl, close));

    // 9. device->CreateCommittedResource(&default_hp, NONE, &uav_desc, UAV, NULL, &IID, &tmp_ptr) -> rbx
    c.emit(&[0x4C, 0x89, 0xE1]); // mov rcx, r12
    emit_lea_rip(&mut c, 2, default_hp_rva); // rdx
    c.emit(&[0x45, 0x31, 0xC0]); // xor r8d, r8d (HEAP_FLAG_NONE)
    emit_lea_rip(&mut c, 9, uav_desc_rva); // r9
    c.emit(&[0x48, 0xC7, 0x44, 0x24, 0x20]);
    c.emit(&D3D12_RESOURCE_STATE_UNORDERED_ACCESS.to_le_bytes());
    c.emit(&[0x48, 0xC7, 0x44, 0x24, 0x28, 0, 0, 0, 0]);
    emit_lea_rip(&mut c, 0, iid_res_rva);
    c.emit(&[0x48, 0x89, 0x44, 0x24, 0x30]);
    emit_lea_rsp(&mut c, 0, 0x40);
    c.emit(&[0x48, 0x89, 0x44, 0x24, 0x38]);
    emit_com_call(
        &mut c,
        12,
        offset_of!(ID3D12DeviceVtbl, create_committed_resource),
    );
    emit_mov_rsp_load(&mut c, 3, 0x40); // rbx = uav_buf

    // uav_gpu_va = uav_buf->GetGPUVirtualAddress() -> [rsp + 0x70]
    c.emit(&[0x48, 0x89, 0xD9]); // mov rcx, rbx
    emit_com_call(
        &mut c,
        3,
        offset_of!(ID3D12ResourceVtbl, get_gpu_virtual_address),
    );
    emit_mov_rsp_store(&mut c, 0x70, 0);

    // 10. device->CreateFence(0, NONE, &IID, &tmp_ptr) -> rsi
    c.emit(&[0x4C, 0x89, 0xE1]); // mov rcx, r12
    c.emit(&[0x31, 0xD2]); // xor edx, edx
    c.emit(&[0x45, 0x31, 0xC0]); // xor r8d, r8d
    emit_lea_rip(&mut c, 9, iid_fence_rva); // r9
    emit_lea_rsp(&mut c, 0, 0x40);
    c.emit(&[0x48, 0x89, 0x44, 0x24, 0x20]);
    emit_com_call(&mut c, 12, offset_of!(ID3D12DeviceVtbl, create_fence));
    emit_mov_rsp_load(&mut c, 6, 0x40); // rsi = fence

    // CreateEventA(NULL, FALSE, FALSE, NULL) -> rdi
    c.emit(&[0x31, 0xC9, 0x31, 0xD2, 0x45, 0x31, 0xC0, 0x45, 0x31, 0xC9]);
    emit_call_iat(&mut c, iat_create_event_a);
    c.emit(&[0x48, 0x89, 0xC7]); // mov rdi, rax (event)

    // fence_val = 0 at [rsp + 0x68]
    c.emit(&[0x48, 0xC7, 0x44, 0x24, 0x68, 0, 0, 0, 0]);

    // ==================== FRAME LOOP ====================
    let loop_top = c.pos();

    // Poll XInputGetState(0, &xinput_state):
    // Zero xinput_state [rsp+0x80..0x90] first so disconnected controller = neutral (0, 0)
    c.emit(&[0x48, 0xC7, 0x84, 0x24, 0x80, 0, 0, 0, 0, 0, 0, 0]);
    c.emit(&[0x48, 0xC7, 0x84, 0x24, 0x88, 0, 0, 0, 0, 0, 0, 0]);
    c.emit(&[0x31, 0xC9]); // xor ecx, ecx
    emit_lea_rsp(&mut c, 2, 0x80); // rdx = &xinput_state
    emit_call_iat(&mut c, iat_xinput_get_state);

    // Compute offset_x (edx) and offset_y (r8d) from wButtons ([rsp + 0x84] = u16):
    // D-pad bits: UP=0x0001, DOWN=0x0002, LEFT=0x0004, RIGHT=0x0008
    c.emit(&[0x0F, 0xB7, 0x84, 0x24, 0x84, 0, 0, 0]); // movzx eax, word ptr [rsp+0x84]
    c.emit(&[0x31, 0xD2]); // xor edx, edx (offset_x = 0)
    c.emit(&[0x45, 0x31, 0xC0]); // xor r8d, r8d (offset_y = 0)
    // if LEFT (0x04): edx -= 24
    c.emit(&[0xA8, 0x04, 0x74, 0x03, 0x83, 0xEA, 0x18]);
    // if RIGHT (0x08): edx += 24
    c.emit(&[0xA8, 0x08, 0x74, 0x03, 0x83, 0xC2, 0x18]);
    // if UP (0x01): r8d -= 24
    c.emit(&[0xA8, 0x01, 0x74, 0x04, 0x41, 0x83, 0xE8, 0x18]);
    // if DOWN (0x02): r8d += 24
    c.emit(&[0xA8, 0x02, 0x74, 0x04, 0x41, 0x83, 0xC0, 0x18]);
    // Store consts[0] = edx, consts[1] = r8d at [rsp + 0x78]
    c.emit(&[0x89, 0x54, 0x24, 0x78]);
    c.emit(&[0x44, 0x89, 0x44, 0x24, 0x7C]);

    // GetCurrentBackBufferIndex() -> eax, then GetBuffer(eax, &IID_ID3D12Resource, &bb_ptr)
    c.emit(&[0x4C, 0x89, 0xF1]); // mov rcx, r14
    emit_com_call(
        &mut c,
        14,
        offset_of!(IDXGISwapChain3Vtbl, get_current_back_buffer_index),
    );
    c.emit(&[0x4C, 0x89, 0xF1]); // mov rcx, r14
    c.emit(&[0x89, 0xC2]); // mov edx, eax
    emit_lea_rip(&mut c, 8, iid_res_rva); // r8
    emit_lea_rsp(&mut c, 9, 0x60); // r9 = &bb_ptr
    emit_com_call(&mut c, 14, offset_of!(IDXGISwapChain3Vtbl, get_buffer));

    // cmd_alloc->Reset()
    emit_mov_rsp_load(&mut c, 1, 0x48);
    emit_com_call(&mut c, 1, offset_of!(ID3D12CommandAllocatorVtbl, reset));

    // cmd_list->Reset(cmd_alloc, pso)
    c.emit(&[0x4C, 0x89, 0xF9]); // mov rcx, r15
    emit_mov_rsp_load(&mut c, 2, 0x48); // rdx = cmd_alloc
    emit_mov_rsp_load(&mut c, 8, 0x58); // r8 = pso
    emit_com_call(&mut c, 15, offset_of!(ID3D12GraphicsCommandListVtbl, reset));

    // SetComputeRootSignature(root_sig)
    c.emit(&[0x4C, 0x89, 0xF9]); // mov rcx, r15
    emit_mov_rsp_load(&mut c, 2, 0x50); // rdx = root_sig
    emit_com_call(
        &mut c,
        15,
        offset_of!(ID3D12GraphicsCommandListVtbl, set_compute_root_signature),
    );

    // SetComputeRoot32BitConstants(0, 2, &consts, 0)
    c.emit(&[0x4C, 0x89, 0xF9]); // mov rcx, r15
    c.emit(&[0x31, 0xD2]); // xor edx, edx (param 0)
    c.emit(&[0x41, 0xB8, 2, 0, 0, 0]); // mov r8d, 2
    emit_lea_rsp(&mut c, 9, 0x78); // r9 = &consts
    c.emit(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0, 0, 0, 0]); // offset = 0
    emit_com_call(
        &mut c,
        15,
        offset_of!(
            ID3D12GraphicsCommandListVtbl,
            set_compute_root_32bit_constants
        ),
    );

    // SetComputeRootUnorderedAccessView(1, uav_gpu_va)
    c.emit(&[0x4C, 0x89, 0xF9]); // mov rcx, r15
    c.emit(&[0xBA, 1, 0, 0, 0]); // mov edx, 1
    emit_mov_rsp_load(&mut c, 8, 0x70); // r8 = uav_gpu_va
    emit_com_call(
        &mut c,
        15,
        offset_of!(
            ID3D12GraphicsCommandListVtbl,
            set_compute_root_unordered_access_view
        ),
    );

    // Dispatch(32, 32, 1) -> 256x256 threads
    c.emit(&[0x4C, 0x89, 0xF9]); // mov rcx, r15
    c.emit(&[0xBA, 32, 0, 0, 0]); // edx = 32
    c.emit(&[0x41, 0xB8, 32, 0, 0, 0]); // r8d = 32
    c.emit(&[0x41, 0xB9, 1, 0, 0, 0]); // r9d = 1
    emit_com_call(
        &mut c,
        15,
        offset_of!(ID3D12GraphicsCommandListVtbl, dispatch),
    );

    // Helper to emit a single Transition barrier at [rsp + 0xC0] and call ResourceBarrier(1, &barrier)
    let emit_barrier =
        |c: &mut CodeEmitter, res_off_or_rbx: Option<u32>, before: u32, after: u32| {
            // Zero 24 bytes at [rsp+0xC0]
            for off in (0xC0..0xD8).step_by(8) {
                c.emit(&[0x48, 0xC7, 0x84, 0x24]);
                c.emit(&(off as u32).to_le_bytes());
                c.emit(&0u32.to_le_bytes());
            }
            // resource = rbx or [rsp+off]
            if let Some(off) = res_off_or_rbx {
                emit_mov_rsp_load(c, 0, off);
            } else {
                c.emit(&[0x48, 0x89, 0xD8]); // mov rax, rbx
            }
            emit_mov_rsp_store(c, 0xC8, 0); // transition.resource at +8
            // subresource at +16
            c.emit(&[0xC7, 0x84, 0x24]);
            c.emit(&0xD0u32.to_le_bytes());
            c.emit(&D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES.to_le_bytes());
            // state_before at +20
            c.emit(&[0xC7, 0x84, 0x24]);
            c.emit(&0xD4u32.to_le_bytes());
            c.emit(&before.to_le_bytes());
            // state_after at +24? Wait: let's check size_of::<D3D12_RESOURCE_BARRIER>()!
            // ty(4) + flags(4) + resource(8) + subresource(4) + state_before(4) + state_after(4) = 28 -> padded to 32!
            c.emit(&[0xC7, 0x84, 0x24]);
            c.emit(&0xD8u32.to_le_bytes());
            c.emit(&after.to_le_bytes());

            c.emit(&[0x4C, 0x89, 0xF9]); // mov rcx, r15
            c.emit(&[0xBA, 1, 0, 0, 0]); // edx = 1
            emit_lea_rsp(c, 8, 0xC0); // r8 = &barrier
            emit_com_call(
                c,
                15,
                offset_of!(ID3D12GraphicsCommandListVtbl, resource_barrier),
            );
        };

    // Transition uav_buf: UAV -> COPY_SOURCE; back_buffer: COMMON -> COPY_DEST
    emit_barrier(
        &mut c,
        None,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    emit_barrier(
        &mut c,
        Some(0x60),
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );

    // Fill dst_copy_loc ([rsp + 0xE0], 48B) = SubresourceIndex(bb_ptr, 0)
    // and src_copy_loc ([rsp + 0x110], 48B) = PlacedFootprint(uav_buf, 256x256 RGBA8 row_pitch=1024)
    for off in (0xE0..0x140).step_by(8) {
        c.emit(&[0x48, 0xC7, 0x84, 0x24]);
        c.emit(&(off as u32).to_le_bytes());
        c.emit(&0u32.to_le_bytes());
    }
    emit_mov_rsp_load(&mut c, 0, 0x60); // bb_ptr
    emit_mov_rsp_store(
        &mut c,
        0xE0 + offset_of!(D3D12_TEXTURE_COPY_LOCATION, resource) as u32,
        0,
    );
    // dst.ty = 0 (SUBRESOURCE_INDEX) already zeroed

    // src.resource = uav_buf (rbx), src.ty = 1 (PLACED_FOOTPRINT)
    emit_mov_rsp_store(
        &mut c,
        0x110 + offset_of!(D3D12_TEXTURE_COPY_LOCATION, resource) as u32,
        3,
    );
    let src_ty_off = 0x110 + offset_of!(D3D12_TEXTURE_COPY_LOCATION, ty) as u32;
    c.emit(&[0xC7, 0x84, 0x24]);
    c.emit(&src_ty_off.to_le_bytes());
    c.emit(&1u32.to_le_bytes());

    let fp_base = 0x110 + offset_of!(D3D12_TEXTURE_COPY_LOCATION, u) as u32;
    let fp_fmt_off = fp_base + offset_of!(D3D12_PLACED_SUBRESOURCE_FOOTPRINT, format) as u32;
    let fp_w_off = fp_base + offset_of!(D3D12_PLACED_SUBRESOURCE_FOOTPRINT, width) as u32;
    let fp_h_off = fp_base + offset_of!(D3D12_PLACED_SUBRESOURCE_FOOTPRINT, height) as u32;
    let fp_d_off = fp_base + offset_of!(D3D12_PLACED_SUBRESOURCE_FOOTPRINT, depth) as u32;
    let fp_rp_off = fp_base + offset_of!(D3D12_PLACED_SUBRESOURCE_FOOTPRINT, row_pitch) as u32;

    for (off, val) in [
        (fp_fmt_off, DXGI_FORMAT_R8G8B8A8_UNORM),
        (fp_w_off, DEMO_WIDTH),
        (fp_h_off, DEMO_HEIGHT),
        (fp_d_off, 1),
        (fp_rp_off, DEMO_WIDTH * 4),
    ] {
        c.emit(&[0xC7, 0x84, 0x24]);
        c.emit(&off.to_le_bytes());
        c.emit(&val.to_le_bytes());
    }

    // CopyTextureRegion(&dst, 0, 0, 0, &src, NULL)
    c.emit(&[0x4C, 0x89, 0xF9]); // mov rcx, r15
    emit_lea_rsp(&mut c, 2, 0xE0); // rdx = &dst
    c.emit(&[0x45, 0x31, 0xC0]); // r8d = 0
    c.emit(&[0x45, 0x31, 0xC9]); // r9d = 0
    c.emit(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0, 0, 0, 0]); // dst_z = 0
    emit_lea_rsp(&mut c, 0, 0x110);
    c.emit(&[0x48, 0x89, 0x44, 0x24, 0x28]); // src
    c.emit(&[0x48, 0xC7, 0x44, 0x24, 0x30, 0, 0, 0, 0]); // src_box = NULL
    emit_com_call(
        &mut c,
        15,
        offset_of!(ID3D12GraphicsCommandListVtbl, copy_texture_region),
    );

    // Transition back: bb_ptr COPY_DEST -> COMMON; uav_buf COPY_SOURCE -> UAV
    emit_barrier(
        &mut c,
        Some(0x60),
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_COMMON,
    );
    emit_barrier(
        &mut c,
        None,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );

    // Release bb_ptr (from GetBuffer)
    emit_mov_rsp_load(&mut c, 1, 0x60);
    emit_com_call(&mut c, 1, offset_of!(IUnknownVtbl, release));

    // cmd_list->Close()
    c.emit(&[0x4C, 0x89, 0xF9]);
    emit_com_call(&mut c, 15, offset_of!(ID3D12GraphicsCommandListVtbl, close));

    // queue->ExecuteCommandLists(1, &cmd_list)
    emit_mov_rsp_store(&mut c, 0x40, 15);
    c.emit(&[0x4C, 0x89, 0xE9]); // mov rcx, r13
    c.emit(&[0xBA, 1, 0, 0, 0]); // edx = 1
    emit_lea_rsp(&mut c, 8, 0x40); // r8 = &cmd_list
    emit_com_call(
        &mut c,
        13,
        offset_of!(ID3D12CommandQueueVtbl, execute_command_lists),
    );

    // fence_val += 1; queue->Signal(fence, fence_val)
    c.emit(&[0x48, 0xFF, 0x44, 0x24, 0x68]); // inc qword ptr [rsp+0x68]
    c.emit(&[0x4C, 0x89, 0xE9]); // mov rcx, r13
    c.emit(&[0x48, 0x89, 0xF2]); // mov rdx, rsi
    emit_mov_rsp_load(&mut c, 8, 0x68); // r8 = fence_val
    emit_com_call(&mut c, 13, offset_of!(ID3D12CommandQueueVtbl, signal));

    // fence->SetEventOnCompletion(fence_val, event)
    c.emit(&[0x48, 0x89, 0xF1]); // mov rcx, rsi
    emit_mov_rsp_load(&mut c, 2, 0x68); // rdx = fence_val
    c.emit(&[0x49, 0x89, 0xF8]); // mov r8, rdi (event)
    emit_com_call(
        &mut c,
        6,
        offset_of!(ID3D12FenceVtbl, set_event_on_completion),
    );

    // WaitForSingleObject(event, INFINITE)
    c.emit(&[0x48, 0x89, 0xF9]); // mov rcx, rdi
    c.emit(&[0xBA, 0xFF, 0xFF, 0xFF, 0xFF]); // mov edx, 0xFFFFFFFF
    emit_call_iat(&mut c, iat_wait_for_single_object);

    // swap_chain->Present(0, 0); if eax < 0 -> exit loop!
    c.emit(&[0x4C, 0x89, 0xF1]); // mov rcx, r14
    c.emit(&[0x31, 0xD2]); // xor edx, edx
    c.emit(&[0x45, 0x31, 0xC0]); // xor r8d, r8d
    emit_com_call(&mut c, 14, offset_of!(IDXGISwapChain3Vtbl, present));
    c.emit(&[0x85, 0xC0]); // test eax, eax
    c.emit(&[0x0F, 0x88]); // js exit_loop
    let js_exit = c.emit_rel32_placeholder();

    // Sleep(16) (~60 FPS pacing when interactive)
    c.emit(&[0xB9, 16, 0, 0, 0]);
    emit_call_iat(&mut c, iat_sleep);

    // jmp loop_top
    c.emit(&[0xE9]);
    let jmp_top = c.emit_rel32_placeholder();
    c.patch_rel32_to(jmp_top, loop_top);

    let exit_pos = c.pos();
    c.patch_rel32_to(js_exit, exit_pos);

    // Epilogue: return 0
    c.emit(&[0x31, 0xC0]); // xor eax, eax
    c.emit(&[0x48, 0x81, 0xC4, 0xE8, 0x01, 0x00, 0x00]); // add rsp, 0x1E8
    c.emit(&[
        0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5F, 0x5E, 0x5D, 0x5B, 0xC3,
    ]);

    let mut text_sec = c.finish();
    assert!(text_sec.len() <= 0x2000, ".text exceeded 0x2000 bytes");
    text_sec.resize(0x2000, 0);

    // Assemble PE32+ image
    const HEADERS_RAW: u32 = 0x200;
    const TEXT_RAW: u32 = 0x200;
    const RDATA_RAW: u32 = 0x2200;
    const TOTAL_FILE: usize = 0x4200;

    let mut pe = vec![0u8; TOTAL_FILE];
    pe[0..2].copy_from_slice(b"MZ");
    let pe_off: usize = 0x80;
    pe[0x3C..0x40].copy_from_slice(&(pe_off as u32).to_le_bytes());
    pe[pe_off..pe_off + 4].copy_from_slice(b"PE\0\0");

    let coff = pe_off + 4;
    pe[coff..coff + 2].copy_from_slice(&IMAGE_FILE_MACHINE_AMD64.to_le_bytes());
    pe[coff + 2..coff + 4].copy_from_slice(&2u16.to_le_bytes()); // 2 sections
    pe[coff + 16..coff + 18].copy_from_slice(&240u16.to_le_bytes()); // OptionalHeader size
    pe[coff + 18..coff + 20].copy_from_slice(&0x0022u16.to_le_bytes()); // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE

    let opt = coff + 20;
    pe[opt..opt + 2].copy_from_slice(&IMAGE_NT_OPTIONAL_HDR64_MAGIC.to_le_bytes());
    pe[opt + 16..opt + 20].copy_from_slice(&TEXT_RVA.to_le_bytes()); // AddressOfEntryPoint
    pe[opt + 24..opt + 32].copy_from_slice(&IMAGE_BASE.to_le_bytes());
    pe[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes()); // SectionAlignment
    pe[opt + 36..opt + 40].copy_from_slice(&0x200u32.to_le_bytes()); // FileAlignment
    pe[opt + 56..opt + 60].copy_from_slice(&IMAGE_SIZE.to_le_bytes());
    pe[opt + 60..opt + 64].copy_from_slice(&HEADERS_RAW.to_le_bytes());
    pe[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes()); // Windows CUI
    pe[opt + 70..opt + 72].copy_from_slice(&0x0160u16.to_le_bytes()); // HIGH_ENTROPY_VA | DYNAMIC_BASE | NX_COMPAT
    pe[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes

    let dd = opt + 112;
    let imp_off = dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8;
    pe[imp_off..imp_off + 4].copy_from_slice(&RDATA_RVA.to_le_bytes());
    pe[imp_off + 4..imp_off + 8].copy_from_slice(&100u32.to_le_bytes());

    let reloc_dir_off = dd + IMAGE_DIRECTORY_ENTRY_BASERELOC * 8;
    pe[reloc_dir_off..reloc_dir_off + 4].copy_from_slice(&reloc_rva.to_le_bytes());
    pe[reloc_dir_off + 4..reloc_dir_off + 8].copy_from_slice(&8u32.to_le_bytes());

    let iat_dir_off = dd + IMAGE_DIRECTORY_ENTRY_IAT * 8;
    pe[iat_dir_off..iat_dir_off + 4].copy_from_slice(&RDATA_RVA.to_le_bytes());
    pe[iat_dir_off + 4..iat_dir_off + 8].copy_from_slice(&0x1000u32.to_le_bytes());

    let sec = opt + 240;
    let write_sec = |buf: &mut [u8],
                     idx: usize,
                     name: &[u8; 8],
                     vsize: u32,
                     rva: u32,
                     rsize: u32,
                     roff: u32,
                     chars: u32| {
        let off = sec + idx * 40;
        buf[off..off + 8].copy_from_slice(name);
        buf[off + 8..off + 12].copy_from_slice(&vsize.to_le_bytes());
        buf[off + 12..off + 16].copy_from_slice(&rva.to_le_bytes());
        buf[off + 16..off + 20].copy_from_slice(&rsize.to_le_bytes());
        buf[off + 20..off + 24].copy_from_slice(&roff.to_le_bytes());
        buf[off + 36..off + 40].copy_from_slice(&chars.to_le_bytes());
    };
    write_sec(
        &mut pe,
        0,
        b".text\0\0\0",
        0x2000,
        TEXT_RVA,
        0x2000,
        TEXT_RAW,
        IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ,
    );
    write_sec(
        &mut pe,
        1,
        b".rdata\0\0",
        0x2000,
        RDATA_RVA,
        0x2000,
        RDATA_RAW,
        IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE,
    );

    pe[TEXT_RAW as usize..TEXT_RAW as usize + 0x2000].copy_from_slice(&text_sec);
    pe[RDATA_RAW as usize..RDATA_RAW as usize + 0x2000].copy_from_slice(&rdata);
    pe
}

fn build_homebrew_szvd(dest_szvd: &Path) -> Result<()> {
    let stage = TempDir::new("homebrew-stage")?;
    let config_xml = concat!(
        "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n",
        "<Game configVersion=\"1\">\n",
        "  <Identity Name=\"Nyxia.HomebrewDemo\" Publisher=\"CN=Nyxia\" Version=\"0.1.0.0\"/>\n",
        "  <ExecutableList>\n",
        "    <Executable Name=\"nyxia_demo.exe\" TargetDeviceFamily=\"XboxScarlett\"/>\n",
        "  </ExecutableList>\n",
        "  <ShellVisuals DefaultDisplayName=\"Nyxia D3D12 Homebrew\"/>\n",
        "</Game>\n",
    );
    fs::write(stage.path().join("MicrosoftGame.config"), config_xml)?;
    fs::write(
        stage.path().join("nyxia_demo.exe"),
        build_homebrew_guest_pe(),
    )?;

    SzvdWriter::pack_dir(stage.path(), dest_szvd, SzvdOptions::default())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nyxia_d3d12::shader::ShaderCache;
    use nyxia_hle::nyxia_guest_fn_ptr;

    #[test]
    fn homebrew_nyxs_compiles_to_spirv_cleanly() {
        let nyxs = build_homebrew_compute_nyxs();
        let cache = ShaderCache::new();
        let compiled = cache
            .get_or_compile(&nyxs, ShaderStage::Compute)
            .expect("homebrew NYXS must compile via gfx10-spv");
        assert!(!compiled.is_empty());
    }

    #[test]
    fn homebrew_guest_pe_parses_cleanly() {
        let pe_bytes = build_homebrew_guest_pe();
        let pe = PeImage::parse(&pe_bytes).expect("homebrew guest PE32+ must parse");
        assert_eq!(pe.imports.len(), 4);
    }

    #[test]
    fn parses_microsoft_game_config_executable() {
        let tmp = TempDir::new("cfg-parse").unwrap();
        let xml = r#"<Game><ExecutableList><Executable Name="Game\MyTitle.exe"/></ExecutableList></Game>"#;
        fs::create_dir_all(tmp.path().join("Game")).unwrap();
        fs::write(tmp.path().join("MicrosoftGame.config"), xml).unwrap();
        fs::write(tmp.path().join("Game").join("MyTitle.exe"), b"MZ").unwrap();
        let vfs = LooseDirVfs::open(tmp.path()).unwrap();
        assert_eq!(
            resolve_guest_executable(&vfs, None).unwrap(),
            "Game/MyTitle.exe"
        );
        assert_eq!(
            resolve_guest_executable(&vfs, Some("bin/Alt.exe")).unwrap(),
            "bin/Alt.exe"
        );
    }

    #[test]
    fn kernel_virtual_allocation_query_reports_full_allocation_geometry() {
        use gantry_host_api::mock::MockHost;
        use nyxia_hle::kernel::{MEM_COMMIT, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE};

        let tmp = TempDir::new("heap-query").unwrap();
        let vfs: Arc<dyn TitleVfs> = Arc::new(LooseDirVfs::open(tmp.path()).unwrap());
        let mem: Arc<dyn HostMemory> = Arc::from(default_memory());
        let clock: Arc<dyn HostClock> = Arc::from(default_clock());
        let kernel = KernelContext::new(vfs, mem, clock);

        let addr = kernel.virtual_alloc(0, 8192, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        assert_ne!(addr, 0);

        let query = kernel_virtual_allocation_query(&kernel);
        let info = query(addr).expect("tracked allocation must be reported");
        assert_eq!(info.allocation_base, addr);
        assert_eq!(info.allocation_size, 65536);
        assert_eq!(info.region_base, addr);
        assert_eq!(info.region_size, 8192);
        assert!(info.committed);
        assert_eq!(info.protection, PAGE_READWRITE);

        // Interior offsets keep the full allocation base/size so the bridge can reject them.
        let interior = query(addr + 4096).expect("interior page is inside the allocation");
        assert_eq!(interior.allocation_base, addr);
        assert_eq!(interior.allocation_size, 65536);
        assert_eq!(interior.region_base, addr);
        assert_eq!(interior.region_size, 8192);
        assert!(interior.committed);
        assert_eq!(interior.protection, PAGE_READWRITE);

        assert!(query(0).is_none());
        assert!(query(usize::MAX).is_none());

        // Reserved-only regions are reported as uncommitted through the real kernel tracker.
        let reserved = kernel.virtual_alloc(0, 8192, MEM_RESERVE, PAGE_READWRITE);
        assert_ne!(reserved, 0);
        let reserved_info = query(reserved).expect("reserved allocation must be tracked");
        assert_eq!(reserved_info.allocation_base, reserved);
        assert_eq!(reserved_info.allocation_size, 65536);
        assert_eq!(reserved_info.region_base, reserved);
        assert_eq!(reserved_info.region_size, 65536);
        assert!(!reserved_info.committed);
        assert_eq!(reserved_info.protection, PAGE_NOACCESS);

        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let ctx = D3D12RuntimeContext::new(host, Arc::new(FrameSink::new()), None)
            .with_virtual_allocation_query(Arc::clone(&query))
            .with_guest_resource_allocator(kernel_guest_resource_allocator(&kernel));
        assert!(ctx.virtual_allocation_query.is_some());
        assert!(ctx.resource_allocator.is_some());
        assert!(query(reserved).is_some());
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn homebrew_pe_executes_on_mock_host() {
        use gantry_host_api::mock::MockHost;

        let tmp = TempDir::new("mock-hb").unwrap();
        let szvd_path = tmp.path().join("hb.szvd");
        build_homebrew_szvd(&szvd_path).unwrap();
        let reader: Arc<dyn TitleVfs> = Arc::new(SzvdReader::open(&szvd_path).unwrap());
        let vfs = Arc::new(LayeredVfs::new(vec![reader]).unwrap());

        let host: Arc<dyn HostGpu> = Arc::new(MockHost::new());
        let sink = Arc::new(FrameSink::new());
        sink.enable_first_frame_capture();
        let mem: Arc<dyn HostMemory> = Arc::from(default_memory());
        let clock: Arc<dyn HostClock> = Arc::from(default_clock());
        let kernel = KernelContext::new(Arc::clone(&vfs) as Arc<dyn TitleVfs>, mem, clock);
        for &(module, symbol, addr) in d3d12_export_table() {
            kernel.modules().register_export(module, symbol, addr);
        }
        let k_ev = Arc::clone(&kernel);
        let d3d_ctx = build_d3d12_runtime_context(
            host,
            Arc::clone(&sink),
            Some(Arc::new(move |h| {
                let _ = k_ev.set_event(h);
            })),
            &kernel,
        );
        let _kg = KernelContext::enter(&kernel);
        let _dg = d3d_ctx.enter();

        let loaded = unsafe { kernel.load_module("nyxia_demo.exe", None) }.unwrap();
        let sink_stop = Arc::clone(&sink);
        let h = std::thread::spawn(move || {
            let _ = sink_stop.wait_for_frame(1, Duration::from_secs(5));
            sink_stop.request_stop();
        });
        let code = unsafe { loaded.call_entry_u64(0) }.unwrap();
        h.join().unwrap();
        assert_eq!(code, 0);
        let frame = sink.latest_frame().expect("frame 0");
        assert_eq!(frame.width, DEMO_WIDTH);
        assert_eq!(frame.height, DEMO_HEIGHT);
        drop(loaded);
        // SAFETY: Guest entry returned cleanly on this thread; unmap so subsequent tests
        // in the same process can reuse the synthetic homebrew ImageBase.
        unsafe { kernel.unload_modules() };
    }

    // -----------------------------------------------------------------------
    // Guest XMem committed-resource allocator adapter and wiring tests
    // -----------------------------------------------------------------------

    struct AppHookState {
        alloc_result: usize,
        alloc_calls: Vec<(usize, u64)>,
        free_calls: Vec<(usize, u64)>,
    }

    thread_local! {
        static APP_HOOK_STATE: RefCell<AppHookState> = RefCell::new(AppHookState {
            alloc_result: 0,
            alloc_calls: Vec::new(),
            free_calls: Vec::new(),
        });
    }

    nyxia_guest_fn! {
    unsafe extern "win64" fn app_test_alloc_hook(size: usize, attributes: u64) -> *mut c_void {
            APP_HOOK_STATE.with(|cell| {
                let mut state = cell.borrow_mut();
                state.alloc_calls.push((size, attributes));
                state.alloc_result as *mut c_void
            })
        }
    }

    nyxia_guest_fn! {
    unsafe extern "win64" fn app_test_free_hook(address: *mut c_void, attributes: u64) {
            APP_HOOK_STATE.with(|cell| {
                cell.borrow_mut()
                    .free_calls
                    .push((address as usize, attributes));
            });
        }
    }

    fn app_test_reset(alloc_result: usize) {
        APP_HOOK_STATE.with(|cell| {
            *cell.borrow_mut() = AppHookState {
                alloc_result,
                alloc_calls: Vec::new(),
                free_calls: Vec::new(),
            };
        });
    }

    fn app_test_snapshot() -> (Vec<(usize, u64)>, Vec<(usize, u64)>) {
        APP_HOOK_STATE.with(|cell| {
            let state = cell.borrow();
            (state.alloc_calls.clone(), state.free_calls.clone())
        })
    }

    /// Minimal synthetic PE32+ with a data export named `__XMemAllocationHooks__`
    /// whose 16-byte table holds the supplied synthetic host hook addresses.
    fn build_app_hook_pe(table: (u64, u64)) -> Vec<u8> {
        const SECTION_RVA: u32 = 0x1000;
        const SECTION_SIZE: u32 = 0x4000;
        const IMAGE_SIZE: u32 = SECTION_RVA + SECTION_SIZE;
        const SECTION_FILE: usize = 0x200;
        let mut img = vec![0u8; SECTION_FILE + SECTION_SIZE as usize];
        img[0..2].copy_from_slice(b"MZ");
        img[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        img[0x80..0x84].copy_from_slice(b"PE\0\0");
        let coff = 0x84usize;
        img[coff..coff + 2].copy_from_slice(&0x8664u16.to_le_bytes());
        img[coff + 2..coff + 4].copy_from_slice(&1u16.to_le_bytes());
        img[coff + 16..coff + 18].copy_from_slice(&0xF0u16.to_le_bytes());
        img[coff + 18..coff + 20].copy_from_slice(&0x0022u16.to_le_bytes());
        let image_base = {
            static NEXT_IMAGE_BASE: std::sync::atomic::AtomicU64 =
                std::sync::atomic::AtomicU64::new(0x0001_5000_0000);
            NEXT_IMAGE_BASE.fetch_add(0x0010_0000, std::sync::atomic::Ordering::Relaxed)
        };
        let opt = coff + 20;
        img[opt..opt + 2].copy_from_slice(&0x020Bu16.to_le_bytes());
        img[opt + 24..opt + 32].copy_from_slice(&image_base.to_le_bytes());
        img[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes());
        img[opt + 36..opt + 40].copy_from_slice(&0x200u32.to_le_bytes());
        img[opt + 56..opt + 60].copy_from_slice(&IMAGE_SIZE.to_le_bytes());
        img[opt + 60..opt + 64].copy_from_slice(&0x200u32.to_le_bytes());
        img[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes());
        img[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());
        let sec = opt + 0xF0;
        img[sec..sec + 8].copy_from_slice(b".rdata\0\0");
        img[sec + 8..sec + 12].copy_from_slice(&SECTION_SIZE.to_le_bytes());
        img[sec + 12..sec + 16].copy_from_slice(&SECTION_RVA.to_le_bytes());
        img[sec + 16..sec + 20].copy_from_slice(&SECTION_SIZE.to_le_bytes());
        img[sec + 20..sec + 24].copy_from_slice(&(SECTION_FILE as u32).to_le_bytes());
        img[sec + 36..sec + 40]
            .copy_from_slice(&(IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE).to_le_bytes());

        let rva_to_file = |rva: u32| SECTION_FILE + (rva - SECTION_RVA) as usize;
        let export_rva = 0x1100u32;
        let table_rva = 0x1200u32;
        let dir = opt + 112;
        img[dir..dir + 4].copy_from_slice(&export_rva.to_le_bytes());
        img[dir + 4..dir + 8].copy_from_slice(&0x100u32.to_le_bytes());
        let e = rva_to_file(export_rva);
        img[e + 12..e + 16].copy_from_slice(&0x11C0u32.to_le_bytes());
        img[e + 16..e + 20].copy_from_slice(&1u32.to_le_bytes());
        img[e + 20..e + 24].copy_from_slice(&1u32.to_le_bytes());
        img[e + 24..e + 28].copy_from_slice(&1u32.to_le_bytes());
        img[e + 28..e + 32].copy_from_slice(&0x1128u32.to_le_bytes());
        img[e + 32..e + 36].copy_from_slice(&0x112C_u32.to_le_bytes());
        img[e + 36..e + 40].copy_from_slice(&0x1130u32.to_le_bytes());
        let name_off = rva_to_file(0x1140);
        let name = b"__XMemAllocationHooks__";
        img[name_off..name_off + name.len()].copy_from_slice(name);
        img[name_off + name.len()] = 0;
        let funcs = rva_to_file(0x1128);
        img[funcs..funcs + 4].copy_from_slice(&table_rva.to_le_bytes());
        let names = rva_to_file(0x112C);
        img[names..names + 4].copy_from_slice(&0x1140u32.to_le_bytes());
        let ords = rva_to_file(0x1130);
        img[ords..ords + 2].copy_from_slice(&0u16.to_le_bytes());
        let dll_off = rva_to_file(0x11C0);
        let dll = b"synthetic-app.dll\0";
        img[dll_off..dll_off + dll.len()].copy_from_slice(dll);
        let table_off = rva_to_file(table_rva);
        img[table_off..table_off + 8].copy_from_slice(&table.0.to_le_bytes());
        img[table_off + 8..table_off + 16].copy_from_slice(&table.1.to_le_bytes());
        img
    }

    #[test]
    fn guest_resource_allocator_adapter_maps_hle_outcomes() {
        let tmp = TempDir::new("adapter-map").unwrap();
        fs::write(
            tmp.path().join("hookmod.exe"),
            build_app_hook_pe((
                app_test_alloc_hook as *const () as usize as u64,
                app_test_free_hook as *const () as usize as u64,
            )),
        )
        .unwrap();
        let vfs: Arc<dyn TitleVfs> = Arc::new(LooseDirVfs::open(tmp.path()).unwrap());
        let mem: Arc<dyn HostMemory> = Arc::from(default_memory());
        let clock: Arc<dyn HostClock> = Arc::from(default_clock());
        let kernel = KernelContext::new(vfs, mem, clock);
        let _kg = KernelContext::enter(&kernel);
        app_test_reset(0);

        let adapter = kernel_guest_resource_allocator(&kernel);
        // No modules loaded -> no hooks resolved -> Absent maps to Skipped; free is a no-op.
        assert_eq!(
            adapter.allocate(4096, 0x4000),
            GuestAllocationOutcome::Skipped
        );
        adapter.free(0x1234_5678, 0x4000);
        let (allocs, frees) = app_test_snapshot();
        assert!(allocs.is_empty());
        assert!(frees.is_empty());

        // SAFETY: fixture module has no code entry, imports, or TLS callbacks.
        let _loaded = unsafe { kernel.load_module("hookmod.exe", None) }.unwrap();

        let guest_ptr = 0x0000_0000_6600_0000usize;
        app_test_reset(guest_ptr);
        assert_eq!(
            adapter.allocate(4096, 0x0080_4000),
            GuestAllocationOutcome::Allocated(guest_ptr)
        );
        adapter.free(guest_ptr, 0x0080_4000);
        let (allocs, frees) = app_test_snapshot();
        assert_eq!(allocs, vec![(4096, 0x0080_4000)]);
        assert_eq!(frees, vec![(guest_ptr, 0x0080_4000)]);

        // Null hook return maps to Failed and is not followed by a free.
        app_test_reset(0);
        assert_eq!(
            adapter.allocate(8192, 0x4000),
            GuestAllocationOutcome::Failed
        );
        let (allocs, frees) = app_test_snapshot();
        assert_eq!(allocs, vec![(8192, 0x4000)]);
        assert!(frees.is_empty());

        // Unload removes the hook pair -> Skipped without invoking stale callbacks.
        // SAFETY: synthetic fixture has no callbacks.
        unsafe { kernel.unload_modules() };
        app_test_reset(0x0000_0000_6700_0000);
        assert_eq!(
            adapter.allocate(4096, 0x4000),
            GuestAllocationOutcome::Skipped
        );
        let (allocs, frees) = app_test_snapshot();
        assert!(allocs.is_empty());
        assert!(frees.is_empty());
    }

    #[test]
    fn d3d_context_builder_composes_and_committed_resource_calls_title_hooks() {
        let tmp = TempDir::new("app-hooks-d3d").unwrap();
        fs::write(
            tmp.path().join("title.exe"),
            build_app_hook_pe((
                app_test_alloc_hook as *const () as usize as u64,
                app_test_free_hook as *const () as usize as u64,
            )),
        )
        .unwrap();
        let vfs: Arc<dyn TitleVfs> = Arc::new(LooseDirVfs::open(tmp.path()).unwrap());
        let mem: Arc<dyn HostMemory> = Arc::from(default_memory());
        let clock: Arc<dyn HostClock> = Arc::from(default_clock());
        let kernel = KernelContext::new(vfs, mem, clock);
        let _kg = KernelContext::enter(&kernel);

        let query = kernel_virtual_allocation_query(&kernel);
        let adapter = kernel_guest_resource_allocator(&kernel);
        let host: Arc<dyn HostGpu> = Arc::new(gantry_host_api::mock::MockHost::new());
        let event: EventSignalerCallback = Arc::new(|_| {});

        // Builders compose in either order and preserve every field.
        let ctx_a = D3D12RuntimeContext::new(
            Arc::clone(&host),
            Arc::new(FrameSink::new()),
            Some(Arc::clone(&event)),
        )
        .with_virtual_allocation_query(Arc::clone(&query))
        .with_guest_resource_allocator(Arc::clone(&adapter));
        assert!(ctx_a.virtual_allocation_query.is_some());
        assert!(ctx_a.resource_allocator.is_some());
        assert!(ctx_a.event_signaler.is_some());
        assert!(Arc::ptr_eq(&ctx_a.host, &host));
        let ctx_b = D3D12RuntimeContext::new(
            Arc::clone(&host),
            Arc::new(FrameSink::new()),
            Some(Arc::clone(&event)),
        )
        .with_guest_resource_allocator(Arc::clone(&adapter))
        .with_virtual_allocation_query(Arc::clone(&query));
        assert!(ctx_b.virtual_allocation_query.is_some());
        assert!(ctx_b.resource_allocator.is_some());
        assert!(ctx_b.event_signaler.is_some());
        assert!(Arc::ptr_eq(&ctx_b.host, &host));

        // Helper used by runtime/boot-probe installs both callbacks.
        let d3d_ctx = build_d3d12_runtime_context(
            Arc::clone(&host),
            Arc::new(FrameSink::new()),
            Some(Arc::clone(&event)),
            &kernel,
        );
        assert!(d3d_ctx.virtual_allocation_query.is_some());
        assert!(d3d_ctx.resource_allocator.is_some());
        assert!(d3d_ctx.event_signaler.is_some());

        // Load synthetic title hook table and create a device through the built context.
        // SAFETY: fixture module has no code entry, imports, or TLS callbacks.
        let _title = unsafe { kernel.load_module("title.exe", None) }.unwrap();
        let hook_ptr = 0x0000_0000_7700_0000usize;
        app_test_reset(hook_ptr);

        let _dg = d3d_ctx.enter();
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: static synthetic IID and writable out pointer under active context.
        let dev_hr = unsafe {
            nyxia_d3d12::win64_d3d12_create_device(
                std::ptr::null_mut(),
                0xB000,
                &nyxia_d3d12::com::IID_ID3D12DEVICE,
                &mut dev_ptr,
            )
        };
        assert_eq!(dev_hr, 0);
        assert!(!dev_ptr.is_null());

        type AppSlot27Fn = nyxia_guest_fn_ptr!(
            unsafe extern "win64" fn(
                *mut c_void,
                *const nyxia_d3d12::types::D3D12_HEAP_PROPERTIES,
                u32,
                *const nyxia_d3d12::types::D3D12_RESOURCE_DESC,
                u32,
                *const c_void,
                *const nyxia_d3d12::com::GUID,
                *mut *mut c_void,
            ) -> i32
        );
        let vtbl = unsafe { *(dev_ptr as *const *const usize) };
        let raw_slot27 = unsafe { *vtbl.add(27) };
        let slot27: AppSlot27Fn = unsafe { std::mem::transmute(raw_slot27) };
        let hp = nyxia_d3d12::types::D3D12_HEAP_PROPERTIES::new(
            nyxia_d3d12::types::D3D12_HEAP_TYPE_UPLOAD,
        );
        let desc = nyxia_d3d12::types::D3D12_RESOURCE_DESC::buffer(4096, 0);
        let mut res: *mut c_void = std::ptr::null_mut();
        // SAFETY: synthetic committed buffer request with valid stack descriptors/out.
        let hr = unsafe {
            slot27(
                dev_ptr,
                &hp,
                0,
                &desc,
                0,
                std::ptr::null(),
                &nyxia_d3d12::com::IID_ID3D12RESOURCE,
                &mut res,
            )
        };
        assert_eq!(hr, 0);
        assert!(!res.is_null());
        let attrs = nyxia_d3d12::types::d3d12_guest_committed_resource_attributes(65_536);
        assert_eq!(attrs, (128u64 << 16) | 0x4000);
        let (allocs, frees) = app_test_snapshot();
        assert_eq!(allocs, vec![(65_536, attrs)]);
        assert!(frees.is_empty());

        // Final release invokes the title free hook once with identical pointer/attrs.
        let unk = unsafe { *(res as *const *const nyxia_d3d12::com::IUnknownVtbl) };
        let release = unsafe { (*unk).release };
        assert_eq!(unsafe { release(res) }, 0);
        let (_allocs, frees) = app_test_snapshot();
        assert_eq!(frees, vec![(hook_ptr, attrs)]);

        let dev_unk = unsafe { *(dev_ptr as *const *const nyxia_d3d12::com::IUnknownVtbl) };
        let release_dev = unsafe { (*dev_unk).release };
        assert_eq!(unsafe { release_dev(dev_ptr) }, 0);
        drop(_dg);

        // Title without hooks: adapter returns Skipped and existing host path succeeds
        // without touching any hook callback.
        let tmp_plain = TempDir::new("app-no-hooks").unwrap();
        let vfs_plain: Arc<dyn TitleVfs> = Arc::new(LooseDirVfs::open(tmp_plain.path()).unwrap());
        let kernel_plain = KernelContext::new(
            vfs_plain,
            Arc::from(default_memory()),
            Arc::from(default_clock()),
        );
        let _kg_plain = KernelContext::enter(&kernel_plain);
        let plain_adapter = kernel_guest_resource_allocator(&kernel_plain);
        assert_eq!(
            plain_adapter.allocate(4096, 0x4000),
            GuestAllocationOutcome::Skipped
        );
        let plain_ctx = build_d3d12_runtime_context(
            Arc::new(gantry_host_api::mock::MockHost::new()),
            Arc::new(FrameSink::new()),
            None,
            &kernel_plain,
        );
        let _dg_plain = plain_ctx.enter();
        let mut plain_dev: *mut c_void = std::ptr::null_mut();
        // SAFETY: static synthetic IID and writable out pointer under active context.
        let dev_hr = unsafe {
            nyxia_d3d12::win64_d3d12_create_device(
                std::ptr::null_mut(),
                0xB000,
                &nyxia_d3d12::com::IID_ID3D12DEVICE,
                &mut plain_dev,
            )
        };
        assert_eq!(dev_hr, 0);
        let vtbl = unsafe { *(plain_dev as *const *const usize) };
        let raw_slot27 = unsafe { *vtbl.add(27) };
        let slot27: AppSlot27Fn = unsafe { std::mem::transmute(raw_slot27) };
        let mut plain_res: *mut c_void = std::ptr::null_mut();
        // SAFETY: synthetic committed buffer request with valid stack descriptors/out.
        let hr = unsafe {
            slot27(
                plain_dev,
                &hp,
                0,
                &desc,
                0,
                std::ptr::null(),
                &nyxia_d3d12::com::IID_ID3D12RESOURCE,
                &mut plain_res,
            )
        };
        assert_eq!(hr, 0);
        assert!(!plain_res.is_null());
        let (allocs_after, frees_after) = app_test_snapshot();
        assert_eq!(allocs_after, vec![(65_536, attrs)]);
        assert_eq!(frees_after, vec![(hook_ptr, attrs)]);
        let plain_unk = unsafe { *(plain_res as *const *const nyxia_d3d12::com::IUnknownVtbl) };
        let release_plain = unsafe { (*plain_unk).release };
        assert_eq!(unsafe { release_plain(plain_res) }, 0);
        let dev_unk = unsafe { *(plain_dev as *const *const nyxia_d3d12::com::IUnknownVtbl) };
        let release_dev = unsafe { (*dev_unk).release };
        assert_eq!(unsafe { release_dev(plain_dev) }, 0);
        // No-hook title left hook callback logs untouched.
        let (allocs_final, frees_final) = app_test_snapshot();
        assert_eq!(allocs_final, allocs_after);
        assert_eq!(frees_final, frees_after);
        app_test_reset(0);
    }

    // -----------------------------------------------------------------------
    // GUI LaunchSession parity tests (zero GPU, clean-room synthetic fixtures)
    // -----------------------------------------------------------------------

    struct CountingMockHost {
        inner: gantry_host_api::mock::MockHost,
        features_override: Option<gantry_host_api::device::Features>,
        wait_idle_calls: Arc<AtomicUsize>,
        events: Arc<Mutex<Vec<&'static str>>>,
        dropped: Arc<AtomicBool>,
    }

    impl CountingMockHost {
        fn create() -> (Arc<dyn HostGpu>, Arc<AtomicUsize>, Arc<AtomicBool>) {
            let wait_idle_calls = Arc::new(AtomicUsize::new(0));
            let dropped = Arc::new(AtomicBool::new(false));
            let host: Arc<dyn HostGpu> = Arc::new(Self {
                inner: gantry_host_api::mock::MockHost::new(),
                features_override: None,
                wait_idle_calls: Arc::clone(&wait_idle_calls),
                events: Arc::new(Mutex::new(Vec::new())),
                dropped: Arc::clone(&dropped),
            });
            (host, wait_idle_calls, dropped)
        }

        fn create_without_swapchain() -> Arc<dyn HostGpu> {
            let mut features = gantry_host_api::device::Features::minimal();
            features.single_plane_swapchain = false;
            Arc::new(Self {
                inner: gantry_host_api::mock::MockHost::new(),
                features_override: Some(features),
                wait_idle_calls: Arc::new(AtomicUsize::new(0)),
                events: Arc::new(Mutex::new(Vec::new())),
                dropped: Arc::new(AtomicBool::new(false)),
            })
        }

        fn create_with_swapchain() -> (Arc<dyn HostGpu>, Arc<Mutex<Vec<&'static str>>>) {
            let mut features = gantry_host_api::device::Features::minimal();
            features.single_plane_swapchain = true;
            let events = Arc::new(Mutex::new(Vec::new()));
            let host: Arc<dyn HostGpu> = Arc::new(Self {
                inner: gantry_host_api::mock::MockHost::new(),
                features_override: Some(features),
                wait_idle_calls: Arc::new(AtomicUsize::new(0)),
                events: Arc::clone(&events),
                dropped: Arc::new(AtomicBool::new(false)),
            });
            (host, events)
        }
    }

    impl Drop for CountingMockHost {
        fn drop(&mut self) {
            self.dropped.store(true, Ordering::Release);
        }
    }

    impl HostGpu for CountingMockHost {
        fn adapter_info(&self) -> &gantry_host_api::device::AdapterInfo {
            self.inner.adapter_info()
        }
        fn device_info(&self) -> gantry_host_api::device::DeviceInfo {
            self.inner.device_info()
        }
        fn features(&self) -> &gantry_host_api::device::Features {
            self.features_override
                .as_ref()
                .unwrap_or_else(|| self.inner.features())
        }
        fn create_buffer(
            &self,
            desc: &gantry_host_api::resource::BufferDesc,
        ) -> gantry_host_api::GpuResult<gantry_host_api::BufferId> {
            self.inner.create_buffer(desc)
        }
        fn destroy_buffer(&self, buffer: gantry_host_api::BufferId) {
            self.inner.destroy_buffer(buffer);
        }
        fn buffer_desc(
            &self,
            buffer: gantry_host_api::BufferId,
        ) -> gantry_host_api::GpuResult<gantry_host_api::resource::BufferDesc> {
            self.inner.buffer_desc(buffer)
        }
        fn buffer_address(
            &self,
            buffer: gantry_host_api::BufferId,
        ) -> gantry_host_api::GpuResult<gantry_host_api::resource::GpuAddress> {
            self.inner.buffer_address(buffer)
        }
        fn map_buffer(
            &self,
            buffer: gantry_host_api::BufferId,
            offset: u64,
            size: u64,
        ) -> gantry_host_api::GpuResult<gantry_host_api::resource::MappedRange<'_>> {
            self.inner.map_buffer(buffer, offset, size)
        }
        fn unmap_buffer(&self, range: gantry_host_api::resource::MappedRange<'_>) {
            self.inner.unmap_buffer(range);
        }
        fn create_texture(
            &self,
            desc: &gantry_host_api::resource::TextureDesc,
        ) -> gantry_host_api::GpuResult<gantry_host_api::TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, texture: gantry_host_api::TextureId) {
            self.inner.destroy_texture(texture);
        }
        fn texture_desc(
            &self,
            texture: gantry_host_api::TextureId,
        ) -> gantry_host_api::GpuResult<gantry_host_api::resource::TextureDesc> {
            self.inner.texture_desc(texture)
        }
        fn create_texture_view(
            &self,
            desc: &gantry_host_api::resource::TextureViewDesc,
        ) -> gantry_host_api::GpuResult<gantry_host_api::TextureViewId> {
            self.inner.create_texture_view(desc)
        }
        fn destroy_texture_view(&self, view: gantry_host_api::TextureViewId) {
            self.inner.destroy_texture_view(view);
        }
        fn create_descriptor_heap(
            &self,
            desc: &gantry_host_api::descriptor::DescriptorHeapDesc,
        ) -> gantry_host_api::GpuResult<gantry_host_api::DescriptorHeapId> {
            self.inner.create_descriptor_heap(desc)
        }
        fn destroy_descriptor_heap(&self, heap: gantry_host_api::DescriptorHeapId) {
            self.inner.destroy_descriptor_heap(heap);
        }
        fn write_descriptors(
            &self,
            heap: gantry_host_api::DescriptorHeapId,
            first: u32,
            descriptors: &[gantry_host_api::descriptor::Descriptor],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.write_descriptors(heap, first, descriptors)
        }
        fn copy_descriptors(
            &self,
            copies: &[gantry_host_api::descriptor::DescriptorCopy],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }
        fn descriptors_written(&self, range: gantry_host_api::descriptor::DescriptorRange) {
            self.inner.descriptors_written(range);
        }
        fn create_root_signature(
            &self,
            desc: &gantry_host_api::pipeline::RootSignatureDesc<'_>,
        ) -> gantry_host_api::GpuResult<gantry_host_api::RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn destroy_root_signature(&self, signature: gantry_host_api::RootSignatureId) {
            self.inner.destroy_root_signature(signature);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &gantry_host_api::pipeline::GraphicsPipelineDesc<'_>,
        ) -> gantry_host_api::GpuResult<gantry_host_api::GraphicsPipelineId> {
            self.inner.create_graphics_pipeline(desc)
        }
        fn destroy_graphics_pipeline(&self, pipeline: gantry_host_api::GraphicsPipelineId) {
            self.inner.destroy_graphics_pipeline(pipeline);
        }
        fn create_compute_pipeline(
            &self,
            desc: &gantry_host_api::pipeline::ComputePipelineDesc<'_>,
        ) -> gantry_host_api::GpuResult<gantry_host_api::ComputePipelineId> {
            self.inner.create_compute_pipeline(desc)
        }
        fn destroy_compute_pipeline(&self, pipeline: gantry_host_api::ComputePipelineId) {
            self.inner.destroy_compute_pipeline(pipeline);
        }
        fn create_command_list(
            &self,
            kind: gantry_host_api::command::CommandListKind,
        ) -> gantry_host_api::GpuResult<gantry_host_api::CommandListId> {
            self.inner.create_command_list(kind)
        }
        fn destroy_command_list(&self, list: gantry_host_api::CommandListId) {
            self.inner.destroy_command_list(list);
        }
        fn begin_command_list(
            &self,
            list: gantry_host_api::CommandListId,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.begin_command_list(list)
        }
        fn end_command_list(
            &self,
            list: gantry_host_api::CommandListId,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.end_command_list(list)
        }
        fn reset_command_list(
            &self,
            list: gantry_host_api::CommandListId,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.reset_command_list(list)
        }
        fn barriers(
            &self,
            list: gantry_host_api::CommandListId,
            barriers: &[gantry_host_api::command::Barrier],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.barriers(list, barriers)
        }
        fn copy_buffer(
            &self,
            list: gantry_host_api::CommandListId,
            copy: &gantry_host_api::command::BufferCopy,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.copy_buffer(list, copy)
        }
        fn copy_texture(
            &self,
            list: gantry_host_api::CommandListId,
            copy: &gantry_host_api::command::TextureCopy,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.copy_texture(list, copy)
        }
        fn copy_buffer_to_texture(
            &self,
            list: gantry_host_api::CommandListId,
            copy: &gantry_host_api::command::BufferTextureCopy,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.copy_buffer_to_texture(list, copy)
        }
        fn copy_texture_to_buffer(
            &self,
            list: gantry_host_api::CommandListId,
            copy: &gantry_host_api::command::BufferTextureCopy,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.copy_texture_to_buffer(list, copy)
        }
        fn clear_render_target(
            &self,
            list: gantry_host_api::CommandListId,
            view: gantry_host_api::TextureViewId,
            color: [f32; 4],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.clear_render_target(list, view, color)
        }
        fn clear_depth_stencil(
            &self,
            list: gantry_host_api::CommandListId,
            view: gantry_host_api::TextureViewId,
            depth: f32,
            stencil: u8,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.clear_depth_stencil(list, view, depth, stencil)
        }
        fn begin_render_pass(
            &self,
            list: gantry_host_api::CommandListId,
            desc: &gantry_host_api::command::RenderPassDesc<'_>,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.begin_render_pass(list, desc)
        }
        fn end_render_pass(
            &self,
            list: gantry_host_api::CommandListId,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.end_render_pass(list)
        }
        fn set_viewports(
            &self,
            list: gantry_host_api::CommandListId,
            viewports: &[gantry_host_api::command::Viewport],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_viewports(list, viewports)
        }
        fn set_scissors(
            &self,
            list: gantry_host_api::CommandListId,
            scissors: &[gantry_host_api::command::ScissorRect],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_scissors(list, scissors)
        }
        fn bind_graphics_pipeline(
            &self,
            list: gantry_host_api::CommandListId,
            pipeline: gantry_host_api::GraphicsPipelineId,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.bind_graphics_pipeline(list, pipeline)
        }
        fn bind_compute_pipeline(
            &self,
            list: gantry_host_api::CommandListId,
            pipeline: gantry_host_api::ComputePipelineId,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.bind_compute_pipeline(list, pipeline)
        }
        fn set_root_constants(
            &self,
            list: gantry_host_api::CommandListId,
            constants: gantry_host_api::command::RootConstants<'_>,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_root_constants(list, constants)
        }
        fn set_root_descriptor(
            &self,
            list: gantry_host_api::CommandListId,
            descriptor: gantry_host_api::command::RootDescriptor,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_root_descriptor(list, descriptor)
        }
        fn set_descriptor_table(
            &self,
            list: gantry_host_api::CommandListId,
            table: gantry_host_api::command::DescriptorTable<'_>,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_descriptor_table(list, table)
        }
        fn set_vertex_buffers(
            &self,
            list: gantry_host_api::CommandListId,
            first_slot: u32,
            views: &[gantry_host_api::command::VertexBufferView],
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_vertex_buffers(list, first_slot, views)
        }
        fn set_index_buffer(
            &self,
            list: gantry_host_api::CommandListId,
            view: gantry_host_api::command::IndexBufferView,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.set_index_buffer(list, view)
        }
        fn draw(
            &self,
            list: gantry_host_api::CommandListId,
            args: gantry_host_api::command::DrawArgs,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.draw(list, args)
        }
        fn draw_indexed(
            &self,
            list: gantry_host_api::CommandListId,
            args: gantry_host_api::command::DrawIndexedArgs,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.draw_indexed(list, args)
        }
        fn dispatch(
            &self,
            list: gantry_host_api::CommandListId,
            args: gantry_host_api::command::DispatchArgs,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.dispatch(list, args)
        }
        fn create_fence(
            &self,
            initial_value: u64,
        ) -> gantry_host_api::GpuResult<gantry_host_api::FenceId> {
            self.inner.create_fence(initial_value)
        }
        fn destroy_fence(&self, fence: gantry_host_api::FenceId) {
            self.inner.destroy_fence(fence);
        }
        fn fence_value(&self, fence: gantry_host_api::FenceId) -> gantry_host_api::GpuResult<u64> {
            self.inner.fence_value(fence)
        }
        fn submit(
            &self,
            desc: &gantry_host_api::command::SubmitDesc<'_>,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.submit(desc)
        }
        fn wait_fence(
            &self,
            fence: gantry_host_api::FenceId,
            value: u64,
            timeout_ns: Option<u64>,
        ) -> gantry_host_api::GpuResult<()> {
            self.inner.wait_fence(fence, value, timeout_ns)
        }
        fn wait_idle(&self) -> gantry_host_api::GpuResult<()> {
            self.wait_idle_calls.fetch_add(1, Ordering::Relaxed);
            self.events.lock().unwrap().push("wait_idle");
            self.inner.wait_idle()
        }
        fn create_swapchain(
            &self,
            desc: &gantry_host_api::swapchain::SwapchainDesc,
        ) -> gantry_host_api::GpuResult<gantry_host_api::SwapchainId> {
            self.inner.create_swapchain(desc)
        }
        fn destroy_swapchain(&self, swapchain: gantry_host_api::SwapchainId) {
            self.events.lock().unwrap().push("destroy_swapchain");
            self.inner.destroy_swapchain(swapchain);
        }
        fn swapchain_info(
            &self,
            swapchain: gantry_host_api::SwapchainId,
        ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
            self.inner.swapchain_info(swapchain)
        }
        fn acquire_next_image(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            timeout_ns: Option<u64>,
        ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::AcquiredImage> {
            self.inner.acquire_next_image(swapchain, timeout_ns)
        }
        fn present(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            image: gantry_host_api::swapchain::AcquiredImage,
        ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::PresentResult> {
            self.inner.present(swapchain, image)
        }
        fn resize_swapchain(
            &self,
            swapchain: gantry_host_api::SwapchainId,
            width: u32,
            height: u32,
        ) -> gantry_host_api::GpuResult<gantry_host_api::swapchain::SwapchainInfo> {
            self.inner.resize_swapchain(swapchain, width, height)
        }
    }

    fn build_test_pe_image(
        image_base: u64,
        is_dll: bool,
        text_code: &[u8],
        exports: &[&str],
        imports: &[(&str, &[&str])],
        delay_imports: &[(&str, &[&str])],
    ) -> Vec<u8> {
        use nyxia_hle::pe::{IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT, IMAGE_DIRECTORY_ENTRY_EXPORT};

        const TEXT_RVA: u32 = 0x1000;
        const RDATA_RVA: u32 = 0x2000;
        const SEC_SIZE: u32 = 0x1000;
        const TEXT_RAW: usize = 0x200;
        const RDATA_RAW: usize = 0x1200;
        const IMAGE_SIZE: u32 = 0x3000;

        let mut pe = vec![0u8; RDATA_RAW + SEC_SIZE as usize];
        pe[0..2].copy_from_slice(b"MZ");
        let pe_off = 0x80usize;
        pe[0x3C..0x40].copy_from_slice(&(pe_off as u32).to_le_bytes());
        pe[pe_off..pe_off + 4].copy_from_slice(b"PE\0\0");

        let coff = pe_off + 4;
        pe[coff..coff + 2].copy_from_slice(&IMAGE_FILE_MACHINE_AMD64.to_le_bytes());
        pe[coff + 2..coff + 4].copy_from_slice(&2u16.to_le_bytes());
        pe[coff + 16..coff + 18].copy_from_slice(&240u16.to_le_bytes());
        let chars: u16 = if is_dll { 0x2022 } else { 0x0022 };
        pe[coff + 18..coff + 20].copy_from_slice(&chars.to_le_bytes());

        let opt = coff + 20;
        pe[opt..opt + 2].copy_from_slice(&IMAGE_NT_OPTIONAL_HDR64_MAGIC.to_le_bytes());
        pe[opt + 16..opt + 20].copy_from_slice(&TEXT_RVA.to_le_bytes());
        pe[opt + 24..opt + 32].copy_from_slice(&image_base.to_le_bytes());
        pe[opt + 32..opt + 36].copy_from_slice(&0x1000u32.to_le_bytes());
        pe[opt + 36..opt + 40].copy_from_slice(&0x200u32.to_le_bytes());
        pe[opt + 56..opt + 60].copy_from_slice(&IMAGE_SIZE.to_le_bytes());
        pe[opt + 60..opt + 64].copy_from_slice(&0x200u32.to_le_bytes());
        pe[opt + 68..opt + 70].copy_from_slice(&3u16.to_le_bytes());
        pe[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes());

        let sec = opt + 240;
        let write_sec =
            |buf: &mut [u8], idx: usize, name: &[u8; 8], rva: u32, roff: u32, ch: u32| {
                let off = sec + idx * 40;
                buf[off..off + 8].copy_from_slice(name);
                buf[off + 8..off + 12].copy_from_slice(&SEC_SIZE.to_le_bytes());
                buf[off + 12..off + 16].copy_from_slice(&rva.to_le_bytes());
                buf[off + 16..off + 20].copy_from_slice(&SEC_SIZE.to_le_bytes());
                buf[off + 20..off + 24].copy_from_slice(&roff.to_le_bytes());
                buf[off + 36..off + 40].copy_from_slice(&ch.to_le_bytes());
            };
        write_sec(
            &mut pe,
            0,
            b".text\0\0\0",
            TEXT_RVA,
            TEXT_RAW as u32,
            IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ,
        );
        write_sec(
            &mut pe,
            1,
            b".rdata\0\0",
            RDATA_RVA,
            RDATA_RAW as u32,
            IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE,
        );

        assert!(text_code.len() <= SEC_SIZE as usize);
        pe[TEXT_RAW..TEXT_RAW + text_code.len()].copy_from_slice(text_code);

        let rdata = &mut pe[RDATA_RAW..RDATA_RAW + SEC_SIZE as usize];
        let mut cur = 0usize;
        let align = |c: &mut usize, a: usize| {
            *c = (*c + a - 1) & !(a - 1);
        };
        let push_bytes = |buf: &mut [u8], c: &mut usize, data: &[u8]| -> u32 {
            let start = *c;
            buf[start..start + data.len()].copy_from_slice(data);
            *c += data.len();
            RDATA_RVA + start as u32
        };

        let dd = opt + 112;
        let mut export_dir_spec = None;
        if !exports.is_empty() {
            let dir_off = cur;
            cur += 40;
            let count = exports.len();
            let eat_off = cur;
            cur += count * 4;
            let ent_off = cur;
            cur += count * 4;
            let eot_off = cur;
            cur += count * 2;
            align(&mut cur, 4);
            let dll_name_rva = push_bytes(rdata, &mut cur, b"synthetic.dll\0");
            for (i, name) in exports.iter().enumerate() {
                let mut bytes = name.as_bytes().to_vec();
                bytes.push(0);
                let name_rva = push_bytes(rdata, &mut cur, &bytes);
                rdata[eat_off + i * 4..eat_off + i * 4 + 4]
                    .copy_from_slice(&TEXT_RVA.to_le_bytes());
                rdata[ent_off + i * 4..ent_off + i * 4 + 4]
                    .copy_from_slice(&name_rva.to_le_bytes());
                rdata[eot_off + i * 2..eot_off + i * 2 + 2]
                    .copy_from_slice(&(i as u16).to_le_bytes());
            }
            rdata[dir_off + 12..dir_off + 16].copy_from_slice(&dll_name_rva.to_le_bytes());
            rdata[dir_off + 16..dir_off + 20].copy_from_slice(&1u32.to_le_bytes());
            rdata[dir_off + 20..dir_off + 24].copy_from_slice(&(count as u32).to_le_bytes());
            rdata[dir_off + 24..dir_off + 28].copy_from_slice(&(count as u32).to_le_bytes());
            rdata[dir_off + 28..dir_off + 32]
                .copy_from_slice(&(RDATA_RVA + eat_off as u32).to_le_bytes());
            rdata[dir_off + 32..dir_off + 36]
                .copy_from_slice(&(RDATA_RVA + ent_off as u32).to_le_bytes());
            rdata[dir_off + 36..dir_off + 40]
                .copy_from_slice(&(RDATA_RVA + eot_off as u32).to_le_bytes());
            export_dir_spec = Some((RDATA_RVA + dir_off as u32, (cur - dir_off) as u32));
        }

        let mut import_dir_spec = None;
        if !imports.is_empty() {
            align(&mut cur, 4);
            let dir_off = cur;
            cur += (imports.len() + 1) * 20;
            for (idx, (dll, syms)) in imports.iter().enumerate() {
                let mut dll_bytes = dll.as_bytes().to_vec();
                dll_bytes.push(0);
                let dll_name_rva = push_bytes(rdata, &mut cur, &dll_bytes);
                align(&mut cur, 8);
                let int_off = cur;
                cur += (syms.len() + 1) * 8;
                let iat_off = cur;
                cur += (syms.len() + 1) * 8;
                for (si, sym) in syms.iter().enumerate() {
                    align(&mut cur, 2);
                    let hn_rva = RDATA_RVA + cur as u32;
                    rdata[cur..cur + 2].copy_from_slice(&0u16.to_le_bytes());
                    cur += 2;
                    rdata[cur..cur + sym.len()].copy_from_slice(sym.as_bytes());
                    cur += sym.len();
                    rdata[cur] = 0;
                    cur += 1;
                    rdata[int_off + si * 8..int_off + si * 8 + 8]
                        .copy_from_slice(&u64::from(hn_rva).to_le_bytes());
                    rdata[iat_off + si * 8..iat_off + si * 8 + 8]
                        .copy_from_slice(&u64::from(hn_rva).to_le_bytes());
                }
                let d = dir_off + idx * 20;
                rdata[d..d + 4].copy_from_slice(&(RDATA_RVA + int_off as u32).to_le_bytes());
                rdata[d + 12..d + 16].copy_from_slice(&dll_name_rva.to_le_bytes());
                rdata[d + 16..d + 20].copy_from_slice(&(RDATA_RVA + iat_off as u32).to_le_bytes());
            }
            import_dir_spec = Some((
                RDATA_RVA + dir_off as u32,
                ((imports.len() + 1) * 20) as u32,
            ));
        }

        let mut delay_dir_spec = None;
        if !delay_imports.is_empty() {
            align(&mut cur, 4);
            let dir_off = cur;
            cur += (delay_imports.len() + 1) * 32;
            for (idx, (dll, syms)) in delay_imports.iter().enumerate() {
                let mut dll_bytes = dll.as_bytes().to_vec();
                dll_bytes.push(0);
                let dll_name_rva = push_bytes(rdata, &mut cur, &dll_bytes);
                align(&mut cur, 8);
                let hmod_rva = RDATA_RVA + cur as u32;
                cur += 8;
                let int_off = cur;
                cur += (syms.len() + 1) * 8;
                let iat_off = cur;
                cur += (syms.len() + 1) * 8;
                for (si, sym) in syms.iter().enumerate() {
                    align(&mut cur, 2);
                    let hn_rva = RDATA_RVA + cur as u32;
                    rdata[cur..cur + 2].copy_from_slice(&0u16.to_le_bytes());
                    cur += 2;
                    rdata[cur..cur + sym.len()].copy_from_slice(sym.as_bytes());
                    cur += sym.len();
                    rdata[cur] = 0;
                    cur += 1;
                    rdata[int_off + si * 8..int_off + si * 8 + 8]
                        .copy_from_slice(&u64::from(hn_rva).to_le_bytes());
                    rdata[iat_off + si * 8..iat_off + si * 8 + 8]
                        .copy_from_slice(&u64::from(hn_rva).to_le_bytes());
                }
                let d = dir_off + idx * 32;
                rdata[d..d + 4].copy_from_slice(&1u32.to_le_bytes()); // RVA-based
                rdata[d + 4..d + 8].copy_from_slice(&dll_name_rva.to_le_bytes());
                rdata[d + 8..d + 12].copy_from_slice(&hmod_rva.to_le_bytes());
                rdata[d + 12..d + 16].copy_from_slice(&(RDATA_RVA + iat_off as u32).to_le_bytes());
                rdata[d + 16..d + 20].copy_from_slice(&(RDATA_RVA + int_off as u32).to_le_bytes());
            }
            delay_dir_spec = Some((
                RDATA_RVA + dir_off as u32,
                ((delay_imports.len() + 1) * 32) as u32,
            ));
        }

        if let Some((rva, size)) = export_dir_spec {
            let off = dd + IMAGE_DIRECTORY_ENTRY_EXPORT * 8;
            pe[off..off + 4].copy_from_slice(&rva.to_le_bytes());
            pe[off + 4..off + 8].copy_from_slice(&size.to_le_bytes());
        }
        if let Some((rva, size)) = import_dir_spec {
            let off = dd + IMAGE_DIRECTORY_ENTRY_IMPORT * 8;
            pe[off..off + 4].copy_from_slice(&rva.to_le_bytes());
            pe[off + 4..off + 8].copy_from_slice(&size.to_le_bytes());
        }
        if let Some((rva, size)) = delay_dir_spec {
            let off = dd + IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT * 8;
            pe[off..off + 4].copy_from_slice(&rva.to_le_bytes());
            pe[off + 4..off + 8].copy_from_slice(&size.to_le_bytes());
        }
        assert!(cur <= SEC_SIZE as usize);
        pe
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn fault_transitions_to_failed_skips_detach_and_quiesces_host() {
        use std::sync::atomic::AtomicU32;

        static ATTACH_COUNT: AtomicU32 = AtomicU32::new(0);
        static DETACH_COUNT: AtomicU32 = AtomicU32::new(0);
        ATTACH_COUNT.store(0, Ordering::SeqCst);
        DETACH_COUNT.store(0, Ordering::SeqCst);

        let attach_ptr = (&raw const ATTACH_COUNT) as u64;
        let detach_ptr = (&raw const DETACH_COUNT) as u64;
        let mut dll_code = Vec::new();
        dll_code.extend_from_slice(&[0x83, 0xFA, 0x01, 0x75, 0x10, 0x48, 0xB8]); // cmp edx, 1; jne +16; mov rax, attach_ptr
        dll_code.extend_from_slice(&attach_ptr.to_le_bytes());
        dll_code.extend_from_slice(&[0xF0, 0x83, 0x00, 0x01, 0xEB, 0x12]); // lock add [rax], 1; jmp +18
        dll_code.extend_from_slice(&[0x85, 0xD2, 0x75, 0x0E, 0x48, 0xB8]); // test edx, edx; jne +14; mov rax, detach_ptr
        dll_code.extend_from_slice(&detach_ptr.to_le_bytes());
        dll_code.extend_from_slice(&[0xF0, 0x83, 0x00, 0x01]); // lock add [rax], 1
        dll_code.extend_from_slice(&[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3]); // mov eax, 1; ret

        let dll = build_test_pe_image(
            0x0000_0002_3010_0000,
            true,
            &dll_code,
            &["fault_noop"],
            &[],
            &[],
        );
        // Leaf INT 3 so Win64 unwind reaches the fault-catching landing pad cleanly.
        let exe = build_test_pe_image(
            0x0000_0002_3000_0000,
            false,
            &[0xCC, 0xC3],
            &[],
            &[("fault_dep.dll", &["fault_noop"])],
            &[],
        );

        let tmp = TempDir::new("rt-fault").unwrap();
        let src_dir = tmp.path().join("src");
        fs::create_dir_all(&src_dir).unwrap();
        fs::write(src_dir.join("fault_dep.dll"), dll).unwrap();
        fs::write(src_dir.join("fault_app.exe"), exe).unwrap();
        let szvd_path = tmp.path().join("fault.szvd");
        SzvdWriter::pack_dir(&src_dir, &szvd_path, SzvdOptions::default()).unwrap();

        let (mock_host, wait_idle_calls, dropped) = CountingMockHost::create();
        let frame_sink = Arc::new(FrameSink::new());
        let input_target = Arc::new(Mutex::new(None));
        let logs = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::new(Mutex::new(RuntimeState::Starting));
        let val_errs = Arc::new(AtomicUsize::new(0));
        let frame_cap = Arc::new(AtomicU8::new(frame_cap_to_u8(FrameCapMode::Uncapped)));
        let session_host_slot = Arc::new(Mutex::new(None));

        let sink_bg = Arc::clone(&frame_sink);
        let input_bg = Arc::clone(&input_target);
        let logs_bg = Arc::clone(&logs);
        let state_bg = Arc::clone(&state);
        let val_bg = Arc::clone(&val_errs);
        let cap_bg = Arc::clone(&frame_cap);
        let slot_bg = Arc::clone(&session_host_slot);

        std::thread::Builder::new()
            .name("nyxia-rt-fault-test".to_string())
            .stack_size(8 * 1024 * 1024)
            .spawn(move || {
                ensure_guest_stack_guarantee();
                run_session_with_host(
                    Some(szvd_path),
                    mock_host,
                    sink_bg,
                    input_bg,
                    logs_bg,
                    state_bg,
                    val_bg,
                    cap_bg,
                    slot_bg,
                );
            })
            .unwrap()
            .join()
            .unwrap();

        assert_eq!(ATTACH_COUNT.load(Ordering::SeqCst), 1);
        assert_eq!(DETACH_COUNT.load(Ordering::SeqCst), 0);

        let st = state.lock().unwrap().clone();
        match st {
            RuntimeState::Failed(msg) => {
                assert!(msg.contains("EXCEPTION_BREAKPOINT"), "{msg}");
                assert!(msg.contains("rva="), "{msg}");
                assert!(!msg.contains("0x0000"), "{msg}");
            }
            other => panic!("expected RuntimeState::Failed, got {other:?}"),
        }
        assert!(frame_sink.is_stop_requested());
        assert!(session_host_slot.lock().unwrap().is_none());
        assert_eq!(wait_idle_calls.load(Ordering::Relaxed), 1);
        assert!(dropped.load(Ordering::Acquire));
    }

    #[test]
    fn launch_session_stop_revokes_session_host_without_blocking() {
        let (mock_host, wait_idle_calls, dropped) = CountingMockHost::create();
        let session_host = Arc::new(SessionHostGpu::new(mock_host));
        let frame_sink = Arc::new(FrameSink::new());
        let state = Arc::new(Mutex::new(RuntimeState::Running {
            adapter_name: "Synthetic Mock Adapter".to_string(),
        }));
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let sink_worker = Arc::clone(&frame_sink);
        let join_handle = std::thread::spawn(move || {
            let _ = started_tx.send(());
            while !sink_worker.is_stop_requested() {
                let _ = sink_worker.wait_for_frame(999, Duration::from_millis(50));
            }
        });
        started_rx.recv_timeout(Duration::from_secs(2)).unwrap();

        let slot = Arc::new(Mutex::new(Some(Arc::clone(&session_host))));
        let mut session = LaunchSession {
            title_name: "Synthetic Stop Test".to_string(),
            frame_sink: Arc::clone(&frame_sink),
            input_target: Arc::new(Mutex::new(None)),
            logs: Arc::new(Mutex::new(Vec::new())),
            state: Arc::clone(&state),
            validation_errors: Arc::new(AtomicUsize::new(0)),
            frame_cap: Arc::new(AtomicU8::new(frame_cap_to_u8(FrameCapMode::Fps60))),
            demo3d_settings: None,
            bench_settings: None,
            bench_paused: None,
            audio_muted: Arc::new(AtomicBool::new(false)),
            audio_volume: Arc::new(AtomicU32::new(1.0f32.to_bits())),
            session_host: Arc::clone(&slot),
            shader_cache: Arc::new(Mutex::new(None)),
            cache_savers: CacheSaverSlots::new(),
            telemetry: Arc::new(Mutex::new(LaunchSessionTelemetry::default())),
            native_presenter: Arc::new(Mutex::new(None)),
            native_presenter_dropped: Arc::new(AtomicBool::new(true)),
            native_presenter_attached: Arc::new(AtomicBool::new(false)),
            native_present_fallback: Arc::new(Mutex::new(None)),
            native_teardown_done: Arc::new(AtomicBool::new(false)),
            stop_initiated: AtomicBool::new(false),
            session_started_at: Instant::now(),
            audio_stream: None,
            join_handle: Some(join_handle),
        };

        let start = Instant::now();
        session.stop();
        assert!(start.elapsed() < Duration::from_secs(1));
        assert!(session_host.is_revoked());
        assert_eq!(wait_idle_calls.load(Ordering::Relaxed), 0);
        assert!(dropped.load(Ordering::Acquire));
        assert!(slot.lock().unwrap().is_none());
        assert!(frame_sink.is_stop_requested());
        assert_eq!(*state.lock().unwrap(), RuntimeState::Stopped);
    }

    #[test]
    fn launch_session_audio_volume_mute_and_pause_helpers() {
        let frame_sink = Arc::new(FrameSink::new());
        let session_host = Arc::new(Mutex::new(None));
        let session = LaunchSession {
            title_name: "Helper Test".to_string(),
            frame_sink,
            input_target: Arc::new(Mutex::new(None)),
            logs: Arc::new(Mutex::new(Vec::new())),
            state: Arc::new(Mutex::new(RuntimeState::Stopped)),
            validation_errors: Arc::new(AtomicUsize::new(0)),
            frame_cap: Arc::new(AtomicU8::new(frame_cap_to_u8(FrameCapMode::Fps60))),
            demo3d_settings: None,
            bench_settings: None,
            bench_paused: None,
            audio_muted: Arc::new(AtomicBool::new(false)),
            audio_volume: Arc::new(AtomicU32::new(1.0f32.to_bits())),
            session_host,
            shader_cache: Arc::new(Mutex::new(None)),
            cache_savers: CacheSaverSlots::new(),
            telemetry: Arc::new(Mutex::new(LaunchSessionTelemetry::default())),
            native_presenter: Arc::new(Mutex::new(None)),
            native_presenter_dropped: Arc::new(AtomicBool::new(true)),
            native_presenter_attached: Arc::new(AtomicBool::new(false)),
            native_present_fallback: Arc::new(Mutex::new(None)),
            native_teardown_done: Arc::new(AtomicBool::new(false)),
            stop_initiated: AtomicBool::new(false),
            session_started_at: Instant::now(),
            audio_stream: None,
            join_handle: None,
        };

        assert!(!session.is_audio_muted());
        session.set_audio_muted(true);
        assert!(session.is_audio_muted());

        assert!((session.audio_volume() - 1.0).abs() < 1e-6);
        session.set_audio_volume(0.35);
        assert!((session.audio_volume() - 0.35).abs() < 1e-6);
        session.set_audio_volume(f32::NAN);
        assert!((session.audio_volume() - 1.0).abs() < 1e-6);
        session.set_audio_volume(-1.0);
        assert_eq!(session.audio_volume(), 0.0);
        session.set_audio_volume(2.0);
        assert_eq!(session.audio_volume(), 1.0);

        // Live guest sessions without `bench_paused` must report pause unsupported.
        assert!(!session.can_pause());
        assert!(!session.is_paused());
        assert!(!session.set_paused(true));
    }

    #[test]
    fn subdir_config_and_sibling_vfs_dll_pass_import_precheck() {
        let tmp = TempDir::new("rt-subdir-precheck").unwrap();
        let bin_dir = tmp.path().join("Content").join("Bin");
        fs::create_dir_all(&bin_dir).unwrap();
        let config_xml = concat!(
            "<Game><ExecutableList>\n",
            "  <!-- <Executable Name=\"Bin\\ignored.exe\"/> -->\n",
            "  <Executable Name=\"Bin\\app.exe\"/>\n",
            "</ExecutableList></Game>\n",
        );
        fs::write(
            tmp.path().join("Content").join("MicrosoftGame.config"),
            config_xml,
        )
        .unwrap();

        let app_bytes = build_test_pe_image(
            0x0000_0002_4000_0000,
            false,
            &[0x31, 0xC0, 0xC3],
            &[],
            &[("sibling.dll", &["sibling_fn"])],
            &[("optional_missing.dll", &["optional_fn"])],
        );
        let sibling_ok = build_test_pe_image(
            0x0000_0002_4010_0000,
            true,
            &[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3],
            &["sibling_fn"],
            &[],
            &[],
        );
        fs::write(bin_dir.join("app.exe"), &app_bytes).unwrap();
        fs::write(bin_dir.join("sibling.dll"), sibling_ok).unwrap();

        let registry = crate::boot_cli::build_full_hle_registry();
        let logs = Mutex::new(Vec::new());
        let vfs = LooseDirVfs::open(tmp.path()).unwrap();
        let resolved = resolve_guest_executable(&vfs, None).unwrap();
        assert_eq!(resolved, "Content/Bin/app.exe");
        let diag =
            inspect_unresolved_imports(&resolved, &app_bytes, &registry, &vfs, &logs).unwrap();
        assert!(diag.is_none(), "expected ready plan, got {diag:?}");
        assert!(
            logs.lock()
                .unwrap()
                .iter()
                .any(|line| line.contains("delay-load")),
            "expected non-fatal delay-load note in logs"
        );

        // Sub-case: sibling DLL exists in VFS but omits the eagerly imported symbol.
        let sibling_missing_export = build_test_pe_image(
            0x0000_0002_4010_0000,
            true,
            &[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3],
            &["other_fn"],
            &[],
            &[],
        );
        fs::write(bin_dir.join("sibling.dll"), sibling_missing_export).unwrap();
        let vfs_bad = LooseDirVfs::open(tmp.path()).unwrap();
        let diag_bad =
            inspect_unresolved_imports(&resolved, &app_bytes, &registry, &vfs_bad, &logs)
                .unwrap()
                .expect("missing sibling export must produce diagnostics");
        assert!(
            diag_bad
                .unresolved
                .iter()
                .any(|(dll, sym)| dll == "sibling.dll" && sym == "sibling_fn"),
            "{:?}",
            diag_bad.unresolved
        );

        // Sub-case: sibling DLL exports the symbol but transitively imports a missing DLL.
        let sibling_bad_dep = build_test_pe_image(
            0x0000_0002_4010_0000,
            true,
            &[0xB8, 0x01, 0x00, 0x00, 0x00, 0xC3],
            &["sibling_fn"],
            &[("missing_leaf.dll", &["leaf_fn"])],
            &[],
        );
        fs::write(bin_dir.join("sibling.dll"), sibling_bad_dep).unwrap();
        let vfs_trans = LooseDirVfs::open(tmp.path()).unwrap();
        let diag_trans =
            inspect_unresolved_imports(&resolved, &app_bytes, &registry, &vfs_trans, &logs)
                .unwrap()
                .expect("missing transitive eager import must produce diagnostics");
        assert!(
            diag_trans
                .unresolved
                .iter()
                .any(|(dll, sym)| dll == "missing_leaf.dll (via sibling)" && sym == "leaf_fn"),
            "{:?}",
            diag_trans.unresolved
        );
    }

    #[test]
    fn homebrew_runs_via_run_session_with_host_and_quiesces() {
        let (mock_host, wait_idle_calls, dropped) = CountingMockHost::create();
        let frame_sink = Arc::new(FrameSink::new());
        frame_sink.enable_first_frame_capture();
        let input_target = Arc::new(Mutex::new(None));
        let logs = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::new(Mutex::new(RuntimeState::Starting));
        let val_errs = Arc::new(AtomicUsize::new(0));
        let frame_cap = Arc::new(AtomicU8::new(frame_cap_to_u8(FrameCapMode::Uncapped)));
        let session_host_slot = Arc::new(Mutex::new(None));

        let sink_bg = Arc::clone(&frame_sink);
        let input_bg = Arc::clone(&input_target);
        let logs_bg = Arc::clone(&logs);
        let state_bg = Arc::clone(&state);
        let val_bg = Arc::clone(&val_errs);
        let cap_bg = Arc::clone(&frame_cap);
        let slot_bg = Arc::clone(&session_host_slot);

        let handle = std::thread::Builder::new()
            .name("nyxia-rt-hb-test".to_string())
            .stack_size(8 * 1024 * 1024)
            .spawn(move || {
                ensure_guest_stack_guarantee();
                run_session_with_host(
                    None, mock_host, sink_bg, input_bg, logs_bg, state_bg, val_bg, cap_bg, slot_bg,
                );
            })
            .unwrap();

        let frame = frame_sink
            .wait_for_frame(1, Duration::from_secs(5))
            .unwrap_or_else(|| {
                let st = state.lock().unwrap().clone();
                let log_dump = logs.lock().unwrap().join("\n");
                panic!("frame 0 from homebrew missing; state={st:?}\nlogs:\n{log_dump}");
            });
        assert_eq!(frame.width, DEMO_WIDTH);
        assert_eq!(frame.height, DEMO_HEIGHT);
        assert!(matches!(
            *state.lock().unwrap(),
            RuntimeState::Running { .. }
        ));
        frame_sink.request_stop();
        handle.join().unwrap();

        assert!(session_host_slot.lock().unwrap().is_none());
        assert_eq!(wait_idle_calls.load(Ordering::Relaxed), 1);
        assert!(dropped.load(Ordering::Acquire));
    }

    #[test]
    fn try_create_native_presenter_fails_closed_when_single_plane_swapchain_false() {
        let host = CountingMockHost::create_without_swapchain();
        let target = NativeWindowTarget {
            hwnd: 0x1234,
            hinstance: 0x5678,
            initial_width: 1280,
            initial_height: 720,
        };
        let err = try_create_native_presenter(host, target, FrameCapMode::Fps60)
            .err()
            .expect("host without single_plane_swapchain must fail closed");
        assert!(matches!(
            err,
            GpuError::Unsupported("single_plane_swapchain")
        ));
    }

    #[test]
    fn session_host_shutdown_guard_detaches_presenter_before_revoking_host() {
        let (raw_host, events) = CountingMockHost::create_with_swapchain();
        let session_host = Arc::new(SessionHostGpu::new(raw_host));
        let target = NativeWindowTarget {
            hwnd: 0x1000,
            hinstance: 0x2000,
            initial_width: 640,
            initial_height: 360,
        };
        let (presenter, mode) = try_create_native_presenter(
            Arc::clone(&session_host) as Arc<dyn HostGpu>,
            target,
            FrameCapMode::Fps60,
        )
        .expect("presenter created");
        assert_eq!(mode, PresentMode::Fifo);
        let frame_sink = Arc::new(FrameSink::new());
        frame_sink.set_native_presenter(Some(presenter));
        let attached = Arc::new(AtomicBool::new(true));
        let slot = Arc::new(Mutex::new(Some(Arc::clone(&session_host))));

        let mut guard = SessionHostShutdownGuard {
            host: Some(session_host),
            slot: Arc::clone(&slot),
            frame_sink: Some(Arc::clone(&frame_sink)),
            native_attached: Some(Arc::clone(&attached)),
            cache_savers: CacheSaverSlots::new(),
            telemetry: None,
            quiesce: true,
        };
        guard.shutdown_now(true);

        assert!(!attached.load(Ordering::Acquire));
        assert!(frame_sink.native_presenter().is_none());
        assert!(slot.lock().unwrap().is_none());
        let recorded = events.lock().unwrap().clone();
        // `NativeSwapchainPresenter::drop` calls wait_idle + destroy_swapchain BEFORE
        // `SessionHostGpu::shutdown_quiesce(true)` calls its own wait_idle.
        assert_eq!(
            recorded,
            vec!["wait_idle", "destroy_swapchain", "wait_idle"]
        );
    }

    #[test]
    fn launch_session_stop_drops_native_presenter_before_host_revocation_and_signals_done() {
        let (raw_host, events) = CountingMockHost::create_with_swapchain();
        let session_host = Arc::new(SessionHostGpu::new(raw_host));
        let target = NativeWindowTarget {
            hwnd: 0x1000,
            hinstance: 0x2000,
            initial_width: 640,
            initial_height: 360,
        };
        let presenter_dropped = Arc::new(AtomicBool::new(false));
        let tracked_host: Arc<dyn HostGpu> = Arc::new(TrackedPresenterHost {
            inner: Arc::clone(&session_host),
            dropped: Arc::clone(&presenter_dropped),
        });
        let (presenter, _) = try_create_native_presenter(tracked_host, target, FrameCapMode::Fps60)
            .expect("presenter created");
        // Hold a clone simulating an in-flight `Present` when `stop()` + `drop()` run.
        let in_flight_clone = Arc::clone(&presenter);
        let weak = Arc::downgrade(&presenter);
        let frame_sink = Arc::new(FrameSink::new());
        frame_sink.set_native_presenter(Some(presenter));

        let slot = Arc::new(Mutex::new(Some(Arc::clone(&session_host))));
        let teardown_done = Arc::new(AtomicBool::new(false));
        let mut session = LaunchSession {
            title_name: "Native Stop Test".to_string(),
            frame_sink: Arc::clone(&frame_sink),
            input_target: Arc::new(Mutex::new(None)),
            logs: Arc::new(Mutex::new(Vec::new())),
            state: Arc::new(Mutex::new(RuntimeState::Running {
                adapter_name: "Mock".to_string(),
            })),
            validation_errors: Arc::new(AtomicUsize::new(0)),
            frame_cap: Arc::new(AtomicU8::new(frame_cap_to_u8(FrameCapMode::Fps60))),
            demo3d_settings: None,
            bench_settings: None,
            bench_paused: None,
            audio_muted: Arc::new(AtomicBool::new(false)),
            audio_volume: Arc::new(AtomicU32::new(1.0f32.to_bits())),
            session_host: Arc::clone(&slot),
            shader_cache: Arc::new(Mutex::new(None)),
            cache_savers: CacheSaverSlots::new(),
            telemetry: Arc::new(Mutex::new(LaunchSessionTelemetry::default())),
            native_presenter: Arc::new(Mutex::new(Some(weak))),
            native_presenter_dropped: Arc::clone(&presenter_dropped),
            native_presenter_attached: Arc::new(AtomicBool::new(true)),
            native_present_fallback: Arc::new(Mutex::new(None)),
            native_teardown_done: Arc::clone(&teardown_done),
            stop_initiated: AtomicBool::new(false),
            session_started_at: Instant::now(),
            audio_stream: None,
            join_handle: None,
        };

        // Call stop() then immediately drop(session), mirroring `title_windows.remove(idx)`.
        session.stop();
        drop(session);

        // Second stop() from Drop must NOT flip teardown_done while the reaper is still waiting
        // for the in-flight Present clone to drop.
        std::thread::sleep(Duration::from_millis(20));
        assert!(!teardown_done.load(Ordering::Acquire));
        assert!(!session_host.is_revoked());
        assert!(frame_sink.native_presenter().is_none());

        drop(in_flight_clone);
        let deadline = Instant::now() + Duration::from_secs(2);
        while !teardown_done.load(Ordering::Acquire) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(2));
        }

        assert!(teardown_done.load(Ordering::Acquire));
        assert!(session_host.is_revoked());
        assert!(frame_sink.native_presenter().is_none());
        assert!(slot.lock().unwrap().is_none());
        assert_eq!(
            events.lock().unwrap().clone(),
            vec!["wait_idle", "destroy_swapchain"]
        );
    }

    #[test]
    fn launch_session_stop_flushes_caches_once_when_worker_stays_blocked() {
        let tmp = TempDir::new("rt-stop-cache-flush").unwrap();
        let pipeline_path = tmp.path().join("vk_pipeline_cache.bin");
        let shader_path = tmp.path().join("vk_pipeline_cache.spvcache");

        let (mock_host, wait_idle_calls, _dropped) = CountingMockHost::create();
        let session_host = Arc::new(SessionHostGpu::new(mock_host));
        let slot = Arc::new(Mutex::new(Some(Arc::clone(&session_host))));
        let frame_sink = Arc::new(FrameSink::new());
        let state = Arc::new(Mutex::new(RuntimeState::Running {
            adapter_name: "Synthetic Mock Adapter".to_string(),
        }));
        let telemetry = Arc::new(Mutex::new(LaunchSessionTelemetry::default()));
        let cache_savers = CacheSaverSlots::new();

        // Populate a synthetic pipeline cache saver tracking fetch count.
        let pipeline_fetches = Arc::new(AtomicUsize::new(0));
        let pipeline_fetches_bg = Arc::clone(&pipeline_fetches);
        cache_savers.set_pipeline(PipelineCacheSaver::with_fetcher(
            pipeline_path.clone(),
            move || {
                pipeline_fetches_bg.fetch_add(1, Ordering::Relaxed);
                Ok(b"SYNTH_PIPELINE_CACHE".to_vec())
            },
            |_| {},
        ));

        // Populate a dirty synthetic shader cache saver with a long checkpoint interval so only
        // explicit teardown flush can persist it during this test.
        let (loaded, load_outcome) = nyxia_d3d12::ShaderCache::load_from_path(&shader_path);
        let shader_cache = Arc::new(loaded);
        let words: [u32; 5] = [nyxia_d3d12::SPIRV_MAGIC, 0x0001_0600, 0, 1, 0];
        let mut blob = Vec::with_capacity(words.len() * 4);
        for w in words {
            blob.extend_from_slice(&w.to_le_bytes());
        }
        shader_cache
            .get_or_compile_with_root_info(&blob, ShaderStage::Compute, None)
            .expect("compile synthetic spirv");
        cache_savers.set_shader(ShaderCacheSaver::with_checkpoint_interval(
            shader_path.clone(),
            Arc::clone(&shader_cache),
            load_outcome,
            Duration::from_secs(3600),
            |_| {},
        ));

        // Share the exact same `cache_savers` and `telemetry` with a shutdown guard representing
        // the live guest worker thread stack.
        let mut guard = SessionHostShutdownGuard {
            host: Some(Arc::clone(&session_host)),
            slot: Arc::clone(&slot),
            frame_sink: Some(Arc::clone(&frame_sink)),
            native_attached: None,
            cache_savers: Arc::clone(&cache_savers),
            telemetry: Some(Arc::clone(&telemetry)),
            quiesce: true,
        };

        // Worker thread ignores stop requests until explicitly released at the end of the test.
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let join_handle = std::thread::spawn(move || {
            let _ = started_tx.send(());
            let _ = release_rx.recv();
        });
        started_rx.recv_timeout(Duration::from_secs(2)).unwrap();

        let teardown_done = Arc::new(AtomicBool::new(false));
        let mut session = LaunchSession {
            title_name: "Blocked Worker Cache Flush Test".to_string(),
            frame_sink: Arc::clone(&frame_sink),
            input_target: Arc::new(Mutex::new(None)),
            logs: Arc::new(Mutex::new(Vec::new())),
            state: Arc::clone(&state),
            validation_errors: Arc::new(AtomicUsize::new(0)),
            frame_cap: Arc::new(AtomicU8::new(frame_cap_to_u8(FrameCapMode::Fps60))),
            demo3d_settings: None,
            bench_settings: None,
            bench_paused: None,
            audio_muted: Arc::new(AtomicBool::new(false)),
            audio_volume: Arc::new(AtomicU32::new(1.0f32.to_bits())),
            session_host: Arc::clone(&slot),
            shader_cache: Arc::new(Mutex::new(Some(Arc::clone(&shader_cache)))),
            cache_savers: Arc::clone(&cache_savers),
            telemetry: Arc::clone(&telemetry),
            native_presenter: Arc::new(Mutex::new(None)),
            native_presenter_dropped: Arc::new(AtomicBool::new(true)),
            native_presenter_attached: Arc::new(AtomicBool::new(false)),
            native_present_fallback: Arc::new(Mutex::new(None)),
            native_teardown_done: Arc::clone(&teardown_done),
            stop_initiated: AtomicBool::new(false),
            session_started_at: Instant::now(),
            audio_stream: None,
            join_handle: Some(join_handle),
        };

        let start = Instant::now();
        session.stop();
        assert!(start.elapsed() < Duration::from_secs(1));
        assert!(session_host.is_revoked());
        assert_eq!(wait_idle_calls.load(Ordering::Relaxed), 0);

        // Wait for the reaper thread itself to flush both caches while the worker stays blocked.
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            let ready = pipeline_fetches.load(Ordering::Acquire) == 1
                && session.telemetry_snapshot().shader_cache_summary.is_some();
            if ready {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            !teardown_done.load(Ordering::Acquire),
            "worker thread is still blocked so teardown_done must remain false"
        );
        assert_eq!(pipeline_fetches.load(Ordering::Acquire), 1);
        assert_eq!(fs::read(&pipeline_path).unwrap(), b"SYNTH_PIPELINE_CACHE");
        assert!(shader_path.exists());
        let summary = session
            .telemetry_snapshot()
            .shader_cache_summary
            .expect("shader_cache_summary must be populated by stop() flush");
        assert!(summary.saved);
        assert_eq!(summary.saved_entries, 1);
        assert!(summary.saved_bytes > 0);
        let shader_bytes_first = fs::read(&shader_path).unwrap();

        // Subsequent guard unwind and explicit flush must be complete no-ops.
        guard.shutdown_now(true);
        assert!(session.flush_caches(Duration::from_secs(1)));
        assert_eq!(pipeline_fetches.load(Ordering::Acquire), 1);
        assert_eq!(fs::read(&shader_path).unwrap(), shader_bytes_first);
        assert_eq!(
            session.telemetry_snapshot().shader_cache_summary,
            Some(summary)
        );

        // Release worker thread and confirm reaper finishes cleanly.
        let _ = release_tx.send(());
        assert!(session.wait_for_teardown(Duration::from_secs(2)));
    }

    #[test]
    fn cache_saver_slots_flush_and_wait_tracks_in_flight_save() {
        let tmp = TempDir::new("rt-cache-wait").unwrap();
        let pipeline_path = tmp.path().join("in_flight.bin");
        let slots = CacheSaverSlots::new();
        let fetches = Arc::new(AtomicUsize::new(0));
        let fetches_bg = Arc::clone(&fetches);
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();

        slots.set_pipeline(PipelineCacheSaver::with_fetcher(
            pipeline_path.clone(),
            move || {
                fetches_bg.fetch_add(1, Ordering::AcqRel);
                let _ = entered_tx.send(());
                let _ = release_rx.recv();
                Ok(b"IN_FLIGHT".to_vec())
            },
            |_| {},
        ));

        let slots_bg = Arc::clone(&slots);
        let flusher = std::thread::spawn(move || {
            slots_bg.flush(None);
        });
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();

        // Concurrent caller sees empty slot yet must wait boundedly for the active flush.
        assert!(!slots.flush_and_wait(None, Duration::from_millis(40)));
        assert!(!pipeline_path.exists());

        let _ = release_tx.send(());
        flusher.join().unwrap();
        assert!(slots.flush_and_wait(None, Duration::from_secs(2)));
        assert_eq!(fetches.load(Ordering::Acquire), 1);
        assert_eq!(fs::read(&pipeline_path).unwrap(), b"IN_FLIGHT");
    }
}
