use nyxia_hle::nyxia_guest_fn;
use std::cell::RefCell;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use crate::boot_summary::{BootFaultSummary, PipelineCacheSummary, VkPipelineFeedbackSummary};
use crate::native_surface::{NativePresentStatus, present_mode_label};
#[cfg(windows)]
use crate::pipeline_cache::current_exe_amd_pipeline_cache_warning;
use crate::pipeline_cache::{
    PipelineCacheInitInfo, PipelineCacheLoadOutcome, PipelineCacheSaver, ShaderCacheSaver,
    UsageJournalSaver, format_pipeline_cache_init_diagnostic, format_shader_cache_load_diagnostic,
    format_usage_journal_load_diagnostic, load_pipeline_cache_bytes_with_outcome,
    load_usage_journal, resolve_usage_journal_path,
};
use anyhow::{Context as AnyhowContext, Result, anyhow, ensure};
use gantry_host::context::{Context as GantryContext, validation_errors};
use gantry_host::vkhost::VkHost;
use gantry_host_api::{GpuError, HostGpu};
use nyxia_d3d12::{D3D12RuntimeContext, FrameSink, SessionHostGpu, d3d12_export_table};
use nyxia_hle::pe::{ImportSymbol, PeImage};
use nyxia_hle::{
    ExportRegistry, GuestEntryOutcome, KernelContext, LoadOptions, lookup_module_base_for_pc,
};
use nyxia_os::{HostClock, HostMemory, VirtualInput, default_clock, default_memory};
use nyxia_vfs::{LayeredVfs, LooseDirVfs, SzvdReader, TitleVfs};

use crate::save_slots::SaveSlotPaths;
use crate::upscale::FrameCapMode;

use super::cache::{CacheSaverSlots, SessionHostShutdownGuard};
use super::context::{
    NativePresentWiring, TempDir, TrackedPresenterHost, build_d3d12_runtime_context,
    try_create_native_presenter,
};
use super::homebrew::build_homebrew_szvd;
use super::launch::{
    LaunchSessionTelemetry, PeImportDiagnostics, RuntimeState, frame_cap_to_u8, push_log,
};

/// Extract the raw `VkInstance` handle (`u64`) from a Gantry [`VkHost`] without adding a direct
/// `ash` dependency to `nyxia-app`.
pub(crate) fn extract_raw_vk_instance(vk_host: &VkHost) -> u64 {
    let handle = vk_host.context().instance.handle();
    assert_eq!(
        std::mem::size_of_val(&handle),
        std::mem::size_of::<u64>(),
        "expected VkInstance handle to be 8 bytes"
    );
    // SAFETY: `handle` is an 8-byte `Copy` Vulkan dispatchable handle (`ash::vk::Instance`).
    unsafe { std::ptr::addr_of!(handle).cast::<u64>().read_unaligned() }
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
            clock.sleep_until_nanos(*next_deadline);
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

struct SessionHleTraceGuard {
    prev: bool,
    active: bool,
}

impl SessionHleTraceGuard {
    fn new(enabled: bool) -> Self {
        if enabled {
            nyxia_hle::clear_hle_trace();
            let prev = nyxia_hle::hle_trace_stderr_enabled();
            nyxia_hle::set_hle_trace_stderr(true);
            Self { prev, active: true }
        } else {
            Self {
                prev: false,
                active: false,
            }
        }
    }
}

impl Drop for SessionHleTraceGuard {
    fn drop(&mut self) {
        if self.active {
            nyxia_hle::set_hle_trace_stderr(self.prev);
        }
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
fn snapshot_veh_faults() -> BootFaultSummary {
    let (host_fault_logs, guest_faults, guest_breakpoints) =
        crate::boot_cli::snapshot_fault_counts();
    BootFaultSummary {
        host_fault_logs,
        guest_faults,
        guest_breakpoints,
    }
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
fn snapshot_veh_faults() -> BootFaultSummary {
    BootFaultSummary::default()
}

/// Merge two [`BootFaultSummary`] snapshots using element-wise maximum so neither live VEH
/// counts observed during a timeout/stall nor stored post-exit counts are ever lost.
#[must_use]
const fn merge_boot_fault_summaries(
    stored: BootFaultSummary,
    live: BootFaultSummary,
) -> BootFaultSummary {
    BootFaultSummary {
        host_fault_logs: if stored.host_fault_logs >= live.host_fault_logs {
            stored.host_fault_logs
        } else {
            live.host_fault_logs
        },
        guest_faults: if stored.guest_faults >= live.guest_faults {
            stored.guest_faults
        } else {
            live.guest_faults
        },
        guest_breakpoints: if stored.guest_breakpoints >= live.guest_breakpoints {
            stored.guest_breakpoints
        } else {
            live.guest_breakpoints
        },
    }
}

fn record_veh_faults_into(telemetry: &Mutex<LaunchSessionTelemetry>, live: BootFaultSummary) {
    let mut tel = telemetry.lock().unwrap_or_else(|p| p.into_inner());
    tel.faults = merge_boot_fault_summaries(tel.faults, live);
}

impl super::LaunchSession {
    /// Snapshot live process VEH fault counters (`0` on non-Windows x86-64 hosts).
    #[must_use]
    pub(crate) fn live_veh_faults_snapshot() -> BootFaultSummary {
        snapshot_veh_faults()
    }

    /// Element-wise maximum of two [`BootFaultSummary`] snapshots.
    #[must_use]
    pub(crate) const fn merge_veh_faults(
        stored: BootFaultSummary,
        live: BootFaultSummary,
    ) -> BootFaultSummary {
        merge_boot_fault_summaries(stored, live)
    }

    /// The memory ledger section, when `NYXIA_MEM_LEDGER=1` sampled this session.
    #[must_use]
    pub(crate) fn memory_ledger_summary(&self) -> Option<crate::boot_summary::MemoryLedgerSummary> {
        self.cache_savers.mem_ledger().summary()
    }

    /// Snapshot privacy-safe runtime telemetry, merging live VEH fault counts element-wise via
    /// `.max(...)` so timed-out or stalled `--launch` sessions never underreport faults.
    #[must_use]
    pub(crate) fn telemetry_snapshot_with_live_faults(&self) -> LaunchSessionTelemetry {
        self.telemetry_snapshot_merged_with(snapshot_veh_faults())
    }

    /// Merge stored session telemetry with an explicit live [`BootFaultSummary`] snapshot.
    #[must_use]
    pub(crate) fn telemetry_snapshot_merged_with(
        &self,
        live_faults: BootFaultSummary,
    ) -> LaunchSessionTelemetry {
        let mut snap = self.telemetry_snapshot();
        snap.faults = merge_boot_fault_summaries(snap.faults, live_faults);
        snap
    }
}

#[cfg(all(windows, target_arch = "x86_64"))]
pub(super) fn ensure_guest_stack_guarantee() {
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
pub(super) fn ensure_guest_stack_guarantee() {}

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
    let kernel_slot = Arc::new(Mutex::new(None));
    let shader_cache_slot = Arc::new(Mutex::new(None));
    let rebar_allocator_slot = Arc::new(Mutex::new(None));
    let cache_savers = CacheSaverSlots::new();
    let telemetry = Arc::new(Mutex::new(LaunchSessionTelemetry::default()));
    let presence_title = Arc::new(Mutex::new(None));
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
                false,
                None,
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
                kernel_slot,
                shader_cache_slot,
                rebar_allocator_slot,
                cache_savers,
                telemetry,
                presence_title,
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
pub(super) fn run_session_thread(
    title_path: Option<PathBuf>,
    entry_override: Option<String>,
    device: Option<usize>,
    validation: bool,
    trace_hle: bool,
    pipeline_cache_path: Option<PathBuf>,
    shader_cache_path: Option<PathBuf>,
    save_slot_paths: Option<SaveSlotPaths>,
    native_wiring: Option<NativePresentWiring>,
    frame_sink: Arc<FrameSink>,
    input_target: Arc<Mutex<Option<Arc<VirtualInput>>>>,
    logs: Arc<Mutex<Vec<String>>>,
    state: Arc<Mutex<RuntimeState>>,
    val_errs: Arc<AtomicUsize>,
    frame_cap: Arc<AtomicU8>,
    session_host_slot: Arc<Mutex<Option<Arc<SessionHostGpu>>>>,
    kernel_slot: Arc<Mutex<Option<Weak<KernelContext>>>>,
    shader_cache_slot: Arc<Mutex<Option<Arc<nyxia_d3d12::ShaderCache>>>>,
    rebar_allocator_slot: Arc<Mutex<Option<Weak<super::rebar::RebarGpuHeapAllocator>>>>,
    cache_savers: Arc<CacheSaverSlots>,
    telemetry: Arc<Mutex<LaunchSessionTelemetry>>,
    presence_title: Arc<Mutex<Option<String>>>,
) {
    let _hle_trace_guard = SessionHleTraceGuard::new(trace_hle);
    nyxia_d3d12::init_renderdoc_capture_hook();
    let logs_for_cache = Arc::clone(&logs);
    let logs_for_shader_cache = Arc::clone(&logs);
    let telemetry_for_pipeline = Arc::clone(&telemetry);
    let wiring_target = native_wiring.as_ref().map(|w| Arc::clone(&w.target));
    let wiring_fallback = native_wiring.as_ref().map(|w| Arc::clone(&w.fallback_slot));
    run_session_thread_with_init(
        title_path,
        entry_override,
        move || {
            let usage_path = resolve_usage_journal_path(pipeline_cache_path.as_deref());
            let (host_res, shader_loaded, usage_loaded) = std::thread::scope(|s| {
                let sc_handle = shader_cache_path
                    .as_deref()
                    .map(|sp| s.spawn(move || nyxia_d3d12::ShaderCache::load_from_path(sp)));
                // The usage journal is a tiny sibling file; load it beside the spvcache so it
                // never extends the critical path.
                let uj_handle = usage_path
                    .as_deref()
                    .map(|up| s.spawn(move || load_usage_journal(up)));
                let host_res = (|| -> Result<_> {
                    let requested_target = wiring_target
                        .as_ref()
                        .and_then(|slot| *slot.lock().unwrap_or_else(|p| p.into_inner()));
                    let (vk_ctx, active_hwnd) = match requested_target {
                        #[cfg(windows)]
                        Some(target) => {
                            match GantryContext::new(
                                validation,
                                device,
                                Some(target.to_gantry_window_target()),
                            ) {
                                Ok(ctx) => (ctx, target.hwnd),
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
                                    let fallback_ctx = GantryContext::new(validation, device, None)
                                        .map_err(|e| {
                                            anyhow!("Vulkan 1.3 initialization failed: {e}")
                                        })?;
                                    (fallback_ctx, 0)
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
                            let fallback_ctx = GantryContext::new(validation, device, None)
                                .map_err(|e| anyhow!("Vulkan 1.3 initialization failed: {e}"))?;
                            (fallback_ctx, 0)
                        }
                        None => {
                            let ctx = GantryContext::new(validation, device, None)
                                .map_err(|e| anyhow!("Vulkan 1.3 initialization failed: {e}"))?;
                            (ctx, 0)
                        }
                    };
                    if let Some(cache_path) = pipeline_cache_path {
                        let pc_started = Instant::now();
                        let (initial_bytes, load_outcome, load_warn) =
                            load_pipeline_cache_bytes_with_outcome(&cache_path);
                        if let Some(warn) = load_warn {
                            push_log(&logs_for_cache, format!("Pipeline cache warning: {warn}"));
                        }
                        let vk_host = Arc::new(
                            VkHost::with_pipeline_cache(vk_ctx, &initial_bytes)
                                .map_err(|e| anyhow!("Gantry VkHost creation failed: {e}"))?,
                        );
                        nyxia_d3d12::trace::record_vk_pipeline_cache_init_duration(
                            pc_started.elapsed(),
                        );
                        let renderdoc_target_guard = nyxia_d3d12::register_renderdoc_vulkan_target(
                            extract_raw_vk_instance(&vk_host),
                            active_hwnd,
                        );
                        let cache_init_status = vk_host.pipeline_cache_init_status();
                        let cache_summary =
                            PipelineCacheSummary::from_init_status(cache_init_status, load_outcome);
                        let cache_init_info = PipelineCacheInitInfo::from_summary(&cache_summary);
                        let diag = format_pipeline_cache_init_diagnostic(&cache_summary);
                        telemetry_for_pipeline
                            .lock()
                            .unwrap_or_else(|p| p.into_inner())
                            .pipeline_cache_summary = Some(cache_summary);
                        if std::env::var_os("NYXIA_TRACE").is_none() {
                            eprintln!("{diag}");
                        }
                        push_log(&logs_for_cache, diag);
                        #[cfg(windows)]
                        if let Some(warn) = current_exe_amd_pipeline_cache_warning(
                            vk_host.adapter_info().vendor_id,
                            initial_bytes.len(),
                        ) {
                            if std::env::var_os("NYXIA_TRACE").is_none() {
                                eprintln!("{warn}");
                            }
                            push_log(&logs_for_cache, warn);
                        }
                        let logs_for_saver = Arc::clone(&logs_for_cache);
                        let mut saver = PipelineCacheSaver::for_vk_host_with_warn(
                            cache_path,
                            Arc::clone(&vk_host),
                            move |msg| {
                                push_log(&logs_for_saver, format!("Pipeline cache warning: {msg}"));
                            },
                        );
                        saver.set_init_info(cache_init_info);
                        let logs_for_diag = Arc::clone(&logs_for_cache);
                        saver.set_diag_fn(move |line| {
                            if std::env::var_os("NYXIA_TRACE").is_none() {
                                eprintln!("{line}");
                            }
                            push_log(&logs_for_diag, line.to_string());
                        });
                        saver.start_checkpoints(Arc::clone(&vk_host));
                        Ok((
                            Arc::clone(&vk_host) as Arc<dyn HostGpu>,
                            Some(vk_host),
                            Some(saver),
                            Some(renderdoc_target_guard),
                        ))
                    } else {
                        let pc_started = Instant::now();
                        let vk_host = Arc::new(
                            VkHost::new(vk_ctx)
                                .map_err(|e| anyhow!("Gantry VkHost creation failed: {e}"))?,
                        );
                        nyxia_d3d12::trace::record_vk_pipeline_cache_init_duration(
                            pc_started.elapsed(),
                        );
                        let renderdoc_target_guard = nyxia_d3d12::register_renderdoc_vulkan_target(
                            extract_raw_vk_instance(&vk_host),
                            active_hwnd,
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
                        Ok((
                            Arc::clone(&vk_host) as Arc<dyn HostGpu>,
                            Some(vk_host),
                            None,
                            Some(renderdoc_target_guard),
                        ))
                    }
                })();
                let shader_loaded = sc_handle.map(|h| {
                    h.join().unwrap_or_else(|_| {
                        (
                            nyxia_d3d12::ShaderCache::new(),
                            nyxia_d3d12::ShaderDiskCacheLoadOutcome {
                                status: nyxia_d3d12::ShaderDiskCacheLoadStatus::ReadFailed,
                                loaded_compiled: 0,
                                loaded_exceeded_budget: 0,
                                loaded_failed: 0,
                                loaded_by_bucket: [0; nyxia_d3d12::TRANSLATOR_BUCKET_COUNT],
                                dropped_by_bucket: [0; nyxia_d3d12::TRANSLATOR_BUCKET_COUNT],
                                file_bytes: 0,
                            },
                        )
                    })
                });
                // A panicked load thread just means no journal this session (hint only).
                let usage_loaded = uj_handle.and_then(|h| h.join().ok());
                (host_res, shader_loaded, usage_loaded)
            });
            let (raw_host, vk_host, pipeline_cache_saver, renderdoc_target_guard) = host_res?;
            let (usage_journal, usage_saver) = match (usage_path, usage_loaded) {
                (Some(up), Some((journal, outcome))) => {
                    let diag = format_usage_journal_load_diagnostic(outcome);
                    if std::env::var_os("NYXIA_TRACE").is_none() {
                        eprintln!("{diag}");
                    }
                    push_log(&logs_for_shader_cache, diag);
                    let logs_for_saver = Arc::clone(&logs_for_shader_cache);
                    let saver =
                        UsageJournalSaver::with_warn(up, Arc::clone(&journal), move |msg| {
                            push_log(&logs_for_saver, format!("Pipeline usage warning: {msg}"));
                        });
                    (Some(journal), Some(saver))
                }
                _ => (None, None),
            };
            let (shader_cache, shader_cache_saver) = match (shader_cache_path, shader_loaded) {
                (Some(sp), Some((loaded, outcome))) => {
                    telemetry_for_pipeline
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .shader_cache_load_outcome = Some(outcome);
                    let diag = format_shader_cache_load_diagnostic(outcome);
                    if std::env::var_os("NYXIA_TRACE").is_none() {
                        eprintln!("{diag}");
                    }
                    push_log(&logs_for_shader_cache, diag);
                    let cache = Arc::new(loaded);
                    let logs_for_saver = Arc::clone(&logs_for_shader_cache);
                    let saver =
                        ShaderCacheSaver::with_warn(sp, Arc::clone(&cache), outcome, move |msg| {
                            push_log(&logs_for_saver, format!("Shader cache warning: {msg}"));
                        });
                    (Some(cache), Some(saver))
                }
                _ => (None, None),
            };
            Ok(SessionHostInit {
                raw_host,
                vk_host,
                pipeline_cache_saver,
                shader_cache,
                shader_cache_saver,
                usage_journal,
                usage_saver,
                renderdoc_target_guard,
            })
        },
        save_slot_paths,
        native_wiring,
        frame_sink,
        input_target,
        logs,
        state,
        val_errs,
        frame_cap,
        session_host_slot,
        kernel_slot,
        shader_cache_slot,
        rebar_allocator_slot,
        cache_savers,
        telemetry,
        presence_title,
    );
}

struct SessionHostInit {
    raw_host: Arc<dyn HostGpu>,
    vk_host: Option<Arc<VkHost>>,
    pipeline_cache_saver: Option<PipelineCacheSaver>,
    shader_cache: Option<Arc<nyxia_d3d12::ShaderCache>>,
    shader_cache_saver: Option<ShaderCacheSaver>,
    usage_journal: Option<Arc<nyxia_d3d12::PipelineUsageJournal>>,
    usage_saver: Option<UsageJournalSaver>,
    renderdoc_target_guard: Option<nyxia_d3d12::RenderDocVulkanTargetGuard>,
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(super) fn run_session_with_host(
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
    let kernel_slot = Arc::new(Mutex::new(None));
    let shader_cache_slot = Arc::new(Mutex::new(None));
    let rebar_allocator_slot = Arc::new(Mutex::new(None));
    let cache_savers = CacheSaverSlots::new();
    let telemetry = Arc::new(Mutex::new(LaunchSessionTelemetry::default()));
    let presence_title = Arc::new(Mutex::new(None));
    run_session_thread_with_init(
        title_path,
        None,
        move || {
            Ok(SessionHostInit {
                raw_host,
                vk_host: None,
                pipeline_cache_saver: None,
                shader_cache: None,
                shader_cache_saver: None,
                usage_journal: None,
                usage_saver: None,
                renderdoc_target_guard: None,
            })
        },
        None,
        None,
        frame_sink,
        input_target,
        logs,
        state,
        val_errs,
        frame_cap,
        session_host_slot,
        kernel_slot,
        shader_cache_slot,
        rebar_allocator_slot,
        cache_savers,
        telemetry,
        presence_title,
    );
}

#[allow(clippy::too_many_arguments)]
fn run_session_thread_with_init<F>(
    title_path: Option<PathBuf>,
    entry_override: Option<String>,
    init_host: F,
    save_slot_paths: Option<SaveSlotPaths>,
    native_wiring: Option<NativePresentWiring>,
    frame_sink: Arc<FrameSink>,
    input_target: Arc<Mutex<Option<Arc<VirtualInput>>>>,
    logs: Arc<Mutex<Vec<String>>>,
    state: Arc<Mutex<RuntimeState>>,
    val_errs: Arc<AtomicUsize>,
    frame_cap: Arc<AtomicU8>,
    session_host_slot: Arc<Mutex<Option<Arc<SessionHostGpu>>>>,
    kernel_slot: Arc<Mutex<Option<Weak<KernelContext>>>>,
    shader_cache_slot: Arc<Mutex<Option<Arc<nyxia_d3d12::ShaderCache>>>>,
    rebar_allocator_slot: Arc<Mutex<Option<Weak<super::rebar::RebarGpuHeapAllocator>>>>,
    cache_savers: Arc<CacheSaverSlots>,
    telemetry: Arc<Mutex<LaunchSessionTelemetry>>,
    presence_title: Arc<Mutex<Option<String>>>,
) where
    F: FnOnce() -> Result<SessionHostInit>,
{
    let baseline = validation_errors();
    let res = run_session_inner(
        title_path,
        entry_override,
        init_host,
        save_slot_paths,
        native_wiring,
        &frame_sink,
        &input_target,
        &logs,
        &state,
        &frame_cap,
        &session_host_slot,
        &kernel_slot,
        &shader_cache_slot,
        &rebar_allocator_slot,
        &cache_savers,
        &telemetry,
        &presence_title,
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
    #[cfg(all(windows, target_arch = "x86_64"))]
    guest_diagnostic_veh: crate::boot_cli::DiagnosticVehGuard,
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
        // Stateless diagnostic handler always returns EXCEPTION_CONTINUE_SEARCH; removing it
        // prevents duplicate registrations and double-counting in subsequent sessions.
        #[cfg(all(windows, target_arch = "x86_64"))]
        drop(guest_diagnostic_veh);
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
        #[cfg(all(windows, target_arch = "x86_64"))]
        drop(guest_diagnostic_veh);
        drop(d3d_guard);
        drop(kernel_guard);
        drop(d3d_ctx);
        drop(kernel);
        session_host_guard.shutdown_now(true);
    }
}

/// Reset the slow-frame accounting and give its log lines the memory state of this host.
fn start_frame_cost_session(host: &Arc<SessionHostGpu>) {
    use nyxia_d3d12::frame_cost;

    frame_cost::begin_session();
    if !frame_cost::enabled() {
        return;
    }
    let host = Arc::downgrade(host);
    frame_cost::set_context_probe(move || {
        const MB: u64 = 1024 * 1024;
        let vram = host
            .upgrade()
            .and_then(|host| gantry_host_api::HostGpu::memory_budget_usage(&*host));
        let system = crate::perf_hud::query_memory_snapshot();
        let free = system
            .system_ram_total_bytes
            .zip(system.system_ram_used_bytes)
            .map(|(total, used)| total.saturating_sub(used));
        let mut text = String::new();
        if let Some(vram) = vram {
            text = format!(
                "vram_mb={}/{}",
                vram.device_local_usage / MB,
                vram.device_local_budget / MB
            );
        }
        if let Some(free) = free {
            text.push_str(&format!(" ram_free_mb={}", free / MB));
        }
        if let Some(resident) = system.process_ram_bytes {
            text.push_str(&format!(" process_ram_mb={}", resident / MB));
        }
        text
    });
}

#[allow(clippy::too_many_arguments)]
fn run_session_inner<F>(
    title_path: Option<PathBuf>,
    entry_override: Option<String>,
    init_host: F,
    save_slot_paths: Option<SaveSlotPaths>,
    native_wiring: Option<NativePresentWiring>,
    frame_sink: &Arc<FrameSink>,
    input_target: &Mutex<Option<Arc<VirtualInput>>>,
    logs: &Arc<Mutex<Vec<String>>>,
    state: &Arc<Mutex<RuntimeState>>,
    frame_cap: &Arc<AtomicU8>,
    session_host_slot: &Arc<Mutex<Option<Arc<SessionHostGpu>>>>,
    kernel_slot: &Arc<Mutex<Option<Weak<KernelContext>>>>,
    shader_cache_slot: &Arc<Mutex<Option<Arc<nyxia_d3d12::ShaderCache>>>>,
    rebar_allocator_slot: &Arc<Mutex<Option<Weak<super::rebar::RebarGpuHeapAllocator>>>>,
    cache_savers: &Arc<CacheSaverSlots>,
    telemetry: &Arc<Mutex<LaunchSessionTelemetry>>,
    presence_title: &Arc<Mutex<Option<String>>>,
) -> Result<()>
where
    F: FnOnce() -> Result<SessionHostInit>,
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
            let fast_read = nyxia_vfs::default_fast_read();
            let reader = SzvdReader::open_with_options(
                &path,
                nyxia_vfs::default_chunk_cache_bytes(),
                fast_read,
            )
            .with_context(|| format!("open .szvd archive {}", path.display()))?;
            if fast_read {
                push_log(
                    logs,
                    "SZVD fast-read enabled via NYXIA_VFS_FAST_READ (per-chunk BLAKE3 skipped on cache-miss reads; verify still hashes all chunks)",
                );
            }
            Arc::new(reader)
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

    if !is_homebrew {
        let resolved_title = crate::artwork::extract_default_display_name_from_vfs(vfs.as_ref())
            .and_then(|raw| crate::discord_presence::sanitize_presence_title(Some(&raw)));
        *presence_title.lock().unwrap_or_else(|p| p.into_inner()) = resolved_title;
    }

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

    nyxia_d3d12::set_com_vtable_slot_wrapper(nyxia_hle::tls_bridge::wrap_host_thunk_slice);

    push_log(logs, "Initializing GPU host...");
    let SessionHostInit {
        raw_host,
        vk_host,
        pipeline_cache_saver,
        shader_cache,
        shader_cache_saver,
        usage_journal,
        usage_saver,
        renderdoc_target_guard,
    } = init_host()?;
    telemetry
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .gpu_initialized = true;
    let session_host = Arc::new(SessionHostGpu::new(raw_host));
    start_frame_cost_session(&session_host);
    cache_savers.mem_ledger().attach_host(&session_host);
    // Populate shared cache savers BEFORE publishing `session_host_slot` so any `stop()` that
    // observes the host also observes both savers and the feedback callback.
    if let Some(mut saver) = pipeline_cache_saver {
        saver.set_pipeline_creations(session_host.pipeline_creations_counter());
        cache_savers.set_pipeline(saver);
    }
    if let Some(saver) = shader_cache_saver {
        cache_savers.set_shader(saver);
    }
    if let Some(saver) = usage_saver {
        cache_savers.set_usage(saver);
    }
    if let Some(vk_host) = vk_host {
        cache_savers.set_logs(Arc::clone(logs));
        cache_savers.set_vk_pipeline_feedback_fn(move || {
            VkPipelineFeedbackSummary::from_metrics(vk_host.pipeline_metrics())
        });
    }
    *session_host_slot.lock().unwrap_or_else(|p| p.into_inner()) = Some(Arc::clone(&session_host));
    let native_attached = native_wiring.as_ref().map(|w| Arc::clone(&w.attached_flag));
    let mut session_host_guard = SessionHostShutdownGuard {
        host: Some(Arc::clone(&session_host)),
        renderdoc_target_guard,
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
    struct RebarStatsLogGuard {
        allocator: Option<Arc<super::rebar::RebarGpuHeapAllocator>>,
        slot: Arc<Mutex<Option<Weak<super::rebar::RebarGpuHeapAllocator>>>>,
        telemetry: Arc<Mutex<LaunchSessionTelemetry>>,
    }
    impl Drop for RebarStatsLogGuard {
        fn drop(&mut self) {
            if let Some(alloc) = self.allocator.take() {
                let summary = crate::boot_summary::RebarAllocatorSummary::from_allocator(&alloc);
                self.telemetry
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .rebar_allocator_summary = Some(summary);
                *self.slot.lock().unwrap_or_else(|p| p.into_inner()) = None;
                eprintln!("{}", alloc.format_stats());
                drop(alloc);
            }
        }
    }
    let mut rebar_stats_guard = RebarStatsLogGuard {
        allocator: None,
        slot: Arc::clone(rebar_allocator_slot),
        telemetry: Arc::clone(telemetry),
    };
    let kernel = match save_slot_paths.as_ref() {
        Some(slot) => {
            push_log(
                logs,
                format!("Persistent save storage locked to slot '{}'", slot.slot_id),
            );
            KernelContext::with_storage_roots(
                Arc::clone(&vfs) as Arc<dyn TitleVfs>,
                memory,
                Arc::clone(&clock),
                slot.console_dir.clone(),
                Some(slot.gamesave_dir.clone()),
            )
        }
        None => {
            if !is_homebrew {
                push_log(logs, "Save storage mode: ephemeral (in-memory only)");
            }
            KernelContext::new(
                Arc::clone(&vfs) as Arc<dyn TitleVfs>,
                memory,
                Arc::clone(&clock),
            )
        }
    };
    let session_console_model = telemetry
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .console_model
        .map_or_else(nyxia_hle::console_model::default_console_model, |r| r.model);
    kernel.set_console_model(session_console_model);
    if !is_homebrew {
        push_log(
            logs,
            format!("Console model: {}", session_console_model.label()),
        );
    }
    *kernel_slot.lock().unwrap_or_else(|p| p.into_inner()) = Some(Arc::downgrade(&kernel));
    cache_savers.mem_ledger().attach_guest(&kernel);
    let session_host_for_rebar: Arc<dyn HostGpu> = Arc::clone(&session_host) as Arc<dyn HostGpu>;
    if let Some(alloc) =
        super::rebar::maybe_install_rebar_allocator(&session_host_for_rebar, &kernel)
    {
        telemetry
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .rebar_allocator_summary = Some(
            crate::boot_summary::RebarAllocatorSummary::from_allocator(&alloc),
        );
        *rebar_allocator_slot
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = Some(Arc::downgrade(&alloc));
        rebar_stats_guard.allocator = Some(alloc);
    }
    struct KernelFaultSnapshotGuard {
        kernel: Weak<KernelContext>,
        slot: Arc<Mutex<Option<Weak<KernelContext>>>>,
        telemetry: Arc<Mutex<LaunchSessionTelemetry>>,
    }
    impl Drop for KernelFaultSnapshotGuard {
        fn drop(&mut self) {
            if let Some(k) = self.kernel.upgrade() {
                self.telemetry
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .worker_fault_count = Some(k.worker_fault_count());
            }
            *self.slot.lock().unwrap_or_else(|p| p.into_inner()) = None;
        }
    }
    let _kernel_fault_guard = KernelFaultSnapshotGuard {
        kernel: Arc::downgrade(&kernel),
        slot: Arc::clone(kernel_slot),
        telemetry: Arc::clone(telemetry),
    };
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
    if let Some(journal) = usage_journal {
        // The device attaches the journal before the guest can create any pipeline.
        d3d_ctx = d3d_ctx.with_usage_journal(journal);
    }
    if let Some(rebar_alloc) = rebar_stats_guard.allocator.as_ref() {
        super::context::install_rebar_context_wiring(&d3d_ctx, rebar_alloc);
    }
    let _dstorage_notify_guard = super::context::install_dstorage_write_notifier(&d3d_ctx);

    let _kernel_guard = KernelContext::enter(&kernel);
    let _d3d_guard = d3d_ctx.enter();

    #[cfg(all(windows, target_arch = "x86_64"))]
    let guest_diagnostic_veh = crate::boot_cli::DiagnosticVehGuard::install();
    // Tail VEH registration after the diagnostic First VEH; drops before `guest_diagnostic_veh`.
    #[cfg(all(windows, target_arch = "x86_64"))]
    let guest_exception_dispatch = nyxia_hle::HostExceptionDispatchGuard::install();
    #[cfg(all(windows, target_arch = "x86_64"))]
    kernel.set_worker_fault_recovery(true);

    let _tls_guard = match kernel.modules().enter_guest_static_tls() {
        Ok(guard) => guard,
        Err(e) => {
            record_veh_faults_into(telemetry, snapshot_veh_faults());
            return Err(e).with_context(|| format!("enter guest static TLS for '{exe_vfs_path}'"));
        }
    };

    let load_opts = LoadOptions {
        resolve_delay_imports: true,
        ..LoadOptions::default()
    };
    // SAFETY: Guest PE32+ image is validated and bound to active KernelContext, D3D12RuntimeContext,
    // static TLS guard, and (on Windows x86-64) HostExceptionDispatchGuard.
    let loaded = match unsafe { kernel.load_module(&exe_vfs_path, Some(load_opts)) } {
        Ok(img) => img,
        Err(e) => {
            record_veh_faults_into(telemetry, snapshot_veh_faults());
            // SAFETY: This thread owns module lifecycle; clean up any partially loaded modules.
            unsafe { kernel.unload_modules() };
            return Err(e).with_context(|| format!("load PE32+ executable {exe_vfs_path}"));
        }
    };

    if loaded.entry_point_rva() == 0 {
        record_veh_faults_into(telemetry, snapshot_veh_faults());
        // SAFETY: This thread owns module lifecycle; no guest entry point will run.
        unsafe { kernel.unload_modules() };
        return Err(anyhow!(
            "entry executable '{exe_vfs_path}' has no entry point (AddressOfEntryPoint == 0)"
        ));
    }

    push_log(logs, "Executing native Win64 guest entry point...");
    #[cfg(all(windows, target_arch = "x86_64"))]
    crate::boot_cli::DiagnosticVehGuard::snapshot_thread_tls(&loaded);
    let entry_base = loaded.base() as u64;
    // SAFETY: Entry point is a valid Win64 function inside the loaded PE32+ image;
    // `call_entry_u64_catching_faults` installs the landing pad for `ExitProcess` and
    // unhandled guest-fault recovery, passing `entry_base` in RCX per Win64 convention.
    let entry_outcome = unsafe { loaded.call_entry_u64_catching_faults(entry_base) };
    // Final memory sample while the guest's memory and the host are still live.
    cache_savers.mem_ledger().stop();
    match entry_outcome {
        Ok(GuestEntryOutcome::Exited(code)) => {
            let faults = snapshot_veh_faults();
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
                    #[cfg(all(windows, target_arch = "x86_64"))]
                    guest_diagnostic_veh,
                    loaded,
                    d3d_ctx,
                    kernel,
                );
            } else {
                // SAFETY: Guest entry returned cleanly on this thread with zero worker faults;
                // detach and unload all modules before `_tls_guard` drops.
                unsafe { kernel.unload_modules() };
            }
            let mut tel = telemetry.lock().unwrap_or_else(|p| p.into_inner());
            tel.exit_code = Some(code as i32);
            tel.faults = merge_boot_fault_summaries(tel.faults, faults);
            tel.worker_fault_count = Some(worker_fault_count);
            drop(tel);
            push_log(logs, format!("Guest returned exit code {code}"));
            Ok(())
        }
        Ok(GuestEntryOutcome::Faulted {
            exception_code,
            rip,
        }) => {
            let faults = snapshot_veh_faults();
            {
                let mut tel = telemetry.lock().unwrap_or_else(|p| p.into_inner());
                tel.faulted = true;
                tel.fault_exception_code = Some(exception_code);
                tel.faults = merge_boot_fault_summaries(tel.faults, faults);
            }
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
            let recent_calls = nyxia_hle::recent_hle_calls(32);
            push_log(logs, "Recent HLE Calls:");
            if recent_calls.is_empty() {
                push_log(logs, "  (none)");
            } else {
                for call in &recent_calls {
                    push_log(logs, format!("  {call}"));
                }
            }
            if std::env::var_os("NYXIA_TRACE").is_none() {
                eprintln!("[nyxia-launch] {fault_msg}");
                if nyxia_hle::hle_trace_stderr_enabled() {
                    eprintln!("[nyxia-launch] Recent HLE Calls:");
                    if recent_calls.is_empty() {
                        eprintln!("[nyxia-launch]   (none)");
                    } else {
                        for call in &recent_calls {
                            eprintln!("[nyxia-launch]   {call}");
                        }
                    }
                }
            }
            let worker_fault_count = kernel.worker_fault_count();
            telemetry
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .worker_fault_count = Some(worker_fault_count);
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
                #[cfg(all(windows, target_arch = "x86_64"))]
                guest_diagnostic_veh,
                loaded,
                d3d_ctx,
                kernel,
            );
            Err(anyhow!("{fault_msg}"))
        }
        Err(e) => {
            let faults = snapshot_veh_faults();
            record_veh_faults_into(telemetry, faults);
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

pub(super) fn resolve_guest_executable(
    vfs: &dyn TitleVfs,
    entry_override: Option<&str>,
) -> Result<String> {
    let all_files = crate::boot_cli::collect_vfs_files_sorted(vfs)?;
    crate::boot_cli::resolve_entry_executable(vfs, &all_files, entry_override)
}

pub(super) fn inspect_unresolved_imports(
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

#[cfg(test)]
mod veh_fault_tests {
    use super::*;

    #[test]
    fn merge_boot_fault_summaries_uses_elementwise_max_for_timed_out_and_exited_sessions() {
        // Timed-out / non-exited session: stored faults are zero while live VEH logged faults.
        let stored_timed_out = BootFaultSummary::default();
        let live_during_timeout = BootFaultSummary {
            host_fault_logs: 1,
            guest_faults: 4,
            guest_breakpoints: 2,
        };
        assert_eq!(
            merge_boot_fault_summaries(stored_timed_out, live_during_timeout),
            live_during_timeout
        );

        // Post-exit stored counts preserved even if live counters were later reset to zero.
        assert_eq!(
            merge_boot_fault_summaries(live_during_timeout, BootFaultSummary::default()),
            live_during_timeout
        );

        // Mixed element-wise max across all three fields.
        let stored = BootFaultSummary {
            host_fault_logs: 3,
            guest_faults: 1,
            guest_breakpoints: 5,
        };
        let live = BootFaultSummary {
            host_fault_logs: 2,
            guest_faults: 7,
            guest_breakpoints: 4,
        };
        assert_eq!(
            merge_boot_fault_summaries(stored, live),
            BootFaultSummary {
                host_fault_logs: 3,
                guest_faults: 7,
                guest_breakpoints: 5,
            }
        );
    }

    #[test]
    fn record_veh_faults_into_is_monotonic_across_repeated_snapshots() {
        let telemetry = Mutex::new(LaunchSessionTelemetry::default());
        record_veh_faults_into(
            &telemetry,
            BootFaultSummary {
                host_fault_logs: 1,
                guest_faults: 3,
                guest_breakpoints: 1,
            },
        );
        record_veh_faults_into(
            &telemetry,
            BootFaultSummary {
                host_fault_logs: 0,
                guest_faults: 5,
                guest_breakpoints: 0,
            },
        );
        let snap = telemetry.lock().unwrap().faults;
        assert_eq!(
            snap,
            BootFaultSummary {
                host_fault_logs: 1,
                guest_faults: 5,
                guest_breakpoints: 1,
            }
        );
    }
}
