use crate::mem_ledger::MemLedger;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::boot_summary::VkPipelineFeedbackSummary;
use crate::pipeline_cache::{
    PipelineCacheSaver, ShaderCacheSaver, UsageJournalSaver, format_pipeline_cache_zero_hit_warning,
};
use nyxia_d3d12::{FrameSink, SessionHostGpu};

use super::launch::{LaunchSessionTelemetry, push_log};

type VkPipelineFeedbackFn = Box<dyn FnOnce() -> VkPipelineFeedbackSummary + Send>;

#[derive(Default)]
struct CacheSaverState {
    pipeline: Option<PipelineCacheSaver>,
    shader: Option<ShaderCacheSaver>,
    usage: Option<UsageJournalSaver>,
    vk_pipeline_feedback_fn: Option<VkPipelineFeedbackFn>,
    logs: Option<Arc<Mutex<Vec<String>>>>,
    last_shader_checkpoint: Option<Arc<Mutex<Option<nyxia_d3d12::ShaderDiskCacheSaveOutcome>>>>,
    active_flushes: usize,
    teardown_owner_active: bool,
}

/// RAII guard marking a teardown owner (such as `nyxia-guest-reaper`) as actively performing
/// pre-flush host resource release and cache flushing.
///
/// While this guard is live, [`CacheSaverSlots::flush_and_wait`] waits via condvar rather than
/// stealing pending savers before GPU objects are released. Dropping the guard clears the active
/// owner flag and notifies all waiters so fallback flushing proceeds safely if the owner exited
/// without flushing.
pub(crate) struct TeardownFlushGuard {
    slots: Arc<CacheSaverSlots>,
}

impl Drop for TeardownFlushGuard {
    fn drop(&mut self) {
        let mut state = self.slots.state.lock().unwrap_or_else(|p| p.into_inner());
        state.teardown_owner_active = false;
        self.slots.cv.notify_all();
    }
}

/// Shared one-shot slots coordinating [`PipelineCacheSaver`] and [`ShaderCacheSaver`] teardown
/// between [`super::launch::LaunchSession::stop`] (and its reaper thread) and [`SessionHostShutdownGuard`].
///
/// The mutex is held only to move savers out and track `active_flushes`/`teardown_owner_active`;
/// disk I/O and telemetry locking always happen after releasing the mutex.
pub(crate) struct CacheSaverSlots {
    state: Mutex<CacheSaverState>,
    cv: Condvar,
    /// The session's memory ledger. It lives here because every teardown path holds these slots.
    mem_ledger: OnceLock<Arc<MemLedger>>,
}

impl CacheSaverSlots {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(CacheSaverState::default()),
            cv: Condvar::new(),
            mem_ledger: OnceLock::new(),
        })
    }

    /// Install the session's ledger; only the first install before any use takes effect.
    pub(crate) fn set_mem_ledger(&self, ledger: Arc<MemLedger>) {
        let _ = self.mem_ledger.set(ledger);
    }

    /// The session's ledger, disabled when none was installed.
    pub(crate) fn mem_ledger(&self) -> &Arc<MemLedger> {
        self.mem_ledger.get_or_init(Arc::default)
    }

    pub(crate) fn is_empty(&self) -> bool {
        let state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        state.pipeline.is_none() && state.shader.is_none()
    }

    pub(crate) fn has_pipeline(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .pipeline
            .is_some()
    }

    /// Acquire the teardown ownership guard before spawning `nyxia-guest-reaper` so concurrent
    /// [`Self::flush_and_wait`] callers wait for pre-flush host release and reaper flushing.
    pub(crate) fn begin_teardown_flush(self: &Arc<Self>) -> TeardownFlushGuard {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        state.teardown_owner_active = true;
        TeardownFlushGuard {
            slots: Arc::clone(self),
        }
    }

    pub(crate) fn set_pipeline(&self, saver: PipelineCacheSaver) {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .pipeline = Some(saver);
    }

    pub(crate) fn set_shader(&self, saver: ShaderCacheSaver) {
        let checkpoint_handle = saver.last_saved_outcome_handle();
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        state.last_shader_checkpoint = Some(checkpoint_handle);
        state.shader = Some(saver);
    }

    /// Register the pipeline usage journal saver. Like the feedback callback it does not affect
    /// [`Self::is_empty`]: persisting the journal needs no GPU resource release first.
    pub(crate) fn set_usage(&self, saver: UsageJournalSaver) {
        self.state.lock().unwrap_or_else(|p| p.into_inner()).usage = Some(saver);
    }

    /// Register a one-shot concrete `VkHost::pipeline_metrics()` snapshot callback invoked during
    /// teardown flush (and dropped immediately after to release `Arc<VkHost>`).
    ///
    /// Deliberately does not affect [`Self::is_empty`] so sessions without disk cache savers do
    /// not trigger pre-flush texture release.
    pub(crate) fn set_vk_pipeline_feedback_fn<F>(&self, capture: F)
    where
        F: FnOnce() -> VkPipelineFeedbackSummary + Send + 'static,
    {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .vk_pipeline_feedback_fn = Some(Box::new(capture));
    }

    /// Attach the session log buffer for teardown diagnostics (such as the 0%-hit pipeline cache
    /// anomaly warning). Does not affect [`Self::is_empty`].
    pub(crate) fn set_logs(&self, logs: Arc<Mutex<Vec<String>>>) {
        self.state.lock().unwrap_or_else(|p| p.into_inner()).logs = Some(logs);
    }

    /// Snapshot the most recent background checkpoint (or teardown save) outcome for the shader cache.
    pub(crate) fn last_shader_checkpoint(&self) -> Option<nyxia_d3d12::ShaderDiskCacheSaveOutcome> {
        let handle = self
            .state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .last_shader_checkpoint
            .clone()?;
        *handle.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn flush_inner(
        &self,
        telemetry: Option<&Arc<Mutex<LaunchSessionTelemetry>>>,
        yield_to_owner: bool,
    ) {
        let (shader_saver, pipeline_saver, usage_saver, feedback_fn, logs) = {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if yield_to_owner && state.teardown_owner_active {
                return;
            }
            let shader = state.shader.take();
            let pipeline = state.pipeline.take();
            let usage = state.usage.take();
            let feedback = state.vk_pipeline_feedback_fn.take();
            if shader.is_none() && pipeline.is_none() && usage.is_none() && feedback.is_none() {
                return;
            }
            let logs = state.logs.clone();
            state.active_flushes += 1;
            (shader, pipeline, usage, feedback, logs)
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
        // The usage journal is tiny and needs no GPU quiesce: persist it before the larger caches
        // so a slow or interrupted pipeline cache save cannot lose the session's bind history.
        if let Some(mut saver) = usage_saver {
            saver.save_once();
        }
        // Save the smaller SPIR-V shader cache first (populating `shader_cache_summary` and
        // releasing its handle) before allocating the multi-GiB `VkPipelineCache` buffer.
        if let Some(mut saver) = shader_saver {
            saver.save_once();
            if let Some(telemetry) = telemetry {
                telemetry
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .shader_cache_summary = Some(saver.summary());
            }
            drop(saver);
        }
        if let Some(mut saver) = pipeline_saver {
            saver.save_once();
            if let Some(stats) = saver.checkpoint_stats()
                && let Some(telemetry) = telemetry
                && let Some(summary) = telemetry
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .pipeline_cache_summary
                    .as_mut()
            {
                summary.checkpoints = Some(*stats.lock().unwrap_or_else(|p| p.into_inner()));
            }
        }
        if let Some(capture) = feedback_fn {
            if let Some(telemetry) = telemetry {
                let summary = capture();
                let zero_hit_warn = {
                    let mut tel = telemetry.lock().unwrap_or_else(|p| p.into_inner());
                    tel.vk_pipeline_feedback = Some(summary);
                    tel.pipeline_cache_summary.as_ref().and_then(|pc| {
                        format_pipeline_cache_zero_hit_warning(pc.driver_retained_data, &summary)
                    })
                };
                if let Some(warn) = zero_hit_warn {
                    if let Some(logs) = logs {
                        if std::env::var_os("NYXIA_TRACE").is_none() {
                            eprintln!("{warn}");
                        }
                        push_log(&logs, warn);
                    } else {
                        eprintln!("{warn}");
                    }
                }
            } else {
                drop(capture);
            }
        }
    }

    /// Take and run each pending saver at most once without holding the slot mutex across I/O.
    pub(crate) fn flush(&self, telemetry: Option<&Arc<Mutex<LaunchSessionTelemetry>>>) {
        self.flush_inner(telemetry, false);
    }

    fn flush_if_unowned(&self, telemetry: Option<&Arc<Mutex<LaunchSessionTelemetry>>>) {
        self.flush_inner(telemetry, true);
    }

    fn wait_for_active_flush_until(&self, deadline: Instant) -> bool {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        while state.active_flushes > 0 {
            let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                return false;
            };
            if remaining.is_zero() {
                return false;
            }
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

    /// Wait (bounded) while an active teardown owner holds a [`TeardownFlushGuard`], then flush
    /// any remaining savers and wait (within the remaining budget) for any concurrent in-flight
    /// flush to finish.
    pub(crate) fn flush_and_wait(
        &self,
        telemetry: Option<&Arc<Mutex<LaunchSessionTelemetry>>>,
        timeout: Duration,
    ) -> bool {
        let deadline = Instant::now() + timeout;
        {
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            while state.teardown_owner_active {
                let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                    return false;
                };
                if remaining.is_zero() {
                    return false;
                }
                let (next, res) = self
                    .cv
                    .wait_timeout(state, remaining)
                    .unwrap_or_else(|p| p.into_inner());
                state = next;
                if res.timed_out() && state.teardown_owner_active {
                    return false;
                }
            }
        }
        self.flush(telemetry);
        self.wait_for_active_flush_until(deadline)
    }
}

pub(super) struct SessionHostShutdownGuard {
    pub(super) host: Option<Arc<SessionHostGpu>>,
    pub(super) renderdoc_target_guard: Option<nyxia_d3d12::RenderDocVulkanTargetGuard>,
    pub(super) slot: Arc<Mutex<Option<Arc<SessionHostGpu>>>>,
    pub(super) frame_sink: Option<Arc<FrameSink>>,
    pub(super) native_attached: Option<Arc<AtomicBool>>,
    pub(super) cache_savers: Arc<CacheSaverSlots>,
    pub(super) telemetry: Option<Arc<Mutex<LaunchSessionTelemetry>>>,
    pub(super) quiesce: bool,
}

impl SessionHostShutdownGuard {
    pub(super) fn shutdown_now(&mut self, quiesce: bool) {
        // Final memory sample while the host is still live.
        self.cache_savers.mem_ledger().stop();
        // Clear any registered RenderDoc Vulkan target strictly BEFORE tearing down the presenter
        // or dropping `VkHost` so no capture call can dereference a destroyed `VkInstance`.
        drop(self.renderdoc_target_guard.take());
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
            if self.cache_savers.has_pipeline() {
                host.shutdown_and_release_resources(quiesce);
            } else {
                host.shutdown_quiesce(quiesce);
            }
            let mut slot = self.slot.lock().unwrap_or_else(|p| p.into_inner());
            if slot.as_ref().is_some_and(|cur| Arc::ptr_eq(cur, &host)) {
                *slot = None;
            }
        }
        self.cache_savers.flush_if_unowned(self.telemetry.as_ref());
    }
}

impl Drop for SessionHostShutdownGuard {
    fn drop(&mut self) {
        self.shutdown_now(self.quiesce);
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::AtomicUsize;

    use gantry_host_api::HostGpu;
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::pipeline::ShaderStage;
    use gantry_host_api::resource::{
        BufferDesc, BufferUsage, Format, MemoryClass, ResourceState, TextureDesc, TextureDimension,
        TextureUsage,
    };

    use super::*;

    fn unique_temp_dir(label: &str) -> PathBuf {
        static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "nyxia-runtime-cache-{label}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn make_dirty_shader_saver(shader_path: &Path) -> ShaderCacheSaver {
        let (loaded, load_outcome) = nyxia_d3d12::ShaderCache::load_from_path(shader_path);
        let cache = Arc::new(loaded);
        let words: [u32; 5] = [nyxia_d3d12::SPIRV_MAGIC, 0x0001_0600, 0, 1, 0];
        let mut blob = Vec::with_capacity(words.len() * 4);
        for w in words {
            blob.extend_from_slice(&w.to_le_bytes());
        }
        cache
            .get_or_compile_with_root_info(&blob, ShaderStage::Compute, None)
            .expect("compile synthetic spirv");
        ShaderCacheSaver::with_checkpoint_interval(
            shader_path.to_path_buf(),
            cache,
            load_outcome,
            Duration::from_secs(3600),
            |_| {},
        )
    }

    #[test]
    fn teardown_flush_guard_blocks_flush_and_wait_until_reaper_flushes_and_releases() {
        let dir = unique_temp_dir("guard-blocks");
        let pipeline_path = dir.join("vk_pipeline_cache.bin");
        let shader_path = dir.join("vk_pipeline_cache.spvcache");

        let slots = CacheSaverSlots::new();
        let telemetry = Arc::new(Mutex::new(LaunchSessionTelemetry::default()));
        let pipeline_fetches = Arc::new(AtomicUsize::new(0));
        let pipeline_fetches_bg = Arc::clone(&pipeline_fetches);

        slots.set_shader(make_dirty_shader_saver(&shader_path));
        slots.set_pipeline(PipelineCacheSaver::with_fetcher(
            pipeline_path.clone(),
            move || {
                pipeline_fetches_bg.fetch_add(1, Ordering::AcqRel);
                Ok(b"GUARDED_PIPELINE".to_vec())
            },
            |_| {},
        ));
        assert!(slots.has_pipeline());

        let guard = slots.begin_teardown_flush();

        // Short bounded wait must time out without stealing savers from the teardown owner.
        assert!(!slots.flush_and_wait(Some(&telemetry), Duration::from_millis(35)));
        assert_eq!(pipeline_fetches.load(Ordering::Acquire), 0);
        assert!(!pipeline_path.exists());
        assert!(!shader_path.exists());

        // Spawn a waiter that must stay blocked until the reaper flushes and drops `guard`.
        let slots_waiter = Arc::clone(&slots);
        let telemetry_waiter = Arc::clone(&telemetry);
        let waiter_done = Arc::new(AtomicBool::new(false));
        let waiter_done_bg = Arc::clone(&waiter_done);
        let waiter = std::thread::spawn(move || {
            let ok = slots_waiter.flush_and_wait(Some(&telemetry_waiter), Duration::from_secs(2));
            waiter_done_bg.store(true, Ordering::Release);
            ok
        });

        std::thread::sleep(Duration::from_millis(25));
        assert!(!waiter_done.load(Ordering::Acquire));
        assert_eq!(pipeline_fetches.load(Ordering::Acquire), 0);

        // Reaper completes host release, flushes caches, then drops the guard.
        slots.flush(Some(&telemetry));
        drop(guard);

        assert!(waiter.join().unwrap());
        assert_eq!(pipeline_fetches.load(Ordering::Acquire), 1);
        assert_eq!(fs::read(&pipeline_path).unwrap(), b"GUARDED_PIPELINE");
        assert!(shader_path.exists());
        assert!(telemetry.lock().unwrap().shader_cache_summary.is_some());
        assert!(!slots.has_pipeline());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn flush_saves_shader_cache_before_pipeline_cache() {
        let dir = unique_temp_dir("shader-before-pipeline");
        let pipeline_path = dir.join("vk_pipeline_cache.bin");
        let shader_path = dir.join("vk_pipeline_cache.spvcache");

        let slots = CacheSaverSlots::new();
        let telemetry = Arc::new(Mutex::new(LaunchSessionTelemetry::default()));
        let shader_saved_before_pipeline = Arc::new(AtomicBool::new(false));
        let summary_populated_before_pipeline = Arc::new(AtomicBool::new(false));

        let shader_path_check = shader_path.clone();
        let telemetry_check = Arc::clone(&telemetry);
        let shader_saved_flag = Arc::clone(&shader_saved_before_pipeline);
        let summary_flag = Arc::clone(&summary_populated_before_pipeline);

        slots.set_pipeline(PipelineCacheSaver::with_fetcher(
            pipeline_path.clone(),
            move || {
                shader_saved_flag.store(shader_path_check.exists(), Ordering::Release);
                summary_flag.store(
                    telemetry_check
                        .lock()
                        .unwrap()
                        .shader_cache_summary
                        .is_some(),
                    Ordering::Release,
                );
                Ok(b"PIPELINE_SECOND".to_vec())
            },
            |_| {},
        ));
        slots.set_shader(make_dirty_shader_saver(&shader_path));

        slots.flush(Some(&telemetry));

        assert!(
            shader_saved_before_pipeline.load(Ordering::Acquire),
            "shader cache must be persisted before pipeline cache fetcher runs"
        );
        assert!(
            summary_populated_before_pipeline.load(Ordering::Acquire),
            "shader_cache_summary must be recorded before pipeline cache fetcher runs"
        );
        assert_eq!(fs::read(&pipeline_path).unwrap(), b"PIPELINE_SECOND");
        assert!(shader_path.exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn early_teardown_guard_drop_without_flushing_allows_flush_and_wait_to_recover() {
        let dir = unique_temp_dir("early-drop-recover");
        let pipeline_path = dir.join("vk_pipeline_cache.bin");
        let shader_path = dir.join("vk_pipeline_cache.spvcache");

        let slots = CacheSaverSlots::new();
        let telemetry = Arc::new(Mutex::new(LaunchSessionTelemetry::default()));
        let pipeline_fetches = Arc::new(AtomicUsize::new(0));
        let pipeline_fetches_bg = Arc::clone(&pipeline_fetches);

        slots.set_shader(make_dirty_shader_saver(&shader_path));
        slots.set_pipeline(PipelineCacheSaver::with_fetcher(
            pipeline_path.clone(),
            move || {
                pipeline_fetches_bg.fetch_add(1, Ordering::AcqRel);
                Ok(b"RECOVERED_PIPELINE".to_vec())
            },
            |_| {},
        ));

        let guard = slots.begin_teardown_flush();
        let slots_waiter = Arc::clone(&slots);
        let telemetry_waiter = Arc::clone(&telemetry);
        let waiter = std::thread::spawn(move || {
            slots_waiter.flush_and_wait(Some(&telemetry_waiter), Duration::from_secs(2))
        });

        std::thread::sleep(Duration::from_millis(25));
        assert_eq!(pipeline_fetches.load(Ordering::Acquire), 0);

        // Drop the guard without calling `flush`, simulating an aborted/panicked teardown owner.
        drop(guard);

        assert!(waiter.join().unwrap());
        assert_eq!(pipeline_fetches.load(Ordering::Acquire), 1);
        assert_eq!(fs::read(&pipeline_path).unwrap(), b"RECOVERED_PIPELINE");
        assert!(shader_path.exists());
        assert!(telemetry.lock().unwrap().shader_cache_summary.is_some());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn session_host_shutdown_guard_releases_textures_only_when_pipeline_saver_present() {
        let dir = unique_temp_dir("guard-release");
        let pipeline_path = dir.join("vk_pipeline_cache.bin");
        let tex_desc = TextureDesc {
            dimension: TextureDimension::D2,
            format: Format::R8G8B8A8Unorm,
            width: 4,
            height: 4,
            depth: 1,
            mip_levels: 1,
            array_layers: 1,
            sample_count: 1,
            usage: TextureUsage {
                sampled: true,
                ..TextureUsage::default()
            },
            memory: MemoryClass::Device,
            initial_state: ResourceState::Common,
        };
        let buf_desc = BufferDesc {
            size: 64,
            usage: BufferUsage {
                copy_dest: true,
                ..BufferUsage::default()
            },
            memory: MemoryClass::Upload,
            initial_state: ResourceState::Common,
        };

        // Case 1: pipeline saver present -> textures destroyed before pipeline fetch, buffers kept.
        let raw_with_pipeline = Arc::new(MockHost::new());
        let session_with_pipeline = Arc::new(SessionHostGpu::new(
            Arc::clone(&raw_with_pipeline) as Arc<dyn HostGpu>
        ));
        let tex1 = session_with_pipeline.create_texture(&tex_desc).unwrap();
        let buf1 = session_with_pipeline.create_buffer(&buf_desc).unwrap();
        let stats1 = session_with_pipeline.resource_stats();
        let slots1 = CacheSaverSlots::new();
        let raw_check = Arc::clone(&raw_with_pipeline);
        let texture_released_before_fetch = Arc::new(AtomicBool::new(false));
        let released_flag = Arc::clone(&texture_released_before_fetch);
        slots1.set_pipeline(PipelineCacheSaver::with_fetcher(
            pipeline_path.clone(),
            move || {
                released_flag.store(raw_check.texture_desc(tex1).is_err(), Ordering::Release);
                Ok(b"GUARD_PIPELINE".to_vec())
            },
            |_| {},
        ));
        let slot1 = Arc::new(Mutex::new(Some(Arc::clone(&session_with_pipeline))));
        let mut guard1 = SessionHostShutdownGuard {
            host: Some(Arc::clone(&session_with_pipeline)),
            renderdoc_target_guard: None,
            slot: Arc::clone(&slot1),
            frame_sink: None,
            native_attached: None,
            cache_savers: Arc::clone(&slots1),
            telemetry: None,
            quiesce: true,
        };
        guard1.shutdown_now(true);
        assert!(texture_released_before_fetch.load(Ordering::Acquire));
        assert!(raw_with_pipeline.buffer_desc(buf1).is_ok());
        assert_eq!(session_with_pipeline.resource_stats(), stats1);

        // Case 2: no pipeline saver -> `shutdown_quiesce` leaves live texture handles untouched.
        let raw_without_pipeline = Arc::new(MockHost::new());
        let session_without_pipeline = Arc::new(SessionHostGpu::new(Arc::clone(
            &raw_without_pipeline,
        ) as Arc<dyn HostGpu>));
        let tex2 = session_without_pipeline.create_texture(&tex_desc).unwrap();
        let slot2 = Arc::new(Mutex::new(Some(Arc::clone(&session_without_pipeline))));
        let mut guard2 = SessionHostShutdownGuard {
            host: Some(Arc::clone(&session_without_pipeline)),
            renderdoc_target_guard: None,
            slot: Arc::clone(&slot2),
            frame_sink: None,
            native_attached: None,
            cache_savers: CacheSaverSlots::new(),
            telemetry: None,
            quiesce: true,
        };
        guard2.shutdown_now(true);
        assert!(raw_without_pipeline.texture_desc(tex2).is_ok());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn flush_captures_vk_pipeline_feedback_once_without_affecting_is_empty() {
        let slots = CacheSaverSlots::new();
        let telemetry = Arc::new(Mutex::new(LaunchSessionTelemetry::default()));
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_bg = Arc::clone(&calls);
        let expected = VkPipelineFeedbackSummary {
            physical_mesh_ok: 7,
            physical_mesh_err: 1,
            vk_create_mesh_pipelines_ns: 12_345,
            feedback_valid_graphics: 20,
            feedback_cache_hit_graphics: 15,
            feedback_cache_miss_graphics: 5,
            feedback_duration_ns_graphics: 99_000,
            ..VkPipelineFeedbackSummary::default()
        };
        slots.set_vk_pipeline_feedback_fn(move || {
            calls_bg.fetch_add(1, Ordering::AcqRel);
            expected
        });
        assert!(
            slots.is_empty(),
            "feedback callback must not force pre-flush texture release"
        );
        slots.flush(Some(&telemetry));
        slots.flush(Some(&telemetry));
        assert_eq!(calls.load(Ordering::Acquire), 1);
        assert_eq!(
            telemetry.lock().unwrap().vk_pipeline_feedback,
            Some(expected)
        );
    }

    #[test]
    fn flush_logs_zero_hit_pipeline_cache_warning_once_when_retained_and_zero_hits() {
        use crate::boot_summary::PipelineCacheSummary;
        use crate::pipeline_cache::PipelineCacheLoadOutcome;
        use gantry_host::vkhost::PipelineCacheInitStatus;

        let retained_summary = PipelineCacheSummary::from_init_status(
            PipelineCacheInitStatus::Accepted {
                supplied_bytes: 4096,
                post_init_bytes: Some(4096),
                empty_baseline_bytes: Some(52),
            },
            PipelineCacheLoadOutcome::Loaded,
        );
        assert_eq!(retained_summary.driver_retained_data, Some(true));

        // 0 graphics hits across >= 20 valid graphics pipelines -> emits warning once into logs.
        let slots = CacheSaverSlots::new();
        let logs = Arc::new(Mutex::new(Vec::<String>::new()));
        let telemetry = Arc::new(Mutex::new(LaunchSessionTelemetry {
            pipeline_cache_summary: Some(retained_summary.clone()),
            ..LaunchSessionTelemetry::default()
        }));
        slots.set_logs(Arc::clone(&logs));
        slots.set_vk_pipeline_feedback_fn(|| VkPipelineFeedbackSummary {
            feedback_valid_graphics: 25,
            feedback_cache_hit_graphics: 0,
            ..VkPipelineFeedbackSummary::default()
        });
        assert!(slots.is_empty());
        slots.flush(Some(&telemetry));
        slots.flush(Some(&telemetry));
        let recorded = logs.lock().unwrap();
        assert_eq!(recorded.len(), 1);
        assert!(recorded[0].contains("possible VkPipelineCache key mismatch"));
        assert!(recorded[0].contains("feedback_valid_graphics=25"));

        // Nonzero graphics hits -> no warning logged.
        let slots_ok = CacheSaverSlots::new();
        let logs_ok = Arc::new(Mutex::new(Vec::<String>::new()));
        let telemetry_ok = Arc::new(Mutex::new(LaunchSessionTelemetry {
            pipeline_cache_summary: Some(retained_summary),
            ..LaunchSessionTelemetry::default()
        }));
        slots_ok.set_logs(Arc::clone(&logs_ok));
        slots_ok.set_vk_pipeline_feedback_fn(|| VkPipelineFeedbackSummary {
            feedback_valid_graphics: 25,
            feedback_cache_hit_graphics: 1,
            ..VkPipelineFeedbackSummary::default()
        });
        slots_ok.flush(Some(&telemetry_ok));
        assert!(logs_ok.lock().unwrap().is_empty());
    }

    #[test]
    fn a_close_during_a_running_title_writes_both_caches_without_waiting_for_the_guest() {
        let dir = unique_temp_dir("close-running");
        let pipeline_path = dir.join("vk_pipeline_cache.bin");
        let shader_path = dir.join("vk_pipeline_cache.spvcache");
        let mut session = crate::runtime::tests::empty_test_launch_session();
        session
            .cache_savers
            .set_shader(make_dirty_shader_saver(&shader_path));
        session
            .cache_savers
            .set_pipeline(PipelineCacheSaver::with_fetcher(
                pipeline_path.clone(),
                || Ok(b"RUNNING_PIPELINE".to_vec()),
                |_| {},
            ));
        // A guest that goes on until the process would end.
        let ended = Arc::new(AtomicBool::new(false));
        let ended_guest = Arc::clone(&ended);
        session.join_handle = Some(std::thread::spawn(move || {
            while !ended_guest.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(2));
            }
        }));

        session.frame_sink.request_exit();
        session.stop();

        assert!(session.flush_caches(Duration::from_secs(5)));
        assert!(session.wait_for_teardown(Duration::from_secs(5)));
        assert_eq!(std::fs::read(&pipeline_path).unwrap(), b"RUNNING_PIPELINE");
        assert!(shader_path.exists());
        ended.store(true, Ordering::Release);
        let _ = std::fs::remove_dir_all(dir);
    }
}
