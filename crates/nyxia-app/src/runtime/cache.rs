use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::pipeline_cache::{PipelineCacheSaver, ShaderCacheSaver};
use nyxia_d3d12::{FrameSink, SessionHostGpu};

use super::launch::LaunchSessionTelemetry;

#[derive(Default)]
struct CacheSaverState {
    pipeline: Option<PipelineCacheSaver>,
    shader: Option<ShaderCacheSaver>,
    last_shader_checkpoint: Option<Arc<Mutex<Option<nyxia_d3d12::ShaderDiskCacheSaveOutcome>>>>,
    active_flushes: usize,
}

/// Shared one-shot slots coordinating [`PipelineCacheSaver`] and [`ShaderCacheSaver`] teardown
/// between [`super::launch::LaunchSession::stop`] (and its reaper thread) and [`SessionHostShutdownGuard`].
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
        let checkpoint_handle = saver.last_saved_outcome_handle();
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        state.last_shader_checkpoint = Some(checkpoint_handle);
        state.shader = Some(saver);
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

pub(super) struct SessionHostShutdownGuard {
    pub(super) host: Option<Arc<SessionHostGpu>>,
    pub(super) slot: Arc<Mutex<Option<Arc<SessionHostGpu>>>>,
    pub(super) frame_sink: Option<Arc<FrameSink>>,
    pub(super) native_attached: Option<Arc<AtomicBool>>,
    pub(super) cache_savers: Arc<CacheSaverSlots>,
    pub(super) telemetry: Option<Arc<Mutex<LaunchSessionTelemetry>>>,
    pub(super) quiesce: bool,
}

impl SessionHostShutdownGuard {
    pub(super) fn shutdown_now(&mut self, quiesce: bool) {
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
