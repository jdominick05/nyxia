use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::{Duration, Instant};

use gantry_host_api::TextureId;
use gantry_host_api::resource::ResourceState;

use crate::native_present::NativeSwapchainPresenter;

use super::present_ring::{
    PRESENT_INTERVAL_RING_CAPACITY, PresentIntervalCursor, PresentIntervalDrain,
    PresentIntervalRing,
};

/// A single RGBA8 frame published by [`super::IDXGISwapChain3`] `Present`.
#[derive(Clone, Debug, PartialEq)]
pub struct PresentedFrame {
    /// Frame width in pixels.
    pub width: u32,
    /// Frame height in pixels.
    pub height: u32,
    /// Tightly-packed `RGBA8` pixel data (`width * height * 4` bytes).
    pub rgba8: Vec<u8>,
    /// Zero-based presented frame index.
    pub frame_index: u64,
    /// Elapsed milliseconds since swapchain creation.
    pub elapsed_ms: f64,
}

/// Returns `true` if any 4-byte RGBA pixel in `rgba` has a non-zero RGB channel (`r`, `g`, or `b`).
///
/// Alpha is ignored, so both `[0, 0, 0, 0]` and `[0, 0, 0, 255]` count as black. Trailing bytes
/// that do not form a complete 4-byte pixel are ignored.
#[must_use]
pub fn frame_has_nonblack_rgb(rgba: &[u8]) -> bool {
    const RGB_PAIR_MASK: u64 = 0x00FF_FFFF_00FF_FFFF;
    let mut chunks = rgba.chunks_exact(8);
    if chunks.any(|chunk| {
        let pair = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        (pair & RGB_PAIR_MASK) != 0
    }) {
        return true;
    }
    chunks
        .remainder()
        .chunks_exact(4)
        .any(|px| (px[0] | px[1] | px[2]) != 0)
}

/// Readback demand bit: capture the very first presented frame synchronously.
const READBACK_DEMAND_FIRST_FRAME: u8 = 1 << 0;
/// Readback demand bit: capture frames via async 2-slot ring until a non-black RGB frame latches.
const READBACK_DEMAND_FIRST_NONBLACK: u8 = 1 << 1;
/// Readback demand bit: continuous async ring-buffered readback while a consumer holds a guard.
const READBACK_DEMAND_CONTINUOUS: u8 = 1 << 2;
/// One-shot demand mask requiring synchronous frame-0 capture.
const READBACK_DEMAND_SYNC_MASK: u8 = READBACK_DEMAND_FIRST_FRAME;

/// RAII guard keeping continuous readback enabled on a [`FrameSink`] while alive.
///
/// Multiple guards may be held concurrently; continuous readback remains active until the
/// last guard drops.
pub struct FrameSinkReadbackGuard {
    sink: Arc<FrameSink>,
}

impl FrameSinkReadbackGuard {
    /// Say why frames are wanted, for the slow-frame report.
    pub fn set_reason(&self, reason: &'static str) {
        let mut guard = self.sink.inner.lock().unwrap_or_else(|p| p.into_inner());
        guard.readback_reason = reason;
    }
}

impl Drop for FrameSinkReadbackGuard {
    fn drop(&mut self) {
        self.sink.release_continuous_readback();
    }
}

/// One-shot presentation milestone emitted by [`FrameSink`] to an optional observer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameSinkMilestone {
    /// First frame presented through this sink (zero-readback or readback path).
    FirstPresented,
    /// First presented frame at which observed GPU draws or dispatches exceeded the sink baseline.
    FirstFrameWithDrawsOrDispatches,
    /// First non-black frame observed while readback capture was already active (zero new readback).
    FirstNonBlack,
}

type FrameSinkMilestoneObserver = Arc<dyn Fn(FrameSinkMilestone, Instant) + Send + Sync>;
type FrameSinkPresentObserver = Arc<dyn Fn(u64, Instant) + Send + Sync>;

/// Pause taken by a `Present` that does no GPU work, so the guest's frame loop does not spin
/// while the session closes.
pub(crate) const QUIET_PRESENT_PACE: Duration = Duration::from_millis(16);

/// The OS thread id, as `[nyxia-veh]` lines print it (`0` off Windows).
fn current_os_thread_id() -> u32 {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentThreadId() -> u32;
        }
        // SAFETY: `GetCurrentThreadId` takes no arguments and cannot fail.
        unsafe { GetCurrentThreadId() }
    }
    #[cfg(not(windows))]
    {
        0
    }
}

pub(super) struct FrameSinkInner {
    latest: Option<PresentedFrame>,
    count: u64,
    retain_first_frame: bool,
    first_frame: Option<Arc<PresentedFrame>>,
    retain_first_nonblack_frame: bool,
    first_nonblack_frame: Option<(u64, Arc<PresentedFrame>)>,
    continuous_readers: usize,
    /// Why the newest continuous-readback holder wants frames; reported by `frame_cost`.
    readback_reason: &'static str,
    pub(super) readback_flushers: Vec<Weak<dyn Fn() + Send + Sync>>,
    stop_listeners: Vec<Weak<dyn Fn() + Send + Sync>>,
    baseline_draws_and_dispatches: u64,
    last_present_at: Option<Instant>,
    first_presented_at: Option<Instant>,
    first_frame_with_draws_or_dispatches_at: Option<Instant>,
    first_nonblack_at: Option<Instant>,
    milestone_observer: Option<FrameSinkMilestoneObserver>,
    present_observer: Option<FrameSinkPresentObserver>,
}

/// Thread-safe cross-platform frame sink receiving presented swapchain frames.
pub struct FrameSink {
    pub(super) inner: Mutex<FrameSinkInner>,
    /// Atomic mirror of `inner.count` written with `Ordering::Release` under `inner` and read
    /// lock-free with `Ordering::Acquire` by [`Self::frame_count`].
    frame_count: AtomicU64,
    present_intervals: PresentIntervalRing<PRESENT_INTERVAL_RING_CAPACITY>,
    native_presenter: Mutex<Option<Arc<NativeSwapchainPresenter>>>,
    has_native_presenter: AtomicBool,
    has_present_observer: AtomicBool,
    cv: Condvar,
    stop_requested: AtomicBool,
    exit_requested: AtomicBool,
    present_after_exit_logged: AtomicBool,
    readback_demand: AtomicU8,
}

impl Default for FrameSink {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameSink {
    /// Create an empty [`FrameSink`] with readback disabled (`demand == 0`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(FrameSinkInner {
                latest: None,
                count: 0,
                retain_first_frame: false,
                first_frame: None,
                retain_first_nonblack_frame: false,
                first_nonblack_frame: None,
                continuous_readers: 0,
                readback_reason: "continuous",
                readback_flushers: Vec::new(),
                stop_listeners: Vec::new(),
                baseline_draws_and_dispatches: crate::trace::observed_gpu_draw_and_dispatch_count(),
                last_present_at: None,
                first_presented_at: None,
                first_frame_with_draws_or_dispatches_at: None,
                first_nonblack_at: None,
                milestone_observer: None,
                present_observer: None,
            }),
            frame_count: AtomicU64::new(0),
            present_intervals: PresentIntervalRing::new(),
            native_presenter: Mutex::new(None),
            has_native_presenter: AtomicBool::new(false),
            has_present_observer: AtomicBool::new(false),
            cv: Condvar::new(),
            stop_requested: AtomicBool::new(false),
            exit_requested: AtomicBool::new(false),
            present_after_exit_logged: AtomicBool::new(false),
            readback_demand: AtomicU8::new(0),
        }
    }

    /// Attach or detach a GPU-resident [`NativeSwapchainPresenter`] for zero-readback presentation.
    pub fn set_native_presenter(&self, presenter: Option<Arc<NativeSwapchainPresenter>>) {
        let mut guard = self
            .native_presenter
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        self.has_native_presenter
            .store(presenter.is_some(), Ordering::Release);
        *guard = presenter;
    }

    /// Return the currently attached [`NativeSwapchainPresenter`], if any.
    #[must_use]
    pub fn native_presenter(&self) -> Option<Arc<NativeSwapchainPresenter>> {
        if !self.has_native_presenter.load(Ordering::Acquire) {
            return None;
        }
        self.native_presenter
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    /// Returns `true` when any readback consumer (one-shot dump or continuous guard) is active.
    #[must_use]
    #[inline]
    pub fn needs_readback(&self) -> bool {
        self.readback_demand.load(Ordering::Acquire) != 0
    }

    /// Returns `true` when a one-shot synchronous capture (`FIRST_FRAME`) is still pending and
    /// requires immediate frame-0 harvest.
    #[must_use]
    #[inline]
    pub fn needs_sync_readback(&self) -> bool {
        (self.readback_demand.load(Ordering::Acquire) & READBACK_DEMAND_SYNC_MASK) != 0
    }

    /// Returns `true` while at least one [`FrameSinkReadbackGuard`] keeps continuous readback active.
    #[must_use]
    #[inline]
    pub fn is_continuous_readback(&self) -> bool {
        (self.readback_demand.load(Ordering::Acquire) & READBACK_DEMAND_CONTINUOUS) != 0
    }

    /// Raw readback demand bitmask snapshot (useful for diagnostics and tests).
    #[must_use]
    #[inline]
    pub fn readback_demand_bits(&self) -> u8 {
        self.readback_demand.load(Ordering::Acquire)
    }

    /// Acquire a refcounted RAII guard enabling continuous readback on this sink.
    ///
    /// While one or more guards are alive, presentation uses async ring-buffered readback
    /// (unless a one-shot synchronous capture is also pending). Dropping the final guard clears
    /// the continuous demand bit so subsequent presents return to the zero-readback fast path.
    #[must_use]
    pub fn acquire_continuous_readback(self: &Arc<Self>) -> FrameSinkReadbackGuard {
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let prev = guard.continuous_readers;
        guard.continuous_readers = prev.saturating_add(1);
        if prev == 0 {
            self.readback_demand
                .fetch_or(READBACK_DEMAND_CONTINUOUS, Ordering::Release);
        }
        drop(guard);
        FrameSinkReadbackGuard {
            sink: Arc::clone(self),
        }
    }

    fn release_continuous_readback(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        debug_assert!(guard.continuous_readers > 0, "continuous_readers underflow");
        guard.continuous_readers = guard.continuous_readers.saturating_sub(1);
        if guard.continuous_readers == 0 {
            self.readback_demand
                .fetch_and(!READBACK_DEMAND_CONTINUOUS, Ordering::Release);
        }
    }

    /// Register (or clear) an observer invoked at most once per [`FrameSinkMilestone`].
    ///
    /// Any milestones already latched before registration are replayed immediately after releasing
    /// the sink lock so late observers never miss early frames. Note that
    /// [`FrameSinkMilestone::FirstNonBlack`] only scans pixels and latches while an observer is
    /// registered or first-nonblack frame retention (`enable_first_nonblack_frame_capture`) is
    /// active, avoiding unnecessary full-frame scans on unobserved readback publishes.
    pub fn set_milestone_observer(
        &self,
        observer: Option<Arc<dyn Fn(FrameSinkMilestone, Instant) + Send + Sync>>,
    ) {
        let mut replay: [Option<(FrameSinkMilestone, Instant)>; 3] = [None; 3];
        let mut replay_len = 0usize;
        {
            let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            guard.milestone_observer = observer.clone();
            if observer.is_some() {
                if let Some(ts) = guard.first_presented_at {
                    replay[replay_len] = Some((FrameSinkMilestone::FirstPresented, ts));
                    replay_len += 1;
                }
                if let Some(ts) = guard.first_frame_with_draws_or_dispatches_at {
                    replay[replay_len] =
                        Some((FrameSinkMilestone::FirstFrameWithDrawsOrDispatches, ts));
                    replay_len += 1;
                }
                if let Some(ts) = guard.first_nonblack_at {
                    replay[replay_len] = Some((FrameSinkMilestone::FirstNonBlack, ts));
                    replay_len += 1;
                }
            }
        }
        if let Some(obs) = observer {
            for item in replay.into_iter().take(replay_len).flatten() {
                obs(item.0, item.1);
            }
        }
    }

    /// Register (or clear) an opt-in per-present observer invoked with `(frame_index, timestamp)`
    /// on both zero-readback ([`Self::advance_without_readback`]) and readback
    /// (`publish_with_meta`) presentation paths.
    ///
    /// Shares the single per-present timestamp recorded into [`Self::drain_present_intervals`].
    /// The callback itself is disabled by default so normal gameplay incurs no observer dispatch.
    pub fn set_present_observer(&self, observer: Option<Arc<dyn Fn(u64, Instant) + Send + Sync>>) {
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        self.has_present_observer
            .store(observer.is_some(), Ordering::Release);
        guard.present_observer = observer;
    }

    /// Drain newly recorded inter-present intervals without blocking the presenting thread and
    /// without heap allocation.
    ///
    /// Readers keep a [`PresentIntervalCursor`] across repaints. Intervals overwritten in the
    /// fixed ring before being drained are counted in [`PresentIntervalDrain::dropped`].
    pub fn drain_present_intervals(
        &self,
        cursor: &mut PresentIntervalCursor,
        on_interval: impl FnMut(Duration),
    ) -> PresentIntervalDrain {
        self.present_intervals.drain(cursor, on_interval)
    }

    /// Clear the inter-present timing anchor across a pause so the first frame presented after
    /// resuming re-anchors timing instead of recording the pause span as one giant frame.
    pub fn note_present_pause(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        guard.last_present_at = None;
    }

    fn record_present_interval_locked(&self, guard: &mut FrameSinkInner, at: Instant) {
        if let Some(prev) = guard.last_present_at {
            if at >= prev {
                self.present_intervals
                    .push(at.saturating_duration_since(prev));
                guard.last_present_at = Some(at);
            }
        } else {
            guard.last_present_at = Some(at);
        }
    }

    /// Advance the presented frame count and wake waiting consumers without GPU readback.
    ///
    /// Used on the zero-readback fast path when [`Self::needs_readback`] is `false`.
    pub fn advance_without_readback(&self) {
        self.advance_without_readback_inner(None);
    }

    /// Like [`Self::advance_without_readback`], using an explicit presentation timestamp.
    pub fn advance_without_readback_at(&self, at: Instant) {
        self.advance_without_readback_inner(Some(at));
    }

    fn advance_without_readback_inner(&self, presented_at: Option<Instant>) {
        let _cost = crate::frame_cost::scope(crate::frame_cost::Category::PresentSink);
        let mut fired: [Option<(FrameSinkMilestone, Instant)>; 2] = [None; 2];
        let mut fired_len = 0usize;
        let (observer, present_event) = {
            let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            let prev_count = guard.count;
            let next_count = prev_count.saturating_add(1);
            guard.count = next_count;
            self.frame_count.store(next_count, Ordering::Release);
            // If first-frame capture raced after frame 0 started bypassing readback, avoid leaving
            // the one-shot demand bit permanently set.
            if guard.count > 0 || guard.first_frame.is_some() {
                self.readback_demand
                    .fetch_and(!READBACK_DEMAND_FIRST_FRAME, Ordering::Release);
            }
            let now = presented_at.unwrap_or_else(Instant::now);
            self.record_present_interval_locked(&mut guard, now);
            if guard.first_presented_at.is_none() {
                guard.first_presented_at = Some(now);
                fired[fired_len] = Some((FrameSinkMilestone::FirstPresented, now));
                fired_len += 1;
            }
            if guard.first_frame_with_draws_or_dispatches_at.is_none()
                && crate::trace::observed_gpu_draw_and_dispatch_count()
                    > guard.baseline_draws_and_dispatches
            {
                guard.first_frame_with_draws_or_dispatches_at = Some(now);
                fired[fired_len] = Some((FrameSinkMilestone::FirstFrameWithDrawsOrDispatches, now));
                fired_len += 1;
            }
            let present_event = if self.has_present_observer.load(Ordering::Acquire) {
                guard
                    .present_observer
                    .clone()
                    .map(|obs| (obs, prev_count, now))
            } else {
                None
            };
            self.cv.notify_all();
            let milestone_obs = if fired_len > 0 {
                guard.milestone_observer.clone()
            } else {
                None
            };
            (milestone_obs, present_event)
        };
        if let Some(obs) = observer {
            for item in fired.into_iter().take(fired_len).flatten() {
                obs(item.0, item.1);
            }
        }
        if let Some((obs, frame_index, ts)) = present_event {
            obs(frame_index, ts);
        }
    }

    /// Opt in to retaining the very first published frame immutably on the `0 -> 1` publish
    /// transition. Disabled by default so GUI runs incur zero extra frame retention memory.
    pub fn enable_first_frame_capture(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        guard.retain_first_frame = true;
        if guard.count == 0 && guard.first_frame.is_none() {
            self.readback_demand
                .fetch_or(READBACK_DEMAND_FIRST_FRAME, Ordering::Release);
        }
    }

    /// Return the immutably retained first published frame, if capture was enabled before frame #0
    /// was published and at least one frame has been received.
    #[must_use]
    pub fn first_frame(&self) -> Option<Arc<PresentedFrame>> {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .first_frame
            .clone()
    }

    /// Opt in to retaining the first published frame with any non-black RGB pixel (`r | g | b != 0`),
    /// along with its 0-based presented frame index. Disabled by default for zero overhead.
    pub fn enable_first_nonblack_frame_capture(&self) {
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        guard.retain_first_nonblack_frame = true;
        if guard.first_nonblack_frame.is_none() {
            self.readback_demand
                .fetch_or(READBACK_DEMAND_FIRST_NONBLACK, Ordering::Release);
        }
    }

    /// Return the immutably retained first non-black published frame and its 0-based presented
    /// frame index, if capture was enabled before it was published and one has been received.
    #[must_use]
    pub fn first_nonblack_frame(&self) -> Option<(u64, Arc<PresentedFrame>)> {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .first_nonblack_frame
            .clone()
    }

    /// Return `true` once a non-black published frame has been latched (with
    /// [`Self::enable_first_nonblack_frame_capture`] enabled), without cloning the retained frame.
    #[must_use]
    pub fn has_first_nonblack_frame(&self) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .first_nonblack_frame
            .is_some()
    }

    /// Block until a non-black frame has been latched (with
    /// [`Self::enable_first_nonblack_frame_capture`] enabled), `request_stop` is called, or
    /// `timeout` expires.
    #[must_use]
    pub fn wait_for_first_nonblack_frame(
        &self,
        timeout: Duration,
    ) -> Option<(u64, Arc<PresentedFrame>)> {
        let deadline = Instant::now() + timeout;
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        while guard.first_nonblack_frame.is_none() && !self.stop_requested.load(Ordering::Acquire) {
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            let (next_guard, res) = self
                .cv
                .wait_timeout(guard, deadline.saturating_duration_since(now))
                .unwrap_or_else(|p| p.into_inner());
            guard = next_guard;
            if res.timed_out() && guard.first_nonblack_frame.is_none() {
                return None;
            }
        }
        guard.first_nonblack_frame.clone()
    }

    /// Register a non-owning readback-flusher callback invoked by
    /// [`Self::flush_pending_readbacks`].
    ///
    /// Dead weak entries from dropped queues or swapchains are pruned on registration and flush.
    pub fn register_readback_flusher(&self, flusher: Weak<dyn Fn() + Send + Sync>) {
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        guard.readback_flushers.retain(|w| w.strong_count() > 0);
        if flusher.strong_count() > 0 && !guard.readback_flushers.iter().any(|w| w.ptr_eq(&flusher))
        {
            guard.readback_flushers.push(flusher);
        }
    }

    /// Drain all registered live async readback rings and publish harvested frames.
    ///
    /// Snapshots live flushers under the sink lock and releases it before invoking callbacks so
    /// each flusher can publish harvested frames without deadlocking. Dead weak entries are pruned
    /// automatically.
    pub fn flush_pending_readbacks(&self) {
        let flushers: Vec<Arc<dyn Fn() + Send + Sync>> = {
            let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            let mut live = Vec::with_capacity(guard.readback_flushers.len());
            guard.readback_flushers.retain(|w| match w.upgrade() {
                Some(f) => {
                    live.push(f);
                    true
                }
                None => false,
            });
            live
        };
        for flusher in flushers {
            flusher();
        }
    }

    /// Register a non-owning stop listener invoked by [`Self::request_stop`].
    ///
    /// If [`Self::request_stop`] has already been called, the listener is invoked immediately
    /// after releasing the sink lock. Dead weak entries are pruned on registration and stop.
    pub fn register_stop_listener(&self, listener: Weak<dyn Fn() + Send + Sync>) {
        let call_now = {
            let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            guard.stop_listeners.retain(|w| w.strong_count() > 0);
            if listener.strong_count() > 0
                && !guard.stop_listeners.iter().any(|w| w.ptr_eq(&listener))
            {
                guard.stop_listeners.push(listener.clone());
            }
            self.stop_requested.load(Ordering::Acquire)
        };
        if call_now && let Some(cb) = listener.upgrade() {
            cb();
        }
    }

    /// Signal the swapchain to stop presenting (`Present` returns `DXGI_ERROR_DEVICE_REMOVED`)
    /// and notify any registered stop listeners (such as [`crate::frame_pacer::FramePacer`]).
    pub fn request_stop(&self) {
        let listeners: Vec<Arc<dyn Fn() + Send + Sync>> = {
            let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            self.stop_requested.store(true, Ordering::Release);
            self.cv.notify_all();
            let mut live = Vec::with_capacity(guard.stop_listeners.len());
            guard.stop_listeners.retain(|w| match w.upgrade() {
                Some(cb) => {
                    live.push(cb);
                    true
                }
                None => false,
            });
            live
        };
        for cb in listeners {
            cb();
        }
    }

    /// Returns `true` if [`FrameSink::request_stop`] has been called.
    #[must_use]
    pub fn is_stop_requested(&self) -> bool {
        self.stop_requested.load(Ordering::Acquire)
    }

    /// [`Self::request_stop`], and additionally ask the host to close the session and exit
    /// (the `*_EXIT_AFTER_CAPTURE` hooks).
    pub fn request_exit(&self) {
        // Stored first so an observer of the stop never misses that an exit was asked for.
        self.exit_requested.store(true, Ordering::Release);
        self.request_stop();
    }

    /// Returns `true` if [`FrameSink::request_exit`] has been called. A plain
    /// [`FrameSink::request_stop`] (such as after a guest exit) does not set this.
    #[must_use]
    pub fn is_exit_requested(&self) -> bool {
        self.exit_requested.load(Ordering::Acquire)
    }

    /// Returns `true` while the calls a render loop makes must not fail because the session is
    /// closing: an exit was requested and the GPU has not reported a lost device.
    ///
    /// Present then succeeds without GPU work and `ExecuteCommandLists` submits nothing. Queue,
    /// fence and command list `Close`/`Reset` calls still reach the host, and only a closed
    /// session's refusal is hidden: every other failure is reported. Create calls still fail.
    ///
    /// An app that is ending the process asks for it: a capture that is done, a `--launch` window
    /// that is closed or timed out, and the app's own exit. A plain stop (return to the library,
    /// restart, guest exit) and a real device loss keep reporting failures, so that the title's
    /// render loop can end.
    #[must_use]
    pub fn is_quiet_exit(&self) -> bool {
        self.is_exit_requested() && !crate::frame_cost::device_lost()
    }

    /// Print one line for the first `Present` after an exit request, naming the calling thread.
    pub(crate) fn note_present_after_exit(&self) {
        if !self.is_exit_requested() || self.present_after_exit_logged.swap(true, Ordering::AcqRel)
        {
            return;
        }
        eprintln!(
            "[nyxia-d3d12] first Present after exit request tid={} quiet={}",
            current_os_thread_id(),
            self.is_quiet_exit()
        );
    }

    /// Publish a newly presented frame and wake any waiting consumers.
    pub fn publish(&self, frame: PresentedFrame) {
        self.publish_with_meta_at(frame, None, None, None);
    }

    /// Like [`Self::publish`], using an explicit presentation timestamp.
    pub fn publish_at(&self, frame: PresentedFrame, at: Instant) {
        self.publish_with_meta_at(frame, None, None, Some(at));
    }

    /// Publish a newly presented frame with optional opaque host texture ID and tracked state
    /// metadata used only for bounded `present_readback` trace lines.
    pub(crate) fn publish_with_meta(
        &self,
        frame: PresentedFrame,
        tex_id: Option<TextureId>,
        tex_state: Option<ResourceState>,
    ) {
        self.publish_with_meta_at(frame, tex_id, tex_state, None);
    }

    /// Like [`Self::publish_with_meta`], optionally supplying the timestamp captured when the
    /// frame was presented (for example from an async readback ring).
    pub(crate) fn publish_with_meta_at(
        &self,
        frame: PresentedFrame,
        tex_id: Option<TextureId>,
        tex_state: Option<ResourceState>,
        presented_at: Option<Instant>,
    ) {
        let _cost = crate::frame_cost::scope(crate::frame_cost::Category::PresentSink);
        crate::trace::trace_present_readback_sample_with_meta(
            frame.frame_index,
            frame.width,
            frame.height,
            &frame.rgba8,
            tex_id.map(crate::trace::opaque_texture_id),
            tex_state.map(crate::trace::resource_state_name),
        );
        let mut fired: [Option<(FrameSinkMilestone, Instant)>; 3] = [None; 3];
        let mut fired_len = 0usize;
        let (observer, present_event) = {
            let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            let prev_count = guard.count;
            let now = presented_at.unwrap_or_else(Instant::now);
            self.record_present_interval_locked(&mut guard, now);
            let mut captured: Option<Arc<PresentedFrame>> = None;
            if guard.retain_first_frame && prev_count == 0 && guard.first_frame.is_none() {
                let arc = Arc::new(frame.clone());
                guard.first_frame = Some(Arc::clone(&arc));
                captured = Some(arc);
            }
            let check_nonblack_for_capture =
                guard.retain_first_nonblack_frame && guard.first_nonblack_frame.is_none();
            let check_nonblack_for_milestone =
                guard.milestone_observer.is_some() && guard.first_nonblack_at.is_none();
            let is_nonblack = if check_nonblack_for_capture || check_nonblack_for_milestone {
                frame_has_nonblack_rgb(&frame.rgba8)
            } else {
                false
            };
            let record_nonblack_milestone = guard.first_nonblack_at.is_none() && is_nonblack;
            if check_nonblack_for_capture && is_nonblack {
                let arc = captured.unwrap_or_else(|| Arc::new(frame.clone()));
                guard.first_nonblack_frame = Some((prev_count, arc));
            }
            if guard.first_presented_at.is_none() {
                guard.first_presented_at = Some(now);
                fired[fired_len] = Some((FrameSinkMilestone::FirstPresented, now));
                fired_len += 1;
            }
            if guard.first_frame_with_draws_or_dispatches_at.is_none()
                && crate::trace::observed_gpu_draw_and_dispatch_count()
                    > guard.baseline_draws_and_dispatches
            {
                guard.first_frame_with_draws_or_dispatches_at = Some(now);
                fired[fired_len] = Some((FrameSinkMilestone::FirstFrameWithDrawsOrDispatches, now));
                fired_len += 1;
            }
            if record_nonblack_milestone {
                guard.first_nonblack_at = Some(now);
                fired[fired_len] = Some((FrameSinkMilestone::FirstNonBlack, now));
                fired_len += 1;
            }
            let present_event = if self.has_present_observer.load(Ordering::Acquire) {
                guard
                    .present_observer
                    .clone()
                    .map(|obs| (obs, prev_count, now))
            } else {
                None
            };
            let mut clear_mask = 0u8;
            if guard.first_frame.is_some() || prev_count > 0 || !guard.retain_first_frame {
                clear_mask |= READBACK_DEMAND_FIRST_FRAME;
            }
            if guard.first_nonblack_frame.is_some() || !guard.retain_first_nonblack_frame {
                clear_mask |= READBACK_DEMAND_FIRST_NONBLACK;
            }
            if clear_mask != 0 {
                self.readback_demand
                    .fetch_and(!clear_mask, Ordering::Release);
            }
            guard.latest = Some(frame);
            let next_count = prev_count.saturating_add(1);
            guard.count = next_count;
            self.frame_count.store(next_count, Ordering::Release);
            self.cv.notify_all();
            let milestone_obs = if fired_len > 0 {
                guard.milestone_observer.clone()
            } else {
                None
            };
            (milestone_obs, present_event)
        };
        if let Some(obs) = observer {
            for item in fired.into_iter().take(fired_len).flatten() {
                obs(item.0, item.1);
            }
        }
        if let Some((obs, frame_index, ts)) = present_event {
            obs(frame_index, ts);
        }
    }

    /// Why presented frames are being read back right now.
    #[must_use]
    pub fn readback_reason(&self) -> &'static str {
        let guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if guard.continuous_readers > 0 {
            guard.readback_reason
        } else {
            "first_frame_capture"
        }
    }

    /// Index of [`Self::latest_frame`], without copying its pixels.
    #[must_use]
    pub fn latest_frame_index(&self) -> Option<u64> {
        let guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        guard.latest.as_ref().map(|f| f.frame_index)
    }

    /// [`Self::latest_frame`] only when its index differs from `seen`, so a consumer that polls
    /// does not copy a full frame it already has.
    #[must_use]
    pub fn latest_frame_if_newer(&self, seen: Option<u64>) -> Option<PresentedFrame> {
        let guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        guard
            .latest
            .as_ref()
            .filter(|f| Some(f.frame_index) != seen)
            .cloned()
    }

    /// Non-blocking snapshot of the latest presented frame, if any.
    #[must_use]
    pub fn latest_frame(&self) -> Option<PresentedFrame> {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .latest
            .clone()
    }

    /// Total number of frames published to this sink (lock-free).
    #[must_use]
    pub fn frame_count(&self) -> u64 {
        self.frame_count.load(Ordering::Acquire)
    }

    /// Block until at least `min_frame_count` frames have been published, `request_stop` is
    /// called, or `timeout` expires.
    #[must_use]
    pub fn wait_for_frame(
        &self,
        min_frame_count: u64,
        timeout: Duration,
    ) -> Option<PresentedFrame> {
        let deadline = Instant::now() + timeout;
        let mut guard = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        while guard.count < min_frame_count && !self.stop_requested.load(Ordering::Acquire) {
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            let (next_guard, res) = self
                .cv
                .wait_timeout(guard, deadline.saturating_duration_since(now))
                .unwrap_or_else(|p| p.into_inner());
            guard = next_guard;
            if res.timed_out() && guard.count < min_frame_count {
                return None;
            }
        }
        if guard.count < min_frame_count {
            None
        } else {
            guard.latest.clone()
        }
    }
}
