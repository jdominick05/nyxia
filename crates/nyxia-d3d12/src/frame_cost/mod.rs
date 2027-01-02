//! Slow-frame accounting: where the time between two presented frames went.
//!
//! Scopes are exclusive: a nested scope's time is taken out of its parent, so the presenting
//! thread's categories, its remaining CPU time (`guest_cpu`) and the `unexplained` rest add up to
//! the frame time. Other threads run in parallel and are listed separately.
//!
//! A wait or submit nested inside a diagnostic scope is charged to that diagnostic, so the
//! diagnostic totals are what a run without them would not have paid on the CPU. They do not
//! include the GPU cost of instrumented shaders.
//!
//! Off until [`configure`] is called: a disabled [`scope`] is one relaxed atomic load.

mod cpu_clock;
mod faults;
pub mod gpu;
#[cfg(test)]
mod tests;
mod totals;

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use totals::CachePadded;

/// Environment variable setting the slow-frame limit in milliseconds (`0` turns accounting off).
pub const SLOW_FRAME_MS_ENV: &str = "NYXIA_SLOW_FRAME_MS";
/// Environment variable turning on per-dispatch, per-pass and per-queue GPU timing.
pub const GPU_FRAME_TIMES_ENV: &str = "NYXIA_GPU_FRAME_TIMES";
/// Environment variable adding copies, clears, barriers and counts to the GPU lines. `1` times
/// spans in even frames only, so that the odd ones show what the timing costs; `all` times every
/// frame. Turns GPU timing on by itself.
pub const GPU_BREAKDOWN_ENV: &str = "NYXIA_GPU_BREAKDOWN";
/// Default slow-frame limit.
pub const DEFAULT_SLOW_FRAME_MS: u64 = 250;
/// Slow frames kept for the summary, longest first.
pub const WORST_FRAMES_KEPT: usize = 16;

macro_rules! categories {
    ($($variant:ident => $name:literal),+ $(,)?) => {
        /// What a thread was doing.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Category { $($variant),+ }

        impl Category {
            /// Every category, in report order.
            pub const ALL: &'static [Category] = &[$(Category::$variant),+];

            /// Stable name used in log lines and the summary.
            #[must_use]
            pub const fn name(self) -> &'static str {
                match self { $(Category::$variant => $name),+ }
            }
        }
    };
}

categories! {
    Record => "record",
    Reset => "reset",
    Submit => "submit",
    Upload => "upload",
    ShadowReconcile => "shadow_reconcile",
    ShadowCopy => "shadow_copy",
    Descriptors => "descriptors",
    Replay => "replay",
    VkSubmit => "vk_submit",
    PipelineCreate => "pipeline_create",
    PipelineWait => "pipeline_wait",
    PsoCreate => "pso_create",
    Translate => "translate",
    TranslateWait => "translate_wait",
    HostAlloc => "host_alloc",
    TextureUpload => "texture_upload",
    TexturePinScan => "texture_pin_scan",
    TextureDetile => "texture_detile",
    TextureStaging => "texture_staging",
    TextureImageView => "texture_image_view",
    TextureSubmit => "texture_submit",
    TextureSubmitWait => "texture_submit_wait",
    TexturePrepare => "texture_prepare",
    DStorage => "dstorage",
    PresentLock => "present_lock",
    PresentAcquire => "present_acquire",
    PresentResize => "present_resize",
    PresentOverlay => "present_overlay",
    // Includes taking a command list from the presenter's ring, which never waits: a slot still
    // in flight is passed over for a fresh list.
    PresentRecord => "present_record",
    PresentTimestamps => "present_timestamps",
    VkPresent => "vk_present",
    PresentSink => "present_sink",
    PresentPacer => "present_pacer",
    GpuWait => "gpu_wait",
    GuestWaitGpu => "guest_wait_gpu",
    GuestWait => "guest_wait",
    GuestSleep => "guest_sleep",
    Pacing => "pacing",
    Present => "present",
    Readback => "readback",
    DiagSubmitScan => "diag_submit_scan",
    DiagValidate => "diag_validate",
    DiagTelemetry => "diag_telemetry",
    DiagCapture => "diag_capture",
    DiagLateWrite => "diag_late_write",
    DiagGpuTiming => "diag_gpu_timing",
}

const COUNT: usize = Category::ALL.len();

impl Category {
    /// `true` for work that only exists because a diagnostic is on.
    #[must_use]
    pub const fn is_diagnostic(self) -> bool {
        matches!(
            self,
            Category::DiagSubmitScan
                | Category::DiagValidate
                | Category::DiagTelemetry
                | Category::DiagCapture
                | Category::DiagLateWrite
                | Category::DiagGpuTiming
        )
    }

    /// How a scope's CPU cycles are accounted on the presenting thread (for `guest_cpu_ms`).
    ///
    /// Querying a thread's cycle count costs a few hundred nanoseconds, and non-presenting
    /// threads never compute `guest_cpu_ms`, so only the presenting thread asks the cycle clock
    /// and only for [`Clock::Measured`] categories whose own time can block or mix CPU and
    /// waiting, as uploads, resets and driver calls do. Pure-CPU categories use
    /// [`Clock::AllCpu`] (own wall time stands in for cycles); pure sleep, condvar, and mutex
    /// waits use [`Clock::OffCpu`] (zero own cycles, preserving any nested child cycles).
    const fn clock(self) -> Clock {
        match self {
            Category::Record | Category::TexturePinScan | Category::TextureDetile => Clock::AllCpu,
            Category::GuestWaitGpu
            | Category::GuestWait
            | Category::GuestSleep
            | Category::Pacing
            | Category::PipelineWait
            | Category::TranslateWait
            | Category::PresentLock
            | Category::TextureSubmitWait => Clock::OffCpu,
            _ => Clock::Measured,
        }
    }

    /// Categories that describe an idle thread: on threads other than the presenting one they
    /// are left out, or idle workers would swamp the parallel totals.
    const fn is_idle(self) -> bool {
        matches!(
            self,
            Category::GuestWaitGpu | Category::GuestWait | Category::GuestSleep
        )
    }
}

/// Milliseconds per category. A type of its own because an array of more than 32 elements has no
/// `Default`, which the structs that hold one derive.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CategoryMs(pub [f64; COUNT]);

impl Default for CategoryMs {
    fn default() -> Self {
        Self([0.0; COUNT])
    }
}

impl std::ops::Deref for CategoryMs {
    type Target = [f64; COUNT];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for CategoryMs {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// How a scope's CPU time is known.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Clock {
    Measured,
    AllCpu,
    OffCpu,
}

/// CPU cycles `open` used up to `now`, nested scopes included: they were `child_ns` long and
/// used `child_cycles`. An estimate covers only the scope's own time, so a wait nested in CPU
/// work is not counted as CPU.
fn cycles_used(open: &Open, end: u64, elapsed_ns: u64, child_ns: u64, child_cycles: u64) -> u64 {
    match open.category.clock() {
        Clock::Measured => {
            if open.measured {
                end.saturating_sub(open.cycles)
            } else {
                child_cycles
            }
        }
        Clock::AllCpu => {
            let own = elapsed_ns.saturating_sub(child_ns) as f64;
            child_cycles.saturating_add((own * cpu_clock::cycles_per_ms() / 1e6) as u64)
        }
        Clock::OffCpu => child_cycles,
    }
}

/// Read-mostly control flags kept on their own 128-byte cache line so counter writes on other
/// threads never invalidate the line loaded on every [`scope`] entry.
#[repr(align(128))]
struct Control {
    enabled: AtomicBool,
    limit_ms: AtomicU64,
    gpu_timing: AtomicBool,
    breakdown: AtomicU8,
    device_lost: AtomicBool,
    /// [`ThreadState::id`] of the presenting thread (`0` until the first present). Only this
    /// thread computes `guest_cpu_ms`, so only it queries the thread cycle clock inside scopes.
    present_thread: AtomicU64,
}

static CONTROL: Control = Control {
    enabled: AtomicBool::new(false),
    limit_ms: AtomicU64::new(DEFAULT_SLOW_FRAME_MS),
    gpu_timing: AtomicBool::new(false),
    breakdown: AtomicU8::new(Breakdown::Off as u8),
    device_lost: AtomicBool::new(false),
    present_thread: AtomicU64::new(0),
};

static FRAME_INDEX: CachePadded<AtomicU64> = CachePadded::new(AtomicU64::new(0));
static THREAD_IDS: CachePadded<AtomicU64> = CachePadded::new(AtomicU64::new(1));

#[inline]
fn is_presenting_thread(thread_id: u64) -> bool {
    CONTROL.present_thread.load(Ordering::Relaxed) == thread_id
}

#[cfg(test)]
thread_local! {
    static WALL_CLOCK_CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static THREAD_INITIALIZED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
fn wall_clock_calls() -> u64 {
    WALL_CLOCK_CALLS.get()
}

#[cfg(test)]
fn thread_state_initialized() -> bool {
    THREAD_INITIALIZED.get()
}

#[inline]
fn wall_clock_now() -> Instant {
    #[cfg(test)]
    WALL_CLOCK_CALLS.set(WALL_CLOCK_CALLS.get() + 1);
    Instant::now()
}

type ContextProbe = Box<dyn Fn() -> String + Send + Sync>;

fn context_probe() -> &'static Mutex<Option<ContextProbe>> {
    static PROBE: OnceLock<Mutex<Option<ContextProbe>>> = OnceLock::new();
    PROBE.get_or_init(|| Mutex::new(None))
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|p| p.into_inner())
}

#[derive(Clone, Copy)]
struct Open {
    category: Category,
    start: Instant,
    cycles: u64,
    measured: bool,
    child_ns: u64,
    child_cycles: u64,
}

struct ThreadState {
    id: u64,
    background: bool,
    stack: Vec<Open>,
    ns: [u64; COUNT],
    scoped_cycles: u64,
    /// GPU wait time by the category that waited.
    waits_ns: HashMap<&'static str, u64>,
    longest_wait: Option<(u64, &'static str, &'static str, u64)>,
    queue: &'static str,
    /// Cycle count at the last frame this thread closed.
    frame_cycles: u64,
    /// What this thread had published to its [`totals::ThreadTotals`] at its last closed frame.
    published_ns: [u64; COUNT],
    /// Per-thread 128-byte-aligned monotonic totals shared with frame readers.
    totals: Option<Arc<totals::ThreadTotals>>,
}

impl Drop for ThreadState {
    fn drop(&mut self) {
        if let Some(slot) = self.totals.take() {
            totals::retire(slot);
        }
    }
}

impl ThreadState {
    fn new() -> Self {
        #[cfg(test)]
        THREAD_INITIALIZED.set(true);
        Self {
            id: THREAD_IDS.fetch_add(1, Ordering::Relaxed),
            background: false,
            stack: Vec::with_capacity(8),
            ns: [0; COUNT],
            scoped_cycles: 0,
            waits_ns: HashMap::new(),
            longest_wait: None,
            queue: "-",
            frame_cycles: 0,
            published_ns: [0; COUNT],
            totals: None,
        }
    }

    #[inline]
    fn ensure_totals(&mut self) -> &totals::ThreadTotals {
        &**self.totals.get_or_insert_with(totals::register)
    }

    fn published_other_ns(&self) -> [u64; COUNT] {
        self.totals
            .as_deref()
            .map_or([0; COUNT], totals::ThreadTotals::other_ns_snapshot)
    }

    fn credit(&mut self, category: Category, ns: u64, cycles: u64) {
        if ns > 0 {
            let i = category as usize;
            self.ns[i] = self.ns[i].saturating_add(ns);
            if !self.background && !category.is_idle() {
                self.ensure_totals().add_other_ns(i, ns);
            }
        }
        if cycles > 0 {
            self.scoped_cycles = self.scoped_cycles.saturating_add(cycles);
        }
    }

    fn push_scope(&mut self, category: Category, now: Instant) {
        // A wait or submit a diagnostic causes is the diagnostic's cost.
        let parent = self.stack.last().map(|o| o.category);
        let category = match parent {
            Some(p)
                if p.is_diagnostic()
                    && matches!(category, Category::GpuWait | Category::VkSubmit) =>
            {
                p
            }
            _ => category,
        };
        let measured = category.clock() == Clock::Measured && is_presenting_thread(self.id);
        let cycles = if measured {
            cpu_clock::thread_cycles()
        } else {
            0
        };
        self.stack.push(Open {
            category,
            start: now,
            cycles,
            measured,
            child_ns: 0,
            child_cycles: 0,
        });
    }

    fn pop_scope(&mut self, now: Instant) {
        let Some(open) = self.stack.pop() else {
            return;
        };
        let elapsed = nanos(now.saturating_duration_since(open.start));
        let own_ns = elapsed.saturating_sub(open.child_ns);
        if is_presenting_thread(self.id) {
            let end = if open.measured {
                cpu_clock::thread_cycles()
            } else {
                0
            };
            let used = cycles_used(&open, end, elapsed, open.child_ns, open.child_cycles);
            self.credit(
                open.category,
                own_ns,
                used.saturating_sub(open.child_cycles),
            );
            if let Some(parent) = self.stack.last_mut() {
                parent.child_ns = parent.child_ns.saturating_add(elapsed);
                parent.child_cycles = parent.child_cycles.saturating_add(used);
            }
        } else {
            self.credit(open.category, own_ns, 0);
            if let Some(parent) = self.stack.last_mut() {
                parent.child_ns = parent.child_ns.saturating_add(elapsed);
            }
        }
    }

    /// Credit the time of every open scope so far and restart them, so a frame boundary inside a
    /// scope splits its time correctly. Always called from [`Session::close`] on the presenting
    /// thread.
    fn checkpoint(&mut self, now: Instant, cycles: u64) {
        let mut inner_ns = 0u64;
        let mut inner_cycles = 0u64;
        for i in (0..self.stack.len()).rev() {
            let open = self.stack[i];
            let elapsed = nanos(now.saturating_duration_since(open.start));
            let children = open.child_ns.saturating_add(inner_ns);
            let child_cycles = open.child_cycles.saturating_add(inner_cycles);
            let used = cycles_used(&open, cycles, elapsed, children, child_cycles);
            self.credit(
                open.category,
                elapsed.saturating_sub(children),
                used.saturating_sub(child_cycles),
            );
            inner_ns = elapsed;
            inner_cycles = used;
            let measured = open.category.clock() == Clock::Measured;
            self.stack[i] = Open {
                category: open.category,
                start: now,
                cycles: if measured { cycles } else { 0 },
                measured,
                child_ns: 0,
                child_cycles: 0,
            };
        }
    }
}

thread_local! {
    static THREAD: RefCell<ThreadState> = RefCell::new(ThreadState::new());
}

fn nanos(d: Duration) -> u64 {
    u64::try_from(d.as_nanos()).unwrap_or(u64::MAX)
}

fn with_thread<R>(f: impl FnOnce(&mut ThreadState) -> R) -> Option<R> {
    THREAD
        .try_with(|state| state.try_borrow_mut().ok().map(|mut s| f(&mut s)))
        .ok()
        .flatten()
}

/// Turn accounting on or off. `limit_ms == 0` turns everything off.
pub fn configure(limit_ms: u64, gpu_timing: bool) {
    if limit_ms != 0 {
        // Calibrate now rather than inside the first slow frame.
        let _ = cpu_clock::cycles_per_ms();
        faults::start();
        CONTROL.limit_ms.store(limit_ms, Ordering::Release);
    } else {
        CONTROL.present_thread.store(0, Ordering::Relaxed);
    }
    CONTROL
        .gpu_timing
        .store(gpu_timing && limit_ms != 0, Ordering::Release);
    CONTROL
        .breakdown
        .store(Breakdown::Off as u8, Ordering::Release);
    CONTROL.enabled.store(limit_ms != 0, Ordering::Release);
}

/// What the GPU lines hold beyond dispatches and passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Breakdown {
    /// Nothing more.
    Off,
    /// Spans in even frames only.
    Alternate,
    /// Spans in every frame.
    All,
}

/// Set the breakdown; [`configure`] turns it off. Needs accounting on.
pub fn set_gpu_breakdown(breakdown: Breakdown) {
    if breakdown != Breakdown::Off && CONTROL.enabled.load(Ordering::Acquire) {
        CONTROL.gpu_timing.store(true, Ordering::Release);
        CONTROL.breakdown.store(breakdown as u8, Ordering::Release);
    } else {
        CONTROL
            .breakdown
            .store(Breakdown::Off as u8, Ordering::Release);
    }
}

/// The breakdown in effect.
#[must_use]
pub fn gpu_breakdown() -> Breakdown {
    if !gpu_timing_enabled() {
        return Breakdown::Off;
    }
    match CONTROL.breakdown.load(Ordering::Relaxed) {
        x if x == Breakdown::Alternate as u8 => Breakdown::Alternate,
        x if x == Breakdown::All as u8 => Breakdown::All,
        _ => Breakdown::Off,
    }
}

fn parse_breakdown(value: Option<&str>) -> Breakdown {
    match value.map(str::trim) {
        None | Some("" | "0") => Breakdown::Off,
        Some("all") => Breakdown::All,
        Some(_) => Breakdown::Alternate,
    }
}

/// Read [`SLOW_FRAME_MS_ENV`], [`GPU_FRAME_TIMES_ENV`] and [`GPU_BREAKDOWN_ENV`] and apply
/// them.
pub fn configure_from_env() {
    let var = |name: &str| std::env::var(name).ok();
    let (limit, gpu) = parse_config(
        var(SLOW_FRAME_MS_ENV).as_deref(),
        var(GPU_FRAME_TIMES_ENV).as_deref(),
    );
    configure(limit, gpu);
    set_gpu_breakdown(parse_breakdown(var(GPU_BREAKDOWN_ENV).as_deref()));
}

fn parse_config(limit: Option<&str>, gpu: Option<&str>) -> (u64, bool) {
    let limit = limit
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_SLOW_FRAME_MS);
    let gpu = gpu.is_some_and(|v| {
        let v = v.trim();
        !v.is_empty() && v != "0"
    });
    (limit, gpu)
}

/// Whether accounting is on.
#[inline]
#[must_use]
pub fn enabled() -> bool {
    CONTROL.enabled.load(Ordering::Relaxed) && counts_this_thread()
}

/// Whether GPU timing is on.
#[inline]
#[must_use]
pub fn gpu_timing_enabled() -> bool {
    CONTROL.gpu_timing.load(Ordering::Relaxed) && counts_this_thread()
}

#[cfg(not(test))]
#[inline]
fn counts_this_thread() -> bool {
    true
}

// Accounting is process-wide. In this crate's tests only the threads of the test that turned it on
// take part, so a test that presents or submits alongside cannot move its frames or add GPU work.
#[cfg(test)]
thread_local! {
    static IN_TEST_SESSION: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
fn counts_this_thread() -> bool {
    IN_TEST_SESSION.get()
}

/// Extra text (memory budget, free RAM) appended to each slow-frame line.
pub fn set_context_probe(probe: impl Fn() -> String + Send + Sync + 'static) {
    *lock(context_probe()) = Some(Box::new(probe));
}

/// Ends its scope when dropped.
#[must_use]
#[derive(Debug)]
pub struct Scope {
    active: bool,
}

/// Charge the time until the returned value drops to `category`.
#[inline]
pub fn scope(category: Category) -> Scope {
    if !enabled() {
        return Scope { active: false };
    }
    enter_scope(category)
}

fn enter_scope_active(category: Category) -> bool {
    let now = wall_clock_now();
    with_thread(|state| state.push_scope(category, now)).is_some()
}

fn enter_scope(category: Category) -> Scope {
    Scope {
        active: enter_scope_active(category),
    }
}

fn exit_scope() {
    let now = wall_clock_now();
    with_thread(|state| state.pop_scope(now));
}

impl Drop for Scope {
    #[inline]
    fn drop(&mut self) {
        if self.active {
            exit_scope();
        }
    }
}

/// A scope around a blocking GPU wait, which also remembers who waited and on what.
#[must_use]
pub struct WaitScope {
    start: Option<Instant>,
    waiter: &'static str,
    value: u64,
}

/// Charge a blocking host wait for timeline `value` (`0` for a full idle).
#[inline]
pub fn gpu_wait(value: u64) -> WaitScope {
    if !enabled() {
        return WaitScope {
            start: None,
            waiter: "",
            value: 0,
        };
    }
    enter_gpu_wait(value)
}

fn enter_gpu_wait(value: u64) -> WaitScope {
    let now = wall_clock_now();
    let waiter = with_thread(|state| {
        let waiter = state.stack.last().map_or("unscoped", |o| o.category.name());
        state.push_scope(Category::GpuWait, now);
        waiter
    });
    match waiter {
        Some(waiter) => WaitScope {
            start: Some(now),
            waiter,
            value,
        },
        None => WaitScope {
            start: None,
            waiter: "",
            value: 0,
        },
    }
}

fn exit_gpu_wait(start: Instant, waiter: &'static str, value: u64) {
    let now = wall_clock_now();
    with_thread(|state| {
        let ns = nanos(now.saturating_duration_since(start));
        *state.waits_ns.entry(waiter).or_default() += ns;
        if state.longest_wait.is_none_or(|(max, ..)| ns > max) {
            state.longest_wait = Some((ns, waiter, state.queue, value));
        }
        state.pop_scope(now);
    });
}

impl Drop for WaitScope {
    #[inline]
    fn drop(&mut self) {
        if let Some(start) = self.start {
            exit_gpu_wait(start, self.waiter, self.value);
        }
    }
}

fn readback_reason() -> &'static Mutex<Option<&'static str>> {
    static REASON: Mutex<Option<&'static str>> = Mutex::new(None);
    &REASON
}

/// Charge copying the frame being presented back to the CPU, and remember why it was needed.
///
/// The reason is kept per process, not per presenter: with several title windows a frame line can
/// name the reason another window had.
#[inline]
pub(crate) fn readback(reason: &'static str) -> Scope {
    if !enabled() {
        return Scope { active: false };
    }
    enter_readback(reason)
}

fn enter_readback(reason: &'static str) -> Scope {
    *lock(readback_reason()) = Some(reason);
    enter_scope(Category::Readback)
}

/// Frames read back for one reason.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ReadbackTotal {
    /// Frames that were read back.
    pub frames: u64,
    /// CPU time of the readback on every thread, the viewport's copy included.
    pub ms: f64,
}

/// Name the D3D12 queue the current thread is submitting to, until dropped.
#[must_use]
pub struct QueueLabel(Option<&'static str>);

/// Label this thread's submissions with `queue`.
#[inline]
pub fn queue_label(queue: &'static str) -> QueueLabel {
    if !enabled() {
        return QueueLabel(None);
    }
    enter_queue_label(queue)
}

fn enter_queue_label(queue: &'static str) -> QueueLabel {
    QueueLabel(with_thread(|s| std::mem::replace(&mut s.queue, queue)))
}

fn exit_queue_label(previous: &'static str) {
    with_thread(|s| s.queue = previous);
}

impl Drop for QueueLabel {
    #[inline]
    fn drop(&mut self) {
        if let Some(previous) = self.0 {
            exit_queue_label(previous);
        }
    }
}

pub(crate) fn current_queue() -> &'static str {
    with_thread(|s| s.queue).unwrap_or("-")
}

/// Keep this thread (a fence watcher or completion worker) out of the parallel totals.
pub fn mark_background_thread() {
    with_thread(|s| s.background = true);
}

fn fence_events() -> &'static Mutex<HashSet<u64>> {
    static EVENTS: OnceLock<Mutex<HashSet<u64>>> = OnceLock::new();
    EVENTS.get_or_init(|| Mutex::new(HashSet::new()))
}

/// Remember that the guest event `handle` is signalled by a GPU fence.
pub fn note_fence_event(handle: u64) {
    if enabled() {
        let mut events = lock(fence_events());
        if events.len() < 4096 {
            events.insert(handle);
        }
    }
}

fn guest_wait_category(handles: &[u64]) -> Category {
    if handles.is_empty() {
        Category::GuestSleep
    } else {
        let events = lock(fence_events());
        if handles.iter().any(|h| events.contains(h)) {
            Category::GuestWaitGpu
        } else {
            Category::GuestWait
        }
    }
}

/// A guest thread is about to block on `handles` (none for a sleep).
#[inline]
pub fn guest_wait(handles: &[u64]) -> Scope {
    if !enabled() {
        return Scope { active: false };
    }
    enter_scope(guest_wait_category(handles))
}

/// Begin a guest-wait scope for `handles` (none for a sleep) without returning a guard.
///
/// Returns `true` when a scope was pushed and the caller must later invoke [`end_guest_wait`].
/// Prefer [`guest_wait`] in Rust callers when returning a [`Scope`] is practical.
#[inline]
pub fn begin_guest_wait(handles: &[u64]) -> bool {
    enabled() && enter_scope_active(guest_wait_category(handles))
}

/// Close a guest-wait scope previously opened by [`begin_guest_wait`] returning `true`.
#[inline]
pub fn end_guest_wait() {
    exit_scope();
}

/// What descriptor slot scans did, on every thread.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DescriptorScans {
    /// Submissions that synced descriptor heaps.
    pub submissions: u64,
    /// Of those, the ones whose lists set no descriptor heap, which are not synced.
    pub heapless_submissions: u64,
    /// Slots read.
    pub slots: u64,
    /// Blocks of 64 slots whose tokens differed from the ones last synced. A rewrite of the same
    /// token does not count.
    pub changed_blocks: u64,
    /// 4 KiB pages of placed heaps that held a changed slot, summed over the submissions' syncs.
    pub changed_pages: u64,
    /// The same, counting a page once a frame.
    pub changed_pages_frame: u64,
    /// Pages a write was noted for by write tracking. Zero without it.
    pub written_pages: u64,
    /// Slots whose new descriptor was written to the host.
    pub mirrored_slots: u64,
    /// Slots the host was given a null descriptor for.
    pub cleared_slots: u64,
    /// Slots that differed from the last sync and were left as they were: already null,
    /// unknown, refused, or changed by another sync meanwhile.
    pub left_slots: u64,
    /// Time the scans took.
    pub ms: f64,
    /// CPU time of the scans, all threads added up; the wall time of small ranges, which are
    /// not measured apart.
    pub cpu_ms: f64,
    /// Calls that wrote descriptors to the host, each a run of neighbouring slots.
    pub host_writes: u64,
    /// Time waiting for the scrub gate and for a heap's slots, after its scan.
    pub lock_ms: f64,
    /// Time looking the changed tokens up.
    pub resolve_ms: f64,
    /// Time writing what was found, the host calls included.
    pub commit_ms: f64,
    /// Time inside those host calls.
    pub host_ms: f64,
    /// Syncs a recording or a descriptor copy asked for. Their time and slots are in the figures
    /// above too, and not in the frame's `descriptors` time.
    pub off_submit_syncs: u64,
    /// Slots those syncs mirrored or cleared.
    pub off_submit_slots: u64,
    /// Time those syncs took, scan included.
    pub off_submit_ms: f64,
    /// Exclusive write locks taken on the Xbox descriptor token table.
    pub token_exclusive_locks: u64,
    /// Descriptor token lookups satisfied under the shared read lock.
    pub token_shared_hits: u64,
    /// Descriptor slots copied by `CopyDescriptors*`.
    pub copied_slots: u64,
    /// Contiguous destination runs committed by `CopyDescriptors*`.
    pub copied_runs: u64,
}

/// What one sync spent after its scan.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DescriptorMirrorCost {
    pub(crate) host_writes: u64,
    pub(crate) lock: Duration,
    pub(crate) resolve: Duration,
    pub(crate) commit: Duration,
    pub(crate) host: Duration,
}

/// What texture uploads copied and how long they took.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct UploadCopies {
    /// Guest bytes of linear textures copied out of guest memory.
    pub snapshot_bytes: u64,
    /// Bytes written to staging buffers by texture uploads.
    pub staged_bytes: u64,
    /// Snapshot bytes copied again into a baseline instead of being swapped in.
    pub baseline_bytes: u64,
    /// Snapshot buffers that had to be allocated.
    pub fresh_buffers: u64,
    /// Time of flushes that found nothing changed.
    pub scan_ms: f64,
    /// Time comparing and copying changed textures.
    pub prepare_ms: f64,
    /// Time writing staging buffers and submitting them.
    pub stage_ms: f64,
}

fn add_descriptor_entries<const N: usize>(entries: [(usize, u64); N]) {
    if entries.iter().all(|&(_, delta)| delta == 0) {
        return;
    }
    if with_thread(|state| {
        let slot = state.ensure_totals();
        for (index, delta) in entries {
            slot.add_descriptor(index, delta);
        }
    })
    .is_none()
    {
        for (index, delta) in entries {
            totals::add_descriptor_fallback(index, delta);
        }
    }
}

fn add_upload_entries<const N: usize>(entries: [(usize, u64); N]) {
    if entries.iter().all(|&(_, delta)| delta == 0) {
        return;
    }
    if with_thread(|state| {
        let slot = state.ensure_totals();
        for (index, delta) in entries {
            slot.add_upload(index, delta);
        }
    })
    .is_none()
    {
        for (index, delta) in entries {
            totals::add_upload_fallback(index, delta);
        }
    }
}

fn add_misc_entry(index: usize, delta: u64) {
    if delta == 0 {
        return;
    }
    if with_thread(|state| state.ensure_totals().add_misc(index, delta)).is_none() {
        totals::add_misc_fallback(index, delta);
    }
}

fn add_misc_entries<const N: usize>(entries: [(usize, u64); N]) {
    if entries.iter().all(|&(_, delta)| delta == 0) {
        return;
    }
    if with_thread(|state| {
        let slot = state.ensure_totals();
        for (index, delta) in entries {
            slot.add_misc(index, delta);
        }
    })
    .is_none()
    {
        for (index, delta) in entries {
            totals::add_misc_fallback(index, delta);
        }
    }
}

/// `now - seen` in reported units.
fn descriptor_scans(
    now: [u64; totals::DESCRIPTOR_COUNT],
    seen: [u64; totals::DESCRIPTOR_COUNT],
) -> DescriptorScans {
    let [
        submissions,
        slots,
        changed_blocks,
        mirrored_slots,
        cleared_slots,
        left_slots,
        wall_ns,
        cycles,
        unmeasured_ns,
        host_writes,
        lock_ns,
        resolve_ns,
        commit_ns,
        host_ns,
        heapless_submissions,
        off_submit_syncs,
        off_submit_slots,
        off_submit_ns,
        token_exclusive_locks,
        token_shared_hits,
        copied_slots,
        copied_runs,
        changed_pages,
        changed_pages_frame,
        written_pages,
    ] = std::array::from_fn(|i| now[i].saturating_sub(seen[i]));
    let measured_ms = if cycles == 0 {
        0.0
    } else {
        cycles as f64 / cpu_clock::cycles_per_ms()
    };
    DescriptorScans {
        submissions,
        heapless_submissions,
        slots,
        changed_blocks,
        changed_pages,
        changed_pages_frame,
        written_pages,
        mirrored_slots,
        cleared_slots,
        left_slots,
        ms: wall_ns as f64 / 1e6,
        cpu_ms: measured_ms + unmeasured_ns as f64 / 1e6,
        host_writes,
        lock_ms: lock_ns as f64 / 1e6,
        resolve_ms: resolve_ns as f64 / 1e6,
        commit_ms: commit_ns as f64 / 1e6,
        host_ms: host_ns as f64 / 1e6,
        off_submit_syncs,
        off_submit_slots,
        off_submit_ms: off_submit_ns as f64 / 1e6,
        token_exclusive_locks,
        token_shared_hits,
        copied_slots,
        copied_runs,
    }
}

thread_local! {
    static OFF_SUBMIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A descriptor sync that no submission asked for, counted apart until this drops.
#[must_use]
pub(crate) struct OffSubmitSync(Option<Instant>);

#[inline]
pub(crate) fn off_submit_sync() -> OffSubmitSync {
    if !enabled() {
        return OffSubmitSync(None);
    }
    enter_off_submit_sync()
}

fn enter_off_submit_sync() -> OffSubmitSync {
    let started = wall_clock_now();
    OFF_SUBMIT.set(true);
    OffSubmitSync(Some(started))
}

fn exit_off_submit_sync(started: Instant) {
    OFF_SUBMIT.set(false);
    let ns = nanos(wall_clock_now().saturating_duration_since(started));
    add_descriptor_entries([
        (totals::desc::OFF_SUBMIT_SYNCS, 1),
        (totals::desc::OFF_SUBMIT_NS, ns),
    ]);
}

impl Drop for OffSubmitSync {
    #[inline]
    fn drop(&mut self) {
        if let Some(started) = self.0 {
            exit_off_submit_sync(started);
        }
    }
}

/// Count what one sync spent after its scan.
pub(crate) fn add_descriptor_mirror_cost(cost: &DescriptorMirrorCost) {
    if !enabled() {
        return;
    }
    add_descriptor_entries([
        (totals::desc::HOST_WRITES, cost.host_writes),
        (totals::desc::LOCK_NS, nanos(cost.lock)),
        (totals::desc::RESOLVE_NS, nanos(cost.resolve)),
        (totals::desc::COMMIT_NS, nanos(cost.commit)),
        (totals::desc::HOST_NS, nanos(cost.host)),
    ]);
}

/// Have accounting count the calling test thread.
#[cfg(test)]
pub(crate) fn count_this_test_thread() {
    IN_TEST_SESSION.set(true);
}

/// The descriptor counters since the process started.
#[cfg(test)]
pub(crate) fn descriptor_totals() -> DescriptorScans {
    descriptor_scans(
        totals::read_all().descriptors,
        [0; totals::DESCRIPTOR_COUNT],
    )
}

/// Number of thread-cycle clock reads made by the calling thread.
#[cfg(test)]
pub(crate) fn thread_cycle_calls() -> u64 {
    cpu_clock::cycle_calls()
}

/// CPU cycles the calling thread has used.
pub(crate) fn thread_cycles() -> u64 {
    cpu_clock::thread_cycles()
}

/// Count a submission that syncs descriptor heaps.
#[inline]
pub(crate) fn add_descriptor_submission() {
    if enabled() {
        add_descriptor_entries([(totals::desc::SUBMISSIONS, 1)]);
    }
}

/// Count one of those submissions whose lists set no descriptor heap.
pub(crate) fn add_descriptor_heapless_submission() {
    if enabled() {
        add_descriptor_entries([(totals::desc::HEAPLESS_SUBMISSIONS, 1)]);
    }
}

/// Count one scan of `slots` descriptor slots that took `wall`; `cycles` is its CPU time where
/// it was measured.
pub(crate) fn add_descriptor_scan(slots: u64, wall: Duration, cycles: Option<u64>) {
    let wall_ns = nanos(wall);
    let (cycles_idx, cycles_val) = match cycles {
        Some(cycles) => (totals::desc::CYCLES, cycles),
        None => (totals::desc::UNMEASURED_NS, wall_ns),
    };
    add_descriptor_entries([
        (totals::desc::SLOTS, slots),
        (totals::desc::WALL_NS, wall_ns),
        (cycles_idx, cycles_val),
    ]);
}

/// Count what a sync did with the slots its scan found different.
pub(crate) fn add_descriptor_slot_results(mirrored: u64, cleared: u64, left: u64) {
    if !enabled() {
        return;
    }
    let off_submit = if OFF_SUBMIT.get() {
        mirrored.saturating_add(cleared)
    } else {
        0
    };
    add_descriptor_entries([
        (totals::desc::MIRRORED_SLOTS, mirrored),
        (totals::desc::CLEARED_SLOTS, cleared),
        (totals::desc::LEFT_SLOTS, left),
        (totals::desc::OFF_SUBMIT_SLOTS, off_submit),
    ]);
}

/// Count blocks of descriptor slots that had changed.
pub(crate) fn add_descriptor_changed_blocks(blocks: u64) {
    add_descriptor_entries([(totals::desc::CHANGED_BLOCKS, blocks)]);
}

/// Count the 4 KiB pages one sync of a placed heap changed, and those new in this frame.
pub(crate) fn add_descriptor_changed_pages(pages: u64, first_in_frame: u64) {
    if enabled() {
        add_descriptor_entries([
            (totals::desc::CHANGED_PAGES, pages),
            (totals::desc::CHANGED_PAGES_FRAME, first_in_frame),
        ]);
    }
}

/// Count the pages write tracking noted a write for.
pub(crate) fn add_descriptor_written_pages(pages: u64) {
    if enabled() {
        add_descriptor_entries([(totals::desc::WRITTEN_PAGES, pages)]);
    }
}

/// Count one exclusive write lock taken on the descriptor token table.
#[inline]
pub(crate) fn add_descriptor_token_exclusive_lock() {
    if enabled() {
        add_descriptor_entries([(totals::desc::TOKEN_EXCLUSIVE_LOCKS, 1)]);
    }
}

/// Count descriptor token lookups satisfied under the shared read lock.
#[inline]
pub(crate) fn add_descriptor_token_shared_hits(hits: u64) {
    if enabled() {
        add_descriptor_entries([(totals::desc::TOKEN_SHARED_HITS, hits)]);
    }
}

/// Count `CopyDescriptors*` copied slots and contiguous destination runs.
#[inline]
pub(crate) fn add_descriptor_copy(slots: u64, runs: u64) {
    if enabled() {
        add_descriptor_entries([
            (totals::desc::COPIED_SLOTS, slots),
            (totals::desc::COPIED_RUNS, runs),
        ]);
    }
}

fn upload_copies(
    now: [u64; totals::UPLOAD_COUNT],
    seen: [u64; totals::UPLOAD_COUNT],
) -> UploadCopies {
    let [
        snapshot_bytes,
        staged_bytes,
        baseline_bytes,
        fresh_buffers,
        scan,
        prepare,
        stage,
    ] = std::array::from_fn(|i| now[i].saturating_sub(seen[i]));
    UploadCopies {
        snapshot_bytes,
        staged_bytes,
        baseline_bytes,
        fresh_buffers,
        scan_ms: scan as f64 / 1e3,
        prepare_ms: prepare as f64 / 1e3,
        stage_ms: stage as f64 / 1e3,
    }
}

pub(crate) fn add_upload_snapshot_bytes(bytes: u64) {
    if enabled() {
        add_upload_entries([(totals::upload::SNAPSHOT_BYTES, bytes)]);
    }
}

pub(crate) fn add_upload_staged_bytes(bytes: u64) {
    if enabled() {
        add_upload_entries([(totals::upload::STAGED_BYTES, bytes)]);
    }
}

pub(crate) fn add_upload_baseline_bytes(bytes: u64) {
    if enabled() {
        add_upload_entries([(totals::upload::BASELINE_BYTES, bytes)]);
    }
}

pub(crate) fn add_upload_fresh_buffer() {
    if enabled() {
        add_upload_entries([(totals::upload::FRESH_BUFFERS, 1)]);
    }
}

/// One flush's time by phase, in microseconds.
pub(crate) fn add_upload_time(scan_us: u64, prepare_us: u64, stage_us: u64) {
    if enabled() {
        add_upload_entries([
            (totals::upload::SCAN_US, scan_us),
            (totals::upload::PREPARE_US, prepare_us),
            (totals::upload::STAGE_US, stage_us),
        ]);
    }
}

pub(crate) fn add_upload_spare_bytes(change: i64) {
    totals::UPLOAD_SPARE_BYTES.fetch_add(change, Ordering::Relaxed);
}

/// Count guest RAM re-hashed to find CPU writes under shadow copies.
#[inline]
pub fn add_shadow_bytes_hashed(bytes: u64) {
    if enabled() {
        add_misc_entry(totals::misc::SHADOW_BYTES_HASHED, bytes);
    }
}

/// Count one host queue submission.
#[inline]
pub(crate) fn add_submit() {
    if enabled() {
        add_misc_entry(totals::misc::SUBMITS, 1);
    }
}

/// Count one host command list, which gets a command pool of its own.
#[inline]
pub(crate) fn add_list_created() {
    if enabled() {
        add_misc_entry(totals::misc::LISTS_CREATED, 1);
    }
}

/// Count one begin of a list that was submitted before. The host gives it a new command pool when
/// that submission has not finished, and resets its pool otherwise.
#[inline]
pub(crate) fn add_list_rebegun() {
    if enabled() {
        add_misc_entry(totals::misc::LISTS_REBEGUN, 1);
    }
}

/// Count one CPU VA-table snapshot build (`repeat_generation` when the built
/// `(mutation_generation, shadow_generation)` pair was already built recently for that slot).
#[inline]
pub(crate) fn add_va_table_build(repeat_generation: bool) {
    if !enabled() {
        return;
    }
    if repeat_generation {
        add_misc_entries([
            (totals::misc::VA_TABLE_BUILDS, 1),
            (totals::misc::VA_TABLE_REPEAT_GEN_BUILDS, 1),
        ]);
    } else {
        add_misc_entry(totals::misc::VA_TABLE_BUILDS, 1);
    }
}

/// The frame now being built.
pub(crate) fn current_frame() -> u64 {
    FRAME_INDEX.load(Ordering::Relaxed)
}

/// The GPU reported a fault or was lost.
pub fn note_device_lost() {
    if CONTROL.device_lost.swap(true, Ordering::AcqRel) {
        return;
    }
    if enabled() {
        let line = lock(session()).in_progress_line("gpu_fault");
        if let Some(line) = line {
            eprintln!("{line}");
        }
    }
    // A fault address past one of these ends is a read that walked off a root view's window.
    crate::short_views::print_at_loss();
}

/// Whether [`note_device_lost`] has been called this session.
#[must_use]
pub fn device_lost() -> bool {
    CONTROL.device_lost.load(Ordering::Acquire)
}

/// One frame over the limit.
#[derive(Clone, Debug, Default)]
pub struct SlowFrame {
    /// Frame number within the session.
    pub frame: u64,
    /// Time since the previous presented frame.
    pub ms: f64,
    /// Presenting thread, exclusive milliseconds per category.
    pub thread: CategoryMs,
    /// Presenting thread CPU time outside every category. Pure-CPU categories (`record`,
    /// `texture_pin_scan`, `texture_detile`) estimate their own cycles from wall time, and pure
    /// waits (`guest_wait*`, `guest_sleep`, `pacing`,
    /// `pipeline_wait`, `translate_wait`, `present_lock`, `texture_submit_wait`) count as zero
    /// own cycles; the other categories measure thread cycles directly on the presenting thread.
    pub guest_cpu_ms: f64,
    /// Time the presenting thread was off the CPU outside every category.
    pub unexplained_ms: f64,
    /// Work on other threads during the same frame.
    pub other: CategoryMs,
    /// GPU wait milliseconds by the category that waited.
    pub waits: Vec<(&'static str, f64)>,
    /// Longest single GPU wait: milliseconds, waiter, queue, timeline value.
    pub longest_wait: Option<(f64, &'static str, &'static str, u64)>,
    /// Host command lists created, each with a command pool.
    pub lists_created: u64,
    /// Begins of an already submitted list, which make a pool if its submission still runs.
    pub lists_rebegun: u64,
    /// CPU VA-table snapshot builds performed during the frame.
    pub va_table_builds: u64,
    /// Subset of [`Self::va_table_builds`] that rebuilt a recently built generation for the same
    /// table slot.
    pub va_table_repeat_gen_builds: u64,
    /// Guest RAM re-hashed for shadow copies.
    pub shadow_mb_hashed: f64,
    /// Host queue submissions.
    pub submits: u64,
    /// Descriptor slot scans during the frame.
    pub descriptors: DescriptorScans,
    /// Texture upload copies during the frame.
    pub uploads: UploadCopies,
    /// Spare snapshot buffer bytes held when the frame ended.
    pub upload_spare_bytes: u64,
    /// The frame's presents came from different threads, so the split is not reliable.
    pub thread_moved: bool,
    /// Hard page faults of the whole process during the frame.
    pub hard_faults: u64,
    /// Context probe text.
    pub context: String,
    /// Why this frame was copied back to the CPU, when it was.
    pub readback: Option<&'static str>,
    /// GPU time of the work submitted during this frame, once it completed.
    pub gpu: Option<gpu::FrameGpu>,
}

/// Session totals for the summary.
#[derive(Clone, Debug, Default)]
pub struct Snapshot {
    /// Slow-frame limit.
    pub limit_ms: u64,
    /// GPU timing was on.
    pub gpu_timing: bool,
    /// Frames closed.
    pub frames: u64,
    /// Frames over the limit.
    pub slow_frames: u64,
    /// Presenting thread, all frames.
    pub total: CategoryMs,
    /// Presenting thread, slow frames only.
    pub slow_total: CategoryMs,
    /// Other threads, all frames.
    pub other_total: CategoryMs,
    /// Longest slow frames.
    pub worst: Vec<SlowFrame>,
    /// Frames copied back to the CPU, by reason.
    pub readback: BTreeMap<&'static str, ReadbackTotal>,
    /// Descriptor slot scans of all frames.
    pub descriptors: DescriptorScans,
    /// Texture upload copies of all frames.
    pub uploads: UploadCopies,
    /// CPU VA-table snapshot builds since the session began.
    pub va_table_builds: u64,
    /// Subset of [`Self::va_table_builds`] that rebuilt a recently built generation for the same
    /// table slot.
    pub va_table_repeat_gen_builds: u64,
    /// Hard page faults of the process since the session began; `None` where the OS does not
    /// give the count.
    pub hard_faults: Option<u64>,
    /// Hard page faults during slow frames.
    pub slow_hard_faults: u64,
    /// Milliseconds since the last presented frame.
    pub in_progress_ms: f64,
    /// GPU spans not timed because the ring was full or a host call failed.
    pub gpu_dropped_spans: u64,
}

struct Session {
    last: Option<(Instant, u64)>,
    other_seen: [u64; COUNT],
    lists_created_seen: u64,
    lists_rebegun_seen: u64,
    va_table_builds_start: u64,
    va_table_builds_seen: u64,
    va_table_repeat_gen_builds_start: u64,
    va_table_repeat_gen_builds_seen: u64,
    hashed_seen: u64,
    submits_seen: u64,
    descriptors_start: [u64; totals::DESCRIPTOR_COUNT],
    descriptors_seen: [u64; totals::DESCRIPTOR_COUNT],
    uploads_start: [u64; totals::UPLOAD_COUNT],
    uploads_seen: [u64; totals::UPLOAD_COUNT],
    frames: u64,
    slow_frames: u64,
    total: CategoryMs,
    slow_total: CategoryMs,
    other_total: CategoryMs,
    worst: Vec<SlowFrame>,
    readback: BTreeMap<&'static str, ReadbackTotal>,
    /// Hard fault count when the session began.
    faults_start: Option<u64>,
    /// Hard fault count at the last closed frame.
    faults_seen: u64,
    slow_hard_faults: u64,
    /// Slow frames whose GPU line is still waiting for the GPU.
    awaiting_gpu: Vec<u64>,
}

impl Session {
    fn new() -> Self {
        let faults_start = faults::sample();
        let start = totals::read_all();
        Self {
            faults_start,
            faults_seen: faults_start.unwrap_or(0),
            slow_hard_faults: 0,
            last: None,
            other_seen: start.other_ns,
            lists_created_seen: start.misc[totals::misc::LISTS_CREATED],
            lists_rebegun_seen: start.misc[totals::misc::LISTS_REBEGUN],
            va_table_builds_start: start.misc[totals::misc::VA_TABLE_BUILDS],
            va_table_builds_seen: start.misc[totals::misc::VA_TABLE_BUILDS],
            va_table_repeat_gen_builds_start: start.misc[totals::misc::VA_TABLE_REPEAT_GEN_BUILDS],
            va_table_repeat_gen_builds_seen: start.misc[totals::misc::VA_TABLE_REPEAT_GEN_BUILDS],
            hashed_seen: start.misc[totals::misc::SHADOW_BYTES_HASHED],
            submits_seen: start.misc[totals::misc::SUBMITS],
            descriptors_start: start.descriptors,
            descriptors_seen: start.descriptors,
            uploads_start: start.uploads,
            uploads_seen: start.uploads,
            frames: 0,
            slow_frames: 0,
            total: CategoryMs::default(),
            slow_total: CategoryMs::default(),
            other_total: CategoryMs::default(),
            worst: Vec::new(),
            readback: BTreeMap::new(),
            awaiting_gpu: Vec::new(),
        }
    }

    fn in_progress_line(&self, reason: &str) -> Option<String> {
        let (at, _) = self.last?;
        let other_now = totals::read_other_ns();
        let mut line = format!(
            "[nyxia-frame] {reason} frame={} unfinished_ms={:.0} all_threads:",
            current_frame(),
            at.elapsed().as_secs_f64() * 1000.0
        );
        for &c in Category::ALL {
            let i = c as usize;
            let ns = other_now[i].saturating_sub(self.other_seen[i]);
            push_ms(&mut line, c.name(), ns as f64 / 1e6);
        }
        Some(line)
    }

    /// Close the frame on the presenting thread and return it if it was over the limit.
    fn close(&mut self, state: &mut ThreadState, now: Instant, cycles: u64) -> Option<SlowFrame> {
        if CONTROL.present_thread.load(Ordering::Relaxed) != state.id {
            CONTROL.present_thread.store(state.id, Ordering::Relaxed);
        }
        state.checkpoint(now, cycles);
        let frame = FRAME_INDEX.fetch_add(1, Ordering::Relaxed);
        let ns = std::mem::replace(&mut state.ns, [0; COUNT]);
        let scoped_cycles = std::mem::replace(&mut state.scoped_cycles, 0);
        let waits_ns = std::mem::take(&mut state.waits_ns);
        let longest_wait = state.longest_wait.take();
        let frame_cycles =
            cycles.saturating_sub(std::mem::replace(&mut state.frame_cycles, cycles));
        let total_published_ns = state.published_other_ns();
        let published: [u64; COUNT] =
            std::array::from_fn(|i| total_published_ns[i].saturating_sub(state.published_ns[i]));
        state.published_ns = total_published_ns;

        let snapshot = totals::read_all();
        let other: [f64; COUNT] = std::array::from_fn(|i| {
            snapshot.other_ns[i]
                .saturating_sub(self.other_seen[i])
                .saturating_sub(published[i]) as f64
                / 1e6
        });
        self.other_seen = snapshot.other_ns;
        let created_now = snapshot.misc[totals::misc::LISTS_CREATED];
        let lists_created = created_now
            .saturating_sub(std::mem::replace(&mut self.lists_created_seen, created_now));
        let rebegun_now = snapshot.misc[totals::misc::LISTS_REBEGUN];
        let lists_rebegun = rebegun_now
            .saturating_sub(std::mem::replace(&mut self.lists_rebegun_seen, rebegun_now));
        let va_builds_now = snapshot.misc[totals::misc::VA_TABLE_BUILDS];
        let va_table_builds = va_builds_now.saturating_sub(std::mem::replace(
            &mut self.va_table_builds_seen,
            va_builds_now,
        ));
        let va_repeat_now = snapshot.misc[totals::misc::VA_TABLE_REPEAT_GEN_BUILDS];
        let va_table_repeat_gen_builds = va_repeat_now.saturating_sub(std::mem::replace(
            &mut self.va_table_repeat_gen_builds_seen,
            va_repeat_now,
        ));
        let hashed_now = snapshot.misc[totals::misc::SHADOW_BYTES_HASHED];
        let hashed =
            hashed_now.saturating_sub(std::mem::replace(&mut self.hashed_seen, hashed_now));
        let submits_now = snapshot.misc[totals::misc::SUBMITS];
        let submits =
            submits_now.saturating_sub(std::mem::replace(&mut self.submits_seen, submits_now));
        let scans_now = snapshot.descriptors;
        let scans_seen = std::mem::replace(&mut self.descriptors_seen, scans_now);
        let uploads_now = snapshot.uploads;
        let uploads_seen = std::mem::replace(&mut self.uploads_seen, uploads_now);

        let (last, thread_id) = self.last.replace((now, state.id))?;
        let ms = now.saturating_duration_since(last).as_secs_f64() * 1000.0;
        let thread_moved = thread_id != state.id;
        let thread: [f64; COUNT] = if thread_moved {
            [0.0; COUNT]
        } else {
            std::array::from_fn(|i| ns[i] as f64 / 1e6)
        };
        let rate = cpu_clock::cycles_per_ms();
        let scoped_ms: f64 = thread.iter().sum();
        let guest_cpu_ms = if thread_moved || rate <= 0.0 {
            0.0
        } else {
            (frame_cycles.saturating_sub(scoped_cycles) as f64 / rate)
                .min((ms - scoped_ms).max(0.0))
        };
        let unexplained_ms = (ms - scoped_ms - guest_cpu_ms).max(0.0);

        let readback = lock(readback_reason()).take();
        if let Some(reason) = readback {
            let total = self.readback.entry(reason).or_default();
            total.frames += 1;
            total.ms += thread[Category::Readback as usize] + other[Category::Readback as usize];
        }
        self.frames += 1;
        for i in 0..COUNT {
            self.total[i] += thread[i];
            self.other_total[i] += other[i];
        }
        let slow = ms >= CONTROL.limit_ms.load(Ordering::Relaxed) as f64;
        let faults_now = faults::latest();
        let hard_faults =
            faults_now.saturating_sub(std::mem::replace(&mut self.faults_seen, faults_now));
        if !slow {
            return None;
        }
        self.slow_hard_faults += hard_faults;
        self.slow_frames += 1;
        for i in 0..COUNT {
            self.slow_total[i] += thread[i];
        }
        let mut waits: Vec<(&'static str, f64)> = waits_ns
            .into_iter()
            .map(|(k, v)| (k, v as f64 / 1e6))
            .collect();
        waits.sort_by(|a, b| b.1.total_cmp(&a.1));
        Some(SlowFrame {
            frame,
            ms,
            thread: CategoryMs(thread),
            guest_cpu_ms,
            unexplained_ms,
            other: CategoryMs(other),
            waits,
            longest_wait: longest_wait
                .map(|(ns, waiter, queue, value)| (ns as f64 / 1e6, waiter, queue, value)),
            lists_created,
            lists_rebegun,
            va_table_builds,
            va_table_repeat_gen_builds,
            shadow_mb_hashed: hashed as f64 / (1024.0 * 1024.0),
            submits,
            descriptors: descriptor_scans(scans_now, scans_seen),
            uploads: upload_copies(uploads_now, uploads_seen),
            upload_spare_bytes: u64::try_from(totals::UPLOAD_SPARE_BYTES.load(Ordering::Relaxed))
                .unwrap_or(0),
            thread_moved,
            hard_faults,
            context: String::new(),
            readback,
            gpu: None,
        })
    }

    fn keep(&mut self, frame: SlowFrame) {
        self.worst.push(frame);
        self.worst.sort_by(|a, b| b.ms.total_cmp(&a.ms));
        self.worst.truncate(WORST_FRAMES_KEPT);
    }
}

fn session() -> &'static Mutex<Session> {
    static SESSION: OnceLock<Mutex<Session>> = OnceLock::new();
    SESSION.get_or_init(|| Mutex::new(Session::new()))
}

fn push_ms(line: &mut String, name: &str, ms: f64) {
    if ms >= 0.05 {
        let _ = write!(line, " {name}={ms:.1}");
    }
}

/// The single log line for a slow frame. The presenting thread's values add up to `ms`.
#[must_use]
pub fn format_slow_frame(f: &SlowFrame) -> String {
    let mut line = format!("[nyxia-frame] frame={} ms={:.1}", f.frame, f.ms);
    if f.thread_moved {
        line.push_str(" present_thread_changed");
    }
    line.push_str(" thread:");
    let _ = write!(line, " guest_cpu={:.1}", f.guest_cpu_ms);
    for &c in Category::ALL {
        push_ms(&mut line, c.name(), f.thread[c as usize]);
    }
    let _ = write!(line, " unexplained={:.1}", f.unexplained_ms);
    line.push_str(" | other_threads:");
    for &c in Category::ALL {
        push_ms(&mut line, c.name(), f.other[c as usize]);
    }
    if !f.waits.is_empty() {
        line.push_str(" | gpu_waits_by_caller:");
        for (waiter, ms) in &f.waits {
            push_ms(&mut line, waiter, *ms);
        }
    }
    if let Some((ms, waiter, queue, value)) = f.longest_wait {
        let _ = write!(
            line,
            " longest_wait={ms:.1}ms({waiter},queue={queue},value={value})"
        );
    }
    let diagnostics: f64 = Category::ALL
        .iter()
        .filter(|c| c.is_diagnostic())
        .map(|&c| f.thread[c as usize] + f.other[c as usize])
        .sum();
    let _ = write!(
        line,
        " | diagnostics_ms={diagnostics:.1} submits={} lists_created={} lists_rebegun={} \
         shadow_mb_hashed={:.0}",
        f.submits, f.lists_created, f.lists_rebegun, f.shadow_mb_hashed
    );
    if let Some(reason) = f.readback {
        let _ = write!(line, " readback_reason={reason}");
    }
    if f.descriptors.slots > 0 {
        let d = f.descriptors;
        let _ = write!(
            line,
            " desc_submissions={} desc_slots={} desc_changed_blocks={} desc_scan_ms={:.1} \
             desc_scan_cpu_ms={:.1} desc_mirrored_slots={} desc_cleared_slots={} \
             desc_left_slots={} desc_host_writes={} desc_lock_ms={:.1} desc_resolve_ms={:.1} \
             desc_commit_ms={:.1} desc_host_ms={:.1} desc_heapless_submissions={} desc_offsubmit_syncs={} \
             desc_offsubmit_slots={} desc_offsubmit_ms={:.1}",
            d.submissions,
            d.slots,
            d.changed_blocks,
            d.ms,
            d.cpu_ms,
            d.mirrored_slots,
            d.cleared_slots,
            d.left_slots,
            d.host_writes,
            d.lock_ms,
            d.resolve_ms,
            d.commit_ms,
            d.host_ms,
            d.heapless_submissions,
            d.off_submit_syncs,
            d.off_submit_slots,
            d.off_submit_ms
        );
    }
    let d = f.descriptors;
    if d.token_exclusive_locks > 0
        || d.token_shared_hits > 0
        || d.copied_slots > 0
        || d.copied_runs > 0
    {
        let _ = write!(
            line,
            " desc_token_exclusive_locks={} desc_token_shared_hits={} \
             desc_copied_slots={} desc_copied_runs={}",
            d.token_exclusive_locks, d.token_shared_hits, d.copied_slots, d.copied_runs
        );
    }
    if d.changed_pages > 0 || d.changed_pages_frame > 0 || d.written_pages > 0 {
        let _ = write!(
            line,
            " desc_changed_pages={} desc_changed_pages_frame={} desc_written_pages={}",
            d.changed_pages, d.changed_pages_frame, d.written_pages
        );
    }
    if f.uploads.staged_bytes > 0 {
        let u = f.uploads;
        let mb = |bytes: u64| bytes as f64 / (1024.0 * 1024.0);
        let _ = write!(
            line,
            " upload_staged_mb={:.1} upload_snapshot_mb={:.1} upload_baseline_copy_mb={:.1} \
             upload_fresh_buffers={} upload_spare_mb={:.1} upload_scan_ms={:.1} \
             upload_prepare_ms={:.1} upload_stage_ms={:.1}",
            mb(u.staged_bytes),
            mb(u.snapshot_bytes),
            mb(u.baseline_bytes),
            u.fresh_buffers,
            mb(f.upload_spare_bytes),
            u.scan_ms,
            u.prepare_ms,
            u.stage_ms
        );
    }
    if f.va_table_builds > 0 || f.va_table_repeat_gen_builds > 0 {
        let _ = write!(
            line,
            " va_table_builds={} va_table_repeat_gen_builds={}",
            f.va_table_builds, f.va_table_repeat_gen_builds
        );
    }
    let _ = write!(line, " hard_faults={}", f.hard_faults);
    if !f.context.is_empty() {
        let _ = write!(line, " {}", f.context);
    }
    line
}

/// Close the current frame; called once per presented frame.
pub(crate) fn on_present() {
    if !enabled() {
        return;
    }
    let now = wall_clock_now();
    let cycles = cpu_clock::thread_cycles();
    let slow = with_thread(|state| lock(session()).close(state, now, cycles)).flatten();
    if let Some(mut slow) = slow {
        if let Some(probe) = lock(context_probe()).as_ref() {
            slow.context = probe();
        }
        eprintln!("{}", format_slow_frame(&slow));
        let mut s = lock(session());
        // The GPU work a slow frame waited for was often submitted the frame before.
        if gpu_timing_enabled() {
            for frame in [slow.frame.saturating_sub(1), slow.frame] {
                if !s.awaiting_gpu.contains(&frame) {
                    s.awaiting_gpu.push(frame);
                }
            }
        }
        s.keep(slow);
    }
    if gpu_timing_enabled() {
        report_gpu_frames(false);
    }
}

/// Print the GPU line of each slow frame whose submissions have all completed.
fn report_gpu_frames(flush: bool) {
    // Every time, not only when a slow frame waits: unread results keep their slots.
    gpu::harvest_all();
    let waiting = lock(session()).awaiting_gpu.clone();
    for frame in waiting {
        let Some(report) = gpu::take_frame(frame, flush) else {
            continue;
        };
        eprintln!("{}", gpu::format_frame(frame, &report));
        let mut s = lock(session());
        s.awaiting_gpu.retain(|&f| f != frame);
        if let Some(slow) = s.worst.iter_mut().find(|f| f.frame == frame) {
            slow.gpu = Some(report);
        }
    }
    gpu::forget_frames_before(current_frame().saturating_sub(64));
}

/// Session totals so far. Safe to call at any time.
#[must_use]
pub fn snapshot() -> Snapshot {
    if gpu_timing_enabled() {
        report_gpu_frames(false);
    }
    let s = lock(session());
    let current = totals::read_all();
    Snapshot {
        limit_ms: CONTROL.limit_ms.load(Ordering::Relaxed),
        gpu_timing: gpu_timing_enabled(),
        frames: s.frames,
        slow_frames: s.slow_frames,
        total: s.total,
        slow_total: s.slow_total,
        other_total: s.other_total,
        worst: s.worst.clone(),
        readback: s.readback.clone(),
        descriptors: descriptor_scans(current.descriptors, s.descriptors_start),
        uploads: upload_copies(current.uploads, s.uploads_start),
        va_table_builds: current.misc[totals::misc::VA_TABLE_BUILDS]
            .saturating_sub(s.va_table_builds_start),
        va_table_repeat_gen_builds: current.misc[totals::misc::VA_TABLE_REPEAT_GEN_BUILDS]
            .saturating_sub(s.va_table_repeat_gen_builds_start),
        hard_faults: s
            .faults_start
            .and_then(|start| Some(faults::sample()?.saturating_sub(start))),
        slow_hard_faults: s.slow_hard_faults,
        in_progress_ms: s
            .last
            .map_or(0.0, |(at, _)| at.elapsed().as_secs_f64() * 1000.0),
        gpu_dropped_spans: gpu::dropped_spans(),
    }
}

/// Read-only, non-blocking snapshot of session totals so far.
///
/// Unlike [`snapshot`], this never harvests GPU timestamps, never submits to the host queue,
/// never prints to `stderr`, never invokes OS fault queries (reading the background sampler's
/// cached count instead), and never mutates session or timer state. Returns `None` immediately
/// when another thread currently holds the session lock (for example during `on_present`) or the
/// registry of the threads' totals.
#[must_use]
pub fn try_snapshot_read_only() -> Option<Snapshot> {
    let s = match session().try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(poison)) => poison.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return None,
    };
    let current = totals::try_read_all()?;
    Some(Snapshot {
        limit_ms: CONTROL.limit_ms.load(Ordering::Relaxed),
        gpu_timing: gpu_timing_enabled(),
        frames: s.frames,
        slow_frames: s.slow_frames,
        total: s.total,
        slow_total: s.slow_total,
        other_total: s.other_total,
        worst: s.worst.clone(),
        readback: s.readback.clone(),
        descriptors: descriptor_scans(current.descriptors, s.descriptors_start),
        uploads: upload_copies(current.uploads, s.uploads_start),
        va_table_builds: current.misc[totals::misc::VA_TABLE_BUILDS]
            .saturating_sub(s.va_table_builds_start),
        va_table_repeat_gen_builds: current.misc[totals::misc::VA_TABLE_REPEAT_GEN_BUILDS]
            .saturating_sub(s.va_table_repeat_gen_builds_start),
        hard_faults: s
            .faults_start
            .map(|start| faults::latest().saturating_sub(start)),
        slow_hard_faults: s.slow_hard_faults,
        in_progress_ms: s
            .last
            .map_or(0.0, |(at, _)| at.elapsed().as_secs_f64() * 1000.0),
        gpu_dropped_spans: gpu::dropped_spans(),
    })
}

/// Start a new session's totals.
pub fn begin_session() {
    {
        // Under the lock, or a present in between would be forgotten.
        let mut session = lock(session());
        *session = Session::new();
        CONTROL.present_thread.store(0, Ordering::Relaxed);
    }
    CONTROL.device_lost.store(false, Ordering::Release);
    lock(fence_events()).clear();
    lock(readback_reason()).take();
    crate::trace::clear_last_present();
    gpu::begin_session();
}
