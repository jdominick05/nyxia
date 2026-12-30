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

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU8, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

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

    /// Querying a thread's cycle count costs a few hundred nanoseconds, too much for every draw
    /// and every guest sleep. Recording is all CPU, so its wall time stands in for its cycles;
    /// guest waits and sleeps are all off the CPU.
    const fn clock(self) -> Clock {
        match self {
            Category::Record => Clock::AllCpu,
            Category::GuestWaitGpu | Category::GuestWait | Category::GuestSleep => Clock::OffCpu,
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

/// The cycle count a scope of `category` starts or ends at (`0` when it is not measured).
fn cycles_at(category: Category) -> u64 {
    if category.clock() == Clock::Measured {
        cpu_clock::thread_cycles()
    } else {
        0
    }
}

/// CPU cycles `open` used up to `now`, nested scopes included: they were `child_ns` long and
/// used `child_cycles`. An estimate covers only the scope's own time, so a wait nested in
/// recording is not counted as CPU.
fn cycles_used(open: &Open, end: u64, elapsed_ns: u64, child_ns: u64, child_cycles: u64) -> u64 {
    match open.category.clock() {
        Clock::Measured => end.saturating_sub(open.cycles),
        Clock::AllCpu => {
            let own = elapsed_ns.saturating_sub(child_ns) as f64;
            child_cycles.saturating_add((own * cpu_clock::cycles_per_ms() / 1e6) as u64)
        }
        Clock::OffCpu => 0,
    }
}

static ENABLED: AtomicBool = AtomicBool::new(false);
static LIMIT_MS: AtomicU64 = AtomicU64::new(DEFAULT_SLOW_FRAME_MS);
static GPU_TIMING: AtomicBool = AtomicBool::new(false);
static BREAKDOWN: AtomicU8 = AtomicU8::new(Breakdown::Off as u8);
static DEVICE_LOST: AtomicBool = AtomicBool::new(false);
static OTHER_NS: [AtomicU64; COUNT] = [const { AtomicU64::new(0) }; COUNT];
static SHADOW_BYTES_HASHED: AtomicU64 = AtomicU64::new(0);
static DESCRIPTOR: DescriptorCounters = DescriptorCounters::new();
static UPLOAD: UploadCounters = UploadCounters::new();
static SUBMITS: AtomicU64 = AtomicU64::new(0);
static LISTS_CREATED: AtomicU64 = AtomicU64::new(0);
static LISTS_REBEGUN: AtomicU64 = AtomicU64::new(0);
static FRAME_INDEX: AtomicU64 = AtomicU64::new(0);
static THREAD_IDS: AtomicU64 = AtomicU64::new(1);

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
    child_ns: u64,
    child_cycles: u64,
}

struct ThreadState {
    id: u64,
    background: bool,
    stack: Vec<Open>,
    ns: [u64; COUNT],
    cycles: [u64; COUNT],
    /// GPU wait time by the category that waited.
    waits_ns: HashMap<&'static str, u64>,
    longest_wait: Option<(u64, &'static str, &'static str, u64)>,
    queue: &'static str,
    /// Cycle count at the last frame this thread closed.
    frame_cycles: u64,
    /// What this thread had added to `OTHER_NS` at its last closed frame.
    published_ns: [u64; COUNT],
    total_published_ns: [u64; COUNT],
}

impl ThreadState {
    fn new() -> Self {
        Self {
            id: THREAD_IDS.fetch_add(1, Ordering::Relaxed),
            background: false,
            stack: Vec::with_capacity(8),
            ns: [0; COUNT],
            cycles: [0; COUNT],
            waits_ns: HashMap::new(),
            longest_wait: None,
            queue: "-",
            frame_cycles: cpu_clock::thread_cycles(),
            published_ns: [0; COUNT],
            total_published_ns: [0; COUNT],
        }
    }

    fn credit(&mut self, category: Category, ns: u64, cycles: u64) {
        let i = category as usize;
        self.ns[i] = self.ns[i].saturating_add(ns);
        self.cycles[i] = self.cycles[i].saturating_add(cycles);
        if !self.background && !category.is_idle() {
            OTHER_NS[i].fetch_add(ns, Ordering::Relaxed);
            self.total_published_ns[i] = self.total_published_ns[i].saturating_add(ns);
        }
    }

    /// Credit the time of every open scope so far and restart them, so a frame boundary inside a
    /// scope splits its time correctly.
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
            self.stack[i] = Open {
                category: open.category,
                start: now,
                cycles: if open.category.clock() == Clock::Measured {
                    cycles
                } else {
                    0
                },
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
        LIMIT_MS.store(limit_ms, Ordering::Release);
    }
    GPU_TIMING.store(gpu_timing && limit_ms != 0, Ordering::Release);
    BREAKDOWN.store(Breakdown::Off as u8, Ordering::Release);
    ENABLED.store(limit_ms != 0, Ordering::Release);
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
    if breakdown != Breakdown::Off && ENABLED.load(Ordering::Acquire) {
        GPU_TIMING.store(true, Ordering::Release);
        BREAKDOWN.store(breakdown as u8, Ordering::Release);
    } else {
        BREAKDOWN.store(Breakdown::Off as u8, Ordering::Release);
    }
}

/// The breakdown in effect.
#[must_use]
pub fn gpu_breakdown() -> Breakdown {
    if !gpu_timing_enabled() {
        return Breakdown::Off;
    }
    match BREAKDOWN.load(Ordering::Relaxed) {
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
    ENABLED.load(Ordering::Relaxed) && counts_this_thread()
}

/// Whether GPU timing is on.
#[inline]
#[must_use]
pub fn gpu_timing_enabled() -> bool {
    GPU_TIMING.load(Ordering::Relaxed) && counts_this_thread()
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
    let active = with_thread(|state| {
        // A wait or submit a diagnostic causes is the diagnostic's cost.
        let parent = state.stack.last().map(|o| o.category);
        let category = match parent {
            Some(p)
                if p.is_diagnostic()
                    && matches!(category, Category::GpuWait | Category::VkSubmit) =>
            {
                p
            }
            _ => category,
        };
        state.stack.push(Open {
            category,
            start: Instant::now(),
            cycles: cycles_at(category),
            child_ns: 0,
            child_cycles: 0,
        });
    })
    .is_some();
    Scope { active }
}

impl Drop for Scope {
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let now = Instant::now();
        with_thread(|state| {
            let Some(open) = state.stack.pop() else {
                return;
            };
            let elapsed = nanos(now.saturating_duration_since(open.start));
            let end = cycles_at(open.category);
            let used = cycles_used(&open, end, elapsed, open.child_ns, open.child_cycles);
            state.credit(
                open.category,
                elapsed.saturating_sub(open.child_ns),
                used.saturating_sub(open.child_cycles),
            );
            if let Some(parent) = state.stack.last_mut() {
                parent.child_ns = parent.child_ns.saturating_add(elapsed);
                parent.child_cycles = parent.child_cycles.saturating_add(used);
            }
        });
    }
}

/// A scope around a blocking GPU wait, which also remembers who waited and on what.
#[must_use]
pub struct WaitScope {
    start: Option<Instant>,
    waiter: &'static str,
    value: u64,
    _scope: Scope,
}

/// Charge a blocking host wait for timeline `value` (`0` for a full idle).
pub fn gpu_wait(value: u64) -> WaitScope {
    if !enabled() {
        return WaitScope {
            start: None,
            waiter: "",
            value,
            _scope: Scope { active: false },
        };
    }
    let waiter = with_thread(|s| s.stack.last().map_or("unscoped", |o| o.category.name()))
        .unwrap_or("unscoped");
    WaitScope {
        start: Some(Instant::now()),
        waiter,
        value,
        _scope: scope(Category::GpuWait),
    }
}

impl Drop for WaitScope {
    fn drop(&mut self) {
        let Some(start) = self.start else {
            return;
        };
        let ns = nanos(start.elapsed());
        with_thread(|state| {
            *state.waits_ns.entry(self.waiter).or_default() += ns;
            if state.longest_wait.is_none_or(|(max, ..)| ns > max) {
                state.longest_wait = Some((ns, self.waiter, state.queue, self.value));
            }
        });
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
pub(crate) fn readback(reason: &'static str) -> Scope {
    if enabled() {
        *lock(readback_reason()) = Some(reason);
    }
    scope(Category::Readback)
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
pub fn queue_label(queue: &'static str) -> QueueLabel {
    if !enabled() {
        return QueueLabel(None);
    }
    QueueLabel(with_thread(|s| std::mem::replace(&mut s.queue, queue)))
}

impl Drop for QueueLabel {
    fn drop(&mut self) {
        if let Some(previous) = self.0 {
            with_thread(|s| s.queue = previous);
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

/// A guest thread is about to block on `handles` (none for a sleep).
pub fn guest_wait(handles: &[u64]) -> Scope {
    if !enabled() {
        return Scope { active: false };
    }
    let category = if handles.is_empty() {
        Category::GuestSleep
    } else {
        let events = lock(fence_events());
        if handles.iter().any(|h| events.contains(h)) {
            Category::GuestWaitGpu
        } else {
            Category::GuestWait
        }
    };
    scope(category)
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

const DESCRIPTOR_COUNTER_COUNT: usize = 22;

/// What one sync spent after its scan.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DescriptorMirrorCost {
    pub(crate) host_writes: u64,
    pub(crate) lock: Duration,
    pub(crate) resolve: Duration,
    pub(crate) commit: Duration,
    pub(crate) host: Duration,
}

struct DescriptorCounters {
    submissions: AtomicU64,
    slots: AtomicU64,
    changed_blocks: AtomicU64,
    mirrored_slots: AtomicU64,
    cleared_slots: AtomicU64,
    left_slots: AtomicU64,
    wall_ns: AtomicU64,
    /// CPU time of the measured scans, in cycles.
    cycles: AtomicU64,
    /// Wall time of the scans whose CPU time was not measured.
    unmeasured_ns: AtomicU64,
    host_writes: AtomicU64,
    lock_ns: AtomicU64,
    resolve_ns: AtomicU64,
    commit_ns: AtomicU64,
    host_ns: AtomicU64,
    heapless_submissions: AtomicU64,
    off_submit_syncs: AtomicU64,
    off_submit_slots: AtomicU64,
    off_submit_ns: AtomicU64,
    token_exclusive_locks: AtomicU64,
    token_shared_hits: AtomicU64,
    copied_slots: AtomicU64,
    copied_runs: AtomicU64,
}

impl DescriptorCounters {
    const fn new() -> Self {
        Self {
            submissions: AtomicU64::new(0),
            slots: AtomicU64::new(0),
            changed_blocks: AtomicU64::new(0),
            mirrored_slots: AtomicU64::new(0),
            cleared_slots: AtomicU64::new(0),
            left_slots: AtomicU64::new(0),
            wall_ns: AtomicU64::new(0),
            cycles: AtomicU64::new(0),
            unmeasured_ns: AtomicU64::new(0),
            host_writes: AtomicU64::new(0),
            lock_ns: AtomicU64::new(0),
            resolve_ns: AtomicU64::new(0),
            commit_ns: AtomicU64::new(0),
            host_ns: AtomicU64::new(0),
            heapless_submissions: AtomicU64::new(0),
            off_submit_syncs: AtomicU64::new(0),
            off_submit_slots: AtomicU64::new(0),
            off_submit_ns: AtomicU64::new(0),
            token_exclusive_locks: AtomicU64::new(0),
            token_shared_hits: AtomicU64::new(0),
            copied_slots: AtomicU64::new(0),
            copied_runs: AtomicU64::new(0),
        }
    }

    /// The counters since the session began, unconverted.
    fn read(&self) -> [u64; DESCRIPTOR_COUNTER_COUNT] {
        [
            &self.submissions,
            &self.slots,
            &self.changed_blocks,
            &self.mirrored_slots,
            &self.cleared_slots,
            &self.left_slots,
            &self.wall_ns,
            &self.cycles,
            &self.unmeasured_ns,
            &self.host_writes,
            &self.lock_ns,
            &self.resolve_ns,
            &self.commit_ns,
            &self.host_ns,
            &self.heapless_submissions,
            &self.off_submit_syncs,
            &self.off_submit_slots,
            &self.off_submit_ns,
            &self.token_exclusive_locks,
            &self.token_shared_hits,
            &self.copied_slots,
            &self.copied_runs,
        ]
        .map(|counter| counter.load(Ordering::Relaxed))
    }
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

struct UploadCounters {
    snapshot_bytes: AtomicU64,
    staged_bytes: AtomicU64,
    baseline_bytes: AtomicU64,
    fresh_buffers: AtomicU64,
    scan_us: AtomicU64,
    prepare_us: AtomicU64,
    stage_us: AtomicU64,
    /// Spare buffer bytes held now, on every device; kept while accounting is off too.
    spare_bytes: AtomicI64,
}

impl UploadCounters {
    const fn new() -> Self {
        Self {
            snapshot_bytes: AtomicU64::new(0),
            staged_bytes: AtomicU64::new(0),
            baseline_bytes: AtomicU64::new(0),
            fresh_buffers: AtomicU64::new(0),
            scan_us: AtomicU64::new(0),
            prepare_us: AtomicU64::new(0),
            stage_us: AtomicU64::new(0),
            spare_bytes: AtomicI64::new(0),
        }
    }

    /// The counters since the process began, unconverted.
    fn read(&self) -> [u64; 7] {
        [
            &self.snapshot_bytes,
            &self.staged_bytes,
            &self.baseline_bytes,
            &self.fresh_buffers,
            &self.scan_us,
            &self.prepare_us,
            &self.stage_us,
        ]
        .map(|counter| counter.load(Ordering::Relaxed))
    }
}

/// `now - seen` in reported units.
fn descriptor_scans(
    now: [u64; DESCRIPTOR_COUNTER_COUNT],
    seen: [u64; DESCRIPTOR_COUNTER_COUNT],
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

/// Count time a scan waited for a heap's `last_synced`.
pub(crate) fn add_descriptor_lock_wait(waited: Duration) {
    let ns = u64::try_from(waited.as_nanos()).unwrap_or(u64::MAX);
    DESCRIPTOR.lock_ns.fetch_add(ns, Ordering::Relaxed);
}

thread_local! {
    static OFF_SUBMIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A descriptor sync that no submission asked for, counted apart until this drops.
#[must_use]
pub(crate) struct OffSubmitSync(Option<std::time::Instant>);

pub(crate) fn off_submit_sync() -> OffSubmitSync {
    let started = enabled().then(std::time::Instant::now);
    OFF_SUBMIT.set(started.is_some());
    OffSubmitSync(started)
}

impl Drop for OffSubmitSync {
    fn drop(&mut self) {
        if let Some(started) = self.0 {
            OFF_SUBMIT.set(false);
            let ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            DESCRIPTOR.off_submit_syncs.fetch_add(1, Ordering::Relaxed);
            DESCRIPTOR.off_submit_ns.fetch_add(ns, Ordering::Relaxed);
        }
    }
}

/// Count what one sync spent after its scan.
pub(crate) fn add_descriptor_mirror_cost(cost: &DescriptorMirrorCost) {
    if !enabled() {
        return;
    }
    let ns = |spent: Duration| u64::try_from(spent.as_nanos()).unwrap_or(u64::MAX);
    for (counter, add) in [
        (&DESCRIPTOR.host_writes, cost.host_writes),
        (&DESCRIPTOR.lock_ns, ns(cost.lock)),
        (&DESCRIPTOR.resolve_ns, ns(cost.resolve)),
        (&DESCRIPTOR.commit_ns, ns(cost.commit)),
        (&DESCRIPTOR.host_ns, ns(cost.host)),
    ] {
        counter.fetch_add(add, Ordering::Relaxed);
    }
}

/// Have accounting count the calling test thread.
#[cfg(test)]
pub(crate) fn count_this_test_thread() {
    IN_TEST_SESSION.set(true);
}

/// The descriptor counters since the process started.
#[cfg(test)]
pub(crate) fn descriptor_totals() -> DescriptorScans {
    descriptor_scans(DESCRIPTOR.read(), [0; DESCRIPTOR_COUNTER_COUNT])
}

/// CPU cycles the calling thread has used.
pub(crate) fn thread_cycles() -> u64 {
    cpu_clock::thread_cycles()
}

/// Count a submission that syncs descriptor heaps.
#[inline]
pub(crate) fn add_descriptor_submission() {
    if enabled() {
        DESCRIPTOR.submissions.fetch_add(1, Ordering::Relaxed);
    }
}

/// Count one of those submissions whose lists set no descriptor heap.
pub(crate) fn add_descriptor_heapless_submission() {
    if enabled() {
        DESCRIPTOR
            .heapless_submissions
            .fetch_add(1, Ordering::Relaxed);
    }
}

/// Count one scan of `slots` descriptor slots that took `wall`; `cycles` is its CPU time where
/// it was measured.
pub(crate) fn add_descriptor_scan(slots: u64, wall: Duration, cycles: Option<u64>) {
    let wall_ns = u64::try_from(wall.as_nanos()).unwrap_or(u64::MAX);
    DESCRIPTOR.slots.fetch_add(slots, Ordering::Relaxed);
    DESCRIPTOR.wall_ns.fetch_add(wall_ns, Ordering::Relaxed);
    match cycles {
        Some(cycles) => DESCRIPTOR.cycles.fetch_add(cycles, Ordering::Relaxed),
        None => DESCRIPTOR
            .unmeasured_ns
            .fetch_add(wall_ns, Ordering::Relaxed),
    };
}

/// Count what a sync did with the slots its scan found different.
pub(crate) fn add_descriptor_slot_results(mirrored: u64, cleared: u64, left: u64) {
    if enabled() {
        DESCRIPTOR
            .mirrored_slots
            .fetch_add(mirrored, Ordering::Relaxed);
        DESCRIPTOR
            .cleared_slots
            .fetch_add(cleared, Ordering::Relaxed);
        DESCRIPTOR.left_slots.fetch_add(left, Ordering::Relaxed);
        if OFF_SUBMIT.get() {
            DESCRIPTOR
                .off_submit_slots
                .fetch_add(mirrored + cleared, Ordering::Relaxed);
        }
    }
}

/// Count blocks of descriptor slots that had changed.
pub(crate) fn add_descriptor_changed_blocks(blocks: u64) {
    DESCRIPTOR
        .changed_blocks
        .fetch_add(blocks, Ordering::Relaxed);
}

/// Count one exclusive write lock taken on the descriptor token table.
#[inline]
pub(crate) fn add_descriptor_token_exclusive_lock() {
    add_when_enabled(&DESCRIPTOR.token_exclusive_locks, 1);
}

/// Count descriptor token lookups satisfied under the shared read lock.
#[inline]
pub(crate) fn add_descriptor_token_shared_hits(hits: u64) {
    if hits > 0 {
        add_when_enabled(&DESCRIPTOR.token_shared_hits, hits);
    }
}

/// Count `CopyDescriptors*` copied slots and contiguous destination runs.
#[inline]
pub(crate) fn add_descriptor_copy(slots: u64, runs: u64) {
    if enabled() {
        if slots > 0 {
            DESCRIPTOR.copied_slots.fetch_add(slots, Ordering::Relaxed);
        }
        if runs > 0 {
            DESCRIPTOR.copied_runs.fetch_add(runs, Ordering::Relaxed);
        }
    }
}

fn upload_copies(now: [u64; 7], seen: [u64; 7]) -> UploadCopies {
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

fn add_when_enabled(counter: &AtomicU64, amount: u64) {
    if enabled() {
        counter.fetch_add(amount, Ordering::Relaxed);
    }
}

pub(crate) fn add_upload_snapshot_bytes(bytes: u64) {
    add_when_enabled(&UPLOAD.snapshot_bytes, bytes);
}

pub(crate) fn add_upload_staged_bytes(bytes: u64) {
    add_when_enabled(&UPLOAD.staged_bytes, bytes);
}

pub(crate) fn add_upload_baseline_bytes(bytes: u64) {
    add_when_enabled(&UPLOAD.baseline_bytes, bytes);
}

pub(crate) fn add_upload_fresh_buffer() {
    add_when_enabled(&UPLOAD.fresh_buffers, 1);
}

/// One flush's time by phase, in microseconds.
pub(crate) fn add_upload_time(scan_us: u64, prepare_us: u64, stage_us: u64) {
    add_when_enabled(&UPLOAD.scan_us, scan_us);
    add_when_enabled(&UPLOAD.prepare_us, prepare_us);
    add_when_enabled(&UPLOAD.stage_us, stage_us);
}

pub(crate) fn add_upload_spare_bytes(change: i64) {
    UPLOAD.spare_bytes.fetch_add(change, Ordering::Relaxed);
}

/// Count guest RAM re-hashed to find CPU writes under shadow copies.
#[inline]
pub fn add_shadow_bytes_hashed(bytes: u64) {
    if enabled() {
        SHADOW_BYTES_HASHED.fetch_add(bytes, Ordering::Relaxed);
    }
}

/// Count one host queue submission.
#[inline]
pub(crate) fn add_submit() {
    if enabled() {
        SUBMITS.fetch_add(1, Ordering::Relaxed);
    }
}

/// Count one host command list, which gets a command pool of its own.
#[inline]
pub(crate) fn add_list_created() {
    if enabled() {
        LISTS_CREATED.fetch_add(1, Ordering::Relaxed);
    }
}

/// Count one begin of a list that was submitted before. The host gives it a new command pool when
/// that submission has not finished, and resets its pool otherwise.
#[inline]
pub(crate) fn add_list_rebegun() {
    if enabled() {
        LISTS_REBEGUN.fetch_add(1, Ordering::Relaxed);
    }
}

/// The frame now being built.
pub(crate) fn current_frame() -> u64 {
    FRAME_INDEX.load(Ordering::Relaxed)
}

/// The GPU reported a fault or was lost.
pub fn note_device_lost() {
    if DEVICE_LOST.swap(true, Ordering::AcqRel) {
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
    DEVICE_LOST.load(Ordering::Acquire)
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
    /// Presenting thread CPU time outside every category.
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
    hashed_seen: u64,
    submits_seen: u64,
    descriptors_start: [u64; DESCRIPTOR_COUNTER_COUNT],
    descriptors_seen: [u64; DESCRIPTOR_COUNTER_COUNT],
    uploads_start: [u64; 7],
    uploads_seen: [u64; 7],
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
        Self {
            faults_start,
            faults_seen: faults_start.unwrap_or(0),
            slow_hard_faults: 0,
            last: None,
            other_seen: [0; COUNT],
            lists_created_seen: 0,
            lists_rebegun_seen: 0,
            hashed_seen: 0,
            submits_seen: 0,
            descriptors_start: DESCRIPTOR.read(),
            descriptors_seen: DESCRIPTOR.read(),
            uploads_start: UPLOAD.read(),
            uploads_seen: UPLOAD.read(),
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
        let mut line = format!(
            "[nyxia-frame] {reason} frame={} unfinished_ms={:.0} all_threads:",
            current_frame(),
            at.elapsed().as_secs_f64() * 1000.0
        );
        for &c in Category::ALL {
            let i = c as usize;
            let ns = OTHER_NS[i]
                .load(Ordering::Relaxed)
                .saturating_sub(self.other_seen[i]);
            push_ms(&mut line, c.name(), ns as f64 / 1e6);
        }
        Some(line)
    }

    /// Close the frame on the presenting thread and return it if it was over the limit.
    fn close(&mut self, state: &mut ThreadState, now: Instant, cycles: u64) -> Option<SlowFrame> {
        state.checkpoint(now, cycles);
        let frame = FRAME_INDEX.fetch_add(1, Ordering::Relaxed);
        let ns = std::mem::replace(&mut state.ns, [0; COUNT]);
        let used = std::mem::replace(&mut state.cycles, [0; COUNT]);
        let waits_ns = std::mem::take(&mut state.waits_ns);
        let longest_wait = state.longest_wait.take();
        let frame_cycles =
            cycles.saturating_sub(std::mem::replace(&mut state.frame_cycles, cycles));
        let published: [u64; COUNT] =
            std::array::from_fn(|i| state.total_published_ns[i] - state.published_ns[i]);
        state.published_ns = state.total_published_ns;

        let other_now: [u64; COUNT] = std::array::from_fn(|i| OTHER_NS[i].load(Ordering::Relaxed));
        let other: [f64; COUNT] = std::array::from_fn(|i| {
            other_now[i]
                .saturating_sub(self.other_seen[i])
                .saturating_sub(published[i]) as f64
                / 1e6
        });
        self.other_seen = other_now;
        let created_now = LISTS_CREATED.load(Ordering::Relaxed);
        let lists_created = created_now
            .saturating_sub(std::mem::replace(&mut self.lists_created_seen, created_now));
        let rebegun_now = LISTS_REBEGUN.load(Ordering::Relaxed);
        let lists_rebegun = rebegun_now
            .saturating_sub(std::mem::replace(&mut self.lists_rebegun_seen, rebegun_now));
        let hashed_now = SHADOW_BYTES_HASHED.load(Ordering::Relaxed);
        let hashed =
            hashed_now.saturating_sub(std::mem::replace(&mut self.hashed_seen, hashed_now));
        let submits_now = SUBMITS.load(Ordering::Relaxed);
        let submits =
            submits_now.saturating_sub(std::mem::replace(&mut self.submits_seen, submits_now));
        let scans_now = DESCRIPTOR.read();
        let scans_seen = std::mem::replace(&mut self.descriptors_seen, scans_now);
        let uploads_now = UPLOAD.read();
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
        let scoped_cycles: u64 = used.iter().sum();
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
        let slow = ms >= LIMIT_MS.load(Ordering::Relaxed) as f64;
        // A slow frame can afford asking the OS again; the others take the sampler's value.
        let faults_now = if slow { faults::sample() } else { None }.unwrap_or_else(faults::latest);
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
            shadow_mb_hashed: hashed as f64 / (1024.0 * 1024.0),
            submits,
            descriptors: descriptor_scans(scans_now, scans_seen),
            uploads: upload_copies(uploads_now, uploads_seen),
            upload_spare_bytes: u64::try_from(UPLOAD.spare_bytes.load(Ordering::Relaxed))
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
    let now = Instant::now();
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
    Snapshot {
        limit_ms: LIMIT_MS.load(Ordering::Relaxed),
        gpu_timing: gpu_timing_enabled(),
        frames: s.frames,
        slow_frames: s.slow_frames,
        total: s.total,
        slow_total: s.slow_total,
        other_total: s.other_total,
        worst: s.worst.clone(),
        readback: s.readback.clone(),
        descriptors: descriptor_scans(DESCRIPTOR.read(), s.descriptors_start),
        uploads: upload_copies(UPLOAD.read(), s.uploads_start),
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

/// Start a new session's totals.
pub fn begin_session() {
    *lock(session()) = Session::new();
    DEVICE_LOST.store(false, Ordering::Release);
    lock(fence_events()).clear();
    lock(readback_reason()).take();
    crate::trace::clear_last_present();
    gpu::begin_session();
}
