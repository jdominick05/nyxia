//! GPU time per dispatch, per render pass and per submission (`NYXIA_GPU_FRAME_TIMES=1`), and
//! with `NYXIA_GPU_BREAKDOWN` also per copy, clear and barrier.
//!
//! Sits at the host boundary ([`crate::SessionHostGpu`]), so recorded and replayed command lists
//! are timed alike. Two small marker lists go around the guest's own lists inside its
//! submission, which gives the GPU time per D3D12 queue type including copies and clears. The
//! marker lists are recorded again once the GPU is done with them. One submission that only
//! signals the timer's fence follows per frame, and results are read once it passes; nothing
//! here waits for the GPU, and no lock that recording takes is held across a submission.
//!
//! The host runs every D3D12 queue on one Vulkan queue, and timestamps are not available on copy
//! lists, so their work appears only in the queue totals. The submission brackets also give the
//! busy time of a frame and the time between brackets, when the queue had nothing to run.
//!
//! A timestamp is written once everything before it has finished, so consecutive spans do not
//! overlap and their sum is at most the busy time. The results of a list's spans are copied out
//! once, at the end of the list. The copy waits for its queries, so one after each span likely
//! held back the next dispatch (not measured).

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use gantry_host_api::command::{CommandListKind, SubmitDesc};
use gantry_host_api::query::{QueryHeapDesc, QueryKind, QueryRange};
use gantry_host_api::resource::{BufferDesc, BufferUsage, MemoryClass};
use gantry_host_api::{
    BufferId, CommandListId, ComputePipelineId, FenceId, GpuAddress, GpuResult, GraphicsPipelineId,
    HostGpu, QueryHeapId,
};

use super::{Category, lock, scope};

/// Spans that may be in flight at once; each is two queries and 16 readback bytes.
pub const SPAN_SLOTS: u32 = 32 * 1024;
/// Slots that spans leave free, so that a submission always gets its bracket.
const BRACKET_SLOTS: usize = 2048;
/// Spans recorded in one frame with the breakdown on; the rest are counted as `capped`.
pub const MAX_FRAME_SPANS: u64 = 8192;
/// Most expensive entries listed per frame.
const TOP_ENTRIES: usize = 8;
/// The same with the breakdown on.
const BREAKDOWN_TOP_ENTRIES: usize = 20;
const SLOT_BYTES: u64 = 2 * QueryRange::RESULT_BYTES;
/// Marker lists one timer may create. A submission holds two until the GPU is done with it, and a
/// list is kept for reuse with its command pool, which can cost megabytes of video memory. Beyond
/// the bound a submission goes untimed and is counted as such.
pub(super) const MAX_MARKER_LISTS: usize = 128;
/// A frame longer than this many submissions, or than a quarter of the span slots, is signalled
/// before it ends so that its lists and slots come back.
const SIGNAL_BACKLOG: usize = MAX_MARKER_LISTS / 4;

static DROPPED: AtomicU64 = AtomicU64::new(0);

/// What a timed span covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SpanKind {
    /// One `dispatch`.
    Dispatch,
    /// One indirect dispatch call.
    DispatchIndirect,
    /// One render pass.
    Pass,
    /// One copy, fill or resolve (breakdown only).
    Copy,
    /// One clear outside a render pass (breakdown only).
    Clear,
    /// One barrier call (breakdown only).
    Barrier,
}

impl SpanKind {
    const fn name(self) -> &'static str {
        match self {
            SpanKind::Dispatch => "dispatch",
            SpanKind::DispatchIndirect => "dispatch_indirect",
            SpanKind::Pass => "pass",
            SpanKind::Copy => "copy",
            SpanKind::Clear => "clear",
            SpanKind::Barrier => "barrier",
        }
    }
}

/// Commands recorded into the lists of a frame's submissions, counted at the host boundary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpuCounts {
    /// Dispatches, direct and indirect.
    pub dispatches: u64,
    /// Render passes.
    pub passes: u64,
    /// Draw calls.
    pub draws: u64,
    /// Copies, fills and resolves.
    pub copies: u64,
    /// Clears outside the load operation of a pass.
    pub clears: u64,
    /// Global barrier calls from every stage to every stage: nothing overlaps across one.
    pub full_barriers: u64,
    /// Global barrier calls with every stage on one side only.
    pub one_sided_barriers: u64,
    /// The other global barrier calls.
    pub narrow_barriers: u64,
    /// Resource barrier calls.
    pub barrier_calls: u64,
    /// Resource barrier calls with a `Common` or `Present` state, which means every stage.
    pub all_stage_barrier_calls: u64,
    /// Resources in resource barrier calls.
    pub barrier_entries: u64,
    /// Those that stay in `UnorderedAccess`.
    pub uav_entries: u64,
    /// Spans not taken because the frame is an untimed one.
    pub off: u64,
    /// Spans not taken because the frame had [`MAX_FRAME_SPANS`].
    pub capped: u64,
    /// Spans taken whose results could not be copied out.
    pub lost: u64,
}

impl GpuCounts {
    fn add(&mut self, o: &Self) {
        self.dispatches += o.dispatches;
        self.passes += o.passes;
        self.draws += o.draws;
        self.copies += o.copies;
        self.clears += o.clears;
        self.full_barriers += o.full_barriers;
        self.one_sided_barriers += o.one_sided_barriers;
        self.narrow_barriers += o.narrow_barriers;
        self.barrier_calls += o.barrier_calls;
        self.all_stage_barrier_calls += o.all_stage_barrier_calls;
        self.barrier_entries += o.barrier_entries;
        self.uav_entries += o.uav_entries;
        self.off += o.off;
        self.capped += o.capped;
        self.lost += o.lost;
    }
}

/// Aggregated spans of one kind and pipeline within a frame.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuEntry {
    /// Span kind.
    pub kind: SpanKind,
    /// Shader digest prefix, the SPIR-V digest (`spv:`) when the guest one was never given,
    /// `-` when neither is known, or what a copy, clear or barrier was.
    pub pipeline: Arc<str>,
    /// Spans.
    pub count: u64,
    /// Draw calls inside those spans (passes only).
    pub draws: u64,
    /// Pipeline changes between those draws (passes only); the label is the first pipeline.
    pub pipelines: u64,
    /// SPIR-V words of the pipeline's stages, or `0` when unknown.
    pub words: u64,
    /// GPU milliseconds.
    pub ms: f64,
}

/// GPU time of the work submitted during one frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FrameGpu {
    /// Milliseconds spent in submissions from direct queues.
    pub direct_ms: f64,
    /// Milliseconds spent in submissions from compute queues.
    pub compute_ms: f64,
    /// Milliseconds spent in submissions from copy queues.
    pub copy_ms: f64,
    /// Milliseconds spent in other host submissions (uploads, readbacks, present).
    pub other_ms: f64,
    /// Host submissions.
    pub submits: u64,
    /// Dispatches and passes timed.
    pub spans: u64,
    /// Most expensive entries.
    pub top: Vec<GpuEntry>,
    /// Submissions that had not completed when this was taken.
    pub incomplete: u64,
    /// Milliseconds covered by at least one submission bracket.
    pub busy_ms: f64,
    /// Milliseconds between brackets, from the end of the frame before.
    pub idle_ms: f64,
    /// Milliseconds inside spans; the rest of `busy_ms` is in no span.
    pub covered_ms: f64,
    /// Submissions without a bracket, so missing from every total above.
    pub unbracketed: u64,
    /// Whether the breakdown is on.
    pub breakdown: bool,
    /// Commands in the submitted lists.
    pub counts: GpuCounts,
    /// Spans and milliseconds by kind; barriers by what they were.
    pub kinds: Vec<(String, u64, f64)>,
}

/// One entry of a frame's list while it is being summed.
#[derive(Clone, Copy, Default)]
struct Sum {
    count: u64,
    draws: u64,
    pipelines: u64,
    words: u64,
    ms: f64,
}

#[derive(Default)]
struct FrameAccum {
    result: FrameGpu,
    pending: u64,
    entries: HashMap<(SpanKind, Arc<str>), Sum>,
    /// Start and end ticks of every bracket.
    brackets: Vec<(u64, u64)>,
    ms_per_tick: f64,
}

fn frames() -> &'static Mutex<BTreeMap<u64, FrameAccum>> {
    static FRAMES: OnceLock<Mutex<BTreeMap<u64, FrameAccum>>> = OnceLock::new();
    FRAMES.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// The last tick of each recent frame's brackets, where the next frame's idle time starts.
fn frame_ends() -> &'static Mutex<BTreeMap<u64, u64>> {
    static ENDS: OnceLock<Mutex<BTreeMap<u64, u64>>> = OnceLock::new();
    ENDS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

/// Ticks covered by `brackets`, and the ticks between them from `previous_end` on.
pub(super) fn busy_and_idle(brackets: &mut [(u64, u64)], previous_end: Option<u64>) -> (u64, u64) {
    brackets.sort_unstable();
    let (mut busy, mut idle) = (0u64, 0u64);
    let mut cursor = previous_end;
    for &(start, end) in brackets.iter() {
        let from = cursor.map_or(start, |c| start.max(c));
        busy += end.saturating_sub(from);
        idle += cursor.map_or(0, |c| start.saturating_sub(c));
        cursor = Some(cursor.map_or(end, |c| c.max(end)));
    }
    (busy, idle)
}

/// What a pipeline is called and how large it is.
#[derive(Clone)]
struct Module {
    label: Arc<str>,
    words: u64,
}

impl Module {
    /// From the SPIR-V of the stages, the one that names the pipeline last.
    fn of(stages: &[&[u32]]) -> Self {
        let mut hasher = blake3::Hasher::new();
        for word in stages.last().copied().unwrap_or_default() {
            hasher.update(&word.to_le_bytes());
        }
        let digest = hasher.finalize().to_hex();
        Self {
            label: format!("spv:{}", &digest[..16]).into(),
            words: stages.iter().map(|s| s.len() as u64).sum(),
        }
    }
}

#[derive(Default)]
struct Labels {
    compute: HashMap<ComputePipelineId, Arc<str>>,
    graphics: HashMap<GraphicsPipelineId, Arc<str>>,
    compute_modules: HashMap<ComputePipelineId, Module>,
    graphics_modules: HashMap<GraphicsPipelineId, Module>,
}

impl Labels {
    /// The guest digest if one was given, else the SPIR-V digest, and the word count.
    fn name(guest: Option<&Arc<str>>, module: Option<&Module>) -> (Arc<str>, u64) {
        let label = guest
            .or_else(|| module.map(|m| &m.label))
            .cloned()
            .unwrap_or_else(|| "-".into());
        (label, module.map_or(0, |m| m.words))
    }
}

fn labels() -> &'static Mutex<Labels> {
    static LABELS: OnceLock<Mutex<Labels>> = OnceLock::new();
    LABELS.get_or_init(|| Mutex::new(Labels::default()))
}

fn timers() -> &'static Mutex<Vec<Weak<GpuTimer>>> {
    static TIMERS: OnceLock<Mutex<Vec<Weak<GpuTimer>>>> = OnceLock::new();
    TIMERS.get_or_init(|| Mutex::new(Vec::new()))
}

/// Name a compute pipeline in GPU reports.
pub fn label_compute_pipeline(pipeline: ComputePipelineId, label: impl FnOnce() -> String) {
    if super::gpu_timing_enabled() {
        lock(labels())
            .compute
            .entry(pipeline)
            .or_insert_with(|| label().into());
    }
}

/// Name a graphics pipeline in GPU reports.
pub fn label_graphics_pipeline(pipeline: GraphicsPipelineId, label: impl FnOnce() -> String) {
    if super::gpu_timing_enabled() {
        lock(labels())
            .graphics
            .entry(pipeline)
            .or_insert_with(|| label().into());
    }
}

/// Note the SPIR-V of a new compute pipeline.
pub fn describe_compute_pipeline(pipeline: ComputePipelineId, stages: &[&[u32]]) {
    if super::gpu_timing_enabled() {
        let module = Module::of(stages);
        lock(labels()).compute_modules.insert(pipeline, module);
    }
}

/// Note the SPIR-V of a new graphics or mesh pipeline, the pixel stage last.
pub fn describe_graphics_pipeline(pipeline: GraphicsPipelineId, stages: &[&[u32]]) {
    if super::gpu_timing_enabled() {
        let module = Module::of(stages);
        lock(labels()).graphics_modules.insert(pipeline, module);
    }
}

pub(super) fn dropped_spans() -> u64 {
    DROPPED.load(Ordering::Relaxed)
}

pub(super) fn begin_session() {
    // Pipeline ids start over with a new host.
    *lock(labels()) = Labels::default();
    lock(frames()).clear();
    lock(frame_ends()).clear();
    DROPPED.store(0, Ordering::Relaxed);
}

/// Read the completed results of every live timer. Never waits.
pub(super) fn harvest_all() {
    let live: Vec<Arc<GpuTimer>> = {
        let mut timers = lock(timers());
        timers.retain(|t| t.strong_count() > 0);
        timers.iter().filter_map(Weak::upgrade).collect()
    };
    for timer in live {
        timer.harvest();
    }
}

/// Remove and return `frame` if all of its submissions have completed (or regardless, when
/// `flush`). `None` while it is still being built or executed.
pub(super) fn take_frame(frame: u64, flush: bool) -> Option<FrameGpu> {
    if !flush && frame >= super::current_frame() {
        return None;
    }
    let mut frames = lock(frames());
    if !flush && frames.get(&frame).is_some_and(|f| f.pending > 0) {
        return None;
    }
    let Some(mut accum) = frames.remove(&frame) else {
        return Some(FrameGpu::default());
    };
    let mut result = accum.result;
    result.incomplete = accum.pending;
    result.breakdown = super::gpu_breakdown() != super::Breakdown::Off;
    // Only the frame directly before: any older end would count whole frames as idle.
    let previous_end = frame
        .checked_sub(1)
        .and_then(|before| lock(frame_ends()).get(&before).copied());
    let (busy, idle) = busy_and_idle(&mut accum.brackets, previous_end);
    result.busy_ms = busy as f64 * accum.ms_per_tick;
    result.idle_ms = idle as f64 * accum.ms_per_tick;
    let mut kinds: BTreeMap<String, (u64, f64)> = BTreeMap::new();
    let mut top: Vec<GpuEntry> = accum
        .entries
        .into_iter()
        .map(|((kind, pipeline), sum)| {
            let name = match kind {
                SpanKind::Barrier => format!("barrier_{pipeline}"),
                _ => kind.name().to_string(),
            };
            let total = kinds.entry(name).or_default();
            total.0 += sum.count;
            total.1 += sum.ms;
            GpuEntry {
                kind,
                pipeline,
                count: sum.count,
                draws: sum.draws,
                pipelines: sum.pipelines,
                words: sum.words,
                ms: sum.ms,
            }
        })
        .collect();
    result.covered_ms = top.iter().fold(0.0, |sum, e| sum + e.ms);
    result.kinds = kinds
        .into_iter()
        .map(|(name, (count, ms))| (name, count, ms))
        .collect();
    result.kinds.sort_by(|a, b| b.2.total_cmp(&a.2));
    top.sort_by(|a, b| b.ms.total_cmp(&a.ms));
    top.truncate(if result.breakdown {
        BREAKDOWN_TOP_ENTRIES
    } else {
        TOP_ENTRIES
    });
    result.top = top;
    Some(result)
}

pub(super) fn forget_frames_before(frame: u64) {
    lock(frames()).retain(|&f, _| f >= frame);
    lock(frame_ends()).retain(|&f, _| f >= frame);
}

/// The log line for a slow frame's GPU work.
#[must_use]
pub fn format_frame(frame: u64, gpu: &FrameGpu) -> String {
    let mut line = format!(
        "[nyxia-frame-gpu] frame={frame} submits={} queue_ms: direct={:.1} compute={:.1} copy={:.1} other={:.1} spans={}",
        gpu.submits, gpu.direct_ms, gpu.compute_ms, gpu.copy_ms, gpu.other_ms, gpu.spans
    );
    if gpu.incomplete > 0 {
        let _ = write!(line, " incomplete_submits={}", gpu.incomplete);
    }
    let _ = write!(
        line,
        " busy_ms={:.1} idle_ms={:.1} covered_ms={:.1}",
        gpu.busy_ms, gpu.idle_ms, gpu.covered_ms
    );
    if gpu.unbracketed > 0 {
        let _ = write!(line, " unbracketed={}", gpu.unbracketed);
    }
    if gpu.counts.lost > 0 {
        let _ = write!(line, " lost_spans={}", gpu.counts.lost);
    }
    if gpu.breakdown {
        let c = &gpu.counts;
        let _ = write!(
            line,
            " off={} capped={} | count: dispatches={} passes={} draws={} copies={} clears={} \
             full_barriers={} one_sided_barriers={} narrow_barriers={} barrier_calls={} \
             all_stage_barrier_calls={} barrier_entries={} uav_entries={}",
            c.off,
            c.capped,
            c.dispatches,
            c.passes,
            c.draws,
            c.copies,
            c.clears,
            c.full_barriers,
            c.one_sided_barriers,
            c.narrow_barriers,
            c.barrier_calls,
            c.all_stage_barrier_calls,
            c.barrier_entries,
            c.uav_entries
        );
        if !gpu.kinds.is_empty() {
            line.push_str(" | kinds:");
            for (name, count, ms) in &gpu.kinds {
                let _ = write!(line, " {name} x{count} {ms:.1}ms;");
            }
        }
    }
    if !gpu.top.is_empty() {
        line.push_str(" | top:");
        for e in &gpu.top {
            let _ = write!(
                line,
                " {}:{} x{} {:.1}ms",
                e.kind.name(),
                e.pipeline,
                e.count,
                e.ms
            );
            if e.kind == SpanKind::Pass {
                let _ = write!(line, " draws={}", e.draws);
                if gpu.breakdown {
                    let _ = write!(line, " pipelines={}", e.pipelines);
                }
            }
            if gpu.breakdown && e.words > 0 {
                let _ = write!(line, " words={}", e.words);
            }
            line.push(';');
        }
    }
    line
}

#[derive(Clone, Copy)]
struct Span {
    slot: u32,
    kind: SpanKind,
    compute: Option<ComputePipelineId>,
    graphics: Option<GraphicsPipelineId>,
    /// What a copy, clear or barrier was.
    tag: &'static str,
    draws: u64,
    pipelines: u64,
    /// The end timestamp was written.
    closed: bool,
    /// The list copies the pair to the readback buffer. Otherwise the slot holds an earlier
    /// span's values.
    resolved: bool,
}

impl Span {
    fn new(slot: u32, kind: SpanKind) -> Self {
        Self {
            slot,
            kind,
            compute: None,
            graphics: None,
            tag: "",
            draws: 0,
            pipelines: 0,
            closed: false,
            resolved: false,
        }
    }
}

struct ListState {
    kind: CommandListKind,
    compute: Option<ComputePipelineId>,
    graphics: Option<GraphicsPipelineId>,
    pass: Option<Span>,
    spans: Vec<Span>,
    /// A render pass is open, whether or not it is timed.
    in_pass: bool,
    /// The pipeline of the last draw in the open pass.
    drawn: Option<GraphicsPipelineId>,
    counts: GpuCounts,
}

struct Pool {
    heap: QueryHeapId,
    buffer: BufferId,
    base_offset: u64,
    address: GpuAddress,
    ms_per_tick: f64,
    fence: FenceId,
    last_value: u64,
    free: Vec<u32>,
}

/// The slot and the two marker lists around one submission.
#[derive(Clone, Copy)]
struct Bracket {
    slot: u32,
    markers: [CommandListId; 2],
}

struct Pending {
    /// Fence value that covers the submission; `0` until one is signalled.
    value: u64,
    frame: u64,
    queue: &'static str,
    bracket: Option<Bracket>,
    spans: Vec<Span>,
    counts: GpuCounts,
}

#[derive(Default)]
struct State {
    pool: Option<Pool>,
    unavailable: bool,
    lists: HashMap<CommandListId, ListState>,
    /// Submitted, waiting for the next fence signal.
    unsignalled: Vec<Pending>,
    /// Signalled, waiting for the GPU.
    pending: VecDeque<Pending>,
    idle_markers: Vec<CommandListId>,
    /// Marker lists that exist, idle or not.
    marker_lists: usize,
    /// The frame whose spans `budget_used` counts.
    budget_frame: u64,
    budget_used: u64,
}

/// Timestamp state for one host.
pub struct GpuTimer {
    host: Weak<dyn HostGpu>,
    state: Mutex<State>,
    /// Keeps fence values in submission order; recording never takes it.
    signalling: Mutex<()>,
}

impl GpuTimer {
    /// A timer issuing its queries on `host`. Holds it weakly, so it never keeps a device alive.
    #[must_use]
    pub fn new(host: &Arc<dyn HostGpu>) -> Arc<Self> {
        let timer = Arc::new(Self {
            host: Arc::downgrade(host),
            state: Mutex::new(State::default()),
            signalling: Mutex::new(()),
        });
        lock(timers()).push(Arc::downgrade(&timer));
        timer
    }

    /// Remember a new command list's kind.
    pub fn list_created(&self, list: CommandListId, kind: CommandListKind) {
        lock(&self.state).lists.insert(
            list,
            ListState {
                kind,
                compute: None,
                graphics: None,
                pass: None,
                spans: Vec::new(),
                in_pass: false,
                drawn: None,
                counts: GpuCounts::default(),
            },
        );
    }

    /// Free the slots of a list that was destroyed or reset without being submitted.
    pub fn list_released(&self, list: CommandListId, destroyed: bool) {
        let mut state = lock(&self.state);
        let State { pool, lists, .. } = &mut *state;
        let Some(entry) = lists.get_mut(&list) else {
            return;
        };
        if let Some(pool) = pool.as_mut() {
            pool.free.extend(entry.spans.iter().map(|s| s.slot));
            pool.free.extend(entry.pass.iter().map(|s| s.slot));
        }
        entry.spans.clear();
        entry.pass = None;
        entry.in_pass = false;
        entry.drawn = None;
        entry.counts = GpuCounts::default();
        if destroyed {
            lists.remove(&list);
        }
    }

    /// Track the bound compute pipeline.
    pub fn bound_compute(&self, list: CommandListId, pipeline: ComputePipelineId) {
        if let Some(entry) = lock(&self.state).lists.get_mut(&list) {
            entry.compute = Some(pipeline);
        }
    }

    /// Track the bound graphics pipeline.
    pub fn bound_graphics(&self, list: CommandListId, pipeline: GraphicsPipelineId) {
        if let Some(entry) = lock(&self.state).lists.get_mut(&list) {
            entry.graphics = Some(pipeline);
            if let Some(pass) = entry.pass.as_mut()
                && pass.draws == 0
            {
                pass.graphics = Some(pipeline);
            }
        }
    }

    /// Count a draw in the open pass, labelling the pass with its first pipeline.
    pub fn draw(&self, list: CommandListId) {
        if let Some(entry) = lock(&self.state).lists.get_mut(&list) {
            let graphics = entry.graphics;
            entry.counts.draws += 1;
            if let Some(pass) = entry.pass.as_mut() {
                if pass.draws == 0 {
                    pass.graphics = graphics;
                }
                if pass.draws == 0 || entry.drawn != graphics {
                    pass.pipelines += 1;
                    entry.drawn = graphics;
                }
                pass.draws += 1;
            }
        }
    }

    fn ensure_pool(&self, host: &dyn HostGpu, state: &mut State) -> bool {
        if state.pool.is_some() {
            return true;
        }
        if state.unavailable {
            return false;
        }
        state.pool = create_pool(host);
        state.unavailable = state.pool.is_none();
        !state.unavailable
    }

    /// Write the start timestamp of a span on `list`, outside any render pass.
    fn open_span(&self, host: &dyn HostGpu, list: CommandListId) -> Option<u32> {
        let _timing = scope(Category::DiagGpuTiming);
        let mode = super::gpu_breakdown();
        let frame = super::current_frame();
        let mut state = lock(&self.state);
        if state.lists.get(&list)?.kind == CommandListKind::Copy {
            return None;
        }
        if mode == super::Breakdown::Alternate && frame & 1 == 1 {
            state.lists.get_mut(&list)?.counts.off += 1;
            return None;
        }
        if mode != super::Breakdown::Off {
            if state.budget_frame != frame {
                state.budget_frame = frame;
                state.budget_used = 0;
            }
            if state.budget_used >= MAX_FRAME_SPANS {
                state.lists.get_mut(&list)?.counts.capped += 1;
                return None;
            }
            state.budget_used += 1;
        }
        if !self.ensure_pool(host, &mut state) {
            return None;
        }
        let Some(slot) = Self::take_slot(host, &mut state, BRACKET_SLOTS) else {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        let pool = state.pool.as_mut()?;
        let range = QueryRange::new(pool.heap, slot * 2, 2);
        if host.reset_queries(list, range).is_err()
            || host.write_timestamp(list, pool.heap, slot * 2).is_err()
        {
            pool.free.push(slot);
            DROPPED.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        Some(slot)
    }

    /// Write a span's end timestamp.
    fn close_span(&self, host: &dyn HostGpu, list: CommandListId, slot: u32) -> bool {
        let _timing = scope(Category::DiagGpuTiming);
        let state = lock(&self.state);
        let Some(pool) = state.pool.as_ref() else {
            return false;
        };
        host.write_timestamp(list, pool.heap, slot * 2 + 1).is_ok()
    }

    /// Run `record`, the end of `list`, after copying the list's span results out. One copy per
    /// run of neighbouring slots, and only for slots whose two timestamps this list writes.
    pub fn end_list(
        &self,
        host: &dyn HostGpu,
        list: CommandListId,
        record: impl FnOnce() -> GpuResult<()>,
    ) -> GpuResult<()> {
        {
            let _timing = scope(Category::DiagGpuTiming);
            let mut state = lock(&self.state);
            let State { pool, lists, .. } = &mut *state;
            if let (Some(pool), Some(entry)) = (pool.as_ref(), lists.get_mut(&list)) {
                // No copy can be recorded inside a pass, which an ended list should not be in.
                let mut slots: Vec<u32> = entry
                    .spans
                    .iter()
                    .filter(|s| !entry.in_pass && s.closed && !s.resolved)
                    .map(|s| s.slot)
                    .collect();
                slots.sort_unstable();
                let mut failed = Vec::new();
                for run in slots.chunk_by(|a, b| a + 1 == *b) {
                    let range = QueryRange::new(pool.heap, run[0] * 2, run.len() as u32 * 2);
                    let to = pool.address + u64::from(run[0]) * SLOT_BYTES;
                    if host.resolve_queries(list, range, to).is_err() {
                        failed.extend_from_slice(run);
                    }
                }
                for span in entry.spans.iter_mut().filter(|s| s.closed) {
                    span.resolved = !entry.in_pass && !failed.contains(&span.slot);
                }
                let lost = entry
                    .spans
                    .iter()
                    .filter(|s| s.closed && !s.resolved)
                    .count() as u64;
                entry.counts.lost += lost;
                DROPPED.fetch_add(lost, Ordering::Relaxed);
            }
        }
        record()
    }

    /// Run `record`, a dispatch on `list`, inside a span.
    pub fn dispatch(
        &self,
        host: &dyn HostGpu,
        list: CommandListId,
        indirect: bool,
        record: impl FnOnce() -> GpuResult<()>,
    ) -> GpuResult<()> {
        let slot = self.open_span(host, list);
        let result = record();
        if let Some(slot) = slot {
            let closed = self.close_span(host, list, slot);
            if !closed {
                DROPPED.fetch_add(1, Ordering::Relaxed);
            }
            if let Some(entry) = lock(&self.state).lists.get_mut(&list) {
                // A slot whose end was not written stays claimed until the list is released.
                let kind = if indirect {
                    SpanKind::DispatchIndirect
                } else {
                    SpanKind::Dispatch
                };
                entry.spans.push(Span {
                    compute: entry.compute,
                    closed,
                    ..Span::new(slot, kind)
                });
            }
        }
        if let Some(entry) = lock(&self.state).lists.get_mut(&list) {
            entry.counts.dispatches += 1;
        }
        result
    }

    /// Run `record`, a copy, clear or barrier on `list`: counted, and timed outside a pass.
    pub fn command(
        &self,
        host: &dyn HostGpu,
        list: CommandListId,
        kind: SpanKind,
        tag: &'static str,
        count: impl FnOnce(&mut GpuCounts),
        record: impl FnOnce() -> GpuResult<()>,
    ) -> GpuResult<()> {
        let in_pass = lock(&self.state).lists.get_mut(&list).is_some_and(|e| {
            count(&mut e.counts);
            e.in_pass
        });
        let slot = if in_pass {
            None
        } else {
            self.open_span(host, list)
        };
        let result = record();
        if let Some(slot) = slot {
            let closed = self.close_span(host, list, slot);
            if !closed {
                DROPPED.fetch_add(1, Ordering::Relaxed);
            }
            if let Some(entry) = lock(&self.state).lists.get_mut(&list) {
                entry.spans.push(Span {
                    tag,
                    closed,
                    ..Span::new(slot, kind)
                });
            }
        }
        result
    }

    /// Run `record`, a render pass begin on `list`, after writing the pass's start timestamp.
    pub fn begin_pass(
        &self,
        host: &dyn HostGpu,
        list: CommandListId,
        record: impl FnOnce() -> GpuResult<()>,
    ) -> GpuResult<()> {
        let slot = self.open_span(host, list);
        let result = record();
        if let Some(entry) = lock(&self.state).lists.get_mut(&list) {
            entry.counts.passes += 1;
            entry.in_pass = result.is_ok();
        }
        if let Some(slot) = slot
            && let Some(entry) = lock(&self.state).lists.get_mut(&list)
        {
            let span = Span {
                graphics: entry.graphics,
                ..Span::new(slot, SpanKind::Pass)
            };
            if result.is_ok() {
                entry.pass = Some(span);
            } else {
                entry.spans.push(span);
            }
        }
        result
    }

    /// Run `record`, a render pass end on `list`, then write the pass's end timestamp.
    pub fn end_pass(
        &self,
        host: &dyn HostGpu,
        list: CommandListId,
        record: impl FnOnce() -> GpuResult<()>,
    ) -> GpuResult<()> {
        let result = record();
        let span = lock(&self.state).lists.get_mut(&list).and_then(|e| {
            e.in_pass = false;
            e.pass.take()
        });
        if let Some(mut span) = span {
            span.closed = result.is_ok() && self.close_span(host, list, span.slot);
            if !span.closed {
                DROPPED.fetch_add(1, Ordering::Relaxed);
            }
            if let Some(entry) = lock(&self.state).lists.get_mut(&list) {
                entry.spans.push(span);
            }
        }
        result
    }

    /// A closed marker list holding what `record` wrote, reusing one the GPU is done with.
    fn marker(
        &self,
        host: &dyn HostGpu,
        record: impl FnOnce(CommandListId) -> GpuResult<()>,
    ) -> Option<CommandListId> {
        let reused = {
            let mut state = lock(&self.state);
            if state.idle_markers.is_empty() && state.marker_lists >= MAX_MARKER_LISTS {
                Self::harvest_locked(host, &mut state);
            }
            let reused = state.idle_markers.pop();
            if reused.is_none() {
                if state.marker_lists >= MAX_MARKER_LISTS {
                    return None;
                }
                state.marker_lists += 1;
            }
            reused
        };
        let list = match reused {
            Some(list) => host.reset_command_list(list).map(|()| list),
            None => host.create_command_list(CommandListKind::Graphics),
        };
        let recorded = list.as_ref().is_ok_and(|&list| {
            host.begin_command_list(list)
                .and_then(|()| record(list))
                .and_then(|()| host.end_command_list(list))
                .is_ok()
        });
        if recorded {
            return list.ok();
        }
        if let Some(list) = list.ok().or(reused) {
            host.destroy_command_list(list);
        }
        lock(&self.state).marker_lists -= 1;
        None
    }

    /// Record the start and end markers of `slot`.
    fn bracket(
        &self,
        host: &dyn HostGpu,
        heap: QueryHeapId,
        address: GpuAddress,
        slot: u32,
    ) -> Option<Bracket> {
        let open = self.marker(host, |list| {
            host.reset_queries(list, QueryRange::new(heap, slot * 2, 2))?;
            host.write_timestamp(list, heap, slot * 2)
        })?;
        let close = self.marker(host, |list| {
            host.write_timestamp(list, heap, slot * 2 + 1)?;
            host.resolve_queries(
                list,
                QueryRange::new(heap, slot * 2, 2),
                address + u64::from(slot) * SLOT_BYTES,
            )
        });
        let Some(close) = close else {
            // Recorded but never submitted, so it can be recorded again at once.
            lock(&self.state).idle_markers.push(open);
            return None;
        };
        Some(Bracket {
            slot,
            markers: [open, close],
        })
    }

    /// Run `submit` with `desc` between two timestamp lists of the same submission.
    pub fn submit(
        &self,
        host: &dyn HostGpu,
        desc: &SubmitDesc<'_>,
        queue: &'static str,
        submit: impl FnOnce(&SubmitDesc<'_>) -> GpuResult<()>,
    ) -> GpuResult<()> {
        if desc.command_lists.is_empty() {
            return submit(desc);
        }
        let timing = scope(Category::DiagGpuTiming);
        let target = {
            let mut state = lock(&self.state);
            if self.ensure_pool(host, &mut state) {
                let slot = Self::take_slot(host, &mut state, 0);
                state.pool.as_ref().map(|p| (p.heap, p.address, slot))
            } else {
                None
            }
        };
        let Some((heap, address, slot)) = target else {
            drop(timing);
            return submit(desc);
        };
        let bracket = slot.and_then(|slot| self.bracket(host, heap, address, slot));
        if bracket.is_none() {
            DROPPED.fetch_add(1, Ordering::Relaxed);
        }
        let mut spans = Vec::new();
        let mut counts = GpuCounts::default();
        {
            let mut state = lock(&self.state);
            if bracket.is_none()
                && let (Some(slot), Some(pool)) = (slot, state.pool.as_mut())
            {
                pool.free.push(slot);
            }
            for id in desc.command_lists {
                if let Some(entry) = state.lists.get_mut(id) {
                    spans.append(&mut entry.spans);
                    counts.add(&std::mem::take(&mut entry.counts));
                }
            }
        }
        let mut lists = Vec::with_capacity(desc.command_lists.len() + 2);
        lists.extend(bracket.map(|b| b.markers[0]));
        lists.extend_from_slice(desc.command_lists);
        lists.extend(bracket.map(|b| b.markers[1]));
        let bracketed = SubmitDesc {
            command_lists: &lists,
            ..*desc
        };
        // The guest submission runs outside the timing scope, so it stays `vk_submit`.
        drop(timing);
        let result = submit(&bracketed);
        let _timing = scope(Category::DiagGpuTiming);
        let backlog = {
            let mut state = lock(&self.state);
            if result.is_err() {
                // Nothing ran, so the markers and slots are free again.
                if let Some(bracket) = bracket {
                    state.idle_markers.extend(bracket.markers);
                }
                if let Some(pool) = state.pool.as_mut() {
                    pool.free.extend(bracket.map(|b| b.slot));
                    pool.free.extend(spans.iter().map(|s| s.slot));
                }
                return result;
            }
            let frame = super::current_frame();
            lock(frames()).entry(frame).or_default().pending += 1;
            state.unsignalled.push(Pending {
                value: 0,
                frame,
                queue,
                bracket,
                spans,
                counts,
            });
            let held: usize = state.unsignalled.iter().map(|p| p.spans.len()).sum();
            state.unsignalled.len() >= SIGNAL_BACKLOG || held >= SPAN_SLOTS as usize / 4
        };
        if backlog {
            self.signal(host);
            Self::harvest_locked(host, &mut lock(&self.state));
        }
        result
    }

    /// Give every submission made so far a fence value with one signal-only submission.
    fn signal(&self, host: &dyn HostGpu) {
        let _turn = lock(&self.signalling);
        let (fence, value, mut batch) = {
            let mut state = lock(&self.state);
            if state.unsignalled.is_empty() {
                return;
            }
            let Some((fence, value)) = state.pool.as_ref().map(|p| (p.fence, p.last_value + 1))
            else {
                return;
            };
            (fence, value, std::mem::take(&mut state.unsignalled))
        };
        let signalled = host
            .submit(&SubmitDesc::new(&[]).signalling(fence, value))
            .is_ok();
        let mut state = lock(&self.state);
        if signalled {
            if let Some(pool) = state.pool.as_mut() {
                pool.last_value = value;
            }
            state
                .pending
                .extend(batch.into_iter().map(|p| Pending { value, ..p }));
        } else {
            // The next signal covers them too.
            batch.append(&mut state.unsignalled);
            state.unsignalled = batch;
        }
    }

    /// Signal what is still unsignalled and read the timestamps of every completed submission.
    /// Called once per frame; never waits.
    pub fn harvest(&self) {
        let Some(host) = self.host.upgrade() else {
            return;
        };
        let _timing = scope(Category::DiagGpuTiming);
        self.signal(&*host);
        Self::harvest_locked(&*host, &mut lock(&self.state));
    }

    /// A free slot beyond `reserve`, reading back finished ones first when there is none.
    fn take_slot(host: &dyn HostGpu, state: &mut State, reserve: usize) -> Option<u32> {
        if state.pool.as_ref()?.free.len() <= reserve {
            Self::harvest_locked(host, state);
        }
        let pool = state.pool.as_mut()?;
        if pool.free.len() <= reserve {
            return None;
        }
        pool.free.pop()
    }

    fn harvest_locked(host: &dyn HostGpu, state: &mut State) {
        let State {
            pool,
            pending,
            idle_markers,
            ..
        } = state;
        let Some(pool) = pool.as_mut() else {
            return;
        };
        if pending.is_empty() {
            return;
        }
        let Ok(completed) = host.fence_value(pool.fence) else {
            return;
        };
        if pending.front().is_none_or(|p| p.value > completed) {
            return;
        }
        let size = u64::from(SPAN_SLOTS) * SLOT_BYTES;
        let Ok(mut mapped) = host.map_buffer(pool.buffer, pool.base_offset, size) else {
            return;
        };
        let ms_per_tick = pool.ms_per_tick;
        let mut read = |slot: u32| -> Option<(u64, u64)> {
            let mut raw = [0u8; SLOT_BYTES as usize];
            mapped.read(u64::from(slot) * SLOT_BYTES, &mut raw).ok()?;
            let start = u64::from_le_bytes(raw[0..8].try_into().ok()?);
            let end = u64::from_le_bytes(raw[8..16].try_into().ok()?);
            end.checked_sub(start)?;
            Some((start, end))
        };
        let millis = |(start, end): (u64, u64)| (end - start) as f64 * ms_per_tick;
        let names = lock(labels());
        let mut frames = lock(frames());
        let mut ends = lock(frame_ends());
        while pending.front().is_some_and(|p| p.value <= completed) {
            let Some(done) = pending.pop_front() else {
                break;
            };
            let accum = frames.entry(done.frame).or_default();
            accum.pending = accum.pending.saturating_sub(1);
            accum.result.submits += 1;
            accum.result.counts.add(&done.counts);
            accum.ms_per_tick = ms_per_tick;
            if done.bracket.is_none() {
                accum.result.unbracketed += 1;
            }
            if let Some(Bracket { slot, markers }) = done.bracket {
                idle_markers.extend(markers);
                if let Some(ticks) = read(slot) {
                    accum.brackets.push(ticks);
                    let last = ends.entry(done.frame).or_default();
                    *last = (*last).max(ticks.1);
                    let ms = millis(ticks);
                    match done.queue {
                        "direct" => accum.result.direct_ms += ms,
                        "compute" => accum.result.compute_ms += ms,
                        "copy" => accum.result.copy_ms += ms,
                        _ => accum.result.other_ms += ms,
                    }
                }
                pool.free.push(slot);
            }
            for span in done.spans {
                if span.resolved
                    && let Some(ticks) = read(span.slot)
                {
                    let (label, words) = match span.kind {
                        SpanKind::Pass => Labels::name(
                            span.graphics.and_then(|p| names.graphics.get(&p)),
                            span.graphics.and_then(|p| names.graphics_modules.get(&p)),
                        ),
                        SpanKind::Dispatch | SpanKind::DispatchIndirect => Labels::name(
                            span.compute.and_then(|p| names.compute.get(&p)),
                            span.compute.and_then(|p| names.compute_modules.get(&p)),
                        ),
                        _ => (Arc::from(span.tag), 0),
                    };
                    let sum = accum.entries.entry((span.kind, label)).or_default();
                    sum.count += 1;
                    sum.draws += span.draws;
                    sum.pipelines += span.pipelines;
                    sum.words = words;
                    sum.ms += millis(ticks);
                    accum.result.spans += 1;
                }
                pool.free.push(span.slot);
            }
        }
        host.unmap_buffer(mapped);
    }

    /// Free the host objects. Call while the device is idle and still alive.
    pub fn destroy(&self, host: &dyn HostGpu) {
        // Wait out a signal that holds a batch of markers.
        let _turn = lock(&self.signalling);
        let mut state = lock(&self.state);
        let mut markers = std::mem::take(&mut state.idle_markers);
        let unsignalled = std::mem::take(&mut state.unsignalled);
        let pending = std::mem::take(&mut state.pending);
        for bracket in unsignalled.iter().chain(&pending).filter_map(|p| p.bracket) {
            markers.extend(bracket.markers);
        }
        for list in markers {
            host.destroy_command_list(list);
        }
        state.marker_lists = 0;
        if let Some(pool) = state.pool.take() {
            host.destroy_query_heap(pool.heap);
            host.destroy_buffer(pool.buffer);
            host.destroy_fence(pool.fence);
        }
        state.unavailable = true;
        state.lists.clear();
    }

    /// Marker lists that exist, and whether the state lock recording takes is free right now.
    #[cfg(test)]
    pub(super) fn marker_state(&self) -> (usize, bool) {
        let free = self.state.try_lock().is_ok();
        let lists = if free {
            lock(&self.state).marker_lists
        } else {
            0
        };
        (lists, free)
    }
}

fn create_pool(host: &dyn HostGpu) -> Option<Pool> {
    let features = *host.features();
    if !features.timestamps || features.timestamp_frequency == 0 {
        return None;
    }
    let heap = host
        .create_query_heap(&QueryHeapDesc::new(QueryKind::Timestamp, SPAN_SLOTS * 2))
        .ok()?;
    let size = u64::from(SPAN_SLOTS) * SLOT_BYTES + QueryRange::RESULT_BYTES;
    let desc = BufferDesc::new(
        size,
        BufferUsage {
            copy_dest: true,
            ..BufferUsage::NONE
        },
    )
    .in_memory(MemoryClass::Readback);
    let Ok(buffer) = host.create_buffer(&desc) else {
        host.destroy_query_heap(heap);
        return None;
    };
    let aligned = host.buffer_address(buffer).ok().and_then(|raw| {
        let pad =
            (QueryRange::RESULT_BYTES - raw % QueryRange::RESULT_BYTES) % QueryRange::RESULT_BYTES;
        Some((pad, raw.checked_add(pad)?))
    });
    let (Some((base_offset, address)), Ok(fence)) = (aligned, host.create_fence(0)) else {
        host.destroy_buffer(buffer);
        host.destroy_query_heap(heap);
        return None;
    };
    Some(Pool {
        heap,
        buffer,
        base_offset,
        address,
        ms_per_tick: 1000.0 / features.timestamp_frequency as f64,
        fence,
        last_value: 0,
        free: (0..SPAN_SLOTS).rev().collect(),
    })
}
