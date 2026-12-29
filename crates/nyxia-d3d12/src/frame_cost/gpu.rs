//! GPU time per dispatch, per render pass and per submission (`NYXIA_GPU_FRAME_TIMES=1`).
//!
//! Sits at the host boundary ([`crate::SessionHostGpu`]), so recorded and replayed command lists
//! are timed alike. Two small marker lists go around the guest's own lists inside its
//! submission, which gives the GPU time per D3D12 queue type including copies and clears. The
//! marker lists are recorded again once the GPU is done with them. One submission that only
//! signals the timer's fence follows per frame, and results are read once it passes; nothing
//! here waits for the GPU, and no lock that recording takes is held across a submission.
//!
//! The host runs every D3D12 queue on one Vulkan queue, and timestamps are not available on copy
//! lists, so copies appear only in the queue totals.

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
pub const SPAN_SLOTS: u32 = 16 * 1024;
/// Most expensive entries listed per frame.
const TOP_ENTRIES: usize = 8;
const SLOT_BYTES: u64 = 2 * QueryRange::RESULT_BYTES;
/// Marker lists one timer may create. A submission holds two until the GPU is done with it.
pub(super) const MAX_MARKER_LISTS: usize = 2048;
/// A frame longer than this many submissions, or than a quarter of the span slots, is signalled
/// before it ends so that its lists and slots come back.
const SIGNAL_BACKLOG: usize = 256;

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
}

impl SpanKind {
    const fn name(self) -> &'static str {
        match self {
            SpanKind::Dispatch => "dispatch",
            SpanKind::DispatchIndirect => "dispatch_indirect",
            SpanKind::Pass => "pass",
        }
    }
}

/// Aggregated spans of one kind and pipeline within a frame.
#[derive(Clone, Debug, PartialEq)]
pub struct GpuEntry {
    /// Span kind.
    pub kind: SpanKind,
    /// Shader digest prefix, or `-` when the pipeline was never labelled.
    pub pipeline: Arc<str>,
    /// Spans.
    pub count: u64,
    /// Draw calls inside those spans (passes only).
    pub draws: u64,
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
}

#[derive(Default)]
struct FrameAccum {
    result: FrameGpu,
    pending: u64,
    entries: HashMap<(SpanKind, Arc<str>), (u64, u64, f64)>,
}

fn frames() -> &'static Mutex<BTreeMap<u64, FrameAccum>> {
    static FRAMES: OnceLock<Mutex<BTreeMap<u64, FrameAccum>>> = OnceLock::new();
    FRAMES.get_or_init(|| Mutex::new(BTreeMap::new()))
}

#[derive(Default)]
struct Labels {
    compute: HashMap<ComputePipelineId, Arc<str>>,
    graphics: HashMap<GraphicsPipelineId, Arc<str>>,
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

pub(super) fn dropped_spans() -> u64 {
    DROPPED.load(Ordering::Relaxed)
}

pub(super) fn begin_session() {
    // Pipeline ids start over with a new host.
    *lock(labels()) = Labels::default();
    lock(frames()).clear();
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
    let Some(accum) = frames.remove(&frame) else {
        return Some(FrameGpu::default());
    };
    let mut result = accum.result;
    result.incomplete = accum.pending;
    let mut top: Vec<GpuEntry> = accum
        .entries
        .into_iter()
        .map(|((kind, pipeline), (count, draws, ms))| GpuEntry {
            kind,
            pipeline,
            count,
            draws,
            ms,
        })
        .collect();
    top.sort_by(|a, b| b.ms.total_cmp(&a.ms));
    top.truncate(TOP_ENTRIES);
    result.top = top;
    Some(result)
}

pub(super) fn forget_frames_before(frame: u64) {
    lock(frames()).retain(|&f, _| f >= frame);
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
    draws: u64,
    /// The end timestamp was written. Otherwise the slot holds an earlier span's values.
    closed: bool,
}

struct ListState {
    kind: CommandListKind,
    compute: Option<ComputePipelineId>,
    graphics: Option<GraphicsPipelineId>,
    pass: Option<Span>,
    spans: Vec<Span>,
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
            if let Some(pass) = entry.pass.as_mut() {
                if pass.draws == 0 {
                    pass.graphics = graphics;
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
        let mut state = lock(&self.state);
        if state.lists.get(&list)?.kind == CommandListKind::Copy
            || !self.ensure_pool(host, &mut state)
        {
            return None;
        }
        let Some(slot) = Self::take_slot(host, &mut state) else {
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

    /// Write a span's end timestamp and copy the pair to the readback buffer.
    fn close_span(&self, host: &dyn HostGpu, list: CommandListId, slot: u32) -> bool {
        let _timing = scope(Category::DiagGpuTiming);
        let state = lock(&self.state);
        let Some(pool) = state.pool.as_ref() else {
            return false;
        };
        let range = QueryRange::new(pool.heap, slot * 2, 2);
        host.write_timestamp(list, pool.heap, slot * 2 + 1).is_ok()
            && host
                .resolve_queries(list, range, pool.address + u64::from(slot) * SLOT_BYTES)
                .is_ok()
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
                let compute = entry.compute;
                entry.spans.push(Span {
                    slot,
                    kind: if indirect {
                        SpanKind::DispatchIndirect
                    } else {
                        SpanKind::Dispatch
                    },
                    compute,
                    graphics: None,
                    draws: 0,
                    closed,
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
        if let Some(slot) = slot
            && let Some(entry) = lock(&self.state).lists.get_mut(&list)
        {
            let span = Span {
                slot,
                kind: SpanKind::Pass,
                compute: None,
                graphics: entry.graphics,
                draws: 0,
                closed: false,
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
        let span = lock(&self.state)
            .lists
            .get_mut(&list)
            .and_then(|e| e.pass.take());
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
                let slot = Self::take_slot(host, &mut state);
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

    /// A free slot, reading back finished ones first when there is none.
    fn take_slot(host: &dyn HostGpu, state: &mut State) -> Option<u32> {
        if state.pool.as_ref()?.free.is_empty() {
            Self::harvest_locked(host, state);
        }
        state.pool.as_mut()?.free.pop()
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
        let mut read = |slot: u32| -> Option<f64> {
            let mut raw = [0u8; SLOT_BYTES as usize];
            mapped.read(u64::from(slot) * SLOT_BYTES, &mut raw).ok()?;
            let start = u64::from_le_bytes(raw[0..8].try_into().ok()?);
            let end = u64::from_le_bytes(raw[8..16].try_into().ok()?);
            Some(end.checked_sub(start)? as f64 * ms_per_tick)
        };
        let names = lock(labels());
        let unnamed: Arc<str> = "-".into();
        let mut frames = lock(frames());
        while pending.front().is_some_and(|p| p.value <= completed) {
            let Some(done) = pending.pop_front() else {
                break;
            };
            let accum = frames.entry(done.frame).or_default();
            accum.pending = accum.pending.saturating_sub(1);
            accum.result.submits += 1;
            if let Some(Bracket { slot, markers }) = done.bracket {
                idle_markers.extend(markers);
                if let Some(ms) = read(slot) {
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
                if span.closed
                    && let Some(ms) = read(span.slot)
                {
                    let label = match span.kind {
                        SpanKind::Pass => span.graphics.and_then(|p| names.graphics.get(&p)),
                        _ => span.compute.and_then(|p| names.compute.get(&p)),
                    }
                    .unwrap_or(&unnamed)
                    .clone();
                    let entry = accum.entries.entry((span.kind, label)).or_default();
                    entry.0 += 1;
                    entry.1 += span.draws;
                    entry.2 += ms;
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
