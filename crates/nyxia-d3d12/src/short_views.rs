//! Root views that reach less than the guest means them to. A shader may walk on from a root
//! view's address with a limit of its own, so the host buffer is all that ends such a read. This
//! counts, per run and per frame, what each bound address has behind it, and for raw memory what
//! holding every guest allocation whole would cost.
//!
//! There are thousands of binds a frame on several recording threads, so a bind that reaches its
//! end only adds to relaxed atomics. The lock is taken once a frame, and once for each thread's
//! first use of a raw window after an import.

use crate::cmdlist::{CommandListState, committed_slice, past_window};
use crate::exports::VirtualAllocationQueryCallback;
use crate::resource::ActiveHostImportRegistry;
use gantry_host_api::BufferId;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

/// Upper ends of the histogram of missing bytes; the last bucket holds everything longer.
const BUCKETS: [u64; 6] = [64 << 10, 1 << 20, 4 << 20, 16 << 20, 64 << 20, 256 << 20];
const LARGEST_KEPT: usize = 10;
/// Frame lines printed at most.
const MAX_FRAME_LINES: u32 = 400;
/// A run report every so many frames.
const REPORT_FRAMES: u64 = 200;
/// The frame counter only moves while frame times are on, so the run is reported by the clock too.
const REPORT_EVERY: Duration = Duration::from_secs(60);
/// Binds of one kind between two looks at the clock.
const TICK_BINDS: u64 = 4096;
/// Host ranges remembered for a lost device, and the slots one of them may be kept in.
const SLOTS: usize = 4096;
const PROBES: usize = 8;

#[derive(Clone, Copy)]
enum Kind {
    PlacedWhole,
    PlacedShort,
    RawWhole,
    RawShort,
    Unresolved,
}

#[derive(Clone, Copy, Debug, Default)]
struct Tally {
    placed_whole: u64,
    placed_short: u64,
    raw_whole: u64,
    raw_short: u64,
    unresolved: u64,
    largest_missing: u64,
}

impl Tally {
    fn bound(&self) -> u64 {
        self.placed_whole + self.placed_short + self.raw_whole + self.raw_short
    }

    fn short(&self) -> u64 {
        self.placed_short + self.raw_short + self.unresolved
    }

    /// The counts since `before`.
    fn since(&self, before: &Self, largest_missing: u64) -> Self {
        Self {
            placed_whole: self.placed_whole - before.placed_whole,
            placed_short: self.placed_short - before.placed_short,
            raw_whole: self.raw_whole - before.raw_whole,
            raw_short: self.raw_short - before.raw_short,
            unresolved: self.unresolved - before.unresolved,
            largest_missing,
        }
    }

    fn text(&self) -> String {
        format!(
            "bound={} placed_whole={} placed_short={} raw_whole={} raw_short={} unresolved={} \
             largest_missing={}",
            self.bound(),
            self.placed_whole,
            self.placed_short,
            self.raw_whole,
            self.raw_short,
            self.unresolved,
            self.largest_missing
        )
    }
}

/// The counts every bind adds to: graphics, then compute.
struct Counters {
    kinds: [[AtomicU64; 5]; 2],
    largest: [AtomicU64; 2],
    frame_largest: [AtomicU64; 2],
}

impl Counters {
    const fn new() -> Self {
        Self {
            kinds: [const { [const { AtomicU64::new(0) }; 5] }; 2],
            largest: [const { AtomicU64::new(0) }; 2],
            frame_largest: [const { AtomicU64::new(0) }; 2],
        }
    }

    /// Count one view, and return how many of its kind there were before.
    fn add(&self, compute: bool, kind: Kind) -> u64 {
        self.kinds[usize::from(compute)][kind as usize].fetch_add(1, Relaxed)
    }

    /// Count one view that has `missing` bytes less behind it than it should.
    fn add_short(&self, compute: bool, kind: Kind, missing: u64) -> u64 {
        let phase = usize::from(compute);
        for largest in [&self.largest[phase], &self.frame_largest[phase]] {
            if missing > largest.load(Relaxed) {
                largest.fetch_max(missing, Relaxed);
            }
        }
        self.add(compute, kind)
    }

    fn run(&self) -> [Tally; 2] {
        [0, 1].map(|phase| {
            let of = |kind: Kind| self.kinds[phase][kind as usize].load(Relaxed);
            Tally {
                placed_whole: of(Kind::PlacedWhole),
                placed_short: of(Kind::PlacedShort),
                raw_whole: of(Kind::RawWhole),
                raw_short: of(Kind::RawShort),
                unresolved: of(Kind::Unresolved),
                largest_missing: self.largest[phase].load(Relaxed),
            }
        })
    }
}

struct Slot {
    end: AtomicU64,
    start: AtomicU64,
    /// The frame it was last bound in, shifted up by one; the low bit says a placed buffer lay
    /// there.
    seen: AtomicU64,
}

/// The host ranges root views were bound into, without a lock. A race between two new ranges for
/// one slot can leave that entry mixed, which only this report would show.
struct Windows {
    slots: [Slot; SLOTS],
}

impl Windows {
    const fn new() -> Self {
        Self {
            slots: [const {
                Slot {
                    end: AtomicU64::new(0),
                    start: AtomicU64::new(u64::MAX),
                    seen: AtomicU64::new(0),
                }
            }; SLOTS],
        }
    }

    fn record(&self, start: u64, end: u64, frame: u64, placed: bool) {
        let first = ((end >> 12).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 52) as usize;
        let seen = (frame << 1) | u64::from(placed);
        let mut oldest = (u64::MAX, first % SLOTS);
        for probe in 0..PROBES {
            let at = (first + probe) % SLOTS;
            let slot = &self.slots[at];
            let held = slot.end.load(Relaxed);
            let ours = held == end
                || (held == 0
                    && slot
                        .end
                        .compare_exchange(0, end, Relaxed, Relaxed)
                        .map_or_else(|other| other == end, |_| true));
            if ours {
                if start < slot.start.load(Relaxed) {
                    slot.start.fetch_min(start, Relaxed);
                }
                let before = slot.seen.load(Relaxed);
                if before != seen | (before & 1) {
                    slot.seen.store(seen | (before & 1), Relaxed);
                }
                return;
            }
            let last = slot.seen.load(Relaxed) >> 1;
            if last < oldest.0 {
                oldest = (last, at);
            }
        }
        // Full: give up the range that was bound longest ago.
        let slot = &self.slots[oldest.1];
        slot.end.store(end, Relaxed);
        slot.start.store(start, Relaxed);
        slot.seen.store(seen, Relaxed);
    }

    /// Every range as end, start, last frame and whether a placed buffer lay there.
    fn entries(&self) -> Vec<(u64, u64, u64, bool)> {
        let mut entries: Vec<_> = self
            .slots
            .iter()
            .filter_map(|slot| {
                let end = slot.end.load(Relaxed);
                let seen = slot.seen.load(Relaxed);
                (end != 0).then(|| (end, slot.start.load(Relaxed), seen >> 1, seen & 1 != 0))
            })
            .collect();
        entries.sort_unstable();
        entries
    }
}

/// One raw address whose window ends before the connected guest memory does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Gap {
    missing: u64,
    in_window: u64,
    allocation_bytes: u64,
    compute: bool,
}

/// The count of one allocation's committed bytes, made a slice at a time.
struct Walk {
    /// The guest memory query of the importer that noted the window.
    query: VirtualAllocationQueryCallback,
    size: usize,
    /// Where the next slice starts; `None` once the count is complete.
    next: Option<u64>,
    busy: bool,
    committed: u64,
}

/// The guest memory behind one window: connected bytes past its end, and the allocation.
struct Behind {
    past: u64,
    base: usize,
    size: usize,
    query: VirtualAllocationQueryCallback,
}

#[derive(Default)]
struct Views {
    /// When the run was last reported.
    reported: Option<Instant>,
    /// The frame being counted, and the run's counts where it started.
    frame: u64,
    before: [Tally; 2],
    frame_lines: u32,
    /// Raw windows that are short, each counted once, by the bytes missing behind the first
    /// address bound in it.
    histogram: [[u64; BUCKETS.len() + 1]; 2],
    gaps: Vec<Gap>,
    listed: HashSet<(BufferId, bool)>,
    /// Windows the guest memory behind which has not been asked yet: buffer to window end.
    pending: HashMap<BufferId, (u64, VirtualAllocationQueryCallback)>,
    /// By a window's buffer: what lies behind it.
    past_end: HashMap<BufferId, Behind>,
    /// Windows whose connected bytes are only known to be at least what is counted.
    walks_cut: u64,
    /// Allocations behind a short raw view, by base.
    allocations: BTreeMap<usize, Walk>,
    imports: Option<ActiveHostImportRegistry>,
}

impl Views {
    /// Close the frame before `frame`, and return the lines that are due.
    fn turn(&mut self, counters: &Counters, frame: u64) -> Vec<String> {
        let mut lines = Vec::new();
        if self.reported.get_or_insert_with(Instant::now).elapsed() >= REPORT_EVERY {
            self.reported = Some(Instant::now());
            lines.extend(self.report(counters));
        }
        if frame == self.frame {
            return lines;
        }
        let run = counters.run();
        let [graphics, compute] = [0, 1].map(|phase| {
            let largest = counters.frame_largest[phase].swap(0, Relaxed);
            run[phase].since(&self.before[phase], largest)
        });
        if graphics.short() + compute.short() > 0 && self.frame_lines < MAX_FRAME_LINES {
            self.frame_lines += 1;
            lines.push(format!(
                "root_views frame={} graphics: {} compute: {}",
                self.frame,
                graphics.text(),
                compute.text()
            ));
        }
        if frame / REPORT_FRAMES != self.frame / REPORT_FRAMES {
            lines.extend(self.report(counters));
            self.reported = Some(Instant::now());
        }
        self.frame = frame;
        self.before = run;
        lines
    }

    /// A raw view into `buffer` with `reached` bytes behind it: the connected bytes past the
    /// window, and whether that is known yet. A short window is listed once.
    fn raw_use(&mut self, compute: bool, buffer: BufferId, reached: u64) -> (u64, bool) {
        if self.pending.contains_key(&buffer) {
            return (0, false);
        }
        // A buffer of its own, not a window, holds all the guest means by the address.
        let Some(behind) = self.past_end.get(&buffer) else {
            return (0, true);
        };
        let (past, base, size) = (behind.past, behind.base, behind.size);
        if past > 0 && self.listed.insert((buffer, compute)) {
            self.allocations.entry(base).or_insert_with(|| Walk {
                query: behind.query.clone(),
                size,
                next: Some(base as u64),
                busy: false,
                committed: 0,
            });
            self.list(compute, reached, past, size as u64);
        }
        (past, true)
    }

    fn list(&mut self, compute: bool, in_window: u64, missing: u64, allocation_bytes: u64) {
        let bucket = BUCKETS.iter().take_while(|&&end| missing > end).count();
        self.histogram[usize::from(compute)][bucket] += 1;
        let gap = Gap {
            missing,
            in_window,
            allocation_bytes,
            compute,
        };
        if !self.gaps.contains(&gap) {
            let at = self.gaps.partition_point(|kept| kept.missing >= missing);
            self.gaps.insert(at, gap);
            self.gaps.truncate(LARGEST_KEPT);
        }
    }

    /// Committed bytes of every allocation behind a short raw view, what would have to be
    /// imported on top of what is to hold them whole, and how many counts are still running.
    fn whole_allocation_extra(&self) -> (u64, u64, usize) {
        self.allocations
            .iter()
            .fold((0, 0, 0), |(committed, extra, walking), (&base, walk)| {
                let covered = self.imports.as_ref().map_or(0, |imports| {
                    imports.covered_bytes(base as u64, base as u64 + walk.size as u64)
                });
                (
                    committed + walk.committed,
                    extra + walk.committed.saturating_sub(covered),
                    walking + usize::from(walk.next.is_some()),
                )
            })
    }

    /// Take the next slice of an unfinished count: the query, the base, the size and where it
    /// starts.
    fn take_slice(&mut self) -> Option<(VirtualAllocationQueryCallback, usize, usize, u64)> {
        let (&base, walk) = self
            .allocations
            .iter_mut()
            .find(|(_, walk)| walk.next.is_some() && !walk.busy)?;
        walk.busy = true;
        Some((walk.query.clone(), base, walk.size, walk.next?))
    }

    fn add_slice(&mut self, base: usize, found: u64, next: Option<u64>) {
        if let Some(walk) = self.allocations.get_mut(&base) {
            walk.committed += found;
            walk.next = next;
            walk.busy = false;
        }
    }

    /// The window of `buffer` is gone.
    fn forget_window(&mut self, buffer: BufferId) {
        self.pending.remove(&buffer);
        self.past_end.remove(&buffer);
        self.listed.remove(&(buffer, false));
        self.listed.remove(&(buffer, true));
    }

    /// A window that ends at `end` was imported into `buffer`.
    fn add_window(&mut self, buffer: BufferId, end: u64, query: VirtualAllocationQueryCallback) {
        self.past_end.remove(&buffer);
        self.listed.remove(&(buffer, false));
        self.listed.remove(&(buffer, true));
        self.pending.insert(buffer, (end, query));
    }

    /// Keep what was found behind the window of `buffer` that ends at `end`.
    fn add_past(&mut self, buffer: BufferId, end: u64, found: Option<(u64, bool, usize, usize)>) {
        // The buffer handle may name another window by now.
        if self
            .pending
            .get(&buffer)
            .is_none_or(|window| window.0 != end)
        {
            return;
        }
        let Some((_, query)) = self.pending.remove(&buffer) else {
            return;
        };
        if let Some((past, cut, base, size)) = found {
            self.walks_cut += u64::from(cut);
            let behind = Behind {
                past,
                base,
                size,
                query,
            };
            self.past_end.insert(buffer, behind);
        }
    }

    fn report(&self, counters: &Counters) -> Vec<String> {
        let [graphics, compute] = counters.run();
        let mut lines = vec![format!(
            "root_views run graphics: {} compute: {}",
            graphics.text(),
            compute.text()
        )];
        if graphics.raw_short + compute.raw_short == 0 {
            return lines;
        }
        let (committed, extra, walking) = self.whole_allocation_extra();
        lines.push(format!(
            "root_views raw_short windows (missing up to 64K,1M,4M,16M,64M,256M,more) graphics={:?} \
             compute={:?} allocations={} committed={committed} whole_allocation_extra_import={extra} \
             walking={walking} walks_cut={}",
            self.histogram[0],
            self.histogram[1],
            self.allocations.len(),
            self.walks_cut
        ));
        let mut largest = String::from("root_views raw_short largest");
        for gap in &self.gaps {
            let _ = write!(
                largest,
                " [{} missing={} in_window={} connected={} allocation={}]",
                if gap.compute { "compute" } else { "graphics" },
                gap.missing,
                gap.in_window,
                gap.in_window + gap.missing,
                gap.allocation_bytes
            );
        }
        lines.push(largest);
        lines
    }
}

/// What this thread knows of raw windows since the last import: connected bytes past each.
#[derive(Default)]
struct Known {
    imports: u64,
    past: HashMap<(BufferId, bool), u64>,
}

static COUNTERS: Counters = Counters::new();
static WINDOWS: Windows = Windows::new();
static VIEWS: Mutex<Option<Views>> = Mutex::new(None);
/// Windows imported so far.
static IMPORTS: AtomicU64 = AtomicU64::new(0);
/// The last frame a bind closed the one before it.
static TURNED: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static KNOWN: RefCell<Known> = RefCell::default();
    /// Locks of [`VIEWS`] this thread took.
    #[cfg(test)]
    pub(crate) static LOCKS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The window of `buffer` was destroyed.
pub(crate) fn forget_window(buffer: BufferId) {
    with(|views| views.forget_window(buffer));
}

fn with<T>(f: impl FnOnce(&mut Views) -> T) -> T {
    #[cfg(test)]
    LOCKS.set(LOCKS.get() + 1);
    let mut views = VIEWS.lock().unwrap_or_else(|p| p.into_inner());
    f(views.get_or_insert_with(Views::default))
}

fn print(lines: &[String]) {
    for line in lines {
        eprintln!("[nyxia-d3d12] {line}");
    }
}

/// A window that ends at `end` was imported into `buffer`. Called under the importer's lock, so
/// it only takes a note.
pub(crate) fn note_window(buffer: BufferId, end: u64, query: VirtualAllocationQueryCallback) {
    with(|views| views.add_window(buffer, end, query));
    IMPORTS.fetch_add(1, Relaxed);
}

/// Ask the guest memory what the counts need, outside their lock and a slice at a time.
fn walk(state: &CommandListState, window_of: Option<BufferId>) {
    let (window, slice) = with(|views| {
        if views.imports.is_none()
            && let Some(importer) = &state.uma_importer
        {
            views.imports = Some(importer.live_imports());
        }
        let window = window_of.and_then(|buffer| {
            let (end, query) = views.pending.get(&buffer)?;
            Some((buffer, *end, query.clone()))
        });
        (window, views.take_slice())
    });
    if let Some((buffer, end, query)) = window {
        let found = past_window(&query, end);
        with(|views| views.add_past(buffer, end, found));
    }
    if let Some((query, base, size, from)) = slice {
        let (found, next) = committed_slice(&query, base, size, from);
        with(|views| views.add_slice(base, found, next));
    }
}

/// Close the frame before `frame` if it is over, and go on with the walks.
fn turn(state: &CommandListState, frame: u64) {
    walk(state, None);
    let lines = with(|views| views.turn(&COUNTERS, frame));
    print(&lines);
}

/// The connected bytes past the raw window of `buffer`, asked once per thread and import.
fn raw_past(state: &CommandListState, compute: bool, buffer: BufferId, reached: u64) -> u64 {
    let imports = IMPORTS.load(Relaxed);
    let known = KNOWN.with_borrow_mut(|known| {
        if known.imports != imports {
            known.past.clear();
            known.imports = imports;
        }
        known.past.get(&(buffer, compute)).copied()
    });
    if let Some(past) = known {
        return past;
    }
    walk(state, Some(buffer));
    let (past, settled) = with(|views| views.raw_use(compute, buffer, reached));
    if settled {
        KNOWN.with_borrow_mut(|known| known.past.insert((buffer, compute), past));
    }
    past
}

/// A root view was bound at device `bound_at` with `reached` bytes of `buffer` behind it.
/// `whole_placed` is the longest rest of a placed buffer over the address.
pub(crate) fn note(
    state: &CommandListState,
    compute: bool,
    buffer: BufferId,
    bound_at: u64,
    reached: u64,
    whole_placed: Option<u64>,
) {
    let frame = crate::frame_cost::current_frame();
    let turned = TURNED.load(Relaxed);
    if turned != frame
        && TURNED
            .compare_exchange(turned, frame, Relaxed, Relaxed)
            .is_ok()
    {
        turn(state, frame);
    }
    let end = bound_at.saturating_add(reached);
    WINDOWS.record(bound_at, end, frame, whole_placed.is_some());
    let before = match whole_placed {
        Some(whole) if whole <= reached => COUNTERS.add(compute, Kind::PlacedWhole),
        Some(whole) => COUNTERS.add_short(compute, Kind::PlacedShort, whole - reached),
        None => match raw_past(state, compute, buffer, reached) {
            0 => COUNTERS.add(compute, Kind::RawWhole),
            past => COUNTERS.add_short(compute, Kind::RawShort, past),
        },
    };
    // The frame stands still while frame times are off.
    if before % TICK_BINDS == TICK_BINDS - 1 {
        turn(state, frame);
    }
}

/// A root view's address named no buffer at all.
pub(crate) fn note_unresolved(compute: bool, reason: &'static str) {
    if COUNTERS.add(compute, Kind::Unresolved) == 0 {
        print(&[format!(
            "root_views first unresolved compute={compute} reason={reason}"
        )]);
    }
}

/// The counts and the host ranges root views were bound into, for a lost device: a fault address
/// past the end of one of these is a read that walked off a root view's window.
pub(crate) fn print_at_loss() {
    let mut lines = with(|views| views.report(&COUNTERS));
    for (end, start, frame, placed) in WINDOWS.entries() {
        lines.push(format!(
            "root_window start={start:#x} end={end:#x} last_frame={frame} placed={placed}"
        ));
    }
    print(&lines);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_views_are_counted_by_path_with_the_largest_gap() {
        let counters = Counters::new();
        let mut views = Views::default();
        counters.add(false, Kind::PlacedWhole);
        counters.add_short(false, Kind::PlacedShort, 12);
        counters.add(false, Kind::RawWhole);
        counters.add_short(false, Kind::RawShort, 3 << 20);
        counters.add_short(true, Kind::RawShort, 100 << 20);
        let [graphics, compute] = counters.run();
        assert_eq!(
            (
                graphics.bound(),
                graphics.placed_whole,
                graphics.placed_short
            ),
            (4, 1, 1)
        );
        assert_eq!((graphics.raw_whole, graphics.raw_short), (1, 1));
        assert_eq!(graphics.largest_missing, 3 << 20);
        assert_eq!(compute.raw_short, 1);
        let lines = views.turn(&counters, 1);
        assert!(
            lines[0].starts_with("root_views frame=0 graphics: bound=4"),
            "the frame with short views prints: {lines:?}"
        );
        assert!(
            views.turn(&counters, 2).is_empty(),
            "a frame without views does not"
        );
    }

    #[test]
    fn a_short_raw_window_is_listed_once() {
        let mut views = Views::default();
        let buffer = gantry_host_api::HostGpu::create_buffer(
            &gantry_host_api::mock::MockHost::new(),
            &gantry_host_api::resource::BufferDesc::new(
                256,
                gantry_host_api::resource::BufferUsage::CONSTANT,
            ),
        )
        .expect("a buffer handle");
        views.add_window(buffer, 1 << 30, std::sync::Arc::new(|_| None));
        assert_eq!(
            views.raw_use(false, buffer, 4096),
            (0, false),
            "not asked yet"
        );
        views.add_past(buffer, 1 << 30, Some((100 << 20, false, 1 << 29, 1 << 30)));
        assert_eq!(views.raw_use(false, buffer, 4096), (100 << 20, true));
        assert_eq!(views.raw_use(false, buffer, 4096), (100 << 20, true));
        assert_eq!(views.histogram[0], [0, 0, 0, 0, 0, 1, 0]);
        assert_eq!(views.gaps[0].missing, 100 << 20);
        assert_eq!(views.allocations.len(), 1);
    }

    #[test]
    fn a_host_range_keeps_its_lowest_start_and_latest_frame() {
        let windows = Windows::new();
        windows.record(0x2000, 0x10_0000, 1, true);
        windows.record(0x1000, 0x10_0000, 7, false);
        windows.record(0x3000, 0x20_0000, 2, false);
        assert_eq!(
            windows.entries(),
            vec![(0x10_0000, 0x1000, 7, true), (0x20_0000, 0x3000, 2, false)]
        );
    }
}
