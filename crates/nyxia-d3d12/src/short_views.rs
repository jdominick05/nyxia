//! Root views that reach less than the guest means them to. A shader may walk on from a root
//! view's address with a limit of its own, so the host buffer is all that ends such a read. This
//! counts, per run and per frame, what each bound address has behind it, and for raw memory what
//! holding every guest allocation whole would cost.

use crate::cmdlist::{CommandListState, committed_bytes};
use crate::exports::VirtualAllocationQueryCallback;
use crate::resource::ActiveHostImportRegistry;
use gantry_host_api::BufferId;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Upper ends of the histogram of missing bytes; the last bucket holds everything longer.
const BUCKETS: [u64; 6] = [64 << 10, 1 << 20, 4 << 20, 16 << 20, 64 << 20, 256 << 20];
const LARGEST_KEPT: usize = 10;
/// Frame lines and run lines printed at most.
const MAX_FRAME_LINES: u32 = 400;
/// A run report every so many frames.
const REPORT_FRAMES: u64 = 200;
/// The frame counter only moves while frame times are on, so the run is reported by the clock too.
const REPORT_EVERY: Duration = Duration::from_secs(60);
/// Windows remembered for a lost device.
const MAX_WINDOWS: usize = 1024;
#[derive(Clone, Copy, Debug, Default)]
struct Tally {
    bound: u64,
    placed_whole: u64,
    placed_short: u64,
    raw_whole: u64,
    raw_short: u64,
    unresolved: u64,
    largest_missing: u64,
}

impl Tally {
    fn short(&self) -> u64 {
        self.placed_short + self.raw_short + self.unresolved
    }

    fn text(&self) -> String {
        format!(
            "bound={} placed_whole={} placed_short={} raw_whole={} raw_short={} unresolved={} \
             largest_missing={}",
            self.bound,
            self.placed_whole,
            self.placed_short,
            self.raw_whole,
            self.raw_short,
            self.unresolved,
            self.largest_missing
        )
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

#[derive(Default)]
struct Views {
    /// When the run was last reported.
    reported: Option<Instant>,
    /// Graphics, then compute.
    run: [Tally; 2],
    frame: u64,
    frame_tally: [Tally; 2],
    frame_lines: u32,
    histogram: [[u64; BUCKETS.len() + 1]; 2],
    gaps: Vec<Gap>,
    /// By a window's buffer: connected guest bytes past its end, and the guest allocation.
    past_end: HashMap<BufferId, (u64, usize, usize)>,
    /// Allocations behind a short raw view: base to reserved size.
    allocations: BTreeMap<usize, usize>,
    /// Host address range a root view was bound into: end to (start, last frame, placed).
    windows: BTreeMap<u64, (u64, u64, bool)>,
    query: Option<VirtualAllocationQueryCallback>,
    imports: Option<ActiveHostImportRegistry>,
}

impl Views {
    /// Close the frame before `frame`, and return the lines that are due.
    fn turn(&mut self, frame: u64) -> Vec<String> {
        let mut lines = Vec::new();
        if self.reported.get_or_insert_with(Instant::now).elapsed() >= REPORT_EVERY {
            self.reported = Some(Instant::now());
            lines.extend(self.report());
        }
        if frame == self.frame {
            return lines;
        }
        let [graphics, compute] = self.frame_tally;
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
            lines.extend(self.report());
            self.reported = Some(Instant::now());
        }
        self.frame = frame;
        self.frame_tally = Default::default();
        lines
    }

    fn count(&mut self, compute: bool, add: impl Fn(&mut Tally)) {
        add(&mut self.run[usize::from(compute)]);
        add(&mut self.frame_tally[usize::from(compute)]);
    }

    fn placed(&mut self, compute: bool, reached: u64, whole: u64) {
        let missing = whole.saturating_sub(reached);
        self.count(compute, |tally| {
            tally.bound += 1;
            if missing == 0 {
                tally.placed_whole += 1;
            } else {
                tally.placed_short += 1;
                tally.largest_missing = tally.largest_missing.max(missing);
            }
        });
    }

    fn raw(&mut self, compute: bool, in_window: u64, missing: u64, allocation_bytes: u64) {
        self.count(compute, |tally| {
            tally.bound += 1;
            if missing == 0 {
                tally.raw_whole += 1;
            } else {
                tally.raw_short += 1;
                tally.largest_missing = tally.largest_missing.max(missing);
            }
        });
        if missing == 0 {
            return;
        }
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

    /// Memory that would have to be imported on top of what is, to hold whole every allocation
    /// behind a short raw view.
    fn whole_allocation_extra(&self) -> (u64, u64) {
        let (Some(query), Some(imports)) = (&self.query, &self.imports) else {
            return (0, 0);
        };
        self.allocations
            .iter()
            .fold((0, 0), |(committed, extra), (&base, &size)| {
                let held = committed_bytes(query, base, size);
                let covered = imports.covered_bytes(base as u64, base as u64 + size as u64);
                (committed + held, extra + held.saturating_sub(covered))
            })
    }

    fn report(&self) -> Vec<String> {
        let [graphics, compute] = self.run;
        let mut lines = vec![format!(
            "root_views run graphics: {} compute: {}",
            graphics.text(),
            compute.text()
        )];
        if graphics.raw_short + compute.raw_short == 0 {
            return lines;
        }
        let (committed, extra) = self.whole_allocation_extra();
        lines.push(format!(
            "root_views raw_short histogram (missing up to 64K,1M,4M,16M,64M,256M,more) graphics={:?} \
             compute={:?} allocations={} committed={committed} whole_allocation_extra_import={extra}",
            self.histogram[0],
            self.histogram[1],
            self.allocations.len()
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

static VIEWS: Mutex<Option<Views>> = Mutex::new(None);

fn with<T>(f: impl FnOnce(&mut Views) -> T) -> T {
    let mut views = VIEWS.lock().unwrap_or_else(|p| p.into_inner());
    f(views.get_or_insert_with(Views::default))
}

fn print(lines: &[String]) {
    for line in lines {
        eprintln!("[nyxia-d3d12] {line}");
    }
}

/// A window was imported: `past_end` bytes of the same guest allocation go on behind it.
pub(crate) fn note_window(buffer: BufferId, past_end: u64, base: usize, bytes: usize) {
    with(|views| views.past_end.insert(buffer, (past_end, base, bytes)));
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
    let lines = with(|views| {
        let lines = views.turn(frame);
        if views.imports.is_none()
            && let Some(importer) = &state.uma_importer
        {
            let (query, imports) = importer.reach_sources();
            views.query = query;
            views.imports = Some(imports);
        }
        let end = bound_at.saturating_add(reached);
        if views.windows.len() >= MAX_WINDOWS && !views.windows.contains_key(&end) {
            views.windows.retain(|_, window| window.1 + 4 > frame);
        }
        if views.windows.len() < MAX_WINDOWS || views.windows.contains_key(&end) {
            let placed = whole_placed.is_some();
            let window = views
                .windows
                .entry(end)
                .or_insert((bound_at, frame, placed));
            *window = (window.0.min(bound_at), frame, window.2 || placed);
        }
        if let Some(whole) = whole_placed {
            views.placed(compute, reached, whole);
            return lines;
        }
        // A buffer of its own, not a window, holds all the guest means by the address.
        let Some(&(past_end, base, bytes)) = views.past_end.get(&buffer) else {
            views.raw(compute, reached, 0, 0);
            return lines;
        };
        if past_end > 0 {
            views.allocations.insert(base, bytes);
        }
        views.raw(compute, reached, past_end, bytes as u64);
        lines
    });
    print(&lines);
}

/// A root view's address named no buffer at all.
pub(crate) fn note_unresolved(compute: bool, reason: &'static str) {
    let frame = crate::frame_cost::current_frame();
    let lines = with(|views| {
        let mut lines = views.turn(frame);
        if views.run[usize::from(compute)].unresolved == 0 {
            lines.push(format!(
                "root_views first unresolved compute={compute} reason={reason}"
            ));
        }
        views.count(compute, |tally| tally.unresolved += 1);
        lines
    });
    print(&lines);
}

/// The counts and the host ranges root views were bound into, for a lost device: a fault address
/// past the end of one of these is a read that walked off a root view's window.
pub(crate) fn print_at_loss() {
    let lines = with(|views| {
        let mut lines = views.report();
        for (end, (start, frame, placed)) in &views.windows {
            lines.push(format!(
                "root_window start={start:#x} end={end:#x} last_frame={frame} placed={placed}"
            ));
        }
        lines
    });
    print(&lines);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_views_are_counted_by_path_with_the_largest_gap() {
        let mut views = Views::default();
        views.placed(false, 24, 24);
        views.placed(false, 12, 24);
        views.raw(false, 1 << 20, 0, 64 << 20);
        views.raw(false, 1 << 20, 3 << 20, 64 << 20);
        views.raw(true, 4096, 100 << 20, 128 << 20);
        let [graphics, compute] = views.run;
        assert_eq!(
            (graphics.bound, graphics.placed_whole, graphics.placed_short),
            (4, 1, 1)
        );
        assert_eq!((graphics.raw_whole, graphics.raw_short), (1, 1));
        assert_eq!(graphics.largest_missing, 3 << 20);
        assert_eq!(compute.raw_short, 1);
        assert_eq!(views.histogram[0], [0, 0, 1, 0, 0, 0, 0]);
        assert_eq!(views.histogram[1], [0, 0, 0, 0, 0, 1, 0]);
        assert_eq!(views.gaps[0].missing, 100 << 20);
        assert!(
            views.turn(1)[0].starts_with("root_views frame=0 graphics: bound=4"),
            "the frame with short views prints"
        );
        assert!(views.turn(2).is_empty(), "a frame without views does not");
    }
}
