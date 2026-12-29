//! Diagnostic (`NYXIA_RT_DIAG_VALIDATE=1`): CPU writes found far into a shadow range.
//!
//! Counts the changed pages the coherent reconcile finds 256 MiB or more past the start of their
//! range. Every walk reads the pages before that; the ones past it are read in slices, so these
//! writes are the ones seen late, by at most `far_cycle_walks` walks of their slab (the most 8 MiB
//! blocks any slab had past its near pages), however ranges changed meanwhile. A shadow that
//! watched only the first 256 MiB of each range lost every one of them. Pages at range edges
//! that a promotion finds changed are not counted.

use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Presented frames per window line.
const WINDOW_FRAMES: u64 = 120;
/// A window with walks also ends at the first frame presented this long after its start, so that
/// slow frames are reported as they come.
const WINDOW_TIME: Duration = Duration::from_secs(10);
/// Most window lines of a process.
const MAX_LINES: u64 = 1000;

/// The owned ranges of one walk, counted by size.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RangeSizes {
    /// Ranges under 1 MiB, under 16 MiB, under 256 MiB, and the longer ones.
    pub(crate) counts: [u64; 4],
    pub(crate) bytes: u64,
}

impl RangeSizes {
    pub(crate) fn add(&mut self, len: u64) {
        let class = match len >> 20 {
            0 => 0,
            1..=15 => 1,
            16..=255 => 2,
            _ => 3,
        };
        self.counts[class] += 1;
        self.bytes += len;
    }
}

/// What one reconcile walk over all shadows found and cost.
#[derive(Default)]
pub(crate) struct Walk {
    pub(crate) read_something: bool,
    pub(crate) late_pages: u64,
    pub(crate) longest_range: u64,
    pub(crate) far_cycle: u64,
    pub(crate) took: Duration,
    pub(crate) ranges: RangeSizes,
    pub(crate) read_bytes: u64,
    /// Written pages queued to be copied into the shadow again.
    pub(crate) recopied_pages: u64,
    pub(crate) recopied_bytes: u64,
}

#[derive(Default)]
struct Counts {
    walks: u64,
    walk_time: Duration,
    window_walks: u64,
    window_walk_time: Duration,
    window_longest_walk: Duration,
    window_frames: u64,
    window_started: Option<Instant>,
    lines: u64,
    frames: u64,
    window: u64,
    total: u64,
    longest_range: u64,
    far_cycle: u64,
    /// The bytes and ranges of the window's walk that read the most.
    window_most_read: u64,
    window_ranges: RangeSizes,
    /// The window's `ExecuteCommandLists` calls made while a shadow existed.
    window_executes: u64,
    /// The window's `ExecuteCommandLists` calls with a list that binds a pipeline which follows
    /// guest pointers.
    window_va_executes: u64,
    /// The window's recopied pages and bytes, its pre-submit copy lists and those waited for, and
    /// the most staged bytes that were in flight unwaited.
    window_recopied_pages: u64,
    window_recopied_bytes: u64,
    window_copy_flushes: u64,
    window_copy_waits: u64,
    window_staged_peak: u64,
}

impl Counts {
    fn walk(&mut self, walk: &Walk) {
        self.walks += 1;
        self.walk_time += walk.took;
        self.window_walks += 1;
        self.window_walk_time += walk.took;
        self.window_longest_walk = self.window_longest_walk.max(walk.took);
        self.window += walk.late_pages;
        self.total += walk.late_pages;
        self.longest_range = self.longest_range.max(walk.longest_range);
        self.far_cycle = self.far_cycle.max(walk.far_cycle);
        self.window_recopied_pages += walk.recopied_pages;
        self.window_recopied_bytes += walk.recopied_bytes;
        if walk.read_bytes >= self.window_most_read {
            self.window_most_read = walk.read_bytes;
            self.window_ranges = walk.ranges;
        }
    }

    /// The window line, when this frame ends a window of a process that has walked a shadow.
    fn frame(&mut self, now: Instant) -> Option<String> {
        self.frames += 1;
        self.window_frames += 1;
        let started = *self.window_started.get_or_insert(now);
        let slow = self.window_walks > 0 && now.duration_since(started) >= WINDOW_TIME;
        if self.window_frames < WINDOW_FRAMES && !slow {
            return None;
        }
        let pages = std::mem::take(&mut self.window);
        let walks = std::mem::take(&mut self.window_walks);
        let time = std::mem::take(&mut self.window_walk_time);
        let longest = std::mem::take(&mut self.window_longest_walk);
        let frames = std::mem::take(&mut self.window_frames);
        let executes = std::mem::take(&mut self.window_executes);
        let recopied_pages = std::mem::take(&mut self.window_recopied_pages);
        let recopied_mb = std::mem::take(&mut self.window_recopied_bytes) >> 20;
        let flushes = std::mem::take(&mut self.window_copy_flushes);
        let va_executes = std::mem::take(&mut self.window_va_executes);
        let waits = std::mem::take(&mut self.window_copy_waits);
        let staged_mb = std::mem::take(&mut self.window_staged_peak) >> 20;
        let read = std::mem::take(&mut self.window_most_read);
        let RangeSizes { counts, bytes } = std::mem::take(&mut self.window_ranges);
        self.window_started = Some(now);
        if self.walks == 0 || self.lines >= MAX_LINES {
            return None;
        }
        self.lines += 1;
        Some(format!(
            "[nyxia-rt-validate] shadow_late_pages past_256mib={pages} total={} frame={} walks={walks} walks_per_frame={:.1} ms_per_walk={:.1} ms_max={:.1} far_cycle_walks={} longest_range_mb={} \
             most_read_mb={} owned_mb={} ranges_under_1mb={} under_16mb={} under_256mb={} larger={} execute_calls={executes} va_calls={va_executes} \
             recopied_pages={recopied_pages} recopied_mb={recopied_mb} copy_flushes={flushes} copy_waits={waits} staged_peak_mb={staged_mb}",
            self.total,
            self.frames,
            walks as f64 / frames as f64,
            ms_each(time, walks),
            longest.as_secs_f64() * 1000.0,
            self.far_cycle,
            self.longest_range >> 20,
            read >> 20,
            bytes >> 20,
            counts[0],
            counts[1],
            counts[2],
            counts[3]
        ))
    }

    fn summary(&self) -> Option<String> {
        (self.walks > 0).then(|| {
            format!(
                "[nyxia-rt-validate] shadow_late_pages summary past_256mib={} frames={} walks={} ms_per_walk={:.1} far_cycle_walks={} longest_range_mb={}",
                self.total,
                self.frames,
                self.walks,
                ms_each(self.walk_time, self.walks),
                self.far_cycle,
                self.longest_range >> 20
            )
        })
    }
}

fn ms_each(time: Duration, walks: u64) -> f64 {
    if walks == 0 {
        return 0.0;
    }
    time.as_secs_f64() * 1000.0 / walks as f64
}

static COUNTS: Mutex<Option<Counts>> = Mutex::new(None);

fn with_counts<R>(f: impl FnOnce(&mut Counts) -> R) -> R {
    let mut guard = COUNTS.lock().unwrap_or_else(|p| p.into_inner());
    f(guard.get_or_insert_with(Counts::default))
}

/// Add what one walk found. The caller checks that the diagnostic is on.
pub(crate) fn note_walk(walk: &Walk) {
    with_counts(|counts| counts.walk(walk));
}

/// Count an `ExecuteCommandLists` call made while a shadow exists, to set beside the walks.
pub(crate) fn note_execute() {
    if super::rt_diag_validate_env_enabled() {
        with_counts(|counts| counts.window_executes += 1);
    }
}

/// Count an `ExecuteCommandLists` call whose lists bind a pipeline that follows guest pointers.
pub(crate) fn note_va_execute() {
    if super::rt_diag_validate_env_enabled() {
        with_counts(|counts| counts.window_va_executes += 1);
    }
}

/// Count a submitted pre-submit copy list, whether it was waited for, and the staged bytes now in
/// flight unwaited.
pub(crate) fn note_copy_flush(waited: bool, staged_in_flight: u64) {
    if super::rt_diag_validate_env_enabled() {
        with_counts(|counts| {
            counts.window_copy_flushes += 1;
            counts.window_copy_waits += u64::from(waited);
            counts.window_staged_peak = counts.window_staged_peak.max(staged_in_flight);
        });
    }
}

/// Count a presented frame and print the line of the window it ends.
pub(crate) fn on_present() {
    if !super::rt_diag_validate_env_enabled() {
        return;
    }
    if let Some(line) = with_counts(|counts| counts.frame(Instant::now())) {
        eprintln!("{line}");
    }
}

/// Print the process totals, if the diagnostic is on and a shadow was walked.
pub fn report() {
    if !super::rt_diag_validate_env_enabled() {
        return;
    }
    if let Some(line) = with_counts(|counts| counts.summary()) {
        eprintln!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_window_line_and_the_summary_carry_the_pages_and_the_cost() {
        let mut counts = Counts::default();
        let start = Instant::now();
        assert!(counts.summary().is_none());
        // No shadow walked yet: nothing to say.
        assert!((0..WINDOW_FRAMES).all(|_| counts.frame(start).is_none()));
        let walk = |late_pages, longest_range, ms| Walk {
            read_something: true,
            late_pages,
            longest_range,
            far_cycle: 6,
            took: Duration::from_millis(ms),
            ranges: {
                let mut sizes = RangeSizes::default();
                sizes.add(300 << 20);
                sizes.add(4096);
                sizes
            },
            read_bytes: ms << 20,
            recopied_pages: 2,
            recopied_bytes: 2 << 20,
        };
        counts.walk(&walk(3, 300 << 20, 4));
        counts.walk(&walk(2, 1 << 20, 8));
        let lines: Vec<String> = (0..WINDOW_FRAMES)
            .filter_map(|_| counts.frame(start))
            .collect();
        assert_eq!(
            lines,
            [
                "[nyxia-rt-validate] shadow_late_pages past_256mib=5 total=5 frame=240 walks=2 walks_per_frame=0.0 ms_per_walk=6.0 ms_max=8.0 far_cycle_walks=6 longest_range_mb=300 most_read_mb=8 owned_mb=300 ranges_under_1mb=1 under_16mb=0 under_256mb=0 larger=1 execute_calls=0 va_calls=0 recopied_pages=4 recopied_mb=4 copy_flushes=0 copy_waits=0 staged_peak_mb=0"
            ]
        );
        // A slow frame with walks ends the window without waiting for its frames.
        counts.walk(&walk(0, 0, 10));
        counts.walk(&walk(0, 0, 10));
        assert_eq!(
            counts.frame(start + WINDOW_TIME).as_deref(),
            Some(
                "[nyxia-rt-validate] shadow_late_pages past_256mib=0 total=5 frame=241 walks=2 walks_per_frame=2.0 ms_per_walk=10.0 ms_max=10.0 far_cycle_walks=6 longest_range_mb=300 most_read_mb=10 owned_mb=300 ranges_under_1mb=1 under_16mb=0 under_256mb=0 larger=1 execute_calls=0 va_calls=0 recopied_pages=4 recopied_mb=4 copy_flushes=0 copy_waits=0 staged_peak_mb=0"
            )
        );
        assert_eq!(
            counts.summary().as_deref(),
            Some(
                "[nyxia-rt-validate] shadow_late_pages summary past_256mib=5 frames=241 walks=4 ms_per_walk=8.0 far_cycle_walks=6 longest_range_mb=300"
            )
        );
    }
}
