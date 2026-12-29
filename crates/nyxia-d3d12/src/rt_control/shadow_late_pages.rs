//! Diagnostic (`NYXIA_RT_DIAG_VALIDATE=1`): CPU writes found far into a shadow range.
//!
//! Counts the changed pages the coherent reconcile finds 256 MiB or more past the start of their
//! range. Every walk reads the pages before that; the ones past it are read in slices, so these
//! writes are the ones seen late, by at most `far_cycle_walks` walks. A shadow that watched only
//! the first 256 MiB of each range lost every one of them. Pages at range edges that a promotion
//! finds changed are not counted.

use std::sync::Mutex;

/// Presented frames per window line.
const WINDOW_FRAMES: u64 = 120;
/// Most window lines of a process.
const MAX_LINES: u64 = 1000;

#[derive(Default)]
struct Counts {
    walks: u64,
    window_walks: u64,
    frames: u64,
    window: u64,
    total: u64,
    longest_range: u64,
    far_cycle: u64,
}

impl Counts {
    fn walk(&mut self, pages: u64, longest_range: u64, far_cycle: u64) {
        self.walks += 1;
        self.window_walks += 1;
        self.far_cycle = self.far_cycle.max(far_cycle);
        self.window += pages;
        self.total += pages;
        self.longest_range = self.longest_range.max(longest_range);
    }

    /// The window line, when this frame ends a window of a process that has walked a shadow.
    fn frame(&mut self) -> Option<String> {
        self.frames += 1;
        if !self.frames.is_multiple_of(WINDOW_FRAMES) {
            return None;
        }
        let window = std::mem::take(&mut self.window);
        let walks = std::mem::take(&mut self.window_walks);
        (self.walks > 0 && self.frames / WINDOW_FRAMES <= MAX_LINES).then(|| {
            format!(
                "[nyxia-rt-validate] shadow_late_pages past_256mib={window} total={} frame={} walks={walks} far_cycle_walks={} longest_range_mb={}",
                self.total,
                self.frames,
                self.far_cycle,
                self.longest_range >> 20
            )
        })
    }

    fn summary(&self) -> Option<String> {
        (self.walks > 0).then(|| {
            format!(
                "[nyxia-rt-validate] shadow_late_pages summary past_256mib={} frames={} walks={} far_cycle_walks={} longest_range_mb={}",
                self.total,
                self.frames,
                self.walks,
                self.far_cycle,
                self.longest_range >> 20
            )
        })
    }
}

static COUNTS: Mutex<Option<Counts>> = Mutex::new(None);

fn with_counts<R>(f: impl FnOnce(&mut Counts) -> R) -> R {
    let mut guard = COUNTS.lock().unwrap_or_else(|p| p.into_inner());
    f(guard.get_or_insert_with(Counts::default))
}

/// Add what one walk of one shadow found. The caller checks that the diagnostic is on.
pub(crate) fn note_walk(pages: u64, longest_range: u64, far_cycle: u64) {
    with_counts(|counts| counts.walk(pages, longest_range, far_cycle));
}

/// Count a presented frame and print the line of the window it ends.
pub(crate) fn on_present() {
    if !super::rt_diag_validate_env_enabled() {
        return;
    }
    if let Some(line) = with_counts(Counts::frame) {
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
    fn a_window_line_and_the_summary_carry_the_pages_found() {
        let mut counts = Counts::default();
        assert!(counts.summary().is_none());
        // No shadow walked yet: nothing to say.
        assert!((0..WINDOW_FRAMES).all(|_| counts.frame().is_none()));
        counts.walk(3, 300 << 20, 6);
        counts.walk(2, 1 << 20, 0);
        let lines: Vec<String> = (0..2 * WINDOW_FRAMES)
            .filter_map(|_| counts.frame())
            .collect();
        assert_eq!(
            lines,
            [
                "[nyxia-rt-validate] shadow_late_pages past_256mib=5 total=5 frame=240 walks=2 far_cycle_walks=6 longest_range_mb=300",
                "[nyxia-rt-validate] shadow_late_pages past_256mib=0 total=5 frame=360 walks=0 far_cycle_walks=6 longest_range_mb=300",
            ]
        );
        assert_eq!(
            counts.summary().as_deref(),
            Some(
                "[nyxia-rt-validate] shadow_late_pages summary past_256mib=5 frames=360 walks=2 far_cycle_walks=6 longest_range_mb=300"
            )
        );
    }
}
