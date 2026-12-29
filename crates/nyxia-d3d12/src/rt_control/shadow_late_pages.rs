//! Diagnostic (`NYXIA_RT_DIAG_VALIDATE=1`): CPU writes found far into a shadow range.
//!
//! Counts the changed pages the coherent reconcile finds [`PAST_BYTES`] or more past the start of
//! their range. A shadow that watched only the first [`PAST_BYTES`] of each range lost every one
//! of them, so a run with a count of zero shows that such a limit cost it nothing.

use std::sync::Mutex;

/// Offset from a range's start from which a changed page is counted.
pub(crate) const PAST_BYTES: u64 = 256 * 1024 * 1024;
/// Presented frames per window line.
const WINDOW_FRAMES: u64 = 120;
/// Most window lines of a process.
const MAX_LINES: u64 = 1000;

#[derive(Default)]
struct Counts {
    walks: u64,
    frames: u64,
    window: u64,
    total: u64,
    longest_range: u64,
}

impl Counts {
    fn walk(&mut self, pages: u64, longest_range: u64) {
        self.walks += 1;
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
        (self.walks > 0 && self.frames / WINDOW_FRAMES <= MAX_LINES).then(|| {
            format!(
                "[nyxia-rt-validate] shadow_late_pages past_256mib={window} total={} frame={} longest_range_mb={}",
                self.total,
                self.frames,
                self.longest_range >> 20
            )
        })
    }

    fn summary(&self) -> Option<String> {
        (self.walks > 0).then(|| {
            format!(
                "[nyxia-rt-validate] shadow_late_pages summary past_256mib={} frames={} walks={} longest_range_mb={}",
                self.total,
                self.frames,
                self.walks,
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
pub(crate) fn note_walk(pages: u64, longest_range: u64) {
    with_counts(|counts| counts.walk(pages, longest_range));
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
        counts.walk(3, 300 << 20);
        counts.walk(2, 1 << 20);
        let lines: Vec<String> = (0..2 * WINDOW_FRAMES)
            .filter_map(|_| counts.frame())
            .collect();
        assert_eq!(
            lines,
            [
                "[nyxia-rt-validate] shadow_late_pages past_256mib=5 total=5 frame=240 longest_range_mb=300",
                "[nyxia-rt-validate] shadow_late_pages past_256mib=0 total=5 frame=360 longest_range_mb=300",
            ]
        );
        assert_eq!(
            counts.summary().as_deref(),
            Some(
                "[nyxia-rt-validate] shadow_late_pages summary past_256mib=5 frames=360 walks=2 longest_range_mb=300"
            )
        );
    }
}
