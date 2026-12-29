//! When a title's command list holds a host command list.
//!
//! A host list costs video memory from the moment it begins, because each has a command pool of its
//! own. A title may keep hundreds of lists alive, so a list takes a host list at the first command
//! that needs one and gives it back as soon as it has been submitted. `replay_ops` keep what was
//! recorded, so a later execution of the same recording replays it.
//!
//! Every segment of a [`Recording`] is one host list. A list that has recorded nothing has no
//! segment, and state set on it is only retained; opening the first segment applies it.

use std::sync::atomic::{AtomicU64, Ordering};

use gantry_host_api::command::{CommandListKind, ScissorRect, Viewport};
use gantry_host_api::{CommandListId, HostGpu};

use super::{Recording, Segment, default_kind_for_type};

/// What one host list is taken to hold until the host reports it: the chunk that one driver gives
/// each command pool. For the memory ledger only; nothing is decided by it.
pub const HOST_LIST_ESTIMATE_BYTES: u64 = 2 << 20;

static HELD: AtomicU64 = AtomicU64::new(0);
static HELD_CLOSED: AtomicU64 = AtomicU64::new(0);
static OPENED: AtomicU64 = AtomicU64::new(0);
static UNCHECKED_REFUSALS: AtomicU64 = AtomicU64::new(0);
/// The most held at once since the last reading.
static HELD_PEAK: AtomicU64 = AtomicU64::new(0);
/// Host lists a title list took, and all that were made, in the frame now being recorded; then the
/// busiest frame since the last reading.
static TITLE_IN_FRAME: AtomicU64 = AtomicU64::new(0);
static ALL_IN_FRAME: AtomicU64 = AtomicU64::new(0);
static TITLE_FRAME_PEAK: AtomicU64 = AtomicU64::new(0);
static ALL_FRAME_PEAK: AtomicU64 = AtomicU64::new(0);

/// The host lists that title command lists hold, over all devices. The peaks are those since the
/// previous reading, so a series of readings tells the scene load from steady frames.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TitleHostLists {
    /// Held now: still recording, or closed and not yet submitted.
    pub held: u64,
    /// The closed ones of `held`.
    pub closed: u64,
    /// The most held at once.
    pub peak: u64,
    /// Taken since the process started.
    pub opened: u64,
    /// The most that title lists took in one presented frame.
    pub frame_peak: u64,
    /// The most host lists of any owner made in one presented frame.
    pub all_frame_peak: u64,
    /// State calls since the process started that set what a host refuses while the list had no
    /// host list to check it. The list reports the error only if it opens one with that state.
    pub unchecked_refusals: u64,
}

pub(crate) fn title_host_lists() -> TitleHostLists {
    let held = HELD.load(Ordering::Relaxed);
    TitleHostLists {
        held,
        closed: HELD_CLOSED.load(Ordering::Relaxed),
        peak: HELD_PEAK.swap(held, Ordering::Relaxed).max(held),
        opened: OPENED.load(Ordering::Relaxed),
        frame_peak: TITLE_FRAME_PEAK.swap(0, Ordering::Relaxed),
        all_frame_peak: ALL_FRAME_PEAK.swap(0, Ordering::Relaxed),
        unchecked_refusals: UNCHECKED_REFUSALS.load(Ordering::Relaxed),
    }
}

/// Whether every host refuses these, whatever its limits: an empty or non-finite viewport, or a
/// depth outside `0..=1`.
pub(super) fn refused_viewports(viewports: &[Viewport]) -> bool {
    viewports.iter().any(|v| {
        let numbers = [v.x, v.y, v.width, v.height, v.min_depth, v.max_depth];
        let depth = 0.0..=1.0;
        !numbers.iter().all(|n| n.is_finite())
            || v.width <= 0.0
            || v.height <= 0.0
            || !depth.contains(&v.min_depth)
            || !depth.contains(&v.max_depth)
    })
}

/// Whether every host refuses these: an empty scissor.
pub(super) fn refused_scissors(scissors: &[ScissorRect]) -> bool {
    scissors.iter().any(|s| s.width == 0 || s.height == 0)
}

/// Count a host list that a recording has just taken.
pub(super) fn note_opened() {
    let held = HELD.fetch_add(1, Ordering::Relaxed) + 1;
    HELD_PEAK.fetch_max(held, Ordering::Relaxed);
    OPENED.fetch_add(1, Ordering::Relaxed);
    TITLE_IN_FRAME.fetch_add(1, Ordering::Relaxed);
}

/// Count a host list that the session host has made, for whatever owner.
pub(crate) fn note_created() {
    ALL_IN_FRAME.fetch_add(1, Ordering::Relaxed);
}

/// A frame has been presented.
pub(crate) fn note_present() {
    TITLE_FRAME_PEAK.fetch_max(TITLE_IN_FRAME.swap(0, Ordering::Relaxed), Ordering::Relaxed);
    ALL_FRAME_PEAK.fetch_max(ALL_IN_FRAME.swap(0, Ordering::Relaxed), Ordering::Relaxed);
}

impl Recording {
    /// The segment that state can be applied to now: none before the first command and none once
    /// the list is closed.
    pub(in crate::cmdlist) fn active_segment(&self) -> Option<&Segment> {
        self.segments.last().filter(|_| !self.closed)
    }

    /// The host list to record a command into, taking the first one if the list has none.
    pub(in crate::cmdlist) fn active_segment_id_pinned(
        &mut self,
        host: &dyn HostGpu,
    ) -> Option<CommandListId> {
        if self.closed {
            return None;
        }
        let Some(id) = self.segments.last().map(|s| s.id) else {
            return self.ensure_segment_kind(host, default_kind_for_type(self.list_type));
        };
        self.ensure_recording_epoch();
        Some(id)
    }

    /// [`Self::ensure_segment_kind`] for state that opening a segment applies anyway: a list that
    /// has recorded nothing takes no host list for it.
    pub(in crate::cmdlist) fn segment_for_state(
        &mut self,
        host: &dyn HostGpu,
        wanted: CommandListKind,
    ) -> Option<CommandListId> {
        if self.segments.is_empty() {
            // What the state refers to stays protected from here on.
            self.ensure_recording_epoch();
            return None;
        }
        self.ensure_segment_kind(host, wanted)
    }

    /// Count graphics state that a host would refuse and that no host list is there to check.
    pub(in crate::cmdlist) fn note_unchecked_state(&self, refused: bool) {
        let checked = self
            .active_segment()
            .is_some_and(|s| s.kind == CommandListKind::Graphics);
        if refused && !checked && !self.closed {
            UNCHECKED_REFUSALS.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Count the host lists of a recording that has just closed.
    pub(in crate::cmdlist) fn note_closed(&self) {
        let held = self.segments.iter().filter(|s| !s.released).count() as u64;
        HELD_CLOSED.fetch_add(held, Ordering::Relaxed);
    }

    /// Give back every host list. The segments stay for replay, and their ids are dead: the
    /// recording must be closed, or be cleared by the caller.
    pub(in crate::cmdlist) fn release_host_lists(&mut self, host: &dyn HostGpu) {
        let mut held = 0;
        for segment in self.segments.iter_mut().filter(|s| !s.released) {
            // A submitted list is kept by the host until the GPU has finished with it.
            host.destroy_command_list(segment.id);
            segment.released = true;
            held += 1;
        }
        HELD.fetch_sub(held, Ordering::Relaxed);
        if self.closed {
            HELD_CLOSED.fetch_sub(held, Ordering::Relaxed);
        }
    }

    /// The host lists this recording holds, in order.
    pub(in crate::cmdlist) fn host_list_ids(&self) -> Vec<CommandListId> {
        let held = self.segments.iter().filter(|s| !s.released);
        held.map(|s| s.id).collect()
    }
}

#[cfg(test)]
#[path = "host_lists_tests.rs"]
mod tests;
