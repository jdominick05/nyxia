//! What keeps pages of a tracked range from being watched, for diagnostics.

use std::fmt;
use std::ops::Range;

use super::{CHUNK, Held, State, Tracked, bit};

/// What a device was handed memory as.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DeviceUse {
    /// A buffer the guest placed there.
    PlacedBuffer,
    /// A window of a set size around an address the GPU work used.
    ClampedSlab,
    /// A mirror holding physical pages in the title's address order.
    TitleOrderMirror,
    #[default]
    Other,
}

/// One run of unwatched pages with one cause.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cover {
    /// Bytes from the start of the tracked range.
    pub bytes: Range<usize>,
    /// The section memory there has another view.
    pub mapped_twice: bool,
    /// What a device was handed there.
    pub device: Option<DeviceUse>,
}

impl fmt::Display for Cover {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let device = self.device.map(|held| match held {
            DeviceUse::PlacedBuffer => "placed buffer",
            DeviceUse::ClampedSlab => "clamped slab",
            DeviceUse::TitleOrderMirror => "title-order mirror",
            DeviceUse::Other => "other",
        });
        match (self.mapped_twice, device) {
            (true, Some(device)) => write!(f, "second mapping and {device}")?,
            (true, None) => f.write_str("second mapping")?,
            // A page stays unwatched after its second view or its device use has gone.
            (false, device) => f.write_str(device.unwrap_or("other (cause gone)"))?,
        }
        let kib = |bytes: usize| bytes / 1024;
        write!(
            f,
            " {} KiB at +{} KiB",
            kib(self.bytes.end - self.bytes.start),
            kib(self.bytes.start)
        )
    }
}

/// Return `(mapped_twice, device, placed_buffer_only)` for `chunk` under live `state`.
fn chunk_status(state: &State, chunk: usize) -> (bool, Option<DeviceUse>, bool) {
    let backing = state.views.get(&chunk);
    let mapped_twice = backing
        .and_then(|backing| state.mapped.get(backing))
        .is_some_and(|&views| views > 1);
    let held = match backing {
        Some(backing) => state.device_backing.get(backing),
        None => state.device_chunks.get(&chunk),
    };
    let device = held.map(|held| held.used_as);
    let placed_buffer_only = !mapped_twice && held.is_some_and(Held::is_placed_buffer_only);
    (mapped_twice, device, placed_buffer_only)
}

/// Whether `chunk` is excluded solely by live [`DeviceUse::PlacedBuffer`] hold(s) and is not
/// mapped twice.
pub(super) fn is_placed_buffer_only(state: &State, chunk: usize) -> bool {
    chunk_status(state, chunk).2
}

/// The excluded pages of `range`, in runs of one cause as things stand now.
pub(super) fn of(state: &State, range: &Tracked) -> Vec<Cover> {
    let page = range.page();
    let mut found: Vec<Cover> = Vec::new();
    for index in (0..range.pages).filter(|&index| bit(&range.excluded, index)) {
        let address = range.first + index * page;
        let chunk = address / CHUNK * CHUNK;
        let (mapped_twice, device, _) = chunk_status(state, chunk);
        let start = address.saturating_sub(range.addr);
        match found.last_mut() {
            Some(last)
                if last.bytes.end == start
                    && last.mapped_twice == mapped_twice
                    && last.device == device =>
            {
                last.bytes.end += page;
            }
            _ => found.push(Cover {
                bytes: start..start + page,
                mapped_twice,
                device,
            }),
        }
    }
    found
}
