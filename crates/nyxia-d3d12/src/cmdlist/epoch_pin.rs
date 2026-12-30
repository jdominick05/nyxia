//! A setter looks an address up and then records what it found. A memory call of the guest may
//! take that buffer away in between, and keeps it only for the lists that hold a recording epoch
//! then. So a list takes its epoch before the lookup.

use super::ID3D12GraphicsCommandList;

/// A list's recording epoch, held from before a lookup. Dropped without [`Self::keep`], an epoch
/// that this took is given back, as nothing was recorded under it.
///
/// Make it before the recording lock is taken, so that it is dropped after the lock's guard:
/// dropping it takes that lock.
#[must_use = "dropped at once, it gives the epoch back"]
pub(super) struct EpochForLookup<'a> {
    list: &'a ID3D12GraphicsCommandList,
    taken: bool,
}

impl<'a> EpochForLookup<'a> {
    pub(super) fn take(list: &'a ID3D12GraphicsCommandList) -> Self {
        let mut rec = list
            .state
            .recording
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let had = rec.recording_epoch.is_some();
        rec.ensure_recording_epoch();
        let taken = !had && rec.recording_epoch.is_some();
        Self { list, taken }
    }

    /// The record names what was found: the epoch stays with the list.
    pub(super) fn keep(mut self) {
        self.taken = false;
    }
}

impl Drop for EpochForLookup<'_> {
    fn drop(&mut self) {
        if self.taken {
            self.list
                .state
                .recording
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .release_recording_epoch();
        }
    }
}
