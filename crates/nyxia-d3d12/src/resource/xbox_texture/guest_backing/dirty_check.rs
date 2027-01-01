//! Whether a texture has anything to upload, found without detiling or copying, so that a
//! descriptor that refers to an unchanged texture costs a comparison and nothing else.

use super::guest_bytes::GuestBytes;
use super::{TiledSubresourceBaseline, XboxTextureGuestBacking};

impl XboxTextureGuestBacking {
    /// Whether guest memory differs from what was uploaded last. `true` can be wrong, and then the
    /// upload finds nothing to do; `false` is not.
    pub(crate) fn has_changes_to_upload(&self) -> bool {
        if self.destroyed.load(std::sync::atomic::Ordering::Acquire) {
            return false;
        }
        if let Some(pinned) = self.pin_readable_guest_bytes() {
            let guest_bytes = pinned.as_guest_bytes();
            if self.differs_from_baseline(&guest_bytes) {
                return true;
            }
        }
        // What an upload that finds nothing does.
        self.record_clean_scan();
        if self.clean_submit_streak() == self.cold_streak_threshold() {
            self.notify_tracker_reclassify();
        }
        false
    }

    /// The cases of `scan_dirty_subresources`, stopping at the first difference.
    fn differs_from_baseline(&self, guest_bytes: &GuestBytes<'_>) -> bool {
        let _cost = crate::frame_cost::scope(crate::frame_cost::Category::TexturePinScan);
        let st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
        let subresources = &self.layout.subresources;
        if !self.layout.is_tiled() {
            let Some(bytes) = guest_bytes.as_contiguous() else {
                return true;
            };
            return match st.last_flushed.as_ref() {
                Some(prev) if prev.len() == self.layout.total_size => {
                    subresources.iter().any(|sub| {
                        let range = sub.offset..sub.offset + sub.size;
                        bytes[range.clone()] != prev[range]
                    })
                }
                _ => (0..subresources.len()).any(|i| self.subresource_has_nonzero(bytes, i)),
            };
        }
        if let Some(raw) = st.raw_tiled_baseline.as_ref()
            && raw.bytes.len() == self.layout.total_size
            && raw.sub_states.len() == subresources.len()
        {
            return raw
                .sub_states
                .iter()
                .enumerate()
                .any(|(i, state)| match state {
                    // A range that cannot be compared contiguously is left to the upload, which
                    // detiles it.
                    TiledSubresourceBaseline::Captured(prev) => self
                        .tiled_covering_byte_range(i, guest_bytes.total_len())
                        .is_none_or(|range| {
                            range != *prev
                                || guest_bytes
                                    .single_slice_for(&range)
                                    .is_none_or(|cur| cur != &raw.bytes[range])
                        }),
                    TiledSubresourceBaseline::UnuploadedZero => {
                        self.subresource_has_nonzero_guest(guest_bytes, i)
                    }
                    TiledSubresourceBaseline::Invalidated => true,
                });
        }
        let logical_total = self.layout.logical_total_size;
        if st
            .last_flushed
            .as_ref()
            .is_some_and(|prev| prev.len() == logical_total)
        {
            return true;
        }
        let capture_raw = self.needs_tiled_raw_baseline();
        let mut hashes = super::arriving::Hashes::default();
        let (mut skipped, mut skipped_bytes) = (0u64, 0u64);
        for (i, sub) in subresources.iter().enumerate() {
            if self.given_back(&st, i, guest_bytes) {
                continue;
            }
            if !capture_raw
                && let Some(Some(uploaded)) = st.uploaded_hashes.get(i)
                && let Some(whole) = self.tiled_covering_byte_range(i, self.layout.total_size)
                && hashes.of_guest(guest_bytes, whole) == *uploaded
            {
                skipped += 1;
                skipped_bytes += sub.logical_size as u64;
                continue;
            }
            if self.subresource_has_nonzero_guest(guest_bytes, i) {
                // The upload hashes again and counts it.
                return true;
            }
        }
        if let Some(telemetry) = self.telemetry.as_ref()
            && hashes.bytes > 0
        {
            telemetry.record_reupload_check(hashes.bytes, skipped, skipped_bytes);
        }
        false
    }
}
