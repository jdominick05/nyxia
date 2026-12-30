//! Whether a texture has anything to upload, found without detiling or copying, so that a
//! descriptor that refers to an unchanged texture costs a comparison and nothing else.

use super::{TiledSubresourceBaseline, XboxTextureGuestBacking};

impl XboxTextureGuestBacking {
    /// Whether guest memory differs from what was uploaded last. `true` can be wrong, and then the
    /// upload finds nothing to do; `false` is not.
    pub(crate) fn has_changes_to_upload(&self) -> bool {
        if self.destroyed.load(std::sync::atomic::Ordering::Acquire) {
            return false;
        }
        if let Some((readable_len, _pin)) = self.pin_readable_guest_len() {
            // SAFETY: `pin_readable_guest_len` verified `[base_addr .. base_addr + readable_len)`
            // is committed, readable, bounded by `isize::MAX`, and pinned (when wired) for `_pin`.
            let guest_bytes =
                unsafe { std::slice::from_raw_parts(self.base_addr as *const u8, readable_len) };
            if self.differs_from_baseline(guest_bytes) {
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
    fn differs_from_baseline(&self, guest_bytes: &[u8]) -> bool {
        let _cost = crate::frame_cost::scope(crate::frame_cost::Category::TexturePinScan);
        let readable_len = guest_bytes.len();
        let st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
        let subresources = &self.layout.subresources;
        if !self.layout.is_tiled() {
            return match st.last_flushed.as_ref() {
                Some(prev) if prev.len() == self.layout.total_size => {
                    subresources.iter().any(|sub| {
                        let range = sub.offset..sub.offset + sub.size;
                        guest_bytes[range.clone()] != prev[range]
                    })
                }
                _ => (0..subresources.len()).any(|i| self.subresource_has_nonzero(guest_bytes, i)),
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
                    // A range that cannot be compared is left to the upload, which detiles it.
                    TiledSubresourceBaseline::Captured(prev) => self
                        .tiled_covering_byte_range(i, readable_len)
                        .is_none_or(|range| {
                            range != *prev || guest_bytes[range.clone()] != raw.bytes[range]
                        }),
                    TiledSubresourceBaseline::UnuploadedZero => {
                        self.subresource_has_nonzero(guest_bytes, i)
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
        let (mut hashed, mut skipped, mut skipped_bytes) = (0u64, 0u64, 0u64);
        for (i, sub) in subresources.iter().enumerate() {
            if !capture_raw
                && let Some(Some(uploaded)) = st.uploaded_hashes.get(i)
                && let Some(range) = self.tiled_covering_byte_range(i, readable_len)
            {
                hashed += range.len() as u64;
                if blake3::hash(&guest_bytes[range]) == uploaded.0 {
                    skipped += 1;
                    skipped_bytes += sub.logical_size as u64;
                    continue;
                }
            }
            if !self.given_back(&st, i, readable_len)
                && self.subresource_has_nonzero(guest_bytes, i)
            {
                // The upload hashes again and counts it.
                return true;
            }
        }
        if let Some(telemetry) = self.telemetry.as_ref()
            && hashed > 0
        {
            telemetry.record_reupload_check(hashed, skipped, skipped_bytes);
        }
        false
    }
}
