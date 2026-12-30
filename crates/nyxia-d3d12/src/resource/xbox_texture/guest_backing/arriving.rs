//! Levels of a tiled texture whose content may still be arriving.
//!
//! A title gives a level its memory and fills it in its own time, by CPU or storage writes that
//! tell nobody. A level of a texture the title only reads therefore stays on the waiting list
//! until all of its guest memory has been sent, and is compared again for as long as the texture
//! lives, in turn and at a bounded rate (see `upload_watch`).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use super::super::super::upload_watch::{Sends, Watch};
use super::{XboxTextureGuestBacking, XboxTextureUploadState};

static SENT_IN_PART: AtomicU64 = AtomicU64::new(0);
static COMPLETED: AtomicU64 = AtomicU64::new(0);
static SENT_AGAIN: AtomicU64 = AtomicU64::new(0);

/// What was sent of a level: the hash of the guest bytes and how many they were.
pub(super) type SentContent = Option<(blake3::Hash, usize)>;

/// `(sent in part, of those sent whole later, sends for changed bytes)`, for the process.
pub(crate) fn arriving_counts() -> (u64, u64, u64) {
    (
        SENT_IN_PART.load(Ordering::Relaxed),
        COMPLETED.load(Ordering::Relaxed),
        SENT_AGAIN.load(Ordering::Relaxed),
    )
}

impl XboxTextureGuestBacking {
    /// Set for a tiled texture the title only reads: one that waits for absent levels.
    pub(crate) fn may_wait(&self) -> bool {
        self.may_wait.load(Ordering::Acquire)
    }

    /// Have the texture compared again in turn from now on, if it is one that waits for levels.
    pub(crate) fn start_watch(self: &Arc<Self>, sends: &Sends) {
        if self.may_wait() {
            let watch = Watch::new(Arc::downgrade(self), Arc::clone(sends));
            if let Ok(()) = self.watch.set(watch) {
                super::super::super::upload_watch::count_watched();
                self.note_send();
            }
        }
    }

    /// Something of the texture was just sent: its turn should come soon.
    fn note_send(&self) {
        if let Some(watch) = self.watch.get() {
            watch.announce();
        }
    }

    /// Whether anything was sent since this was last asked.
    pub(crate) fn take_send(&self) -> bool {
        self.watch.get().is_some_and(Watch::take_send)
    }

    /// How many bytes a level takes of guest memory when all of it is there.
    fn whole_len(&self, level: usize) -> usize {
        self.tiled_covering_byte_range(level, self.layout.total_size)
            .map_or(0, |range| range.len())
    }

    /// An upload of `levels` is about to be committed, `sent` saying from which guest bytes.
    /// Takes off the waiting list what was sent whole and keeps what was not. Returns whether
    /// the list became empty or stopped being so.
    pub(super) fn note_sent(
        &self,
        st: &mut XboxTextureUploadState,
        levels: &[usize],
        sent: &[(usize, SentContent)],
    ) -> bool {
        if !levels.is_empty() {
            self.note_send();
        }
        let was_empty = st.pending_unpopulated.is_empty();
        let may_wait = self.may_wait();
        for &level in levels {
            let previous = st.uploaded_hashes.get(level).copied().flatten();
            let content = sent
                .iter()
                .find(|(of, _)| *of == level)
                .and_then(|(_, content)| *content);
            let part = |content: SentContent| {
                may_wait && content.is_some_and(|(_, len)| len < self.whole_len(level))
            };
            if may_wait && previous.zip(content).is_some_and(|(a, b)| a.0 != b.0) {
                SENT_AGAIN.fetch_add(1, Ordering::Relaxed);
            }
            if part(content) {
                if !part(previous) {
                    SENT_IN_PART.fetch_add(1, Ordering::Relaxed);
                }
                if !st.pending_unpopulated.contains(&level) {
                    st.pending_unpopulated.push(level);
                    st.pending_unpopulated.sort_unstable();
                }
            } else {
                if part(previous) && content.is_some() {
                    COMPLETED.fetch_add(1, Ordering::Relaxed);
                }
                st.pending_unpopulated.retain(|&other| other != level);
            }
        }
        let empty = st.pending_unpopulated.is_empty();
        let destroyed = self.destroyed.load(Ordering::Acquire);
        self.has_pending
            .store(!destroyed && !empty, Ordering::Release);
        !destroyed && was_empty != empty
    }

    /// Whether less of `level` is there than was sent of it: its memory was given back, and what
    /// was sent stands.
    pub(super) fn given_back(
        &self,
        st: &XboxTextureUploadState,
        level: usize,
        readable: usize,
    ) -> bool {
        st.uploaded_hashes
            .get(level)
            .copied()
            .flatten()
            .is_some_and(|(_, len)| {
                self.tiled_covering_byte_range(level, readable)
                    .is_none_or(|range| range.len() < len)
            })
    }

    /// Whether guest memory holds something of `level` that was not sent.
    pub(super) fn holds_unsent(
        &self,
        st: &XboxTextureUploadState,
        level: usize,
        guest_bytes: &[u8],
    ) -> bool {
        let Some((hash, len)) = st.uploaded_hashes.get(level).copied().flatten() else {
            return true;
        };
        self.tiled_covering_byte_range(level, guest_bytes.len())
            .is_none_or(|range| {
                range.len() > len || range.len() == len && blake3::hash(&guest_bytes[range]) != hash
            })
    }

    /// This texture's turn: whether an upload would find something new, and how many guest bytes
    /// were hashed to tell. `None` when the texture is compared by other means from now on.
    pub(crate) fn compare_with_sent(&self) -> Option<(u64, bool)> {
        if self.destroyed.load(Ordering::Acquire)
            || self.ever_mapped.load(Ordering::Acquire)
            || self.map_count.load(Ordering::Acquire) > 0
        {
            return None;
        }
        let Some((readable_len, _pin)) = self.pin_readable_guest_len() else {
            return Some((0, false));
        };
        // SAFETY: `pin_readable_guest_len` verified `[base_addr .. base_addr + readable_len)` is
        // committed, readable, bounded by `isize::MAX`, and pinned (when wired) for `_pin`.
        let guest_bytes =
            unsafe { std::slice::from_raw_parts(self.base_addr as *const u8, readable_len) };
        let st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
        let mut hashed = 0u64;
        for level in 0..self.layout.subresources.len() {
            let sent = st.uploaded_hashes.get(level).copied().flatten();
            // A waiting level that was not sent is the waiting list's business.
            if sent.is_none() && st.pending_unpopulated.contains(&level) {
                continue;
            }
            if let Some((_, len)) = sent {
                hashed += len as u64;
            }
            if !self.given_back(&st, level, readable_len)
                && self.holds_unsent(&st, level, guest_bytes)
                && self.subresource_has_nonzero(guest_bytes, level)
            {
                return Some((hashed, true));
            }
        }
        Some((hashed, false))
    }

    #[cfg(test)]
    pub(crate) fn pending_subresources(&self) -> Vec<usize> {
        self.upload_state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .pending_unpopulated
            .clone()
    }

    /// Whether the last send of `level` was made from all of what guest memory holds of it now.
    #[cfg(test)]
    pub(crate) fn host_holds_level(&self, level: usize, guest: &[u8]) -> bool {
        let range = self
            .tiled_covering_byte_range(level, self.layout.total_size)
            .expect("tiled level");
        let st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
        st.uploaded_hashes.get(level).copied().flatten()
            == Some((blake3::hash(&guest[range.clone()]), range.len()))
    }
}
