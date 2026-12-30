//! Levels of a tiled texture whose content may still be arriving.
//!
//! A title gives a level its memory and fills it in its own time, by CPU or storage writes that
//! tell nobody. A level of a texture the title only reads therefore stays on the waiting list
//! until all of its guest memory has been sent, and is compared again while a descriptor refers
//! to the texture, in turn and at a bounded rate (see `upload_watch`). One that no descriptor
//! refers to is left alone: its memory may hold something else by now. A reference made through
//! a new descriptor compares it first.
//!
//! The levels of a mip tail lie in one block of guest memory, which is hashed and counted once.

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering, fence};

use super::super::super::upload_watch::{ArrivingLevelCounters, Watch, WatchList};
use super::{XboxTextureGuestBacking, XboxTextureUploadState};

static SENT_IN_PART: AtomicU64 = AtomicU64::new(0);
static COMPLETED: AtomicU64 = AtomicU64::new(0);
static SENT_AGAIN: AtomicU64 = AtomicU64::new(0);
static SENT_AGAIN_GROWN: AtomicU64 = AtomicU64::new(0);
static TURN_SENDS: AtomicU64 = AtomicU64::new(0);
static LEFT_UNREFERRED: AtomicU64 = AtomicU64::new(0);
static FOUND_REFERRED: AtomicU64 = AtomicU64::new(0);

/// What was sent of a level: the hash of the guest bytes and how many they were.
pub(super) type SentContent = Option<(blake3::Hash, usize)>;

/// Hashes ranges of guest memory, one after the other: a range asked for again at once, as the
/// levels of a mip tail are, is not read again.
#[derive(Default)]
pub(super) struct Hashes {
    last: Option<(Range<usize>, blake3::Hash)>,
    /// Guest bytes read.
    pub(super) bytes: u64,
}

impl Hashes {
    pub(super) fn of(&mut self, guest: &[u8], range: Range<usize>) -> blake3::Hash {
        if let Some((known, hash)) = &self.last
            && *known == range
        {
            return *hash;
        }
        let hash = blake3::hash(&guest[range.clone()]);
        self.bytes += range.len() as u64;
        self.last = Some((range, hash));
        hash
    }
}

/// The counters of the sends; the list adds its own.
pub(crate) fn arriving_counts() -> ArrivingLevelCounters {
    let load = |count: &AtomicU64| count.load(Ordering::Relaxed);
    ArrivingLevelCounters {
        sent_in_part: load(&SENT_IN_PART),
        completed: load(&COMPLETED),
        sent_again: load(&SENT_AGAIN),
        sent_again_grown: load(&SENT_AGAIN_GROWN),
        turn_sends: load(&TURN_SENDS),
        left_unreferred: load(&LEFT_UNREFERRED),
        found_referred: load(&FOUND_REFERRED),
        ..ArrivingLevelCounters::default()
    }
}

impl XboxTextureGuestBacking {
    /// Set for a tiled texture the title only reads: one that waits for absent levels.
    pub(crate) fn may_wait(&self) -> bool {
        self.may_wait.load(Ordering::Acquire)
    }

    /// Have the texture compared again in turn from now on, if it is one that waits for levels.
    pub(crate) fn start_watch(self: &Arc<Self>, list: &WatchList) {
        if self.may_wait() {
            let watch = Watch::new(Arc::downgrade(self), Arc::clone(list));
            if let Ok(()) = self.watch.set(watch) {
                // With the one in `set_referred`: either this thread sees the texture
                // unreferred, or the other sees the watch.
                fence(Ordering::SeqCst);
                self.note_send();
            }
        }
    }

    /// Take the texture off the list: it is gone, or compared by other means from now on.
    pub(crate) fn leave_watch(&self) {
        if let Some(watch) = self.watch.get() {
            watch.leave();
        }
    }

    /// Something of the texture was just sent, or it is referred to again: its turn should come
    /// soon.
    fn note_send(&self) {
        if let Some(watch) = self.watch.get() {
            // A mapped texture is compared as it is unmapped and at submissions.
            watch.join(|| {
                !self.unreferred.load(Ordering::Acquire)
                    && !self.destroyed.load(Ordering::Acquire)
                    && !self.ever_mapped.load(Ordering::Acquire)
            });
        }
    }

    /// Whether a descriptor refers to the texture, as far as the last look told.
    pub(crate) fn is_referred(&self) -> bool {
        !self.unreferred.load(Ordering::Acquire)
    }

    /// Say whether a descriptor refers to the texture. One that none refers to leaves the list
    /// and is not sent. The caller serialises calls for one texture.
    pub(crate) fn set_referred(&self, referred: bool) {
        if self.unreferred.swap(!referred, Ordering::AcqRel) != referred {
            return;
        }
        if referred {
            // It aged while it was passed over: what still waits is due on the hot list again.
            if self.has_pending_unpopulated() {
                self.record_dirty_upload();
                self.notify_tracker_reclassify();
            }
            self.note_send();
        } else {
            // With the one in `start_watch`.
            fence(Ordering::SeqCst);
            if self.watch.get().is_some() {
                LEFT_UNREFERRED.fetch_add(1, Ordering::Relaxed);
                self.leave_watch();
            }
        }
    }

    /// A pass of the idle sweep found a descriptor or a token for it. Counted if it had been
    /// passed over: nothing compared it between the descriptor's return and now.
    pub(crate) fn found_referred(&self) {
        if !self.is_referred() {
            FOUND_REFERRED.fetch_add(1, Ordering::Relaxed);
            self.set_referred(true);
        }
    }

    /// A turn found the texture changed and listed it.
    pub(crate) fn count_turn_send() {
        TURN_SENDS.fetch_add(1, Ordering::Relaxed);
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
        // The range of the level before: those of a mip tail count once.
        let mut counted = None;
        for &level in levels {
            let range = may_wait
                .then(|| self.tiled_covering_byte_range(level, self.layout.total_size))
                .flatten();
            let first = range.is_none() || counted != range;
            counted = range;
            let previous = st.uploaded_hashes.get(level).copied().flatten();
            let content = sent
                .iter()
                .find(|(of, _)| *of == level)
                .and_then(|(_, content)| *content);
            let part = |content: SentContent| {
                may_wait && content.is_some_and(|(_, len)| len < self.whole_len(level))
            };
            if may_wait
                && first
                && let Some(((before, had), (after, has))) = previous.zip(content)
                && before != after
            {
                SENT_AGAIN.fetch_add(1, Ordering::Relaxed);
                if has > had {
                    SENT_AGAIN_GROWN.fetch_add(1, Ordering::Relaxed);
                }
            }
            if part(content) {
                if first && !part(previous) {
                    SENT_IN_PART.fetch_add(1, Ordering::Relaxed);
                }
                if !st.pending_unpopulated.contains(&level) {
                    st.pending_unpopulated.push(level);
                    st.pending_unpopulated.sort_unstable();
                }
            } else {
                if first && part(previous) && content.is_some() {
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

    /// Whether guest memory holds something of `level` that was not sent. `false` when less of
    /// it is there than was sent.
    pub(super) fn holds_unsent(
        &self,
        st: &XboxTextureUploadState,
        level: usize,
        guest_bytes: &[u8],
        hashes: &mut Hashes,
    ) -> bool {
        let Some((hash, len)) = st.uploaded_hashes.get(level).copied().flatten() else {
            return true;
        };
        self.tiled_covering_byte_range(level, guest_bytes.len())
            .is_none_or(|range| {
                range.len() > len || range.len() == len && hashes.of(guest_bytes, range) != hash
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
        let mut hashes = Hashes::default();
        for level in 0..self.layout.subresources.len() {
            let sent = st.uploaded_hashes.get(level).copied().flatten();
            // A waiting level that was not sent is the waiting list's business.
            if sent.is_none() && st.pending_unpopulated.contains(&level) {
                continue;
            }
            if !self.given_back(&st, level, readable_len)
                && self.holds_unsent(&st, level, guest_bytes, &mut hashes)
                && self.subresource_has_nonzero(guest_bytes, level)
            {
                return Some((hashes.bytes, true));
            }
        }
        Some((hashes.bytes, false))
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
