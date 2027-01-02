//! Levels of a tiled texture whose content may still be arriving.
//!
//! A title gives a level its memory and fills it in its own time, by CPU or storage writes that
//! tell nobody. A level of a texture the title only reads therefore stays on the waiting list
//! until all of its guest memory has been sent, and is compared again in turn and at a bounded
//! rate (see `upload_watch`). An inline texture that no descriptor refers to is left alone: its
//! memory may hold something else by now, and a reference made through a new descriptor compares
//! it first. Nothing says so of a placed texture, which is compared until it is destroyed or
//! mapped.
//!
//! The levels of a mip tail lie in one block of guest memory, which is hashed and counted once.

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering, fence};

use super::super::super::upload_watch::{ArrivingLevelCounters, Watch, WatchList};
use super::guest_bytes::GuestBytes;
use super::{XboxTextureGuestBacking, XboxTextureUploadState};

/// Domain-separation context for hashing sparse committed run layouts so shifting, splitting, or
/// merging uncommitted holes never collides with contiguous raw hashes or other run layouts.
const SPARSE_RUNS_HASH_CONTEXT: &str = "nyxia-sparse-tiled-runs-v1";

static SENT_IN_PART: AtomicU64 = AtomicU64::new(0);
static COMPLETED: AtomicU64 = AtomicU64::new(0);
static SENT_AGAIN: AtomicU64 = AtomicU64::new(0);
static SENT_AGAIN_GROWN: AtomicU64 = AtomicU64::new(0);
static TURN_SENDS: AtomicU64 = AtomicU64::new(0);
static LEFT_UNREFERRED: AtomicU64 = AtomicU64::new(0);
static FOUND_REFERRED: AtomicU64 = AtomicU64::new(0);
static HASHED_OUTSIDE_TURNS: AtomicU64 = AtomicU64::new(0);

/// One counter over the levels of a send: those of a mip tail share their memory and count
/// once, at whichever of them it applies to first.
#[derive(Default)]
struct Once {
    counted: Option<Range<usize>>,
    count: u64,
}

impl Once {
    fn count(&mut self, range: &Option<Range<usize>>) {
        if range.is_none() || self.counted != *range {
            self.counted.clone_from(range);
            self.count += 1;
        }
    }

    fn add_to(self, total: &AtomicU64) {
        total.fetch_add(self.count, Ordering::Relaxed);
    }
}

/// What was sent of a level: the hash of the guest bytes (and sparse run layout when
/// non-contiguous) and how many committed bytes covered the level.
pub(super) type SentContent = Option<(blake3::Hash, usize)>;

/// Hash sorted, non-empty, disjoint `(offset_from_base, bytes)` runs intersecting `cover`.
///
/// When a single run starts at `cover.start`, hashes the raw bytes directly to match the
/// contiguous fast path; otherwise uses a domain-separated BLAKE3 hasher incorporating run count
/// and relative `(start, len)` bounds so holes and layout shifts never collide.
pub(super) fn hash_runs_iter<'a>(
    cover: &Range<usize>,
    mut iter: impl Iterator<Item = (usize, &'a [u8])>,
) -> (blake3::Hash, usize) {
    let Some((first_off, first_bytes)) = iter.next() else {
        let mut hasher = blake3::Hasher::new_derive_key(SPARSE_RUNS_HASH_CONTEXT);
        hasher.update(&0u64.to_le_bytes());
        return (hasher.finalize(), 0);
    };
    let Some((second_off, second_bytes)) = iter.next() else {
        if first_off == cover.start {
            return (blake3::hash(first_bytes), first_bytes.len());
        }
        let mut hasher = blake3::Hasher::new_derive_key(SPARSE_RUNS_HASH_CONTEXT);
        hasher.update(&1u64.to_le_bytes());
        hasher.update(&(first_off.saturating_sub(cover.start) as u64).to_le_bytes());
        hasher.update(&(first_bytes.len() as u64).to_le_bytes());
        hasher.update(first_bytes);
        return (hasher.finalize(), first_bytes.len());
    };
    let mut rest = Vec::new();
    rest.push((first_off, first_bytes));
    rest.push((second_off, second_bytes));
    rest.extend(iter);
    let mut hasher = blake3::Hasher::new_derive_key(SPARSE_RUNS_HASH_CONTEXT);
    hasher.update(&(rest.len() as u64).to_le_bytes());
    let mut total = 0usize;
    for (off, bytes) in rest {
        hasher.update(&(off.saturating_sub(cover.start) as u64).to_le_bytes());
        hasher.update(&(bytes.len() as u64).to_le_bytes());
        hasher.update(bytes);
        total += bytes.len();
    }
    (hasher.finalize(), total)
}

/// Hash owned copied sub-runs using the exact same encoding as [`hash_runs_iter`].
pub(super) fn hash_copied_runs(
    cover: &Range<usize>,
    runs: &[(usize, Vec<u8>)],
) -> (blake3::Hash, usize) {
    hash_runs_iter(
        cover,
        runs.iter().map(|(off, bytes)| (*off, bytes.as_slice())),
    )
}

/// Hashes ranges of guest memory, one after the other: a range asked for again at once, as the
/// levels of a mip tail are, is not read again.
#[derive(Default)]
pub(super) struct Hashes {
    last: Option<(Range<usize>, blake3::Hash, usize)>,
    /// Guest bytes read.
    pub(super) bytes: u64,
    /// Read for a turn, which the list counts. All others are counted here.
    of_a_turn: bool,
}

impl Drop for Hashes {
    fn drop(&mut self) {
        if !self.of_a_turn {
            HASHED_OUTSIDE_TURNS.fetch_add(self.bytes, Ordering::Relaxed);
        }
    }
}

impl Hashes {
    fn for_a_turn() -> Self {
        Self {
            last: None,
            bytes: 0,
            of_a_turn: true,
        }
    }

    /// Hash all committed guest runs intersecting `cover`, returning `(hash, committed_len)`.
    pub(super) fn of_guest(
        &mut self,
        guest: &GuestBytes<'_>,
        cover: Range<usize>,
    ) -> (blake3::Hash, usize) {
        if let Some((known, hash, len)) = &self.last
            && *known == cover
        {
            return (*hash, *len);
        }
        let (hash, len) = if let Some(s) = guest.as_contiguous() {
            let hi = cover.end.min(s.len());
            let lo = cover.start.min(hi);
            let slice = &s[lo..hi];
            let iter = (!slice.is_empty()).then_some((lo, slice)).into_iter();
            hash_runs_iter(&cover, iter)
        } else {
            let mut sub_runs = Vec::new();
            guest.for_each_run_in(&cover, |off, bytes| sub_runs.push((off, bytes)));
            hash_runs_iter(&cover, sub_runs.into_iter())
        };
        self.bytes += len as u64;
        self.last = Some((cover, hash, len));
        (hash, len)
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
        hashed_outside_turns_bytes: load(&HASHED_OUTSIDE_TURNS),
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

    /// Return `true` when this backing is registered on the rate-limited `WatchList` and referred
    /// to by a descriptor, so late CPU writes to never-sent pending levels are discovered in turn.
    ///
    /// Invariant: every production `leave_watch` caller sets `unreferred`, `ever_mapped`, or
    /// `destroyed` before leaving the watch list.
    #[inline]
    pub(super) fn is_watched_and_referred(&self) -> bool {
        self.watch.get().is_some()
            && !self.unreferred.load(Ordering::Acquire)
            && !self.destroyed.load(Ordering::Acquire)
            && !self.ever_mapped.load(Ordering::Acquire)
    }

    /// Check whether pending subresource `idx` should be uploaded now.
    ///
    /// Already-sent partial levels only re-scan when more bytes are committed (`waits_for_bytes`).
    /// Never-sent levels in `PendingCold` whose committed byte length is unchanged since the last
    /// scan skip `subresource_has_nonzero_guest` when registered on `WatchList` (which discovers
    /// late CPU writes at its bounded rate). Callers must have already handled `dstorage_dirty`.
    pub(super) fn should_scan_pending_level(
        &self,
        st: &mut XboxTextureUploadState,
        idx: usize,
        guest_bytes: &GuestBytes<'_>,
        watched_cold: bool,
    ) -> bool {
        if idx >= self.layout.subresources.len() {
            return false;
        }
        if st.uploaded_hashes.get(idx).copied().flatten().is_some() {
            return self.waits_for_bytes(st, idx, guest_bytes)
                && self.subresource_has_nonzero_guest(guest_bytes, idx);
        }
        let cur_len = self.committed_len_in_level(guest_bytes, idx);
        if watched_cold
            && cur_len.is_some()
            && st.pending_scanned_len.get(idx).copied().flatten() == cur_len
        {
            return false;
        }
        if let Some(len) = cur_len {
            if st.pending_scanned_len.len() <= idx {
                st.pending_scanned_len.resize(idx + 1, None);
            }
            st.pending_scanned_len[idx] = Some(len);
        }
        self.subresource_has_nonzero_guest(guest_bytes, idx)
    }

    /// Something of the texture was just sent, or it is referred to again: its turn should come
    /// soon.
    pub(crate) fn note_send(&self) {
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
            // It aged while it was passed over: what still waits (or received a DirectStorage write)
            // is due on the hot list again.
            if self.has_pending_unpopulated() || self.is_dstorage_dirty() {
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

    /// A pass of the idle sweep found a descriptor or a token for it. A watched texture that had
    /// been passed over is counted: nothing compared it between the descriptor's return and now.
    pub(crate) fn found_referred(&self) {
        if !self.is_referred() {
            if self.watch.get().is_some() {
                FOUND_REFERRED.fetch_add(1, Ordering::Relaxed);
            }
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
        let [mut again, mut grown, mut in_part, mut completed] =
            std::array::from_fn(|_| Once::default());
        for &level in levels {
            let range = may_wait
                .then(|| self.tiled_covering_byte_range(level, self.layout.total_size))
                .flatten();
            let previous = st.uploaded_hashes.get(level).copied().flatten();
            let content = sent
                .iter()
                .find(|(of, _)| *of == level)
                .and_then(|(_, content)| *content);
            let part = |content: SentContent| {
                may_wait && content.is_some_and(|(_, len)| len < self.whole_len(level))
            };
            if may_wait
                && let Some(((before, had), (after, has))) = previous.zip(content)
                && before != after
            {
                again.count(&range);
                if has > had {
                    grown.count(&range);
                }
            }
            if part(content) {
                if !part(previous) {
                    in_part.count(&range);
                }
                if !st.pending_unpopulated.contains(&level) {
                    st.pending_unpopulated.push(level);
                    st.pending_unpopulated.sort_unstable();
                }
            } else {
                if part(previous) && content.is_some() {
                    completed.count(&range);
                }
                st.pending_unpopulated.retain(|&other| other != level);
                if let Some(slot) = st.pending_scanned_len.get_mut(level) {
                    *slot = None;
                }
            }
        }
        again.add_to(&SENT_AGAIN);
        grown.add_to(&SENT_AGAIN_GROWN);
        in_part.add_to(&SENT_IN_PART);
        completed.add_to(&COMPLETED);
        let empty = st.pending_unpopulated.is_empty();
        let destroyed = self.destroyed.load(Ordering::Acquire);
        self.has_pending
            .store(!destroyed && !empty, Ordering::Release);
        !destroyed && was_empty != empty
    }

    /// Total committed bytes intersecting `level`'s whole covering byte range.
    fn committed_len_in_level(&self, guest: &GuestBytes<'_>, level: usize) -> Option<usize> {
        let whole = self.tiled_covering_byte_range(level, self.layout.total_size)?;
        Some(guest.committed_bytes_in(&whole))
    }

    /// Whether less of `level` is committed now than was sent of it: some of its memory was
    /// given back, and what was sent stands.
    pub(super) fn given_back(
        &self,
        st: &XboxTextureUploadState,
        level: usize,
        guest: &GuestBytes<'_>,
    ) -> bool {
        st.uploaded_hashes
            .get(level)
            .copied()
            .flatten()
            .is_some_and(|(_, len)| {
                self.committed_len_in_level(guest, level)
                    .is_none_or(|cur_len| cur_len < len)
            })
    }

    /// Whether `level` was never sent, or more of its memory is committed now than was sent.
    /// Nothing is read: what changed within the sent part is for a turn to find. For the list of
    /// waiting levels, which every submission walks.
    pub(super) fn waits_for_bytes(
        &self,
        st: &XboxTextureUploadState,
        level: usize,
        guest: &GuestBytes<'_>,
    ) -> bool {
        st.uploaded_hashes
            .get(level)
            .copied()
            .flatten()
            .is_none_or(|(_, len)| {
                self.committed_len_in_level(guest, level)
                    .is_none_or(|cur_len| cur_len > len)
            })
    }

    /// Whether guest memory holds something of `level` that was not sent. `false` when less of
    /// it is committed now than was sent or the previously sent covering range overflows.
    pub(super) fn holds_unsent(
        &self,
        st: &XboxTextureUploadState,
        level: usize,
        guest_bytes: &GuestBytes<'_>,
        hashes: &mut Hashes,
    ) -> bool {
        let Some((hash, len)) = st.uploaded_hashes.get(level).copied().flatten() else {
            return true;
        };
        let Some(whole) = self.tiled_covering_byte_range(level, self.layout.total_size) else {
            return false;
        };
        let cur_len = guest_bytes.committed_bytes_in(&whole);
        if cur_len > len {
            return true;
        }
        if cur_len < len {
            return false;
        }
        let (cur_hash, _) = hashes.of_guest(guest_bytes, whole);
        cur_hash != hash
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
        if self.has_pending.load(Ordering::Acquire)
            && self.clean_submit_streak() < super::LINEAR_COLD_STREAK_THRESHOLD
        {
            let sub_count = self.layout.subresources.len();
            let all_hot_pending = {
                let st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
                sub_count > 0
                    && st.pending_unpopulated.len() >= sub_count
                    && (0..sub_count).all(|level| {
                        st.uploaded_hashes.get(level).copied().flatten().is_none()
                            && st.pending_unpopulated.contains(&level)
                    })
            };
            if all_hot_pending {
                return Some((0, false));
            }
        }
        let Some(pinned) = self.pin_readable_guest_bytes() else {
            return Some((0, false));
        };
        let guest_bytes = pinned.as_guest_bytes();
        let st = self.upload_state.lock().unwrap_or_else(|p| p.into_inner());
        let mut hashes = Hashes::for_a_turn();
        for level in 0..self.layout.subresources.len() {
            let sent = st.uploaded_hashes.get(level).copied().flatten();
            // A waiting level that was never sent is checked on the hot pending path while hot;
            // once in `PendingCold`, the WatchList discovers late CPU writes at its bounded byte
            // rate so `PendingCold` can skip unchanged committed lengths.
            if sent.is_none() && st.pending_unpopulated.contains(&level) {
                if self.clean_submit_streak() < super::LINEAR_COLD_STREAK_THRESHOLD {
                    continue;
                }
                let charged = self
                    .committed_len_in_level(&guest_bytes, level)
                    .unwrap_or(0) as u64;
                let nonzero = self.subresource_has_nonzero_guest(&guest_bytes, level);
                hashes.bytes = hashes.bytes.saturating_add(charged);
                if nonzero {
                    return Some((hashes.bytes, true));
                }
                continue;
            }
            if self.holds_unsent(&st, level, &guest_bytes, &mut hashes)
                && self.subresource_has_nonzero_guest(&guest_bytes, level)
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
