//! The textures whose levels may still be arriving, compared again in turn.
//!
//! A level is sent with whatever its guest memory holds; what arrives later gives no notice. So
//! each tiled texture the title only reads, and a descriptor refers to, stands on one list and is
//! compared again in turn, at [`BYTES_PER_SECOND`] guest bytes a second. One that was just listed,
//! sent or found changed is in the short queue for [`FRESH`] and has half of each pass to itself.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::{Duration, Instant};

use super::xbox_texture::{XboxTextureGuestBacking, arriving_counts};

/// Guest bytes all textures together are hashed at, per second.
const BYTES_PER_SECOND: u64 = 64 << 20;
/// Bytes after which one submission starts no further look. A look under way finishes its
/// texture, so a submission hashes at most this and the largest texture on the list.
const PASS_BYTES: i64 = 8 << 20;
/// What a look costs at least, for reading the page table.
const LOOK_BYTES: u64 = 4 << 10;
/// How long a texture stays in the short queue after it was listed, sent or found changed.
const FRESH: Duration = Duration::from_secs(60);

static LISTED: AtomicU64 = AtomicU64::new(0);
static HASHED_BYTES: AtomicU64 = AtomicU64::new(0);

/// What became of levels that may still be arriving, and of watching them. All but
/// `watched_textures` count up for the process. The levels of a mip tail share their memory and
/// count once.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArrivingLevelCounters {
    /// Levels sent with only part of their guest memory there.
    pub sent_in_part: u64,
    /// Those of them sent whole later.
    pub completed: u64,
    /// Sends of a level because its bytes had changed since it was last sent.
    pub sent_again: u64,
    /// Those of them with more of the level's memory there than before. The rest held other
    /// bytes in the same memory.
    pub sent_again_grown: u64,
    /// Textures a turn found changed and listed for upload.
    pub turn_sends: u64,
    /// Times a texture left the list because no descriptor referred to it.
    pub left_unreferred: u64,
    /// Textures on the list now.
    pub watched_textures: u64,
    /// Guest bytes hashed for the turns.
    pub watched_hashed_bytes: u64,
}

pub fn snapshot_arriving_levels() -> ArrivingLevelCounters {
    ArrivingLevelCounters {
        watched_textures: LISTED.load(Ordering::Relaxed),
        watched_hashed_bytes: HASHED_BYTES.load(Ordering::Relaxed),
        ..arriving_counts()
    }
}

/// The list of a tracker's textures.
pub(crate) type WatchList = Arc<Turns<Weak<XboxTextureGuestBacking>>>;

/// What a watched texture keeps to get onto its list and off it.
pub(crate) struct Watch {
    texture: Weak<XboxTextureGuestBacking>,
    list: WatchList,
}

impl Watch {
    pub(crate) fn new(texture: Weak<XboxTextureGuestBacking>, list: WatchList) -> Self {
        Self { texture, list }
    }

    fn key(&self) -> usize {
        self.texture.as_ptr() as usize
    }

    /// List the texture, or move it to the short queue, if `wanted` says so under the list's lock.
    pub(crate) fn join(&self, wanted: impl FnOnce() -> bool) {
        self.list
            .join(self.key(), || self.texture.clone(), Instant::now(), wanted);
    }

    pub(crate) fn leave(&self) {
        self.list.leave(self.key());
    }
}

/// A listed item. Of its places in the queues, the one numbered `place` counts.
struct Member {
    place: u64,
    /// That place is in the short queue.
    short: bool,
    since: Instant,
}

struct Place<T> {
    key: usize,
    number: u64,
    item: T,
}

struct Queues<T> {
    members: HashMap<usize, Member>,
    short: VecDeque<Place<T>>,
    long: VecDeque<Place<T>>,
    last_number: u64,
    /// Bytes that may be read now. Negative after a large item: the next passes pay for it.
    allowance: i64,
    refilled: Option<Instant>,
}

impl<T> Queues<T> {
    fn counts(&self, place: &Place<T>) -> bool {
        self.members
            .get(&place.key)
            .is_some_and(|member| member.place == place.number)
    }

    fn remove(&mut self, key: usize) {
        if self.members.remove(&key).is_some() {
            LISTED.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

/// Items taking turns under a byte rate. One lock, held only to change the queues: never while
/// an item looks, and nothing else is locked under it.
///
/// A `key` names one item for as long as a clone of it is held here.
pub(crate) struct Turns<T> {
    queues: Mutex<Queues<T>>,
}

impl<T> Default for Turns<T> {
    fn default() -> Self {
        Self {
            queues: Mutex::new(Queues {
                members: HashMap::new(),
                short: VecDeque::new(),
                long: VecDeque::new(),
                last_number: 0,
                allowance: PASS_BYTES,
                refilled: None,
            }),
        }
    }
}

impl<T> Drop for Turns<T> {
    fn drop(&mut self) {
        let queues = self
            .queues
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        LISTED.fetch_sub(queues.members.len() as u64, Ordering::Relaxed);
    }
}

impl<T> Turns<T> {
    fn lock(&self) -> MutexGuard<'_, Queues<T>> {
        self.queues.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Put the item at the front of the short queue. One that is there already keeps its place
    /// and stays the longer for it.
    fn join(
        &self,
        key: usize,
        item: impl FnOnce() -> T,
        now: Instant,
        wanted: impl FnOnce() -> bool,
    ) {
        let mut queues = self.lock();
        if !wanted() {
            return;
        }
        if let Some(member) = queues.members.get_mut(&key)
            && member.short
        {
            member.since = now;
            return;
        }
        queues.last_number += 1;
        let number = queues.last_number;
        let member = Member {
            place: number,
            short: true,
            since: now,
        };
        if queues.members.insert(key, member).is_none() {
            LISTED.fetch_add(1, Ordering::Relaxed);
        }
        let item = item();
        queues.short.push_front(Place { key, number, item });
    }

    fn leave(&self, key: usize) {
        self.lock().remove(key);
    }

    /// Let items look in turn until the allowance is spent, none twice. `look` returns how many
    /// bytes it read and whether it found a change, or `None` to drop the item.
    pub(super) fn pass(&self, now: Instant, mut look: impl FnMut(&T) -> Option<(u64, bool)>) {
        let (short, long, floor) = {
            let mut queues = self.lock();
            if let Some(before) = queues.refilled.replace(now) {
                let earned =
                    now.saturating_duration_since(before).as_secs_f64() * BYTES_PER_SECOND as f64;
                queues.allowance = queues
                    .allowance
                    .saturating_add(earned as i64)
                    .min(PASS_BYTES);
            }
            let long = queues.long.len();
            let floor = if long == 0 { 0 } else { queues.allowance / 2 };
            (queues.short.len(), long, floor)
        };
        for (from_short, count, floor) in [(true, short, floor), (false, long, 0)] {
            for _ in 0..count {
                let place = {
                    let mut queues = self.lock();
                    if queues.allowance <= floor {
                        break;
                    }
                    let queue = if from_short {
                        &mut queues.short
                    } else {
                        &mut queues.long
                    };
                    let Some(place) = queue.pop_front() else {
                        break;
                    };
                    if !queues.counts(&place) {
                        continue;
                    }
                    place
                };
                let seen = look(&place.item);
                self.put_back(place, seen, now);
            }
        }
    }

    fn put_back(&self, place: Place<T>, seen: Option<(u64, bool)>, now: Instant) {
        let mut queues = self.lock();
        if let Some((bytes, _)) = seen {
            HASHED_BYTES.fetch_add(bytes, Ordering::Relaxed);
            let cost = i64::try_from(bytes.max(LOOK_BYTES)).unwrap_or(i64::MAX);
            queues.allowance = queues.allowance.saturating_sub(cost);
        }
        // It left, or was given another place, while it looked.
        if !queues.counts(&place) {
            return;
        }
        let Some((_, changed)) = seen else {
            queues.remove(place.key);
            return;
        };
        let Some(member) = queues.members.get_mut(&place.key) else {
            return;
        };
        if changed {
            member.short = true;
            member.since = now;
        } else if now.saturating_duration_since(member.since) >= FRESH {
            member.short = false;
        }
        if member.short {
            queues.short.push_back(place);
        } else {
            queues.long.push_back(place);
        }
    }

    /// Move every item of the short queue to the long one, as if its time there were over.
    #[cfg(test)]
    pub(super) fn expire_all(&self) {
        let mut queues = self.lock();
        while let Some(place) = queues.short.pop_front() {
            if !queues.counts(&place) {
                continue;
            }
            if let Some(member) = queues.members.get_mut(&place.key) {
                member.short = false;
            }
            queues.long.push_back(place);
        }
    }

    /// How many items are in the short queue and in the long one.
    #[cfg(test)]
    pub(super) fn lengths(&self) -> (usize, usize) {
        let queues = self.lock();
        let count = |queue: &VecDeque<Place<T>>| queue.iter().filter(|p| queues.counts(p)).count();
        (count(&queues.short), count(&queues.long))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn join(turns: &Turns<char>, item: char, now: Instant) {
        turns.join(item as usize, || item, now, || true);
    }

    #[test]
    fn what_a_pass_does_not_reach_is_carried_over() {
        let start = Instant::now();
        let turns = Turns::default();
        for item in ['d', 'c', 'b', 'a'] {
            join(&turns, item, start);
        }
        // Each look reads as much as one pass may.
        let mut seen = Vec::new();
        let mut look = |item: &char| {
            seen.push(*item);
            Some((PASS_BYTES as u64, false))
        };
        turns.pass(start, &mut look);
        turns.pass(start, &mut look);
        for second in 1..4 {
            turns.pass(start + Duration::from_secs(second), &mut look);
        }
        assert_eq!(seen, ['a', 'b', 'c', 'd']);
    }

    #[test]
    fn a_change_brings_an_old_item_back_to_the_short_queue() {
        let start = Instant::now();
        let turns = Turns::default();
        join(&turns, 'a', start);
        let later = start + FRESH + Duration::from_secs(1);
        turns.pass(later, |_| Some((0, false)));
        assert_eq!(turns.lengths(), (0, 1));
        turns.pass(later, |_| Some((0, true)));
        assert_eq!(turns.lengths(), (1, 0));
        turns.pass(later, |_| None);
        assert_eq!(turns.lengths(), (0, 0));
    }

    #[test]
    fn an_item_listed_again_has_one_place_however_it_got_there() {
        let start = Instant::now();
        let turns = Turns::default();
        join(&turns, 'a', start);
        join(&turns, 'b', start);
        turns.expire_all();
        join(&turns, 'a', start);
        join(&turns, 'a', start);
        let mut seen = Vec::new();
        for second in 0..3 {
            turns.pass(start + Duration::from_secs(second), |item| {
                seen.push(*item);
                Some((0, false))
            });
        }
        assert_eq!(seen, ['a', 'b', 'a', 'b', 'a', 'b']);
        assert_eq!(turns.lengths(), (1, 1));

        turns.leave('a' as usize);
        assert_eq!(turns.lengths(), (0, 1));
        join(&turns, 'a', start);
        assert_eq!(turns.lengths(), (1, 1));
    }

    #[test]
    fn what_happens_during_a_look_is_kept() {
        let start = Instant::now();
        let turns = Turns::default();
        join(&turns, 'a', start);
        turns.expire_all();
        // Sent while it looks in the long queue: it moves to the short one, once.
        turns.pass(start, |_| {
            join(&turns, 'a', start);
            Some((0, false))
        });
        assert_eq!(turns.lengths(), (1, 0));
        // Sent while the look that would end its time in the short queue runs.
        let later = start + FRESH + Duration::from_secs(1);
        turns.pass(later, |_| {
            join(&turns, 'a', later);
            Some((0, false))
        });
        assert_eq!(turns.lengths(), (1, 0));
        // Taken off while it looks.
        turns.pass(later, |_| {
            turns.leave('a' as usize);
            Some((0, false))
        });
        assert_eq!(turns.lengths(), (0, 0));
    }

    #[test]
    fn an_item_that_is_not_wanted_is_not_listed() {
        let turns = Turns::default();
        turns.join(1, || 'a', Instant::now(), || false);
        assert_eq!(turns.lengths(), (0, 0));
    }
}
