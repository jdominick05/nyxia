//! The textures whose levels may still be arriving, compared again in turn.
//!
//! A level is sent with whatever its guest memory holds; what arrives later gives no notice. So
//! each tiled texture the title only reads stands on one list and is compared again in turn, at
//! [`BYTES_PER_SECOND`] guest bytes a second. A texture leaves it while no descriptor refers to it
//! (see the idle sweep, and `placed_refs` for the placed ones). One that was just listed,
//! sent or found changed is in the short queue for [`FRESH`]. Each queue has its own half of the
//! rate, and all of it while the other is empty, so neither can hold up the other.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};
use std::time::{Duration, Instant};

use super::placed_refs::left_placed;
use super::xbox_texture::{XboxTextureGuestBacking, arriving_counts};

/// Guest bytes all textures together are hashed at, per second.
const BYTES_PER_SECOND: u64 = 64 << 20;
/// Bytes after which one submission starts no further look, half of them for each queue. A look
/// under way finishes its texture, so a submission hashes at most this and a texture more in each.
const PASS_BYTES: i64 = 8 << 20;
/// What a queue can have saved up.
const QUEUE_BYTES: i64 = PASS_BYTES / 2;
/// What a look costs at least, for reading the page table.
const LOOK_BYTES: u64 = 4 << 10;
/// The most a presented frame earns, however long it takes. The rate is by wall time, so without
/// this a slow frame reads more and is the slower for it.
const FRAME_BYTES: i64 = 4 << 20;
/// Without a new frame for this long nothing is being presented, and the rate alone limits.
const NO_FRAME: Duration = Duration::from_secs(2);
/// How long a texture stays in the short queue after it was listed, sent or found changed.
const FRESH: Duration = Duration::from_secs(60);

static PRESENTED: AtomicU64 = AtomicU64::new(0);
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
    /// Textures the idle sweep found referred to again, with no lookup in between.
    pub found_referred: u64,
    /// Times a placed texture was left alone because no descriptor referred to it.
    pub left_unreferred_placed: u64,
    /// Textures on the list now.
    pub watched_textures: u64,
    /// Guest bytes hashed for the turns.
    pub watched_hashed_bytes: u64,
    /// Guest bytes of textures hashed otherwise, under no budget of the list: checks for changes,
    /// and the hash of what is sent.
    pub hashed_outside_turns_bytes: u64,
}

/// A frame of the title was presented.
pub(crate) fn on_present() {
    PRESENTED.fetch_add(1, Ordering::Relaxed);
}

/// The frames presented so far, for [`Turns::pass`].
pub(super) fn presented_frames() -> u64 {
    PRESENTED.load(Ordering::Relaxed)
}

pub fn snapshot_arriving_levels() -> ArrivingLevelCounters {
    ArrivingLevelCounters {
        left_unreferred_placed: left_placed(),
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

struct Queue<T> {
    places: VecDeque<Place<T>>,
    /// Bytes that may be read now. Negative after a large item: the next passes pay for it.
    allowance: i64,
}

impl<T> Default for Queue<T> {
    fn default() -> Self {
        Self {
            places: VecDeque::new(),
            allowance: QUEUE_BYTES,
        }
    }
}

struct Queues<T> {
    members: HashMap<usize, Member>,
    /// How many of the members are in the short queue.
    short_members: usize,
    short: Queue<T>,
    long: Queue<T>,
    last_number: u64,
    refilled: Option<Instant>,
    /// The last frame seen, when it was first seen, and what it may still earn.
    frame: u64,
    frame_began: Option<Instant>,
    frame_left: i64,
}

impl<T> Queues<T> {
    fn counts(&self, place: &Place<T>) -> bool {
        self.members
            .get(&place.key)
            .is_some_and(|member| member.place == place.number)
    }

    fn remove(&mut self, key: usize) {
        if let Some(member) = self.members.remove(&key) {
            self.short_members -= usize::from(member.short);
            LISTED.fetch_sub(1, Ordering::Relaxed);
        }
    }

    fn queue(&mut self, short: bool) -> &mut Queue<T> {
        if short {
            &mut self.short
        } else {
            &mut self.long
        }
    }

    /// Give each queue what it earned since the last pass, `frame` frames having been presented.
    fn refill(&mut self, now: Instant, frame: u64) {
        if frame != self.frame {
            self.frame = frame;
            self.frame_began = Some(now);
            self.frame_left = FRAME_BYTES;
        }
        let Some(before) = self.refilled.replace(now) else {
            return;
        };
        let earned = now.saturating_duration_since(before).as_secs_f64() * BYTES_PER_SECOND as f64;
        let mut earned = earned as i64;
        if self
            .frame_began
            .is_some_and(|began| now.saturating_duration_since(began) < NO_FRAME)
        {
            earned = earned.min(self.frame_left);
            self.frame_left -= earned;
        }
        let (short, long) = match (self.short_members, self.members.len() - self.short_members) {
            // With nothing listed, both pay off what they owe.
            (0, 0) => (earned, earned),
            (0, _) => (0, earned),
            (_, 0) => (earned, 0),
            _ => (earned / 2, earned - earned / 2),
        };
        let take = |queue: &mut Queue<T>, earned: i64| {
            let allowance = queue.allowance.saturating_add(earned);
            queue.allowance = allowance.min(QUEUE_BYTES);
            allowance.saturating_sub(queue.allowance)
        };
        let over_short = take(&mut self.short, short);
        let over_long = take(&mut self.long, long);
        // What a full queue cannot take pays off what the other one owes.
        for (queue, over) in [(&mut self.short, over_long), (&mut self.long, over_short)] {
            if queue.allowance < 0 {
                queue.allowance = queue.allowance.saturating_add(over).min(0);
            }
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
                short_members: 0,
                short: Queue::default(),
                long: Queue::default(),
                last_number: 0,
                refilled: None,
                frame: 0,
                frame_began: None,
                frame_left: 0,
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
        // One that was in the long queue was not counted as short.
        if queues.members.insert(key, member).is_none() {
            LISTED.fetch_add(1, Ordering::Relaxed);
        }
        queues.short_members += 1;
        let item = item();
        queues.short.places.push_front(Place { key, number, item });
    }

    fn leave(&self, key: usize) {
        self.lock().remove(key);
    }

    /// Let items look in turn until their queue's allowance is spent, none twice. `look` returns how many
    /// bytes it read and whether it found a change, or `None` to drop the item.
    pub(super) fn pass(
        &self,
        now: Instant,
        frame: u64,
        mut look: impl FnMut(&T) -> Option<(u64, bool)>,
    ) {
        let (short, long) = {
            let mut queues = self.lock();
            queues.refill(now, frame);
            (queues.short.places.len(), queues.long.places.len())
        };
        for (from_short, count) in [(true, short), (false, long)] {
            for _ in 0..count {
                let place = {
                    let mut queues = self.lock();
                    let queue = queues.queue(from_short);
                    if queue.allowance <= 0 {
                        break;
                    }
                    let Some(place) = queue.places.pop_front() else {
                        break;
                    };
                    if !queues.counts(&place) {
                        continue;
                    }
                    place
                };
                let seen = look(&place.item);
                self.put_back(place, from_short, seen, now);
            }
        }
    }

    fn put_back(&self, place: Place<T>, from_short: bool, seen: Option<(u64, bool)>, now: Instant) {
        let mut queues = self.lock();
        if let Some((bytes, _)) = seen {
            HASHED_BYTES.fetch_add(bytes, Ordering::Relaxed);
            let cost = i64::try_from(bytes.max(LOOK_BYTES)).unwrap_or(i64::MAX);
            let queue = queues.queue(from_short);
            queue.allowance = queue.allowance.saturating_sub(cost);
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
        let was_short = member.short;
        if changed {
            member.short = true;
            member.since = now;
        } else if now.saturating_duration_since(member.since) >= FRESH {
            member.short = false;
        }
        let short = member.short;
        queues.short_members = queues.short_members + usize::from(short) - usize::from(was_short);
        queues.queue(short).places.push_back(place);
    }

    /// Move every item of the short queue to the long one, as if its time there were over.
    #[cfg(test)]
    pub(super) fn expire_all(&self) {
        let mut queues = self.lock();
        while let Some(place) = queues.short.places.pop_front() {
            if !queues.counts(&place) {
                continue;
            }
            if let Some(member) = queues.members.get_mut(&place.key) {
                member.short = false;
                queues.short_members -= 1;
            }
            queues.long.places.push_back(place);
        }
    }

    /// How many items are in the short queue and in the long one.
    #[cfg(test)]
    pub(super) fn lengths(&self) -> (usize, usize) {
        let queues = self.lock();
        let count = |queue: &Queue<T>| queue.places.iter().filter(|p| queues.counts(p)).count();
        let lengths = (count(&queues.short), count(&queues.long));
        assert_eq!(queues.short_members, lengths.0);
        lengths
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
        turns.pass(start, 0, &mut look);
        turns.pass(start, 0, &mut look);
        for second in 1..4 {
            turns.pass(start + Duration::from_secs(second), 0, &mut look);
        }
        assert_eq!(seen, ['a', 'b', 'c', 'd']);
    }

    #[test]
    fn a_short_queue_that_always_has_work_does_not_hold_up_the_long_one() {
        let start = Instant::now();
        let turns = Turns::default();
        for item in ['w', 'x', 'y', 'z'] {
            join(&turns, item, start);
        }
        turns.expire_all();
        join(&turns, 'a', start);
        let mut seen = std::collections::HashSet::new();
        // A submission every 8 ms for a second. 'a' is large and changes all the time; the
        // others are 16 MiB together, half a second's worth of the long queue's half.
        for step in 1..=125 {
            turns.pass(start + Duration::from_millis(8 * step), 0, |item| {
                if *item == 'a' {
                    Some((2 << 20, true))
                } else {
                    seen.insert(*item);
                    Some((4 << 20, false))
                }
            });
        }
        assert_eq!(seen.len(), 4);
    }

    #[test]
    fn what_a_look_read_too_much_is_paid_off_while_nothing_is_listed() {
        let start = Instant::now();
        let turns = Turns::default();
        join(&turns, 'a', start);
        turns.pass(start, 0, |_| Some((5 * PASS_BYTES as u64, false)));
        turns.leave('a' as usize);
        let later = start + Duration::from_secs(1);
        turns.pass(later, 0, |_| None);
        join(&turns, 'b', later);
        let mut seen = false;
        turns.pass(later, 0, |_| {
            seen = true;
            Some((0, false))
        });
        assert!(seen);
    }

    #[test]
    fn what_a_full_queue_cannot_take_pays_off_the_other() {
        let start = Instant::now();
        let turns = Turns::default();
        join(&turns, 'a', start);
        turns.expire_all();
        join(&turns, 'b', start);
        // 'a' leaves the long queue 48 MiB in debt. A second earns each queue 32 MiB.
        turns.pass(start, 0, |item| {
            Some((if *item == 'a' { 52 << 20 } else { 0 }, false))
        });
        let second = start + Duration::from_secs(1);
        let mut seen = Vec::new();
        let mut look = |item: &char| {
            seen.push(*item);
            Some((0, false))
        };
        turns.pass(second, 0, &mut look);
        turns.pass(second + Duration::from_millis(1), 0, &mut look);
        // What the short queue could not take paid the debt off, and no more than that.
        assert_eq!(seen, ['b', 'b', 'a']);
    }

    #[test]
    fn a_present_of_the_title_is_a_frame_to_the_turns() {
        let before = presented_frames();
        crate::trace::record_presented_frame();
        assert!(presented_frames() > before);
    }

    #[test]
    fn a_presented_frame_earns_no_more_however_many_passes_it_takes() {
        let start = Instant::now();
        let turns = Turns::default();
        join(&turns, 'a', start);
        // A pass every 10 ms, each look reading 1 MiB. The rate alone allows 0.64 MiB a pass.
        let passes = |steps: std::ops::Range<u64>, frame: u64| {
            let mut looks = 0;
            for step in steps {
                turns.pass(start + Duration::from_millis(10 * step), frame, |_| {
                    looks += 1;
                    Some((1 << 20, false))
                });
            }
            looks
        };
        // What the queue held at the start, and one frame's worth.
        assert_eq!(passes(0..100, 1), 8);
        assert_eq!(passes(100..150, 2), 4);
        // Nothing presented for long: the rate alone limits again.
        assert!(passes(300..400, 2) > 32);
    }

    #[test]
    fn a_change_brings_an_old_item_back_to_the_short_queue() {
        let start = Instant::now();
        let turns = Turns::default();
        join(&turns, 'a', start);
        let later = start + FRESH + Duration::from_secs(1);
        turns.pass(later, 0, |_| Some((0, false)));
        assert_eq!(turns.lengths(), (0, 1));
        turns.pass(later, 0, |_| Some((0, true)));
        assert_eq!(turns.lengths(), (1, 0));
        turns.pass(later, 0, |_| None);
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
            turns.pass(start + Duration::from_secs(second), 0, |item| {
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
        turns.pass(start, 0, |_| {
            join(&turns, 'a', start);
            Some((0, false))
        });
        assert_eq!(turns.lengths(), (1, 0));
        // Sent while the look that would end its time in the short queue runs.
        let later = start + FRESH + Duration::from_secs(1);
        turns.pass(later, 0, |_| {
            join(&turns, 'a', later);
            Some((0, false))
        });
        assert_eq!(turns.lengths(), (1, 0));
        // Taken off while it looks.
        turns.pass(later, 0, |_| {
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
