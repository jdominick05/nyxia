//! The textures that are compared with what was sent of them, turn by turn.
//!
//! A pass starts no look once it has read its bytes, and what it does not reach waits for the
//! next one. A texture that joined, was sent or was found changed within the last minute takes
//! its turn from a shorter queue, which gets half of each pass; one that was just sent goes to
//! the front of it, so that the rest of a level still being filled follows soon.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use super::xbox_texture::{XboxTextureGuestBacking, arriving_counts};

/// Guest bytes hashed per second, at most. About 7 MiB a frame at 9 frames a second.
const BYTES_PER_SECOND: u64 = 64 * 1024 * 1024;
/// The most one pass reads, apart from the last texture it starts.
const PASS_BYTES: i64 = 8 * 1024 * 1024;
/// What a look costs at least, so that a pass over textures with nothing to hash ends too.
const LOOK_BYTES: u64 = 4 * 1024;
const FRESH: Duration = Duration::from_secs(60);

static WATCHED: AtomicU64 = AtomicU64::new(0);
static HASHED_BYTES: AtomicU64 = AtomicU64::new(0);

/// Levels whose content arrived in parts or changed after it was sent, for the process.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArrivingLevelCounters {
    /// Levels sent before all of their guest memory was there.
    pub sent_in_part: u64,
    /// Those of them sent whole later.
    pub completed: u64,
    /// Sends of a level because its bytes had changed since it was last sent.
    pub sent_again: u64,
    /// Textures compared again in turn now.
    pub watched_textures: u64,
    /// Guest bytes hashed for those turns.
    pub watched_hashed_bytes: u64,
}

pub fn snapshot_arriving_levels() -> ArrivingLevelCounters {
    let (sent_in_part, completed, sent_again) = arriving_counts();
    ArrivingLevelCounters {
        sent_in_part,
        completed,
        sent_again,
        watched_textures: WATCHED.load(Ordering::Relaxed),
        watched_hashed_bytes: HASHED_BYTES.load(Ordering::Relaxed),
    }
}

/// Where one item stands.
#[derive(Default)]
pub(crate) struct State {
    /// Set from a send until the item goes back to the long queue.
    ahead: AtomicBool,
    /// The item's place in the long queue is void once this has moved on.
    generation: AtomicU32,
}

/// The textures that joined or were sent since the last pass. Taken after the lock of a
/// texture's state, and held for no other.
pub(crate) type Sends = Arc<Mutex<Vec<(Weak<XboxTextureGuestBacking>, Arc<State>)>>>;

/// What a watched texture keeps to announce its sends.
pub(crate) struct Watch {
    texture: Weak<XboxTextureGuestBacking>,
    sends: Sends,
    state: Arc<State>,
    sent: AtomicBool,
}

impl Watch {
    pub(crate) fn new(texture: Weak<XboxTextureGuestBacking>, sends: Sends) -> Self {
        Self {
            texture,
            sends,
            state: Arc::default(),
            sent: AtomicBool::new(false),
        }
    }

    pub(crate) fn announce(&self) {
        self.sent.store(true, Ordering::Release);
        if !self.state.ahead.swap(true, Ordering::AcqRel) {
            self.sends
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push((self.texture.clone(), Arc::clone(&self.state)));
        }
    }

    pub(crate) fn take_send(&self) -> bool {
        self.sent.swap(false, Ordering::AcqRel)
    }
}

/// A texture was put on the list.
pub(crate) fn count_watched() {
    WATCHED.fetch_add(1, Ordering::Relaxed);
}

struct Place<T> {
    item: T,
    state: Arc<State>,
    generation: u32,
    since: Instant,
}

/// Items taking turns under a byte rate.
pub(super) struct Turns<T> {
    fresh: VecDeque<Place<T>>,
    rest: VecDeque<Place<T>>,
    /// Bytes that may be read now. Negative after a large item: the next passes pay for it.
    allowance: i64,
    refilled: Option<Instant>,
}

impl<T> Default for Turns<T> {
    fn default() -> Self {
        Self {
            fresh: VecDeque::new(),
            rest: VecDeque::new(),
            allowance: PASS_BYTES,
            refilled: None,
        }
    }
}

impl<T> Turns<T> {
    /// Put `item` at the front of the short queue. What it had in the long one is void.
    pub(super) fn add(&mut self, item: T, state: Arc<State>, now: Instant) {
        let generation = state
            .generation
            .fetch_add(1, Ordering::AcqRel)
            .wrapping_add(1);
        state.ahead.store(true, Ordering::Release);
        self.fresh.push_front(Place {
            item,
            state,
            generation,
            since: now,
        });
    }

    /// Let items look in turn until the allowance is spent, none twice. `look` returns how many
    /// bytes it read and whether it found a change or was sent, or `None` to drop the item.
    pub(super) fn pass(&mut self, now: Instant, mut look: impl FnMut(&T) -> Option<(u64, bool)>) {
        if let Some(before) = self.refilled.replace(now) {
            let earned =
                now.saturating_duration_since(before).as_secs_f64() * BYTES_PER_SECOND as f64;
            self.allowance = self.allowance.saturating_add(earned as i64).min(PASS_BYTES);
        }
        let rest = self.rest.len();
        let floor = if rest == 0 { 0 } else { self.allowance / 2 };
        let mut turn = |item: &T, allowance: &mut i64| {
            let Some((bytes, news)) = look(item) else {
                WATCHED.fetch_sub(1, Ordering::Relaxed);
                return None;
            };
            HASHED_BYTES.fetch_add(bytes, Ordering::Relaxed);
            let cost = i64::try_from(bytes.max(LOOK_BYTES)).unwrap_or(i64::MAX);
            *allowance = allowance.saturating_sub(cost);
            Some(news)
        };
        for _ in 0..self.fresh.len() {
            if self.allowance <= floor {
                break;
            }
            let Some(mut place) = self.fresh.pop_front() else {
                break;
            };
            match turn(&place.item, &mut self.allowance) {
                Some(true) => {
                    place.since = now;
                    self.fresh.push_back(place);
                }
                Some(false) if now.saturating_duration_since(place.since) < FRESH => {
                    self.fresh.push_back(place);
                }
                Some(false) => {
                    place.state.ahead.store(false, Ordering::Release);
                    self.rest.push_back(place);
                }
                None => {}
            }
        }
        for _ in 0..rest {
            if self.allowance <= 0 {
                break;
            }
            let Some(mut place) = self.rest.pop_front() else {
                break;
            };
            if place.generation != place.state.generation.load(Ordering::Acquire) {
                continue;
            }
            match turn(&place.item, &mut self.allowance) {
                Some(true) => {
                    place.state.ahead.store(true, Ordering::Release);
                    place.since = now;
                    self.fresh.push_back(place);
                }
                Some(false) => self.rest.push_back(place),
                None => {}
            }
        }
    }

    #[cfg(test)]
    pub(super) fn expire_all(&mut self) {
        while let Some(place) = self.fresh.pop_front() {
            place.state.ahead.store(false, Ordering::Release);
            self.rest.push_back(place);
        }
    }

    #[cfg(test)]
    pub(super) fn lengths(&self) -> (usize, usize) {
        (self.fresh.len(), self.rest.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn join<T>(turns: &mut Turns<T>, item: T, now: Instant) -> Arc<State> {
        let state = Arc::<State>::default();
        turns.add(item, Arc::clone(&state), now);
        state
    }

    #[test]
    fn what_a_pass_does_not_reach_is_carried_over() {
        let start = Instant::now();
        let mut turns = Turns::default();
        for item in (0..4).rev() {
            join(&mut turns, item, start);
        }
        // Each look reads as much as one pass may.
        let mut seen = Vec::new();
        let mut look = |item: &i32| {
            seen.push(*item);
            Some((PASS_BYTES as u64, false))
        };
        turns.pass(start, &mut look);
        turns.pass(start, &mut look);
        for second in 1..4 {
            turns.pass(start + Duration::from_secs(second), &mut look);
        }
        assert_eq!(seen, [0, 1, 2, 3]);
    }

    #[test]
    fn a_change_brings_an_old_item_back_to_the_short_queue() {
        let start = Instant::now();
        let mut turns = Turns::default();
        join(&mut turns, 'a', start);
        let later = start + FRESH + Duration::from_secs(1);
        turns.pass(later, |_| Some((0, false)));
        assert_eq!(turns.lengths(), (0, 1));
        turns.pass(later, |_| Some((0, true)));
        assert_eq!(turns.lengths(), (1, 0));
        turns.pass(later, |_| None);
        assert_eq!(turns.lengths(), (0, 0));
    }

    #[test]
    fn an_item_that_was_sent_goes_ahead_of_all_the_others_and_stands_in_one_place() {
        let start = Instant::now();
        let mut turns = Turns::default();
        let old = join(&mut turns, 'a', start);
        join(&mut turns, 'b', start);
        turns.expire_all();
        turns.add('a', old, start);
        let mut seen = Vec::new();
        // Room for one look.
        turns.pass(start, |item| {
            seen.push(*item);
            Some((PASS_BYTES as u64, false))
        });
        assert_eq!(seen, ['a']);
        turns.expire_all();
        for second in 1..4 {
            turns.pass(start + Duration::from_secs(second), |item| {
                seen.push(*item);
                Some((0, false))
            });
        }
        // The place 'a' had in the long queue is gone.
        assert_eq!(turns.lengths(), (0, 2));
        assert_eq!(seen.iter().filter(|&&item| item == 'b').count(), 3);
    }
}
