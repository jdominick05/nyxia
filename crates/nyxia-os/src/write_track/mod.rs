//! Learning which pages of a range were written without reading them: the pages are made read
//! only, and the first write to each lifts its protection and is noted.
//!
//! Protection only sees a store that goes through the protected pages. Every other way to change
//! them is told here:
//!
//! - the host kernel, which fails a call instead of faulting: [`host_write`];
//! - a device that was handed the memory, which never faults: [`device_access`];
//! - a mapping, a protection or a commit state about to change: `mapping_change`;
//! - a second mapping of the same memory: `view_mapped` and `section_written`.
//!
//! A page whose writes cannot all be seen is reported by every [`TrackedWrites::take`], as is
//! everything where the host has no way to do any of this. Once the cause has gone (the second
//! view unmapped, the last import destroyed) the next take reports the page once more and
//! watches it again.
//!
//! Nothing is kept unless [`ENV`] asks for it: every hook returns at once, without a lock.

// Only the Windows backend calls the hooks so far.
#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

#[cfg(windows)]
use crate::windows::write_fault as platform;

#[cfg(not(windows))]
mod platform {
    pub(crate) const SUPPORTED: bool = false;

    pub(crate) fn page_size() -> usize {
        4096
    }

    pub(crate) fn install_handler() -> bool {
        false
    }

    pub(crate) fn set_writable(_addr: usize, _len: usize, _writable: bool) -> bool {
        false
    }

    pub(crate) fn is_read_write(_addr: usize, _len: usize) -> bool {
        false
    }
}

mod cover;
#[cfg(all(test, windows))]
mod tests;

pub use cover::{Cover, DeviceUse};

/// The size of one section view, and the most one protection call covers.
const CHUNK: usize = crate::ALLOCATION_GRANULARITY;
/// Ranges that can be tracked at once.
const MAX_RANGES: usize = 8;
/// A page written before this many calls of `take` in a row is left unprotected.
const HOT_AFTER: u8 = 8;
/// Every this many calls of `take`, unprotected pages are protected again, to see whether they
/// are still written so often.
const COOL_EVERY: u64 = 64;

/// Writes are noted only where this environment variable is `check` or `on`.
pub const ENV: &str = "NYXIA_DESC_WRITE_TRACKING";

static ENABLED_BY_CALL: AtomicBool = AtomicBool::new(false);

/// Note writes although [`ENV`] does not ask. Call it before the memory to be tracked is mapped:
/// what was mapped or handed to a device earlier is not known.
pub fn enable() {
    ENABLED_BY_CALL.store(true, Ordering::Relaxed);
}

fn enabled() -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    ENABLED_BY_CALL.load(Ordering::Relaxed)
        || *ASKED.get_or_init(|| matches!(std::env::var(ENV).as_deref(), Ok("check" | "on")))
}

/// Whether any hook has kept anything since the program began.
#[doc(hidden)]
#[must_use]
pub fn noted_anything() -> bool {
    lock().is_some()
}

/// Starts noting the writes to a range.
pub trait WriteTracker: Send + Sync {
    /// Note the writes to `[addr, addr + len)`, which is committed, readable and writable.
    /// `None` when that cannot be done, and the caller reads the whole range as before.
    fn track(&self, addr: usize, len: usize) -> Option<Box<dyn TrackedWrites>>;
}

/// A range whose writes are noted until this drops.
pub trait TrackedWrites: Send + Sync {
    /// The byte ranges, counted from the start of the tracked range, that may have been written
    /// since the last call. Writes made from now on are reported by the next one, so read the
    /// ranges after this returns. `None` once tracking is lost: read everything.
    fn take(&self) -> Option<Taken>;

    /// What the next [`Self::take`] would report, leaving it to be reported.
    fn peek(&self) -> Option<Vec<Range<usize>>>;

    /// Return `true` when `[start, start + len)` is entirely watched and has no unconsumed
    /// writes, hot/excluded pages, or active host-write holds. Defaults to scanning [`Self::peek`].
    fn is_range_clean(&self, start: usize, len: usize) -> bool {
        if len == 0 {
            return true;
        }
        let Some(end) = start.checked_add(len) else {
            return false;
        };
        self.peek()
            .is_some_and(|ranges| !ranges.iter().any(|r| r.start < end && start < r.end))
    }

    /// Pages reported every time: those written too often to protect, and those whose writes
    /// cannot all be seen.
    fn unwatched_pages(&self) -> (usize, usize);

    /// Whole pages in the range: those watched and those not.
    fn pages(&self) -> usize {
        0
    }

    /// What keeps the pages that are never watched so, in runs from the start of the range.
    fn cover(&self) -> Vec<Cover> {
        Vec::new()
    }
}

/// What [`TrackedWrites::take`] found.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Taken {
    /// Byte ranges, counted from the start of the tracked range, to read.
    pub ranges: Vec<Range<usize>>,
    /// Pages a write was noted for since the last take. Pages left unprotected raise no fault
    /// and are not among them.
    pub written_pages: usize,
    /// Whole-page byte ranges, counted from the start of the tracked range, that are included in
    /// [`Self::ranges`] solely because of live [`DeviceUse::PlacedBuffer`] hold(s) (not mapped
    /// twice, not written, not cooled, not freshly freed, not hot, and not under a host write
    /// hold). Sub-page head/tail ranges are never included here.
    pub placed_buffer_only: Vec<Range<usize>>,
}

/// The tracker of a host that cannot note writes.
pub struct NoWriteTracking;

impl WriteTracker for NoWriteTracking {
    fn track(&self, _addr: usize, _len: usize) -> Option<Box<dyn TrackedWrites>> {
        None
    }
}

/// The tracker of this host, by what it can do.
#[must_use]
pub fn default_write_tracker() -> Arc<dyn WriteTracker> {
    if platform::SUPPORTED {
        Arc::new(PageTracker)
    } else {
        Arc::new(NoWriteTracking)
    }
}

/// What the fault handler reads of a tracked range. It takes no lock, so a range is published
/// and withdrawn through these alone.
struct Slot {
    /// First protected byte, or 0 while the slot holds no range.
    base: AtomicUsize,
    end: AtomicUsize,
    written: AtomicUsize,
    /// Handlers reading `written`.
    users: AtomicUsize,
    /// The last withdrawn range, for a fault raised just before it was withdrawn.
    old_base: AtomicUsize,
    old_end: AtomicUsize,
}

impl Slot {
    const fn new() -> Self {
        Self {
            base: AtomicUsize::new(0),
            end: AtomicUsize::new(0),
            written: AtomicUsize::new(0),
            users: AtomicUsize::new(0),
            old_base: AtomicUsize::new(0),
            old_end: AtomicUsize::new(0),
        }
    }
}

static SLOTS: [Slot; MAX_RANGES] = [const { Slot::new() }; MAX_RANGES];
static PUBLISHED: AtomicUsize = AtomicUsize::new(0);
static FAULTS: AtomicU64 = AtomicU64::new(0);

/// Writes that raised a fault since the program began.
#[must_use]
pub fn faults() -> u64 {
    FAULTS.load(Ordering::Relaxed)
}

/// Handle a write fault at `addr`. True when the write can be run again.
///
/// Runs inside the exception handler: no lock, no allocation, no thread local.
pub(crate) fn on_write_fault(addr: usize) -> bool {
    let page = platform::page_size();
    for slot in &SLOTS {
        slot.users.fetch_add(1, Ordering::SeqCst);
        let base = slot.base.load(Ordering::SeqCst);
        let mut handled = false;
        if base != 0 && addr >= base && addr < slot.end.load(Ordering::SeqCst) {
            let index = (addr - base) / page;
            // Unprotect first and note second: `take` clears the note first and protects
            // second, so no order of the two leaves a page writable and unnoted.
            if platform::set_writable(base + index * page, page, true) {
                let words = slot.written.load(Ordering::SeqCst) as *const AtomicU64;
                // SAFETY: `words` holds a bit for every page of `[base, end)` and lives until
                // the slot is withdrawn, which waits for `users` to drop to zero.
                unsafe { &*words.add(index / 64) }.fetch_or(1 << (index % 64), Ordering::SeqCst);
                handled = true;
            }
        }
        slot.users.fetch_sub(1, Ordering::SeqCst);
        if handled {
            FAULTS.fetch_add(1, Ordering::Relaxed);
            return true;
        }
    }
    // Withdrawn since the fault was raised: the page is writable again.
    SLOTS.iter().any(|slot| {
        addr >= slot.old_base.load(Ordering::SeqCst) && addr < slot.old_end.load(Ordering::SeqCst)
    }) && platform::is_read_write(addr, 1)
}

/// The end of the tracked range holding `addr`, whose read-only pages are writable as far as
/// the program that owns them is concerned.
#[must_use]
pub fn tracked_until(addr: usize) -> Option<usize> {
    if PUBLISHED.load(Ordering::SeqCst) == 0 {
        return None;
    }
    SLOTS.iter().find_map(|slot| {
        let base = slot.base.load(Ordering::SeqCst);
        let end = slot.end.load(Ordering::SeqCst);
        (base != 0 && addr >= base && addr < end).then_some(end)
    })
}

/// Memory of a section: which one, and where in it.
type Backing = (usize, u64);

#[derive(Default)]
struct State {
    ranges: [Option<Tracked>; MAX_RANGES],
    /// Every section view, by its address.
    views: HashMap<usize, Backing>,
    /// How many views each piece of section memory has.
    mapped: HashMap<Backing, u32>,
    /// Section memory a device holds, and other memory it holds, by chunk address.
    device_backing: HashMap<Backing, Held>,
    device_chunks: BTreeMap<usize, Held>,
    /// Current [`DeviceUse`] for each live [`DeviceHold`], keyed by hold ID.
    device_hold_uses: HashMap<u64, DeviceUse>,
    holds: Vec<(u64, usize, usize)>,
    next_id: u64,
}

/// The holds a device has on one chunk.
#[derive(Clone, Copy, Debug)]
struct Held {
    count: u32,
    used_as: DeviceUse,
    /// Number of active holds on this chunk whose [`DeviceUse`] is [`DeviceUse::PlacedBuffer`].
    placed_buffer_count: u32,
}

impl Held {
    fn is_placed_buffer_only(&self) -> bool {
        self.count > 0 && self.placed_buffer_count == self.count
    }
}

#[derive(Clone, Copy, Debug)]
enum HeldChunk {
    Section(Backing),
    Other(usize),
}

struct Tracked {
    id: u64,
    /// A cause for leaving pages unwatched may have gone.
    recheck: bool,
    addr: usize,
    len: usize,
    /// The whole pages of the range.
    first: usize,
    pages: usize,
    written: Box<[AtomicU64]>,
    /// Pages that stay writable: written too often, and not watchable.
    hot: Vec<u64>,
    excluded: Vec<u64>,
    /// Calls of `take` in a row that found each page written, and the pages above zero.
    streak: Vec<u8>,
    recent: Vec<u64>,
    takes: u64,
    lost: bool,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn lock() -> MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|p| p.into_inner())
}

fn with_state<T>(run: impl FnOnce(&mut State) -> T) -> T {
    run(lock().get_or_insert_with(State::default))
}

/// Set the protection of `[addr, addr + len)`, one view's length at a time.
fn protect(addr: usize, len: usize, writable: bool) -> bool {
    let end = addr + len;
    let mut at = addr;
    while at < end {
        let part = (end - at).min(CHUNK - at % CHUNK);
        if !platform::set_writable(at, part, writable) {
            return false;
        }
        at += part;
    }
    true
}

fn chunks(addr: usize, len: usize) -> impl Iterator<Item = usize> {
    let end = addr.saturating_add(len);
    (addr / CHUNK * CHUNK..end).step_by(CHUNK)
}

fn bit(words: &[u64], index: usize) -> bool {
    words[index / 64] & (1 << (index % 64)) != 0
}

fn set(words: &mut [u64], index: usize) {
    words[index / 64] |= 1 << (index % 64);
}

fn bits(mut word: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        let index = word.trailing_zeros() as usize;
        word &= word.wrapping_sub(1);
        (index < 64).then_some(index)
    })
}

/// The runs of set bits below `count`.
fn runs(words: &[u64], count: usize) -> Vec<Range<usize>> {
    let mut found: Vec<Range<usize>> = Vec::new();
    for (word_index, word) in words.iter().enumerate() {
        for index in bits(*word) {
            let at = word_index * 64 + index;
            if at >= count {
                break;
            }
            match found.last_mut() {
                Some(run) if run.end == at => run.end += 1,
                _ => found.push(at..at + 1),
            }
        }
    }
    found
}

impl Tracked {
    fn page(&self) -> usize {
        platform::page_size()
    }

    fn end(&self) -> usize {
        self.first + self.pages * self.page()
    }

    /// The pages of the range that `[addr, addr + len)` touches.
    fn pages_of(&self, addr: usize, len: usize) -> Range<usize> {
        let from = addr.max(self.first);
        let to = addr.saturating_add(len).min(self.end());
        if to <= from {
            return 0..0;
        }
        (from - self.first) / self.page()..(to - self.first).div_ceil(self.page())
    }

    fn mark(&self, pages: Range<usize>) {
        for index in pages {
            self.written[index / 64].fetch_or(1 << (index % 64), Ordering::SeqCst);
        }
    }

    /// Stop watching these pages for good: they are writable and always reported.
    fn exclude(&mut self, pages: Range<usize>) {
        if pages.is_empty() {
            return;
        }
        let page = self.page();
        protect(
            self.first + pages.start * page,
            (pages.end - pages.start) * page,
            true,
        );
        for index in pages {
            set(&mut self.excluded, index);
        }
    }

    fn held(&self, holds: &[(u64, usize, usize)]) -> Vec<u64> {
        let mut held = vec![0; self.written.len()];
        for &(_, addr, len) in holds {
            for index in self.pages_of(addr, len) {
                set(&mut held, index);
            }
        }
        held
    }

    /// The byte ranges of `pages` from the start of the tracked range, with the parts of pages
    /// at its two ends, which are never protected.
    fn byte_ranges(&self, pages: &[u64]) -> Vec<Range<usize>> {
        let page = self.page();
        let head = self.first - self.addr;
        let mut found = Vec::new();
        if head > 0 {
            found.push(0..head);
        }
        found.extend(
            runs(pages, self.pages)
                .into_iter()
                .map(|run| head + run.start * page..head + run.end * page),
        );
        let tail = head + self.pages * page;
        if tail < self.len {
            found.push(tail..self.len);
        }
        found
    }

    /// The byte ranges of whole pages in `pages` from the start of the tracked range, excluding
    /// sub-page head/tail ranges.
    fn whole_page_byte_ranges(&self, pages: &[u64]) -> Vec<Range<usize>> {
        let page = self.page();
        let head = self.first - self.addr;
        runs(pages, self.pages)
            .into_iter()
            .map(|run| head + run.start * page..head + run.end * page)
            .collect()
    }

    /// The pages written since the last call, protected again.
    fn take(
        &mut self,
        holds: &[(u64, usize, usize)],
        freed: &[usize],
        pb_chunks: &[u64],
    ) -> Option<Taken> {
        if self.lost {
            return None;
        }
        self.takes += 1;
        let cool = self.takes % COOL_EVERY == 0;
        let held = self.held(holds);
        let mut report = vec![0; self.written.len()];
        let mut arm = vec![0; self.written.len()];
        let mut pb_only = if pb_chunks.is_empty() {
            Vec::new()
        } else {
            vec![0; self.written.len()]
        };
        let mut written_pages = 0;
        // Watched again: reported once more, and protected before the caller reads.
        let mut again = vec![0; self.written.len()];
        for &page in freed {
            self.excluded[page / 64] &= !(1 << (page % 64));
            set(&mut again, page);
        }
        for word in 0..self.written.len() {
            let written = self.written[word].swap(0, Ordering::SeqCst);
            written_pages += written.count_ones() as usize;
            let cooled = if cool {
                std::mem::take(&mut self.hot[word])
            } else {
                0
            };
            for index in bits(cooled) {
                self.streak[word * 64 + index] = HOT_AFTER - 2;
                self.recent[word] |= 1 << index;
            }
            report[word] =
                written | cooled | again[word] | self.hot[word] | self.excluded[word] | held[word];
            for index in bits(written & !self.hot[word] & !self.excluded[word]) {
                let streak = &mut self.streak[word * 64 + index];
                *streak += 1;
                self.recent[word] |= 1 << index;
                if *streak >= HOT_AFTER {
                    self.hot[word] |= 1 << index;
                }
            }
            for index in bits(self.recent[word] & !written & !cooled) {
                self.streak[word * 64 + index] = 0;
                self.recent[word] &= !(1 << index);
            }
            arm[word] = (written | cooled | again[word])
                & !self.hot[word]
                & !self.excluded[word]
                & !held[word];
            if !pb_only.is_empty() {
                pb_only[word] = self.excluded[word]
                    & pb_chunks[word]
                    & !written
                    & !cooled
                    & !again[word]
                    & !self.hot[word]
                    & !held[word];
            }
            // Held by a host write: seen as written by the next take, which protects it.
        }
        let page = self.page();
        for run in runs(&arm, self.pages) {
            if !protect(
                self.first + run.start * page,
                (run.end - run.start) * page,
                false,
            ) {
                return None;
            }
        }
        let placed_buffer_only = if pb_only.is_empty() {
            Vec::new()
        } else {
            self.whole_page_byte_ranges(&pb_only)
        };
        Some(Taken {
            ranges: self.byte_ranges(&report),
            written_pages,
            placed_buffer_only,
        })
    }

    fn peek(&self, holds: &[(u64, usize, usize)]) -> Option<Vec<Range<usize>>> {
        if self.lost {
            return None;
        }
        let held = self.held(holds);
        let report: Vec<u64> = (0..self.written.len())
            .map(|word| {
                self.written[word].load(Ordering::SeqCst)
                    | self.hot[word]
                    | self.excluded[word]
                    | held[word]
            })
            .collect();
        Some(self.byte_ranges(&report))
    }

    fn is_range_clean(&self, holds: &[(u64, usize, usize)], start: usize, len: usize) -> bool {
        if len == 0 {
            return true;
        }
        if self.lost {
            return false;
        }
        let Some(req_end) = start.checked_add(len) else {
            return false;
        };
        let head = self.first - self.addr;
        let tail = head + self.pages * self.page();
        if start < head || req_end > tail {
            return false;
        }
        let Some(abs_start) = self.addr.checked_add(start) else {
            return false;
        };
        let Some(abs_end) = abs_start.checked_add(len) else {
            return false;
        };
        if holds
            .iter()
            .any(|&(_, from, held)| from < abs_end && abs_start < from.saturating_add(held))
        {
            return false;
        }
        for page in self.pages_of(abs_start, len) {
            let word = page / 64;
            let mask = 1u64 << (page % 64);
            if self.written[word].load(Ordering::SeqCst) & mask != 0
                || self.hot[word] & mask != 0
                || self.excluded[word] & mask != 0
            {
                return false;
            }
        }
        true
    }
}

/// Make the slot's range unknown to the handler and wait for handlers reading it.
fn withdraw(index: usize) {
    let slot = &SLOTS[index];
    let base = slot.base.load(Ordering::SeqCst);
    if base == 0 {
        return;
    }
    slot.old_end
        .store(slot.end.load(Ordering::SeqCst), Ordering::SeqCst);
    slot.old_base.store(base, Ordering::SeqCst);
    slot.base.store(0, Ordering::SeqCst);
    while slot.users.load(Ordering::SeqCst) != 0 {
        std::hint::spin_loop();
    }
    PUBLISHED.fetch_sub(1, Ordering::SeqCst);
}

/// Give a range its protection back and stop tracking it.
fn lose(state: &mut State, index: usize) {
    if let Some(range) = state.ranges[index].as_mut()
        && !range.lost
    {
        let len = range.pages * platform::page_size();
        protect(range.first, len, true);
        range.lost = true;
        withdraw(index);
    }
}

fn overlapping(state: &State, addr: usize, len: usize) -> Vec<usize> {
    (0..MAX_RANGES)
        .filter(|&index| {
            state.ranges[index]
                .as_ref()
                .is_some_and(|range| !range.lost && !range.pages_of(addr, len).is_empty())
        })
        .collect()
}

/// Whether the memory at chunk `at` can change without a fault at `at`.
fn unwatchable(state: &State, at: usize) -> bool {
    match state.views.get(&at) {
        Some(backing) => {
            state.mapped.get(backing).is_some_and(|views| *views > 1)
                || state.device_backing.contains_key(backing)
        }
        None => state.device_chunks.contains_key(&at),
    }
}

/// Exclude from every range the pages of the chunks that `wanted` picks.
fn exclude_chunks(state: &mut State, wanted: impl Fn(&State, usize) -> bool) {
    for index in 0..MAX_RANGES {
        let Some(range) = state.ranges[index].as_ref().filter(|range| !range.lost) else {
            continue;
        };
        let picked: Vec<usize> = chunks(range.first, range.end() - range.first)
            .filter(|&at| wanted(state, at))
            .collect();
        if let Some(range) = state.ranges[index].as_mut() {
            for at in picked {
                range.exclude(range.pages_of(at, CHUNK));
            }
        }
    }
}

/// Note a new view of section memory: `[addr, addr + len)` shows `section` from `offset`.
pub(crate) fn view_mapped(addr: usize, len: usize, section: usize, offset: u64) {
    if !platform::SUPPORTED || !enabled() {
        return;
    }
    with_state(|state| {
        for at in chunks(addr, len) {
            let backing = (section, offset + (at - addr) as u64);
            state.views.insert(at, backing);
            let views = state.mapped.entry(backing).or_insert(0);
            *views += 1;
            if *views > 1 || state.device_backing.contains_key(&backing) {
                exclude_chunks(state, |state, at| state.views.get(&at) == Some(&backing));
            }
        }
    });
}

/// Note that the view at `[addr, addr + len)` is gone.
pub(crate) fn view_unmapped(addr: usize, len: usize) {
    if !platform::SUPPORTED || !enabled() {
        return;
    }
    with_state(|state| {
        for at in chunks(addr, len) {
            if let Some(backing) = state.views.remove(&at)
                && let Some(views) = state.mapped.get_mut(&backing)
            {
                *views -= 1;
                if *views == 0 {
                    state.mapped.remove(&backing);
                }
                recheck(state);
            }
        }
    });
}

/// Note that a section is destroyed, so that what was known of its memory is not taken for that
/// of a later one at the same address.
pub(crate) fn section_gone(section: usize) {
    if !platform::SUPPORTED || !enabled() {
        return;
    }
    with_state(|state| {
        state
            .device_backing
            .retain(|backing, _| backing.0 != section);
    });
}

/// Note that `[offset, offset + len)` of a section was written through a mapping of its own.
/// Call after the write.
pub(crate) fn section_written(section: usize, offset: u64, len: usize) {
    if PUBLISHED.load(Ordering::SeqCst) == 0 {
        return;
    }
    let end = offset.saturating_add(len as u64);
    with_state(|state| {
        for range in state.ranges.iter().flatten().filter(|range| !range.lost) {
            for at in chunks(range.first, range.end() - range.first) {
                if let Some(&(of, from)) = state.views.get(&at)
                    && of == section
                    && from < end
                    && offset < from + CHUNK as u64
                {
                    range.mark(range.pages_of(at, CHUNK));
                }
            }
        }
    });
}

/// Keeps a range from being protected while the host kernel writes it or its mapping changes.
#[must_use]
pub struct WriteHold(Option<u64>);

impl Drop for WriteHold {
    fn drop(&mut self) {
        let Some(id) = self.0 else {
            return;
        };
        with_state(|state| {
            let Some(at) = state.holds.iter().position(|hold| hold.0 == id) else {
                return;
            };
            let (_, addr, len) = state.holds.swap_remove(at);
            // Reported once more: a `take` since the hold began may have run before the write.
            for index in overlapping(state, addr, len) {
                if let Some(range) = state.ranges[index].as_ref() {
                    range.mark(range.pages_of(addr, len));
                }
            }
        });
    }
}

fn hold(state: &mut State, addr: usize, len: usize) -> WriteHold {
    state.next_id += 1;
    state.holds.push((state.next_id, addr, len));
    WriteHold(Some(state.next_id))
}

/// Call before the host kernel is asked to write `[addr, addr + len)` (a file read into it, for
/// one) and keep the result until the call has returned: the kernel fails on a protected page.
pub fn host_write(addr: usize, len: usize) -> WriteHold {
    if !platform::SUPPORTED || len == 0 || !enabled() {
        return WriteHold(None);
    }
    with_state(|state| {
        let page = platform::page_size();
        for index in overlapping(state, addr, len) {
            if let Some(range) = state.ranges[index].as_ref() {
                let pages = range.pages_of(addr, len);
                protect(
                    range.first + pages.start * page,
                    (pages.end - pages.start) * page,
                    true,
                );
                range.mark(pages);
            }
        }
        hold(state, addr, len)
    })
}

/// Call before the mapping, protection or commit state of `[addr, addr + len)` changes and keep
/// the result until it has: a tracked range there is given up.
pub(crate) fn mapping_change(addr: usize, len: usize) -> WriteHold {
    if !platform::SUPPORTED || len == 0 || !enabled() {
        return WriteHold(None);
    }
    with_state(|state| {
        for index in overlapping(state, addr, len) {
            lose(state, index);
        }
        hold(state, addr, len)
    })
}

/// A device's hold on memory: while it lasts, the pages are writable and read every time.
/// Dropping it gives them up to be watched again.
#[must_use]
#[derive(Debug, Default)]
pub struct DeviceHold {
    chunks: Vec<HeldChunk>,
    id: u64,
}

impl DeviceHold {
    /// Name what the device holds the memory as, for the cover line and exclusion classification.
    pub fn used_as(&self, used_as: DeviceUse) {
        if self.chunks.is_empty() {
            return;
        }
        with_state(|state| {
            let prev = state
                .device_hold_uses
                .insert(self.id, used_as)
                .unwrap_or(DeviceUse::Other);
            let was_pb = prev == DeviceUse::PlacedBuffer;
            let now_pb = used_as == DeviceUse::PlacedBuffer;
            for &chunk in &self.chunks {
                let held = match chunk {
                    HeldChunk::Section(backing) => state.device_backing.get_mut(&backing),
                    HeldChunk::Other(at) => state.device_chunks.get_mut(&at),
                };
                if let Some(held) = held {
                    held.used_as = used_as;
                    if now_pb && !was_pb {
                        held.placed_buffer_count += 1;
                    } else if was_pb && !now_pb {
                        held.placed_buffer_count = held.placed_buffer_count.saturating_sub(1);
                    }
                }
            }
        });
    }
}

impl Drop for DeviceHold {
    fn drop(&mut self) {
        if self.chunks.is_empty() {
            return;
        }
        with_state(|state| {
            let was_pb = state.device_hold_uses.remove(&self.id) == Some(DeviceUse::PlacedBuffer);
            for chunk in self.chunks.drain(..) {
                match chunk {
                    HeldChunk::Section(backing) => {
                        if let Some(held) = state.device_backing.get_mut(&backing) {
                            held.count -= 1;
                            if was_pb {
                                held.placed_buffer_count =
                                    held.placed_buffer_count.saturating_sub(1);
                            }
                            if held.count == 0 {
                                state.device_backing.remove(&backing);
                            }
                        }
                    }
                    HeldChunk::Other(at) => {
                        if let Some(held) = state.device_chunks.get_mut(&at) {
                            held.count -= 1;
                            if was_pb {
                                held.placed_buffer_count =
                                    held.placed_buffer_count.saturating_sub(1);
                            }
                            if held.count == 0 {
                                state.device_chunks.remove(&at);
                            }
                        }
                    }
                }
            }
            recheck(state);
        });
    }
}

fn recheck(state: &mut State) {
    for range in state.ranges.iter_mut().flatten() {
        range.recheck = true;
    }
}

/// Call before a device is handed `[addr, addr + len)` and keep the result for as long as the
/// device can reach it: its writes raise no fault, so these pages are read every time meanwhile.
pub fn device_hold(addr: usize, len: usize) -> DeviceHold {
    if !platform::SUPPORTED || len == 0 || !enabled() {
        return DeviceHold::default();
    }
    with_state(|state| {
        state.next_id += 1;
        let id = state.next_id;
        state.device_hold_uses.insert(id, DeviceUse::Other);
        let mut holds = Vec::new();
        for at in chunks(addr, len) {
            let (chunk, held) = match state.views.get(&at) {
                Some(&backing) => (
                    HeldChunk::Section(backing),
                    state.device_backing.entry(backing).or_insert(Held {
                        count: 0,
                        used_as: DeviceUse::Other,
                        placed_buffer_count: 0,
                    }),
                ),
                None => (
                    HeldChunk::Other(at),
                    state.device_chunks.entry(at).or_insert(Held {
                        count: 0,
                        used_as: DeviceUse::Other,
                        placed_buffer_count: 0,
                    }),
                ),
            };
            held.count += 1;
            holds.push(chunk);
        }
        exclude_chunks(state, |state, at| {
            state
                .views
                .get(&at)
                .is_some_and(|backing| state.device_backing.contains_key(backing))
                || state.device_chunks.contains_key(&at)
        });
        DeviceHold { chunks: holds, id }
    })
}

/// Note that a device was handed `[addr, addr + len)` for good: these pages are read every
/// time from now on.
pub fn device_access(addr: usize, len: usize) {
    device_access_as(addr, len, DeviceUse::Other);
}

/// [`device_access`], naming what the device holds the memory as.
pub fn device_access_as(addr: usize, len: usize, used_as: DeviceUse) {
    let mut hold = device_hold(addr, len);
    // A named use outlives an unnamed one.
    if used_as != DeviceUse::Other {
        hold.used_as(used_as);
    }
    if hold.id != 0 {
        with_state(|state| {
            state.device_hold_uses.remove(&hold.id);
        });
    }
    // Never given up.
    hold.chunks.clear();
}

/// Bitmap of excluded pages in `range` whose chunk is held solely by
/// [`DeviceUse::PlacedBuffer`] and is not mapped twice.
fn placed_buffer_only_chunks(state: &State, range: &Tracked) -> Vec<u64> {
    if range.excluded.iter().all(|&word| word == 0) {
        return Vec::new();
    }
    let mut mask = vec![0u64; range.excluded.len()];
    for at in chunks(range.first, range.end() - range.first) {
        if !cover::is_placed_buffer_only(state, at) {
            continue;
        }
        for index in range.pages_of(at, CHUNK) {
            if bit(&range.excluded, index) {
                set(&mut mask, index);
            }
        }
    }
    mask
}

/// The pages of range `index` that are excluded although nothing keeps them so any more.
fn freed(state: &State, index: usize) -> Vec<usize> {
    let Some(range) = state.ranges[index].as_ref() else {
        return Vec::new();
    };
    (0..range.pages)
        .filter(|&page| bit(&range.excluded, page))
        .filter(|&page| {
            let address = range.first + page * range.page();
            !unwatchable(state, address / CHUNK * CHUNK)
        })
        .collect()
}

/// Tracking by page protection.
struct PageTracker;

impl WriteTracker for PageTracker {
    fn track(&self, addr: usize, len: usize) -> Option<Box<dyn TrackedWrites>> {
        let page = platform::page_size();
        let first = addr.checked_next_multiple_of(page)?;
        let end = addr.checked_add(len)? / page * page;
        if !enabled() || first == 0 || end <= first || !platform::install_handler() {
            return None;
        }
        with_state(|state| {
            let index = state.ranges.iter().position(Option::is_none)?;
            let held = state
                .holds
                .iter()
                .any(|&(_, from, held)| from < end && first < from.saturating_add(held));
            let shared = !overlapping(state, first, end - first).is_empty();
            if held || shared || !platform::is_read_write(first, end - first) {
                return None;
            }
            let pages = (end - first) / page;
            let words = pages.div_ceil(64);
            state.next_id += 1;
            let mut range = Tracked {
                id: state.next_id,
                recheck: false,
                addr,
                len,
                first,
                pages,
                written: (0..words).map(|_| AtomicU64::new(0)).collect(),
                hot: vec![0; words],
                excluded: vec![0; words],
                streak: vec![0; pages],
                recent: vec![0; words],
                takes: 0,
                lost: false,
            };
            for at in chunks(first, end - first) {
                if unwatchable(state, at) {
                    let pages = range.pages_of(at, CHUNK);
                    for page in pages {
                        set(&mut range.excluded, page);
                    }
                }
            }
            let slot = &SLOTS[index];
            slot.written
                .store(range.written.as_ptr() as usize, Ordering::SeqCst);
            slot.end.store(end, Ordering::SeqCst);
            slot.base.store(first, Ordering::SeqCst);
            PUBLISHED.fetch_add(1, Ordering::SeqCst);
            let watched: Vec<u64> = range.excluded.iter().map(|word| !word).collect();
            let armed = runs(&watched, pages).into_iter().all(|run| {
                protect(
                    first + run.start * page,
                    (run.end - run.start) * page,
                    false,
                )
            });
            let id = range.id;
            state.ranges[index] = Some(range);
            if !armed {
                lose(state, index);
                state.ranges[index] = None;
                return None;
            }
            Some(Box::new(Handle { index, id }) as Box<dyn TrackedWrites>)
        })
    }
}

struct Handle {
    index: usize,
    id: u64,
}

impl Handle {
    fn with<T>(&self, run: impl FnOnce(&mut State) -> Option<T>) -> Option<T> {
        with_state(|state| {
            state.ranges[self.index]
                .as_ref()
                .is_some_and(|range| range.id == self.id)
                .then(|| run(state))
                .flatten()
        })
    }
}

impl TrackedWrites for Handle {
    fn take(&self) -> Option<Taken> {
        self.with(|state| {
            let again = if state.ranges[self.index]
                .as_mut()
                .is_some_and(|range| std::mem::take(&mut range.recheck))
            {
                freed(state, self.index)
            } else {
                Vec::new()
            };
            let pb_chunks = state.ranges[self.index]
                .as_ref()
                .map(|range| placed_buffer_only_chunks(state, range))
                .unwrap_or_default();
            let range = state.ranges[self.index].as_mut()?;
            let found = range.take(&state.holds, &again, &pb_chunks);
            if found.is_none() {
                lose(state, self.index);
            }
            found
        })
    }

    fn peek(&self) -> Option<Vec<Range<usize>>> {
        self.with(|state| state.ranges[self.index].as_ref()?.peek(&state.holds))
    }

    fn is_range_clean(&self, start: usize, len: usize) -> bool {
        self.with(|state| {
            Some(
                state.ranges[self.index]
                    .as_ref()?
                    .is_range_clean(&state.holds, start, len),
            )
        })
        .unwrap_or(false)
    }

    fn pages(&self) -> usize {
        self.with(|state| Some(state.ranges[self.index].as_ref()?.pages))
            .unwrap_or(0)
    }

    fn cover(&self) -> Vec<Cover> {
        self.with(|state| Some(cover::of(state, state.ranges[self.index].as_ref()?)))
            .unwrap_or_default()
    }

    fn unwatched_pages(&self) -> (usize, usize) {
        let count = |words: &[u64]| words.iter().map(|w| w.count_ones() as usize).sum();
        self.with(|state| {
            let range = state.ranges[self.index].as_ref()?;
            let hot_only = (0..range.pages)
                .filter(|&page| bit(&range.hot, page) && !bit(&range.excluded, page))
                .count();
            Some((hot_only, count(&range.excluded)))
        })
        .unwrap_or((0, 0))
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        self.with(|state| {
            lose(state, self.index);
            state.ranges[self.index] = None;
            Some(())
        });
    }
}
