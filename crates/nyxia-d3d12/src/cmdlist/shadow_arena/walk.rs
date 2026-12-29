//! The guest-RAM walk over shadow sub-pages: which tracked ones changed (the coherent CPU-write
//! reconcile), and what newly promoted ones hash to.
//!
//! Every sub-page is read after the walk starts, so a CPU write made before the call is always
//! seen. Adjacent sub-pages share one readability check and one pin, and a large walk is split
//! over a few threads.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use super::PAGE_HASH_UNTRACKED;
use super::owner::ShadowArenaCore;
use super::ownership::hash_page_bytes;

/// A tracked `(start, end, hash)` slab sub-range.
type Subpage = (u64, u64, u64);

/// Longest guest range checked and pinned at once. It bounds how long a guest free or protection
/// change of the pages under the walk can be refused.
pub(super) const MAX_RUN_BYTES: u64 = 64 * 1024;
/// Tracked sub-pages from which a walk is worth helper threads (16 MiB).
pub(super) const PARALLEL_MIN_SUBPAGES: usize = 4096;
/// Threads of one walk, the caller included.
const MAX_WALK_THREADS: usize = 4;

/// Set while one walk has helpers; a concurrent walk runs on its own thread only.
static HELPERS_BUSY: AtomicBool = AtomicBool::new(false);

/// The right to spawn helpers, returned when dropped.
struct Helpers;

impl Helpers {
    fn claim() -> Option<Self> {
        (!HELPERS_BUSY.swap(true, Ordering::AcqRel)).then(|| Self)
    }
}

impl Drop for Helpers {
    fn drop(&mut self) {
        HELPERS_BUSY.store(false, Ordering::Release);
    }
}

/// Split `tracked` into runs of adjacent sub-pages no longer than [`MAX_RUN_BYTES`].
fn runs(tracked: &[Subpage]) -> Vec<&[Subpage]> {
    tracked
        .chunk_by(|a, b| a.1 == b.0 && a.0 / MAX_RUN_BYTES == b.0 / MAX_RUN_BYTES)
        .collect()
}

/// Hash every sub-page of `run` and append what `keep(sub_page, hash)` returns. The hash is
/// [`PAGE_HASH_UNTRACKED`] for a sub-page that cannot be read.
fn check_run(
    core: &ShadowArenaCore,
    guest_base: u64,
    run: &[Subpage],
    keep: &impl Fn(Subpage, u64) -> Option<Subpage>,
    out: &mut Vec<Subpage>,
) {
    let (Some(&(start, ..)), Some(&(_, end, _))) = (run.first(), run.last()) else {
        return;
    };
    let whole = core.with_guest_range(guest_base, start, end, |bytes| {
        for &sub in run {
            let (s, e, _) = sub;
            // In range: the run is contiguous from `start` to `end`.
            let now = hash_page_bytes(&bytes[(s - start) as usize..(e - start) as usize]);
            out.extend(keep(sub, now));
        }
    });
    if whole.is_some() {
        return;
    }
    // Part of the run cannot be read: take each sub-page on its own, losing only those.
    for &sub in run {
        out.extend(keep(
            sub,
            core.hash_guest_subrange(guest_base, sub.0, sub.1),
        ));
    }
}

fn walk_threads(subpages: usize) -> usize {
    if subpages < PARALLEL_MIN_SUBPAGES {
        return 1;
    }
    let cores = std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get);
    (cores / 2).clamp(1, MAX_WALK_THREADS)
}

/// The sub-pages of `tracked` (ascending) that changed, in ascending order. One that cannot be
/// read is not reported.
pub(super) fn modified_subpages(
    core: &ShadowArenaCore,
    guest_base: u64,
    tracked: &[Subpage],
) -> Vec<Subpage> {
    walk(core, guest_base, tracked, |(s, e, old), now| {
        (now != PAGE_HASH_UNTRACKED && now != old).then_some((s, e, old))
    })
}

/// `(start, end, hash)` of every sub-page of `subpages` (ascending), in ascending order, with
/// [`PAGE_HASH_UNTRACKED`] for one that cannot be read.
pub(super) fn hashed_subpages(
    core: &ShadowArenaCore,
    guest_base: u64,
    subpages: &[(u64, u64)],
) -> Vec<Subpage> {
    let subpages: Vec<Subpage> = subpages
        .iter()
        .map(|&(s, e)| (s, e, PAGE_HASH_UNTRACKED))
        .collect();
    walk(core, guest_base, &subpages, |(s, e, _), now| {
        Some((s, e, now))
    })
}

fn walk(
    core: &ShadowArenaCore,
    guest_base: u64,
    tracked: &[Subpage],
    keep: impl Fn(Subpage, u64) -> Option<Subpage> + Sync,
) -> Vec<Subpage> {
    let runs = runs(tracked);
    let wanted = walk_threads(tracked.len()).min(runs.len());
    let helpers = (wanted > 1).then(Helpers::claim).flatten();
    let threads = if helpers.is_some() { wanted } else { 1 };
    let next = AtomicUsize::new(0);
    let work = || {
        let mut out = Vec::new();
        while let Some(run) = runs.get(next.fetch_add(1, Ordering::Relaxed)) {
            check_run(core, guest_base, run, &keep, &mut out);
        }
        out
    };
    if threads == 1 {
        return work();
    }
    let mut found = std::thread::scope(|scope| {
        let spawned: Vec<_> = (1..threads)
            .filter_map(|_| {
                std::thread::Builder::new()
                    .name("nyxia-shadow-walk".to_string())
                    .spawn_scoped(scope, work)
                    .ok()
            })
            .collect();
        // The caller takes runs too, so a failed spawn costs speed and nothing else.
        let mut found = work();
        for helper in spawned {
            match helper.join() {
                Ok(more) => found.extend(more),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
        found
    });
    found.sort_unstable();
    found
}
