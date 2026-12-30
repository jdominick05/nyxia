//! Classification of overlapping inline texture guest ranges, and a page-state check of those
//! ranges. Works on copies taken out of the cache, in `O(n log n)`, and never reads guest memory.

use std::collections::{BTreeMap, HashMap};

use crate::exports::VirtualAllocationQueryCallback;
use crate::resource::is_readable_page_protection;

use super::snapshot::InlineLedgerEntry;

/// Entries of one overlap class and their estimated texture bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OverlapClass {
    pub count: u64,
    pub estimated_bytes: u64,
}

impl OverlapClass {
    fn add(&mut self, bytes: u64) {
        self.count += 1;
        self.estimated_bytes = self.estimated_bytes.saturating_add(bytes);
    }
}

/// How many same-address entries share their address with an entry whose key has a different
/// value of the field. One entry can count under several fields.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KeyFieldDiffs {
    pub dimension: u64,
    pub width: u64,
    pub height: u64,
    pub depth_or_array: u64,
    pub mip_levels: u64,
    pub format: u64,
    pub layout: u64,
    pub unordered_access: u64,
}

/// Every overlapping entry counted once, in the first class it matches.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InlineOverlapWalk {
    /// Another entry starts at the same guest address (the cache keys are exact, so some other
    /// key field differs, unless the two entries belong to different devices).
    pub same_address: OverlapClass,
    /// The whole range lies inside the range of an entry that starts earlier.
    pub inside: OverlapClass,
    /// Another range crosses one of this range's ends.
    pub partial: OverlapClass,
    /// Only holds other ranges: nothing above applies.
    pub container: OverlapClass,
    pub same_address_differs: KeyFieldDiffs,
    /// Apart from the classes above: entries that could be views of another entry's image, by
    /// format and layout only, so an upper bound. Here the range lies strictly inside another's.
    pub shareable_contained: OverlapClass,
    /// The range equals another's and nothing strictly holds it; one of each such set stays.
    pub shareable_identical: OverlapClass,
}

/// Half-open guest range of an entry, when it has a non-empty one.
fn range(entry: &InlineLedgerEntry) -> Option<(u64, u64)> {
    let len = entry.guest_len.filter(|&len| len != 0)?;
    Some((entry.guest_va, entry.guest_va.saturating_add(len)))
}

fn count_field_diffs(entries: &[InlineLedgerEntry], group: &[usize], diffs: &mut KeyFieldDiffs) {
    let first = &entries[group[0]];
    let count = group.len() as u64;
    let varies = |differs: &dyn Fn(&InlineLedgerEntry) -> bool| {
        if group.iter().any(|&i| differs(&entries[i])) {
            count
        } else {
            0
        }
    };
    diffs.dimension += varies(&|e| e.key.dimension != first.key.dimension);
    diffs.width += varies(&|e| e.key.width != first.key.width);
    diffs.height += varies(&|e| e.key.height != first.key.height);
    diffs.depth_or_array += varies(&|e| e.key.depth_or_array != first.key.depth_or_array);
    diffs.mip_levels += varies(&|e| e.key.mip_levels != first.key.mip_levels);
    diffs.format += varies(&|e| e.key.format != first.key.format);
    diffs.layout += varies(&|e| e.key.layout != first.key.layout);
    diffs.unordered_access += varies(&|e| e.unordered_access != first.unordered_access);
}

pub(super) fn classify(entries: &[InlineLedgerEntry]) -> InlineOverlapWalk {
    let mut walk = InlineOverlapWalk::default();
    let mut by_start: Vec<usize> = (0..entries.len()).collect();
    by_start.sort_unstable_by_key(|&i| entries[i].guest_va);

    let mut same_address = vec![false; entries.len()];
    for group in by_start.chunk_by(|&a, &b| entries[a].guest_va == entries[b].guest_va) {
        if group.len() > 1 {
            count_field_diffs(entries, group, &mut walk.same_address_differs);
            for &i in group {
                same_address[i] = true;
            }
        }
    }

    // `crossing_start[i]`: lowest start among ranges that end after range `i` does.
    let mut ranged: Vec<(u64, u64, usize)> = by_start
        .iter()
        .filter_map(|&i| range(&entries[i]).map(|(start, end)| (start, end, i)))
        .collect();
    let mut crossing_start = vec![u64::MAX; entries.len()];
    let mut by_end = ranged.clone();
    by_end.sort_unstable_by_key(|&(_, end, _)| std::cmp::Reverse(end));
    let mut lowest_start = u64::MAX;
    for group in by_end.chunk_by(|a, b| a.1 == b.1) {
        for &(_, _, i) in group {
            crossing_start[i] = lowest_start;
        }
        lowest_start = group.iter().fold(lowest_start, |low, r| low.min(r.0));
    }

    ranged.sort_unstable();
    // Furthest end among ranges that start before the current start.
    let mut covered_to = 0u64;
    let mut at = 0;
    for group in ranged.chunk_by(|a, b| a.0 == b.0) {
        at += group.len();
        let next_start = ranged.get(at).map_or(u64::MAX, |r| r.0);
        for &(start, end, i) in group {
            if same_address[i] {
                continue;
            }
            let bytes = entries[i].estimated_bytes;
            if covered_to >= end {
                walk.inside.add(bytes);
            } else if covered_to > start || crossing_start[i] < end {
                walk.partial.add(bytes);
            } else if next_start < end {
                walk.container.add(bytes);
            }
        }
        covered_to = group.iter().fold(covered_to, |to, r| to.max(r.1));
    }
    for (entry, _) in entries.iter().zip(&same_address).filter(|(_, same)| **same) {
        walk.same_address.add(entry.estimated_bytes);
    }
    count_shareable(entries, &mut walk);
    walk
}

/// Count the entries whose guest range another entry of the same format and layout covers.
fn count_shareable(entries: &[InlineLedgerEntry], walk: &mut InlineOverlapWalk) {
    let mut ranged: Vec<(u64, std::cmp::Reverse<u64>, usize)> = entries
        .iter()
        .enumerate()
        .filter_map(|(i, e)| range(e).map(|(start, end)| (start, std::cmp::Reverse(end), i)))
        .collect();
    ranged.sort_unstable();
    // Per format and layout: the range that reaches furthest so far.
    let mut furthest = HashMap::new();
    for (start, std::cmp::Reverse(end), i) in ranged {
        let entry = &entries[i];
        let held = furthest
            .entry((entry.key.format, entry.key.layout))
            .or_insert((start, 0));
        if held.1 < end {
            *held = (start, end);
        } else if *held == (start, end) {
            walk.shareable_identical.add(entry.estimated_bytes);
        } else {
            walk.shareable_contained.add(entry.estimated_bytes);
        }
    }
}

/// Set `unreadable` on every entry whose guest range is not committed and CPU-readable right now.
/// Each page run is queried once per call, whatever the number of entries over it.
pub(super) fn mark_unreadable(
    entries: &mut [InlineLedgerEntry],
    query: &VirtualAllocationQueryCallback,
) {
    // Run start -> (run end, readable).
    let mut runs: BTreeMap<u64, (u64, bool)> = BTreeMap::new();
    let mut run_at = |addr: u64| -> Option<(u64, bool)> {
        if let Some((_, &run)) = runs.range(..=addr).next_back()
            && addr < run.0
        {
            return Some(run);
        }
        let info = query(usize::try_from(addr).ok()?)?;
        let start = info.region_base as u64;
        let end = start.checked_add(info.region_size as u64)?;
        if addr < start || addr >= end {
            return None;
        }
        let run = (
            end,
            info.committed && is_readable_page_protection(info.protection),
        );
        runs.insert(start, run);
        Some(run)
    };
    for entry in entries {
        let Some((start, end)) = range(entry) else {
            continue;
        };
        let mut cursor = start;
        while cursor < end {
            match run_at(cursor) {
                Some((run_end, true)) => cursor = run_end,
                _ => {
                    entry.unreadable = true;
                    break;
                }
            }
        }
    }
}

/// Non-blocking variant of [`mark_unreadable`]. Returns `Err(busy)` immediately if `query`
/// reports that the underlying guest virtual-memory lock is busy.
pub(super) fn try_mark_unreadable(
    entries: &mut [InlineLedgerEntry],
    query: &super::nonblocking::TryVirtualAllocationQuery<'_>,
) -> Result<(), super::nonblocking::MemoryLedgerBusy> {
    let mut runs: BTreeMap<u64, (u64, bool)> = BTreeMap::new();
    let mut run_at =
        |addr: u64| -> Result<Option<(u64, bool)>, super::nonblocking::MemoryLedgerBusy> {
            if let Some((_, &run)) = runs.range(..=addr).next_back()
                && addr < run.0
            {
                return Ok(Some(run));
            }
            let Ok(addr_usize) = usize::try_from(addr) else {
                return Ok(None);
            };
            let Some(info) = query(addr_usize)? else {
                return Ok(None);
            };
            let start = info.region_base as u64;
            let Some(end) = start.checked_add(info.region_size as u64) else {
                return Ok(None);
            };
            if addr < start || addr >= end {
                return Ok(None);
            }
            let run = (
                end,
                info.committed && is_readable_page_protection(info.protection),
            );
            runs.insert(start, run);
            Ok(Some(run))
        };
    for entry in entries {
        let Some((start, end)) = range(entry) else {
            continue;
        };
        let mut cursor = start;
        while cursor < end {
            match run_at(cursor)? {
                Some((run_end, true)) => cursor = run_end,
                _ => {
                    entry.unreadable = true;
                    break;
                }
            }
        }
    }
    Ok(())
}
