//! Diagnostic (`NYXIA_RT_DIAG_VALIDATE=1`): the GPU write destinations whose extent is not known.
//!
//! Such a destination is promoted from its address to the end of its slab. This collects where
//! they come from and how much memory bounded windows from the same addresses would cover, so a
//! window can be chosen from data. It changes nothing and prints no address or handle.

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use gantry_host_api::BufferId;

/// Start offsets are kept at this granularity.
const START_GRANULE: u64 = 64 * 1024;
/// Distinct destinations kept per kind (known and unknown extent).
const MAX_STARTS: usize = 65_536;
/// Shortest time between two lines, and the most lines of a session.
const LINE_INTERVAL: Duration = Duration::from_secs(5);
const MAX_LINES: u32 = 240;

/// Where a write destination was found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::cmdlist) enum ExtentSource {
    /// A guest address in root constants.
    RootConstant,
    /// A guest address in a task record, read while recording.
    TaskRecord,
    /// A guest address in a task record, read again at submit.
    SubmitScan,
    /// A compute root UAV.
    ComputeRoot,
    /// A graphics root UAV.
    GraphicsRoot,
}

const SOURCES: [(ExtentSource, &str); 5] = [
    (ExtentSource::RootConstant, "root_const"),
    (ExtentSource::TaskRecord, "task_record"),
    (ExtentSource::SubmitScan, "submit_scan"),
    (ExtentSource::ComputeRoot, "compute_root"),
    (ExtentSource::GraphicsRoot, "graphics_root"),
];

#[derive(Default)]
struct State {
    /// Slab ordinal and byte length, in order of first sight.
    slabs: HashMap<BufferId, (u32, u64)>,
    /// `(slab ordinal, start)` of destinations with no known extent.
    unknown: BTreeMap<(u32, u64), ()>,
    /// The longest known extent from `(slab ordinal, start)`.
    known: BTreeMap<(u32, u64), u64>,
    /// `[unknown, known]` sightings per source.
    seen: [[u64; 2]; SOURCES.len()],
    known_max: u64,
    dropped: u64,
    table_rows: u64,
    table_rows_max: u64,
    /// Submissions with shadows, and those among them that bound no VA table and no
    /// `CBV_SRV_UAV` heap, so that what they can reach is listed in them.
    submits: u64,
    bounded_reach_submits: u64,
    changed: bool,
    last_line: Option<Instant>,
    lines: u32,
}

#[derive(Default)]
pub(super) struct ExtentDiag {
    state: Mutex<State>,
}

/// Bytes covered by `[start, start + window)` of every destination, cut at its slab's end.
fn union_bytes(starts: impl Iterator<Item = (u32, u64, u64)>, lengths: &[u64]) -> u64 {
    let mut total = 0u64;
    let (mut slab, mut covered) = (u32::MAX, 0u64);
    for (ordinal, start, window) in starts {
        if ordinal != slab {
            (slab, covered) = (ordinal, 0);
        }
        let limit = lengths.get(ordinal as usize).copied().unwrap_or(0);
        let end = start.saturating_add(window).min(limit);
        total += end.saturating_sub(start.max(covered));
        covered = covered.max(end);
    }
    total
}

impl ExtentDiag {
    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// One destination at `offset` of `slab`, `known` bytes long when that can be told.
    pub(super) fn note(
        &self,
        source: ExtentSource,
        slab: BufferId,
        slab_len: u64,
        offset: u64,
        known: Option<u64>,
    ) {
        let mut state = self.state();
        let next = u32::try_from(state.slabs.len()).unwrap_or(u32::MAX);
        let ordinal = state.slabs.entry(slab).or_insert((next, slab_len)).0;
        let key = (ordinal, offset / START_GRANULE * START_GRANULE);
        if let Some(at) = SOURCES.iter().position(|&(s, _)| s == source) {
            state.seen[at][usize::from(known.is_some())] += 1;
        }
        match known {
            None => {
                if state.unknown.len() < MAX_STARTS || state.unknown.contains_key(&key) {
                    state.changed |= state.unknown.insert(key, ()).is_none();
                } else {
                    state.dropped += 1;
                }
            }
            Some(len) => {
                state.known_max = state.known_max.max(len);
                if state.known.len() < MAX_STARTS || state.known.contains_key(&key) {
                    let longest = state.known.entry(key).or_insert(0);
                    if len > *longest {
                        *longest = len;
                        state.changed = true;
                    }
                } else {
                    state.dropped += 1;
                }
            }
        }
    }

    pub(super) fn note_table_rows(&self, rows: u64) {
        let mut state = self.state();
        state.changed |= rows > state.table_rows_max;
        state.table_rows = rows;
        state.table_rows_max = state.table_rows_max.max(rows);
    }

    pub(super) fn note_submit(&self, bounded_reach: bool) {
        let mut state = self.state();
        state.submits += 1;
        state.bounded_reach_submits += u64::from(bounded_reach);
        state.changed = true;
    }

    /// The line describing everything seen so far.
    fn format(state: &State) -> String {
        let mut lengths = vec![0u64; state.slabs.len()];
        for &(ordinal, len) in state.slabs.values() {
            lengths[ordinal as usize] = len;
        }
        let mib = |bytes: u64| bytes.div_ceil(1 << 20);
        let window = |window: u64| {
            mib(union_bytes(
                state.unknown.keys().map(|&(s, at)| (s, at, window)),
                &lengths,
            ))
        };
        let mut line = format!(
            "[nyxia-rt-validate] extent_diag slabs={} unknown_starts={} known_starts={} dropped={}",
            state.slabs.len(),
            state.unknown.len(),
            state.known.len(),
            state.dropped
        );
        for (at, (_, name)) in SOURCES.iter().enumerate() {
            let [unknown, known] = state.seen[at];
            line.push_str(&format!(" {name}_unknown={unknown} {name}_known={known}"));
        }
        line.push_str(&format!(
            " known_union_mb={} known_max_mb={} unknown_to_end_mb={} unknown_1m_mb={} \
             unknown_16m_mb={} unknown_64m_mb={} table_rows={} table_rows_max={} submits={} \
             bounded_reach_submits={}",
            mib(union_bytes(
                state.known.iter().map(|(&(s, at), &len)| (s, at, len)),
                &lengths,
            )),
            mib(state.known_max),
            window(u64::MAX),
            window(1 << 20),
            window(16 << 20),
            window(64 << 20),
            state.table_rows,
            state.table_rows_max,
            state.submits,
            state.bounded_reach_submits,
        ));
        line
    }

    #[cfg(test)]
    pub(super) fn line(&self) -> String {
        Self::format(&self.state())
    }

    /// Print the line when something changed, at most every [`LINE_INTERVAL`].
    pub(super) fn report_if_due(&self) {
        let mut state = self.state();
        if !state.changed
            || state.lines >= MAX_LINES
            || state
                .last_line
                .is_some_and(|at| at.elapsed() < LINE_INTERVAL)
        {
            return;
        }
        state.changed = false;
        state.lines += 1;
        state.last_line = Some(Instant::now());
        eprintln!("{}", Self::format(&state));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    #[test]
    fn windows_from_the_same_starts_are_counted_once_and_end_with_their_slab() {
        let diag = ExtentDiag::default();
        let a = BufferId::new(1, 0);
        let b = BufferId::new(2, 0);
        // Two starts whose 16 MiB windows overlap, one near the end of its slab.
        diag.note(ExtentSource::TaskRecord, a, 256 * MIB, 0, None);
        diag.note(ExtentSource::SubmitScan, a, 256 * MIB, 8 * MIB + 5, None);
        diag.note(ExtentSource::SubmitScan, a, 256 * MIB, 8 * MIB + 9, None);
        diag.note(ExtentSource::RootConstant, b, 4 * MIB, 3 * MIB, None);
        diag.note(ExtentSource::ComputeRoot, b, 4 * MIB, 0, Some(2 * MIB));
        diag.note_table_rows(40);
        diag.note_table_rows(12);
        diag.note_submit(true);
        diag.note_submit(false);
        let line = diag.line();
        for field in [
            " slabs=2 unknown_starts=3 known_starts=1 dropped=0 ",
            " submit_scan_unknown=2 submit_scan_known=0 ",
            " compute_root_unknown=0 compute_root_known=1 ",
            " known_union_mb=2 known_max_mb=2 ",
            " unknown_to_end_mb=257 unknown_1m_mb=3 unknown_16m_mb=25 unknown_64m_mb=73 ",
            " table_rows=12 table_rows_max=40 submits=2 bounded_reach_submits=1",
        ] {
            assert!(line.contains(field), "{field:?} in {line}");
        }
    }
}
