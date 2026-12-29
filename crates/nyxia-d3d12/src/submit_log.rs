//! The last command list submissions, printed when the device is lost: which submission, which
//! queue, which pipelines its lists bound, and which submissions had finished.
//!
//! A GPU page fault is reported at whatever call first notices the lost device, so this is what
//! says which work was in flight. Always on: each submission keeps one bounded record and reads
//! its queue's timeline fence once. [`crate::frame_cost::note_device_lost`] prints it, once a
//! session, next to the line with the frame that was running. Output is local log lines with
//! digests and counters, never shader contents or addresses.

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use gantry_host_api::FenceId;

use crate::skip_ledger::{PipelineIdentity, hex, stage_name};

/// Submissions kept. A loss is noticed some submissions after the one that caused it, so this
/// is far more than are ever in flight.
const KEPT: usize = 128;
/// Distinct pipelines kept per submission.
pub(crate) const MAX_PIPELINES: usize = 24;

/// The distinct pipelines one command list bound.
#[derive(Clone, Debug, Default)]
pub(crate) struct BoundPipelines {
    pub(crate) pipelines: Vec<Arc<PipelineIdentity>>,
    /// Whether the list bound more than [`MAX_PIPELINES`].
    pub(crate) cut: bool,
}

impl BoundPipelines {
    pub(crate) fn add(&mut self, identity: &Arc<PipelineIdentity>) {
        if self.pipelines.iter().any(|p| p.hash == identity.hash) {
            return;
        }
        if self.pipelines.len() < MAX_PIPELINES {
            self.pipelines.push(Arc::clone(identity));
        } else {
            self.cut = true;
        }
    }

    pub(crate) fn merge(&mut self, other: &Self) {
        for identity in &other.pipelines {
            self.add(identity);
        }
        self.cut |= other.cut;
    }
}

/// One `ExecuteCommandLists` call.
#[derive(Debug)]
pub(crate) struct Submission {
    pub(crate) submission: u64,
    pub(crate) queue: &'static str,
    /// The frame being built, numbered as in the `[nyxia-frame]` lines.
    pub(crate) frame: u64,
    pub(crate) lists: usize,
    /// The queue's timeline fence and the value this submission signals. `None` for a
    /// submission that signals no timeline.
    pub(crate) fence: Option<(FenceId, u64)>,
    /// The fence's value read just before this submission, so before any loss it caused.
    pub(crate) finished_before: Option<u64>,
    pub(crate) bound: BoundPipelines,
}

#[derive(Debug, Default)]
pub(crate) struct SubmitLog {
    entries: VecDeque<Submission>,
}

impl SubmitLog {
    pub(crate) fn push(&mut self, submission: Submission) {
        if self.entries.len() == KEPT {
            self.entries.pop_front();
        }
        self.entries.push_back(submission);
    }

    /// The highest value of `fence` read before a submission.
    fn finished_value(&self, fence: FenceId) -> u64 {
        self.entries
            .iter()
            .filter(|s| s.fence.is_some_and(|(f, _)| f == fence))
            .filter_map(|s| s.finished_before)
            .max()
            .unwrap_or(0)
    }

    /// `Some(true)` when the submission had finished, `None` when nothing can say.
    fn finished(&self, submission: &Submission) -> Option<bool> {
        submission
            .fence
            .map(|(fence, ticket)| ticket <= self.finished_value(fence))
    }

    /// The report: a summary line, the newest finished submission of each queue, then every
    /// submission not seen finished, oldest first: the GPU stopped at one of the first of those.
    /// Only fence values read before a submission decide what had finished (a lost device may
    /// answer anything), so "unfinished" is at most what was in flight.
    pub(crate) fn report(&self) -> String {
        let number = |v: Option<u64>| v.map_or_else(|| "unknown".to_owned(), |v| v.to_string());
        let mut finished: Vec<&Submission> = Vec::new();
        for s in self.entries.iter().rev() {
            if self.finished(s) == Some(true) && !finished.iter().any(|f| f.queue == s.queue) {
                finished.push(s);
            }
        }
        let unfinished: Vec<&Submission> = self
            .entries
            .iter()
            .filter(|s| self.finished(s) != Some(true))
            .collect();
        let mut out = format!(
            "[nyxia-d3d12] device_lost_submissions kept={} newest={} last_finished={} unfinished={}\n",
            self.entries.len(),
            number(self.entries.back().map(|s| s.submission)),
            number(finished.first().map(|s| s.submission)),
            unfinished.len(),
        );
        for s in finished.iter().rev().chain(&unfinished) {
            let state = match self.finished(s) {
                Some(true) => "finished",
                Some(false) => "unfinished",
                None => "untracked",
            };
            let _ = writeln!(
                out,
                "[nyxia-d3d12]   submission={} queue={} frame={} lists={} state={state} ticket={} finished_before={} pipelines={} cut={}",
                s.submission,
                s.queue,
                s.frame,
                s.lists,
                number(s.fence.map(|(_, ticket)| ticket)),
                number(s.finished_before),
                s.bound.pipelines.len(),
                s.bound.cut,
            );
            for identity in &s.bound.pipelines {
                let _ = write!(out, "[nyxia-d3d12]     pipeline={}", hex(&identity.hash));
                for (stage, digest) in &identity.stages {
                    let _ = write!(out, " {}={}", stage_name(*stage), hex(digest));
                }
                out.push('\n');
            }
        }
        out
    }
}

static LOG: Mutex<Option<SubmitLog>> = Mutex::new(None);

fn log() -> MutexGuard<'static, Option<SubmitLog>> {
    LOG.lock().unwrap_or_else(|p| p.into_inner())
}

/// Keep a submission. Call before handing it to the host, so that the submission that finds the
/// device lost is in the report.
pub(crate) fn record(submission: Submission) {
    log()
        .get_or_insert_with(SubmitLog::default)
        .push(submission);
}

/// Print the submissions kept, and forget them.
pub(crate) fn print_on_device_lost() {
    let taken = log().take();
    if let Some(log) = taken {
        eprint!("{}", log.report());
    }
}

/// Lines printed about draws that left a root view unset.
const MAX_UNSET_VIEW_LINES: usize = 32;

/// The (pipeline, root parameter) pairs already named.
#[derive(Debug, Default)]
struct SaidViews(Vec<([u8; 32], u32)>);

impl SaidViews {
    /// Whether to print this pair now.
    fn first_time(&mut self, key: ([u8; 32], u32)) -> bool {
        if self.0.len() >= MAX_UNSET_VIEW_LINES || self.0.contains(&key) {
            return false;
        }
        self.0.push(key);
        true
    }
}

static UNSET_VIEWS: Mutex<SaidViews> = Mutex::new(SaidViews(Vec::new()));
/// Set when every line has been printed, so that later draws take no lock.
static UNSET_VIEWS_FULL: AtomicBool = AtomicBool::new(false);

/// A draw left the root view at `param` unset. The host refuses an unset table or heap but leaves
/// an unset root view zero, so a shader that reads it reads address 0.
pub(crate) fn note_unset_root_view(
    pipeline: Option<&Arc<PipelineIdentity>>,
    param: u32,
    kind: &str,
) {
    if UNSET_VIEWS_FULL.load(Ordering::Relaxed) {
        return;
    }
    let hash = pipeline.map_or([0; 32], |p| p.hash);
    let first = {
        let mut said = UNSET_VIEWS.lock().unwrap_or_else(|p| p.into_inner());
        let first = said.first_time((hash, param));
        if said.0.len() >= MAX_UNSET_VIEW_LINES {
            UNSET_VIEWS_FULL.store(true, Ordering::Relaxed);
        }
        first
    };
    if !first {
        return;
    }
    let mut line = format!(
        "[nyxia-d3d12] root_view_unset kind={kind} param={param} pipeline={}",
        hex(&hash)
    );
    for (stage, digest) in pipeline.into_iter().flat_map(|p| &p.stages) {
        let _ = write!(line, " {}={}", stage_name(*stage), hex(digest));
    }
    eprintln!("{line}");
}

#[cfg(test)]
mod tests {
    use super::*;
    use gantry_host_api::pipeline::ShaderStage;

    fn pipeline(byte: u8) -> Arc<PipelineIdentity> {
        Arc::new(PipelineIdentity {
            hash: [byte; 32],
            stages: vec![(ShaderStage::Compute, [byte.wrapping_add(1); 32])],
        })
    }

    fn submission(
        number: u64,
        queue: &'static str,
        fence: u32,
        ticket: u64,
        finished_before: u64,
        pipelines: &[u8],
    ) -> Submission {
        let mut bound = BoundPipelines::default();
        for &byte in pipelines {
            bound.add(&pipeline(byte));
        }
        Submission {
            submission: number,
            queue,
            frame: 3,
            lists: 1,
            fence: Some((FenceId::new(fence, 0), ticket)),
            finished_before: Some(finished_before),
            bound,
        }
    }

    #[test]
    fn report_names_the_submissions_in_flight_and_the_last_finished_one() {
        let mut log = SubmitLog::default();
        log.push(submission(1, "direct", 1, 1, 0, &[0x11]));
        log.push(submission(2, "compute", 2, 1, 0, &[0x22]));
        // Submission 3 saw that the direct queue had finished ticket 1.
        log.push(submission(3, "direct", 1, 2, 1, &[0x33, 0x33, 0x44]));
        let report = log.report();
        let lines: Vec<&str> = report.lines().collect();
        assert_eq!(
            lines[0],
            "[nyxia-d3d12] device_lost_submissions kept=3 newest=3 last_finished=1 unfinished=2"
        );
        assert!(lines[1].contains("submission=1 queue=direct"));
        assert!(lines[1].contains("state=finished"));
        assert!(lines[3].contains("submission=2 queue=compute"));
        assert!(lines[3].contains("state=unfinished"));
        assert!(lines[5].starts_with(
            "[nyxia-d3d12]   submission=3 queue=direct frame=3 lists=1 state=unfinished ticket=2 finished_before=1"
        ));
        assert!(lines[5].ends_with("pipelines=2 cut=false"));
        assert!(lines[6].contains(&format!("pipeline={}", "33".repeat(32))));
        assert!(lines[6].ends_with(&format!("={}", "34".repeat(32))));
        assert_eq!(lines.len(), 8);
    }

    #[test]
    fn report_keeps_a_bounded_history_and_lists_the_oldest_unfinished_first() {
        let mut log = SubmitLog::default();
        let many = KEPT as u64 + 8;
        for n in 1..=many {
            log.push(submission(n, "direct", 1, n, 0, &[]));
        }
        let report = log.report();
        assert!(report.starts_with(&format!(
            "[nyxia-d3d12] device_lost_submissions kept={KEPT} newest={many} last_finished=unknown unfinished={KEPT}\n"
        )));
        assert_eq!(report.lines().count(), 1 + KEPT);
        let first = report.lines().nth(1).unwrap_or_default();
        assert!(first.contains(&format!("submission={} ", many - KEPT as u64 + 1)));
    }

    #[test]
    fn an_unset_root_view_is_named_once_per_pipeline_up_to_the_bound() {
        let mut said = SaidViews::default();
        assert!(said.first_time(([1; 32], 2)));
        assert!(!said.first_time(([1; 32], 2)));
        assert!(said.first_time(([1; 32], 3)));
        assert!(said.first_time(([2; 32], 2)));
        for param in 10..10 + MAX_UNSET_VIEW_LINES as u32 {
            said.first_time(([3; 32], param));
        }
        assert_eq!(said.0.len(), MAX_UNSET_VIEW_LINES);
        assert!(!said.first_time(([4; 32], 0)));
    }

    #[test]
    fn a_list_keeps_each_bound_pipeline_once_up_to_the_bound() {
        let mut bound = BoundPipelines::default();
        for byte in 0..=MAX_PIPELINES as u8 {
            bound.add(&pipeline(byte));
            bound.add(&pipeline(byte));
        }
        assert_eq!(bound.pipelines.len(), MAX_PIPELINES);
        assert!(bound.cut);
    }
}
