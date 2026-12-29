//! The last command list submissions, printed once when the device is lost: which submission,
//! which queue, which pipelines its lists bound, and which submissions had finished.
//!
//! A GPU page fault is reported at whatever call first notices the lost device, so this is what
//! says which work was in flight. Always on: each submission keeps one bounded record and reads
//! its queue's timeline fence once. Nothing is printed unless the device is lost. Output is local
//! log lines with digests and counters, never shader contents or addresses.

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use gantry_host_api::{FenceId, HostGpu};

use crate::skip_ledger::{PipelineIdentity, hex, stage_name};

/// Submissions kept.
const KEPT: usize = 32;
/// Unfinished submissions printed, newest first; older ones are only counted.
const MAX_PRINTED_UNFINISHED: usize = 16;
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
    /// Frames presented before it.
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

    /// The report: a summary line, then the newest unfinished submissions and the newest
    /// finished one of each queue. `fence_now` reads a fence after the loss; a lost device may
    /// refuse or return any value, so it is printed but not used to decide what finished.
    pub(crate) fn report(&self, fence_now: impl Fn(FenceId) -> Option<u64>) -> String {
        let number = |v: Option<u64>| v.map_or_else(|| "unknown".to_owned(), |v| v.to_string());
        let last_finished = self
            .entries
            .iter()
            .rev()
            .find(|s| self.finished(s) == Some(true))
            .map(|s| s.submission);
        let unfinished = self
            .entries
            .iter()
            .filter(|s| self.finished(s) != Some(true))
            .count();
        let mut out = format!(
            "[nyxia-d3d12] device_lost_submissions kept={} newest={} last_finished={} unfinished={unfinished}\n",
            self.entries.len(),
            number(self.entries.back().map(|s| s.submission)),
            number(last_finished),
        );
        let mut printed_unfinished = 0;
        let mut finished_queues: Vec<&str> = Vec::new();
        for s in self.entries.iter().rev() {
            let state = match self.finished(s) {
                Some(true) => {
                    if finished_queues.contains(&s.queue) {
                        continue;
                    }
                    finished_queues.push(s.queue);
                    "finished"
                }
                state => {
                    if printed_unfinished == MAX_PRINTED_UNFINISHED {
                        continue;
                    }
                    printed_unfinished += 1;
                    if state.is_some() {
                        "unfinished"
                    } else {
                        "untracked"
                    }
                }
            };
            let _ = writeln!(
                out,
                "[nyxia-d3d12]   submission={} queue={} frame={} lists={} state={state} ticket={} finished_before={} fence_now={} pipelines={} cut={}",
                s.submission,
                s.queue,
                s.frame,
                s.lists,
                number(s.fence.map(|(_, ticket)| ticket)),
                number(s.finished_before),
                number(s.fence.and_then(|(fence, _)| fence_now(fence))),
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
static REPORTED: AtomicBool = AtomicBool::new(false);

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

/// Print the report, once per process.
pub(crate) fn device_lost(host: &dyn HostGpu) {
    if REPORTED.swap(true, Ordering::Relaxed) {
        return;
    }
    // Taken out so that no lock is held while the host is asked for fence values.
    let taken = log().take();
    if let Some(log) = taken {
        eprint!("{}", log.report(|fence| host.fence_value(fence).ok()));
    }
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
        // A lost device may answer anything: the value is shown, not believed.
        let report = log.report(|_| Some(u64::MAX));
        let lines: Vec<&str> = report.lines().collect();
        assert_eq!(
            lines[0],
            "[nyxia-d3d12] device_lost_submissions kept=3 newest=3 last_finished=1 unfinished=2"
        );
        assert!(lines[1].starts_with(
            "[nyxia-d3d12]   submission=3 queue=direct frame=3 lists=1 state=unfinished ticket=2 finished_before=1"
        ));
        assert!(lines[1].ends_with("pipelines=2 cut=false"));
        assert!(lines[2].contains(&format!("pipeline={}", "33".repeat(32))));
        assert!(lines[2].ends_with(&format!("={}", "34".repeat(32))));
        assert!(lines[4].contains("submission=2 queue=compute"));
        assert!(lines[4].contains("state=unfinished"));
        assert!(lines[6].contains("submission=1 queue=direct"));
        assert!(lines[6].contains("state=finished"));
        assert_eq!(lines.len(), 8);
    }

    #[test]
    fn report_keeps_a_bounded_history_and_counts_what_it_does_not_print() {
        let mut log = SubmitLog::default();
        let many = KEPT as u64 + 8;
        for n in 1..=many {
            log.push(submission(n, "direct", 1, n, 0, &[]));
        }
        let report = log.report(|_| None);
        assert!(report.starts_with(&format!(
            "[nyxia-d3d12] device_lost_submissions kept={KEPT} newest={many} last_finished=unknown unfinished={KEPT}\n"
        )));
        assert_eq!(report.lines().count(), 1 + MAX_PRINTED_UNFINISHED);
        assert!(report.contains("fence_now=unknown"));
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
