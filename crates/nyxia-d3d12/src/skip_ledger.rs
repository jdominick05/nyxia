//! Attribution of work skipped because its pipeline is unavailable: which pipeline and shaders,
//! why, how often, where in the frame and which resources a skipped dispatch would have written.
//!
//! Always on: it runs only when a skip happens, apart from one identity per pipeline created.
//! Output is digests, translator reasons and opaque resource numbers, never shader contents.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};

use gantry_host_api::pipeline::ShaderStage;

use crate::root_sig::NyrsRootSignature;
use crate::shader_capture::{CapturePipelineKind, pipeline_record_id};

/// Distinct (pipeline, stage, reason) rows kept; later ones are only counted.
const MAX_ROWS: usize = 128;
/// Rows announced with their own line when first skipped.
const MAX_FIRST_SKIP_LINES: usize = 32;
/// Refused shaders whose reason is remembered.
const MAX_REFUSALS: usize = 1024;
/// Distinct written resources listed per row.
pub(crate) const MAX_WRITES_PER_ROW: usize = 16;
/// Skips of one row whose bindings are walked for written resources.
const MAX_WRITE_SCANS_PER_ROW: u64 = 64;

/// What identifies a guest pipeline across launches. `hash` equals the identity of its pipeline
/// record in the shader input capture.
#[derive(Debug)]
pub(crate) struct PipelineIdentity {
    pub(crate) hash: [u8; 32],
    pub(crate) stages: Vec<(ShaderStage, [u8; 32])>,
}

impl PipelineIdentity {
    pub(crate) fn new(
        kind: CapturePipelineKind,
        root_sig: &NyrsRootSignature,
        stages: &[(ShaderStage, [u8; 32])],
    ) -> Arc<Self> {
        Arc::new(Self {
            hash: pipeline_record_id(kind, root_sig, stages),
            stages: stages.to_vec(),
        })
    }
}

/// Where in a command list a skip was recorded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ListPosition {
    /// Render pass number within the list, when the skip was inside one.
    pub(crate) pass: Option<u32>,
    /// Replayed operations recorded before the skip.
    pub(crate) op: usize,
}

/// A position of a submitted skip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SubmittedPosition {
    /// Frames presented before the submission.
    pub(crate) frame: u64,
    /// `ExecuteCommandLists` calls of this process before this one, plus one.
    pub(crate) submission: u64,
    pub(crate) at: ListPosition,
}

/// One row of the summary table.
#[derive(Debug)]
pub(crate) struct SkipRow {
    pub(crate) pipeline: Option<Arc<PipelineIdentity>>,
    pub(crate) stage: &'static str,
    pub(crate) reason: &'static str,
    /// Skips recorded into command lists.
    pub(crate) recorded: u64,
    /// Skips in submitted lists, counted once per submission.
    pub(crate) submitted: u64,
    pub(crate) first: Option<SubmittedPosition>,
    pub(crate) last: Option<SubmittedPosition>,
    /// Resources a skipped dispatch had bound for writing, as far as the CPU knows them.
    pub(crate) writes: Vec<String>,
}

/// Skips of one command list, waiting for its submission.
#[derive(Debug, Default)]
pub(crate) struct ListSkips {
    /// Identity of the pipeline last bound per phase.
    pub(crate) compute: Option<Arc<PipelineIdentity>>,
    pub(crate) graphics: Option<Arc<PipelineIdentity>>,
    /// `(row, count, first position)`, one element per row.
    pub(crate) pending: Vec<(usize, u64, ListPosition)>,
}

impl ListSkips {
    pub(crate) fn add(&mut self, row: usize, at: ListPosition) {
        match self.pending.iter_mut().find(|(r, ..)| *r == row) {
            Some((_, count, _)) => *count += 1,
            None => self.pending.push((row, 1, at)),
        }
    }
}

#[derive(Default)]
struct Ledger {
    rows: Vec<SkipRow>,
    /// Skips that found the table full.
    unlisted: u64,
    refusals: HashMap<[u8; 32], String>,
    /// Submitted skips at which the table is printed next.
    next_table: u64,
}

static LEDGER: LazyLock<Mutex<Ledger>> = LazyLock::new(Mutex::default);
static SUBMISSIONS: AtomicU64 = AtomicU64::new(0);
static ANY_SKIP: AtomicBool = AtomicBool::new(false);

fn ledger() -> MutexGuard<'static, Ledger> {
    LEDGER.lock().unwrap_or_else(|p| p.into_inner())
}

/// Remember why a shader has no usable translation. `reason` runs only for a new shader.
pub(crate) fn note_refusal(bytes: &[u8], reason: impl FnOnce() -> String) {
    let digest = *blake3::hash(bytes).as_bytes();
    {
        let ledger = ledger();
        if ledger.refusals.len() >= MAX_REFUSALS || ledger.refusals.contains_key(&digest) {
            return;
        }
    }
    // Built unlocked: it may take the shader cache's lock.
    let reason = reason();
    ledger().refusals.entry(digest).or_insert(reason);
}

/// Number of the `ExecuteCommandLists` call now starting.
pub(crate) fn next_submission() -> u64 {
    SUBMISSIONS.fetch_add(1, Ordering::Relaxed) + 1
}

/// Whether anything was ever skipped.
pub(crate) fn any_skip() -> bool {
    ANY_SKIP.load(Ordering::Acquire)
}

/// Count one recorded skip. Returns its row, and whether its written resources are still wanted.
pub(crate) fn record(
    pipeline: Option<&Arc<PipelineIdentity>>,
    stage: &'static str,
    reason: &'static str,
) -> Option<(usize, bool)> {
    ANY_SKIP.store(true, Ordering::Release);
    let mut ledger = ledger();
    let hash = pipeline.map(|p| p.hash);
    let found = ledger.rows.iter().position(|row| {
        row.pipeline.as_ref().map(|p| p.hash) == hash && row.stage == stage && row.reason == reason
    });
    let index = match found {
        Some(index) => index,
        None if ledger.rows.len() < MAX_ROWS => {
            ledger.rows.push(SkipRow {
                pipeline: pipeline.cloned(),
                stage,
                reason,
                recorded: 0,
                submitted: 0,
                first: None,
                last: None,
                writes: Vec::new(),
            });
            let index = ledger.rows.len() - 1;
            if index < MAX_FIRST_SKIP_LINES {
                eprintln!("{}", describe(&ledger, &ledger.rows[index], "first skip"));
            }
            index
        }
        None => {
            ledger.unlisted += 1;
            return None;
        }
    };
    let row = &mut ledger.rows[index];
    row.recorded += 1;
    Some((index, row.recorded <= MAX_WRITE_SCANS_PER_ROW))
}

/// Add resources a skipped dispatch had bound for writing.
pub(crate) fn add_writes(row: usize, writes: Vec<String>) {
    if let Some(row) = ledger().rows.get_mut(row) {
        for write in writes {
            if row.writes.len() < MAX_WRITES_PER_ROW && !row.writes.contains(&write) {
                row.writes.push(write);
            }
        }
    }
}

/// Stamp the skips of one submitted command list.
pub(crate) fn submitted(pending: &[(usize, u64, ListPosition)], frame: u64, submission: u64) {
    let mut ledger = ledger();
    for &(row, count, at) in pending {
        if let Some(row) = ledger.rows.get_mut(row) {
            let position = SubmittedPosition {
                frame,
                submission,
                at,
            };
            row.submitted += count;
            row.first.get_or_insert(position);
            row.last = Some(position);
        }
    }
    // A launch that is killed never reaches the exit report, so the table is also printed each
    // time the submitted total doubles.
    let total: u64 = ledger.rows.iter().map(|row| row.submitted).sum();
    if total > 0 && total >= ledger.next_table {
        ledger.next_table = total.saturating_mul(2);
        eprint!("{}", table(&ledger));
    }
}

fn hex(digest: &[u8; 32]) -> String {
    digest.iter().fold(String::with_capacity(64), |mut out, b| {
        let _ = write!(out, "{b:02x}");
        out
    })
}

fn stage_name(stage: ShaderStage) -> &'static str {
    match stage {
        ShaderStage::Vertex => "vertex",
        ShaderStage::Fragment => "pixel",
        ShaderStage::Compute => "compute",
        ShaderStage::Mesh => "mesh",
        _ => "other",
    }
}

fn position(at: Option<SubmittedPosition>) -> String {
    at.map_or_else(
        || "not-submitted".to_owned(),
        |p| {
            let pass = p.at.pass.map_or_else(|| "-".to_owned(), |v| v.to_string());
            format!(
                "frame:{} submission:{} pass:{pass} op:{}",
                p.frame, p.submission, p.at.op
            )
        },
    )
}

/// One row with its shaders and, for dispatches, the written resources.
fn describe(ledger: &Ledger, row: &SkipRow, label: &str) -> String {
    let pipeline = row
        .pipeline
        .as_ref()
        .map_or_else(|| "unknown".to_owned(), |p| hex(&p.hash));
    let mut out = format!(
        "[nyxia-skip] {label} pipeline={pipeline} stage={} reason=\"{}\"",
        row.stage, row.reason
    );
    for (stage, digest) in row.pipeline.iter().flat_map(|p| &p.stages) {
        let _ = write!(
            out,
            "\n[nyxia-skip]   shader {}={}",
            stage_name(*stage),
            hex(digest)
        );
        if let Some(refusal) = ledger.refusals.get(digest) {
            let _ = write!(out, " refusal=\"{refusal}\"");
        }
    }
    out
}

fn table(ledger: &Ledger) -> String {
    let total: u64 = ledger.rows.iter().map(|row| row.recorded).sum();
    let mut out = format!(
        "[nyxia-skip] summary rows={} recorded={total} unlisted={}\n",
        ledger.rows.len(),
        ledger.unlisted
    );
    for row in &ledger.rows {
        let _ = writeln!(out, "{}", describe(ledger, row, "row"));
        let _ = writeln!(
            out,
            "[nyxia-skip]   recorded={} submitted={} first=[{}] last=[{}]",
            row.recorded,
            row.submitted,
            position(row.first),
            position(row.last)
        );
        if row.stage == "compute" {
            let writes = if row.writes.is_empty() {
                "none known on the CPU".to_owned()
            } else {
                row.writes.join("; ")
            };
            let _ = writeln!(out, "[nyxia-skip]   writes: {writes}");
        }
    }
    out
}

/// The summary table, when anything was skipped.
#[must_use]
pub fn skipped_work_table() -> Option<String> {
    let ledger = ledger();
    (!ledger.rows.is_empty()).then(|| table(&ledger))
}

/// Print the summary table, if anything was skipped.
pub fn report_skipped_work() {
    if let Some(table) = skipped_work_table() {
        eprint!("{table}");
    }
}
