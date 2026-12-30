//! Attribution of work skipped because its pipeline is unavailable: which pipeline and shaders,
//! why, how often, where in the frame and which resources a skipped dispatch would have written.
//!
//! Always on: it runs only when a skip happens, apart from one identity per pipeline created.
//! Output is local log lines: digests, translator reasons, resource numbers, and for dispatches
//! GPU addresses and root values. Never shader contents.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};

use gantry_host_api::pipeline::ShaderStage;

use crate::cmdlist::{Bindings, PendingCompute, PendingTable};
use crate::root_sig::NyrsRootSignature;
use crate::shader_capture::{CapturePipelineKind, pipeline_record_id};

/// Distinct (pipeline, stage, reason) rows kept; later ones are only counted.
const MAX_ROWS: usize = 128;
/// Rows announced with their own line when first skipped.
const MAX_FIRST_SKIP_LINES: usize = 32;
/// Refused shaders whose reason is remembered.
const MAX_REFUSALS: usize = 1024;
/// Lines about written resources per row.
pub(crate) const MAX_WRITES_PER_ROW: usize = 64;
/// Root parameters listed per skipped call and per row.
pub(crate) const MAX_ROOTS_PER_ROW: usize = 32;
/// Distinct calls listed per row.
const MAX_CALLS_PER_ROW: usize = 8;
/// Skips of one row whose call and bindings are looked at.
const MAX_DETAILED_SKIPS_PER_ROW: u64 = 64;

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
    /// Render passes begun in the list before the skip.
    pub(crate) passes: u32,
    /// Whether the last of them was still open.
    pub(crate) in_pass: bool,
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
    /// How many of them were `ExecuteIndirect` calls.
    pub(crate) indirect: u64,
    /// Skips in submitted lists, counted once per submission.
    pub(crate) submitted: u64,
    pub(crate) first: Option<SubmittedPosition>,
    pub(crate) last: Option<SubmittedPosition>,
    /// Distinct skipped calls with their counts.
    pub(crate) calls: Vec<String>,
    /// Resources skipped dispatches had bound for writing, as far as the CPU knows them.
    pub(crate) writes: Vec<String>,
    /// Bound root parameters of skipped dispatches.
    pub(crate) roots: Vec<String>,
    /// What kind of guest memory the root view addresses point into.
    pub(crate) origins: Vec<String>,
    /// Whether a skip had descriptor tables, which are read at submission.
    pub(crate) has_tables: bool,
    /// Which of the lists above are incomplete.
    pub(crate) cut: bool,
}

/// Skips of one command list, waiting for its submission.
#[derive(Debug, Default)]
pub(crate) struct ListSkips {
    /// Identity of the pipeline last bound per phase.
    pub(crate) compute: Option<Arc<PipelineIdentity>>,
    pub(crate) graphics: Option<Arc<PipelineIdentity>>,
    /// The compute pipeline bound last, while it is still compiling.
    pub(crate) pending_compute: Option<PendingCompute>,
    /// Whether work was left out because its pipeline was compiling or stale.
    pub(crate) gap: bool,
    /// Submissions of the list since its `Reset`.
    pub(crate) submissions: u32,
    /// `(row, count, first position)`, one element per row.
    pub(crate) pending: Vec<(usize, u64, ListPosition)>,
    /// `(row, guest address)` of root views, classified when the list is submitted.
    pub(crate) addresses: Vec<(usize, u64)>,
    /// `(row, table)` of skipped dispatches, whose UAV slots are read when the list is
    /// submitted and the descriptors are the ones the GPU would have seen.
    pub(crate) tables: Vec<(usize, PendingTable)>,
}

impl ListSkips {
    /// Count a skip; `at` is only worked out for the first one of a row in this list.
    pub(crate) fn add(&mut self, row: usize, at: impl FnOnce() -> ListPosition) {
        match self.pending.iter_mut().find(|(r, ..)| *r == row) {
            Some((_, count, _)) => *count += 1,
            None => self.pending.push((row, 1, at())),
        }
    }

    /// Keep a table to read at submission. `false` when the row has no room left in this list;
    /// each row has its own limit, so that one cannot use up the space of the others.
    #[must_use]
    pub(crate) fn add_table(&mut self, row: usize, table: PendingTable) -> bool {
        let of_row = || self.tables.iter().filter(|(r, _)| *r == row);
        if of_row().any(|(_, t)| t.same_binding(&table)) {
            return true;
        }
        let room = of_row().count() < MAX_ROOTS_PER_ROW;
        if room {
            self.tables.push((row, table));
        }
        room
    }

    /// Keep a root view address to classify at submission, with the same limit per row.
    #[must_use]
    pub(crate) fn add_address(&mut self, row: usize, guest_va: u64) -> bool {
        if self.addresses.contains(&(row, guest_va)) {
            return true;
        }
        let room = self.addresses.iter().filter(|(r, _)| *r == row).count() < MAX_ROOTS_PER_ROW;
        if room {
            self.addresses.push((row, guest_va));
        }
        room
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

/// Whether anything was ever skipped or left out for a compiling/stale pipeline.
pub(crate) fn any_skip() -> bool {
    ANY_SKIP.load(Ordering::Acquire) || crate::pipeline_wait::any_gap()
}

/// What [`record`] wants done with a skip.
pub(crate) struct Recorded {
    pub(crate) row: usize,
    /// Look at the call and its bindings.
    pub(crate) wants_details: bool,
    /// The first skip of this row: [`announce`] it once the details are in.
    pub(crate) first: bool,
}

/// Count one recorded skip. `None` when the table is full.
pub(crate) fn record(
    pipeline: Option<&Arc<PipelineIdentity>>,
    stage: &'static str,
    reason: &'static str,
    indirect: bool,
) -> Option<Recorded> {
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
                indirect: 0,
                submitted: 0,
                first: None,
                last: None,
                calls: Vec::new(),
                writes: Vec::new(),
                roots: Vec::new(),
                origins: Vec::new(),
                has_tables: false,
                cut: false,
            });
            ledger.rows.len() - 1
        }
        None => {
            ledger.unlisted += 1;
            return None;
        }
    };
    let row = &mut ledger.rows[index];
    row.recorded += 1;
    row.indirect += u64::from(indirect);
    Some(Recorded {
        row: index,
        wants_details: row.recorded <= MAX_DETAILED_SKIPS_PER_ROW,
        first: row.recorded == 1 && index < MAX_FIRST_SKIP_LINES,
    })
}

/// Add what one skipped call was and had bound.
pub(crate) fn add_details(row: usize, call: String, bindings: Bindings, has_tables: bool) {
    let mut ledger = ledger();
    let Some(row) = ledger.rows.get_mut(row) else {
        return;
    };
    row.has_tables |= has_tables;
    let mut cut = bindings.cut;
    let mut merge = |into: &mut Vec<String>, from: Vec<String>, limit: usize| {
        for line in from {
            if into.contains(&line) {
                continue;
            }
            if into.len() < limit {
                into.push(line);
            } else {
                cut = true;
            }
        }
    };
    merge(&mut row.calls, vec![call], MAX_CALLS_PER_ROW);
    merge(&mut row.writes, bindings.writes, MAX_WRITES_PER_ROW);
    merge(&mut row.roots, bindings.roots, MAX_ROOTS_PER_ROW);
    row.cut |= cut;
}

/// Note that something a row should have listed was left out.
pub(crate) fn mark_cut(row: usize) {
    if let Some(row) = ledger().rows.get_mut(row) {
        row.cut = true;
    }
}

/// Add what the descriptor tables of skipped dispatches point at.
pub(crate) fn add_table_writes(row: usize, lines: Vec<String>) {
    let mut ledger = ledger();
    let Some(row) = ledger.rows.get_mut(row) else {
        return;
    };
    for line in lines {
        if row.writes.contains(&line) {
            continue;
        }
        if row.writes.len() < MAX_WRITES_PER_ROW {
            row.writes.push(line);
        } else {
            row.cut = true;
        }
    }
}

/// Add what the guest memory behind one root view address is.
pub(crate) fn add_origin(row: usize, line: String) {
    let mut ledger = ledger();
    if let Some(row) = ledger.rows.get_mut(row)
        && !row.origins.contains(&line)
    {
        if row.origins.len() < MAX_ROOTS_PER_ROW {
            row.origins.push(line);
        } else {
            row.cut = true;
        }
    }
}

/// `(reason, recorded, root lines)` of the rows of the pipeline `hash`.
#[cfg(test)]
pub(crate) fn rows_for_test(hash: [u8; 32]) -> Vec<(&'static str, u64, Vec<String>)> {
    ledger()
        .rows
        .iter()
        .filter(|row| row.pipeline.as_ref().is_some_and(|p| p.hash == hash))
        .map(|row| (row.reason, row.recorded, row.roots.clone()))
        .collect()
}

/// Skips, how many of them were indirect, and the calls of the rows of a pipeline.
#[cfg(test)]
pub(crate) fn calls_for_test(hash: [u8; 32]) -> Vec<(u64, u64, Vec<String>)> {
    ledger()
        .rows
        .iter()
        .filter(|row| row.pipeline.as_ref().is_some_and(|p| p.hash == hash))
        .map(|row| (row.recorded, row.indirect, row.calls.clone()))
        .collect()
}

/// Print a row when it is first skipped, before any submission is known.
pub(crate) fn announce(row: usize) {
    let ledger = ledger();
    if let Some(row) = ledger.rows.get(row) {
        eprint!("{}", describe(&ledger, row, "first skip"));
    }
}

/// Stamp the skips of one submitted command list.
pub(crate) fn submitted(pending: &[(usize, u64, ListPosition)], frame: u64, submission: u64) {
    let mut ledger = ledger();
    let mut newly_submitted = Vec::new();
    for &(index, count, at) in pending {
        if let Some(row) = ledger.rows.get_mut(index) {
            let position = SubmittedPosition {
                frame,
                submission,
                at,
            };
            if row.first.is_none() && index < MAX_FIRST_SKIP_LINES {
                newly_submitted.push(index);
            }
            row.submitted += count;
            row.first.get_or_insert(position);
            row.last = Some(position);
        }
    }
    // The first skip line is printed before the descriptor tables can be read.
    for index in newly_submitted {
        let row = &ledger.rows[index];
        eprint!("{}", describe(&ledger, row, "first submission"));
        eprint!("{}", counts(row));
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
        || "not submitted yet".to_owned(),
        |p| {
            // Dispatches are never inside a render pass: the number says how far the list was.
            let pass = if p.at.in_pass {
                format!("in-pass:{}", p.at.passes)
            } else {
                format!("after-passes:{}", p.at.passes)
            };
            format!(
                "frame:{} submission:{} {pass} op:{}",
                p.frame, p.submission, p.at.op
            )
        },
    )
}

/// One row with its shaders, calls and, for dispatches, bindings.
fn describe(ledger: &Ledger, row: &SkipRow, label: &str) -> String {
    let pipeline = row
        .pipeline
        .as_ref()
        .map_or_else(|| "unknown".to_owned(), |p| hex(&p.hash));
    let mut out = format!(
        "[nyxia-skip] {label} pipeline={pipeline} stage={} reason=\"{}\"\n",
        row.stage, row.reason
    );
    for (stage, digest) in row.pipeline.iter().flat_map(|p| &p.stages) {
        // No refusal: this stage translated, and the pipeline failed for another reason.
        let refusal = ledger
            .refusals
            .get(digest)
            .map_or_else(|| "none".to_owned(), |r| format!("\"{r}\""));
        let _ = writeln!(
            out,
            "[nyxia-skip]   shader {}={} refusal={refusal}",
            stage_name(*stage),
            hex(digest)
        );
    }
    for call in &row.calls {
        let _ = writeln!(out, "[nyxia-skip]   call: {call}");
    }
    if row.stage == "compute" {
        let tables_unread = row.has_tables && row.submitted == 0;
        if tables_unread {
            out.push_str("[nyxia-skip]   uav: descriptor tables are read at submission\n");
        } else if row.writes.is_empty() {
            out.push_str(if row.cut || row.recorded > MAX_DETAILED_SKIPS_PER_ROW {
                "[nyxia-skip]   uav: none listed, but not every binding was read\n"
            } else {
                "[nyxia-skip]   uav: none known on the CPU\n"
            });
        }
        for write in &row.writes {
            let _ = writeln!(out, "[nyxia-skip]   uav: {write}");
        }
        if row.roots.is_empty() {
            out.push_str("[nyxia-skip]   root: nothing bound\n");
        }
        for root in &row.roots {
            let _ = writeln!(out, "[nyxia-skip]   root: {root}");
        }
        for origin in &row.origins {
            let _ = writeln!(out, "[nyxia-skip]   origin: {origin}");
        }
    }
    if row.recorded > MAX_DETAILED_SKIPS_PER_ROW {
        let _ = writeln!(
            out,
            "[nyxia-skip]   calls and bindings are from the first {MAX_DETAILED_SKIPS_PER_ROW} \
             skips only"
        );
    }
    if row.cut {
        out.push_str("[nyxia-skip]   lists cut: more calls, slots or parameters exist\n");
    }
    out
}

fn counts(row: &SkipRow) -> String {
    format!(
        "[nyxia-skip]   recorded={} direct={} indirect={} submitted={} first=[{}] last=[{}]\n",
        row.recorded,
        row.recorded - row.indirect,
        row.indirect,
        row.submitted,
        position(row.first),
        position(row.last)
    )
}

fn table(ledger: &Ledger) -> String {
    let total: u64 = ledger.rows.iter().map(|row| row.recorded).sum();
    let mut out = format!(
        "[nyxia-skip] summary rows={} recorded={total} unlisted={}\n",
        ledger.rows.len(),
        ledger.unlisted
    );
    for row in &ledger.rows {
        out.push_str(&describe(ledger, row, "row"));
        out.push_str(&counts(row));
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
