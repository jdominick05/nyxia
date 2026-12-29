//! Persistent canonical PSO usage history and the predictive prewarm source built on it.
//!
//! Games rebuild the same pipelines every launch, and the order in which they are first *bound*
//! is remarkably stable. This module records that order across sessions in a small journal file
//! and uses it to prewarm exactly the pipelines a previous run needed, in the order it needed
//! them, through the bounded `crate::pipeline_prewarm` pool. Demand compilation stays the
//! correctness path: the journal is only a hint, and every failure mode (missing, corrupt,
//! oversized or version-mismatched file) degrades to an empty journal and plain lazy compilation.
//!
//! # Identity
//!
//! A [`PipelineUsageKey`] is a domain-separated BLAKE3-256 digest of everything that determines
//! the host pipelines a canonical template can create plus a *content* digest of the root
//! signature, never the session-local `RootSignatureId` handle. Graphics, mesh and compute
//! digests all hash the **raw guest bytecode** BLAKE3 digests (graphics and mesh: producer
//! shader plus the optional pixel shader) and fixed-function state plus the base root
//! signature, so every PSO family is identifiable before it is translated (#783, deferred
//! translation). Two launches that build the same pipeline over the
//! same root-signature layout therefore agree on the key even though the handle numbers differ.
//! Graphics pipelines add a one-byte variant discriminator (the primitive topology that was
//! actually bound) so each topology variant is ranked on its own; mesh and compute use variant `0`.
//!
//! # Versioning
//!
//! File version 2 orphans every version-1 journal (the load fails closed to an empty journal and
//! lazy compilation) because compute identity moved from translated-SPIR-V to raw-bytecode keys.
//! Digest domains are versioned per pipeline family: compute (stage 1), mesh (stage 2) and
//! graphics (stage 3) are all on `v2`. Entries of a family whose domain changed simply never
//! match a live template and age out after [`PRUNE_UNBOUND_SESSIONS`] unbound sessions, so no
//! further file version bump is needed.
//!
//! # File format (v2)
//!
//! ```text
//! header   32 B  magic "NYXPUSG1" | version u32 | session u32 | entry_count u32 | 12 B reserved
//! records  64 B  digest[32] | variant u8 | stage u8 | pad u16 | min_first_bind_seq u32
//!                | bind_count u64 | sessions_bound u32 | last_seen_session u32 | 8 B reserved
//! trailer  32 B  BLAKE3 of every preceding byte
//! ```
//!
//! All integers are little-endian. Records are written in priority order. The file is capped at
//! [`MAX_USAGE_ENTRIES`] records (about 5 MiB).
//!
//! # Ranking and pruning
//!
//! Priority is `min_first_bind_seq` ascending (the earliest any session needed the pipeline),
//! then cumulative saturating `bind_count` descending (every demand resolution of the variant at
//! `SetPipelineState` or draw time, so hot pipelines outrank rarely used ones). Entries not bound
//! for [`PRUNE_UNBOUND_SESSIONS`] consecutive sessions are dropped, and the lowest-priority tail is
//! evicted when the hard entry cap is reached, so the journal cannot grow without bound.
//!
//! # Concurrency
//!
//! The hot path (`UsageTracker::note_bind`) is a handful of relaxed atomics on a per-variant
//! `UsageSlot`; the journal's slot-map mutex is taken only the first time a variant is bound.
//! No journal lock is ever held across host pipeline creation or while taking a template lock.
//! Several processes sharing one file degrade to last-writer-wins, which is acceptable for hints.

use std::collections::{HashMap, HashSet};
use std::fmt::Debug;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use gantry_host_api::pipeline::PrimitiveTopology;

use crate::mesh_compute_templates::{ComputePipelineTemplate, MeshPipelineTemplate};
use crate::pipeline::{GraphicsPipelineTemplate, MaterializeKind};
use crate::pipeline_flight::FlightRole;
use crate::pipeline_prewarm::{EnqueueOutcome, PipelinePrewarmPool, PrewarmTarget};
use crate::shader::InlineStaticSampler;

/// File magic of the usage journal.
pub const USAGE_MAGIC: [u8; 8] = *b"NYXPUSG1";
/// Current usage journal format version.
pub const USAGE_FORMAT_VERSION: u32 = 2;
/// Header length in bytes.
pub const USAGE_HEADER_LEN: usize = 32;
/// Fixed record length in bytes.
pub const USAGE_RECORD_LEN: usize = 64;
/// Trailing whole-file BLAKE3 checksum length in bytes.
pub const USAGE_CHECKSUM_LEN: usize = 32;
/// Hard cap on persisted entries.
pub const MAX_USAGE_ENTRIES: usize = 80_000;
/// Hard cap on the journal file size in bytes (header + full records + checksum).
pub const MAX_USAGE_FILE_BYTES: usize =
    USAGE_HEADER_LEN + MAX_USAGE_ENTRIES * USAGE_RECORD_LEN + USAGE_CHECKSUM_LEN;
/// Entries unbound for this many consecutive sessions are pruned.
pub const PRUNE_UNBOUND_SESSIONS: u32 = 8;
/// Default per-session cap on journal-driven prewarm candidates (`NYXIA_PREWARM_USAGE_CAP`).
pub const DEFAULT_PREWARM_USAGE_CAP: usize = 4096;
/// Suffix appended to the pipeline cache path to name the usage journal.
pub const USAGE_FILE_SUFFIX: &str = ".pipeline_usage.bin";

/// Number of distinct variant discriminators (one per [`PrimitiveTopology`]).
const VARIANT_COUNT: usize = 6;
const SEQ_UNSET: u32 = u32::MAX;

/// Derive the sibling `<pipeline-cache>.pipeline_usage.bin` path for a pipeline cache file.
#[must_use]
pub fn sibling_pipeline_usage_path(pipeline_cache_path: &Path) -> PathBuf {
    let mut name = pipeline_cache_path.as_os_str().to_os_string();
    name.push(USAGE_FILE_SUFFIX);
    PathBuf::from(name)
}

/// Parse `NYXIA_PIPELINE_USAGE_DISABLE`: only explicit truthy values disable the journal.
#[must_use]
pub fn parse_usage_disable(raw: Option<&str>) -> bool {
    raw.is_some_and(|text| {
        matches!(
            text.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

/// Whether `NYXIA_PIPELINE_USAGE_DISABLE` turns the usage journal off (A/B diagnostic toggle).
#[must_use]
pub fn usage_journal_disabled() -> bool {
    parse_usage_disable(
        std::env::var("NYXIA_PIPELINE_USAGE_DISABLE")
            .ok()
            .as_deref(),
    )
}

/// Parse `NYXIA_PREWARM_USAGE_CAP`: a non-negative integer clamped to [`MAX_USAGE_ENTRIES`]
/// (`0` keeps recording but never prewarms); unset or unparsable falls back to the default.
#[must_use]
pub fn parse_prewarm_usage_cap(raw: Option<&str>) -> usize {
    raw.and_then(|text| text.trim().parse::<usize>().ok())
        .map_or(DEFAULT_PREWARM_USAGE_CAP, |n| n.min(MAX_USAGE_ENTRIES))
}

/// Read `NYXIA_PREWARM_USAGE_CAP`.
#[must_use]
pub fn prewarm_usage_cap_from_env() -> usize {
    parse_prewarm_usage_cap(std::env::var("NYXIA_PREWARM_USAGE_CAP").ok().as_deref())
}

/// Pipeline family of a usage record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum UsageStage {
    /// Vertex + pixel graphics pipeline.
    Graphics = 0,
    /// Mesh-only pipeline.
    Mesh = 1,
    /// Compute pipeline.
    Compute = 2,
}

impl UsageStage {
    const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Graphics),
            1 => Some(Self::Mesh),
            2 => Some(Self::Compute),
            _ => None,
        }
    }

    /// BLAKE3 `derive_key` context separating the digest domains of each pipeline family.
    const fn domain(self) -> &'static str {
        match self {
            Self::Graphics => "nyxia pipeline usage v2 graphics",
            Self::Mesh => "nyxia pipeline usage v2 mesh",
            Self::Compute => "nyxia pipeline usage v2 compute",
        }
    }
}

/// Stable one-byte variant discriminator of a graphics topology variant.
#[must_use]
pub const fn topology_code(topology: PrimitiveTopology) -> u8 {
    match topology {
        PrimitiveTopology::PointList => 0,
        PrimitiveTopology::LineList => 1,
        PrimitiveTopology::LineStrip => 2,
        PrimitiveTopology::TriangleList => 3,
        PrimitiveTopology::TriangleStrip => 4,
        PrimitiveTopology::RectList => 5,
    }
}

/// Inverse of [`topology_code`].
#[must_use]
pub const fn topology_from_code(code: u8) -> Option<PrimitiveTopology> {
    match code {
        0 => Some(PrimitiveTopology::PointList),
        1 => Some(PrimitiveTopology::LineList),
        2 => Some(PrimitiveTopology::LineStrip),
        3 => Some(PrimitiveTopology::TriangleList),
        4 => Some(PrimitiveTopology::TriangleStrip),
        5 => Some(PrimitiveTopology::RectList),
        _ => None,
    }
}

/// Canonical, cross-session-stable identity of one bindable pipeline variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PipelineUsageKey {
    /// Domain-separated BLAKE3-256 digest of the canonical pipeline description.
    pub digest: [u8; 32],
    /// Variant discriminator: [`topology_code`] for graphics, `0` for mesh and compute.
    pub variant: u8,
}

impl PipelineUsageKey {
    /// Key of the `topology` variant of a canonical graphics pipeline digest.
    #[must_use]
    pub const fn graphics(digest: [u8; 32], topology: PrimitiveTopology) -> Self {
        Self {
            digest,
            variant: topology_code(topology),
        }
    }

    /// Key of a mesh or compute pipeline digest (single variant).
    #[must_use]
    pub const fn single(digest: [u8; 32]) -> Self {
        Self { digest, variant: 0 }
    }
}

/// Incremental builder of a domain-separated canonical usage digest.
///
/// Every field is length-prefixed with its label so concatenation ambiguities cannot alias two
/// different descriptions. Fixed-function state is hashed through its derived `Debug` form: that
/// is deterministic for one pinned `gantry-host-api` revision, and a revision bump merely orphans
/// old entries (a harmless hint miss).
pub(crate) struct UsageDigestBuilder {
    hasher: blake3::Hasher,
}

impl UsageDigestBuilder {
    pub(crate) fn new(stage: UsageStage) -> Self {
        Self {
            hasher: blake3::Hasher::new_derive_key(stage.domain()),
        }
    }

    pub(crate) fn field(&mut self, label: &str, bytes: &[u8]) -> &mut Self {
        self.hasher.update(&(label.len() as u64).to_le_bytes());
        self.hasher.update(label.as_bytes());
        self.hasher.update(&(bytes.len() as u64).to_le_bytes());
        self.hasher.update(bytes);
        self
    }

    pub(crate) fn debug_field<T: Debug + ?Sized>(&mut self, label: &str, value: &T) -> &mut Self {
        let text = format!("{value:?}");
        self.field(label, text.as_bytes())
    }

    pub(crate) fn finish(&self) -> [u8; 32] {
        *self.hasher.finalize().as_bytes()
    }
}

/// Content digest of an effective root signature: the canonical encoded base layout plus any
/// inline static samplers appended to it. Independent of the session-local `RootSignatureId`.
#[must_use]
pub(crate) fn root_signature_content_digest(
    encoded_layout: &[u8],
    inline_samplers: &[InlineStaticSampler],
) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new_derive_key("nyxia pipeline usage v1 root signature");
    hasher.update(&(encoded_layout.len() as u64).to_le_bytes());
    hasher.update(encoded_layout);
    hasher.update(&(inline_samplers.len() as u64).to_le_bytes());
    for sampler in inline_samplers {
        for word in sampler.words {
            hasher.update(&word.to_le_bytes());
        }
        hasher.update(&[u8::from(sampler.is_compare)]);
    }
    *hasher.finalize().as_bytes()
}

/// Content digest of an effective root signature that additionally hashes normalized per-parameter
/// and per-static-sampler shader visibilities ONLY when `rs` holds a stage-disjoint register
/// duplicate.
///
/// Signatures without a stage-disjoint duplicate return the exact [`root_signature_content_digest`]
/// so existing `.pipeline_usage.bin` history entries remain warm. Signatures that do hold a
/// stage-disjoint duplicate use a distinct key domain and include the normalized visibility table
/// so two layouts that differ only in which stage owns a duplicated register never alias.
#[must_use]
pub(crate) fn root_signature_content_digest_with_visibilities(
    rs: &crate::root_sig::NyrsRootSignature,
    encoded_layout: &[u8],
    inline_samplers: &[InlineStaticSampler],
    visibilities: Option<&crate::root_sig_host::RootSignatureVisibilities>,
) -> [u8; 32] {
    if !crate::root_sig_host::has_stage_disjoint_duplicate(rs, visibilities) {
        return root_signature_content_digest(encoded_layout, inline_samplers);
    }
    let Some(vis) = visibilities else {
        return root_signature_content_digest(encoded_layout, inline_samplers);
    };
    let mut hasher =
        blake3::Hasher::new_derive_key("nyxia pipeline usage v1 root signature visibilities");
    hasher.update(&(encoded_layout.len() as u64).to_le_bytes());
    hasher.update(encoded_layout);
    hasher.update(&(inline_samplers.len() as u64).to_le_bytes());
    for sampler in inline_samplers {
        for word in sampler.words {
            hasher.update(&word.to_le_bytes());
        }
        hasher.update(&[u8::from(sampler.is_compare)]);
    }
    hasher.update(&(rs.parameters.len() as u64).to_le_bytes());
    for i in 0..rs.parameters.len() {
        hasher.update(&vis.param(i).to_le_bytes());
    }
    hasher.update(&(rs.static_samplers.len() as u64).to_le_bytes());
    for i in 0..rs.static_samplers.len() {
        hasher.update(&vis.static_sampler(i).to_le_bytes());
    }
    *hasher.finalize().as_bytes()
}

// ---------------------------------------------------------------------------------------------
// File format
// ---------------------------------------------------------------------------------------------

/// One persisted usage record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UsageEntry {
    /// Pipeline variant identity.
    pub key: PipelineUsageKey,
    /// Pipeline family.
    pub stage: UsageStage,
    /// Smallest per-session first-bind sequence number over every session that bound it.
    pub min_first_bind_seq: u32,
    /// Cumulative saturating bind count.
    pub bind_count: u64,
    /// Number of sessions that bound it.
    pub sessions_bound: u32,
    /// Session counter of the most recent session that bound it.
    pub last_seen_session: u32,
}

/// Ascending prewarm priority: earliest first bind first, then most frequently bound.
fn priority_cmp(a: &UsageEntry, b: &UsageEntry) -> std::cmp::Ordering {
    a.min_first_bind_seq
        .cmp(&b.min_first_bind_seq)
        .then(b.bind_count.cmp(&a.bind_count))
        .then(a.key.digest.cmp(&b.key.digest))
        .then(a.key.variant.cmp(&b.key.variant))
}

/// Decoded journal file.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UsageFile {
    /// Session counter persisted by the last writer.
    pub session: u32,
    /// Entries in priority order.
    pub entries: Vec<UsageEntry>,
}

/// Why a journal file was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UsageFormatError {
    /// Shorter than header + checksum, or the length disagrees with the entry count.
    Truncated,
    /// Larger than [`MAX_USAGE_FILE_BYTES`] or declaring more than [`MAX_USAGE_ENTRIES`].
    Oversized,
    /// Wrong magic.
    BadMagic,
    /// Unsupported format version.
    VersionMismatch,
    /// Whole-file checksum mismatch.
    BadChecksum,
    /// A record carried an unknown stage or an out-of-range variant.
    BadRecord,
    /// Two records shared one key.
    DuplicateKey,
}

fn read_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"))
}

fn read_u64(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().expect("8 bytes"))
}

/// Serialize `entries` (truncated to [`MAX_USAGE_ENTRIES`] in the given order).
#[must_use]
pub fn encode_usage_file(session: u32, entries: &[UsageEntry]) -> Vec<u8> {
    let entries = &entries[..entries.len().min(MAX_USAGE_ENTRIES)];
    let mut out = Vec::with_capacity(
        USAGE_HEADER_LEN + entries.len() * USAGE_RECORD_LEN + USAGE_CHECKSUM_LEN,
    );
    out.extend_from_slice(&USAGE_MAGIC);
    out.extend_from_slice(&USAGE_FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&session.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    out.extend_from_slice(&[0u8; 12]);
    for e in entries {
        out.extend_from_slice(&e.key.digest);
        out.push(e.key.variant);
        out.push(e.stage as u8);
        out.extend_from_slice(&[0u8; 2]);
        out.extend_from_slice(&e.min_first_bind_seq.to_le_bytes());
        out.extend_from_slice(&e.bind_count.to_le_bytes());
        out.extend_from_slice(&e.sessions_bound.to_le_bytes());
        out.extend_from_slice(&e.last_seen_session.to_le_bytes());
        out.extend_from_slice(&[0u8; 8]);
    }
    let checksum = blake3::hash(&out);
    out.extend_from_slice(checksum.as_bytes());
    out
}

/// Validate and decode a journal file. Any defect rejects the whole file.
pub fn decode_usage_file(bytes: &[u8]) -> Result<UsageFile, UsageFormatError> {
    if bytes.len() > MAX_USAGE_FILE_BYTES {
        return Err(UsageFormatError::Oversized);
    }
    if bytes.len() < USAGE_HEADER_LEN + USAGE_CHECKSUM_LEN {
        return Err(UsageFormatError::Truncated);
    }
    if bytes[..8] != USAGE_MAGIC {
        return Err(UsageFormatError::BadMagic);
    }
    if read_u32(bytes, 8) != USAGE_FORMAT_VERSION {
        return Err(UsageFormatError::VersionMismatch);
    }
    let session = read_u32(bytes, 12);
    let count = read_u32(bytes, 16) as usize;
    if count > MAX_USAGE_ENTRIES {
        return Err(UsageFormatError::Oversized);
    }
    if bytes.len() != USAGE_HEADER_LEN + count * USAGE_RECORD_LEN + USAGE_CHECKSUM_LEN {
        return Err(UsageFormatError::Truncated);
    }
    let body_end = bytes.len() - USAGE_CHECKSUM_LEN;
    if blake3::hash(&bytes[..body_end]).as_bytes() != &bytes[body_end..] {
        return Err(UsageFormatError::BadChecksum);
    }
    let mut seen = HashSet::with_capacity(count);
    let mut entries = Vec::with_capacity(count);
    for i in 0..count {
        let at = USAGE_HEADER_LEN + i * USAGE_RECORD_LEN;
        let mut digest = [0u8; 32];
        digest.copy_from_slice(&bytes[at..at + 32]);
        let variant = bytes[at + 32];
        let stage = UsageStage::from_u8(bytes[at + 33]).ok_or(UsageFormatError::BadRecord)?;
        let variant_ok = match stage {
            UsageStage::Graphics => usize::from(variant) < VARIANT_COUNT,
            UsageStage::Mesh | UsageStage::Compute => variant == 0,
        };
        if !variant_ok {
            return Err(UsageFormatError::BadRecord);
        }
        let key = PipelineUsageKey { digest, variant };
        if !seen.insert(key) {
            return Err(UsageFormatError::DuplicateKey);
        }
        entries.push(UsageEntry {
            key,
            stage,
            min_first_bind_seq: read_u32(bytes, at + 36),
            bind_count: read_u64(bytes, at + 40),
            sessions_bound: read_u32(bytes, at + 48),
            last_seen_session: read_u32(bytes, at + 52),
        });
    }
    entries.sort_by(priority_cmp);
    Ok(UsageFile { session, entries })
}

/// What happened when loading a journal file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UsageLoadStatus {
    /// Valid file loaded.
    Loaded,
    /// File does not exist (first run).
    Missing,
    /// Bad magic, truncated, bad checksum, or invalid records.
    Corrupt,
    /// File exceeded the hard size/entry cap.
    Oversized,
    /// Written by an incompatible format version.
    VersionMismatch,
    /// The file could not be read.
    ReadFailed,
}

impl UsageLoadStatus {
    /// Stable, privacy-safe status token.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Loaded => "loaded",
            Self::Missing => "missing",
            Self::Corrupt => "corrupt",
            Self::Oversized => "oversized",
            Self::VersionMismatch => "version_mismatch",
            Self::ReadFailed => "read_failed",
        }
    }
}

/// Privacy-safe outcome of [`PipelineUsageJournal::load_from_path`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UsageLoadOutcome {
    /// Load status.
    pub status: UsageLoadStatus,
    /// Bytes read from disk.
    pub file_bytes: u64,
    /// Entries accepted into the journal.
    pub entries: u32,
}

/// One session-local observation merged into the persisted history at save time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UsageObservation {
    /// Pipeline variant identity.
    pub key: PipelineUsageKey,
    /// Pipeline family.
    pub stage: UsageStage,
    /// Session-local first-bind sequence number.
    pub first_seq: u32,
    /// Binds this session (at least `1`).
    pub binds: u64,
}

/// Merge this session's `observed` binds into `baseline`, prune stale entries and enforce the
/// hard entry cap. Pure and idempotent for a fixed `baseline`, so repeated checkpoints within one
/// session never double count.
#[must_use]
pub fn merge_usage(
    baseline: &[UsageEntry],
    session: u32,
    observed: &[UsageObservation],
) -> Vec<UsageEntry> {
    let mut map: HashMap<PipelineUsageKey, UsageEntry> =
        baseline.iter().map(|e| (e.key, *e)).collect();
    for obs in observed.iter().filter(|o| o.binds > 0) {
        let entry = map.entry(obs.key).or_insert(UsageEntry {
            key: obs.key,
            stage: obs.stage,
            min_first_bind_seq: obs.first_seq,
            bind_count: 0,
            sessions_bound: 0,
            last_seen_session: 0,
        });
        entry.min_first_bind_seq = entry.min_first_bind_seq.min(obs.first_seq);
        entry.bind_count = entry.bind_count.saturating_add(obs.binds);
        entry.sessions_bound = entry.sessions_bound.saturating_add(1);
        entry.last_seen_session = session;
    }
    let mut merged: Vec<UsageEntry> = map
        .into_values()
        .filter(|e| session.saturating_sub(e.last_seen_session) < PRUNE_UNBOUND_SESSIONS)
        .collect();
    merged.sort_by(priority_cmp);
    merged.truncate(MAX_USAGE_ENTRIES);
    merged
}

// ---------------------------------------------------------------------------------------------
// Journal
// ---------------------------------------------------------------------------------------------

const SLOT_PREWARMED: u8 = 1;
const SLOT_BOUND: u8 = 2;

/// Per-variant, per-session usage counters shared by every template instance with the same key.
pub(crate) struct UsageSlot {
    stage: UsageStage,
    first_seq: AtomicU32,
    binds: AtomicU64,
    /// `SLOT_PREWARMED` / `SLOT_BOUND` bits driving the exactly-once prewarm accounting.
    state: AtomicU8,
}

impl UsageSlot {
    fn new(stage: UsageStage) -> Self {
        Self {
            stage,
            first_seq: AtomicU32::new(SEQ_UNSET),
            binds: AtomicU64::new(0),
            state: AtomicU8::new(0),
        }
    }

    fn note_bind(&self, journal: &PipelineUsageJournal) {
        if self.binds.fetch_add(1, Ordering::Relaxed) == 0 {
            // Only the thread observing the 0 -> 1 transition allocates the sequence number.
            let seq = journal
                .next_seq
                .fetch_add(1, Ordering::Relaxed)
                .min(SEQ_UNSET - 1);
            self.first_seq.store(seq, Ordering::Release);
            let prev = self.state.fetch_or(SLOT_BOUND, Ordering::AcqRel);
            if prev == SLOT_PREWARMED {
                crate::trace::record_usage_journal_prewarmed_before_bind();
            }
        }
        journal.mark_dirty();
    }

    fn note_prewarm_compiled(&self) {
        // Raise the unused gauge BEFORE publishing the PREWARMED bit: a first bind that observes
        // the bit then decrements a gauge that is already counted, so the saturating decrement
        // can never run against a still-zero gauge and leak a +1.
        crate::trace::record_usage_journal_prewarm_compiled();
        if self.state.fetch_or(SLOT_PREWARMED, Ordering::AcqRel) != 0 {
            // Already prewarmed (a repeat job) or already bound first: this compile is not a new
            // "prewarmed, not yet bound" pipeline, so take the speculative increment back.
            crate::trace::record_usage_journal_prewarm_revoked();
        }
    }
}

/// Shared stop/urgent-flush wakeup signal registered by the background journal saver.
pub type UrgentFlushSignal = Arc<(Mutex<bool>, Condvar)>;

/// Process-wide usage history: the loaded baseline (prewarm source) plus this session's
/// observations (recorder).
pub struct PipelineUsageJournal {
    baseline: Vec<UsageEntry>,
    session: u32,
    /// Persisted entries by canonical digest: `(variant, priority rank)`, ascending rank.
    index: HashMap<[u8; 32], Vec<(u8, u32)>>,
    prewarm_cap: usize,
    next_seq: AtomicU32,
    slots: Mutex<HashMap<PipelineUsageKey, Arc<UsageSlot>>>,
    dirty: AtomicBool,
    urgent_flush_pending: AtomicBool,
    urgent_flush_signal: Mutex<Option<UrgentFlushSignal>>,
    slow_demand_flushes: AtomicU64,
}

impl Debug for PipelineUsageJournal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PipelineUsageJournal")
            .field("loaded_entries", &self.baseline.len())
            .field("session", &self.session)
            .field("prewarm_cap", &self.prewarm_cap)
            .finish_non_exhaustive()
    }
}

impl PipelineUsageJournal {
    /// A journal with no history (first run, or any load failure). Records but never prewarms.
    #[must_use]
    pub fn empty(prewarm_cap: usize) -> Self {
        Self::from_file(UsageFile::default(), prewarm_cap)
    }

    /// Build a journal over an already decoded file.
    #[must_use]
    pub fn from_file(file: UsageFile, prewarm_cap: usize) -> Self {
        let mut baseline = file.entries;
        baseline.sort_by(priority_cmp);
        baseline.truncate(MAX_USAGE_ENTRIES);
        let mut index: HashMap<[u8; 32], Vec<(u8, u32)>> = HashMap::new();
        for (rank, entry) in baseline.iter().enumerate() {
            index
                .entry(entry.key.digest)
                .or_default()
                .push((entry.key.variant, rank as u32));
        }
        Self {
            baseline,
            session: file.session.saturating_add(1),
            index,
            prewarm_cap: prewarm_cap.min(MAX_USAGE_ENTRIES),
            next_seq: AtomicU32::new(0),
            slots: Mutex::new(HashMap::new()),
            dirty: AtomicBool::new(false),
            urgent_flush_pending: AtomicBool::new(false),
            urgent_flush_signal: Mutex::new(None),
            slow_demand_flushes: AtomicU64::new(0),
        }
    }

    /// Load `path`, failing closed to an empty journal on any defect (never panics, never
    /// returns an error: a bad hint file must not fail launch).
    #[must_use]
    pub fn load_from_path(path: &Path, prewarm_cap: usize) -> (Self, UsageLoadOutcome) {
        let fail = |status, file_bytes| {
            (
                Self::empty(prewarm_cap),
                UsageLoadOutcome {
                    status,
                    file_bytes,
                    entries: 0,
                },
            )
        };
        let file = match std::fs::File::open(path) {
            Ok(f) => f,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return fail(UsageLoadStatus::Missing, 0);
            }
            Err(_) => return fail(UsageLoadStatus::ReadFailed, 0),
        };
        let mut bytes = Vec::new();
        // Read one byte past the cap so an oversized file is detected without slurping it.
        if file
            .take(MAX_USAGE_FILE_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .is_err()
        {
            return fail(UsageLoadStatus::ReadFailed, 0);
        }
        let file_bytes = bytes.len() as u64;
        match decode_usage_file(&bytes) {
            Ok(decoded) => {
                let entries = decoded.entries.len() as u32;
                (
                    Self::from_file(decoded, prewarm_cap),
                    UsageLoadOutcome {
                        status: UsageLoadStatus::Loaded,
                        file_bytes,
                        entries,
                    },
                )
            }
            Err(UsageFormatError::Oversized) => fail(UsageLoadStatus::Oversized, file_bytes),
            Err(UsageFormatError::VersionMismatch) => {
                fail(UsageLoadStatus::VersionMismatch, file_bytes)
            }
            Err(_) => fail(UsageLoadStatus::Corrupt, file_bytes),
        }
    }

    /// Entries loaded from disk.
    #[must_use]
    pub fn loaded_entries(&self) -> usize {
        self.baseline.len()
    }

    /// The session counter this journal will persist.
    #[must_use]
    pub fn session(&self) -> u32 {
        self.session
    }

    /// Per-session prewarm candidate cap.
    #[must_use]
    pub fn prewarm_cap(&self) -> usize {
        self.prewarm_cap
    }

    /// Whether anything changed since the last [`Self::take_save_bytes`].
    #[must_use]
    pub fn is_dirty(&self) -> bool {
        self.dirty.load(Ordering::Acquire)
    }

    /// Mark the journal dirty (also the recovery path after a failed save).
    ///
    /// The store is unconditional on purpose: skipping it when a stale relaxed load still reads
    /// `true` could lose a bind that a racing checkpoint's `swap(false)` + snapshot did not see.
    pub fn mark_dirty(&self) {
        self.dirty.store(true, Ordering::Release);
    }

    /// Register the background saver's `(stop_mutex, condvar)` signal so slow (`>=1s`) demand
    /// compiles can trigger an immediate debounced checkpoint write without waiting for the
    /// periodic 30s interval.
    pub fn register_urgent_flush_signal(&self, signal: UrgentFlushSignal) {
        *self
            .urgent_flush_signal
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = Some(signal);
        if self.urgent_flush_pending.load(Ordering::Acquire) {
            self.wake_urgent_flush_listener();
        }
    }

    /// Detach the background saver's signal on teardown.
    pub fn clear_urgent_flush_signal(&self) {
        *self
            .urgent_flush_signal
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = None;
    }

    /// Request an urgent debounced flush (e.g. after a `>=1s` demand compile).
    pub fn notify_urgent_flush(&self) {
        self.urgent_flush_pending.store(true, Ordering::Release);
        self.wake_urgent_flush_listener();
    }

    fn wake_urgent_flush_listener(&self) {
        let signal = self
            .urgent_flush_signal
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        if let Some(sig) = signal {
            let (lock, cvar) = &*sig;
            let _guard = lock.lock().unwrap_or_else(|p| p.into_inner());
            cvar.notify_all();
        }
    }

    /// Whether an urgent flush has been requested and not yet serviced.
    #[must_use]
    pub fn has_urgent_flush(&self) -> bool {
        self.urgent_flush_pending.load(Ordering::Acquire)
    }

    /// Clear the urgent-flush flag before performing the debounced checkpoint write.
    pub fn clear_urgent_flush(&self) {
        self.urgent_flush_pending.store(false, Ordering::Release);
    }

    /// Record one completed urgent flush triggered by a slow (`>=1s`) demand compile.
    pub fn record_slow_demand_flush(&self) {
        self.slow_demand_flushes.fetch_add(1, Ordering::Relaxed);
    }

    /// Number of completed urgent flushes triggered by slow (`>=1s`) demand compiles.
    #[must_use]
    pub fn slow_demand_flushes(&self) -> u64 {
        self.slow_demand_flushes.load(Ordering::Relaxed)
    }

    /// Record one bind of `key` directly (callers without a template: diagnostics and tests).
    /// Returns `false` when the session already tracks the maximum number of distinct variants.
    pub fn record_bind(&self, key: PipelineUsageKey, stage: UsageStage) -> bool {
        match self.slot_for(key, stage) {
            Some(slot) => {
                slot.note_bind(self);
                true
            }
            None => false,
        }
    }

    /// Persisted `(variant, rank)` records for a canonical digest, ascending rank.
    fn lookup(&self, digest: &[u8; 32]) -> &[(u8, u32)] {
        self.index.get(digest).map_or(&[], Vec::as_slice)
    }

    fn slot_for(&self, key: PipelineUsageKey, stage: UsageStage) -> Option<Arc<UsageSlot>> {
        let mut slots = self.slots.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(slot) = slots.get(&key) {
            return Some(Arc::clone(slot));
        }
        if slots.len() >= MAX_USAGE_ENTRIES {
            return None;
        }
        let slot = Arc::new(UsageSlot::new(stage));
        slots.insert(key, Arc::clone(&slot));
        Some(slot)
    }

    /// Session-local observations (variants bound at least once).
    #[must_use]
    pub fn observations(&self) -> Vec<UsageObservation> {
        self.collect_observations().0
    }

    /// Observations plus whether any bound slot is still between its first-bind counter
    /// increment and its sequence-number store (so a snapshot cannot include it yet).
    fn collect_observations(&self) -> (Vec<UsageObservation>, bool) {
        let slots = self.slots.lock().unwrap_or_else(|p| p.into_inner());
        let mut in_flight = false;
        let observed = slots
            .iter()
            .filter_map(|(key, slot)| {
                let binds = slot.binds.load(Ordering::Acquire);
                let first_seq = slot.first_seq.load(Ordering::Acquire);
                if binds > 0 && first_seq == SEQ_UNSET {
                    in_flight = true;
                    return None;
                }
                (binds > 0).then_some(UsageObservation {
                    key: *key,
                    stage: slot.stage,
                    first_seq,
                    binds,
                })
            })
            .collect();
        (observed, in_flight)
    }

    /// Serialize the merged history if anything changed since the last call, clearing the dirty
    /// flag. Callers persist the bytes atomically and call [`Self::mark_dirty`] if the write
    /// fails. Merging is always against the immutable loaded baseline, so repeated checkpoints
    /// within a session never double count. A first bind that is still in flight re-marks the
    /// journal dirty so the next checkpoint picks it up.
    #[must_use]
    pub fn take_save_bytes(&self) -> Option<Vec<u8>> {
        if !self.dirty.swap(false, Ordering::AcqRel) {
            return None;
        }
        let (observed, in_flight) = self.collect_observations();
        if in_flight {
            self.mark_dirty();
        }
        if observed.is_empty() {
            return None;
        }
        let merged = merge_usage(&self.baseline, self.session, &observed);
        Some(encode_usage_file(self.session, &merged))
    }
}

// ---------------------------------------------------------------------------------------------
// Template-side tracker
// ---------------------------------------------------------------------------------------------

/// Usage identity of one canonical template, owned by the template itself.
pub(crate) struct UsageTracker {
    journal: Arc<PipelineUsageJournal>,
    digest: [u8; 32],
    stage: UsageStage,
    slots: [OnceLock<Option<Arc<UsageSlot>>>; VARIANT_COUNT],
    /// Variants the journal had a persisted record for when this template was created.
    known: u8,
    /// Variants this tracker enqueued for journal prewarm.
    enqueued: AtomicU8,
}

impl UsageTracker {
    pub(crate) fn new(
        journal: &Arc<PipelineUsageJournal>,
        digest: [u8; 32],
        stage: UsageStage,
    ) -> Self {
        let known = journal
            .lookup(&digest)
            .iter()
            .fold(0u8, |mask, (variant, _)| mask | (1 << variant));
        Self {
            journal: Arc::clone(journal),
            digest,
            stage,
            slots: std::array::from_fn(|_| OnceLock::new()),
            known,
            enqueued: AtomicU8::new(0),
        }
    }

    /// The canonical digest (test and diagnostics hook).
    #[cfg(test)]
    pub(crate) fn digest(&self) -> [u8; 32] {
        self.digest
    }

    /// Whether the loaded usage journal had any persisted record for this template.
    #[inline]
    pub(crate) fn has_known_variants(&self) -> bool {
        self.known != 0
    }

    fn slot(&self, variant: u8) -> Option<&Arc<UsageSlot>> {
        self.slots
            .get(usize::from(variant))?
            .get_or_init(|| {
                self.journal.slot_for(
                    PipelineUsageKey {
                        digest: self.digest,
                        variant,
                    },
                    self.stage,
                )
            })
            .as_ref()
    }

    /// Record a successful demand bind of `variant` (hot path: relaxed atomics only).
    pub(crate) fn note_bind(&self, variant: u8) {
        if let Some(slot) = self.slot(variant) {
            slot.note_bind(&self.journal);
        }
    }

    /// Request an urgent debounced checkpoint flush of the attached usage journal.
    pub(crate) fn notify_urgent_flush(&self) {
        self.journal.notify_urgent_flush();
    }

    /// Record a demand compile (the caller stalled on a host create) of `variant`.
    pub(crate) fn note_demand_compile(&self, variant: u8) {
        let predicted = self.known & (1 << variant) != 0;
        if !predicted && self.journal.loaded_entries() > 0 {
            crate::trace::record_usage_journal_unexpected_demand_compile();
        }
    }

    /// Record that a prewarm job led the host compile of `variant`.
    pub(crate) fn note_prewarm_led(&self, variant: u8) {
        if self.enqueued.load(Ordering::Acquire) & (1 << variant) == 0 {
            return;
        }
        if let Some(slot) = self.slot(variant) {
            slot.note_prewarm_compiled();
        }
    }

    /// Persisted `(variant, rank)` candidates to prewarm for this newly created canonical
    /// template: only variants the history actually recorded, within the per-session cap, and
    /// none when pipelines are created eagerly. Counts a journal match.
    fn plan_prewarm(&self, eager: bool) -> Vec<(u8, u32)> {
        let records = self.journal.lookup(&self.digest);
        if records.is_empty() {
            return Vec::new();
        }
        crate::trace::record_usage_journal_matched_on_create();
        if eager {
            return Vec::new();
        }
        records
            .iter()
            .filter(|(_, rank)| (*rank as usize) < self.journal.prewarm_cap)
            .copied()
            .collect()
    }

    fn mark_enqueued(&self, variant: u8) {
        self.enqueued.fetch_or(1 << variant, Ordering::AcqRel);
    }

    fn unmark_enqueued(&self, variant: u8) {
        self.enqueued.fetch_and(!(1 << variant), Ordering::AcqRel);
    }
}

/// Route a successful materialization of `variant` into the usage journal.
///
/// * `Demand` is a real bind (`SetPipelineState` / draw): record it, and when the caller had to
///   compile or wait, check whether the history predicted it.
/// * `Prewarm` only matters when the job led a compile (attribute the prewarm).
/// * `Eager` creation is not a bind and records nothing.
pub(crate) fn note_usage_event(
    tracker: &UsageTracker,
    variant: u8,
    kind: MaterializeKind,
    role: FlightRole,
) {
    match kind {
        MaterializeKind::Demand => {
            if role != FlightRole::Hit {
                tracker.note_demand_compile(variant);
            }
            tracker.note_bind(variant);
        }
        MaterializeKind::Prewarm => {
            if role == FlightRole::Led {
                tracker.note_prewarm_led(variant);
            }
        }
        MaterializeKind::Eager => {}
    }
}

fn enqueue_planned(
    pool: &PipelinePrewarmPool,
    tracker: &UsageTracker,
    eager: bool,
    mut make: impl FnMut(u8) -> Option<PrewarmTarget>,
) -> usize {
    let mut queued = 0;
    for (variant, rank) in tracker.plan_prewarm(eager) {
        let Some(target) = make(variant) else {
            continue;
        };
        // Mark before enqueueing so a job that finishes immediately is already attributed.
        tracker.mark_enqueued(variant);
        match pool.enqueue(rank, target) {
            EnqueueOutcome::Queued | EnqueueOutcome::QueuedEvictedWorse => {
                crate::trace::record_usage_journal_prewarm_enqueued();
                queued += 1;
            }
            EnqueueOutcome::AlreadyReady | EnqueueOutcome::Dropped => {
                tracker.unmark_enqueued(variant);
            }
        }
    }
    queued
}

/// Enqueue the historically bound topology variants of a newly created canonical graphics
/// template (at their persisted priority). Returns the number of accepted jobs.
pub(crate) fn prewarm_graphics_from_journal(
    pool: &PipelinePrewarmPool,
    template: &Arc<GraphicsPipelineTemplate>,
    eager: bool,
) -> usize {
    let Some(tracker) = template.variants.usage_tracker() else {
        return 0;
    };
    let allow_rect_list = pool.supports_rect_list();
    enqueue_planned(pool, tracker, eager, |variant| {
        topology_from_code(variant)
            .filter(|&topology| allow_rect_list || topology != PrimitiveTopology::RectList)
            .map(|topology| PrewarmTarget::Graphics(Arc::clone(template), topology))
    })
}

/// Enqueue a newly created canonical mesh template if the history recorded it.
pub(crate) fn prewarm_mesh_from_journal(
    pool: &PipelinePrewarmPool,
    template: &Arc<MeshPipelineTemplate>,
    eager: bool,
) -> usize {
    let Some(tracker) = template.usage_tracker() else {
        return 0;
    };
    enqueue_planned(pool, tracker, eager, |variant| {
        (variant == 0).then(|| PrewarmTarget::Mesh(Arc::clone(template)))
    })
}

/// Enqueue a newly created canonical compute template if the history recorded it.
pub(crate) fn prewarm_compute_from_journal(
    pool: &PipelinePrewarmPool,
    template: &Arc<ComputePipelineTemplate>,
    eager: bool,
) -> usize {
    let Some(tracker) = template.usage_tracker() else {
        return 0;
    };
    enqueue_planned(pool, tracker, eager, |variant| {
        (variant == 0).then(|| PrewarmTarget::Compute(Arc::clone(template)))
    })
}

#[cfg(test)]
mod tests;
