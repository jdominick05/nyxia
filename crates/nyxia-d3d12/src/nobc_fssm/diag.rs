use super::*;

/// Maximum number of unique `fssm_sgpr_diag` lines emitted per stage per process.
pub const MAX_FSSM_SGPR_DIAG_LINES: u32 = 64;

/// Maximum number of unique `fssm_hdr_diag` lines emitted per stage per process.
pub const MAX_FSSM_HDR_DIAG_LINES: u32 = 48;

/// Maximum number of unique `fssm_vgpr_diag` lines emitted per stage per process.
pub const MAX_FSSM_VGPR_DIAG_LINES: u32 = 32;

/// Maximum number of unique `fssm_exp_target_diag` lines emitted per stage per process.
pub const MAX_FSSM_EXP_TARGET_DIAG_LINES: u32 = 32;

/// Maximum number of unique `fssm_spv_err_diag` lines emitted per stage per process.
pub const MAX_FSSM_SPV_ERR_DIAG_LINES: u32 = 64;

/// Maximum number of `fssm_spv_err_diag` samples emitted per normalized
/// `(stage, phase, normalized_err)` signature within each stage's budget.
pub const MAX_FSSM_SPV_ERR_SAMPLES_PER_SIG: u32 = 4;

/// Maximum number of `FssmUserDataEntry` items formatted in `fssm_sgpr_diag`.
const MAX_FSSM_DIAG_UD_ENTRIES: usize = 16;

/// Maximum number of unique instruction mnemonics formatted in `fssm_sgpr_diag`.
pub(super) const MAX_FSSM_DIAG_INSTS: usize = 6;

/// Maximum number of `ISG` elements formatted in `fssm_vgpr_diag`.
const MAX_FSSM_VGPR_DIAG_ISG_ELEMENTS: usize = 16;

/// Maximum length of a sanitized semantic name formatted in `fssm_vgpr_diag`.
const MAX_FSSM_VGPR_DIAG_SEMANTIC_CHARS: usize = 32;

/// Start offset of the bounded `FSSM` header dword window dumped in `fssm_hdr_diag`.
const FSSM_HDR_WINDOW_START: usize = 0xC0;

/// Inclusive offset of the final dword in the `fssm_hdr_diag` window (`0xC0..0x104`).
const FSSM_HDR_WINDOW_END_INCLUSIVE: usize = 0x100;

/// Start offset of the extended `FSSM` header dword window (`0x100..0x130`).
const FSSM_HDR_EXT_WINDOW_START: usize = 0x100;

/// Exclusive end offset of the extended `FSSM` header dword window (`0x100..0x130`).
const FSSM_HDR_EXT_WINDOW_END: usize = 0x130;

/// Exclusive end offset of the wider extended `FSSM` header dword window (`0x100..0x160`).
const FSSM_HDR_100_160_END: usize = 0x160;

/// Number of instructions captured before and after the failing opcode in `err_win=[...]`.
const FSSM_SPV_ERR_OP_WINDOW_RADIUS: usize = 4;

/// Start offset of the compute non-zero `FSSM` header register window (`0x10..0xC0`).
const FSSM_HDR_NZ_WINDOW_START: usize = 0x10;

/// Exclusive end offset of the compute non-zero `FSSM` header register window (`0x10..0xC0`).
const FSSM_HDR_NZ_WINDOW_END: usize = 0xC0;

/// Start offset of the compute `FSSM` header dword window (`0x04..0x10`).
const FSSM_HDR_04_10_START: usize = 0x04;

/// Exclusive end offset of the compute `FSSM` header dword window (`0x04..0x10`).
const FSSM_HDR_04_10_END: usize = 0x10;

/// Start offset of the compute extended `FSSM` header dword window (`0x130..0x140`).
const FSSM_HDR_130_140_START: usize = 0x130;

/// Exclusive end offset of the compute extended `FSSM` header dword window (`0x130..0x140`).
const FSSM_HDR_130_140_END: usize = 0x140;

/// Maximum number of LE `u32` dwords formatted in `tail_after_ud=[...]`.
const FSSM_TAIL_AFTER_UD_MAX_DWORDS: usize = 24;

/// Maximum length of a sanitized `gfx10-spv` error string in `cs_io={...}`.
pub(super) const MAX_FSSM_DIAG_ERR_CHARS: usize = 64;

/// Maximum length of a sanitized `gfx10-spv` error string in `fssm_spv_err_diag`.
const MAX_FSSM_SPV_ERR_CHARS: usize = 128;

/// Maximum character length of `err_inst=...` in `fssm_spv_err_diag`.
const MAX_FSSM_SPV_ERR_INST_CHARS: usize = 160;

/// Maximum number of CFG blocks formatted in `cfg=...` in `fssm_spv_err_diag`.
const MAX_FSSM_SPV_ERR_CFG_BLOCKS: usize = 96;

/// Maximum character length of `cfg=...` in `fssm_spv_err_diag`.
const MAX_FSSM_SPV_ERR_CFG_CHARS: usize = 1500;

/// Maximum number of decoded instruction mnemonics formatted in `code_head=[...]`.
const MAX_FSSM_CODE_HEAD_INSTS: usize = 16;

/// Maximum number of non-zero header dword entries formatted in `hdr_nz=[...]`.
const MAX_FSSM_HDR_NZ_ENTRIES: usize = 32;

/// Offset of the `FSSM` Table 1 entry count field (`u32` LE).
pub(super) const FSSM_T1_COUNT_OFFSET: usize = 0xF8;

/// Maximum number of sample dwords read from Table 1 after skipping leading `s_code_end`.
pub(super) const FSSM_T1_SAMPLE_MAX_DWORDS: usize = 40;

/// Maximum number of sample dwords read at `user_data_off` in `fssm_hdr_diag`.
const FSSM_UD_SAMPLE_MAX_DWORDS: usize = 20;

/// Structural `FSSM` header metadata formatted by `NYXIA_TRACE_D3D12` diagnostics.
///
/// Omits `code_size` and raw container lengths so emitted lines stay limited to
/// fixed structural header offsets and counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FssmDiagHeader {
    /// `FSSM` section count (`+0x10`).
    pub section_count: u32,
    /// Start offset of the ISA section (`+0xC0`).
    pub code_off: usize,
    /// End offset of the ISA section (`+0xE8`).
    pub code_end: usize,
    /// Optional user-data table offset (`+0xF0`), when the extended header is present.
    pub user_data_off: Option<u32>,
    /// Optional user-data table entry count (`+0xFC`), when the extended header is present.
    pub user_data_count: u32,
}

impl FssmDiagHeader {
    /// Extract structural header fields from `raw` without recording dynamic sizes.
    ///
    /// `+0xF0` and `+0xFC` are inspected only when `code_off >= 0x100` and
    /// `raw.len() >= 0x100`, avoiding misreading ISA words from minimal `0xF0` headers.
    #[must_use]
    pub fn from_raw(raw: &[u8], section_count: u32, code_off: usize, code_end: usize) -> Self {
        let (user_data_off, user_data_count) = if code_off >= FSSM_USER_DATA_HEADER_BYTES
            && raw.len() >= FSSM_USER_DATA_HEADER_BYTES
        {
            (Some(read_u32_le(raw, 0xF0)), read_u32_le(raw, 0xFC))
        } else {
            (None, 0)
        };
        Self {
            section_count,
            code_off,
            code_end,
            user_data_off,
            user_data_count,
        }
    }
}

pub(super) struct DiagDeduper<K> {
    cap: u32,
    emitted: AtomicU32,
    seen: OnceLock<Mutex<HashSet<K>>>,
}

impl<K: Eq + Hash> DiagDeduper<K> {
    pub(super) const fn new(cap: u32) -> Self {
        Self {
            cap,
            emitted: AtomicU32::new(0),
            seen: OnceLock::new(),
        }
    }

    #[inline]
    pub(super) fn is_full(&self) -> bool {
        self.emitted.load(Ordering::Relaxed) >= self.cap
    }

    pub(super) fn try_acquire(&self, key: K) -> bool {
        if self.is_full() {
            return false;
        }
        let seen = self.seen.get_or_init(|| Mutex::new(HashSet::new()));
        let mut guard = seen.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() as u32 >= self.cap {
            self.emitted.store(self.cap, Ordering::Release);
            return false;
        }
        if !guard.insert(key) {
            return false;
        }
        self.emitted.store(guard.len() as u32, Ordering::Release);
        true
    }

    #[cfg(test)]
    pub(super) fn emitted_count(&self) -> u32 {
        self.emitted.load(Ordering::Relaxed)
    }
}

const STAGE_DIAG_BUCKETS: usize = 5; // Vertex, Fragment, Compute, Mesh, Unknown

#[inline]
const fn stage_diag_bucket(stage: Option<ShaderStage>) -> usize {
    match stage {
        Some(ShaderStage::Vertex) => 0,
        Some(ShaderStage::Fragment) => 1,
        Some(ShaderStage::Compute) => 2,
        Some(ShaderStage::Mesh) => 3,
        _ => 4,
    }
}

pub(super) struct StagedDiagDeduper<K> {
    per_stage: [DiagDeduper<K>; STAGE_DIAG_BUCKETS],
}

impl<K: Eq + Hash> StagedDiagDeduper<K> {
    pub(super) const fn new(cap_per_stage: u32) -> Self {
        Self {
            per_stage: [
                DiagDeduper::new(cap_per_stage),
                DiagDeduper::new(cap_per_stage),
                DiagDeduper::new(cap_per_stage),
                DiagDeduper::new(cap_per_stage),
                DiagDeduper::new(cap_per_stage),
            ],
        }
    }

    #[inline]
    pub(super) fn is_full(&self, stage: Option<ShaderStage>) -> bool {
        self.per_stage[stage_diag_bucket(stage)].is_full()
    }

    pub(super) fn try_acquire(&self, stage: Option<ShaderStage>, key: K) -> bool {
        self.per_stage[stage_diag_bucket(stage)].try_acquire(key)
    }

    #[cfg(test)]
    pub(super) fn emitted_count(&self, stage: Option<ShaderStage>) -> u32 {
        self.per_stage[stage_diag_bucket(stage)].emitted_count()
    }
}

/// Normalize hex PC offsets (`at 0x[0-9a-fA-F]+:`) in a `gfx10-spv` error
/// message to `at 0x<pc>:` so repeated error classes at different PCs group
/// under a single deduplication signature.
#[must_use]
pub fn normalize_spv_err_for_dedup(err: &str) -> String {
    const PREFIX: &str = "at 0x";
    let mut out = String::with_capacity(err.len());
    let mut rest = err;
    while let Some(pos) = rest.find(PREFIX) {
        out.push_str(&rest[..pos]);
        let after_prefix = &rest[pos + PREFIX.len()..];
        let hex_len = after_prefix
            .bytes()
            .take_while(|b| b.is_ascii_hexdigit())
            .count();
        if hex_len > 0 && after_prefix.as_bytes().get(hex_len) == Some(&b':') {
            out.push_str("at 0x<pc>:");
            rest = &after_prefix[hex_len + 1..];
        } else {
            out.push_str(PREFIX);
            rest = after_prefix;
        }
    }
    out.push_str(rest);
    out
}

type SpvErrSigKey = (&'static str, &'static str, String, String);
type SpvErrHdrFingerprint = (u32, usize, usize, u32, u32, Option<([u32; 3], u32)>);
type SpvErrExactKey = (&'static str, &'static str, String, SpvErrHdrFingerprint);

struct SpvErrStageState {
    cap: u32,
    max_per_sig: u32,
    emitted: u32,
    exact_seen: HashSet<SpvErrExactKey>,
    sig_counts: HashMap<SpvErrSigKey, u32>,
}

impl SpvErrStageState {
    fn new(cap: u32, max_per_sig: u32) -> Self {
        Self {
            cap,
            max_per_sig,
            emitted: 0,
            exact_seen: HashSet::new(),
            sig_counts: HashMap::new(),
        }
    }

    fn try_acquire(
        &mut self,
        exact_key: SpvErrExactKey,
        sig_key: SpvErrSigKey,
    ) -> Option<(u32, u32)> {
        if self.emitted >= self.cap {
            return None;
        }
        if self.exact_seen.contains(&exact_key) {
            return None;
        }
        let count = self.sig_counts.get(&sig_key).copied().unwrap_or(0);
        if count >= self.max_per_sig {
            return None;
        }
        let sample = count + 1;
        self.exact_seen.insert(exact_key);
        self.sig_counts.insert(sig_key, sample);
        self.emitted += 1;
        Some((sample, self.max_per_sig))
    }
}

struct SpvErrStageSlot {
    cap: u32,
    max_per_sig: u32,
    emitted: AtomicU32,
    state: OnceLock<Mutex<SpvErrStageState>>,
}

impl SpvErrStageSlot {
    const fn new(cap: u32, max_per_sig: u32) -> Self {
        Self {
            cap,
            max_per_sig,
            emitted: AtomicU32::new(0),
            state: OnceLock::new(),
        }
    }

    #[inline]
    fn is_full(&self) -> bool {
        self.emitted.load(Ordering::Relaxed) >= self.cap
    }

    fn try_acquire(&self, exact_key: SpvErrExactKey, sig_key: SpvErrSigKey) -> Option<(u32, u32)> {
        if self.is_full() {
            return None;
        }
        let state = self
            .state
            .get_or_init(|| Mutex::new(SpvErrStageState::new(self.cap, self.max_per_sig)));
        let mut guard = state.lock().unwrap_or_else(|e| e.into_inner());
        let res = guard.try_acquire(exact_key, sig_key);
        if guard.emitted >= self.cap || res.is_some() {
            self.emitted.store(guard.emitted, Ordering::Release);
        }
        res
    }
}

pub(super) struct SpvErrDiagDeduper {
    per_stage: [SpvErrStageSlot; STAGE_DIAG_BUCKETS],
}

impl SpvErrDiagDeduper {
    pub(super) const fn new(cap_per_stage: u32, max_per_sig: u32) -> Self {
        Self {
            per_stage: [
                SpvErrStageSlot::new(cap_per_stage, max_per_sig),
                SpvErrStageSlot::new(cap_per_stage, max_per_sig),
                SpvErrStageSlot::new(cap_per_stage, max_per_sig),
                SpvErrStageSlot::new(cap_per_stage, max_per_sig),
                SpvErrStageSlot::new(cap_per_stage, max_per_sig),
            ],
        }
    }

    #[inline]
    pub(super) fn is_full(&self, stage: Option<ShaderStage>) -> bool {
        self.per_stage[stage_diag_bucket(stage)].is_full()
    }

    pub(super) fn try_acquire(
        &self,
        stage: Option<ShaderStage>,
        exact_key: SpvErrExactKey,
        sig_key: SpvErrSigKey,
    ) -> Option<(u32, u32)> {
        self.per_stage[stage_diag_bucket(stage)].try_acquire(exact_key, sig_key)
    }

    #[cfg(test)]
    pub(super) fn emitted_count(&self, stage: Option<ShaderStage>) -> u32 {
        self.per_stage[stage_diag_bucket(stage)]
            .emitted
            .load(Ordering::Relaxed)
    }
}

type SgprDiagKey = (
    &'static str,
    &'static str,
    Vec<u8>,
    String,
    String,
    Option<&'static str>,
    Option<String>,
    Option<&'static str>,
);
type HdrDiagKey = (
    &'static str,
    &'static str,
    u32,
    usize,
    Option<u32>,
    u32,
    String,
    String,
    String,
    String,
    String,
);
type VgprDiagKey = (
    &'static str,
    &'static str,
    Vec<u8>,
    Vec<u8>,
    String,
    String,
    Vec<u8>,
    Vec<u8>,
    u32,
    usize,
);

pub(super) static SGPR_DIAG_DEDUPER: StagedDiagDeduper<SgprDiagKey> =
    StagedDiagDeduper::new(MAX_FSSM_SGPR_DIAG_LINES);
static HDR_DIAG_DEDUPER: StagedDiagDeduper<HdrDiagKey> =
    StagedDiagDeduper::new(MAX_FSSM_HDR_DIAG_LINES);
static VGPR_DIAG_DEDUPER: StagedDiagDeduper<VgprDiagKey> =
    StagedDiagDeduper::new(MAX_FSSM_VGPR_DIAG_LINES);
static EXP_TARGET_DIAG_DEDUPER: StagedDiagDeduper<u8> =
    StagedDiagDeduper::new(MAX_FSSM_EXP_TARGET_DIAG_LINES);
static SPV_ERR_DIAG_DEDUPER: SpvErrDiagDeduper = SpvErrDiagDeduper::new(
    MAX_FSSM_SPV_ERR_DIAG_LINES,
    MAX_FSSM_SPV_ERR_SAMPLES_PER_SIG,
);

pub(super) struct FssmSgprDiagCtx<'a> {
    pub(super) stage: ShaderStage,
    pub(super) program: &'a ir::Program,
    pub(super) unpacked: &'a UnpackedFssm,
    pub(super) swappc_skip: Option<&'static str>,
    pub(super) prim_skips: HashMap<u8, String>,
    pub(super) m0_other: Option<&'static str>,
    pub(super) suppress_diag: bool,
}

impl FssmSgprDiagCtx<'_> {
    pub(super) fn prim_skip_for_uncovered(&self, uncovered: &[u8]) -> Option<String> {
        if self.stage != ShaderStage::Fragment || self.prim_skips.is_empty() {
            return None;
        }
        uncovered
            .iter()
            .find_map(|sgpr| self.prim_skips.get(sgpr).cloned())
    }
}

pub(super) fn stage_label(stage: Option<ShaderStage>) -> &'static str {
    match stage {
        Some(ShaderStage::Vertex) => "vertex",
        Some(ShaderStage::Fragment) => "fragment",
        Some(ShaderStage::Compute) => "compute",
        Some(ShaderStage::Mesh) => "mesh",
        _ => "unknown",
    }
}

fn write_opt_hex(out: &mut String, val: Option<u32>) {
    match val {
        Some(v) => {
            let _ = write!(out, "0x{v:x}");
        }
        None => out.push_str("none"),
    }
}

fn format_sgpr_list(sgprs: &[u8]) -> String {
    let mut out = String::new();
    for (i, &sgpr) in sgprs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "s{sgpr}");
    }
    out
}

fn format_vgpr_list(vgprs: &BTreeSet<u8>) -> String {
    let mut out = String::new();
    for (i, &vgpr) in vgprs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "v{vgpr}");
    }
    out
}

fn sanitize_semantic_name(name: &str) -> String {
    let s: String = name
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
        .take(MAX_FSSM_VGPR_DIAG_SEMANTIC_CHARS)
        .collect();
    if s.is_empty() { "?".to_string() } else { s }
}

fn format_isg_summary(inputs: &[DxbcSignatureElement]) -> String {
    let mut out = String::new();
    for (i, el) in inputs
        .iter()
        .take(MAX_FSSM_VGPR_DIAG_ISG_ELEMENTS)
        .enumerate()
    {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{}{}:sv={}:r{}:m0x{:x}:rw0x{:x}",
            sanitize_semantic_name(&el.semantic_name),
            el.semantic_index,
            el.system_value_type,
            el.register,
            el.mask,
            el.read_write_mask,
        );
    }
    if inputs.len() > MAX_FSSM_VGPR_DIAG_ISG_ELEMENTS {
        let _ = write!(out, ",+{}", inputs.len() - MAX_FSSM_VGPR_DIAG_ISG_ELEMENTS);
    }
    out
}

pub(super) fn format_osg_summary(outputs: &[DxbcSignatureElement]) -> String {
    format_isg_summary(outputs)
}

fn format_mapped_vgpr_input(input: Input) -> String {
    match input {
        Input::VertexId => "VertexId".to_string(),
        Input::PrimitiveId => "PrimitiveId".to_string(),
        Input::InstanceId => "InstanceId".to_string(),
        Input::Attribute { row, channel } => format!("Attr({row},{channel})"),
        Input::Barycentric { kind, index } => {
            let k = match kind {
                Barycentric::PerspectiveSample => "PS",
                Barycentric::PerspectiveCenter => "PC",
                Barycentric::PerspectiveCentroid => "PCen",
                Barycentric::PerspectivePullModel => "PP",
                Barycentric::LinearSample => "LS",
                Barycentric::LinearCenter => "LC",
                Barycentric::LinearCentroid => "LCen",
            };
            format!("Bary({k},{index})")
        }
        Input::Position(ch) => format!("Pos({ch})"),
        Input::FrontFace => "FrontFace".to_string(),
        Input::Ancillary => "Ancillary".to_string(),
        Input::SampleCoverage => "SampleCoverage".to_string(),
        Input::FixedPosition => "FixedPosition".to_string(),
        Input::LineStipple => "LineStipple".to_string(),
        Input::GroupId(ch) => format!("GroupId({ch})"),
        Input::ThreadIdInGroup(ch) => format!("Tid({ch})"),
        Input::GroupInfo => "GroupInfo".to_string(),
        Input::MeshGroup => "MeshGroup".to_string(),
        Input::MergedWaveInfo => "MergedWaveInfo".to_string(),
    }
}

pub(super) fn format_mapped_vgprs_summary(mapped: &HashMap<u8, Input>) -> String {
    let mut entries: Vec<(u8, Input)> = mapped.iter().map(|(&r, &inp)| (r, inp)).collect();
    entries.sort_unstable_by_key(|&(r, _)| r);
    let mut out = String::new();
    for (i, (r, inp)) in entries.into_iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "v{r}:{}", format_mapped_vgpr_input(inp));
    }
    out
}

fn format_vector_operand(reg: u8, dwords: u8) -> String {
    if dwords <= 1 {
        format!("v{reg}")
    } else {
        format!("v[{reg}:{}]", reg.saturating_add(dwords - 1))
    }
}

fn format_table1_summary(table1: &[FssmTable1Entry]) -> String {
    let mut out = String::new();
    for (i, entry) in table1.iter().take(MAX_FSSM_DIAG_UD_ENTRIES).enumerate() {
        if i > 0 {
            out.push(',');
        }
        match *entry {
            FssmTable1Entry::Constants {
                root_dword_offset,
                dword_count,
                param_index,
                sgpr_start,
            } => {
                let _ = write!(
                    out,
                    "c(p={param_index},dw={dword_count},off={root_dword_offset},s={sgpr_start})"
                );
            }
            FssmTable1Entry::Descriptor {
                dword_count,
                param_index,
                sgpr_start,
                ..
            } => {
                let _ = write!(out, "d(p={param_index},dw={dword_count},s={sgpr_start})");
            }
            FssmTable1Entry::Table {
                table_byte_offset,
                dword_count,
                param_index,
                sgpr_start,
            } => {
                let _ = write!(
                    out,
                    "t(p={param_index},dw={dword_count},off=0x{table_byte_offset:x},s={sgpr_start})"
                );
            }
            FssmTable1Entry::StaticSampler { sampler_index } => {
                let _ = write!(out, "ss({sampler_index})");
            }
            FssmTable1Entry::ResourceHeap {
                dword_count,
                hint_param,
                sgpr_start,
            } => {
                let _ = write!(out, "rh(p={hint_param},dw={dword_count},s={sgpr_start})");
            }
            FssmTable1Entry::SamplerHeap {
                dword_count,
                hint_param,
                sgpr_start,
            } => {
                let _ = write!(out, "sh(p={hint_param},dw={dword_count},s={sgpr_start})");
            }
        }
    }
    if table1.len() > MAX_FSSM_DIAG_UD_ENTRIES {
        let _ = write!(out, ",+{}", table1.len() - MAX_FSSM_DIAG_UD_ENTRIES);
    }
    out
}

fn format_user_data_summary(user_data: &[FssmUserDataEntry]) -> String {
    let mut out = String::new();
    for (i, entry) in user_data.iter().take(MAX_FSSM_DIAG_UD_ENTRIES).enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "(p={},dw={},off={},s={},f=0x{:x})",
            entry.param_index,
            entry.dword_count,
            entry.root_dword_offset,
            entry.sgpr_start,
            entry.flags
        );
    }
    if user_data.len() > MAX_FSSM_DIAG_UD_ENTRIES {
        let _ = write!(out, ",+{}", user_data.len() - MAX_FSSM_DIAG_UD_ENTRIES);
    }
    out
}

fn format_root_sig_summary(root_sig: Option<&NyrsRootSignature>) -> String {
    let Some(rs) = root_sig else {
        return "none".to_string();
    };
    let mut out = String::from("[");
    for (i, param) in rs.parameters.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        match param {
            RootParamMeta::Constants { dword_count, .. } => {
                let _ = write!(out, "Const({dword_count})");
            }
            RootParamMeta::Table { ranges, .. } => {
                let _ = write!(out, "Table({})", ranges.len());
            }
            RootParamMeta::Cbv { .. } => out.push_str("Cbv"),
            RootParamMeta::Srv { .. } => out.push_str("Srv"),
            RootParamMeta::Uav { .. } => out.push_str("Uav"),
            RootParamMeta::ResourceHeap => out.push_str("ResHeap"),
            RootParamMeta::SamplerHeap => out.push_str("SampHeap"),
        }
    }
    let _ = write!(out, "]+ss={}", rs.static_samplers.len());
    out
}

fn format_scalar_operand(code: u8, dwords: u8) -> String {
    match (code, dwords) {
        (106, 1) => "vcc_lo".to_string(),
        (106, 2) => "vcc".to_string(),
        (107, 1) => "vcc_hi".to_string(),
        (M0_SGPR, 1) => "m0".to_string(),
        (125, 1) => "null".to_string(),
        (126, 1) => "exec_lo".to_string(),
        (126, 2) => "exec".to_string(),
        (127, 1) => "exec_hi".to_string(),
        _ if dwords <= 1 => format!("s{code}"),
        _ => {
            let end = code.saturating_add(dwords - 1);
            format!("s[{code}:{end}]")
        }
    }
}

fn format_const_operand(code: u8) -> String {
    match code {
        128..=192 => format!("const({})", i32::from(code) - 128),
        193..=208 => format!("const({})", 192 - i32::from(code)),
        240 => "const(0.5)".to_string(),
        241 => "const(-0.5)".to_string(),
        242 => "const(1.0)".to_string(),
        243 => "const(-1.0)".to_string(),
        244 => "const(2.0)".to_string(),
        245 => "const(-2.0)".to_string(),
        246 => "const(4.0)".to_string(),
        247 => "const(-4.0)".to_string(),
        248 => "const(0.15915494)".to_string(),
        251 => "vccz".to_string(),
        252 => "execz".to_string(),
        253 => "scc".to_string(),
        254 => "lds_direct".to_string(),
        _ => format!("const(code{code})"),
    }
}

fn format_diag_operand(op: Operand) -> String {
    match op {
        Operand::Scalar { code, dwords } => format_scalar_operand(code, dwords),
        Operand::Vector { reg, dwords } if dwords <= 1 => format!("v{reg}"),
        Operand::Vector { reg, dwords } => {
            format!("v[{reg}:{}]", reg.saturating_add(dwords - 1))
        }
        Operand::Const(code) => format_const_operand(code),
        Operand::Literal(value) => format!("lit(0x{value:08x})"),
        Operand::Attr { index, chan, high } => {
            let ch = ['x', 'y', 'z', 'w'][usize::from(chan & 3)];
            if high {
                format!("attr{index}.{ch}.hi")
            } else {
                format!("attr{index}.{ch}")
            }
        }
    }
}

fn truncate_diag_ascii(mut s: String, max_chars: usize) -> String {
    if s.len() <= max_chars {
        return s;
    }
    if max_chars <= 3 {
        s.truncate(max_chars);
        return s;
    }
    let mut cut = max_chars - 3;
    while cut > 0 && !s.is_char_boundary(cut) {
        cut -= 1;
    }
    s.truncate(cut);
    s.push_str("...");
    s
}

/// Format a bounded, privacy-safe operand summary for a single decoded GFX10 instruction.
///
/// Mirrors the exhaustive `Fields` match in `isa_patch.rs`. Avoids spaces, path
/// separators, and raw instruction words (only explicit `lit(0x...)` immediate operands
/// are printed).
pub(super) fn format_inst_operand_summary(inst: &gfx10::Instruction, wave64: bool) -> String {
    let mnemonic = match inst.name() {
        Some(name) => name.to_string(),
        None => format!("{:?}:0x{:x}", inst.encoding, inst.opcode),
    };
    let mut dsts: Vec<String> = Vec::new();
    let mut srcs: Vec<String> = Vec::new();
    match inst.fields(wave64) {
        Fields::Sop { dst, src, imm } => {
            if let Some(d) = dst {
                dsts.push(format_diag_operand(d));
            }
            srcs.extend(src.into_iter().map(format_diag_operand));
            if let Some(v) = imm {
                srcs.push(format!("imm(0x{v:04x})"));
            }
        }
        Fields::Sopp { imm } => {
            srcs.push(format!("imm(0x{imm:04x})"));
        }
        Fields::Smem {
            data,
            base,
            offset,
            soffset,
            ..
        } => {
            if let Some(d) = data {
                dsts.push(format_diag_operand(d));
            }
            srcs.push(format_diag_operand(base));
            srcs.push(format_diag_operand(soffset));
            if offset != 0 {
                srcs.push(format!("off({offset})"));
            }
        }
        Fields::Valu(v) => {
            if let Some(d) = v.dst {
                dsts.push(format_diag_operand(d));
            }
            if let Some(c) = v.carry {
                dsts.push(format_diag_operand(c));
            }
            srcs.extend(v.src.into_iter().map(format_diag_operand));
        }
        Fields::Vintrp { dst, src, attr } => {
            dsts.push(format_diag_operand(dst));
            srcs.push(format_diag_operand(src));
            srcs.push(format_diag_operand(attr));
        }
        Fields::Ds {
            dst, addr, data, ..
        } => {
            if let Some(d) = dst {
                dsts.push(format_diag_operand(d));
            }
            if let Some(a) = addr {
                srcs.push(format_diag_operand(a));
            }
            srcs.extend(data.into_iter().map(format_diag_operand));
        }
        Fields::Buffer {
            data,
            addr,
            rsrc,
            soffset,
            ..
        } => {
            if let Some(d) = data {
                dsts.push(format_diag_operand(d));
            }
            srcs.push(format_diag_operand(addr));
            srcs.push(format_diag_operand(rsrc));
            srcs.push(format_diag_operand(soffset));
        }
        Fields::Image {
            data,
            addr,
            rsrc,
            sampler,
            ..
        } => {
            dsts.push(format_diag_operand(data));
            srcs.extend(addr.into_iter().map(format_diag_operand));
            srcs.push(format_diag_operand(rsrc));
            if let Some(s) = sampler {
                srcs.push(format_diag_operand(s));
            }
        }
        Fields::Flat {
            dst,
            addr,
            data,
            saddr,
            ..
        } => {
            if let Some(d) = dst {
                dsts.push(format_diag_operand(d));
            }
            if let Some(a) = addr {
                srcs.push(format_diag_operand(a));
            }
            if let Some(d) = data {
                srcs.push(format_diag_operand(d));
            }
            if let Some(sa) = saddr {
                srcs.push(format_diag_operand(sa));
            }
        }
        Fields::Exp { target, src, .. } => {
            dsts.push(format!("exp{target}"));
            for op in src.into_iter().flatten() {
                srcs.push(format_diag_operand(op));
            }
        }
    }
    let summary = match (dsts.is_empty(), srcs.is_empty()) {
        (false, false) => format!("{mnemonic}({}<-{})", dsts.join(","), srcs.join(",")),
        (false, true) => format!("{mnemonic}({}<-)", dsts.join(",")),
        (true, false) => format!("{mnemonic}(<-{})", srcs.join(",")),
        (true, true) => mnemonic,
    };
    truncate_diag_ascii(summary, MAX_FSSM_SPV_ERR_INST_CHARS)
}

/// Structured predicate matching `gfx10-spv` CFG structurizer refusals.
///
/// Matches `ShaderError::Unsupported { what, .. }` rather than substrings on the
/// sanitized/truncated display message.
pub(super) fn is_cfg_structurizer_refusal(err: &gfx10_spv::ShaderError) -> bool {
    let gfx10_spv::ShaderError::Unsupported { what, .. } = err else {
        return false;
    };
    matches!(
        *what,
        "selection merge does not nest"
            | "selection merge is shared"
            | "selection merge is a loop exit"
            | "selection merge is a loop header"
            | "selection merge is a loop merge"
            | "selection merge is a ladder step"
            | "selection in a loop header"
            | "unstructured acyclic selection"
            | "unstructured control flow"
            | "unreachable block"
            | "block that never reaches an end"
            | "indirect branch"
            | "two edges from one block"
            | "loop exit dispatch does not nest"
            | "loop exit successor is shared"
            | "loop exit from one block to several successors"
            | "loop exit not dominated by its header"
            | "loop exit owned by a nested loop"
            | "loop without one exit"
            | "loop continue from nested loop"
            | "irreducible control flow"
    ) || what.starts_with("selection merge")
        || what.starts_with("loop exit dispatch")
        || what.starts_with("loop continue")
        || what.starts_with("irreducible")
        || what.starts_with("switch")
}

fn find_first_block_for_offset(program: &ir::Program, offset: usize) -> Option<usize> {
    program.blocks.iter().position(|block| {
        block.offset == offset
            || block.insts.iter().any(|inst| {
                let byte_len = inst.machine.words.len().saturating_mul(4);
                let end = inst.machine.offset.saturating_add(byte_len);
                offset >= inst.machine.offset && offset < end
            })
    })
}

fn decimal_digits(mut n: usize) -> usize {
    let mut digits = 1;
    while n >= 10 {
        n /= 10;
        digits += 1;
    }
    digits
}

fn cfg_summary_window_len(
    header_len: usize,
    total: usize,
    prefix_sums: &[usize],
    start: usize,
    end: usize,
) -> usize {
    let count = end - start;
    let lead_len = if start > 0 {
        if count > 0 {
            "...(+".len() + decimal_digits(start) + "); ".len()
        } else {
            "...(+".len() + decimal_digits(start) + ")".len()
        }
    } else {
        0
    };
    let entries_len = if count > 0 {
        (prefix_sums[end] - prefix_sums[start]) + (count - 1) * 2
    } else {
        0
    };
    let remaining = total.saturating_sub(end);
    let tail_len = if remaining > 0 {
        if start == 0 && count == 0 {
            "...(+".len() + decimal_digits(remaining) + ")]".len()
        } else {
            "; ...(+".len() + decimal_digits(remaining) + ")]".len()
        }
    } else {
        1 // "]"
    };
    header_len + lead_len + entries_len + tail_len
}

fn render_cfg_summary_window(
    header: &str,
    entries: &[String],
    start: usize,
    end: usize,
    max_chars: usize,
) -> String {
    let total = entries.len();
    let mut out = String::with_capacity(header.len().min(max_chars));
    out.push_str(header);
    let mut shown = 0usize;
    if start > 0 {
        let _ = write!(out, "...(+{start})");
    }
    for entry in &entries[start..end] {
        if shown > 0 || start > 0 {
            out.push_str("; ");
        }
        out.push_str(entry);
        shown += 1;
    }
    if end < total {
        let omitted = total - end;
        let sep = if shown == 0 && start == 0 { "" } else { "; " };
        let _ = write!(out, "{sep}...(+{omitted})]");
    } else {
        out.push(']');
    }
    if out.len() <= max_chars {
        out
    } else {
        truncate_diag_ascii(out, max_chars)
    }
}

pub(super) fn format_fssm_spv_err_cfg_summary_with_caps(
    program: &ir::Program,
    err_offset: Option<usize>,
    max_blocks: usize,
    max_chars: usize,
) -> String {
    let total = program.blocks.len();
    let err_block = err_offset.and_then(|off| find_first_block_for_offset(program, off));
    let mut header = String::new();
    let _ = write!(header, "blocks={total} err_b=");
    match err_block {
        Some(idx) => {
            let _ = write!(header, "{idx}");
        }
        None => header.push_str("none"),
    }
    header.push_str(" [");

    let mut entries = Vec::with_capacity(total);
    let mut prefix_sums = Vec::with_capacity(total + 1);
    prefix_sums.push(0);
    for (i, block) in program.blocks.iter().enumerate() {
        let mark = if err_block == Some(i) { "*" } else { "" };
        let succs = match block.exit {
            ir::Exit::End => "end".to_string(),
            ir::Exit::Indirect => "ind".to_string(),
            ir::Exit::Jump(_) | ir::Exit::Branch { .. } => {
                let mut s = String::new();
                for (j, target) in block.exit.successors().into_iter().enumerate() {
                    if j > 0 {
                        s.push(',');
                    }
                    let _ = write!(s, "{target}");
                }
                s
            }
        };
        let entry = format!(
            "{mark}b{i}@0x{:x}p{}->{succs}",
            block.offset,
            block.preds.len()
        );
        prefix_sums.push(prefix_sums[i] + entry.len());
        entries.push(entry);
    }

    let limit = total.min(max_blocks);
    let mut prefix_end = 0usize;
    let mut prefix_len = header.len();
    for (i, entry) in entries.iter().take(limit).enumerate() {
        let sep_len = if prefix_end == 0 { 0 } else { 2 }; // "; "
        let remaining = total.saturating_sub(i + 1);
        let suffix_len = if remaining > 0 {
            "; ...(+".len() + decimal_digits(remaining) + ")]".len()
        } else {
            1 // "]"
        };
        if prefix_len + sep_len + entry.len() + suffix_len > max_chars {
            break;
        }
        prefix_len += sep_len + entry.len();
        prefix_end += 1;
    }

    let (start, end) = match err_block {
        Some(idx) if max_blocks > 0 && idx >= prefix_end => {
            let single_len =
                cfg_summary_window_len(header.len(), total, &prefix_sums, idx, idx + 1);
            if single_len > max_chars {
                // Even one entry cannot fit with its ellipsis; fall back to the prefix path.
                (0, prefix_end)
            } else {
                let before_blocks_target = (limit.saturating_sub(1) * 2) / 3;
                let before_chars_target = (max_chars.saturating_sub(single_len) * 2) / 3;
                let mut start = idx;
                let mut end = idx + 1;
                let mut before_added_chars = 0usize;

                while start > 0 && end - start < limit && idx - start < before_blocks_target {
                    let added = entries[start - 1].len() + 2; // "; " + entry
                    if before_added_chars + added > before_chars_target {
                        break;
                    }
                    if cfg_summary_window_len(header.len(), total, &prefix_sums, start - 1, end)
                        > max_chars
                    {
                        break;
                    }
                    before_added_chars += added;
                    start -= 1;
                }
                while end < total && end - start < limit {
                    if cfg_summary_window_len(header.len(), total, &prefix_sums, start, end + 1)
                        > max_chars
                    {
                        break;
                    }
                    end += 1;
                }
                while start > 0 && end - start < limit {
                    if cfg_summary_window_len(header.len(), total, &prefix_sums, start - 1, end)
                        > max_chars
                    {
                        break;
                    }
                    start -= 1;
                }
                (start, end)
            }
        }
        _ => (0, prefix_end),
    };

    render_cfg_summary_window(&header, &entries, start, end, max_chars)
}

/// Format a compact, bounded block-edge CFG summary for `fssm_spv_err_diag`.
pub(super) fn format_fssm_spv_err_cfg_summary(
    program: &ir::Program,
    err_offset: Option<usize>,
) -> String {
    format_fssm_spv_err_cfg_summary_with_caps(
        program,
        err_offset,
        MAX_FSSM_SPV_ERR_CFG_BLOCKS,
        MAX_FSSM_SPV_ERR_CFG_CHARS,
    )
}

pub(super) fn collect_uncovered_sgpr_insts(program: &ir::Program, uncovered: &[u8]) -> Vec<String> {
    if uncovered.is_empty() {
        return Vec::new();
    }
    let uncovered_set: HashSet<u8> = uncovered.iter().copied().collect();
    let mut entry_sgprs: HashMap<Value, u8> = HashMap::new();
    for &(reg, val) in &program.inputs {
        if let Reg::S(c) = reg
            && c < FIRST_SPECIAL_SGPR
        {
            entry_sgprs.insert(val, c);
        }
    }
    let mut phi_args: HashMap<Value, Vec<Value>> = HashMap::new();
    for block in &program.blocks {
        for phi in &block.phis {
            phi_args.insert(phi.value, phi.args.clone());
        }
    }
    let mut value_cache: HashMap<Value, bool> = HashMap::new();
    let mut reaches_uncovered = |start: Value| -> bool {
        if let Some(&cached) = value_cache.get(&start) {
            return cached;
        }
        let mut visited = HashSet::new();
        let mut worklist = vec![start];
        let mut found = false;
        while let Some(val) = worklist.pop() {
            if !visited.insert(val) {
                continue;
            }
            if entry_sgprs
                .get(&val)
                .is_some_and(|sgpr| uncovered_set.contains(sgpr))
            {
                found = true;
                break;
            }
            if let Some(&cached) = value_cache.get(&val)
                && cached
            {
                found = true;
                break;
            }
            if let Some(args) = phi_args.get(&val) {
                worklist.extend_from_slice(args);
            }
        }
        value_cache.insert(start, found);
        found
    };

    let mut check_op = |inst: &ir::Inst, op: Operand, labels: &mut Vec<String>| {
        if let Operand::Scalar { code, dwords } = op
            && code < FIRST_SPECIAL_SGPR
        {
            let mut hits_uncovered = false;
            for d in 0..dwords {
                let c = code.saturating_add(d);
                if c < FIRST_SPECIAL_SGPR
                    && let Some(val) = inst.read(Reg::S(c))
                    && reaches_uncovered(val)
                {
                    hits_uncovered = true;
                    break;
                }
            }
            if hits_uncovered {
                let label = format_scalar_operand(code, dwords);
                if !labels.contains(&label) {
                    labels.push(label);
                }
            }
        }
    };

    let mut out = Vec::new();
    let mut seen = HashSet::new();
    'blocks: for block in &program.blocks {
        for inst in &block.insts {
            let name = inst.name();
            let mut labels = Vec::new();
            let mut sop_dst = None;
            match &inst.fields {
                Fields::Sop { dst, src, .. } => {
                    sop_dst = *dst;
                    for &op in src {
                        check_op(inst, op, &mut labels);
                    }
                    if let Some(d) = *dst
                        && (name.starts_with("s_bitset")
                            || name.starts_with("s_cmov")
                            || matches!(name, "s_addk_i32" | "s_mulk_i32"))
                    {
                        check_op(inst, d, &mut labels);
                    }
                }
                Fields::Sopp { .. } => {}
                Fields::Smem {
                    data,
                    base,
                    soffset,
                    ..
                } => {
                    if let Some(op) = *data
                        && name.contains("_store_")
                    {
                        check_op(inst, op, &mut labels);
                    }
                    check_op(inst, *base, &mut labels);
                    check_op(inst, *soffset, &mut labels);
                }
                Fields::Valu(v) => {
                    for &op in &v.src {
                        check_op(inst, op, &mut labels);
                    }
                }
                Fields::Vintrp { src, .. } => {
                    check_op(inst, *src, &mut labels);
                }
                Fields::Ds { addr, data, .. } => {
                    if let Some(op) = *addr {
                        check_op(inst, op, &mut labels);
                    }
                    for &op in data {
                        check_op(inst, op, &mut labels);
                    }
                }
                Fields::Buffer {
                    data,
                    addr,
                    rsrc,
                    soffset,
                    offen,
                    idxen,
                    ..
                } => {
                    if *offen || *idxen {
                        check_op(inst, *addr, &mut labels);
                    }
                    if let Some(op) = *data
                        && (name.contains("_store_") || name.contains("_atomic_"))
                    {
                        check_op(inst, op, &mut labels);
                    }
                    check_op(inst, *rsrc, &mut labels);
                    check_op(inst, *soffset, &mut labels);
                }
                Fields::Image {
                    data,
                    addr,
                    rsrc,
                    sampler,
                    ..
                } => {
                    if name.contains("_store") || name.contains("_atomic_") {
                        check_op(inst, *data, &mut labels);
                    }
                    for &op in addr {
                        check_op(inst, op, &mut labels);
                    }
                    check_op(inst, *rsrc, &mut labels);
                    if let Some(op) = *sampler {
                        check_op(inst, op, &mut labels);
                    }
                }
                Fields::Flat {
                    addr, data, saddr, ..
                } => {
                    if let Some(op) = *addr {
                        check_op(inst, op, &mut labels);
                    }
                    if let Some(op) = *data {
                        check_op(inst, op, &mut labels);
                    }
                    if let Some(op) = *saddr {
                        check_op(inst, op, &mut labels);
                    }
                }
                Fields::Exp { src, .. } => {
                    for op in src.iter().flatten() {
                        check_op(inst, *op, &mut labels);
                    }
                }
            }
            if !labels.is_empty() {
                let entry = if let Some(d) = sop_dst {
                    format!("{name}({}<-{})", format_diag_operand(d), labels.join(","))
                } else {
                    format!("{name}({})", labels.join(","))
                };
                if seen.insert(entry.clone()) {
                    out.push(entry);
                    if out.len() >= MAX_FSSM_DIAG_INSTS {
                        break 'blocks;
                    }
                }
            }
        }
    }
    out
}

/// Decode raw GFX10.3 `isa` bytes and return up to 6 unique instruction summaries
/// reading an entry SGPR listed in `uncovered`.
pub fn collect_uncovered_sgpr_insts_from_isa(
    isa: &[u8],
    uncovered: &[u8],
) -> Result<Vec<String>, ShaderBridgeError> {
    if uncovered.is_empty() {
        return Ok(Vec::new());
    }
    let _decoded = gfx10::decode(isa)?;
    let program = ir::build(isa, false, 256)?;
    Ok(collect_uncovered_sgpr_insts(&program, uncovered))
}

/// Return up to [`MAX_FSSM_DIAG_INSTS`] unique instruction summaries reading an
/// entry VGPR listed in `unmapped`, propagating through phi nodes.
pub(super) fn collect_unmapped_vgpr_insts(program: &ir::Program, unmapped: &[u8]) -> Vec<String> {
    if unmapped.is_empty() {
        return Vec::new();
    }
    let unmapped_set: HashSet<u8> = unmapped.iter().copied().collect();
    let mut entry_vgprs: HashMap<Value, u8> = HashMap::new();
    for &(reg, val) in &program.inputs {
        if let Reg::V(r) = reg {
            entry_vgprs.insert(val, r);
        }
    }
    let mut phi_args: HashMap<Value, Vec<Value>> = HashMap::new();
    for block in &program.blocks {
        for phi in &block.phis {
            phi_args.insert(phi.value, phi.args.clone());
        }
    }
    let mut value_cache: HashMap<Value, bool> = HashMap::new();
    let mut reaches_unmapped = |start: Value| -> bool {
        if let Some(&cached) = value_cache.get(&start) {
            return cached;
        }
        let mut visited = HashSet::new();
        let mut worklist = vec![start];
        let mut found = false;
        while let Some(val) = worklist.pop() {
            if !visited.insert(val) {
                continue;
            }
            if entry_vgprs
                .get(&val)
                .is_some_and(|vgpr| unmapped_set.contains(vgpr))
            {
                found = true;
                break;
            }
            if let Some(&cached) = value_cache.get(&val)
                && cached
            {
                found = true;
                break;
            }
            if let Some(args) = phi_args.get(&val) {
                worklist.extend_from_slice(args);
            }
        }
        value_cache.insert(start, found);
        found
    };

    let check_op = |inst: &ir::Inst,
                    op: Operand,
                    labels: &mut Vec<String>,
                    reaches: &mut dyn FnMut(Value) -> bool| {
        if let Operand::Vector { reg, dwords } = op {
            let count = dwords.max(1);
            let mut hits_unmapped = false;
            for d in 0..count {
                let r = reg.saturating_add(d);
                if let Some(val) = inst.read(Reg::V(r))
                    && reaches(val)
                {
                    hits_unmapped = true;
                    break;
                }
            }
            if hits_unmapped {
                let label = format_vector_operand(reg, dwords);
                if !labels.contains(&label) {
                    labels.push(label);
                }
            }
        }
    };

    let mut out = Vec::new();
    let mut seen = HashSet::new();
    'blocks: for block in &program.blocks {
        for inst in &block.insts {
            let name = inst.name();
            let mut labels = Vec::new();
            let is_movrel_or_swap = matches!(
                name,
                "v_movrels_b32"
                    | "v_movreld_b32"
                    | "v_movrelsd_b32"
                    | "v_movrelsd_2_b32"
                    | "v_swaprel_b32"
                    | "v_swap_b32"
            );
            match &inst.fields {
                Fields::Sop { src, .. } => {
                    for &op in src {
                        check_op(inst, op, &mut labels, &mut reaches_unmapped);
                    }
                }
                Fields::Sopp { .. } => {}
                Fields::Smem {
                    data,
                    base,
                    soffset,
                    ..
                } => {
                    if let Some(op) = *data
                        && name.contains("_store_")
                    {
                        check_op(inst, op, &mut labels, &mut reaches_unmapped);
                    }
                    check_op(inst, *base, &mut labels, &mut reaches_unmapped);
                    check_op(inst, *soffset, &mut labels, &mut reaches_unmapped);
                }
                Fields::Valu(v) => {
                    for &op in &v.src {
                        check_op(inst, op, &mut labels, &mut reaches_unmapped);
                    }
                    if is_movrel_or_swap && let Some(d) = v.dst {
                        check_op(inst, d, &mut labels, &mut reaches_unmapped);
                    }
                }
                Fields::Vintrp { src, .. } => {
                    check_op(inst, *src, &mut labels, &mut reaches_unmapped);
                }
                Fields::Ds { addr, data, .. } => {
                    if let Some(op) = *addr {
                        check_op(inst, op, &mut labels, &mut reaches_unmapped);
                    }
                    for &op in data {
                        check_op(inst, op, &mut labels, &mut reaches_unmapped);
                    }
                }
                Fields::Buffer {
                    data,
                    addr,
                    rsrc,
                    soffset,
                    offen,
                    idxen,
                    ..
                } => {
                    if *offen || *idxen {
                        check_op(inst, *addr, &mut labels, &mut reaches_unmapped);
                    }
                    if let Some(op) = *data
                        && (name.contains("_store_") || name.contains("_atomic_"))
                    {
                        check_op(inst, op, &mut labels, &mut reaches_unmapped);
                    }
                    check_op(inst, *rsrc, &mut labels, &mut reaches_unmapped);
                    check_op(inst, *soffset, &mut labels, &mut reaches_unmapped);
                }
                Fields::Image {
                    data,
                    addr,
                    rsrc,
                    sampler,
                    ..
                } => {
                    if name.contains("_store") || name.contains("_atomic_") {
                        check_op(inst, *data, &mut labels, &mut reaches_unmapped);
                    }
                    for &op in addr {
                        check_op(inst, op, &mut labels, &mut reaches_unmapped);
                    }
                    check_op(inst, *rsrc, &mut labels, &mut reaches_unmapped);
                    if let Some(op) = *sampler {
                        check_op(inst, op, &mut labels, &mut reaches_unmapped);
                    }
                }
                Fields::Flat {
                    addr, data, saddr, ..
                } => {
                    if let Some(op) = *addr {
                        check_op(inst, op, &mut labels, &mut reaches_unmapped);
                    }
                    if let Some(op) = *data {
                        check_op(inst, op, &mut labels, &mut reaches_unmapped);
                    }
                    if let Some(op) = *saddr {
                        check_op(inst, op, &mut labels, &mut reaches_unmapped);
                    }
                }
                Fields::Exp { src, .. } => {
                    for op in src.iter().flatten() {
                        check_op(inst, *op, &mut labels, &mut reaches_unmapped);
                    }
                }
            }
            if is_movrel_or_swap {
                for &(rreg, val) in &inst.reads {
                    if let Reg::V(r) = rreg
                        && reaches_unmapped(val)
                    {
                        let label = format!("v{r}");
                        if !labels.contains(&label) {
                            labels.push(label);
                        }
                    }
                }
            }
            if !labels.is_empty() {
                let entry = format!("{name}({})", labels.join(","));
                if seen.insert(entry.clone()) {
                    out.push(entry);
                    if out.len() >= MAX_FSSM_DIAG_INSTS {
                        break 'blocks;
                    }
                }
            }
        }
    }
    out
}

pub(super) struct FssmExtDiag {
    pub(super) hdr_100_130: String,
    pub(super) hdr_100_160: String,
    pub(super) t1_cnt: u32,
    pub(super) t1_skip: usize,
    pub(super) t1_sample: String,
    pub(super) valid_code_range: bool,
}

fn format_bounded_dword_window(raw: &[u8], start: usize, end_limit: usize) -> String {
    let mut out = String::new();
    let mut off = start;
    while let Some(next) = off.checked_add(4) {
        if next > end_limit {
            break;
        }
        if !out.is_empty() {
            out.push(',');
        }
        let _ = write!(out, "0x{:08x}", read_u32_le(raw, off));
        off = next;
    }
    out
}

fn format_fssm_hdr_nz_window(raw: &[u8], code_off: usize) -> String {
    let limit = FSSM_HDR_NZ_WINDOW_END.min(code_off).min(raw.len());
    let mut out = String::new();
    let mut emitted = 0usize;
    let mut omitted = 0usize;
    let mut off = FSSM_HDR_NZ_WINDOW_START;
    while let Some(next) = off.checked_add(4) {
        if next > limit {
            break;
        }
        let val = read_u32_le(raw, off);
        if val != 0 {
            if emitted < MAX_FSSM_HDR_NZ_ENTRIES {
                if !out.is_empty() {
                    out.push(',');
                }
                let _ = write!(out, "0x{off:02x}:0x{val:08x}");
                emitted += 1;
            } else {
                omitted += 1;
            }
        }
        off = next;
    }
    if omitted > 0 {
        let _ = write!(out, ",+{omitted}");
    }
    out
}

fn format_fssm_hdr_130_140_window(raw: &[u8], code_off: usize) -> String {
    let limit = raw.len().min(code_off).min(FSSM_HDR_130_140_END);
    format_bounded_dword_window(raw, FSSM_HDR_130_140_START, limit)
}

fn format_fssm_tail_after_ud(hdr: FssmDiagHeader, raw: &[u8]) -> String {
    if !is_code_range_consistent(hdr, raw) {
        return String::new();
    }
    let Some(ud_off) = hdr.user_data_off else {
        return String::new();
    };
    if ud_off == FSSM_NO_USER_DATA_OFFSET {
        return String::new();
    }
    let Some(ud_bytes) = (hdr.user_data_count as usize).checked_mul(FSSM_USER_DATA_ENTRY_BYTES)
    else {
        return String::new();
    };
    let Some(ud_end) = (ud_off as usize).checked_add(ud_bytes) else {
        return String::new();
    };
    if ud_end < hdr.code_end || ud_end > raw.len() {
        return String::new();
    }
    let total_dwords = (raw.len() - ud_end) / 4;
    let emit_count = total_dwords.min(FSSM_TAIL_AFTER_UD_MAX_DWORDS);
    let mut out = String::new();
    for i in 0..emit_count {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "0x{:08x}", read_u32_le(raw, ud_end + i * 4));
    }
    if total_dwords > emit_count {
        let _ = write!(out, ",+{}", total_dwords - emit_count);
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FssmPreambleDiag {
    len_ok: bool,
    hdr_match: bool,
    tag4_match: bool,
    tag7_match: bool,
    stripped: bool,
}

impl FssmPreambleDiag {
    fn format(self, isa_len: usize) -> String {
        format!(
            "len_ok={},hdr_match={},tag4_match={},tag7_match={},stripped={},isa_len=0x{isa_len:x}",
            self.len_ok, self.hdr_match, self.tag4_match, self.tag7_match, self.stripped,
        )
    }
}

pub(super) fn is_recognized_preamble_hdr(pre_hdr: [u32; 4], stage: Option<ShaderStage>) -> bool {
    if matches!(pre_hdr, [0, 0, 0, 0] | [1, 1, 0, 0]) {
        return true;
    }
    (matches!(stage, Some(ShaderStage::Compute | ShaderStage::Mesh))
        && (1..=MAX_COMPUTE_WORKGROUP_THREADS).contains(&pre_hdr[0])
        && (1..=MAX_COMPUTE_WORKGROUP_THREADS).contains(&pre_hdr[1])
        && pre_hdr[2] <= MAX_COMPUTE_PREAMBLE_DW2
        && pre_hdr[3] == 0)
        || (stage == Some(ShaderStage::Mesh)
            && (1..=256).contains(&(pre_hdr[0] & 0xFFFF))
            && pre_hdr[1] <= MAX_COMPUTE_PREAMBLE_DW2
            && pre_hdr[2] == 0
            && pre_hdr[3] == 0)
}

fn inspect_fssm_code_preamble<'a>(
    raw: &'a [u8],
    hdr: FssmDiagHeader,
    isa: &[u8],
) -> (&'a [u8], FssmPreambleDiag) {
    let trimmed = raw
        .get(hdr.code_off..hdr.code_end.min(raw.len()))
        .map(trim_trailing_code_end)
        .unwrap_or(&[]);
    let len_ok = trimmed.len() > FSSM_CODE_PREAMBLE_BYTES;
    let (hdr_match, tag4_match, tag7_match) = if len_ok {
        let pre_hdr = [
            read_u32_le(trimmed, 0x00),
            read_u32_le(trimmed, 0x04),
            read_u32_le(trimmed, 0x08),
            read_u32_le(trimmed, 0x0C),
        ];
        let dw4 = read_u32_le(trimmed, 0x10);
        let dw7 = read_u32_le(trimmed, 0x1C);
        (
            is_recognized_preamble_hdr(pre_hdr, Some(ShaderStage::Compute)),
            (dw4 >> 16) == FSSM_PREAMBLE_RECORD_TAG,
            (dw7 >> 16) == FSSM_PREAMBLE_RECORD_TAG,
        )
    } else {
        (false, false, false)
    };
    let stripped = len_ok
        && hdr_match
        && tag4_match
        && tag7_match
        && isa == &trimmed[FSSM_CODE_PREAMBLE_BYTES..];
    (
        trimmed,
        FssmPreambleDiag {
            len_ok,
            hdr_match,
            tag4_match,
            tag7_match,
            stripped,
        },
    )
}

fn format_inst_mnemonic_or_tag(inst: &gfx10::Instruction) -> String {
    match inst.name() {
        Some(name) => format!("{name}@0x{:x}", inst.offset),
        None => format!(
            "{:?}:0x{:x}@0x{:x}",
            inst.encoding, inst.opcode, inst.offset
        ),
    }
}

pub(super) struct FssmErrOpWindow {
    pub(super) err_op: String,
    pub(super) err_win: String,
    pub(super) center_inst: gfx10::Instruction,
}

pub(super) fn spv_err_offset(err: &gfx10_spv::ShaderError) -> Option<usize> {
    match *err {
        gfx10_spv::ShaderError::Isa { offset, .. }
        | gfx10_spv::ShaderError::Unsupported { offset, .. } => Some(offset),
        gfx10_spv::ShaderError::NotDxbc | gfx10_spv::ShaderError::Malformed(_) => None,
    }
}

fn err_op_name_for_sig(err_op: Option<&str>) -> String {
    match err_op {
        Some(s) => s.split('@').next().unwrap_or(s).to_string(),
        None => String::new(),
    }
}

pub(super) fn extract_spv_err_op_window_from_decoded(
    decoded: &[gfx10::Instruction],
    offset: usize,
) -> Option<FssmErrOpWindow> {
    let center = decoded.iter().position(|inst| {
        let byte_len = inst.words.len().saturating_mul(4);
        let end = inst.offset.saturating_add(byte_len);
        offset >= inst.offset && offset < end
    })?;
    let err_op = format_inst_mnemonic_or_tag(&decoded[center]);
    let start = center.saturating_sub(FSSM_SPV_ERR_OP_WINDOW_RADIUS);
    let end = center
        .saturating_add(FSSM_SPV_ERR_OP_WINDOW_RADIUS)
        .saturating_add(1)
        .min(decoded.len());
    let mut err_win = String::new();
    for (i, inst) in decoded[start..end].iter().enumerate() {
        if i > 0 {
            err_win.push(',');
        }
        err_win.push_str(&format_inst_mnemonic_or_tag(inst));
    }
    Some(FssmErrOpWindow {
        err_op,
        err_win,
        center_inst: decoded[center].clone(),
    })
}

pub(super) fn extract_spv_err_op_window(
    isa: &[u8],
    offset: Option<usize>,
) -> Option<FssmErrOpWindow> {
    let off = offset?;
    let decoded = gfx10::decode(isa).ok()?;
    extract_spv_err_op_window_from_decoded(&decoded, off)
}

fn format_fssm_code_head_mnemonics(decoded: &[gfx10::Instruction]) -> String {
    let mut out = String::new();
    for (i, inst) in decoded.iter().take(MAX_FSSM_CODE_HEAD_INSTS).enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format_inst_mnemonic_or_tag(inst));
    }
    out
}

pub(super) fn sanitize_diag_error(err: &str) -> String {
    sanitize_diag_error_with_cap(err, MAX_FSSM_DIAG_ERR_CHARS)
}

fn sanitize_diag_error_with_cap(err: &str, max_chars: usize) -> String {
    let mut out = String::new();
    let mut pending_space = false;
    for ch in err.chars() {
        if ch.is_whitespace() || ch.is_control() {
            if !out.is_empty() {
                pending_space = true;
            }
            continue;
        }
        if pending_space {
            if out.len() >= max_chars {
                break;
            }
            out.push(' ');
            pending_space = false;
        }
        if out.len() >= max_chars {
            break;
        }
        let mapped = match ch {
            '/' | '\\' => '_',
            c if c.is_ascii() => c,
            _ => '?',
        };
        out.push(mapped);
    }
    out
}

fn format_fssm_program_io_summary(
    program: &ir::Program,
    decoded: &[gfx10::Instruction],
    isa_len: usize,
    covered_sgprs: &[bool; FIRST_SPECIAL_SGPR as usize],
) -> String {
    let (real_vgprs, real_sgprs, _, _, _) = collect_real_source_reads(
        program,
        decoded,
        isa_len,
        ShaderStage::Compute,
        &[],
        covered_sgprs,
    );
    let has_lds = program
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(|inst| matches!(inst.fields, Fields::Ds { .. }));
    let sgprs_vec: Vec<u8> = real_sgprs.into_iter().collect();
    format!(
        "vgprs=[{}],sgprs=[{}],lds={has_lds}",
        format_vgpr_list(&real_vgprs),
        format_sgpr_list(&sgprs_vec),
    )
}

pub(super) fn format_fssm_io_from_builders<E32: std::fmt::Display, E64: std::fmt::Display>(
    isa_len: usize,
    decoded: &[gfx10::Instruction],
    covered_sgprs: &[bool; FIRST_SPECIAL_SGPR as usize],
    w32: Result<ir::Program, E32>,
    w64: impl FnOnce() -> Result<ir::Program, E64>,
) -> String {
    match w32 {
        Ok(program) => format!(
            "w32=ok({})",
            format_fssm_program_io_summary(&program, decoded, isa_len, covered_sgprs),
        ),
        Err(e32) => {
            let prefix = format!("w32=err({})", sanitize_diag_error(&e32.to_string()));
            match w64() {
                Ok(program64) => format!(
                    "{prefix},w64=ok({})",
                    format_fssm_program_io_summary(&program64, decoded, isa_len, covered_sgprs),
                ),
                Err(e64) => format!(
                    "{prefix},w64=err({})",
                    sanitize_diag_error(&e64.to_string())
                ),
            }
        }
    }
}

fn format_first_decoded_op(decoded: &[gfx10::Instruction]) -> String {
    match decoded.first() {
        Some(inst) => format_inst_mnemonic_or_tag(inst),
        None => "none".to_string(),
    }
}

fn format_fssm_compute_io_summary_decoded(
    isa: &[u8],
    decoded: &[gfx10::Instruction],
    user_data: &[FssmUserDataEntry],
    table1: &[FssmTable1Entry],
) -> String {
    let covered_sgprs = compute_covered_sgprs(user_data, table1);
    let summary = format_fssm_io_from_builders(
        isa.len(),
        decoded,
        &covered_sgprs,
        ir::build(isa, false, 256),
        || ir::build(isa, true, 256),
    );
    if summary.contains("=ok(") {
        summary
    } else {
        format!("{summary},first_op={}", format_first_decoded_op(decoded))
    }
}

fn format_fssm_compute_io_summary(
    isa: &[u8],
    user_data: &[FssmUserDataEntry],
    table1: &[FssmTable1Entry],
) -> String {
    let decoded = match gfx10::decode(isa) {
        Ok(d) => d,
        Err(e) => return format!("decode_err({})", sanitize_diag_error(&e.to_string())),
    };
    format_fssm_compute_io_summary_decoded(isa, &decoded, user_data, table1)
}

/// Returns `true` only when `[hdr.code_off, hdr.code_end)` is strictly in bounds
/// of `raw`, non-empty, starts at or after the `0xF0` minimum header, and matches
/// the raw header's `code_off` (`+0xC0`), `code_size` (`+0xC8`), and `code_end` (`+0xE8`).
fn is_code_range_consistent(hdr: FssmDiagHeader, raw: &[u8]) -> bool {
    if hdr.code_off < FSSM_MIN_HEADER_BYTES
        || hdr.code_end <= hdr.code_off
        || hdr.code_end > raw.len()
        || raw.len() < FSSM_MIN_HEADER_BYTES
    {
        return false;
    }
    let raw_code_off = read_u32_le(raw, 0xC0) as usize;
    let raw_code_size = read_u32_le(raw, 0xC8) as usize;
    let raw_code_end = read_u32_le(raw, 0xE8) as usize;
    raw_code_off == hdr.code_off
        && raw_code_end == hdr.code_end
        && hdr.code_off.checked_add(raw_code_size) == Some(hdr.code_end)
}

fn read_fssm_t1_count(hdr: FssmDiagHeader, raw: &[u8]) -> u32 {
    if raw.len().min(hdr.code_off) >= FSSM_T1_COUNT_OFFSET + 4 {
        read_u32_le(raw, FSSM_T1_COUNT_OFFSET)
    } else {
        0
    }
}

pub(super) fn extract_fssm_ext_diag(hdr: FssmDiagHeader, raw: &[u8]) -> FssmExtDiag {
    let hdr_100_130_limit = raw.len().min(hdr.code_off).min(FSSM_HDR_EXT_WINDOW_END);
    let hdr_100_130 =
        format_bounded_dword_window(raw, FSSM_HDR_EXT_WINDOW_START, hdr_100_130_limit);
    let hdr_100_160_limit = raw.len().min(hdr.code_off).min(FSSM_HDR_100_160_END);
    let hdr_100_160 =
        format_bounded_dword_window(raw, FSSM_HDR_EXT_WINDOW_START, hdr_100_160_limit);

    let t1_cnt = read_fssm_t1_count(hdr, raw);
    let valid_code_range = is_code_range_consistent(hdr, raw);

    let mut t1_skip = 0usize;
    let mut t1_sample = String::new();
    if t1_cnt > 0 && valid_code_range {
        let t1_bytes = (t1_cnt as usize).saturating_mul(FSSM_USER_DATA_ENTRY_BYTES);
        let ud_off_cap = match hdr.user_data_off {
            Some(ud_off)
                if ud_off != FSSM_NO_USER_DATA_OFFSET && (ud_off as usize) >= hdr.code_end =>
            {
                ud_off as usize
            }
            _ => raw.len(),
        };
        let t1_region_end = raw.len().min(ud_off_cap);
        let mut cursor = hdr.code_end;
        while let Some(end) = cursor.checked_add(4) {
            if end > t1_region_end {
                break;
            }
            if cursor < hdr.code_end && end > hdr.code_off {
                break;
            }
            if read_u32_le(raw, cursor) == S_CODE_END {
                t1_skip += 1;
                cursor = end;
            } else {
                break;
            }
        }
        let t1_limit = t1_region_end.min(cursor.saturating_add(t1_bytes));
        for i in 0..FSSM_T1_SAMPLE_MAX_DWORDS {
            let Some(pos) = cursor.checked_add(i * 4) else {
                break;
            };
            let Some(end) = pos.checked_add(4) else {
                break;
            };
            if end > t1_limit {
                break;
            }
            if pos < hdr.code_end && end > hdr.code_off {
                break;
            }
            if !t1_sample.is_empty() {
                t1_sample.push(',');
            }
            let _ = write!(t1_sample, "0x{:08x}", read_u32_le(raw, pos));
        }
    }

    FssmExtDiag {
        hdr_100_130,
        hdr_100_160,
        t1_cnt,
        t1_skip,
        t1_sample,
        valid_code_range,
    }
}

fn extract_fssm_ud_sample(hdr: FssmDiagHeader, raw: &[u8], valid_code_range: bool) -> String {
    let mut ud_sample = String::new();
    if hdr.user_data_count > 0
        && let Some(ud_off) = hdr.user_data_off
        && ud_off != FSSM_NO_USER_DATA_OFFSET
    {
        let isa_start = hdr.code_off;
        let isa_end = if valid_code_range {
            hdr.code_end
        } else {
            raw.len()
        };
        let base = ud_off as usize;
        let ud_bytes = (hdr.user_data_count as usize).saturating_mul(FSSM_USER_DATA_ENTRY_BYTES);
        let ud_limit = raw.len().min(base.saturating_add(ud_bytes));
        for i in 0..FSSM_UD_SAMPLE_MAX_DWORDS {
            let Some(pos) = base.checked_add(i * 4) else {
                break;
            };
            let Some(end) = pos.checked_add(4) else {
                break;
            };
            if end > ud_limit {
                break;
            }
            if pos < isa_end && end > isa_start {
                break;
            }
            if !ud_sample.is_empty() {
                ud_sample.push(',');
            }
            let _ = write!(ud_sample, "0x{:08x}", read_u32_le(raw, pos));
        }
    }
    ud_sample
}

/// Format a single-line, privacy-safe `fssm_sgpr_diag` trace record.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn format_fssm_sgpr_diag(
    stage: ShaderStage,
    reason: &str,
    uncovered: &[u8],
    read: &BTreeSet<u8>,
    user_data: &[FssmUserDataEntry],
    root_sig: Option<&NyrsRootSignature>,
    insts: &[String],
    hdr: FssmDiagHeader,
    raw: &[u8],
    swappc_skip: Option<&str>,
) -> String {
    format_fssm_sgpr_diag_with_table1(
        stage,
        reason,
        uncovered,
        read,
        user_data,
        &[],
        root_sig,
        insts,
        hdr,
        raw,
        swappc_skip,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn format_fssm_sgpr_diag_with_table1(
    stage: ShaderStage,
    reason: &str,
    uncovered: &[u8],
    read: &BTreeSet<u8>,
    user_data: &[FssmUserDataEntry],
    table1: &[FssmTable1Entry],
    root_sig: Option<&NyrsRootSignature>,
    insts: &[String],
    hdr: FssmDiagHeader,
    raw: &[u8],
    swappc_skip: Option<&str>,
    prim_skip: Option<&str>,
    m0_other: Option<&str>,
) -> String {
    let read_vec: Vec<u8> = read.iter().copied().collect();
    let mut ud_off = String::new();
    write_opt_hex(&mut ud_off, hdr.user_data_off);
    let insts_slice = &insts[..insts.len().min(MAX_FSSM_DIAG_INSTS)];
    let ext = extract_fssm_ext_diag(hdr, raw);
    let ud_sample = extract_fssm_ud_sample(hdr, raw, ext.valid_code_range);
    let mut line = format!(
        "[nyxia-d3d12] fssm_sgpr_diag stage={} reason={} uncovered=[{}] read=[{}] ud=[{}] rs={} insts=[{}] hdr={{sec={},code_off=0x{:x},ud_off={},ud_cnt={}}} hdr_100_130=[{}] t1_cnt={} t1_skip={} t1_sample=[{}] ud_sample=[{}]",
        stage_label(Some(stage)),
        reason,
        format_sgpr_list(uncovered),
        format_sgpr_list(&read_vec),
        format_user_data_summary(user_data),
        format_root_sig_summary(root_sig),
        insts_slice.join(","),
        hdr.section_count,
        hdr.code_off,
        ud_off,
        hdr.user_data_count,
        ext.hdr_100_130,
        ext.t1_cnt,
        ext.t1_skip,
        ext.t1_sample,
        ud_sample,
    );
    if !table1.is_empty() {
        let _ = write!(line, " t1=[{}]", format_table1_summary(table1));
    }
    if let Some(skip) = swappc_skip {
        let _ = write!(line, " swappc_skip={skip}");
    }
    if let Some(skip) = prim_skip {
        let _ = write!(line, " prim_skip={skip}");
    }
    if let Some(m0) = m0_other {
        let _ = write!(line, " m0_other={m0}");
    }
    line
}

/// Format a single-line, privacy-safe `fssm_hdr_diag` trace record.
#[must_use]
pub fn format_fssm_hdr_diag(
    stage: Option<ShaderStage>,
    reason: &str,
    hdr: FssmDiagHeader,
    raw: &[u8],
    root_sig: Option<&NyrsRootSignature>,
) -> String {
    let mut ud_off_str = String::new();
    write_opt_hex(&mut ud_off_str, hdr.user_data_off);

    let hdr_limit = raw
        .len()
        .min(hdr.code_off)
        .min(FSSM_HDR_WINDOW_END_INCLUSIVE + 4);
    let hdr_words = format_bounded_dword_window(raw, FSSM_HDR_WINDOW_START, hdr_limit);
    let ext = extract_fssm_ext_diag(hdr, raw);
    let ud_sample = extract_fssm_ud_sample(hdr, raw, ext.valid_code_range);

    format!(
        "[nyxia-d3d12] fssm_hdr_diag stage={} reason={} rs={} hdr={{sec={},code_off=0x{:x},code_end=0x{:x},ud_off={},ud_cnt={}}} hdr_c0_104=[{}] hdr_100_130=[{}] t1_cnt={} t1_skip={} t1_sample=[{}] ud_sample=[{}]",
        stage_label(stage),
        reason,
        format_root_sig_summary(root_sig),
        hdr.section_count,
        hdr.code_off,
        hdr.code_end,
        ud_off_str,
        hdr.user_data_count,
        hdr_words,
        ext.hdr_100_130,
        ext.t1_cnt,
        ext.t1_skip,
        ext.t1_sample,
        ud_sample,
    )
}

/// Format a single-line, privacy-safe `fssm_hdr_diag` trace record for a compute
/// shader, appending bounded non-zero header register dwords (`hdr_nz=[...]`),
/// fixed header windows (`hdr_04_10=[...]`, `hdr_130_140=[...]`), container length
/// (`raw_len=0x...`), bounded post-user-data tail dwords (`tail_after_ud=[...]`),
/// structural preamble match flags (`preamble={...}`), bounded decoded instruction
/// mnemonics without raw ISA dwords (`code_head=[...]`), optional decoded Table 1
/// summary (`t1=[...]`), lightweight Wave32/Wave64 entry IO/LDS usage (`cs_io={...}`),
/// and optional `cs_io_post_preamble={...}` when preamble record tags match without
/// stripping.
///
/// Non-compute [`format_fssm_hdr_diag`] formatting is intentionally left unchanged.
#[must_use]
pub fn format_fssm_compute_hdr_diag(
    reason: &str,
    hdr: FssmDiagHeader,
    raw: &[u8],
    table1: &[FssmTable1Entry],
    isa: &[u8],
    user_data: &[FssmUserDataEntry],
    root_sig: Option<&NyrsRootSignature>,
) -> String {
    let hdr_nz = format_fssm_hdr_nz_window(raw, hdr.code_off);
    let hdr_130_140 = format_fssm_hdr_130_140_window(raw, hdr.code_off);
    let (trimmed, preamble) = inspect_fssm_code_preamble(raw, hdr, isa);
    let decoded = gfx10::decode(isa);
    let code_head = match &decoded {
        Ok(insts) => format_fssm_code_head_mnemonics(insts),
        Err(_) => String::new(),
    };
    let t1_summary = if table1.is_empty() {
        String::new()
    } else {
        format_table1_summary(table1)
    };
    format_fssm_compute_hdr_diag_with_parts(
        reason,
        hdr,
        raw,
        &hdr_nz,
        &hdr_130_140,
        trimmed,
        preamble,
        &code_head,
        &t1_summary,
        isa,
        decoded,
        user_data,
        table1,
        root_sig,
    )
}

#[allow(clippy::too_many_arguments)]
fn format_fssm_compute_hdr_diag_with_parts(
    reason: &str,
    hdr: FssmDiagHeader,
    raw: &[u8],
    hdr_nz: &str,
    hdr_130_140: &str,
    trimmed: &[u8],
    preamble: FssmPreambleDiag,
    code_head: &str,
    t1_summary: &str,
    isa: &[u8],
    decoded: Result<Vec<gfx10::Instruction>, gfx10_spv::ShaderError>,
    user_data: &[FssmUserDataEntry],
    table1: &[FssmTable1Entry],
    root_sig: Option<&NyrsRootSignature>,
) -> String {
    let mut line = format_fssm_hdr_diag(Some(ShaderStage::Compute), reason, hdr, raw, root_sig);
    let hdr_04_10_limit = raw.len().min(hdr.code_off).min(FSSM_HDR_04_10_END);
    let hdr_04_10 = format_bounded_dword_window(raw, FSSM_HDR_04_10_START, hdr_04_10_limit);
    let tail_after_ud = format_fssm_tail_after_ud(hdr, raw);
    let preamble_str = preamble.format(isa.len());
    let _ = write!(
        line,
        " hdr_nz=[{hdr_nz}] hdr_04_10=[{hdr_04_10}] hdr_130_140=[{hdr_130_140}] raw_len=0x{:x} tail_after_ud=[{tail_after_ud}] preamble={{{preamble_str}}} code_head=[{code_head}]",
        raw.len(),
    );
    if !t1_summary.is_empty() {
        let _ = write!(line, " t1=[{t1_summary}]");
    }
    let cs_io = match decoded {
        Ok(insts) => format_fssm_compute_io_summary_decoded(isa, &insts, user_data, table1),
        Err(e) => format!("decode_err({})", sanitize_diag_error(&e.to_string())),
    };
    let _ = write!(line, " cs_io={{{cs_io}}}");
    if !preamble.stripped && preamble.tag4_match && preamble.tag7_match && preamble.len_ok {
        let post_io =
            format_fssm_compute_io_summary(&trimmed[FSSM_CODE_PREAMBLE_BYTES..], user_data, table1);
        let _ = write!(line, " cs_io_post_preamble={{{post_io}}}");
    }
    line
}

/// Format a single-line, privacy-safe `fssm_spv_err_diag` trace record.
#[must_use]
pub fn format_fssm_spv_err_diag(
    stage: ShaderStage,
    phase: &str,
    err: &str,
    hdr: FssmDiagHeader,
    raw: &[u8],
) -> String {
    let sanitized_err = sanitize_diag_error_with_cap(err, MAX_FSSM_SPV_ERR_CHARS);
    let t1_cnt = read_fssm_t1_count(hdr, raw);
    format!(
        "[nyxia-d3d12] fssm_spv_err_diag stage={} phase={} err={} hdr={{sec={},code_off=0x{:x},code_end=0x{:x},ud_cnt={},t1_cnt={}}}",
        stage_label(Some(stage)),
        phase,
        sanitized_err,
        hdr.section_count,
        hdr.code_off,
        hdr.code_end,
        hdr.user_data_count,
        t1_cnt,
    )
}

fn format_w64_probe_status(res: Result<(), &str>) -> String {
    match res {
        Ok(()) => "ok".to_string(),
        Err(e) => format!(
            "err({})",
            sanitize_diag_error_with_cap(e, MAX_FSSM_SPV_ERR_CHARS)
        ),
    }
}

/// Format a single-line, privacy-safe `fssm_spv_err_diag` trace record for a
/// compute shader, including structural metadata and Wave64 probe outcomes.
///
/// Emits zero raw ISA dwords.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn format_fssm_compute_spv_err_diag(
    phase: &str,
    err: &str,
    hdr: FssmDiagHeader,
    raw: &[u8],
    local_size: Option<[u32; 3]>,
    rsrc2: Option<u32>,
    w64_ir: Result<(), &str>,
    w64_emit: Option<Result<(), &str>>,
) -> String {
    let mut line = format_fssm_spv_err_diag(ShaderStage::Compute, phase, err, hdr, raw);
    if let Some([x, y, z]) = local_size {
        let _ = write!(line, " local=[{x},{y},{z}]");
    }
    if let Some(r2) = rsrc2 {
        let _ = write!(line, " rsrc2=0x{r2:08x}");
    }
    let _ = write!(line, " w64_ir={}", format_w64_probe_status(w64_ir));
    if let Some(emit) = w64_emit {
        let _ = write!(line, " w64_emit={}", format_w64_probe_status(emit));
    }
    line
}

/// Format a single-line, privacy-safe `fssm_vgpr_diag` trace record.
#[must_use]
pub fn format_fssm_vgpr_diag(
    stage: ShaderStage,
    reason: &str,
    read_vgprs: &BTreeSet<u8>,
    inputs: &[DxbcSignatureElement],
    hdr: FssmDiagHeader,
    raw: &[u8],
) -> String {
    let mut ud_off = String::new();
    write_opt_hex(&mut ud_off, hdr.user_data_off);
    let ext = extract_fssm_ext_diag(hdr, raw);
    format!(
        "[nyxia-d3d12] fssm_vgpr_diag stage={} reason={} read_vgprs=[{}] isg=[{}] hdr={{sec={},code_off=0x{:x},ud_off={},ud_cnt={}}} hdr_100_160=[{}] t1_cnt={} t1_skip={} t1_sample=[{}]",
        stage_label(Some(stage)),
        reason,
        format_vgpr_list(read_vgprs),
        format_isg_summary(inputs),
        hdr.section_count,
        hdr.code_off,
        ud_off,
        hdr.user_data_count,
        ext.hdr_100_160,
        ext.t1_cnt,
        ext.t1_skip,
        ext.t1_sample,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn format_fssm_vgpr_diag_with_details(
    stage: ShaderStage,
    reason: &str,
    read_vgprs: &BTreeSet<u8>,
    inputs: &[DxbcSignatureElement],
    hdr: FssmDiagHeader,
    raw: &[u8],
    unmapped_vgprs: &[u8],
    mapped_summary: &str,
    vgpr_insts: &[String],
    bary: Option<(&BTreeSet<u8>, &BTreeSet<u8>)>,
) -> String {
    let mut line = format_fssm_vgpr_diag(stage, reason, read_vgprs, inputs, hdr, raw);
    let unmapped_set: BTreeSet<u8> = unmapped_vgprs.iter().copied().collect();
    let insts_slice = &vgpr_insts[..vgpr_insts.len().min(MAX_FSSM_DIAG_INSTS)];
    let _ = write!(
        line,
        " unmapped=[{}] mapped=[{}] vgpr_insts=[{}]",
        format_vgpr_list(&unmapped_set),
        mapped_summary,
        insts_slice.join(","),
    );
    if let Some((bary_i, bary_j)) = bary {
        let _ = write!(
            line,
            " bary_i=[{}] bary_j=[{}]",
            format_vgpr_list(bary_i),
            format_vgpr_list(bary_j),
        );
    }
    line
}

/// Format a single-line, privacy-safe `fssm_exp_target_diag` trace record.
#[must_use]
pub fn format_fssm_exp_target_diag(
    stage: ShaderStage,
    target: u8,
    osg_summary: &str,
    hdr: FssmDiagHeader,
    raw: &[u8],
) -> String {
    let mut ud_off = String::new();
    write_opt_hex(&mut ud_off, hdr.user_data_off);
    let ext = extract_fssm_ext_diag(hdr, raw);
    format!(
        "[nyxia-d3d12] fssm_exp_target_diag stage={} target={} osg=[{}] hdr={{sec={},code_off=0x{:x},ud_off={},ud_cnt={}}} hdr_100_160=[{}]",
        stage_label(Some(stage)),
        target,
        osg_summary,
        hdr.section_count,
        hdr.code_off,
        ud_off,
        hdr.user_data_count,
        ext.hdr_100_160,
    )
}

pub(super) fn maybe_emit_fssm_exp_target_diag(
    stage: ShaderStage,
    target: u8,
    osg_summary: &str,
    unpacked: &UnpackedFssm,
) {
    if !crate::trace::d3d12_trace_enabled() || EXP_TARGET_DIAG_DEDUPER.is_full(Some(stage)) {
        return;
    }
    if !EXP_TARGET_DIAG_DEDUPER.try_acquire(Some(stage), target) {
        return;
    }
    let hdr = FssmDiagHeader::from_raw(
        &unpacked.raw,
        unpacked.section_count,
        unpacked.code_off,
        unpacked.code_end,
    );
    eprintln!(
        "{}",
        format_fssm_exp_target_diag(stage, target, osg_summary, hdr, &unpacked.raw)
    );
}

pub(super) fn maybe_emit_fssm_sgpr_diag(
    ctx: &FssmSgprDiagCtx<'_>,
    reason: &'static str,
    uncovered: &[u8],
    real_sgpr_reads: &BTreeSet<u8>,
    user_data: &[FssmUserDataEntry],
    root_sig: Option<&NyrsRootSignature>,
) {
    if ctx.suppress_diag
        || !crate::trace::d3d12_trace_enabled()
        || SGPR_DIAG_DEDUPER.is_full(Some(ctx.stage))
    {
        return;
    }
    let stage = stage_label(Some(ctx.stage));
    let covered_summary = if !ctx.unpacked.table1.is_empty() {
        format_table1_summary(&ctx.unpacked.table1)
    } else {
        format_user_data_summary(user_data)
    };
    let root_sig_summary = format_root_sig_summary(root_sig);
    let prim_skip = ctx.prim_skip_for_uncovered(uncovered);
    let key = (
        stage,
        reason,
        uncovered.to_vec(),
        covered_summary,
        root_sig_summary,
        ctx.swappc_skip,
        prim_skip.clone(),
        ctx.m0_other,
    );
    if !SGPR_DIAG_DEDUPER.try_acquire(Some(ctx.stage), key) {
        return;
    }
    let insts = collect_uncovered_sgpr_insts(ctx.program, uncovered);
    let hdr = FssmDiagHeader::from_raw(
        &ctx.unpacked.raw,
        ctx.unpacked.section_count,
        ctx.unpacked.code_off,
        ctx.unpacked.code_end,
    );
    eprintln!(
        "{}",
        format_fssm_sgpr_diag_with_table1(
            ctx.stage,
            reason,
            uncovered,
            real_sgpr_reads,
            user_data,
            &ctx.unpacked.table1,
            root_sig,
            &insts,
            hdr,
            &ctx.unpacked.raw,
            ctx.swappc_skip,
            prim_skip.as_deref(),
            ctx.m0_other,
        )
    );
}

pub(super) fn maybe_emit_fssm_hdr_diag(
    stage: Option<ShaderStage>,
    reason: &'static str,
    raw: &[u8],
    section_count: u32,
    code_off: usize,
    code_end: usize,
    root_sig: Option<&NyrsRootSignature>,
) {
    if !crate::trace::d3d12_trace_enabled() || HDR_DIAG_DEDUPER.is_full(stage) {
        return;
    }
    let hdr = FssmDiagHeader::from_raw(raw, section_count, code_off, code_end);
    let root_sig_summary = format_root_sig_summary(root_sig);
    let key = (
        stage_label(stage),
        reason,
        hdr.section_count,
        hdr.code_off,
        hdr.user_data_off,
        hdr.user_data_count,
        root_sig_summary,
        String::new(),
        String::new(),
        String::new(),
        String::new(),
    );
    if !HDR_DIAG_DEDUPER.try_acquire(stage, key) {
        return;
    }
    eprintln!(
        "{}",
        format_fssm_hdr_diag(stage, reason, hdr, raw, root_sig)
    );
}

/// Format a single-line, privacy-safe `fssm_hdr_diag` trace record for a mesh
/// shader, appending `has_psv0`, `pre_hdr=[...]`, `hdr_04_10=[...]`,
/// `hdr_nz=[...]`, and `hdr_ext=[...]` so unexpected container layouts are
/// diagnosable without logging raw shader bytes or digests.
#[must_use]
pub fn format_fssm_mesh_hdr_diag(
    reason: &str,
    hdr: FssmDiagHeader,
    raw: &[u8],
    has_psv0: bool,
    root_sig: Option<&NyrsRootSignature>,
) -> String {
    let mut line = format_fssm_hdr_diag(Some(ShaderStage::Mesh), reason, hdr, raw, root_sig);
    let trimmed = raw
        .get(hdr.code_off..hdr.code_end.min(raw.len()))
        .map(trim_trailing_code_end)
        .unwrap_or(&[]);
    let pre_hdr = if trimmed.len() >= 16 {
        format!(
            "0x{:08x},0x{:08x},0x{:08x},0x{:08x}",
            read_u32_le(trimmed, 0x00),
            read_u32_le(trimmed, 0x04),
            read_u32_le(trimmed, 0x08),
            read_u32_le(trimmed, 0x0C),
        )
    } else {
        String::new()
    };
    let hdr_04_10_limit = raw.len().min(hdr.code_off).min(FSSM_HDR_04_10_END);
    let hdr_04_10 = format_bounded_dword_window(raw, FSSM_HDR_04_10_START, hdr_04_10_limit);
    let hdr_nz = format_fssm_hdr_nz_window(raw, hdr.code_off);
    let hdr_ext = format_fssm_hdr_130_140_window(raw, hdr.code_off);
    let _ = write!(
        line,
        " has_psv0={has_psv0} pre_hdr=[{pre_hdr}] hdr_04_10=[{hdr_04_10}] hdr_nz=[{hdr_nz}] hdr_ext=[{hdr_ext}]",
    );
    line
}

pub(super) fn maybe_emit_fssm_mesh_hdr_diag(
    reason: &'static str,
    unpacked: &UnpackedFssm,
    has_psv0: bool,
    root_sig: Option<&NyrsRootSignature>,
) {
    if !crate::trace::d3d12_trace_enabled() || HDR_DIAG_DEDUPER.is_full(Some(ShaderStage::Mesh)) {
        return;
    }
    let hdr = FssmDiagHeader::from_raw(
        &unpacked.raw,
        unpacked.section_count,
        unpacked.code_off,
        unpacked.code_end,
    );
    let line = format_fssm_mesh_hdr_diag(reason, hdr, &unpacked.raw, has_psv0, root_sig);
    let key = (
        stage_label(Some(ShaderStage::Mesh)),
        reason,
        hdr.section_count,
        hdr.code_off,
        hdr.user_data_off,
        hdr.user_data_count,
        format_root_sig_summary(root_sig),
        if has_psv0 {
            "psv0".to_string()
        } else {
            "no_psv0".to_string()
        },
        format_fssm_hdr_nz_window(&unpacked.raw, hdr.code_off),
        format_fssm_hdr_130_140_window(&unpacked.raw, hdr.code_off),
        String::new(),
    );
    if !HDR_DIAG_DEDUPER.try_acquire(Some(ShaderStage::Mesh), key) {
        return;
    }
    eprintln!("{line}");
}

pub(super) fn maybe_emit_fssm_compute_hdr_diag(
    reason: &'static str,
    unpacked: &UnpackedFssm,
    root_sig: Option<&NyrsRootSignature>,
) {
    if !crate::trace::d3d12_trace_enabled() || HDR_DIAG_DEDUPER.is_full(Some(ShaderStage::Compute))
    {
        return;
    }
    let hdr = FssmDiagHeader::from_raw(
        &unpacked.raw,
        unpacked.section_count,
        unpacked.code_off,
        unpacked.code_end,
    );
    let root_sig_summary = format_root_sig_summary(root_sig);
    let hdr_nz = format_fssm_hdr_nz_window(&unpacked.raw, hdr.code_off);
    let hdr_130_140 = format_fssm_hdr_130_140_window(&unpacked.raw, hdr.code_off);
    let (trimmed, preamble) = inspect_fssm_code_preamble(&unpacked.raw, hdr, &unpacked.isa);
    let decoded = gfx10::decode(&unpacked.isa);
    let code_head = match &decoded {
        Ok(insts) => format_fssm_code_head_mnemonics(insts),
        Err(_) => String::new(),
    };
    let t1_summary = if unpacked.table1.is_empty() {
        String::new()
    } else {
        format_table1_summary(&unpacked.table1)
    };
    let dedup_sig = format!("{}|{code_head}", preamble.format(unpacked.isa.len()));
    let key = (
        stage_label(Some(ShaderStage::Compute)),
        reason,
        hdr.section_count,
        hdr.code_off,
        hdr.user_data_off,
        hdr.user_data_count,
        root_sig_summary,
        hdr_nz.clone(),
        hdr_130_140.clone(),
        dedup_sig,
        t1_summary.clone(),
    );
    if !HDR_DIAG_DEDUPER.try_acquire(Some(ShaderStage::Compute), key) {
        return;
    }
    eprintln!(
        "{}",
        format_fssm_compute_hdr_diag_with_parts(
            reason,
            hdr,
            &unpacked.raw,
            &hdr_nz,
            &hdr_130_140,
            trimmed,
            preamble,
            &code_head,
            &t1_summary,
            &unpacked.isa,
            decoded,
            &unpacked.user_data,
            &unpacked.table1,
            root_sig,
        )
    );
}

pub(super) struct FssmComputeW64EmitCtx<'a> {
    pub(super) container: &'a DxbcContainer<'a>,
    pub(super) decoded: &'a [gfx10::Instruction],
    pub(super) covered_sgprs: &'a [bool; FIRST_SPECIAL_SGPR as usize],
    pub(super) root_sig: Option<&'a NyrsRootSignature>,
}

fn probe_compute_w64_emit(
    w64_program: &ir::Program,
    meta: FssmComputeMeta,
    unpacked: &UnpackedFssm,
    ctx: &FssmComputeW64EmitCtx<'_>,
) -> Result<(), String> {
    let (real_vgpr_reads, real_sgpr_reads, _, _, _) = collect_real_source_reads(
        w64_program,
        ctx.decoded,
        unpacked.isa.len(),
        ShaderStage::Compute,
        &[],
        ctx.covered_sgprs,
    );
    if meta
        .tg_size_sgpr
        .is_some_and(|s| real_sgpr_reads.contains(&s))
    {
        return Err("NOBC FSSM compute TG_SIZE_EN / GroupInfo input unsupported".to_string());
    }
    let user_sgpr_reads: BTreeSet<u8> = real_sgpr_reads
        .iter()
        .copied()
        .filter(|&sgpr| !meta.is_system_sgpr(sgpr))
        .collect();
    let diag_ctx = FssmSgprDiagCtx {
        stage: ShaderStage::Compute,
        program: w64_program,
        unpacked,
        swappc_skip: None,
        prim_skips: HashMap::new(),
        m0_other: None,
        suppress_diag: true,
    };
    let (root_block, bindings) = build_root_layout_and_bindings(
        &user_sgpr_reads,
        &unpacked.user_data,
        &unpacked.table1,
        ctx.root_sig,
        &diag_ctx,
    )
    .map_err(|e| e.to_string())?;
    if bindings.iter().any(|&(sgpr, _)| meta.is_system_sgpr(sgpr)) {
        return Err("NOBC FSSM compute user-data SGPR overlaps system SGPR".to_string());
    }
    let io_inputs = derive_stage_inputs(
        w64_program,
        ctx.container,
        ShaderStage::Compute,
        &real_vgpr_reads,
        &real_sgpr_reads,
        Some(meta),
        unpacked,
    )
    .map_err(|e| e.to_string())?;
    let io = Io {
        inputs: io_inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };
    let base_offset = ctx
        .root_sig
        .and_then(|rs| u32::try_from(rs.static_samplers.len()).ok())
        .unwrap_or(0);
    let (inline_static_samplers, static_sampler_sites) =
        resolve_inline_static_samplers(w64_program, base_offset).map_err(|e| e.to_string())?;
    let root_block = if !inline_static_samplers.is_empty() {
        root_block_with_sampler_table(&root_block).map_err(|e| e.to_string())?
    } else {
        root_block
    };
    let lds_bytes =
        compute_lds_bytes(w64_program, meta.rsrc2_lds_bytes).map_err(|e| e.to_string())?;
    emit_compute_with_fallback(
        w64_program,
        &io,
        &root_block,
        &bindings,
        meta.local_size,
        lds_bytes,
        &static_sampler_sites,
    )
    .map(|_| ())
    .map_err(|e| e.to_string())
}

/// Maximum deduplicated `fssm_fallback_diag` lines emitted per shader stage.
pub const MAX_FSSM_FALLBACK_DIAG_LINES: u32 = 64;

/// Process-wide counters tracking successful `NOBC+FSSM` emissions by policy mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FssmEmitCounters {
    /// Successful emissions under default `Strict` + `BvhMode::Refuse`.
    pub strict_ok: u64,
    /// Successful emissions that required `HelperLanePolicy::Approximate`.
    pub approx_fallback_ok: u64,
    /// Successful emissions that required `BvhMode::StubMiss`.
    pub bvh_stub_fallback_ok: u64,
    /// Successful emissions that required both `Approximate` and `BvhMode::StubMiss`.
    pub approx_and_bvh_stub_ok: u64,
}

static FSSM_STRICT_OK: AtomicU64 = AtomicU64::new(0);
static FSSM_APPROX_FALLBACK_OK: AtomicU64 = AtomicU64::new(0);
static FSSM_BVH_STUB_FALLBACK_OK: AtomicU64 = AtomicU64::new(0);
static FSSM_APPROX_AND_BVH_STUB_OK: AtomicU64 = AtomicU64::new(0);

static FALLBACK_DIAG_DEDUPER: StagedDiagDeduper<(&'static str, &'static str, String)> =
    StagedDiagDeduper::new(MAX_FSSM_FALLBACK_DIAG_LINES);

/// Return a snapshot of successful `NOBC+FSSM` emission counters by policy mode.
#[must_use]
pub fn fssm_emit_counters() -> FssmEmitCounters {
    FssmEmitCounters {
        strict_ok: FSSM_STRICT_OK.load(Ordering::Relaxed),
        approx_fallback_ok: FSSM_APPROX_FALLBACK_OK.load(Ordering::Relaxed),
        bvh_stub_fallback_ok: FSSM_BVH_STUB_FALLBACK_OK.load(Ordering::Relaxed),
        approx_and_bvh_stub_ok: FSSM_APPROX_AND_BVH_STUB_OK.load(Ordering::Relaxed),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum FssmEmitMode {
    Strict,
    Approx,
    BvhStub,
    ApproxAndBvhStub,
}

impl FssmEmitMode {
    fn from_options(opts: &EmitOptions) -> Self {
        match (opts.helper_lane_policy(), opts.bvh_mode()) {
            (HelperLanePolicy::Strict, BvhMode::Refuse) => Self::Strict,
            (HelperLanePolicy::Approximate, BvhMode::Refuse) => Self::Approx,
            (HelperLanePolicy::Strict, BvhMode::StubMiss) => Self::BvhStub,
            (HelperLanePolicy::Approximate, BvhMode::StubMiss) => Self::ApproxAndBvhStub,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Strict => "strict",
            Self::Approx => "approx",
            Self::BvhStub => "bvh_stub",
            Self::ApproxAndBvhStub => "approx+bvh_stub",
        }
    }
}

pub(super) fn record_fssm_emit_success(
    stage: ShaderStage,
    mode: FssmEmitMode,
    strict_err: Option<&str>,
) {
    match mode {
        FssmEmitMode::Strict => {
            FSSM_STRICT_OK.fetch_add(1, Ordering::Relaxed);
            return;
        }
        FssmEmitMode::Approx => {
            FSSM_APPROX_FALLBACK_OK.fetch_add(1, Ordering::Relaxed);
        }
        FssmEmitMode::BvhStub => {
            FSSM_BVH_STUB_FALLBACK_OK.fetch_add(1, Ordering::Relaxed);
        }
        FssmEmitMode::ApproxAndBvhStub => {
            FSSM_APPROX_AND_BVH_STUB_OK.fetch_add(1, Ordering::Relaxed);
        }
    }
    if !crate::trace::d3d12_trace_enabled() || FALLBACK_DIAG_DEDUPER.is_full(Some(stage)) {
        return;
    }
    let stage_str = stage_label(Some(stage));
    let mode_str = mode.as_str();
    let sanitized_err =
        sanitize_diag_error_with_cap(strict_err.unwrap_or("unknown"), MAX_FSSM_SPV_ERR_CHARS);
    let normalized_err = normalize_spv_err_for_dedup(&sanitized_err);
    if FALLBACK_DIAG_DEDUPER.try_acquire(Some(stage), (stage_str, mode_str, normalized_err)) {
        eprintln!(
            "[nyxia-d3d12] fssm_fallback_diag stage={stage_str} mode={mode_str} strict_err={sanitized_err}"
        );
    }
}

fn is_bvh_refusal(err: &gfx10_spv::ShaderError) -> bool {
    matches!(
        err,
        gfx10_spv::ShaderError::Unsupported {
            what: "image_bvh_intersect_ray" | "image_bvh64_intersect_ray",
            ..
        }
    )
}

pub(super) fn is_helper_lane_approx_refusal(err: &gfx10_spv::ShaderError) -> bool {
    matches!(
        err,
        gfx10_spv::ShaderError::Unsupported {
            what: "dpp helper lane"
                | "masked image sample"
                | "masked image sample helper lane"
                | "side effect in wqm"
                | "helper lane mask ballot"
                | "movrel in fragment"
                | "permlane helper lane"
                | "permlane unlaunched lane"
                | "unlaunched mask bits"
                | "old value is not defined"
                | "pc pointer read as data",
            ..
        }
    )
}

/// Pure name/field pre-selection predicate for shaders that are unconditionally
/// refused under [`HelperLanePolicy::Strict`] by `gfx10-spv` (mirroring the
/// emitter's pure opcode check in `emit_stage/mod.rs`).
///
/// Refusals that depend on emitter interference, region, or dataflow analyses
/// (`dpp helper lane`, `masked image sample*`, `side effect in wqm`,
/// `helper lane mask ballot`, `permlane*`, `unlaunched mask bits`,
/// `old value is not defined`, `pc pointer read as data`) stay on the
/// Strict-first fallback loop rather than being duplicated here.
pub(super) fn program_needs_helper_lane_approx(program: &ir::Program, stage: ShaderStage) -> bool {
    if stage != ShaderStage::Fragment {
        return false;
    }
    program.blocks.iter().any(|b| {
        b.insts.iter().any(|inst| {
            matches!(
                inst.name(),
                "v_movrels_b32"
                    | "v_movreld_b32"
                    | "v_movrelsd_b32"
                    | "v_movrelsd_2_b32"
                    | "v_swaprel_b32"
                    | "v_swap_b32"
            )
        })
    })
}

/// Pure name pre-selection predicate for compute shaders containing
/// `image_bvh*_intersect_ray`, which `gfx10-spv` unconditionally refuses under
/// [`BvhMode::Refuse`].
pub(super) fn program_needs_bvh_stub(program: &ir::Program) -> bool {
    program.blocks.iter().any(|b| {
        b.insts.iter().any(|inst| {
            matches!(
                inst.name(),
                "image_bvh_intersect_ray" | "image_bvh64_intersect_ray"
            )
        })
    })
}

pub(super) fn emit_compute_with_fallback(
    program: &ir::Program,
    io: &Io,
    root_block: &RootBlock,
    bindings: &[(u8, SgprBinding)],
    local_size: [u32; 3],
    lds_bytes: u32,
    static_sampler_sites: &[StaticSamplerSite],
) -> Result<(SpirvModule, FssmEmitMode, Option<String>), gfx10_spv::ShaderError> {
    let mut opts =
        EmitOptions::default().with_static_sampler_sites(static_sampler_sites.iter().copied());
    let mut first_strict_err: Option<String> = None;
    if program_needs_bvh_stub(program) {
        opts = opts.with_bvh_mode(BvhMode::StubMiss);
        first_strict_err = Some("bvh_stub_preselect".to_string());
    }
    if program_needs_helper_lane_approx(program, ShaderStage::Compute) {
        opts = opts.with_helper_lane_policy(HelperLanePolicy::Approximate);
        if first_strict_err.is_none() {
            first_strict_err = Some("movrel_preselect".to_string());
        }
    }
    loop {
        match emit_compute_root_with(
            program,
            io,
            root_block,
            bindings,
            local_size,
            lds_bytes,
            opts.clone(),
        ) {
            Ok(module) => {
                return Ok((module, FssmEmitMode::from_options(&opts), first_strict_err));
            }
            Err(err) => {
                if is_bvh_refusal(&err) && opts.bvh_mode() == BvhMode::Refuse {
                    if first_strict_err.is_none() {
                        first_strict_err = Some(err.to_string());
                    }
                    opts = opts.with_bvh_mode(BvhMode::StubMiss);
                } else if is_helper_lane_approx_refusal(&err)
                    && opts.helper_lane_policy() == HelperLanePolicy::Strict
                {
                    if first_strict_err.is_none() {
                        first_strict_err = Some(err.to_string());
                    }
                    opts = opts.with_helper_lane_policy(HelperLanePolicy::Approximate);
                } else {
                    return Err(err);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn maybe_emit_fssm_spv_err_diag(
    stage: ShaderStage,
    phase: &'static str,
    err: &gfx10_spv::ShaderError,
    unpacked: &UnpackedFssm,
    compute_meta: Option<FssmComputeMeta>,
    compiled_wave64: bool,
    program: Option<&ir::Program>,
    w64_emit_ctx: Option<&FssmComputeW64EmitCtx<'_>>,
) {
    if !crate::trace::d3d12_trace_enabled() || SPV_ERR_DIAG_DEDUPER.is_full(Some(stage)) {
        return;
    }
    let err_offset = spv_err_offset(err);
    let op_win = extract_spv_err_op_window(&unpacked.isa, err_offset);
    let err_op_sig = err_op_name_for_sig(op_win.as_ref().map(|w| w.err_op.as_str()));
    let err_str = err.to_string();
    let sanitized_err = sanitize_diag_error_with_cap(&err_str, MAX_FSSM_SPV_ERR_CHARS);
    let normalized_err = normalize_spv_err_for_dedup(&sanitized_err);
    let hdr = FssmDiagHeader::from_raw(
        &unpacked.raw,
        unpacked.section_count,
        unpacked.code_off,
        unpacked.code_end,
    );
    let t1_cnt = read_fssm_t1_count(hdr, &unpacked.raw);
    let meta_key = compute_meta.map(|m| (m.local_size, m.rsrc2));
    let hdr_fingerprint = (
        hdr.section_count,
        hdr.code_off,
        hdr.code_end,
        hdr.user_data_count,
        t1_cnt,
        meta_key,
    );
    let stage_str = stage_label(Some(stage));
    let exact_key = (stage_str, phase, sanitized_err, hdr_fingerprint);
    let sig_key = (stage_str, phase, normalized_err, err_op_sig);
    let Some((sample, max_samples)) =
        SPV_ERR_DIAG_DEDUPER.try_acquire(Some(stage), exact_key, sig_key)
    else {
        return;
    };
    let mut line = if stage == ShaderStage::Compute {
        if compiled_wave64 {
            let (w64_ir_status, w64_emit_status) = match phase {
                "emit_compute" => (Ok(()), Some(Err(err_str.as_str()))),
                _ => (Err(err_str.as_str()), None),
            };
            format_fssm_compute_spv_err_diag(
                phase,
                &err_str,
                hdr,
                &unpacked.raw,
                compute_meta.map(|m| m.local_size),
                compute_meta.map(|m| m.rsrc2),
                w64_ir_status,
                w64_emit_status,
            )
        } else {
            let w64_ir_res = ir::build(&unpacked.isa, true, 256);
            let w64_emit_owned = match (&w64_ir_res, compute_meta, w64_emit_ctx) {
                (Ok(w64_prog), Some(meta), Some(ctx)) if phase == "emit_compute" => {
                    Some(probe_compute_w64_emit(w64_prog, meta, unpacked, ctx))
                }
                _ => None,
            };
            let w64_ir_err = w64_ir_res.as_ref().err().map(ToString::to_string);
            let w64_ir_status = match w64_ir_err.as_deref() {
                None => Ok(()),
                Some(e) => Err(e),
            };
            let w64_emit_status = w64_emit_owned
                .as_ref()
                .map(|r| r.as_ref().map(|_| ()).map_err(String::as_str));
            format_fssm_compute_spv_err_diag(
                phase,
                &err_str,
                hdr,
                &unpacked.raw,
                compute_meta.map(|m| m.local_size),
                compute_meta.map(|m| m.rsrc2),
                w64_ir_status,
                w64_emit_status,
            )
        }
    } else {
        format_fssm_spv_err_diag(stage, phase, &err_str, hdr, &unpacked.raw)
    };
    if let Some(ref win) = op_win {
        let _ = write!(line, " err_op={} err_win=[{}]", win.err_op, win.err_win);
        if phase != "decode" {
            let err_inst = format_inst_operand_summary(&win.center_inst, compiled_wave64);
            let _ = write!(line, " err_inst={err_inst}");
        }
    }
    if let Some(prog) = program
        && is_cfg_structurizer_refusal(err)
    {
        let cfg = format_fssm_spv_err_cfg_summary(prog, err_offset);
        let _ = write!(line, " cfg={cfg}");
    }
    let _ = write!(line, " sig_sample={sample}/{max_samples}");
    eprintln!("{line}");
}

#[allow(clippy::too_many_arguments)]
pub(super) fn maybe_emit_fssm_vgpr_diag(
    stage: ShaderStage,
    reason: &'static str,
    read_vgprs: &BTreeSet<u8>,
    inputs: &[DxbcSignatureElement],
    unpacked: &UnpackedFssm,
    program: &ir::Program,
    mapped_vgprs: &HashMap<u8, Input>,
    proven_scratch: Option<&HashSet<u8>>,
    bary: Option<(&BTreeSet<u8>, &BTreeSet<u8>)>,
) {
    if !crate::trace::d3d12_trace_enabled() || VGPR_DIAG_DEDUPER.is_full(Some(stage)) {
        return;
    }
    let read_vec: Vec<u8> = read_vgprs.iter().copied().collect();
    let unmapped_vec: Vec<u8> = read_vgprs
        .iter()
        .copied()
        .filter(|r| {
            !mapped_vgprs.contains_key(r) && !proven_scratch.is_some_and(|ps| ps.contains(r))
        })
        .collect();
    let mapped_summary = format_mapped_vgprs_summary(mapped_vgprs);
    let (bary_i_vec, bary_j_vec) = match bary {
        Some((bi, bj)) => (bi.iter().copied().collect(), bj.iter().copied().collect()),
        None => (Vec::new(), Vec::new()),
    };
    let isg_summary = format_isg_summary(inputs);
    let key = (
        stage_label(Some(stage)),
        reason,
        read_vec,
        unmapped_vec.clone(),
        mapped_summary.clone(),
        isg_summary,
        bary_i_vec,
        bary_j_vec,
        unpacked.section_count,
        unpacked.code_off,
    );
    if !VGPR_DIAG_DEDUPER.try_acquire(Some(stage), key) {
        return;
    }
    let vgpr_insts = collect_unmapped_vgpr_insts(program, &unmapped_vec);
    let hdr = FssmDiagHeader::from_raw(
        &unpacked.raw,
        unpacked.section_count,
        unpacked.code_off,
        unpacked.code_end,
    );
    eprintln!(
        "{}",
        format_fssm_vgpr_diag_with_details(
            stage,
            reason,
            read_vgprs,
            inputs,
            hdr,
            &unpacked.raw,
            &unmapped_vec,
            &mapped_summary,
            &vgpr_insts,
            bary,
        )
    );
}
