//! Clean-room unpacker and `gfx10-spv` bridge for stripped `NOBC` DXIL chunks
//! carrying `XBCH` v3 zlib-compressed `FSSM` v0x101 native GFX10.3 shader binaries.
//!
//! Container layout:
//! - Standard DXBC container with `ISG1`/`OSG1` signatures, optional `PRIV`, and a `DXIL` chunk.
//! - Inside the `DXIL` chunk, the `DxilProgramHeader`-addressed bitcode payload starts with
//!   the 4-byte `b"NOBC"` sentinel (`0x4342_4F4E`).
//! - An `XBCH` v3 envelope (optionally preceded by an `XDAT`-style header/table) may reside in
//!   either of two bounded regions:
//!   - **Pre-bitcode extension region** (`&dxil_bytes[24..bitcode_start]` when
//!     `bitcode_start > 24`, i.e., `DxilProgramHeader.bitcode_offset > 16`), immediately before
//!     the `b"NOBC"` sentinel (allowing zero bytes after `b"NOBC"`).
//!   - **Post-`NOBC` tail** (`&dxil_bytes[bitcode_start + 4..]`), immediately after `b"NOBC"`.
//! - `XBCH` v3 envelope fields:
//!   - `+0x00`: `b"XBCH"` magic (4 bytes)
//!   - `+0x04`: version (`3`, `u32` LE)
//!   - `+0x08`: `compressed_size` (`u32` LE)
//!   - `+0x10`: `uncompressed_size` (`u32` LE)
//!   - `+0x18`: zlib stream of length `compressed_size`
//! - Decompressing the zlib stream yields an `FSSM` v0x101 image:
//!   - `+0x00`: `b"FSSM"` magic (4 bytes)
//!   - `+0x04`: version (`0x101`, `u32` LE)
//!   - `+0x08`: `body_len` (`u32` LE, `body_len + 16 <= raw.len()`)
//!   - `+0x10`: `section_count` (`u32` LE)
//!   - `+0xC0`: `code_off` (`u32` LE, `>= 0xF0`, 4-byte aligned)
//!   - `+0xC8`: `code_size` (`u32` LE, `> 0`, 4-byte aligned)
//!   - `+0xE8`: `code_end` (`u32` LE, `== code_off + code_size`, `<= raw.len()`)
//!   - Optional user-data SGPR table (when `code_off >= 0x100 && raw.len() >= 0x100`):
//!     - `+0xF0`: `user_data_off` (`u32` LE; `0xDEAD_BEEF` means absent)
//!     - `+0xFC`: `user_data_count` (`u32` LE; `0` means absent)
//!     - Each 20-byte entry: `[param_index, dword_count, root_dword_offset, sgpr_start, flags]`
//! - `&raw[code_off..code_end]` holds raw AMD RDNA2 / GFX10.3 machine code dwords,
//!   typically terminated by `s_endpgm` (`0xBF81_0000`) and optional trailing
//!   `s_code_end` (`0xBF9F_0000`) padding.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::hash::Hash;
use std::io::Read;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use flate2::read::ZlibDecoder;
use gantry_host_api::descriptor::DescriptorKind;
use gantry_host_api::pipeline::ShaderStage;
use gfx10_spv::gfx10::{self, Fields, Operand};
use gfx10_spv::io::{Barycentric, Input, Io};
use gfx10_spv::ir::{self, Reg, Value};
use gfx10_spv::spirv::{
    BvhMode, EmitOptions, HeapBinding, HeapKind, HelperLanePolicy, ParamWidths, RootBlock,
    RootField, RootShape, SgprBinding, SpirvModule, StaticSamplerSite, VertexOptions,
    emit_compute_root_with, emit_fragment_root_with_options, emit_vertex_root_with_options,
};

use crate::dxbc::{DxbcContainer, DxbcSignatureElement};
use crate::dxil::parse_dxil_program_header_raw;
use crate::root_sig::{NyrsRootSignature, RootParamMeta};
use crate::shader::{CompiledSpirv, InlineStaticSampler, ShaderBridgeError, ShaderCompileOptions};

/// 4-byte sentinel indicating stripped DXIL bitcode (`b"NOBC"`).
pub const NOBC_MAGIC: [u8; 4] = *b"NOBC";

/// `XBCH` envelope magic bytes.
pub const XBCH_MAGIC: [u8; 4] = *b"XBCH";

/// Supported `XBCH` envelope format version.
pub const XBCH_VERSION: u32 = 3;

/// Fixed byte length of the `XBCH` v3 header before the zlib stream.
pub const XBCH_HEADER_BYTES: usize = 0x18;

/// `FSSM` native shader container magic bytes.
pub const FSSM_MAGIC: [u8; 4] = *b"FSSM";

/// Supported `FSSM` container version.
pub const FSSM_VERSION: u32 = 0x101;

/// Minimum `FSSM` header size required to cover `code_end` at `+0xE8..+0xEC`.
pub const FSSM_MIN_HEADER_BYTES: usize = 0xF0;

/// Extended `FSSM` header size required to cover the optional user-data table
/// offset (`+0xF0`) and count (`+0xFC`).
const FSSM_USER_DATA_HEADER_BYTES: usize = 0x100;

/// Sentinel stored at `+0xF0` when no `FSSM` user-data table is present.
const FSSM_NO_USER_DATA_OFFSET: u32 = 0xDEAD_BEEF;

/// Byte stride of each entry in the `FSSM` v0x101 user-data table.
const FSSM_USER_DATA_ENTRY_BYTES: usize = 20;

/// Maximum accepted number of entries in an `FSSM` user-data table.
const MAX_FSSM_USER_DATA_ENTRIES: usize = 64;

/// Maximum accepted number of entries in an `FSSM` v0x101 Table 1 binding list
/// (`512 * 20 = 10,240` bytes).
const MAX_FSSM_TABLE1_ENTRIES: usize = 512;

/// Byte length of the 4 `s_code_end` dwords separating ISA from Table 1.
const FSSM_TABLE1_CODE_END_BYTES: usize = 16;

/// Maximum accepted `root_dword_offset + dword_count` per user-data entry.
const MAX_FSSM_ROOT_DWORDS: u32 = 64;

/// Strict upper bound on decompressed `FSSM` payload size (16 MiB).
pub const MAX_FSSM_UNCOMPRESSED_BYTES: usize = 16 * 1024 * 1024;

/// GFX10.3 `s_endpgm` instruction encoding.
pub const S_ENDPGM: u32 = 0xBF81_0000;

/// GFX10.3 `s_code_end` instruction padding encoding.
pub const S_CODE_END: u32 = 0xBF9F_0000;

/// GFX10.3 `s_nop 0` instruction encoding.
const S_NOP_0: u32 = 0xBF80_0000;

/// Fixed byte length of the `DxilProgramHeader` preceding extension/bitcode bytes.
const DXIL_PROGRAM_HEADER_BYTES: usize = 24;

/// First non-general-purpose scalar operand code (`vcc_lo`).
const FIRST_SPECIAL_SGPR: u8 = 106;

/// Hardware `m0` scalar register code used for `v_interp_*` primitive masks.
const M0_SGPR: u8 = 124;

/// Fixed byte length of the `FSSM` v0x101 code-block preamble preceding ISA.
const FSSM_CODE_PREAMBLE_BYTES: usize = 0x28;

/// Upper 16-bit tag identifying each 12-byte metadata record in the preamble.
const FSSM_PREAMBLE_RECORD_TAG: u32 = 0xD580;

/// Extended `FSSM` header size required to cover compute `COMPUTE_PGM_RSRC2`
/// (`+0x138`) and `COMPUTE_NUM_THREAD_X` (`+0x13C`).
const FSSM_COMPUTE_HEADER_BYTES: usize = 0x140;

/// Offset of AMD GFX10.3 `COMPUTE_PGM_RSRC2` (`u32` LE) in compute `FSSM` headers.
const FSSM_COMPUTE_PGM_RSRC2_OFFSET: usize = 0x138;

/// Offset of `COMPUTE_NUM_THREAD_X` (`u32` LE) in compute `FSSM` headers.
const FSSM_COMPUTE_NUM_THREAD_X_OFFSET: usize = 0x13C;

/// Maximum invocations per compute workgroup (`1024`).
const MAX_COMPUTE_WORKGROUP_THREADS: u32 = 1024;

/// Maximum accepted value for compute preamble word `dw2`.
const MAX_COMPUTE_PREAMBLE_DW2: u32 = 65_536;

/// Fallback LDS allocation (32 KiB) when a compute shader executes `ds_*`
/// instructions but `COMPUTE_PGM_RSRC2.LDS_SIZE` is zero.
const COMPUTE_LDS_FALLBACK_BYTES: u32 = 32_768;

/// Maximum per-workgroup LDS allocation supported by `gfx10-spv` (64 KiB).
const MAX_COMPUTE_LDS_BYTES: u32 = 65_536;

/// Maximum number of unique `fssm_sgpr_diag` lines emitted per stage per process.
pub const MAX_FSSM_SGPR_DIAG_LINES: u32 = 64;

/// Maximum number of unique `fssm_hdr_diag` lines emitted per stage per process.
pub const MAX_FSSM_HDR_DIAG_LINES: u32 = 48;

/// Maximum number of unique `fssm_vgpr_diag` lines emitted per stage per process.
pub const MAX_FSSM_VGPR_DIAG_LINES: u32 = 32;

/// Maximum number of unique `fssm_spv_err_diag` lines emitted per stage per process.
pub const MAX_FSSM_SPV_ERR_DIAG_LINES: u32 = 64;

/// Maximum number of `fssm_spv_err_diag` samples emitted per normalized
/// `(stage, phase, normalized_err)` signature within each stage's budget.
pub const MAX_FSSM_SPV_ERR_SAMPLES_PER_SIG: u32 = 4;

/// Maximum number of `FssmUserDataEntry` items formatted in `fssm_sgpr_diag`.
const MAX_FSSM_DIAG_UD_ENTRIES: usize = 16;

/// Maximum number of unique instruction mnemonics formatted in `fssm_sgpr_diag`.
const MAX_FSSM_DIAG_INSTS: usize = 6;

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
const MAX_FSSM_DIAG_ERR_CHARS: usize = 64;

/// Maximum length of a sanitized `gfx10-spv` error string in `fssm_spv_err_diag`.
const MAX_FSSM_SPV_ERR_CHARS: usize = 128;

/// Maximum number of decoded instruction mnemonics formatted in `code_head=[...]`.
const MAX_FSSM_CODE_HEAD_INSTS: usize = 16;

/// Maximum number of non-zero header dword entries formatted in `hdr_nz=[...]`.
const MAX_FSSM_HDR_NZ_ENTRIES: usize = 32;

/// Offset of the `FSSM` Table 1 entry count field (`u32` LE).
const FSSM_T1_COUNT_OFFSET: usize = 0xF8;

/// Maximum number of sample dwords read from Table 1 after skipping leading `s_code_end`.
const FSSM_T1_SAMPLE_MAX_DWORDS: usize = 40;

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

struct DiagDeduper<K> {
    cap: u32,
    emitted: AtomicU32,
    seen: OnceLock<Mutex<HashSet<K>>>,
}

impl<K: Eq + Hash> DiagDeduper<K> {
    const fn new(cap: u32) -> Self {
        Self {
            cap,
            emitted: AtomicU32::new(0),
            seen: OnceLock::new(),
        }
    }

    #[inline]
    fn is_full(&self) -> bool {
        self.emitted.load(Ordering::Relaxed) >= self.cap
    }

    fn try_acquire(&self, key: K) -> bool {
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
    fn emitted_count(&self) -> u32 {
        self.emitted.load(Ordering::Relaxed)
    }
}

const STAGE_DIAG_BUCKETS: usize = 4; // Vertex, Fragment, Compute, Unknown

#[inline]
const fn stage_diag_bucket(stage: Option<ShaderStage>) -> usize {
    match stage {
        Some(ShaderStage::Vertex) => 0,
        Some(ShaderStage::Fragment) => 1,
        Some(ShaderStage::Compute) => 2,
        _ => 3,
    }
}

struct StagedDiagDeduper<K> {
    per_stage: [DiagDeduper<K>; STAGE_DIAG_BUCKETS],
}

impl<K: Eq + Hash> StagedDiagDeduper<K> {
    const fn new(cap_per_stage: u32) -> Self {
        Self {
            per_stage: [
                DiagDeduper::new(cap_per_stage),
                DiagDeduper::new(cap_per_stage),
                DiagDeduper::new(cap_per_stage),
                DiagDeduper::new(cap_per_stage),
            ],
        }
    }

    #[inline]
    fn is_full(&self, stage: Option<ShaderStage>) -> bool {
        self.per_stage[stage_diag_bucket(stage)].is_full()
    }

    fn try_acquire(&self, stage: Option<ShaderStage>, key: K) -> bool {
        self.per_stage[stage_diag_bucket(stage)].try_acquire(key)
    }

    #[cfg(test)]
    fn emitted_count(&self, stage: Option<ShaderStage>) -> u32 {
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

type SpvErrSigKey = (&'static str, &'static str, String);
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

struct SpvErrDiagDeduper {
    per_stage: [SpvErrStageSlot; STAGE_DIAG_BUCKETS],
}

impl SpvErrDiagDeduper {
    const fn new(cap_per_stage: u32, max_per_sig: u32) -> Self {
        Self {
            per_stage: [
                SpvErrStageSlot::new(cap_per_stage, max_per_sig),
                SpvErrStageSlot::new(cap_per_stage, max_per_sig),
                SpvErrStageSlot::new(cap_per_stage, max_per_sig),
                SpvErrStageSlot::new(cap_per_stage, max_per_sig),
            ],
        }
    }

    #[inline]
    fn is_full(&self, stage: Option<ShaderStage>) -> bool {
        self.per_stage[stage_diag_bucket(stage)].is_full()
    }

    fn try_acquire(
        &self,
        stage: Option<ShaderStage>,
        exact_key: SpvErrExactKey,
        sig_key: SpvErrSigKey,
    ) -> Option<(u32, u32)> {
        self.per_stage[stage_diag_bucket(stage)].try_acquire(exact_key, sig_key)
    }

    #[cfg(test)]
    fn emitted_count(&self, stage: Option<ShaderStage>) -> u32 {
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
type VgprDiagKey = (&'static str, &'static str, Vec<u8>, String, u32, usize);

static SGPR_DIAG_DEDUPER: StagedDiagDeduper<SgprDiagKey> =
    StagedDiagDeduper::new(MAX_FSSM_SGPR_DIAG_LINES);
static HDR_DIAG_DEDUPER: StagedDiagDeduper<HdrDiagKey> =
    StagedDiagDeduper::new(MAX_FSSM_HDR_DIAG_LINES);
static VGPR_DIAG_DEDUPER: StagedDiagDeduper<VgprDiagKey> =
    StagedDiagDeduper::new(MAX_FSSM_VGPR_DIAG_LINES);
static SPV_ERR_DIAG_DEDUPER: SpvErrDiagDeduper = SpvErrDiagDeduper::new(
    MAX_FSSM_SPV_ERR_DIAG_LINES,
    MAX_FSSM_SPV_ERR_SAMPLES_PER_SIG,
);

struct FssmSgprDiagCtx<'a> {
    stage: ShaderStage,
    program: &'a ir::Program,
    unpacked: &'a UnpackedFssm,
    swappc_skip: Option<&'static str>,
    prim_skips: HashMap<u8, String>,
    m0_other: Option<&'static str>,
    suppress_diag: bool,
}

impl FssmSgprDiagCtx<'_> {
    fn prim_skip_for_uncovered(&self, uncovered: &[u8]) -> Option<String> {
        if self.stage != ShaderStage::Fragment || self.prim_skips.is_empty() {
            return None;
        }
        uncovered
            .iter()
            .find_map(|sgpr| self.prim_skips.get(sgpr).cloned())
    }
}

fn stage_label(stage: Option<ShaderStage>) -> &'static str {
    match stage {
        Some(ShaderStage::Vertex) => "vertex",
        Some(ShaderStage::Fragment) => "fragment",
        Some(ShaderStage::Compute) => "compute",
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

fn format_diag_operand(op: Operand) -> String {
    match op {
        Operand::Scalar { code, dwords } => format_scalar_operand(code, dwords),
        Operand::Vector { reg, dwords } if dwords <= 1 => format!("v{reg}"),
        Operand::Vector { reg, dwords } => {
            format!("v[{reg}:{}]", reg.saturating_add(dwords - 1))
        }
        _ => "?".to_string(),
    }
}

fn collect_uncovered_sgpr_insts(program: &ir::Program, uncovered: &[u8]) -> Vec<String> {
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

struct FssmExtDiag {
    hdr_100_130: String,
    t1_cnt: u32,
    t1_skip: usize,
    t1_sample: String,
    valid_code_range: bool,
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

fn is_recognized_preamble_hdr(pre_hdr: [u32; 4], stage: Option<ShaderStage>) -> bool {
    if matches!(pre_hdr, [0, 0, 0, 0] | [1, 1, 0, 0]) {
        return true;
    }
    stage == Some(ShaderStage::Compute)
        && (1..=MAX_COMPUTE_WORKGROUP_THREADS).contains(&pre_hdr[0])
        && (1..=MAX_COMPUTE_WORKGROUP_THREADS).contains(&pre_hdr[1])
        && pre_hdr[2] <= MAX_COMPUTE_PREAMBLE_DW2
        && pre_hdr[3] == 0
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

fn sanitize_diag_error(err: &str) -> String {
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

fn format_fssm_io_from_builders<E32: std::fmt::Display, E64: std::fmt::Display>(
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

fn extract_fssm_ext_diag(hdr: FssmDiagHeader, raw: &[u8]) -> FssmExtDiag {
    let hdr_100_130_limit = raw.len().min(hdr.code_off).min(FSSM_HDR_EXT_WINDOW_END);
    let hdr_100_130 =
        format_bounded_dword_window(raw, FSSM_HDR_EXT_WINDOW_START, hdr_100_130_limit);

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
        "[nyxia-d3d12] fssm_vgpr_diag stage={} reason={} read_vgprs=[{}] isg=[{}] hdr={{sec={},code_off=0x{:x},ud_off={},ud_cnt={}}} t1_cnt={} t1_skip={} t1_sample=[{}]",
        stage_label(Some(stage)),
        reason,
        format_vgpr_list(read_vgprs),
        format_isg_summary(inputs),
        hdr.section_count,
        hdr.code_off,
        ud_off,
        hdr.user_data_count,
        ext.t1_cnt,
        ext.t1_skip,
        ext.t1_sample,
    )
}

fn maybe_emit_fssm_sgpr_diag(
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

fn maybe_emit_fssm_hdr_diag(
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

fn maybe_emit_fssm_compute_hdr_diag(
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

struct FssmComputeW64EmitCtx<'a> {
    container: &'a DxbcContainer<'a>,
    decoded: &'a [gfx10::Instruction],
    covered_sgprs: &'a [bool; FIRST_SPECIAL_SGPR as usize],
    root_sig: Option<&'a NyrsRootSignature>,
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
enum FssmEmitMode {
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

fn record_fssm_emit_success(stage: ShaderStage, mode: FssmEmitMode, strict_err: Option<&str>) {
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

fn is_helper_lane_approx_refusal(err: &gfx10_spv::ShaderError) -> bool {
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

fn emit_compute_with_fallback(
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

fn maybe_emit_fssm_spv_err_diag(
    stage: ShaderStage,
    phase: &'static str,
    err: &gfx10_spv::ShaderError,
    unpacked: &UnpackedFssm,
    compute_meta: Option<FssmComputeMeta>,
    compiled_wave64: bool,
    w64_emit_ctx: Option<&FssmComputeW64EmitCtx<'_>>,
) {
    if !crate::trace::d3d12_trace_enabled() || SPV_ERR_DIAG_DEDUPER.is_full(Some(stage)) {
        return;
    }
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
    let sig_key = (stage_str, phase, normalized_err);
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
    let _ = write!(line, " sig_sample={sample}/{max_samples}");
    eprintln!("{line}");
}

fn maybe_emit_fssm_vgpr_diag(
    stage: ShaderStage,
    reason: &'static str,
    read_vgprs: &BTreeSet<u8>,
    inputs: &[DxbcSignatureElement],
    unpacked: &UnpackedFssm,
) {
    if !crate::trace::d3d12_trace_enabled() || VGPR_DIAG_DEDUPER.is_full(Some(stage)) {
        return;
    }
    let read_vec: Vec<u8> = read_vgprs.iter().copied().collect();
    let isg_summary = format_isg_summary(inputs);
    let key = (
        stage_label(Some(stage)),
        reason,
        read_vec,
        isg_summary,
        unpacked.section_count,
        unpacked.code_off,
    );
    if !VGPR_DIAG_DEDUPER.try_acquire(Some(stage), key) {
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
        format_fssm_vgpr_diag(stage, reason, read_vgprs, inputs, hdr, &unpacked.raw)
    );
}

/// One entry from the optional `FSSM` v0x101 user-data SGPR table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FssmUserDataEntry {
    /// Root parameter index associated with this SGPR range.
    pub param_index: u32,
    /// Number of consecutive 32-bit dwords / SGPRs mapped by this entry.
    pub dword_count: u32,
    /// Starting dword offset within the root parameter payload.
    pub root_dword_offset: u32,
    /// First hardware user-data SGPR index (`s<sgpr_start>`).
    pub sgpr_start: u32,
    /// Entry flags word from the `FSSM` table.
    pub flags: u32,
}

/// One decoded binding record from `FSSM` v0x101 Table 1 (`code_end + 16`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FssmTable1Entry {
    /// Root constants (`dw0 == 0`).
    Constants {
        /// Starting dword offset within the root constants parameter (`dw1`).
        root_dword_offset: u32,
        /// Number of consecutive 32-bit dwords / SGPRs (`dw2`).
        dword_count: u32,
        /// Root parameter index (`(dw4 >> 8) & 0xFF`).
        param_index: u8,
        /// First hardware user-data SGPR index (`dw4 & 0xFF`).
        sgpr_start: u8,
    },
    /// Root descriptor (`dw0 == 1`, CBV/SRV/UAV).
    Descriptor {
        /// Starting dword offset within the root descriptor (`dw1`, must be `0`).
        root_dword_offset: u32,
        /// Number of consecutive 32-bit dwords / SGPRs (`2` or `4`; `dw2`).
        dword_count: u32,
        /// Root parameter index (`(dw4 >> 8) & 0xFF`).
        param_index: u8,
        /// First hardware user-data SGPR index (`dw4 & 0xFF`).
        sgpr_start: u8,
    },
    /// Descriptor table base pointer (`dw0 == 3`).
    Table {
        /// Byte offset within the descriptor table (`dw1`).
        table_byte_offset: u32,
        /// Number of SGPRs (`1` for 32-bit pointer, `2` for 64-bit pointer; `dw2`).
        dword_count: u32,
        /// Root parameter index (`(dw4 >> 8) & 0xFF`).
        param_index: u8,
        /// First hardware user-data SGPR index (`dw4 & 0xFF`).
        sgpr_start: u8,
    },
    /// Static sampler (`dw0 == 4`); consumes no user-data SGPR.
    StaticSampler {
        /// Static sampler index (`dw4 >> 8`).
        sampler_index: u32,
    },
    /// Resource descriptor heap pointer (`dw0 == 5`).
    ResourceHeap {
        /// Number of SGPRs (`1` for 32-bit pointer, `2` for 64-bit pointer; `dw2`).
        dword_count: u32,
        /// Hint root parameter index (`(dw4 >> 8) & 0xFF`); falls back to the unique
        /// `RootParamMeta::ResourceHeap` parameter when it does not match directly.
        hint_param: u8,
        /// First hardware user-data SGPR index (`dw4 & 0xFF`).
        sgpr_start: u8,
    },
    /// Sampler descriptor heap pointer (`dw0 == 6`).
    SamplerHeap {
        /// Number of SGPRs (`1` for 32-bit pointer, `2` for 64-bit pointer; `dw2`).
        dword_count: u32,
        /// Hint root parameter index (`(dw4 >> 8) & 0xFF`); falls back to the unique
        /// `RootParamMeta::SamplerHeap` parameter when it does not match directly.
        hint_param: u8,
        /// First hardware user-data SGPR index (`dw4 & 0xFF`).
        sgpr_start: u8,
    },
}

impl FssmTable1Entry {
    fn sgpr_span(self) -> Option<(u8, u32)> {
        match self {
            Self::Constants {
                sgpr_start,
                dword_count,
                ..
            }
            | Self::Descriptor {
                sgpr_start,
                dword_count,
                ..
            }
            | Self::Table {
                sgpr_start,
                dword_count,
                ..
            }
            | Self::ResourceHeap {
                sgpr_start,
                dword_count,
                ..
            }
            | Self::SamplerHeap {
                sgpr_start,
                dword_count,
                ..
            } => Some((sgpr_start, dword_count)),
            Self::StaticSampler { .. } => None,
        }
    }
}

/// Source of decoded user-data SGPR bindings extracted from an `FSSM` v0x101 image.
enum FssmUserDataSource {
    /// Body-relative Table 1 at `code_end + 16` (`t1_cnt` at `+0xF8`).
    Table1(Vec<FssmTable1Entry>),
    /// Legacy synthetic table addressed directly by `+0xF0` / `+0xFC`.
    Legacy(Vec<FssmUserDataEntry>),
}

/// Decoded `FSSM` metadata and trimmed GFX10.3 ISA extracted from a stripped
/// `NOBC` -> `XBCH` v3 -> `zlib` -> `FSSM` v0x101 `DXIL` chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnpackedFssm {
    /// Shader stage declared in the `DxilProgramHeader`, if supported.
    pub stage: Option<ShaderStage>,
    /// `XBCH` container version (`3`).
    pub xbch_version: u32,
    /// `FSSM` container version (`0x101`).
    pub fssm_version: u32,
    /// `FSSM` body length from header `+0x08`.
    pub body_len: u32,
    /// `FSSM` section count from header `+0x10`.
    pub section_count: u32,
    /// Start offset of the ISA section within `raw` (`+0xC0`).
    pub code_off: usize,
    /// Declared byte length of the ISA section (`+0xC8`).
    pub code_size: usize,
    /// End offset of the ISA section within `raw` (`+0xE8`).
    pub code_end: usize,
    /// Optional legacy user-data SGPR binding entries parsed from `+0xF0` / `+0xFC`.
    pub user_data: Vec<FssmUserDataEntry>,
    /// Optional decoded Table 1 binding entries parsed from `code_end + 16` (`+0xF8`).
    pub table1: Vec<FssmTable1Entry>,
    /// Raw decompressed `FSSM` bytes.
    pub raw: Vec<u8>,
    /// Extracted GFX10.3 machine code with trailing `s_code_end` padding stripped.
    pub isa: Vec<u8>,
}

/// Returns `true` if `dxil_bytes` has a valid `DxilProgramHeader` whose bitcode
/// slice begins with the `b"NOBC"` sentinel.
#[must_use]
pub fn is_nobc_dxil(dxil_bytes: &[u8]) -> bool {
    parse_dxil_program_header_raw(dxil_bytes)
        .is_ok_and(|(_, bitcode)| bitcode.starts_with(&NOBC_MAGIC))
}

fn contains_xbch_magic(region: &[u8]) -> bool {
    region.windows(XBCH_MAGIC.len()).any(|w| w == XBCH_MAGIC)
}

/// Validate a stripped `NOBC` `DXIL` chunk and return `(stage, [pre_bitcode, post_nobc])`.
fn xbch_candidate_regions(
    dxil_bytes: &[u8],
) -> Result<(Option<ShaderStage>, [&[u8]; 2]), ShaderBridgeError> {
    let (raw_hdr, bitcode) = parse_dxil_program_header_raw(dxil_bytes)?;
    if !bitcode.starts_with(&NOBC_MAGIC) {
        return Err(ShaderBridgeError::Malformed(
            "DXIL bitcode missing NOBC sentinel",
        ));
    }
    let bitcode_start = 8usize
        .checked_add(raw_hdr.bitcode_offset as usize)
        .ok_or(ShaderBridgeError::Malformed("NOBC bitcode offset overflow"))?;
    if bitcode_start < DXIL_PROGRAM_HEADER_BYTES {
        return Err(ShaderBridgeError::Malformed(
            "NOBC bitcode overlaps DXIL program header",
        ));
    }
    let tail_start = bitcode_start
        .checked_add(NOBC_MAGIC.len())
        .ok_or(ShaderBridgeError::Malformed("NOBC tail offset overflow"))?;
    if tail_start > dxil_bytes.len() {
        return Err(ShaderBridgeError::Malformed("truncated NOBC DXIL tail"));
    }
    let pre_bitcode = if bitcode_start > DXIL_PROGRAM_HEADER_BYTES {
        &dxil_bytes[DXIL_PROGRAM_HEADER_BYTES..bitcode_start]
    } else {
        &[]
    };
    let post_nobc = &dxil_bytes[tail_start..];
    Ok((raw_hdr.stage, [pre_bitcode, post_nobc]))
}

/// Returns `true` if `dxil_bytes` is a stripped `NOBC` chunk containing an
/// `b"XBCH"` magic marker in either its pre-bitcode extension region
/// (`24..bitcode_start`) or its post-`NOBC` tail (`bitcode_start + 4..`).
#[must_use]
pub fn has_xbch_tail(dxil_bytes: &[u8]) -> bool {
    xbch_candidate_regions(dxil_bytes)
        .is_ok_and(|(_, regions)| regions.into_iter().any(contains_xbch_magic))
}

/// Unpack a stripped `NOBC` `DXIL` chunk using the default 16 MiB decompression cap.
pub fn unpack_nobc_fssm(dxil_bytes: &[u8]) -> Result<UnpackedFssm, ShaderBridgeError> {
    unpack_nobc_fssm_with_limit(dxil_bytes, MAX_FSSM_UNCOMPRESSED_BYTES)
}

/// Unpack a stripped `NOBC` `DXIL` chunk enforcing `max_uncompressed` bytes before
/// and during zlib decompression.
pub fn unpack_nobc_fssm_with_limit(
    dxil_bytes: &[u8],
    max_uncompressed: usize,
) -> Result<UnpackedFssm, ShaderBridgeError> {
    unpack_nobc_fssm_with_diag_ctx(dxil_bytes, max_uncompressed, None)
}

fn unpack_nobc_fssm_with_diag_ctx(
    dxil_bytes: &[u8],
    max_uncompressed: usize,
    root_sig: Option<&NyrsRootSignature>,
) -> Result<UnpackedFssm, ShaderBridgeError> {
    let (stage, regions) = xbch_candidate_regions(dxil_bytes)?;
    // Prefer the pre-bitcode extension region when present, then fall back to the
    // post-NOBC tail, keeping decompression strictly bounded to the matched region.
    let region = regions.into_iter().find(|r| contains_xbch_magic(r)).ok_or(
        ShaderBridgeError::Malformed("NOBC DXIL chunk missing XBCH header"),
    )?;
    let (xbch_version, raw) = unpack_xbch_zlib(region, max_uncompressed)?;
    let parsed = parse_fssm_image(&raw, stage, root_sig)?;

    Ok(UnpackedFssm {
        stage,
        xbch_version,
        fssm_version: parsed.version,
        body_len: parsed.body_len,
        section_count: parsed.section_count,
        code_off: parsed.code_off,
        code_size: parsed.code_size,
        code_end: parsed.code_end,
        user_data: parsed.user_data,
        table1: parsed.table1,
        isa: parsed.isa,
        raw,
    })
}

/// Locate, validate, and zlib-decompress an `XBCH` v3 envelope inside `tail`.
pub fn unpack_xbch_zlib(
    tail: &[u8],
    max_uncompressed: usize,
) -> Result<(u32, Vec<u8>), ShaderBridgeError> {
    let xbch_off = tail
        .windows(XBCH_MAGIC.len())
        .position(|w| w == XBCH_MAGIC)
        .ok_or(ShaderBridgeError::Malformed(
            "NOBC DXIL chunk missing XBCH header",
        ))?;
    let hdr_end = xbch_off
        .checked_add(XBCH_HEADER_BYTES)
        .ok_or(ShaderBridgeError::Malformed("XBCH header offset overflow"))?;
    if hdr_end > tail.len() {
        return Err(ShaderBridgeError::Malformed("truncated XBCH header"));
    }

    let hdr = &tail[xbch_off..hdr_end];
    let version = read_u32_le(hdr, 0x04);
    if version != XBCH_VERSION {
        return Err(ShaderBridgeError::Unsupported("unsupported XBCH version"));
    }
    let compressed_size = read_u32_le(hdr, 0x08) as usize;
    let uncompressed_size = read_u32_le(hdr, 0x10) as usize;
    if compressed_size == 0 {
        return Err(ShaderBridgeError::Malformed("XBCH compressed size is zero"));
    }
    if uncompressed_size == 0 {
        return Err(ShaderBridgeError::Malformed(
            "XBCH uncompressed size is zero",
        ));
    }
    if uncompressed_size > max_uncompressed {
        return Err(ShaderBridgeError::Malformed(
            "XBCH uncompressed size exceeds cap",
        ));
    }

    let stream_end = hdr_end
        .checked_add(compressed_size)
        .ok_or(ShaderBridgeError::Malformed("XBCH stream size overflow"))?;
    if stream_end > tail.len() {
        return Err(ShaderBridgeError::Malformed(
            "truncated XBCH compressed stream",
        ));
    }
    let compressed = &tail[hdr_end..stream_end];

    let read_cap = (max_uncompressed as u64).saturating_add(1);
    let mut decoder = ZlibDecoder::new(compressed).take(read_cap);
    let mut out = Vec::new();
    decoder
        .read_to_end(&mut out)
        .map_err(|_| ShaderBridgeError::Malformed("corrupt XBCH zlib stream"))?;
    if out.len() > max_uncompressed {
        return Err(ShaderBridgeError::Malformed(
            "XBCH decompressed payload exceeds cap",
        ));
    }
    if out.len() != uncompressed_size {
        return Err(ShaderBridgeError::Malformed(
            "XBCH decompressed size mismatch",
        ));
    }
    Ok((version, out))
}

struct ParsedFssmHeader {
    version: u32,
    body_len: u32,
    section_count: u32,
    code_off: usize,
    code_size: usize,
    code_end: usize,
    user_data: Vec<FssmUserDataEntry>,
    table1: Vec<FssmTable1Entry>,
    isa: Vec<u8>,
}

fn parse_fssm_image(
    raw: &[u8],
    stage: Option<ShaderStage>,
    root_sig: Option<&NyrsRootSignature>,
) -> Result<ParsedFssmHeader, ShaderBridgeError> {
    if raw.len() < FSSM_MIN_HEADER_BYTES {
        return Err(ShaderBridgeError::Malformed("truncated FSSM header"));
    }
    if raw[..4] != FSSM_MAGIC {
        return Err(ShaderBridgeError::Malformed("invalid FSSM magic"));
    }
    let version = read_u32_le(raw, 0x04);
    if version != FSSM_VERSION {
        return Err(ShaderBridgeError::Unsupported("unsupported FSSM version"));
    }
    let body_len = read_u32_le(raw, 0x08);
    let body_end = (body_len as usize)
        .checked_add(16)
        .ok_or(ShaderBridgeError::Malformed("FSSM body length overflow"))?;
    if body_end > raw.len() {
        return Err(ShaderBridgeError::Malformed("truncated FSSM body"));
    }
    let section_count = read_u32_le(raw, 0x10);
    let code_off = read_u32_le(raw, 0xC0) as usize;
    let code_size = read_u32_le(raw, 0xC8) as usize;
    let code_end = read_u32_le(raw, 0xE8) as usize;

    if code_off < FSSM_MIN_HEADER_BYTES {
        return Err(ShaderBridgeError::Malformed(
            "FSSM code_off overlaps header",
        ));
    }
    if code_size == 0 {
        return Err(ShaderBridgeError::Malformed("FSSM code_size is zero"));
    }
    if code_off % 4 != 0 || code_size % 4 != 0 {
        return Err(ShaderBridgeError::Malformed(
            "FSSM ISA slice is not 4-byte aligned",
        ));
    }
    let computed_end = code_off
        .checked_add(code_size)
        .ok_or(ShaderBridgeError::Malformed("FSSM code range overflow"))?;
    if computed_end != code_end {
        maybe_emit_fssm_hdr_diag(
            stage,
            "FSSM code_off + code_size != code_end",
            raw,
            section_count,
            code_off,
            code_end,
            root_sig,
        );
        return Err(ShaderBridgeError::Malformed(
            "FSSM code_off + code_size != code_end",
        ));
    }
    if code_end > raw.len() {
        return Err(ShaderBridgeError::Malformed("FSSM ISA out of bounds"));
    }

    let trimmed = trim_trailing_code_end(&raw[code_off..code_end]);
    if trimmed.is_empty() {
        return Err(ShaderBridgeError::Malformed(
            "FSSM ISA contains only s_code_end padding",
        ));
    }
    let (isa, _) = strip_fssm_code_preamble(trimmed, stage);
    let (user_data, table1) =
        match parse_fssm_user_data(raw, code_off, code_end, stage, section_count, root_sig)? {
            FssmUserDataSource::Table1(t1) => (Vec::new(), t1),
            FssmUserDataSource::Legacy(ud) => (ud, Vec::new()),
        };

    Ok(ParsedFssmHeader {
        version,
        body_len,
        section_count,
        code_off,
        code_size,
        code_end,
        user_data,
        table1,
        isa: isa.to_vec(),
    })
}

fn parse_fssm_user_data(
    raw: &[u8],
    code_off: usize,
    code_end: usize,
    stage: Option<ShaderStage>,
    section_count: u32,
    root_sig: Option<&NyrsRootSignature>,
) -> Result<FssmUserDataSource, ShaderBridgeError> {
    let res = parse_fssm_user_data_inner(raw, code_off, code_end);
    if let Err(ref err) = res {
        let reason = match err {
            ShaderBridgeError::Malformed(msg) | ShaderBridgeError::Unsupported(msg) => *msg,
            _ => "FSSM user-data parse error",
        };
        maybe_emit_fssm_hdr_diag(
            stage,
            reason,
            raw,
            section_count,
            code_off,
            code_end,
            root_sig,
        );
    }
    res
}

fn unpack_table1_sgpr_param(dw4: u32) -> Result<(u8, u8), ShaderBridgeError> {
    if (dw4 >> 16) != 0 {
        return Err(ShaderBridgeError::Malformed(
            "FSSM Table 1 entry has invalid packed sgpr/param word",
        ));
    }
    Ok(((dw4 & 0xFF) as u8, ((dw4 >> 8) & 0xFF) as u8))
}

fn validate_table1_sgpr_span(sgpr_start: u8, dword_count: u32) -> Result<usize, ShaderBridgeError> {
    u32::from(sgpr_start)
        .checked_add(dword_count)
        .filter(|&end| end <= u32::from(FIRST_SPECIAL_SGPR))
        .map(|end| end as usize)
        .ok_or(ShaderBridgeError::Malformed(
            "FSSM Table 1 SGPR range out of bounds",
        ))
}

fn parse_fssm_table1(
    raw: &[u8],
    t1_base: usize,
    t1_cnt: usize,
) -> Result<Vec<FssmTable1Entry>, ShaderBridgeError> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum SgprOwner {
        Constants {
            param_index: u8,
            sgpr_start: u8,
            dword_count: u32,
        },
        Descriptor {
            param_index: u8,
            sgpr_start: u8,
            dword_count: u32,
        },
        Table {
            param_index: u8,
            sgpr_start: u8,
            dword_count: u32,
        },
        ResourceHeap {
            hint_param: u8,
            sgpr_start: u8,
            dword_count: u32,
        },
        SamplerHeap {
            hint_param: u8,
            sgpr_start: u8,
            dword_count: u32,
        },
    }

    let mut entries = Vec::with_capacity(t1_cnt);
    let mut owners: [Option<SgprOwner>; FIRST_SPECIAL_SGPR as usize] =
        [None; FIRST_SPECIAL_SGPR as usize];

    for i in 0..t1_cnt {
        let off = t1_base + i * FSSM_USER_DATA_ENTRY_BYTES;
        let dw0 = read_u32_le(raw, off);
        let dw1 = read_u32_le(raw, off + 4);
        let dw2 = read_u32_le(raw, off + 8);
        let dw4 = read_u32_le(raw, off + 16);

        let (entry, owner, sgpr_start, sgpr_end, allow_dedup) = match dw0 {
            0 => {
                if dw2 == 0 {
                    return Err(ShaderBridgeError::Malformed(
                        "FSSM Table 1 constants entry has zero dword_count",
                    ));
                }
                dw1.checked_add(dw2)
                    .filter(|&end| end <= MAX_FSSM_ROOT_DWORDS)
                    .ok_or(ShaderBridgeError::Malformed(
                        "FSSM Table 1 root dword range out of bounds",
                    ))?;
                let (sgpr_start, param_index) = unpack_table1_sgpr_param(dw4)?;
                let sgpr_end = validate_table1_sgpr_span(sgpr_start, dw2)?;
                (
                    FssmTable1Entry::Constants {
                        root_dword_offset: dw1,
                        dword_count: dw2,
                        param_index,
                        sgpr_start,
                    },
                    SgprOwner::Constants {
                        param_index,
                        sgpr_start,
                        dword_count: dw2,
                    },
                    sgpr_start as usize,
                    sgpr_end,
                    false,
                )
            }
            1 => {
                if dw1 != 0 {
                    return Err(ShaderBridgeError::Malformed(
                        "FSSM Table 1 descriptor entry has non-zero dword offset",
                    ));
                }
                if !matches!(dw2, 2 | 4) {
                    return Err(ShaderBridgeError::Malformed(
                        "FSSM Table 1 descriptor entry has invalid dword_count",
                    ));
                }
                let (sgpr_start, param_index) = unpack_table1_sgpr_param(dw4)?;
                let sgpr_end = validate_table1_sgpr_span(sgpr_start, dw2)?;
                (
                    FssmTable1Entry::Descriptor {
                        root_dword_offset: dw1,
                        dword_count: dw2,
                        param_index,
                        sgpr_start,
                    },
                    SgprOwner::Descriptor {
                        param_index,
                        sgpr_start,
                        dword_count: dw2,
                    },
                    sgpr_start as usize,
                    sgpr_end,
                    false,
                )
            }
            3 => {
                if !matches!(dw2, 1 | 2) {
                    return Err(ShaderBridgeError::Malformed(
                        "FSSM Table 1 descriptor table entry has invalid dword_count",
                    ));
                }
                let (sgpr_start, param_index) = unpack_table1_sgpr_param(dw4)?;
                let sgpr_end = validate_table1_sgpr_span(sgpr_start, dw2)?;
                (
                    FssmTable1Entry::Table {
                        table_byte_offset: dw1,
                        dword_count: dw2,
                        param_index,
                        sgpr_start,
                    },
                    SgprOwner::Table {
                        param_index,
                        sgpr_start,
                        dword_count: dw2,
                    },
                    sgpr_start as usize,
                    sgpr_end,
                    true,
                )
            }
            4 => {
                entries.push(FssmTable1Entry::StaticSampler {
                    sampler_index: dw4 >> 8,
                });
                continue;
            }
            5 => {
                if !matches!(dw2, 1 | 2) {
                    return Err(ShaderBridgeError::Malformed(
                        "FSSM Table 1 resource heap entry has invalid dword_count",
                    ));
                }
                let (sgpr_start, hint_param) = unpack_table1_sgpr_param(dw4)?;
                let sgpr_end = validate_table1_sgpr_span(sgpr_start, dw2)?;
                (
                    FssmTable1Entry::ResourceHeap {
                        dword_count: dw2,
                        hint_param,
                        sgpr_start,
                    },
                    SgprOwner::ResourceHeap {
                        hint_param,
                        sgpr_start,
                        dword_count: dw2,
                    },
                    sgpr_start as usize,
                    sgpr_end,
                    false,
                )
            }
            6 => {
                if !matches!(dw2, 1 | 2) {
                    return Err(ShaderBridgeError::Malformed(
                        "FSSM Table 1 sampler heap entry has invalid dword_count",
                    ));
                }
                let (sgpr_start, hint_param) = unpack_table1_sgpr_param(dw4)?;
                let sgpr_end = validate_table1_sgpr_span(sgpr_start, dw2)?;
                (
                    FssmTable1Entry::SamplerHeap {
                        dword_count: dw2,
                        hint_param,
                        sgpr_start,
                    },
                    SgprOwner::SamplerHeap {
                        hint_param,
                        sgpr_start,
                        dword_count: dw2,
                    },
                    sgpr_start as usize,
                    sgpr_end,
                    false,
                )
            }
            _ => {
                return Err(ShaderBridgeError::Unsupported(
                    "unsupported FSSM Table 1 binding kind",
                ));
            }
        };

        let existing_any = owners[sgpr_start..sgpr_end].iter().any(Option::is_some);
        if existing_any {
            if allow_dedup
                && owners[sgpr_start..sgpr_end]
                    .iter()
                    .all(|&o| o == Some(owner))
            {
                // Multiple `dw0 == 3` records sharing the exact same
                // `(Table, param_index, sgpr_start, dword_count)` represent
                // distinct offsets within the same descriptor table root slot.
                continue;
            }
            return Err(ShaderBridgeError::Malformed(
                "FSSM Table 1 entries have overlapping SGPRs",
            ));
        }
        for slot in &mut owners[sgpr_start..sgpr_end] {
            *slot = Some(owner);
        }
        entries.push(entry);
    }

    Ok(entries)
}

fn has_fssm_table1_layout(
    raw: &[u8],
    code_end: usize,
    user_data_off: u32,
    t1_cnt: u32,
) -> Result<Option<(usize, usize)>, ShaderBridgeError> {
    if t1_cnt == 0 {
        return Ok(None);
    }
    let Some(t1_base) = code_end.checked_add(FSSM_TABLE1_CODE_END_BYTES) else {
        return Ok(None);
    };
    if t1_base > raw.len() {
        return Ok(None);
    }
    let has_code_end_pad = (0..4).all(|i| read_u32_le(raw, code_end + i * 4) == S_CODE_END);
    if !has_code_end_pad {
        return Ok(None);
    }
    let cnt = t1_cnt as usize;
    if cnt > MAX_FSSM_TABLE1_ENTRIES {
        return Err(ShaderBridgeError::Malformed(
            "FSSM Table 1 entry count exceeds cap",
        ));
    }
    let t1_bytes = cnt
        .checked_mul(FSSM_USER_DATA_ENTRY_BYTES)
        .ok_or(ShaderBridgeError::Malformed("FSSM Table 1 size overflow"))?;
    let body_t2_off = code_end
        .checked_add(t1_bytes)
        .ok_or(ShaderBridgeError::Malformed("FSSM Table 1 offset overflow"))?;
    if user_data_off != FSSM_NO_USER_DATA_OFFSET && (user_data_off as usize) != body_t2_off {
        return Ok(None);
    }
    let t1_end = t1_base
        .checked_add(t1_bytes)
        .ok_or(ShaderBridgeError::Malformed("FSSM Table 1 end overflow"))?;
    if t1_end > raw.len() {
        return Err(ShaderBridgeError::Malformed("FSSM Table 1 out of bounds"));
    }
    Ok(Some((t1_base, cnt)))
}

fn parse_fssm_user_data_inner(
    raw: &[u8],
    code_off: usize,
    code_end: usize,
) -> Result<FssmUserDataSource, ShaderBridgeError> {
    // Minimal synthetic headers stop at 0xF0 with ISA immediately following,
    // so only inspect +0xF0/+0xF8/+0xFC when the code section starts at or after 0x100.
    if code_off < FSSM_USER_DATA_HEADER_BYTES || raw.len() < FSSM_USER_DATA_HEADER_BYTES {
        return Ok(FssmUserDataSource::Legacy(Vec::new()));
    }

    let user_data_off = read_u32_le(raw, 0xF0);
    let t1_cnt = read_u32_le(raw, FSSM_T1_COUNT_OFFSET);
    if let Some((t1_base, cnt)) = has_fssm_table1_layout(raw, code_end, user_data_off, t1_cnt)? {
        return parse_fssm_table1(raw, t1_base, cnt).map(FssmUserDataSource::Table1);
    }

    let user_data_count = read_u32_le(raw, 0xFC);

    if user_data_off == FSSM_NO_USER_DATA_OFFSET {
        if user_data_count != 0 {
            return Err(ShaderBridgeError::Malformed(
                "FSSM user-data table count non-zero with absent offset sentinel",
            ));
        }
        return Ok(FssmUserDataSource::Legacy(Vec::new()));
    }
    if user_data_count == 0 {
        return Ok(FssmUserDataSource::Legacy(Vec::new()));
    }

    let count = user_data_count as usize;
    if count > MAX_FSSM_USER_DATA_ENTRIES {
        return Err(ShaderBridgeError::Malformed(
            "FSSM user-data table entry count exceeds cap",
        ));
    }
    let table_off = user_data_off as usize;
    if table_off < FSSM_USER_DATA_HEADER_BYTES {
        return Err(ShaderBridgeError::Malformed(
            "FSSM user-data table overlaps header",
        ));
    }
    let table_bytes =
        count
            .checked_mul(FSSM_USER_DATA_ENTRY_BYTES)
            .ok_or(ShaderBridgeError::Malformed(
                "FSSM user-data table size overflow",
            ))?;
    let table_end = table_off
        .checked_add(table_bytes)
        .ok_or(ShaderBridgeError::Malformed(
            "FSSM user-data table end overflow",
        ))?;
    if table_end > raw.len() {
        return Err(ShaderBridgeError::Malformed(
            "FSSM user-data table out of bounds",
        ));
    }
    if table_off < code_end && table_end > code_off {
        return Err(ShaderBridgeError::Malformed(
            "FSSM user-data table overlaps ISA section",
        ));
    }

    let mut entries = Vec::with_capacity(count);
    let mut sgpr_used = [false; FIRST_SPECIAL_SGPR as usize];
    for i in 0..count {
        let off = table_off + i * FSSM_USER_DATA_ENTRY_BYTES;
        let entry = FssmUserDataEntry {
            param_index: read_u32_le(raw, off),
            dword_count: read_u32_le(raw, off + 4),
            root_dword_offset: read_u32_le(raw, off + 8),
            sgpr_start: read_u32_le(raw, off + 12),
            flags: read_u32_le(raw, off + 16),
        };
        if entry.dword_count == 0 {
            return Err(ShaderBridgeError::Malformed(
                "FSSM user-data entry has zero dword_count",
            ));
        }
        let sgpr_end = entry
            .sgpr_start
            .checked_add(entry.dword_count)
            .filter(|&end| end <= u32::from(FIRST_SPECIAL_SGPR))
            .ok_or(ShaderBridgeError::Malformed(
                "FSSM user-data SGPR range out of bounds",
            ))?;
        entry
            .root_dword_offset
            .checked_add(entry.dword_count)
            .filter(|&end| end <= MAX_FSSM_ROOT_DWORDS)
            .ok_or(ShaderBridgeError::Malformed(
                "FSSM user-data root dword range out of bounds",
            ))?;
        for sgpr in entry.sgpr_start..sgpr_end {
            let slot = &mut sgpr_used[sgpr as usize];
            if *slot {
                return Err(ShaderBridgeError::Malformed(
                    "FSSM user-data entries have overlapping SGPRs",
                ));
            }
            *slot = true;
        }
        entries.push(entry);
    }

    Ok(FssmUserDataSource::Legacy(entries))
}

fn has_unrecognized_fssm_preamble(code: &[u8], stage: Option<ShaderStage>) -> bool {
    if code.len() <= FSSM_CODE_PREAMBLE_BYTES {
        return false;
    }
    let hdr = [
        read_u32_le(code, 0x00),
        read_u32_le(code, 0x04),
        read_u32_le(code, 0x08),
        read_u32_le(code, 0x0C),
    ];
    let dw4 = read_u32_le(code, 0x10);
    let dw7 = read_u32_le(code, 0x1C);
    (dw4 >> 16) == FSSM_PREAMBLE_RECORD_TAG
        && (dw7 >> 16) == FSSM_PREAMBLE_RECORD_TAG
        && !is_recognized_preamble_hdr(hdr, stage)
}

fn strip_fssm_code_preamble(
    code: &[u8],
    stage: Option<ShaderStage>,
) -> (&[u8], Option<(u32, u32)>) {
    if code.len() > FSSM_CODE_PREAMBLE_BYTES {
        let hdr = [
            read_u32_le(code, 0x00),
            read_u32_le(code, 0x04),
            read_u32_le(code, 0x08),
            read_u32_le(code, 0x0C),
        ];
        let dw4 = read_u32_le(code, 0x10);
        let dw7 = read_u32_le(code, 0x1C);
        if is_recognized_preamble_hdr(hdr, stage)
            && (dw4 >> 16) == FSSM_PREAMBLE_RECORD_TAG
            && (dw7 >> 16) == FSSM_PREAMBLE_RECORD_TAG
        {
            let threads_yz = (stage == Some(ShaderStage::Compute)).then(|| {
                let y = if hdr[0] == 0 { 1 } else { hdr[0] };
                let z = if hdr[1] == 0 { 1 } else { hdr[1] };
                (y, z)
            });
            return (&code[FSSM_CODE_PREAMBLE_BYTES..], threads_yz);
        }
    }
    (code, None)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FssmComputeMeta {
    user_sgpr: u8,
    tgid_x_sgpr: Option<u8>,
    tgid_y_sgpr: Option<u8>,
    tgid_z_sgpr: Option<u8>,
    tg_size_sgpr: Option<u8>,
    tidig_comp_cnt: u8,
    rsrc2: u32,
    rsrc2_lds_bytes: u32,
    local_size: [u32; 3],
    system_sgpr_end: u8,
}

impl FssmComputeMeta {
    #[inline]
    fn is_system_sgpr(self, sgpr: u8) -> bool {
        sgpr >= self.user_sgpr && sgpr < self.system_sgpr_end
    }
}

fn parse_fssm_compute_meta(
    unpacked: &UnpackedFssm,
    root_sig: Option<&NyrsRootSignature>,
) -> Result<FssmComputeMeta, ShaderBridgeError> {
    if unpacked.code_off < FSSM_COMPUTE_HEADER_BYTES
        || unpacked.raw.len() < FSSM_COMPUTE_HEADER_BYTES
    {
        maybe_emit_fssm_compute_hdr_diag(
            "NOBC FSSM stage requires unavailable metadata",
            unpacked,
            root_sig,
        );
        return Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM stage requires unavailable metadata",
        ));
    }

    let rsrc2 = read_u32_le(&unpacked.raw, FSSM_COMPUTE_PGM_RSRC2_OFFSET);
    let num_thread_x = read_u32_le(&unpacked.raw, FSSM_COMPUTE_NUM_THREAD_X_OFFSET);
    let trimmed = unpacked
        .raw
        .get(unpacked.code_off..unpacked.code_end.min(unpacked.raw.len()))
        .map(trim_trailing_code_end)
        .unwrap_or(&[]);
    if has_unrecognized_fssm_preamble(trimmed, Some(ShaderStage::Compute)) {
        return Err(ShaderBridgeError::Malformed(
            "NOBC FSSM compute preamble header unrecognized",
        ));
    }
    let (_, threads_yz) = strip_fssm_code_preamble(trimmed, Some(ShaderStage::Compute));
    let (num_thread_y, num_thread_z) = threads_yz.unwrap_or((1, 1));

    if num_thread_x == 0
        || num_thread_y == 0
        || num_thread_z == 0
        || num_thread_x > MAX_COMPUTE_WORKGROUP_THREADS
        || num_thread_y > MAX_COMPUTE_WORKGROUP_THREADS
        || num_thread_z > MAX_COMPUTE_WORKGROUP_THREADS
    {
        return Err(ShaderBridgeError::Malformed(
            "NOBC FSSM compute workgroup dimension out of range",
        ));
    }
    if num_thread_x
        .checked_mul(num_thread_y)
        .and_then(|xy| xy.checked_mul(num_thread_z))
        .is_none_or(|n| n > MAX_COMPUTE_WORKGROUP_THREADS)
    {
        return Err(ShaderBridgeError::Malformed(
            "NOBC FSSM compute workgroup thread count exceeds 1024",
        ));
    }

    let user_sgpr = ((rsrc2 >> 1) & 0x1F) as u8;
    let tgid_x_en = ((rsrc2 >> 7) & 1) != 0;
    let tgid_y_en = ((rsrc2 >> 8) & 1) != 0;
    let tgid_z_en = ((rsrc2 >> 9) & 1) != 0;
    let tg_size_en = ((rsrc2 >> 10) & 1) != 0;
    let tidig_comp_cnt = ((rsrc2 >> 11) & 0x3) as u8;
    if tidig_comp_cnt > 2 {
        return Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM compute TIDIG_COMP_CNT unsupported",
        ));
    }
    let rsrc2_lds_bytes = ((rsrc2 >> 15) & 0x1FF) * 512;

    let mut next_sgpr = user_sgpr;
    let mut alloc = |enabled: bool| -> Option<u8> {
        if !enabled {
            return None;
        }
        let s = next_sgpr;
        next_sgpr = next_sgpr.saturating_add(1);
        Some(s)
    };
    let tgid_x_sgpr = alloc(tgid_x_en);
    let tgid_y_sgpr = alloc(tgid_y_en);
    let tgid_z_sgpr = alloc(tgid_z_en);
    let tg_size_sgpr = alloc(tg_size_en);
    if next_sgpr > FIRST_SPECIAL_SGPR {
        return Err(ShaderBridgeError::Malformed(
            "NOBC FSSM compute system SGPR range out of bounds",
        ));
    }

    Ok(FssmComputeMeta {
        user_sgpr,
        tgid_x_sgpr,
        tgid_y_sgpr,
        tgid_z_sgpr,
        tg_size_sgpr,
        tidig_comp_cnt,
        rsrc2,
        rsrc2_lds_bytes,
        local_size: [num_thread_x, num_thread_y, num_thread_z],
        system_sgpr_end: next_sgpr,
    })
}

fn compute_lds_bytes(
    program: &ir::Program,
    rsrc2_lds_bytes: u32,
) -> Result<u32, ShaderBridgeError> {
    let has_lds = program
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(|inst| matches!(inst.fields, Fields::Ds { .. }));
    if !has_lds {
        Ok(0)
    } else if rsrc2_lds_bytes == 0 {
        Ok(COMPUTE_LDS_FALLBACK_BYTES)
    } else if rsrc2_lds_bytes <= MAX_COMPUTE_LDS_BYTES {
        Ok(rsrc2_lds_bytes)
    } else {
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM compute LDS size exceeds 64 KiB",
        ))
    }
}

fn trim_trailing_code_end(code: &[u8]) -> &[u8] {
    let mut end = code.len();
    while end >= 4 {
        let word = u32::from_le_bytes([code[end - 4], code[end - 3], code[end - 2], code[end - 1]]);
        if word == S_CODE_END {
            end -= 4;
        } else {
            break;
        }
    }
    &code[..end]
}

fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

fn sop_touches_scalar_mask(dst: Option<Operand>, src: &[Operand], expected_dwords: u8) -> bool {
    dst.into_iter().chain(src.iter().copied()).any(|op| {
        matches!(
            op,
            Operand::Scalar {
                code: 106 | 126,
                dwords,
            } if dwords == expected_dwords
        )
    })
}

fn fields_has_exec_hi_mask(fields: &Fields) -> bool {
    let is_exec_hi = |op: Operand| matches!(op, Operand::Scalar { code: 127, .. });
    match fields {
        Fields::Sop { dst, src, .. } => {
            dst.is_some_and(is_exec_hi) || src.iter().copied().any(is_exec_hi)
        }
        Fields::Sopp { .. } => false,
        Fields::Smem {
            data,
            base,
            soffset,
            ..
        } => data.is_some_and(is_exec_hi) || is_exec_hi(*base) || is_exec_hi(*soffset),
        Fields::Valu(v) => {
            v.dst.is_some_and(is_exec_hi)
                || v.carry.is_some_and(is_exec_hi)
                || v.src.iter().copied().any(is_exec_hi)
        }
        Fields::Vintrp { dst, src, attr } => {
            is_exec_hi(*dst) || is_exec_hi(*src) || is_exec_hi(*attr)
        }
        Fields::Ds {
            dst, addr, data, ..
        } => {
            dst.is_some_and(is_exec_hi)
                || addr.is_some_and(is_exec_hi)
                || data.iter().copied().any(is_exec_hi)
        }
        Fields::Buffer {
            data,
            addr,
            rsrc,
            soffset,
            ..
        } => {
            data.is_some_and(is_exec_hi)
                || is_exec_hi(*addr)
                || is_exec_hi(*rsrc)
                || is_exec_hi(*soffset)
        }
        Fields::Image {
            data,
            addr,
            rsrc,
            sampler,
            ..
        } => {
            is_exec_hi(*data)
                || addr.iter().copied().any(is_exec_hi)
                || is_exec_hi(*rsrc)
                || sampler.is_some_and(is_exec_hi)
        }
        Fields::Flat {
            dst,
            addr,
            data,
            saddr,
            ..
        } => {
            dst.is_some_and(is_exec_hi)
                || addr.is_some_and(is_exec_hi)
                || data.is_some_and(is_exec_hi)
                || saddr.is_some_and(is_exec_hi)
        }
        Fields::Exp { src, .. } => src.iter().flatten().copied().any(is_exec_hi),
    }
}

/// Detect whether a decoded vertex, fragment, or compute shader executes in Wave64 mode.
///
/// Scans all instruction encodings for explicit `exec_hi` (`127`) mask operands
/// and classifies SALU mask ops:
/// - Explicit `exec_hi` (`has_exec_hi`): any operand referencing `127` (`exec_hi`)
///   in any encoding (unambiguous Wave64 register usage). Note that `vcc_hi` (`107`)
///   is intentionally excluded because in Wave32 on GFX10.3 (and `gfx10-spv`),
///   `vcc_hi` is a legal ordinary scratch SGPR (`Ty::U32`).
/// - Strong Wave32 (`has_strong_w32`): `s_*_saveexec_b32`, `s_*_wrexec_b32`, `s_wqm_b32`.
/// - 64-bit exec/wqm (`has_b64_saveexec_wqm`): `s_*_saveexec_b64`, `s_*_wrexec_b64`,
///   `s_wqm_b64` (modeled by `gfx10-spv` in both Wave32 and Wave64, so Wave32-only
///   ops take precedence when no explicit `exec_hi` register is used).
/// - Pair Wave64 (`has_pair_w64`): any `Fields::Sop` op touching
///   `Operand::Scalar { code: 106 | 126, dwords: 2 }` (regardless of suffix, covering
///   `_b64`, `_i64`, `_u64`, `s_cmp_*_u64`, etc.).
/// - Low-half 32-bit (`has_lo_b32`): any `Fields::Sop` op touching
///   `Operand::Scalar { code: 106 | 126, dwords: 1 }`.
///
/// SOPP branch ops (`s_cbranch_vccz`, `s_cbranch_vccnz`, `s_cbranch_execz`,
/// `s_cbranch_execnz`) are wave-width-neutral in GFX10.3 (identical opcode in
/// Wave32 and Wave64) and are intentionally not treated as Wave64-only evidence.
/// Fails closed when explicit `exec_hi` contradicts Wave32-only ops or when
/// 32-bit and 64-bit mask ops mix without an unambiguous wave-width indicator.
pub fn detect_wave64(decoded: &[gfx10::Instruction]) -> Result<bool, ShaderBridgeError> {
    let mut has_exec_hi = false;
    let mut has_b64_saveexec_wqm = false;
    let mut has_strong_w32 = false;
    let mut has_pair_w64 = false;
    let mut has_lo_b32 = false;
    for inst in decoded {
        let fields = inst.fields(false);
        if fields_has_exec_hi_mask(&fields) {
            has_exec_hi = true;
        }
        let Some(name) = inst.name() else {
            continue;
        };
        let Fields::Sop { dst, src, .. } = fields else {
            continue;
        };
        if name.ends_with("_saveexec_b64") || name.ends_with("_wrexec_b64") || name == "s_wqm_b64" {
            has_b64_saveexec_wqm = true;
        }
        if name.ends_with("_saveexec_b32") || name.ends_with("_wrexec_b32") || name == "s_wqm_b32" {
            has_strong_w32 = true;
        }
        if sop_touches_scalar_mask(dst, &src, 2) {
            has_pair_w64 = true;
        }
        if sop_touches_scalar_mask(dst, &src, 1) {
            has_lo_b32 = true;
        }
    }
    if has_exec_hi && has_strong_w32 {
        return Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM shader mixes hi-half Wave64 mask registers with Wave32-only mask operations",
        ));
    }
    if has_exec_hi {
        return Ok(true);
    }
    if has_strong_w32 {
        return Ok(false);
    }
    if has_b64_saveexec_wqm {
        return Ok(true);
    }
    if has_pair_w64 && has_lo_b32 {
        return Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM shader mixes 32-bit and 64-bit mask operations without unambiguous wave width",
        ));
    }
    Ok(has_pair_w64)
}

/// Unpack a stripped `NOBC` -> `XBCH` v3 -> `zlib` -> `FSSM` v0x101 shader and
/// compile its GFX10.3 machine code to Vulkan 1.3 SPIR-V via `gfx10-spv`.
///
/// Fails closed with descriptive [`ShaderBridgeError`] variants whenever the
/// shader depends on metadata not yet extracted from `FSSM`/`PRIV` (such as
/// vertex attribute fetch layouts, multiple barycentric sets, fragment system
/// value VGPRs, compute workgroup/LDS settings, or user-data SGPR bindings).
pub fn compile_nobc_fssm_to_spirv(
    container: &DxbcContainer<'_>,
    dxil_bytes: &[u8],
    expected_stage: ShaderStage,
    root_sig: Option<&NyrsRootSignature>,
) -> Result<Vec<u32>, ShaderBridgeError> {
    compile_nobc_fssm_to_spirv_with_meta(container, dxil_bytes, expected_stage, root_sig)
        .map(|c| c.words)
}

/// Unpack a stripped `NOBC` -> `XBCH` v3 -> `zlib` -> `FSSM` v0x101 shader and
/// compile its GFX10.3 machine code to Vulkan 1.3 SPIR-V plus required subgroup
/// size and inline static sampler metadata via `gfx10-spv`.
pub fn compile_nobc_fssm_to_spirv_with_meta(
    container: &DxbcContainer<'_>,
    dxil_bytes: &[u8],
    expected_stage: ShaderStage,
    root_sig: Option<&NyrsRootSignature>,
) -> Result<CompiledSpirv, ShaderBridgeError> {
    compile_nobc_fssm_to_spirv_with_options_meta(
        container,
        dxil_bytes,
        expected_stage,
        root_sig,
        ShaderCompileOptions::default(),
    )
}

/// Unpack a stripped `NOBC` -> `XBCH` v3 -> `zlib` -> `FSSM` v0x101 shader and
/// compile its GFX10.3 machine code to Vulkan 1.3 SPIR-V with explicit
/// [`ShaderCompileOptions`] for paired VS/PS root-layout coordination.
pub fn compile_nobc_fssm_to_spirv_with_options_meta(
    container: &DxbcContainer<'_>,
    dxil_bytes: &[u8],
    expected_stage: ShaderStage,
    root_sig: Option<&NyrsRootSignature>,
    options: ShaderCompileOptions,
) -> Result<CompiledSpirv, ShaderBridgeError> {
    let unpacked =
        unpack_nobc_fssm_with_diag_ctx(dxil_bytes, MAX_FSSM_UNCOMPRESSED_BYTES, root_sig)?;
    match unpacked.stage {
        Some(hdr_stage) if hdr_stage == expected_stage => {}
        Some(_) => {
            return Err(ShaderBridgeError::Malformed(
                "NOBC FSSM shader stage does not match pipeline stage",
            ));
        }
        None => {
            return Err(ShaderBridgeError::Unsupported(
                "NOBC FSSM header has unsupported shader stage",
            ));
        }
    }
    if !matches!(
        expected_stage,
        ShaderStage::Vertex | ShaderStage::Fragment | ShaderStage::Compute
    ) {
        maybe_emit_fssm_hdr_diag(
            Some(expected_stage),
            "NOBC FSSM stage requires unavailable metadata",
            &unpacked.raw,
            unpacked.section_count,
            unpacked.code_off,
            unpacked.code_end,
            root_sig,
        );
        return Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM stage requires unavailable metadata",
        ));
    }

    let compute_meta = if expected_stage == ShaderStage::Compute {
        Some(parse_fssm_compute_meta(&unpacked, root_sig)?)
    } else {
        None
    };

    // Validate raw decoding upfront and detect Wave64 lane-mask usage.
    let decoded = gfx10::decode(&unpacked.isa).map_err(|e| {
        maybe_emit_fssm_spv_err_diag(
            expected_stage,
            "decode",
            &e,
            &unpacked,
            compute_meta,
            false,
            None,
        );
        ShaderBridgeError::Gfx10Spv(e)
    })?;
    let wave64 = detect_wave64(&decoded)?;
    let spv_err = |phase: &'static str, err: gfx10_spv::ShaderError| -> ShaderBridgeError {
        maybe_emit_fssm_spv_err_diag(
            expected_stage,
            phase,
            &err,
            &unpacked,
            compute_meta,
            wave64,
            None,
        );
        ShaderBridgeError::Gfx10Spv(err)
    };
    let mut program = ir::build(&unpacked.isa, wave64, 256).map_err(|e| spv_err("ir_build", e))?;

    validate_stage_exports(&program, expected_stage)?;

    let mut covered_sgprs = compute_covered_sgprs(&unpacked.user_data, &unpacked.table1);
    if let Some(meta) = compute_meta {
        for sgpr in meta.user_sgpr..meta.system_sgpr_end {
            covered_sgprs[sgpr as usize] = true;
        }
    }
    let (elided_swappcs, swappc_skip) =
        collect_elidable_vs_prolog_swappcs(&program, &decoded, unpacked.isa.len(), expected_stage);
    let (real_vgpr_reads, real_sgpr_reads, prim_mask_m0_inits, m0_other, prim_skips) =
        collect_real_source_reads(
            &program,
            &decoded,
            unpacked.isa.len(),
            expected_stage,
            &elided_swappcs,
            &covered_sgprs,
        );
    if let Some(meta) = compute_meta
        && meta
            .tg_size_sgpr
            .is_some_and(|s| real_sgpr_reads.contains(&s))
    {
        return Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM compute TG_SIZE_EN / GroupInfo input unsupported",
        ));
    }
    let user_sgpr_reads: BTreeSet<u8> = if let Some(meta) = compute_meta {
        real_sgpr_reads
            .iter()
            .copied()
            .filter(|&sgpr| !meta.is_system_sgpr(sgpr))
            .collect()
    } else {
        real_sgpr_reads.clone()
    };
    let diag_ctx = FssmSgprDiagCtx {
        stage: expected_stage,
        program: &program,
        unpacked: &unpacked,
        swappc_skip,
        prim_skips,
        m0_other,
        suppress_diag: false,
    };
    let (root_block, bindings) = build_root_layout_and_bindings(
        &user_sgpr_reads,
        &unpacked.user_data,
        &unpacked.table1,
        root_sig,
        &diag_ctx,
    )?;
    if let Some(meta) = compute_meta
        && bindings.iter().any(|&(sgpr, _)| meta.is_system_sgpr(sgpr))
    {
        return Err(ShaderBridgeError::Malformed(
            "NOBC FSSM compute user-data SGPR overlaps system SGPR",
        ));
    }

    // Patch proved-dead 4-byte prolog instructions to `s_nop 0` (preserving all
    // byte offsets) and rebuild the IR once so `io_inputs` matches the module
    // emitted below:
    // - Fragment `s_mov_b32 m0, s<N>` when `m0` is used solely for `v_interp_*`.
    // - Vertex entry-block `s_swappc_b64 s[dst:dst+1], s[src:src+1]` when its
    //   return-PC pair has zero uses and its entry SGPR source pair has no other
    //   reads. Dropping the external fetch-subroutine call is sound because
    //   Vulkan fixed-function vertex input replaces the RDNA2 software fetch
    //   shader via `Input::Attribute { row, channel }`, while any VGPR not
    //   declared in `ISG1` or `v0`/`v3` fails closed in `derive_stage_inputs`
    //   and any uncovered SGPR fails closed in `build_root_layout_and_bindings`.
    if !prim_mask_m0_inits.is_empty() || !elided_swappcs.is_empty() {
        let mut patched_isa = unpacked.isa.clone();
        for off in prim_mask_m0_inits.into_iter().chain(elided_swappcs) {
            let end = off
                .checked_add(4)
                .filter(|&e| e <= patched_isa.len())
                .ok_or(ShaderBridgeError::Malformed(
                    "NOBC FSSM instruction offset out of bounds",
                ))?;
            patched_isa[off..end].copy_from_slice(&S_NOP_0.to_le_bytes());
        }
        program =
            ir::build(&patched_isa, wave64, 256).map_err(|e| spv_err("ir_build_patched", e))?;
    }

    let io_inputs = derive_stage_inputs(
        &program,
        container,
        expected_stage,
        &real_vgpr_reads,
        &real_sgpr_reads,
        compute_meta,
        &unpacked,
    )?;
    let io = Io {
        inputs: io_inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };

    // Resolve compile-time inline GFX10 `SQ_IMG_SAMP` descriptors against the
    // final (post-patch) IR so `(block, inst)` site indices match emission.
    let inline_base_offset = match options.inline_sampler_base_offset {
        Some(base) => base,
        None => root_sig
            .map(|rs| u32::try_from(rs.static_samplers.len()))
            .transpose()
            .map_err(|_| {
                ShaderBridgeError::Unsupported("NOBC FSSM static sampler table count exceeds u32")
            })?
            .unwrap_or(0),
    };
    let (inline_static_samplers, static_sampler_sites) =
        resolve_inline_static_samplers(&program, inline_base_offset)?;
    let root_block = if options.force_sampler_table || !inline_static_samplers.is_empty() {
        root_block_with_sampler_table(&root_block)?
    } else {
        root_block
    };

    let widths = ParamWidths::default();

    let module = match expected_stage {
        ShaderStage::Vertex => {
            // D3D12 clip-space is Y-up while Gantry `VkHost` enforces positive
            // Vulkan viewport height (`NDC y = -1` top) and maps D3D12
            // `FrontFace::Clockwise` directly. Negate `pos0.y` to preserve
            // clockwise front-face winding and `SV_Position` / scissor alignment.
            let vs_opts = EmitOptions::default()
                .with_static_sampler_sites(static_sampler_sites.iter().copied());
            let module = emit_vertex_root_with_options(
                &program,
                &io,
                &root_block,
                &bindings,
                VertexOptions { flip_y: true },
                &widths,
                vs_opts,
            )
            .map_err(|e| spv_err("emit_vertex", e))?;
            record_fssm_emit_success(expected_stage, FssmEmitMode::Strict, None);
            module
        }
        ShaderStage::Fragment => {
            let has_movrel = program.blocks.iter().any(|b| {
                b.insts.iter().any(|inst| {
                    matches!(
                        inst.name(),
                        "v_movrels_b32"
                            | "v_movreld_b32"
                            | "v_movrelsd_b32"
                            | "v_movrelsd_2_b32"
                            | "v_swaprel_b32"
                    )
                })
            });
            let frag_widths = ParamWidths::default().with_raw_barycentrics(true);
            let base_opts = EmitOptions::default()
                .with_static_sampler_sites(static_sampler_sites.iter().copied());
            let opts = if has_movrel {
                // `gfx10-spv` refuses `v_movrel*` in Fragment under `Strict`
                // because preserved window registers aren't tracked as
                // explicit operand reads; `Approximate` lowers them cleanly
                // through a function-scope register array.
                base_opts.with_helper_lane_policy(HelperLanePolicy::Approximate)
            } else {
                base_opts
            };
            match emit_fragment_root_with_options(
                &program,
                &io,
                &root_block,
                &bindings,
                &frag_widths,
                opts,
            ) {
                Ok(module) => {
                    if has_movrel {
                        record_fssm_emit_success(
                            expected_stage,
                            FssmEmitMode::Approx,
                            Some("movrel_preselect"),
                        );
                    } else {
                        record_fssm_emit_success(expected_stage, FssmEmitMode::Strict, None);
                    }
                    module
                }
                Err(err) if !has_movrel && is_helper_lane_approx_refusal(&err) => {
                    let strict_err_str = err.to_string();
                    let approx_opts = EmitOptions::default()
                        .with_helper_lane_policy(HelperLanePolicy::Approximate)
                        .with_static_sampler_sites(static_sampler_sites.iter().copied());
                    let module = emit_fragment_root_with_options(
                        &program,
                        &io,
                        &root_block,
                        &bindings,
                        &frag_widths,
                        approx_opts,
                    )
                    .map_err(|e| spv_err("emit_fragment", e))?;
                    record_fssm_emit_success(
                        expected_stage,
                        FssmEmitMode::Approx,
                        Some(&strict_err_str),
                    );
                    module
                }
                Err(err) => return Err(spv_err("emit_fragment", err)),
            }
        }
        ShaderStage::Compute => {
            let meta = compute_meta.expect("compute metadata validated");
            let lds_bytes = compute_lds_bytes(&program, meta.rsrc2_lds_bytes)?;
            let (module, mode, strict_err) = emit_compute_with_fallback(
                &program,
                &io,
                &root_block,
                &bindings,
                meta.local_size,
                lds_bytes,
                &static_sampler_sites,
            )
            .map_err(|e| {
                let probe_ctx = FssmComputeW64EmitCtx {
                    container,
                    decoded: &decoded,
                    covered_sgprs: &covered_sgprs,
                    root_sig,
                };
                maybe_emit_fssm_spv_err_diag(
                    expected_stage,
                    "emit_compute",
                    &e,
                    &unpacked,
                    compute_meta,
                    wave64,
                    Some(&probe_ctx),
                );
                ShaderBridgeError::Gfx10Spv(e)
            })?;
            record_fssm_emit_success(expected_stage, mode, strict_err.as_deref());
            module
        }
        _ => unreachable!("guarded above"),
    };

    Ok(CompiledSpirv {
        words: module.words,
        required_subgroup_size: module.required_subgroup_size,
        inline_static_samplers,
    })
}

fn root_block_with_sampler_table(block: &RootBlock) -> Result<RootBlock, ShaderBridgeError> {
    if block.sampler_table.is_some() {
        return Ok(block.clone());
    }
    let mut shapes = Vec::with_capacity(block.fields.len());
    for f in &block.fields {
        let shape = match *f {
            RootField::Constants { count, .. } => RootShape::Constants(count),
            RootField::Descriptor { .. } => RootShape::Descriptor,
            RootField::Table { ranges, .. } => RootShape::Table(ranges),
            RootField::Heap { kind, .. } => RootShape::Heap(kind),
            _ => {
                return Err(ShaderBridgeError::Unsupported(
                    "NOBC FSSM unsupported root field kind",
                ));
            }
        };
        shapes.push(shape);
    }
    Ok(RootBlock::layout(&shapes, true)?)
}

/// Match `gfx10-spv`'s supported sampling opcodes (`Sample`, `Gather4`, `GetLod`),
/// returning `Some(is_compare)` where only the exact `_c` token sets `true`
/// (distinguishing `_cl` clamp from `_c` compare).
fn parse_inline_sampler_mimg(name: &str) -> Option<bool> {
    if name == "image_get_lod" {
        return Some(false);
    }
    let (is_gather, rest) = if let Some(rest) = name.strip_prefix("image_sample") {
        (false, rest)
    } else if let Some(rest) = name.strip_prefix("image_gather4") {
        (true, rest)
    } else {
        return None;
    };
    if !rest.is_empty() && !rest.starts_with('_') {
        return None;
    }
    let mut is_compare = false;
    for token in rest.split('_').filter(|t| !t.is_empty()) {
        match token {
            "c" => is_compare = true,
            "d" if !is_gather => {}
            "b" | "l" | "lz" | "cl" | "o" => {}
            _ => return None,
        }
    }
    Some(is_compare)
}

fn inline_scalar_const_u32(code: u8) -> Option<u32> {
    match code {
        128..=192 => Some(u32::from(code - 128)),
        193..=208 => Some((-i32::from(code - 192)) as u32),
        240 => Some(0x3F00_0000),
        241 => Some(0xBF00_0000),
        242 => Some(0x3F80_0000),
        243 => Some(0xBF80_0000),
        244 => Some(0x4000_0000),
        245 => Some(0xC000_0000),
        246 => Some(0x4080_0000),
        247 => Some(0xC080_0000),
        248 => Some(0x3E22_F983),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScalarConstVal {
    Top,
    Const(u32),
    /// Exact low 32 bits of an intra-shader PC-relative address inside `program.code`.
    PcRelLo(u32),
    /// High 32 bits of an `s_getpc_b64` address pair with zero carry/high bits.
    PcRelHi,
    Bottom,
}

impl ScalarConstVal {
    fn meet(self, other: Self) -> Self {
        match (self, other) {
            (Self::Top, x) | (x, Self::Top) => x,
            (a, b) if a == b => a,
            _ => Self::Bottom,
        }
    }
}

fn fold_s_bfm_b32(raw_width: u32, raw_shift: u32) -> u32 {
    let width = raw_width & 31;
    let shift = raw_shift & 31;
    (1u32.wrapping_shl(width).wrapping_sub(1)).wrapping_shl(shift)
}

fn fold_s_bfe(val: u32, ctl: u32, signed: bool) -> u32 {
    let offset = ctl & 31;
    let width = (ctl >> 16) & 0x7F;
    if width == 0 {
        return 0;
    }
    let end = offset.saturating_add(width).min(32);
    let eff_width = end - offset;
    let top = val.wrapping_shl(32 - end);
    if signed {
        (top as i32).wrapping_shr(32 - eff_width) as u32
    } else {
        top.wrapping_shr(32 - eff_width)
    }
}

fn fold_scalar_bitwise_u32(name: &str, a: u32, b: u32) -> Option<u32> {
    match name {
        "s_and_b32" | "s_and_b64" => Some(a & b),
        "s_or_b32" | "s_or_b64" => Some(a | b),
        "s_xor_b32" | "s_xor_b64" => Some(a ^ b),
        "s_andn2_b32" | "s_andn2_b64" => Some(a & !b),
        "s_orn2_b32" | "s_orn2_b64" => Some(a | !b),
        "s_nand_b32" | "s_nand_b64" => Some(!(a & b)),
        "s_nor_b32" | "s_nor_b64" => Some(!(a | b)),
        "s_xnor_b32" | "s_xnor_b64" => Some(!(a ^ b)),
        _ => None,
    }
}

fn resolve_inline_static_samplers(
    program: &ir::Program,
    base_offset: u32,
) -> Result<(Vec<InlineStaticSampler>, Vec<StaticSamplerSite>), ShaderBridgeError> {
    // Quick exit when no eligible sampling instruction carries a 4-dword scalar sampler.
    let has_candidate = program.blocks.iter().any(|b| {
        b.insts.iter().any(|inst| {
            parse_inline_sampler_mimg(inst.name()).is_some()
                && matches!(
                    inst.fields,
                    Fields::Image {
                        sampler: Some(Operand::Scalar { dwords: 4, .. }),
                        ..
                    }
                )
        })
    });
    if !has_candidate {
        return Ok((Vec::new(), Vec::new()));
    }

    let mut state: HashMap<Value, ScalarConstVal> = HashMap::new();
    let mut scc_zero: HashMap<Value, bool> = HashMap::new();
    for &(_, val) in &program.inputs {
        state.insert(val, ScalarConstVal::Bottom);
    }

    let read_val = |state: &HashMap<Value, ScalarConstVal>, v: Value| -> ScalarConstVal {
        state.get(&v).copied().unwrap_or(ScalarConstVal::Top)
    };
    let read_op_u32 =
        |state: &HashMap<Value, ScalarConstVal>, inst: &ir::Inst, op: Operand| -> ScalarConstVal {
            match op {
                Operand::Const(c) => inline_scalar_const_u32(c)
                    .map(ScalarConstVal::Const)
                    .unwrap_or(ScalarConstVal::Bottom),
                Operand::Literal(lit) => ScalarConstVal::Const(lit),
                Operand::Scalar {
                    code: gfx10::NULL, ..
                } => ScalarConstVal::Const(0),
                Operand::Scalar { code, dwords: 1 } => inst
                    .read(Reg::S(code))
                    .map(|v| read_val(state, v))
                    .unwrap_or(ScalarConstVal::Bottom),
                _ => ScalarConstVal::Bottom,
            }
        };
    let read_op_pair = |state: &HashMap<Value, ScalarConstVal>,
                        inst: &ir::Inst,
                        op: Operand|
     -> (ScalarConstVal, ScalarConstVal) {
        match op {
            Operand::Const(c @ 128..=192) => (
                ScalarConstVal::Const(u32::from(c - 128)),
                ScalarConstVal::Const(0),
            ),
            Operand::Const(c @ 193..=208) => {
                let val = -i64::from(c - 192);
                (
                    ScalarConstVal::Const(val as u32),
                    ScalarConstVal::Const((val >> 32) as u32),
                )
            }
            Operand::Literal(lit) => (ScalarConstVal::Const(lit), ScalarConstVal::Const(0)),
            Operand::Scalar {
                code: gfx10::NULL, ..
            } => (ScalarConstVal::Const(0), ScalarConstVal::Const(0)),
            Operand::Scalar { code, dwords: 2 } => {
                let lo = inst
                    .read(Reg::S(code))
                    .map(|v| read_val(state, v))
                    .unwrap_or(ScalarConstVal::Bottom);
                let hi = code
                    .checked_add(1)
                    .and_then(|c| inst.read(Reg::S(c)))
                    .map(|v| read_val(state, v))
                    .unwrap_or(ScalarConstVal::Bottom);
                (lo, hi)
            }
            _ => (ScalarConstVal::Bottom, ScalarConstVal::Bottom),
        }
    };
    let update = |state: &mut HashMap<Value, ScalarConstVal>, v: Value, next: ScalarConstVal| {
        let cur = state.get(&v).copied().unwrap_or(ScalarConstVal::Top);
        if cur != next {
            state.insert(v, next);
            true
        } else {
            false
        }
    };
    let update_pair = |state: &mut HashMap<Value, ScalarConstVal>,
                       inst: &ir::Inst,
                       lo_next: ScalarConstVal,
                       hi_next: ScalarConstVal| {
        let s_writes: Vec<Value> = inst
            .writes
            .iter()
            .filter_map(|&(r, v)| matches!(r, Reg::S(_)).then_some(v))
            .collect();
        if s_writes.len() != 2 {
            let mut dirty = false;
            for v in s_writes {
                dirty |= update(state, v, ScalarConstVal::Bottom);
            }
            return dirty;
        }
        let mut dirty = update(state, s_writes[0], lo_next);
        dirty |= update(state, s_writes[1], hi_next);
        dirty
    };
    let invalidate_scc = |inst: &ir::Inst, scc_zero: &mut HashMap<Value, bool>| {
        let mut dirty = false;
        for &(reg, val) in &inst.writes {
            if reg == Reg::Scc && scc_zero.remove(&val).is_some() {
                dirty = true;
            }
        }
        dirty
    };

    const MAX_CONST_ITERS: usize = 64;
    let mut converged = false;
    for _ in 0..MAX_CONST_ITERS {
        let mut changed = false;
        for block in &program.blocks {
            for phi in &block.phis {
                if !matches!(phi.reg, Reg::S(_)) {
                    continue;
                }
                let mut merged = ScalarConstVal::Top;
                for &arg in &phi.args {
                    merged = merged.meet(read_val(&state, arg));
                    if merged == ScalarConstVal::Bottom {
                        break;
                    }
                }
                changed |= update(&mut state, phi.value, merged);
            }
            for inst in &block.insts {
                let name = inst.name();
                match name {
                    "s_mov_b32" => {
                        let Some((_, dst_val)) =
                            inst.writes.iter().find(|&&(r, _)| matches!(r, Reg::S(_)))
                        else {
                            continue;
                        };
                        let next = match &inst.fields {
                            Fields::Sop { src, .. } if src.len() == 1 => {
                                read_op_u32(&state, inst, src[0])
                            }
                            _ => ScalarConstVal::Bottom,
                        };
                        changed |= update(&mut state, *dst_val, next);
                    }
                    "s_movk_i32" => {
                        let Some((_, dst_val)) =
                            inst.writes.iter().find(|&&(r, _)| matches!(r, Reg::S(_)))
                        else {
                            continue;
                        };
                        let next = match &inst.fields {
                            Fields::Sop { imm: Some(imm), .. } => {
                                ScalarConstVal::Const(i32::from(*imm as i16) as u32)
                            }
                            _ => ScalarConstVal::Bottom,
                        };
                        changed |= update(&mut state, *dst_val, next);
                    }
                    "s_addk_i32" | "s_mulk_i32" => {
                        if let Some((_, dst_val)) =
                            inst.writes.iter().find(|&&(r, _)| matches!(r, Reg::S(_)))
                        {
                            let next = match &inst.fields {
                                Fields::Sop {
                                    dst: Some(dst),
                                    imm: Some(imm),
                                    ..
                                } => {
                                    let imm_i32 = i32::from(*imm as i16);
                                    match (name, read_op_u32(&state, inst, *dst)) {
                                        (_, ScalarConstVal::Top) => ScalarConstVal::Top,
                                        ("s_addk_i32", ScalarConstVal::Const(x)) => {
                                            ScalarConstVal::Const(x.wrapping_add(imm_i32 as u32))
                                        }
                                        ("s_mulk_i32", ScalarConstVal::Const(x)) => {
                                            ScalarConstVal::Const(x.wrapping_mul(imm_i32 as u32))
                                        }
                                        ("s_addk_i32", ScalarConstVal::PcRelLo(base)) => {
                                            i64::from(base)
                                                .checked_add(i64::from(imm_i32))
                                                .and_then(|v| u32::try_from(v).ok())
                                                .map_or(
                                                    ScalarConstVal::Bottom,
                                                    ScalarConstVal::PcRelLo,
                                                )
                                        }
                                        _ => ScalarConstVal::Bottom,
                                    }
                                }
                                _ => ScalarConstVal::Bottom,
                            };
                            changed |= update(&mut state, *dst_val, next);
                        }
                        changed |= invalidate_scc(inst, &mut scc_zero);
                    }
                    "s_not_b32" => {
                        if let Some((_, dst_val)) =
                            inst.writes.iter().find(|&&(r, _)| matches!(r, Reg::S(_)))
                        {
                            let next = match &inst.fields {
                                Fields::Sop { src, .. } if src.len() == 1 => {
                                    match read_op_u32(&state, inst, src[0]) {
                                        ScalarConstVal::Top => ScalarConstVal::Top,
                                        ScalarConstVal::Const(x) => ScalarConstVal::Const(!x),
                                        _ => ScalarConstVal::Bottom,
                                    }
                                }
                                _ => ScalarConstVal::Bottom,
                            };
                            changed |= update(&mut state, *dst_val, next);
                        }
                        changed |= invalidate_scc(inst, &mut scc_zero);
                    }
                    "s_brev_b32" | "s_abs_i32" | "s_bcnt1_i32_b32" | "s_ff1_i32_b32"
                    | "s_flbit_i32_b32" => {
                        if let Some((_, dst_val)) =
                            inst.writes.iter().find(|&&(r, _)| matches!(r, Reg::S(_)))
                        {
                            let next = match &inst.fields {
                                Fields::Sop { src, .. } if src.len() == 1 => {
                                    match read_op_u32(&state, inst, src[0]) {
                                        ScalarConstVal::Top => ScalarConstVal::Top,
                                        ScalarConstVal::Const(x) => {
                                            let res = match name {
                                                "s_brev_b32" => x.reverse_bits(),
                                                "s_abs_i32" => (x as i32).wrapping_abs() as u32,
                                                "s_bcnt1_i32_b32" => x.count_ones(),
                                                "s_ff1_i32_b32" => {
                                                    if x == 0 {
                                                        u32::MAX
                                                    } else {
                                                        x.trailing_zeros()
                                                    }
                                                }
                                                _ => {
                                                    if x == 0 {
                                                        u32::MAX
                                                    } else {
                                                        x.leading_zeros()
                                                    }
                                                }
                                            };
                                            ScalarConstVal::Const(res)
                                        }
                                        _ => ScalarConstVal::Bottom,
                                    }
                                }
                                _ => ScalarConstVal::Bottom,
                            };
                            changed |= update(&mut state, *dst_val, next);
                        }
                        changed |= invalidate_scc(inst, &mut scc_zero);
                    }
                    "s_bitset0_b32" | "s_bitset1_b32" => {
                        if let Some((_, dst_val)) =
                            inst.writes.iter().find(|&&(r, _)| matches!(r, Reg::S(_)))
                        {
                            let next = match &inst.fields {
                                Fields::Sop {
                                    dst: Some(dst),
                                    src,
                                    ..
                                } if src.len() == 1 => {
                                    let old = read_op_u32(&state, inst, *dst);
                                    let bit = read_op_u32(&state, inst, src[0]);
                                    match (old, bit) {
                                        (ScalarConstVal::Top, _) | (_, ScalarConstVal::Top) => {
                                            ScalarConstVal::Top
                                        }
                                        (ScalarConstVal::Const(x), ScalarConstVal::Const(b)) => {
                                            let mask = 1u32 << (b & 31);
                                            let res = if name == "s_bitset1_b32" {
                                                x | mask
                                            } else {
                                                x & !mask
                                            };
                                            ScalarConstVal::Const(res)
                                        }
                                        _ => ScalarConstVal::Bottom,
                                    }
                                }
                                _ => ScalarConstVal::Bottom,
                            };
                            changed |= update(&mut state, *dst_val, next);
                        }
                        changed |= invalidate_scc(inst, &mut scc_zero);
                    }
                    "s_mov_b64" => {
                        let (lo_next, hi_next) = match &inst.fields {
                            Fields::Sop { src, .. } if src.len() == 1 => {
                                read_op_pair(&state, inst, src[0])
                            }
                            _ => (ScalarConstVal::Bottom, ScalarConstVal::Bottom),
                        };
                        changed |= update_pair(&mut state, inst, lo_next, hi_next);
                    }
                    "s_not_b64" => {
                        let (lo_next, hi_next) = match &inst.fields {
                            Fields::Sop { src, .. } if src.len() == 1 => {
                                let (lo, hi) = read_op_pair(&state, inst, src[0]);
                                let inv = |v| match v {
                                    ScalarConstVal::Top => ScalarConstVal::Top,
                                    ScalarConstVal::Const(x) => ScalarConstVal::Const(!x),
                                    _ => ScalarConstVal::Bottom,
                                };
                                (inv(lo), inv(hi))
                            }
                            _ => (ScalarConstVal::Bottom, ScalarConstVal::Bottom),
                        };
                        changed |= update_pair(&mut state, inst, lo_next, hi_next);
                        changed |= invalidate_scc(inst, &mut scc_zero);
                    }
                    "s_brev_b64" => {
                        let (lo_next, hi_next) = match &inst.fields {
                            Fields::Sop { src, .. } if src.len() == 1 => {
                                let (lo, hi) = read_op_pair(&state, inst, src[0]);
                                let rev = |v| match v {
                                    ScalarConstVal::Top => ScalarConstVal::Top,
                                    ScalarConstVal::Const(x) => {
                                        ScalarConstVal::Const(x.reverse_bits())
                                    }
                                    _ => ScalarConstVal::Bottom,
                                };
                                (rev(hi), rev(lo))
                            }
                            _ => (ScalarConstVal::Bottom, ScalarConstVal::Bottom),
                        };
                        changed |= update_pair(&mut state, inst, lo_next, hi_next);
                        changed |= invalidate_scc(inst, &mut scc_zero);
                    }
                    "s_bcnt1_i32_b64" | "s_ff1_i32_b64" | "s_flbit_i32_b64" | "s_flbit_i32_i64" => {
                        if let Some((_, dst_val)) =
                            inst.writes.iter().find(|&&(r, _)| matches!(r, Reg::S(_)))
                        {
                            let next = match &inst.fields {
                                Fields::Sop { src, .. } if src.len() == 1 => {
                                    let (lo, hi) = read_op_pair(&state, inst, src[0]);
                                    match (lo, hi) {
                                        (ScalarConstVal::Const(l), ScalarConstVal::Const(h)) => {
                                            let v = (u64::from(h) << 32) | u64::from(l);
                                            let res = match name {
                                                "s_bcnt1_i32_b64" => v.count_ones(),
                                                "s_ff1_i32_b64" => {
                                                    if v == 0 {
                                                        u32::MAX
                                                    } else {
                                                        v.trailing_zeros()
                                                    }
                                                }
                                                "s_flbit_i32_b64" => {
                                                    if v == 0 {
                                                        u32::MAX
                                                    } else {
                                                        v.leading_zeros()
                                                    }
                                                }
                                                _ => {
                                                    let flipped =
                                                        if (v as i64) < 0 { !v } else { v };
                                                    if flipped == 0 {
                                                        u32::MAX
                                                    } else {
                                                        flipped.leading_zeros()
                                                    }
                                                }
                                            };
                                            ScalarConstVal::Const(res)
                                        }
                                        (ScalarConstVal::Top, ScalarConstVal::Top)
                                        | (ScalarConstVal::Top, ScalarConstVal::Const(_))
                                        | (ScalarConstVal::Const(_), ScalarConstVal::Top) => {
                                            ScalarConstVal::Top
                                        }
                                        _ => ScalarConstVal::Bottom,
                                    }
                                }
                                _ => ScalarConstVal::Bottom,
                            };
                            changed |= update(&mut state, *dst_val, next);
                        }
                        changed |= invalidate_scc(inst, &mut scc_zero);
                    }
                    "s_and_b64" | "s_or_b64" | "s_xor_b64" | "s_andn2_b64" | "s_orn2_b64"
                    | "s_nand_b64" | "s_nor_b64" | "s_xnor_b64" => {
                        let (lo_next, hi_next) = match &inst.fields {
                            Fields::Sop { src, .. } if src.len() == 2 => {
                                let (a_lo, a_hi) = read_op_pair(&state, inst, src[0]);
                                let (b_lo, b_hi) = read_op_pair(&state, inst, src[1]);
                                let lane = |a, b| match (a, b) {
                                    (ScalarConstVal::Top, _) | (_, ScalarConstVal::Top) => {
                                        ScalarConstVal::Top
                                    }
                                    (ScalarConstVal::Const(x), ScalarConstVal::Const(y)) => {
                                        fold_scalar_bitwise_u32(name, x, y)
                                            .map_or(ScalarConstVal::Bottom, ScalarConstVal::Const)
                                    }
                                    _ => ScalarConstVal::Bottom,
                                };
                                (lane(a_lo, b_lo), lane(a_hi, b_hi))
                            }
                            _ => (ScalarConstVal::Bottom, ScalarConstVal::Bottom),
                        };
                        changed |= update_pair(&mut state, inst, lo_next, hi_next);
                        changed |= invalidate_scc(inst, &mut scc_zero);
                    }
                    "s_lshl_b64" | "s_lshr_b64" | "s_ashr_i64" => {
                        let (lo_next, hi_next) = match &inst.fields {
                            Fields::Sop { src, .. } if src.len() == 2 => {
                                let (lo, hi) = read_op_pair(&state, inst, src[0]);
                                let sh = read_op_u32(&state, inst, src[1]);
                                match (lo, hi, sh) {
                                    (ScalarConstVal::Top, _, _)
                                    | (_, ScalarConstVal::Top, _)
                                    | (_, _, ScalarConstVal::Top) => {
                                        (ScalarConstVal::Top, ScalarConstVal::Top)
                                    }
                                    (
                                        ScalarConstVal::Const(l),
                                        ScalarConstVal::Const(h),
                                        ScalarConstVal::Const(b),
                                    ) => {
                                        let val = (u64::from(h) << 32) | u64::from(l);
                                        let amt = b & 63;
                                        let res = match name {
                                            "s_lshl_b64" => val.wrapping_shl(amt),
                                            "s_lshr_b64" => val.wrapping_shr(amt),
                                            _ => ((val as i64).wrapping_shr(amt)) as u64,
                                        };
                                        (
                                            ScalarConstVal::Const(res as u32),
                                            ScalarConstVal::Const((res >> 32) as u32),
                                        )
                                    }
                                    _ => (ScalarConstVal::Bottom, ScalarConstVal::Bottom),
                                }
                            }
                            _ => (ScalarConstVal::Bottom, ScalarConstVal::Bottom),
                        };
                        changed |= update_pair(&mut state, inst, lo_next, hi_next);
                        changed |= invalidate_scc(inst, &mut scc_zero);
                    }
                    "s_bitset0_b64" | "s_bitset1_b64" => {
                        let (lo_next, hi_next) = match &inst.fields {
                            Fields::Sop {
                                dst: Some(dst),
                                src,
                                ..
                            } if src.len() == 1 => {
                                let (lo_old, hi_old) = read_op_pair(&state, inst, *dst);
                                let bit = read_op_u32(&state, inst, src[0]);
                                let apply = |old, b: u32| match old {
                                    ScalarConstVal::Top => ScalarConstVal::Top,
                                    ScalarConstVal::Const(x) => {
                                        let mask = 1u32 << b;
                                        let res = if name == "s_bitset1_b64" {
                                            x | mask
                                        } else {
                                            x & !mask
                                        };
                                        ScalarConstVal::Const(res)
                                    }
                                    _ => ScalarConstVal::Bottom,
                                };
                                match bit {
                                    ScalarConstVal::Top => {
                                        (ScalarConstVal::Top, ScalarConstVal::Top)
                                    }
                                    ScalarConstVal::Const(b) => {
                                        let b = b & 63;
                                        if b < 32 {
                                            (apply(lo_old, b), hi_old)
                                        } else {
                                            (lo_old, apply(hi_old, b - 32))
                                        }
                                    }
                                    _ => (ScalarConstVal::Bottom, ScalarConstVal::Bottom),
                                }
                            }
                            _ => (ScalarConstVal::Bottom, ScalarConstVal::Bottom),
                        };
                        changed |= update_pair(&mut state, inst, lo_next, hi_next);
                        changed |= invalidate_scc(inst, &mut scc_zero);
                    }
                    "s_lshl_b32" | "s_lshr_b32" | "s_ashr_i32" | "s_lshl1_add_u32"
                    | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" | "s_andn2_b32"
                    | "s_orn2_b32" | "s_nand_b32" | "s_nor_b32" | "s_xnor_b32" | "s_bfm_b32"
                    | "s_bfe_u32" | "s_bfe_i32" | "s_pack_ll_b32_b16" | "s_pack_lh_b32_b16"
                    | "s_pack_hh_b32_b16" | "s_mul_i32" | "s_mul_hi_u32" | "s_mul_hi_i32"
                    | "s_cselect_b32" => {
                        if let Some((_, dst_val)) =
                            inst.writes.iter().find(|&&(r, _)| matches!(r, Reg::S(_)))
                        {
                            let next = match &inst.fields {
                                Fields::Sop { src, .. } if src.len() == 2 => {
                                    let a = read_op_u32(&state, inst, src[0]);
                                    let b = read_op_u32(&state, inst, src[1]);
                                    match (a, b) {
                                        (ScalarConstVal::Top, _) | (_, ScalarConstVal::Top) => {
                                            ScalarConstVal::Top
                                        }
                                        (ScalarConstVal::Const(x), ScalarConstVal::Const(y)) => {
                                            let res = match name {
                                                "s_lshl_b32" => Some(x.wrapping_shl(y & 31)),
                                                "s_lshr_b32" => Some(x.wrapping_shr(y & 31)),
                                                "s_ashr_i32" => {
                                                    Some(((x as i32).wrapping_shr(y & 31)) as u32)
                                                }
                                                "s_lshl1_add_u32" => {
                                                    Some(x.wrapping_shl(1).wrapping_add(y))
                                                }
                                                "s_lshl2_add_u32" => {
                                                    Some(x.wrapping_shl(2).wrapping_add(y))
                                                }
                                                "s_lshl3_add_u32" => {
                                                    Some(x.wrapping_shl(3).wrapping_add(y))
                                                }
                                                "s_lshl4_add_u32" => {
                                                    Some(x.wrapping_shl(4).wrapping_add(y))
                                                }
                                                "s_bfm_b32" => Some(fold_s_bfm_b32(x, y)),
                                                "s_bfe_u32" => Some(fold_s_bfe(x, y, false)),
                                                "s_bfe_i32" => Some(fold_s_bfe(x, y, true)),
                                                "s_pack_ll_b32_b16" => {
                                                    Some((x & 0xFFFF) | ((y & 0xFFFF) << 16))
                                                }
                                                "s_pack_lh_b32_b16" => {
                                                    Some((x & 0xFFFF) | (y & 0xFFFF_0000))
                                                }
                                                "s_pack_hh_b32_b16" => {
                                                    Some((x >> 16) | (y & 0xFFFF_0000))
                                                }
                                                "s_mul_i32" => Some(x.wrapping_mul(y)),
                                                "s_mul_hi_u32" => Some(
                                                    ((u64::from(x) * u64::from(y)) >> 32) as u32,
                                                ),
                                                "s_mul_hi_i32" => Some(
                                                    ((i64::from(x as i32)
                                                        .wrapping_mul(i64::from(y as i32)))
                                                        >> 32)
                                                        as u32,
                                                ),
                                                "s_cselect_b32" => (x == y).then_some(x),
                                                _ => fold_scalar_bitwise_u32(name, x, y),
                                            };
                                            res.map_or(
                                                ScalarConstVal::Bottom,
                                                ScalarConstVal::Const,
                                            )
                                        }
                                        _ => ScalarConstVal::Bottom,
                                    }
                                }
                                _ => ScalarConstVal::Bottom,
                            };
                            changed |= update(&mut state, *dst_val, next);
                        }
                        changed |= invalidate_scc(inst, &mut scc_zero);
                    }
                    "s_getpc_b64" => {
                        let s_writes: Vec<Value> = inst
                            .writes
                            .iter()
                            .filter_map(|&(r, v)| matches!(r, Reg::S(_)).then_some(v))
                            .collect();
                        if s_writes.len() == 2 {
                            let (lo, hi) = inst
                                .machine
                                .offset
                                .checked_add(4)
                                .and_then(|pc4| u32::try_from(pc4).ok())
                                .map_or((ScalarConstVal::Bottom, ScalarConstVal::Bottom), |pc4| {
                                    (ScalarConstVal::PcRelLo(pc4), ScalarConstVal::PcRelHi)
                                });
                            changed |= update(&mut state, s_writes[0], lo);
                            changed |= update(&mut state, s_writes[1], hi);
                        }
                    }
                    "s_add_u32" | "s_add_i32" | "s_sub_u32" | "s_sub_i32" | "s_or_b32"
                    | "s_and_b32" | "s_xor_b32" => {
                        let Some((_, dst_val)) =
                            inst.writes.iter().find(|&&(r, _)| matches!(r, Reg::S(_)))
                        else {
                            continue;
                        };
                        let scc_write = inst
                            .writes
                            .iter()
                            .find(|&&(r, _)| r == Reg::Scc)
                            .map(|&(_, v)| v);
                        let (next, zero_carry) = match &inst.fields {
                            Fields::Sop { src, .. } if src.len() == 2 => {
                                let a = read_op_u32(&state, inst, src[0]);
                                let b = read_op_u32(&state, inst, src[1]);
                                match (name, a, b) {
                                    (_, ScalarConstVal::Top, _) | (_, _, ScalarConstVal::Top) => {
                                        (ScalarConstVal::Top, None)
                                    }
                                    (
                                        "s_add_u32",
                                        ScalarConstVal::Const(x),
                                        ScalarConstVal::Const(y),
                                    ) => {
                                        let (sum, carry) = x.overflowing_add(y);
                                        (ScalarConstVal::Const(sum), Some(!carry))
                                    }
                                    (
                                        "s_add_i32",
                                        ScalarConstVal::Const(x),
                                        ScalarConstVal::Const(y),
                                    ) => {
                                        // GFX10 `s_add_i32` sets SCC on signed overflow, not unsigned carry.
                                        (ScalarConstVal::Const(x.wrapping_add(y)), None)
                                    }
                                    (
                                        "s_sub_u32",
                                        ScalarConstVal::Const(x),
                                        ScalarConstVal::Const(y),
                                    ) => {
                                        let (diff, borrow) = x.overflowing_sub(y);
                                        (ScalarConstVal::Const(diff), Some(!borrow))
                                    }
                                    (
                                        "s_sub_i32",
                                        ScalarConstVal::Const(x),
                                        ScalarConstVal::Const(y),
                                    ) => {
                                        // GFX10 `s_sub_i32` sets SCC on signed overflow, not unsigned borrow.
                                        (ScalarConstVal::Const(x.wrapping_sub(y)), None)
                                    }
                                    (
                                        "s_or_b32",
                                        ScalarConstVal::Const(x),
                                        ScalarConstVal::Const(y),
                                    ) => (ScalarConstVal::Const(x | y), None),
                                    (
                                        "s_and_b32",
                                        ScalarConstVal::Const(x),
                                        ScalarConstVal::Const(y),
                                    ) => (ScalarConstVal::Const(x & y), None),
                                    (
                                        "s_xor_b32",
                                        ScalarConstVal::Const(x),
                                        ScalarConstVal::Const(y),
                                    ) => (ScalarConstVal::Const(x ^ y), None),
                                    (
                                        "s_add_u32",
                                        ScalarConstVal::PcRelLo(base),
                                        ScalarConstVal::Const(delta),
                                    )
                                    | (
                                        "s_add_u32",
                                        ScalarConstVal::Const(delta),
                                        ScalarConstVal::PcRelLo(base),
                                    ) => match base.checked_add(delta) {
                                        Some(sum) => (ScalarConstVal::PcRelLo(sum), Some(true)),
                                        None => (ScalarConstVal::Bottom, None),
                                    },
                                    (
                                        "s_add_i32",
                                        ScalarConstVal::PcRelLo(base),
                                        ScalarConstVal::Const(delta),
                                    )
                                    | (
                                        "s_add_i32",
                                        ScalarConstVal::Const(delta),
                                        ScalarConstVal::PcRelLo(base),
                                    ) => match base.checked_add(delta) {
                                        Some(sum) => (ScalarConstVal::PcRelLo(sum), None),
                                        None => (ScalarConstVal::Bottom, None),
                                    },
                                    (
                                        "s_sub_u32",
                                        ScalarConstVal::PcRelLo(base),
                                        ScalarConstVal::Const(delta),
                                    ) => match base.checked_sub(delta) {
                                        Some(diff) => (ScalarConstVal::PcRelLo(diff), Some(true)),
                                        None => (ScalarConstVal::Bottom, None),
                                    },
                                    (
                                        "s_sub_i32",
                                        ScalarConstVal::PcRelLo(base),
                                        ScalarConstVal::Const(delta),
                                    ) => match base.checked_sub(delta) {
                                        Some(diff) => (ScalarConstVal::PcRelLo(diff), None),
                                        None => (ScalarConstVal::Bottom, None),
                                    },
                                    _ => (ScalarConstVal::Bottom, None),
                                }
                            }
                            _ => (ScalarConstVal::Bottom, None),
                        };
                        changed |= update(&mut state, *dst_val, next);
                        if let Some(scc_v) = scc_write {
                            match zero_carry {
                                Some(is_zero) => {
                                    if scc_zero.get(&scc_v).copied() != Some(is_zero) {
                                        scc_zero.insert(scc_v, is_zero);
                                        changed = true;
                                    }
                                }
                                None => {
                                    if scc_zero.remove(&scc_v).is_some() {
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                    "s_addc_u32" | "s_subb_u32" => {
                        let Some((_, dst_val)) =
                            inst.writes.iter().find(|&&(r, _)| matches!(r, Reg::S(_)))
                        else {
                            continue;
                        };
                        let carry_is_zero = inst
                            .read(Reg::Scc)
                            .and_then(|v| scc_zero.get(&v).copied())
                            .unwrap_or(false);
                        let next = match &inst.fields {
                            Fields::Sop { src, .. } if src.len() == 2 && carry_is_zero => {
                                let a = read_op_u32(&state, inst, src[0]);
                                let b = read_op_u32(&state, inst, src[1]);
                                match (name, a, b) {
                                    (
                                        "s_addc_u32",
                                        ScalarConstVal::PcRelHi,
                                        ScalarConstVal::Const(0),
                                    )
                                    | (
                                        "s_addc_u32",
                                        ScalarConstVal::Const(0),
                                        ScalarConstVal::PcRelHi,
                                    )
                                    | (
                                        "s_subb_u32",
                                        ScalarConstVal::PcRelHi,
                                        ScalarConstVal::Const(0),
                                    ) => ScalarConstVal::PcRelHi,
                                    (_, ScalarConstVal::Top, _) | (_, _, ScalarConstVal::Top) => {
                                        ScalarConstVal::Top
                                    }
                                    _ => ScalarConstVal::Bottom,
                                }
                            }
                            _ => ScalarConstVal::Bottom,
                        };
                        changed |= update(&mut state, *dst_val, next);
                    }
                    "s_load_dword" | "s_load_dwordx2" | "s_load_dwordx4" => {
                        let dwords = match name {
                            "s_load_dword" => 1usize,
                            "s_load_dwordx2" => 2usize,
                            _ => 4usize,
                        };
                        let s_writes: Vec<Value> = inst
                            .writes
                            .iter()
                            .filter_map(|&(r, v)| matches!(r, Reg::S(_)).then_some(v))
                            .collect();
                        let loaded = (|| -> Option<Vec<u32>> {
                            if s_writes.len() != dwords {
                                return None;
                            }
                            let Fields::Smem {
                                base:
                                    Operand::Scalar {
                                        code: base_code,
                                        dwords: 2,
                                    },
                                offset,
                                soffset,
                                ..
                            } = inst.fields
                            else {
                                return None;
                            };
                            let lo_val = read_val(&state, inst.read(Reg::S(base_code))?);
                            let hi_val =
                                read_val(&state, inst.read(Reg::S(base_code.checked_add(1)?))?);
                            let (ScalarConstVal::PcRelLo(base_addr), ScalarConstVal::PcRelHi) =
                                (lo_val, hi_val)
                            else {
                                return None;
                            };
                            let soff = match read_op_u32(&state, inst, soffset) {
                                ScalarConstVal::Const(v) => v,
                                _ => return None,
                            };
                            let addr_i64 =
                                i64::from(base_addr) + i64::from(soff) + i64::from(offset);
                            if addr_i64 < 0 {
                                return None;
                            }
                            let addr = usize::try_from(addr_i64).ok()?;
                            let byte_len = dwords.checked_mul(4)?;
                            let end = addr.checked_add(byte_len)?;
                            if addr % 4 != 0 || end > program.code.len() {
                                return None;
                            }
                            // Only fold verified non-code `.rodata` bytes after/outside decoded code.
                            if program
                                .code_intervals
                                .iter()
                                .any(|&(cs, ce)| addr < ce && cs < end)
                            {
                                return None;
                            }
                            let mut words = Vec::with_capacity(dwords);
                            for i in 0..dwords {
                                let off = addr + i * 4;
                                words.push(u32::from_le_bytes([
                                    program.code[off],
                                    program.code[off + 1],
                                    program.code[off + 2],
                                    program.code[off + 3],
                                ]));
                            }
                            Some(words)
                        })();
                        match loaded {
                            Some(words) => {
                                for (v, w) in s_writes.into_iter().zip(words) {
                                    changed |= update(&mut state, v, ScalarConstVal::Const(w));
                                }
                            }
                            None => {
                                for v in s_writes {
                                    changed |= update(&mut state, v, ScalarConstVal::Bottom);
                                }
                            }
                        }
                    }
                    _ => {
                        for &(reg, val) in &inst.writes {
                            if matches!(reg, Reg::S(_)) {
                                changed |= update(&mut state, val, ScalarConstVal::Bottom);
                            } else if reg == Reg::Scc {
                                scc_zero.remove(&val);
                            }
                        }
                    }
                }
            }
        }
        if !changed {
            converged = true;
            break;
        }
    }
    if !converged {
        // Fail closed when the bounded fixpoint loop did not converge so no
        // non-monotone transfer can leave a stale `Const` or `PcRelHi`.
        return Ok((Vec::new(), Vec::new()));
    }

    let mut dedup: HashMap<InlineStaticSampler, u32> = HashMap::new();
    let mut inline_samplers: Vec<InlineStaticSampler> = Vec::new();
    let mut sites: Vec<StaticSamplerSite> = Vec::new();

    for (block_idx, block) in program.blocks.iter().enumerate() {
        for (inst_idx, inst) in block.insts.iter().enumerate() {
            let Some(is_compare) = parse_inline_sampler_mimg(inst.name()) else {
                continue;
            };
            let Fields::Image {
                sampler: Some(Operand::Scalar { code, dwords: 4 }),
                ..
            } = inst.fields
            else {
                continue;
            };
            let mut words = [0u32; 4];
            let mut all_const = true;
            for (i, word_slot) in words.iter_mut().enumerate() {
                let Some(reg_code) = code.checked_add(i as u8) else {
                    all_const = false;
                    break;
                };
                let Some(val) = inst.read(Reg::S(reg_code)) else {
                    all_const = false;
                    break;
                };
                match read_val(&state, val) {
                    ScalarConstVal::Const(w) => *word_slot = w,
                    _ => {
                        all_const = false;
                        break;
                    }
                }
            }
            if !all_const {
                continue;
            }
            let key = InlineStaticSampler { words, is_compare };
            let index = if let Some(&existing) = dedup.get(&key) {
                existing
            } else {
                let offset_idx = u32::try_from(inline_samplers.len()).map_err(|_| {
                    ShaderBridgeError::Unsupported("NOBC FSSM inline static sampler overflow")
                })?;
                let index =
                    base_offset
                        .checked_add(offset_idx)
                        .ok_or(ShaderBridgeError::Unsupported(
                            "NOBC FSSM inline static sampler index overflow",
                        ))?;
                dedup.insert(key, index);
                inline_samplers.push(key);
                index
            };
            sites.push(StaticSamplerSite {
                block: block_idx,
                inst: inst_idx,
                index,
                count: 0,
            });
        }
    }

    if !sites.is_empty() {
        let len_u32 = u32::try_from(inline_samplers.len()).map_err(|_| {
            ShaderBridgeError::Unsupported("NOBC FSSM inline static sampler overflow")
        })?;
        let total_count =
            base_offset
                .checked_add(len_u32)
                .ok_or(ShaderBridgeError::Unsupported(
                    "NOBC FSSM inline static sampler count overflow",
                ))?;
        for site in &mut sites {
            site.count = total_count;
        }
    }

    Ok((inline_samplers, sites))
}

fn root_block_from_nyrs(rs: &NyrsRootSignature) -> Result<RootBlock, ShaderBridgeError> {
    let mut shapes = Vec::with_capacity(rs.parameters.len());
    for param in &rs.parameters {
        let shape = match param {
            RootParamMeta::Constants { dword_count, .. } => {
                if *dword_count == 0 {
                    return Err(ShaderBridgeError::Unsupported(
                        "NOBC FSSM user SGPR binding layout unavailable: empty root constants",
                    ));
                }
                RootShape::Constants(*dword_count)
            }
            RootParamMeta::Cbv { .. } | RootParamMeta::Srv { .. } | RootParamMeta::Uav { .. } => {
                RootShape::Descriptor
            }
            RootParamMeta::Table { ranges, .. } => {
                if ranges.is_empty() || ranges.iter().any(|r| r.count == 0) {
                    return Err(ShaderBridgeError::Unsupported(
                        "NOBC FSSM user SGPR binding layout unavailable: empty descriptor table",
                    ));
                }
                ranges
                    .iter()
                    .try_fold(0u32, |acc, r| acc.checked_add(r.count))
                    .ok_or(ShaderBridgeError::Unsupported(
                        "NOBC FSSM user SGPR binding layout unavailable: descriptor table count overflow",
                    ))?;
                RootShape::Table(1)
            }
            RootParamMeta::ResourceHeap => RootShape::Heap(HeapKind::Resource),
            RootParamMeta::SamplerHeap => RootShape::Heap(HeapKind::Sampler),
        };
        shapes.push(shape);
    }
    Ok(RootBlock::layout(&shapes, !rs.static_samplers.is_empty())?)
}

fn resolve_heap_param(
    rs: &NyrsRootSignature,
    hint_param: u8,
    is_resource_heap: bool,
) -> Option<usize> {
    let matches_kind = |p: &RootParamMeta| -> bool {
        if is_resource_heap {
            matches!(p, RootParamMeta::ResourceHeap)
        } else {
            matches!(p, RootParamMeta::SamplerHeap)
        }
    };
    if rs
        .parameters
        .get(hint_param as usize)
        .is_some_and(matches_kind)
    {
        return Some(hint_param as usize);
    }
    let mut found = None;
    for (i, param) in rs.parameters.iter().enumerate() {
        if matches_kind(param) {
            if found.is_some() {
                return None;
            }
            found = Some(i);
        }
    }
    found
}

fn build_root_layout_and_bindings(
    real_sgpr_reads: &BTreeSet<u8>,
    user_data: &[FssmUserDataEntry],
    table1: &[FssmTable1Entry],
    root_sig: Option<&NyrsRootSignature>,
    diag_ctx: &FssmSgprDiagCtx<'_>,
) -> Result<(RootBlock, Vec<(u8, SgprBinding)>), ShaderBridgeError> {
    if real_sgpr_reads.is_empty() {
        let root_block = match root_sig {
            Some(rs) => root_block_from_nyrs(rs)?,
            None => RootBlock::layout(&[], false)?,
        };
        return Ok((root_block, Vec::new()));
    }
    if !table1.is_empty() {
        return build_root_layout_and_bindings_table1(real_sgpr_reads, table1, root_sig, diag_ctx);
    }
    if user_data.is_empty() {
        if crate::trace::d3d12_trace_enabled() && !SGPR_DIAG_DEDUPER.is_full(Some(diag_ctx.stage)) {
            let uncovered: Vec<u8> = real_sgpr_reads.iter().copied().collect();
            maybe_emit_fssm_sgpr_diag(
                diag_ctx,
                "missing_user_data",
                &uncovered,
                real_sgpr_reads,
                user_data,
                root_sig,
            );
        }
        return Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM user SGPR binding layout unavailable: missing user-data table",
        ));
    }

    let mut covered = [false; FIRST_SPECIAL_SGPR as usize];
    for entry in user_data {
        let end = entry.sgpr_start + entry.dword_count;
        for sgpr in entry.sgpr_start..end {
            covered[sgpr as usize] = true;
        }
    }
    if real_sgpr_reads.iter().any(|&sgpr| !covered[sgpr as usize]) {
        if crate::trace::d3d12_trace_enabled() && !SGPR_DIAG_DEDUPER.is_full(Some(diag_ctx.stage)) {
            let uncovered: Vec<u8> = real_sgpr_reads
                .iter()
                .copied()
                .filter(|&sgpr| !covered[sgpr as usize])
                .collect();
            maybe_emit_fssm_sgpr_diag(
                diag_ctx,
                "uncovered_sgpr",
                &uncovered,
                real_sgpr_reads,
                user_data,
                root_sig,
            );
        }
        return Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM user SGPR binding layout unavailable: uncovered SGPR read",
        ));
    }

    let entry_is_read = |entry: &FssmUserDataEntry| -> bool {
        let end = entry.sgpr_start + entry.dword_count;
        (entry.sgpr_start..end).any(|sgpr| real_sgpr_reads.contains(&(sgpr as u8)))
    };

    if let Some(rs) = root_sig {
        let root_block = root_block_from_nyrs(rs)?;
        let mut bindings = Vec::new();
        for entry in user_data {
            if !entry_is_read(entry) {
                continue;
            }
            let Some(param) = rs.parameters.get(entry.param_index as usize) else {
                maybe_emit_fssm_sgpr_diag(
                    diag_ctx,
                    "param_oob",
                    &[],
                    real_sgpr_reads,
                    user_data,
                    root_sig,
                );
                return Err(ShaderBridgeError::Unsupported(
                    "NOBC FSSM user SGPR binding layout unavailable: param_index out of bounds",
                ));
            };
            let field = entry.param_index as usize;
            match param {
                RootParamMeta::Constants { dword_count, .. }
                    if entry
                        .root_dword_offset
                        .checked_add(entry.dword_count)
                        .is_some_and(|end| end <= *dword_count) =>
                {
                    for i in 0..entry.dword_count {
                        bindings.push((
                            (entry.sgpr_start + i) as u8,
                            SgprBinding::Constant {
                                field,
                                dword: entry.root_dword_offset + i,
                            },
                        ));
                    }
                }
                RootParamMeta::Cbv { .. }
                | RootParamMeta::Srv { .. }
                | RootParamMeta::Uav { .. }
                    if entry.root_dword_offset == 0
                        && (entry.dword_count == 2 || entry.dword_count == 4) =>
                {
                    for i in 0..entry.dword_count {
                        bindings.push((
                            (entry.sgpr_start + i) as u8,
                            SgprBinding::Descriptor { field, dword: i },
                        ));
                    }
                }
                RootParamMeta::Table { ranges, .. }
                    if !ranges.is_empty()
                        && entry.dword_count == 1
                        && entry.root_dword_offset == 0 =>
                {
                    bindings.push((
                        entry.sgpr_start as u8,
                        SgprBinding::TablePtr32 { field, range: 0 },
                    ));
                }
                RootParamMeta::Table { ranges, .. }
                    if !ranges.is_empty()
                        && entry.dword_count == 2
                        && entry.root_dword_offset == 0 =>
                {
                    bindings.push((
                        entry.sgpr_start as u8,
                        SgprBinding::TableLo { field, range: 0 },
                    ));
                    bindings.push((
                        (entry.sgpr_start + 1) as u8,
                        SgprBinding::TableHi { field, range: 0 },
                    ));
                }
                RootParamMeta::ResourceHeap | RootParamMeta::SamplerHeap
                    if entry.root_dword_offset == 0 && entry.dword_count == 1 =>
                {
                    bindings.push((
                        entry.sgpr_start as u8,
                        SgprBinding::Heap(HeapBinding::Ptr32 { field }),
                    ));
                }
                RootParamMeta::ResourceHeap | RootParamMeta::SamplerHeap
                    if entry.root_dword_offset == 0 && entry.dword_count == 2 =>
                {
                    bindings.push((
                        entry.sgpr_start as u8,
                        SgprBinding::Heap(HeapBinding::Lo { field }),
                    ));
                    bindings.push((
                        (entry.sgpr_start + 1) as u8,
                        SgprBinding::Heap(HeapBinding::Hi { field }),
                    ));
                }
                _ => {
                    maybe_emit_fssm_sgpr_diag(
                        diag_ctx,
                        "unsupported_shape",
                        &[],
                        real_sgpr_reads,
                        user_data,
                        root_sig,
                    );
                    return Err(ShaderBridgeError::Unsupported(
                        "NOBC FSSM user SGPR binding layout unavailable: unsupported parameter entry shape",
                    ));
                }
            }
        }
        Ok((root_block, bindings))
    } else {
        // Offline scanner fallback when no `NyrsRootSignature` is supplied:
        // synthesize one push-constant field per referenced user-data entry so
        // distinct `param_index` values never collide on `root_dword_offset`.
        // Runtime callers supply `root_sig = Some(..)` to recover typed
        // descriptor/table/heap shapes.
        let mut shapes = Vec::new();
        let mut bindings = Vec::new();
        for entry in user_data {
            if !entry_is_read(entry) {
                continue;
            }
            let field = shapes.len();
            shapes.push(RootShape::Constants(entry.dword_count));
            for i in 0..entry.dword_count {
                bindings.push((
                    (entry.sgpr_start + i) as u8,
                    SgprBinding::Constant { field, dword: i },
                ));
            }
        }
        let root_block = RootBlock::layout(&shapes, false)?;
        Ok((root_block, bindings))
    }
}

fn build_root_layout_and_bindings_table1(
    real_sgpr_reads: &BTreeSet<u8>,
    table1: &[FssmTable1Entry],
    root_sig: Option<&NyrsRootSignature>,
    diag_ctx: &FssmSgprDiagCtx<'_>,
) -> Result<(RootBlock, Vec<(u8, SgprBinding)>), ShaderBridgeError> {
    let mut covered = [false; FIRST_SPECIAL_SGPR as usize];
    let mut any_sgpr_entry = false;
    for &entry in table1 {
        if let Some((sgpr_start, dword_count)) = entry.sgpr_span() {
            any_sgpr_entry = true;
            let start = u32::from(sgpr_start);
            for sgpr in start..(start + dword_count) {
                covered[sgpr as usize] = true;
            }
        }
    }
    if !any_sgpr_entry {
        if crate::trace::d3d12_trace_enabled() && !SGPR_DIAG_DEDUPER.is_full(Some(diag_ctx.stage)) {
            let uncovered: Vec<u8> = real_sgpr_reads.iter().copied().collect();
            maybe_emit_fssm_sgpr_diag(
                diag_ctx,
                "missing_user_data",
                &uncovered,
                real_sgpr_reads,
                &[],
                root_sig,
            );
        }
        return Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM user SGPR binding layout unavailable: missing user-data table",
        ));
    }
    if real_sgpr_reads.iter().any(|&sgpr| !covered[sgpr as usize]) {
        if crate::trace::d3d12_trace_enabled() && !SGPR_DIAG_DEDUPER.is_full(Some(diag_ctx.stage)) {
            let uncovered: Vec<u8> = real_sgpr_reads
                .iter()
                .copied()
                .filter(|&sgpr| !covered[sgpr as usize])
                .collect();
            maybe_emit_fssm_sgpr_diag(
                diag_ctx,
                "uncovered_sgpr",
                &uncovered,
                real_sgpr_reads,
                &[],
                root_sig,
            );
        }
        return Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM user SGPR binding layout unavailable: uncovered SGPR read",
        ));
    }

    let entry_is_read = |entry: FssmTable1Entry| -> bool {
        let Some((sgpr_start, dword_count)) = entry.sgpr_span() else {
            return false;
        };
        let start = u32::from(sgpr_start);
        (start..(start + dword_count)).any(|sgpr| real_sgpr_reads.contains(&(sgpr as u8)))
    };

    if let Some(rs) = root_sig {
        let root_block = root_block_from_nyrs(rs)?;
        let mut bindings = Vec::new();
        for &entry in table1 {
            if !entry_is_read(entry) {
                continue;
            }
            match entry {
                FssmTable1Entry::StaticSampler { .. } => {}
                FssmTable1Entry::Constants {
                    root_dword_offset,
                    dword_count,
                    param_index,
                    sgpr_start,
                } => {
                    let Some(param) = rs.parameters.get(param_index as usize) else {
                        maybe_emit_fssm_sgpr_diag(
                            diag_ctx,
                            "param_oob",
                            &[],
                            real_sgpr_reads,
                            &[],
                            root_sig,
                        );
                        return Err(ShaderBridgeError::Unsupported(
                            "NOBC FSSM user SGPR binding layout unavailable: param_index out of bounds",
                        ));
                    };
                    let RootParamMeta::Constants {
                        dword_count: rs_dwords,
                        ..
                    } = param
                    else {
                        maybe_emit_fssm_sgpr_diag(
                            diag_ctx,
                            "unsupported_shape",
                            &[],
                            real_sgpr_reads,
                            &[],
                            root_sig,
                        );
                        return Err(ShaderBridgeError::Unsupported(
                            "NOBC FSSM user SGPR binding layout unavailable: unsupported parameter entry shape",
                        ));
                    };
                    if !root_dword_offset
                        .checked_add(dword_count)
                        .is_some_and(|end| end <= *rs_dwords)
                    {
                        maybe_emit_fssm_sgpr_diag(
                            diag_ctx,
                            "unsupported_shape",
                            &[],
                            real_sgpr_reads,
                            &[],
                            root_sig,
                        );
                        return Err(ShaderBridgeError::Unsupported(
                            "NOBC FSSM user SGPR binding layout unavailable: unsupported parameter entry shape",
                        ));
                    }
                    let field = param_index as usize;
                    for i in 0..dword_count {
                        bindings.push((
                            sgpr_start + i as u8,
                            SgprBinding::Constant {
                                field,
                                dword: root_dword_offset + i,
                            },
                        ));
                    }
                }
                FssmTable1Entry::Descriptor {
                    root_dword_offset,
                    dword_count,
                    param_index,
                    sgpr_start,
                } => {
                    let Some(param) = rs.parameters.get(param_index as usize) else {
                        maybe_emit_fssm_sgpr_diag(
                            diag_ctx,
                            "param_oob",
                            &[],
                            real_sgpr_reads,
                            &[],
                            root_sig,
                        );
                        return Err(ShaderBridgeError::Unsupported(
                            "NOBC FSSM user SGPR binding layout unavailable: param_index out of bounds",
                        ));
                    };
                    if !matches!(
                        param,
                        RootParamMeta::Cbv { .. }
                            | RootParamMeta::Srv { .. }
                            | RootParamMeta::Uav { .. }
                    ) || root_dword_offset != 0
                        || !matches!(dword_count, 2 | 4)
                    {
                        maybe_emit_fssm_sgpr_diag(
                            diag_ctx,
                            "unsupported_shape",
                            &[],
                            real_sgpr_reads,
                            &[],
                            root_sig,
                        );
                        return Err(ShaderBridgeError::Unsupported(
                            "NOBC FSSM user SGPR binding layout unavailable: unsupported parameter entry shape",
                        ));
                    }
                    let field = param_index as usize;
                    for i in 0..dword_count {
                        bindings.push((
                            sgpr_start + i as u8,
                            SgprBinding::Descriptor { field, dword: i },
                        ));
                    }
                }
                FssmTable1Entry::Table {
                    dword_count,
                    param_index,
                    sgpr_start,
                    ..
                } => {
                    let Some(param) = rs.parameters.get(param_index as usize) else {
                        maybe_emit_fssm_sgpr_diag(
                            diag_ctx,
                            "param_oob",
                            &[],
                            real_sgpr_reads,
                            &[],
                            root_sig,
                        );
                        return Err(ShaderBridgeError::Unsupported(
                            "NOBC FSSM user SGPR binding layout unavailable: param_index out of bounds",
                        ));
                    };
                    let RootParamMeta::Table { ranges, .. } = param else {
                        maybe_emit_fssm_sgpr_diag(
                            diag_ctx,
                            "unsupported_shape",
                            &[],
                            real_sgpr_reads,
                            &[],
                            root_sig,
                        );
                        return Err(ShaderBridgeError::Unsupported(
                            "NOBC FSSM user SGPR binding layout unavailable: unsupported parameter entry shape",
                        ));
                    };
                    if ranges.is_empty() {
                        maybe_emit_fssm_sgpr_diag(
                            diag_ctx,
                            "unsupported_shape",
                            &[],
                            real_sgpr_reads,
                            &[],
                            root_sig,
                        );
                        return Err(ShaderBridgeError::Unsupported(
                            "NOBC FSSM user SGPR binding layout unavailable: empty descriptor table",
                        ));
                    }
                    let all_samplers = ranges
                        .iter()
                        .all(|r| matches!(r.kind, DescriptorKind::Sampler));
                    let no_samplers = ranges
                        .iter()
                        .all(|r| !matches!(r.kind, DescriptorKind::Sampler));
                    if !all_samplers && !no_samplers {
                        maybe_emit_fssm_sgpr_diag(
                            diag_ctx,
                            "mixed_table_heap_kinds",
                            &[],
                            real_sgpr_reads,
                            &[],
                            root_sig,
                        );
                        return Err(ShaderBridgeError::Unsupported(
                            "NOBC FSSM Table 1 mixed descriptor-table heap kinds unsupported",
                        ));
                    }
                    // Architectural invariant: D3D12 lays out all ranges of a single
                    // `DescriptorTable` parameter contiguously in one heap starting at
                    // `start_slot` (`cmdlist.rs::record_root_table`). `VkHost::set_table_now`
                    // writes `range[0]`'s base address as the unclamped contiguous heap BDA
                    // (`heap_bda + start_slot * stride`), hardware GFX10.3 shaders receive
                    // that single contiguous base pointer in one SGPR (or SGPR pair) and
                    // index ranges `0..N` by positive byte offsets, and `nobc_fssm.rs` uses
                    // `EmitOptions::default()` (`readonly_resources: &[]`, since
                    // `emit_vertex_root_with`/`emit_fragment_root_with` supply defaults), so
                    // no per-range `ReadOnlyResource::TableRange` annotations are lost.
                    debug_assert!(EmitOptions::default().readonly_resources().is_empty());
                    let field = param_index as usize;
                    if dword_count == 1 {
                        bindings.push((sgpr_start, SgprBinding::TablePtr32 { field, range: 0 }));
                    } else {
                        bindings.push((sgpr_start, SgprBinding::TableLo { field, range: 0 }));
                        bindings.push((sgpr_start + 1, SgprBinding::TableHi { field, range: 0 }));
                    }
                }
                FssmTable1Entry::ResourceHeap {
                    dword_count,
                    hint_param,
                    sgpr_start,
                } => {
                    let Some(field) = resolve_heap_param(rs, hint_param, true) else {
                        maybe_emit_fssm_sgpr_diag(
                            diag_ctx,
                            "unsupported_shape",
                            &[],
                            real_sgpr_reads,
                            &[],
                            root_sig,
                        );
                        return Err(ShaderBridgeError::Unsupported(
                            "NOBC FSSM user SGPR binding layout unavailable: missing or ambiguous resource heap parameter",
                        ));
                    };
                    if dword_count == 1 {
                        bindings
                            .push((sgpr_start, SgprBinding::Heap(HeapBinding::Ptr32 { field })));
                    } else {
                        bindings.push((sgpr_start, SgprBinding::Heap(HeapBinding::Lo { field })));
                        bindings
                            .push((sgpr_start + 1, SgprBinding::Heap(HeapBinding::Hi { field })));
                    }
                }
                FssmTable1Entry::SamplerHeap {
                    dword_count,
                    hint_param,
                    sgpr_start,
                } => {
                    let Some(field) = resolve_heap_param(rs, hint_param, false) else {
                        maybe_emit_fssm_sgpr_diag(
                            diag_ctx,
                            "unsupported_shape",
                            &[],
                            real_sgpr_reads,
                            &[],
                            root_sig,
                        );
                        return Err(ShaderBridgeError::Unsupported(
                            "NOBC FSSM user SGPR binding layout unavailable: missing or ambiguous sampler heap parameter",
                        ));
                    };
                    if dword_count == 1 {
                        bindings
                            .push((sgpr_start, SgprBinding::Heap(HeapBinding::Ptr32 { field })));
                    } else {
                        bindings.push((sgpr_start, SgprBinding::Heap(HeapBinding::Lo { field })));
                        bindings
                            .push((sgpr_start + 1, SgprBinding::Heap(HeapBinding::Hi { field })));
                    }
                }
            }
        }
        Ok((root_block, bindings))
    } else {
        let mut shapes = Vec::new();
        let mut bindings = Vec::new();
        for &entry in table1 {
            if !entry_is_read(entry) {
                continue;
            }
            match entry {
                FssmTable1Entry::Descriptor {
                    dword_count,
                    sgpr_start,
                    ..
                } => {
                    let field = shapes.len();
                    shapes.push(RootShape::Descriptor);
                    for i in 0..dword_count {
                        bindings.push((
                            sgpr_start + i as u8,
                            SgprBinding::Descriptor { field, dword: i },
                        ));
                    }
                }
                _ => {
                    let Some((sgpr_start, dword_count)) = entry.sgpr_span() else {
                        continue;
                    };
                    let field = shapes.len();
                    shapes.push(RootShape::Constants(dword_count));
                    for i in 0..dword_count {
                        bindings.push((
                            sgpr_start + i as u8,
                            SgprBinding::Constant { field, dword: i },
                        ));
                    }
                }
            }
        }
        let root_block = RootBlock::layout(&shapes, false)?;
        Ok((root_block, bindings))
    }
}

fn validate_stage_exports(
    program: &ir::Program,
    stage: ShaderStage,
) -> Result<(), ShaderBridgeError> {
    for block in &program.blocks {
        for inst in &block.insts {
            if inst.name() != "exp" {
                continue;
            }
            if let Fields::Exp { target, .. } = inst.fields {
                let valid = match stage {
                    // Under `ParamWidths::default()`, `gfx10-spv` accepts `pos0` (12)
                    // and `param0..31` (32..=63); reject `null` (9) and aux `pos1..3` (13..=15)
                    // here rather than leaking an opaque emitter error.
                    ShaderStage::Vertex => target == 12 || (32..=63).contains(&target),
                    ShaderStage::Fragment => (0..=9).contains(&target),
                    _ => false,
                };
                if !valid {
                    return Err(ShaderBridgeError::Unsupported(
                        "NOBC FSSM unsupported exp target for stage",
                    ));
                }
            }
        }
    }
    Ok(())
}

fn derive_stage_inputs(
    program: &ir::Program,
    container: &DxbcContainer<'_>,
    stage: ShaderStage,
    real_vgpr_reads: &BTreeSet<u8>,
    real_sgpr_reads: &BTreeSet<u8>,
    compute_meta: Option<FssmComputeMeta>,
    unpacked: &UnpackedFssm,
) -> Result<Vec<(Value, Input)>, ShaderBridgeError> {
    let mut io_inputs = Vec::new();
    let find_input = |reg: Reg| -> Option<Value> {
        program
            .inputs
            .iter()
            .find(|(r, _)| *r == reg)
            .map(|(_, v)| *v)
    };

    match stage {
        ShaderStage::Vertex => {
            let mut vgpr_map: HashMap<u8, Input> = HashMap::new();
            vgpr_map.insert(0, Input::VertexId);
            vgpr_map.insert(3, Input::InstanceId);
            for el in &container.inputs {
                if el.system_value_type != 0
                    || matches!(
                        el.semantic_name.to_ascii_uppercase().as_str(),
                        "SV_VERTEXID" | "SV_INSTANCEID" | "SV_PRIMITIVEID"
                    )
                {
                    continue;
                }
                let mask = el.mask & 0xF;
                if el.register > 62 || mask == 0 {
                    maybe_emit_fssm_vgpr_diag(
                        stage,
                        "vertex_isg_invalid",
                        real_vgpr_reads,
                        &container.inputs,
                        unpacked,
                    );
                    return Err(ShaderBridgeError::Unsupported(
                        "NOBC FSSM vertex ISG1 attribute register or mask invalid",
                    ));
                }
                let row = el.register as u8;
                for ch in 0u8..4 {
                    if (mask & (1 << ch)) == 0 {
                        continue;
                    }
                    let vgpr = 4u8 + row * 4 + ch;
                    if vgpr_map
                        .insert(vgpr, Input::Attribute { row, channel: ch })
                        .is_some()
                    {
                        maybe_emit_fssm_vgpr_diag(
                            stage,
                            "vertex_isg_duplicate",
                            real_vgpr_reads,
                            &container.inputs,
                            unpacked,
                        );
                        return Err(ShaderBridgeError::Unsupported(
                            "NOBC FSSM vertex ISG1 attribute VGPR collision",
                        ));
                    }
                }
            }
            for &reg in real_vgpr_reads {
                let Some(&input) = vgpr_map.get(&reg) else {
                    maybe_emit_fssm_vgpr_diag(
                        stage,
                        "vertex_vgpr_unmapped",
                        real_vgpr_reads,
                        &container.inputs,
                        unpacked,
                    );
                    return Err(ShaderBridgeError::Unsupported(
                        "NOBC FSSM vertex VGPR input mapping unavailable",
                    ));
                };
                if let Some(val) = find_input(Reg::V(reg)) {
                    io_inputs.push((val, input));
                }
            }
        }
        ShaderStage::Fragment => {
            let mut bary_i = BTreeSet::new();
            let mut bary_j = BTreeSet::new();
            for block in &program.blocks {
                for inst in &block.insts {
                    let name = inst.name();
                    if let Fields::Vintrp {
                        src: Operand::Vector { reg, .. },
                        ..
                    } = inst.fields
                    {
                        match name {
                            "v_interp_p1_f32" | "v_interp_p1ll_f16" | "v_interp_p1lv_f16" => {
                                bary_i.insert(reg);
                            }
                            "v_interp_p2_f32" | "v_interp_p2_f16" => {
                                bary_j.insert(reg);
                            }
                            _ => {}
                        }
                    }
                }
            }
            if bary_i.len() > 1 || bary_j.len() > 1 {
                return Err(ShaderBridgeError::Unsupported(
                    "NOBC FSSM multiple barycentric pairs require SPI_PS_INPUT_ADDR",
                ));
            }
            // Stage 1 assumption: without decoded `SPI_PS_INPUT_ADDR` metadata from
            // `FSSM`, a single observed `(i, j)` barycentric register pair is assumed
            // to be `PerspectiveCenter`. Multi-pair shaders fail closed above.
            let mut mapped_vgprs: HashMap<u8, Input> = HashMap::new();
            if let Some(&i_reg) = bary_i.iter().next() {
                mapped_vgprs.insert(
                    i_reg,
                    Input::Barycentric {
                        kind: Barycentric::PerspectiveCenter,
                        index: 0,
                    },
                );
            }
            if let Some(&j_reg) = bary_j.iter().next() {
                mapped_vgprs.insert(
                    j_reg,
                    Input::Barycentric {
                        kind: Barycentric::PerspectiveCenter,
                        index: 1,
                    },
                );
            }

            let has_unmapped = real_vgpr_reads
                .iter()
                .any(|r| !mapped_vgprs.contains_key(r));
            if has_unmapped {
                let mut sv_position: Option<&DxbcSignatureElement> = None;
                for el in &container.inputs {
                    let is_sv_prefix = el
                        .semantic_name
                        .get(..3)
                        .is_some_and(|p| p.eq_ignore_ascii_case("SV_"));
                    let is_sv = el.system_value_type != 0 || is_sv_prefix;
                    if !is_sv {
                        continue;
                    }
                    let is_pos = el.system_value_type == 1
                        || el.semantic_name.eq_ignore_ascii_case("SV_POSITION");
                    if !is_pos {
                        if el.read_write_mask == 0 {
                            continue;
                        }
                        maybe_emit_fssm_vgpr_diag(
                            stage,
                            "fragment_sv_unsupported",
                            real_vgpr_reads,
                            &container.inputs,
                            unpacked,
                        );
                        return Err(ShaderBridgeError::Unsupported(
                            "NOBC FSSM fragment system value input unsupported",
                        ));
                    }
                    if sv_position.is_some() {
                        maybe_emit_fssm_vgpr_diag(
                            stage,
                            "fragment_sv_duplicate",
                            real_vgpr_reads,
                            &container.inputs,
                            unpacked,
                        );
                        return Err(ShaderBridgeError::Unsupported(
                            "NOBC FSSM fragment duplicate SV_Position input",
                        ));
                    }
                    sv_position = Some(el);
                }

                if let Some(el) = sv_position {
                    // Prefer `read_write_mask` (components actually read in ISG1/ISGN)
                    // when non-zero; fall back to `mask` only when `read_write_mask == 0`
                    // so minimal synthetic signatures still work.
                    let pos_mask = if el.read_write_mask != 0 {
                        el.read_write_mask & 0xF
                    } else {
                        el.mask & 0xF
                    };
                    let bary_ok = bary_i.iter().all(|&r| r == 0) && bary_j.iter().all(|&r| r == 1);
                    if !bary_ok {
                        maybe_emit_fssm_vgpr_diag(
                            stage,
                            "fragment_bary_unexpected",
                            real_vgpr_reads,
                            &container.inputs,
                            unpacked,
                        );
                        return Err(ShaderBridgeError::Unsupported(
                            "NOBC FSSM fragment barycentric VGPR layout unexpected",
                        ));
                    }
                    // RDNA2 SPI_PS_INPUT_ADDR places Position(0..=3) immediately after
                    // the 2-VGPR PerspectiveCenter barycentric pair (v0, v1). Even when
                    // no `v_interp_p1`/`p2` barycentrics are present, `SPI_PS_INPUT_ENA`
                    // still reserves `(v0, v1)` for `PERSP_CENTER`, placing `SV_Position`
                    // at `v2..` when `(v0, v1)` are unread and `v2` is read.
                    let mut next_vgpr = if mapped_vgprs.is_empty() {
                        if !real_vgpr_reads.contains(&0)
                            && !real_vgpr_reads.contains(&1)
                            && real_vgpr_reads.contains(&2)
                        {
                            2u8
                        } else {
                            0u8
                        }
                    } else {
                        2u8
                    };
                    for ch in 0u8..4 {
                        if (pos_mask & (1 << ch)) != 0 {
                            mapped_vgprs.insert(next_vgpr, Input::Position(ch));
                            next_vgpr += 1;
                        }
                    }
                }
            }

            let mut entry_vgprs: HashMap<Value, u8> = HashMap::new();
            for &(reg, val) in &program.inputs {
                if let Reg::V(r) = reg {
                    entry_vgprs.insert(val, r);
                }
            }

            let mut local_written_vgprs: HashSet<u8> = HashSet::new();
            let mut movrel_write_bases: Vec<((usize, usize), u8)> = Vec::new();
            let mut saw_valid_use: HashSet<Value> = HashSet::new();
            let mut has_disallowed_use: HashSet<Value> = HashSet::new();
            if has_unmapped {
                for (block_idx, block) in program.blocks.iter().enumerate() {
                    for (inst_idx, inst) in block.insts.iter().enumerate() {
                        let name = inst.name();
                        let is_movrel_write = matches!(
                            name,
                            "v_movreld_b32"
                                | "v_movrelsd_b32"
                                | "v_movrelsd_2_b32"
                                | "v_swaprel_b32"
                        );
                        if is_movrel_write
                            && let Fields::Valu(v) = &inst.fields
                            && let Some(Operand::Vector { reg: base_d, .. }) = v.dst
                        {
                            movrel_write_bases.push(((block_idx, inst_idx), base_d));
                        }
                        // Indirect `v_movreld*` / `v_swaprel_b32` writes only touch `v[base + m0]`,
                        // not unconditionally `base`; track them solely in `movrel_write_bases`.
                        if name != "v_swap_b32" && !is_movrel_write {
                            for &(wreg, _) in &inst.writes {
                                if let Reg::V(r) = wreg {
                                    local_written_vgprs.insert(r);
                                }
                            }
                        }
                    }
                }

                for (block_idx, block) in program.blocks.iter().enumerate() {
                    for phi in &block.phis {
                        for &arg in &phi.args {
                            let Some(&entry_r) = entry_vgprs.get(&arg) else {
                                continue;
                            };
                            let has_local_sibling = phi
                                .args
                                .iter()
                                .any(|&a| a != arg && !entry_vgprs.contains_key(&a));
                            if phi.reg == Reg::V(entry_r) && has_local_sibling {
                                saw_valid_use.insert(arg);
                            } else {
                                has_disallowed_use.insert(arg);
                            }
                        }
                    }
                    for (inst_idx, inst) in block.insts.iter().enumerate() {
                        let read_loc = (block_idx, inst_idx);
                        let name = inst.name();
                        let movrel_info = match (&inst.fields, name) {
                            (
                                Fields::Valu(v),
                                "v_movrels_b32" | "v_movreld_b32" | "v_movrelsd_b32"
                                | "v_movrelsd_2_b32" | "v_swaprel_b32",
                            ) => {
                                let src_base = match v.src.first() {
                                    Some(Operand::Vector { reg, .. }) => Some(*reg),
                                    _ => None,
                                };
                                let dst_base = match v.dst {
                                    Some(Operand::Vector { reg, .. }) => Some(reg),
                                    _ => None,
                                };
                                let src_is_direct = name == "v_movreld_b32";
                                let (src_idx_base, dst_idx_base) = match name {
                                    "v_movrels_b32" => (src_base, None),
                                    "v_movreld_b32" => (None, dst_base),
                                    _ => (src_base, dst_base),
                                };
                                let direct_src_range = if src_is_direct {
                                    match v.src.first() {
                                        Some(Operand::Vector { reg, dwords }) => {
                                            Some((*reg, reg.saturating_add(*dwords)))
                                        }
                                        _ => None,
                                    }
                                } else {
                                    None
                                };
                                Some((src_idx_base, dst_idx_base, direct_src_range))
                            }
                            _ => None,
                        };
                        for &(rreg, val) in &inst.reads {
                            let Some(&entry_r) = entry_vgprs.get(&val) else {
                                continue;
                            };
                            // Ignore inactive-lane preserved destination old values on
                            // non-swap, non-indexed VALU writes when the register is not
                            // also read as a source operand (matching `collect_real_source_reads`).
                            let is_inactive_lane_dst_old_val = !matches!(
                                name,
                                "v_swap_b32"
                                    | "v_movreld_b32"
                                    | "v_movrelsd_b32"
                                    | "v_movrelsd_2_b32"
                                    | "v_swaprel_b32"
                            ) && match &inst.fields {
                                Fields::Valu(v) => {
                                    let in_dst = matches!(
                                        v.dst,
                                        Some(Operand::Vector { reg: d, dwords })
                                            if rreg == Reg::V(entry_r)
                                                && entry_r >= d
                                                && entry_r < d.saturating_add(dwords)
                                    );
                                    let in_src = v.src.iter().any(|op| {
                                        matches!(
                                            *op,
                                            Operand::Vector { reg: s, dwords }
                                                if entry_r >= s && entry_r < s.saturating_add(dwords)
                                        )
                                    });
                                    in_dst && !in_src
                                }
                                _ => false,
                            };
                            if is_inactive_lane_dst_old_val {
                                continue;
                            }
                            let allowed =
                                if let Some((src_idx, dst_idx, direct_src_range)) = movrel_info {
                                    let hits_direct_src = direct_src_range
                                        .is_some_and(|(lo, hi)| entry_r >= lo && entry_r < hi);
                                    let in_src_win = src_idx.is_some_and(|b| {
                                        entry_r >= b
                                            && movrel_window_has_write(
                                                &local_written_vgprs,
                                                &movrel_write_bases,
                                                read_loc,
                                                b,
                                            )
                                    });
                                    let in_dst_win = dst_idx.is_some_and(|b| {
                                        entry_r >= b
                                            && movrel_window_has_write(
                                                &local_written_vgprs,
                                                &movrel_write_bases,
                                                read_loc,
                                                b,
                                            )
                                    });
                                    !hits_direct_src
                                        && rreg == Reg::V(entry_r)
                                        && (in_src_win || in_dst_win)
                                } else {
                                    false
                                };
                            if allowed {
                                saw_valid_use.insert(val);
                            } else {
                                has_disallowed_use.insert(val);
                            }
                        }
                    }
                }
            }

            // Allow an unmapped fragment VGPR only when every use of its entry
            // SSA value is either:
            // 1. a phi arm on the same VGPR with at least one non-entry sibling arm, or
            // 2. an indexed `v_movrel*`/`v_swaprel_b32` window element (`reg >= base`,
            //    never the implicit `v0` lane index or a direct source operand) whose
            //    window satisfies `movrel_window_has_write` (direct local write to `base`,
            //    or a distinct indirect-write instruction targeting exact base `base`).
            for &reg in real_vgpr_reads {
                if let Some(&input) = mapped_vgprs.get(&reg) {
                    if let Some(val) = find_input(Reg::V(reg)) {
                        io_inputs.push((val, input));
                    }
                    continue;
                }
                let is_proven_scratch = find_input(Reg::V(reg)).is_some_and(|val| {
                    saw_valid_use.contains(&val) && !has_disallowed_use.contains(&val)
                });
                if is_proven_scratch {
                    continue;
                }
                maybe_emit_fssm_vgpr_diag(
                    stage,
                    "fragment_vgpr_unmapped",
                    real_vgpr_reads,
                    &container.inputs,
                    unpacked,
                );
                return Err(ShaderBridgeError::Unsupported(
                    "NOBC FSSM fragment VGPR input mapping unavailable",
                ));
            }
        }
        ShaderStage::Compute => {
            let meta = compute_meta.expect("compute metadata validated");
            let mut vgpr_map: HashMap<u8, Input> = HashMap::new();
            vgpr_map.insert(0, Input::ThreadIdInGroup(0));
            if meta.tidig_comp_cnt >= 1 {
                vgpr_map.insert(1, Input::ThreadIdInGroup(1));
            }
            if meta.tidig_comp_cnt >= 2 {
                vgpr_map.insert(2, Input::ThreadIdInGroup(2));
            }
            // Hardware supplies only v0..=v(tidig_comp_cnt). Higher entry VGPRs
            // appear for uninitialized scratch/temp registers (v_movrel* windows
            // or branch/loop phis merging entry with written values); leave them
            // unmapped so `gfx10-spv` lowers them as OpUndef/0u or fails closed.
            for &reg in real_vgpr_reads {
                if let Some(&input) = vgpr_map.get(&reg)
                    && let Some(val) = find_input(Reg::V(reg))
                {
                    io_inputs.push((val, input));
                }
            }
            for (sgpr_opt, input) in [
                (meta.tgid_x_sgpr, Input::GroupId(0)),
                (meta.tgid_y_sgpr, Input::GroupId(1)),
                (meta.tgid_z_sgpr, Input::GroupId(2)),
            ] {
                if let Some(sgpr) = sgpr_opt
                    && real_sgpr_reads.contains(&sgpr)
                    && let Some(val) = find_input(Reg::S(sgpr))
                {
                    io_inputs.push((val, input));
                }
            }
        }
        _ => {
            return Err(ShaderBridgeError::Unsupported(
                "NOBC FSSM stage requires unavailable metadata",
            ));
        }
    }

    Ok(io_inputs)
}

fn is_control_flow_name(name: &str) -> bool {
    name.starts_with("s_branch")
        || name.starts_with("s_cbranch")
        || name.starts_with("s_setpc")
        || name.starts_with("s_call")
        || name.starts_with("s_rfe")
        || name.starts_with("s_endpgm")
}

/// Identify dead prolog vertex fetch-shader `s_swappc_b64 s[dst:dst+1], s[src:src+1]`
/// instructions in entry block 0 that may be safely patched to `s_nop 0`.
///
/// Soundness premise: patching `s_swappc_b64` to `s_nop 0` drops the external
/// fetch-subroutine call itself. This is sound because Vulkan fixed-function
/// vertex input replaces the RDNA2 software fetch shader via
/// `Input::Attribute { row, channel }`, while downstream reads remain strictly
/// fail-closed:
/// - `derive_stage_inputs` restricts vertex entry VGPR reads to host-supplied
///   `v0` (`SV_VertexID`), `v3` (`SV_InstanceId`), and declared `ISG1` user
///   attribute channels (`v[4 + register * 4 + channel]`), rejecting any other
///   entry VGPR.
/// - `build_root_layout_and_bindings` rejects any uncovered entry SGPR read.
///
/// Returns `(elided_offsets, skip_reason)`, failing closed (empty vector)
/// unless ALL invariants hold:
/// 1. `stage == ShaderStage::Vertex`, entry block 0 exists with no predecessors
///    (not a loop header, no block exit targets block 0), and no `s_swappc_b64`
///    appears in any non-entry block or after a control-flow instruction.
/// 2. Each candidate instruction is decoded at its exact byte offset in `decoded`
///    as `s_swappc_b64` with `words.len() == 1` (4 bytes, no literal) and
///    `[offset..offset+4]` in bounds of `isa_len`.
/// 3. Source is an even-aligned entry-level general-purpose SGPR pair
///    `s[src:src+1]` (`src % 2 == 0`, `src + 1 < FIRST_SPECIAL_SGPR`, present in
///    `program.inputs`), and neither `s[src]` nor `s[src+1]` has any other read
///    anywhere in the program (instructions or `phi.args`). Because both pairs
///    are even-aligned, `dst` and `src` are either disjoint or identical
///    in-place `s_swappc_b64 s[N:N+1], s[N:N+1]`, where SSA produces distinct
///    new destination values while reading the entry source values.
/// 4. Destination return-PC SGPR pair `s[dst:dst+1]` (all SSA values written by
///    the instruction) is distinct from the source SSA values, has zero uses
///    anywhere in the program (instructions or `phi.args`), and no two candidates
///    share any destination SGPR.
///
/// When at least one `s_swappc_b64` exists and elision is rejected, `skip_reason`
/// carries a static, privacy-safe token explaining why; otherwise it is `None`.
fn collect_elidable_vs_prolog_swappcs(
    program: &ir::Program,
    decoded: &[gfx10::Instruction],
    isa_len: usize,
    stage: ShaderStage,
) -> (Vec<usize>, Option<&'static str>) {
    let any_swappc = || {
        program
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|inst| inst.name() == "s_swappc_b64")
    };
    if stage != ShaderStage::Vertex {
        let reason = if any_swappc() {
            Some("non_vertex")
        } else {
            None
        };
        return (Vec::new(), reason);
    }
    let Some(entry) = program.blocks.first() else {
        return (Vec::new(), None);
    };
    if !entry.preds.is_empty()
        || !entry.phis.is_empty()
        || program
            .blocks
            .iter()
            .any(|b| b.exit.successors().contains(&0))
    {
        let reason = if any_swappc() {
            Some("entry_has_preds")
        } else {
            None
        };
        return (Vec::new(), reason);
    }
    // Fail closed if any `s_swappc_b64` appears outside the entry block.
    if program.blocks[1..]
        .iter()
        .flat_map(|b| &b.insts)
        .any(|inst| inst.name() == "s_swappc_b64")
    {
        return (Vec::new(), Some("outside_entry_block"));
    }

    let mut entry_sgprs: HashMap<Value, u8> = HashMap::new();
    for &(reg, val) in &program.inputs {
        if let Reg::S(c) = reg
            && c < FIRST_SPECIAL_SGPR
        {
            entry_sgprs.insert(val, c);
        }
    }

    // Count all SSA value uses across every instruction read and phi argument.
    let mut use_counts: HashMap<Value, usize> = HashMap::new();
    for block in &program.blocks {
        for phi in &block.phis {
            for &arg in &phi.args {
                *use_counts.entry(arg).or_insert(0) += 1;
            }
        }
        for inst in &block.insts {
            for &(_, val) in &inst.reads {
                *use_counts.entry(val).or_insert(0) += 1;
            }
        }
    }

    let mut decoded_by_off: HashMap<usize, &gfx10::Instruction> = HashMap::new();
    for d in decoded {
        decoded_by_off.insert(d.offset, d);
    }

    let mut elided = Vec::new();
    let mut seen_offsets = HashSet::new();
    let mut seen_dsts = HashSet::new();
    let mut seen_control_flow = false;
    for inst in &entry.insts {
        let name = inst.name();
        if name != "s_swappc_b64" {
            if is_control_flow_name(name) {
                seen_control_flow = true;
            }
            continue;
        }
        if seen_control_flow {
            return (Vec::new(), Some("after_control_flow"));
        }
        let off = inst.machine.offset;
        if off % 4 != 0
            || inst.machine.words.len() != 1
            || off.checked_add(4).is_none_or(|end| end > isa_len)
            || !seen_offsets.insert(off)
        {
            return (Vec::new(), Some("non_4byte_or_oob"));
        }
        let Some(dec) = decoded_by_off.get(&off) else {
            return (Vec::new(), Some("non_4byte_or_oob"));
        };
        if dec.name() != Some("s_swappc_b64") || dec.words.len() != 1 {
            return (Vec::new(), Some("non_4byte_or_oob"));
        }
        let Fields::Sop {
            dst:
                Some(Operand::Scalar {
                    code: dst,
                    dwords: 2,
                }),
            src,
            imm: None,
        } = &inst.fields
        else {
            return (Vec::new(), Some("bad_operands"));
        };
        let [
            Operand::Scalar {
                code: src,
                dwords: 2,
            },
        ] = src.as_slice()
        else {
            return (Vec::new(), Some("bad_operands"));
        };
        let (dst, src) = (*dst, *src);
        if dst % 2 != 0
            || src % 2 != 0
            || dst.checked_add(1).is_none_or(|hi| hi >= FIRST_SPECIAL_SGPR)
            || src.checked_add(1).is_none_or(|hi| hi >= FIRST_SPECIAL_SGPR)
        {
            return (Vec::new(), Some("odd_or_special_sgpr"));
        }
        if inst.reads.len() != 2 || inst.writes.len() != 2 {
            return (Vec::new(), Some("bad_operands"));
        }
        let (Some(src_lo), Some(src_hi)) = (inst.read(Reg::S(src)), inst.read(Reg::S(src + 1)))
        else {
            return (Vec::new(), Some("bad_operands"));
        };
        if entry_sgprs.get(&src_lo) != Some(&src) || entry_sgprs.get(&src_hi) != Some(&(src + 1)) {
            return (Vec::new(), Some("non_entry_src"));
        }
        // Source entry SGPR pair must have zero other reads anywhere (including
        // other `s_swappc_b64` instructions and `phi.args`).
        if use_counts.get(&src_lo).copied().unwrap_or(0) != 1
            || use_counts.get(&src_hi).copied().unwrap_or(0) != 1
        {
            return (Vec::new(), Some("reused_src"));
        }
        // Destination return-PC pair must be unique across candidates, carry
        // fresh SSA values distinct from the entry source pair, and have zero
        // uses anywhere in the program.
        if !seen_dsts.insert(dst) || !seen_dsts.insert(dst + 1) {
            return (Vec::new(), Some("dup_dst"));
        }
        let (Some(dst_lo), Some(dst_hi)) = (inst.write(Reg::S(dst)), inst.write(Reg::S(dst + 1)))
        else {
            return (Vec::new(), Some("bad_operands"));
        };
        if dst_lo == src_lo || dst_lo == src_hi || dst_hi == src_lo || dst_hi == src_hi {
            return (Vec::new(), Some("bad_operands"));
        }
        if inst
            .writes
            .iter()
            .any(|&(_, val)| use_counts.get(&val).copied().unwrap_or(0) != 0)
        {
            return (Vec::new(), Some("live_dst"));
        }
        elided.push(off);
    }

    (elided, None)
}

fn is_wave32_lane_mask_b64_op(name: &str) -> bool {
    matches!(
        name,
        "s_mov_b64"
            | "s_not_b64"
            | "s_wqm_b64"
            | "s_and_b64"
            | "s_or_b64"
            | "s_xor_b64"
            | "s_andn2_b64"
            | "s_orn2_b64"
            | "s_nand_b64"
            | "s_nor_b64"
            | "s_xnor_b64"
            | "s_cselect_b64"
            | "s_and_saveexec_b64"
            | "s_or_saveexec_b64"
            | "s_xor_saveexec_b64"
            | "s_andn2_saveexec_b64"
            | "s_orn2_saveexec_b64"
            | "s_nand_saveexec_b64"
            | "s_nor_saveexec_b64"
            | "s_xnor_saveexec_b64"
            | "s_andn1_saveexec_b64"
            | "s_orn1_saveexec_b64"
            | "s_andn1_wrexec_b64"
            | "s_andn2_wrexec_b64"
    )
}

struct RealSourceReads {
    vgprs: BTreeSet<u8>,
    sgprs: BTreeSet<u8>,
    prim_mask_m0_inits: Vec<usize>,
    m0_other: Option<&'static str>,
    prim_skips: HashMap<u8, String>,
}

fn compute_covered_sgprs(
    user_data: &[FssmUserDataEntry],
    table1: &[FssmTable1Entry],
) -> [bool; FIRST_SPECIAL_SGPR as usize] {
    let mut covered = [false; FIRST_SPECIAL_SGPR as usize];
    if !table1.is_empty() {
        for &entry in table1 {
            if let Some((sgpr_start, dword_count)) = entry.sgpr_span() {
                let start = u32::from(sgpr_start);
                let end = start
                    .saturating_add(dword_count)
                    .min(u32::from(FIRST_SPECIAL_SGPR));
                for sgpr in start..end {
                    covered[sgpr as usize] = true;
                }
            }
        }
    } else {
        for entry in user_data {
            let end = entry
                .sgpr_start
                .saturating_add(entry.dword_count)
                .min(u32::from(FIRST_SPECIAL_SGPR));
            for sgpr in entry.sgpr_start..end {
                covered[sgpr as usize] = true;
            }
        }
    }
    covered
}

/// Identify entry input VGPRs and user SGPRs (`s0..s105`) that are actually read
/// as source operands before being overwritten. This avoids rejecting registers
/// that appear in `program.inputs` solely as inactive-lane old values of a
/// destination write (e.g. `v_mov_b32 v0, 1.0`).
fn collect_real_source_reads(
    program: &ir::Program,
    decoded: &[gfx10::Instruction],
    isa_len: usize,
    stage: ShaderStage,
    elided_swappcs: &[usize],
    covered_sgprs: &[bool; FIRST_SPECIAL_SGPR as usize],
) -> (
    BTreeSet<u8>,
    BTreeSet<u8>,
    Vec<usize>,
    Option<&'static str>,
    HashMap<u8, String>,
) {
    let reads = collect_real_source_reads_inner(
        program,
        decoded,
        isa_len,
        stage,
        elided_swappcs,
        covered_sgprs,
    );
    (
        reads.vgprs,
        reads.sgprs,
        reads.prim_mask_m0_inits,
        reads.m0_other,
        reads.prim_skips,
    )
}

fn collect_real_source_reads_inner(
    program: &ir::Program,
    decoded: &[gfx10::Instruction],
    isa_len: usize,
    stage: ShaderStage,
    elided_swappcs: &[usize],
    covered_sgprs: &[bool; FIRST_SPECIAL_SGPR as usize],
) -> RealSourceReads {
    const MAX_PRIM_MASK_FIXPOINT_ITERS: usize = 16;

    #[derive(Clone, Copy)]
    enum PrimConsumer {
        M0Init(Value),
        Copy(Value),
        Phi(Value),
        Other(&'static str),
    }

    struct PrimCopyDef {
        offset: usize,
        src_val: Value,
    }

    struct PrimM0Init {
        offset: usize,
        src_val: Value,
    }

    let mut decoded_by_off: HashMap<usize, &gfx10::Instruction> = HashMap::new();
    for d in decoded {
        decoded_by_off.insert(d.offset, d);
    }
    // Verify the IR instruction matches an original 4-byte `s_mov_b32` in the
    // decoded machine stream (rejects synthetic unspill moves with mismatched offsets/words).
    let is_verified_4byte_s_mov = |inst: &ir::Inst| -> bool {
        let off = inst.machine.offset;
        inst.name() == "s_mov_b32"
            && inst.machine.words.len() == 1
            && off % 4 == 0
            && off.checked_add(4).is_some_and(|end| end <= isa_len)
            && decoded_by_off
                .get(&off)
                .is_some_and(|d| d.name() == Some("s_mov_b32") && d.words.len() == 1)
    };

    // Count all SSA value uses across every instruction read and phi argument.
    let mut use_counts: HashMap<Value, usize> = HashMap::new();
    for block in &program.blocks {
        for phi in &block.phis {
            for &arg in &phi.args {
                *use_counts.entry(arg).or_insert(0) += 1;
            }
        }
        for inst in &block.insts {
            for &(_, val) in &inst.reads {
                *use_counts.entry(val).or_insert(0) += 1;
            }
        }
    }

    // In GFX10.3 fragment shaders, the hardware passes `PRIM_MASK` in an entry
    // SGPR and the prolog copies it into `m0` solely for `v_interp_*`. Track
    // consumers per SSA value of `m0` so a later overwrite of `m0` for
    // `v_movreld_b32`/`v_movrels_b32` does not block eliding a distinct entry
    // `s_mov_b32 m0, s<N>` whose value feeds only `v_interp_*`.
    #[derive(Clone, Copy)]
    enum M0Consumer {
        Vintrp,
        Phi(Value),
        Other(&'static str),
    }

    let is_vintrp_m0_user = |inst: &ir::Inst| -> bool {
        matches!(inst.fields, Fields::Vintrp { .. })
            || matches!(
                (&inst.fields, inst.name()),
                (
                    Fields::Valu(_),
                    "v_interp_p1ll_f16" | "v_interp_p1lv_f16" | "v_interp_p2_f16"
                )
            )
    };

    let mut m0_consumers: HashMap<Value, Vec<M0Consumer>> = HashMap::new();
    if stage == ShaderStage::Fragment {
        for block in &program.blocks {
            for phi in &block.phis {
                if phi.reg == Reg::S(M0_SGPR) {
                    for &arg in &phi.args {
                        m0_consumers
                            .entry(arg)
                            .or_default()
                            .push(M0Consumer::Phi(phi.value));
                    }
                } else {
                    for &arg in &phi.args {
                        m0_consumers
                            .entry(arg)
                            .or_default()
                            .push(M0Consumer::Other("phi_non_m0"));
                    }
                }
            }
            for inst in &block.insts {
                if let Some(val) = inst.read(Reg::S(M0_SGPR)) {
                    let consumer = if is_vintrp_m0_user(inst) {
                        M0Consumer::Vintrp
                    } else {
                        M0Consumer::Other(inst.name())
                    };
                    m0_consumers.entry(val).or_default().push(consumer);
                }
            }
        }
    }

    let m0_val_other = |start: Value| -> Option<&'static str> {
        let mut visited = HashSet::new();
        let mut stack = vec![start];
        while let Some(val) = stack.pop() {
            if !visited.insert(val) {
                continue;
            }
            let Some(cons) = m0_consumers.get(&val) else {
                continue;
            };
            for &c in cons {
                match c {
                    M0Consumer::Vintrp => {}
                    M0Consumer::Phi(phi_val) => stack.push(phi_val),
                    M0Consumer::Other(name) => return Some(name),
                }
            }
        }
        None
    };

    let mut m0_other: Option<&'static str> = None;

    let mut entry_vgprs: HashMap<Value, u8> = HashMap::new();
    let mut entry_sgprs: HashMap<Value, u8> = HashMap::new();
    for &(reg, val) in &program.inputs {
        match reg {
            Reg::V(r) => {
                entry_vgprs.insert(val, r);
            }
            Reg::S(c) if c < FIRST_SPECIAL_SGPR => {
                entry_sgprs.insert(val, c);
            }
            _ => {}
        }
    }

    let mut prim_mask_m0_inits = Vec::new();
    let mut prim_mask_m0_inits_set: HashSet<usize> = HashSet::new();
    let mut prim_skips: HashMap<u8, String> = HashMap::new();
    if stage == ShaderStage::Fragment {
        let mut consumers: HashMap<Value, Vec<PrimConsumer>> = HashMap::new();
        let mut copy_defs: HashMap<Value, PrimCopyDef> = HashMap::new();
        let mut gp_sgpr_phis: HashMap<Value, &[Value]> = HashMap::new();
        let mut m0_inits: Vec<PrimM0Init> = Vec::new();
        let mut unverified_entry_s_movs: Vec<(u8, usize)> = Vec::new();
        let mut entry_copy_candidates: Vec<(u8, usize, Value)> = Vec::new();
        let mut entry_m0_candidates: Vec<(u8, usize, Option<&'static str>)> = Vec::new();

        for block in &program.blocks {
            for phi in &block.phis {
                if matches!(phi.reg, Reg::S(c) if c < FIRST_SPECIAL_SGPR) {
                    gp_sgpr_phis.insert(phi.value, &phi.args);
                    for &arg in &phi.args {
                        consumers
                            .entry(arg)
                            .or_default()
                            .push(PrimConsumer::Phi(phi.value));
                    }
                } else {
                    for &arg in &phi.args {
                        consumers
                            .entry(arg)
                            .or_default()
                            .push(PrimConsumer::Other("phi_non_sgpr"));
                    }
                }
            }
            for inst in &block.insts {
                if inst.name() == "s_swappc_b64" && elided_swappcs.contains(&inst.machine.offset) {
                    continue;
                }
                if inst.name() == "s_mov_b32" {
                    let verified = is_verified_4byte_s_mov(inst)
                        && inst.reads.len() == 1
                        && inst.writes.len() == 1;
                    if verified
                        && let Fields::Sop {
                            dst: Some(Operand::Scalar { code: d, dwords: 1 }),
                            src,
                            imm: None,
                        } = &inst.fields
                        && let [Operand::Scalar { code: s, dwords: 1 }] = src.as_slice()
                        && *s < FIRST_SPECIAL_SGPR
                        && let Some(src_val) = inst.read(Reg::S(*s))
                    {
                        if *d == M0_SGPR {
                            if let Some(dst_val) = inst.write(Reg::S(M0_SGPR))
                                && let Some(other_name) = m0_val_other(dst_val)
                            {
                                m0_other.get_or_insert(other_name);
                                consumers
                                    .entry(src_val)
                                    .or_default()
                                    .push(PrimConsumer::Other("m0_not_vintrp_only"));
                                if let Some(&entry_sgpr) = entry_sgprs.get(&src_val) {
                                    entry_m0_candidates.push((
                                        entry_sgpr,
                                        inst.machine.offset,
                                        Some(other_name),
                                    ));
                                }
                                continue;
                            }
                            m0_inits.push(PrimM0Init {
                                offset: inst.machine.offset,
                                src_val,
                            });
                            consumers
                                .entry(src_val)
                                .or_default()
                                .push(PrimConsumer::M0Init(src_val));
                            if let Some(&entry_sgpr) = entry_sgprs.get(&src_val) {
                                entry_m0_candidates.push((entry_sgpr, inst.machine.offset, None));
                            }
                            continue;
                        }
                        if *d < FIRST_SPECIAL_SGPR
                            && let Some(dst_val) = inst.write(Reg::S(*d))
                        {
                            copy_defs.insert(
                                dst_val,
                                PrimCopyDef {
                                    offset: inst.machine.offset,
                                    src_val,
                                },
                            );
                            consumers
                                .entry(src_val)
                                .or_default()
                                .push(PrimConsumer::Copy(dst_val));
                            if let Some(&entry_sgpr) = entry_sgprs.get(&src_val) {
                                entry_copy_candidates.push((
                                    entry_sgpr,
                                    inst.machine.offset,
                                    dst_val,
                                ));
                            }
                            continue;
                        }
                    }
                    // Unverified `s_mov_b32` (non-4-byte, mismatched decoded word, or
                    // non-GP scalar operand) fails closed and blocks upstream elision.
                    let is_word_mismatch = !is_verified_4byte_s_mov(inst);
                    for &(_, val) in &inst.reads {
                        consumers.entry(val).or_default().push(PrimConsumer::Other(
                            if is_word_mismatch {
                                "unverified_word"
                            } else {
                                "s_mov_b32"
                            },
                        ));
                        if is_word_mismatch && let Some(&entry_sgpr) = entry_sgprs.get(&val) {
                            unverified_entry_s_movs.push((entry_sgpr, inst.machine.offset));
                        }
                    }
                    continue;
                }
                for &(_, val) in &inst.reads {
                    consumers
                        .entry(val)
                        .or_default()
                        .push(PrimConsumer::Other(inst.name()));
                }
            }
        }

        // Forward acyclic proof: values derived solely from entry SGPRs through
        // validated 4-byte GP-to-GP `s_mov_b32` copies and GP-SGPR phis.
        let mut from_entry_sgpr: HashSet<Value> = entry_sgprs.keys().copied().collect();
        for _ in 0..MAX_PRIM_MASK_FIXPOINT_ITERS {
            let mut changed = false;
            for (&dst_val, def) in &copy_defs {
                if !from_entry_sgpr.contains(&dst_val) && from_entry_sgpr.contains(&def.src_val) {
                    changed |= from_entry_sgpr.insert(dst_val);
                }
            }
            for (&phi_val, args) in &gp_sgpr_phis {
                if !from_entry_sgpr.contains(&phi_val)
                    && !args.is_empty()
                    && args.iter().all(|a| from_entry_sgpr.contains(a))
                {
                    changed |= from_entry_sgpr.insert(phi_val);
                }
            }
            if !changed {
                break;
            }
        }

        // Backward acyclic proof: a GP-to-GP copy or GP-SGPR phi is `m0_only` iff
        // it has at least one consumer and EVERY consumer is either a direct
        // elidable `s_mov_b32 m0, s<src>` (rooted in `from_entry_sgpr`) or
        // another copy/phi already proved `m0_only`. Requiring membership before
        // insertion ensures cycles can never falsely qualify.
        let mut m0_only_values: HashSet<Value> = HashSet::new();
        for _ in 0..MAX_PRIM_MASK_FIXPOINT_ITERS {
            let mut changed = false;
            let candidate_iter = copy_defs.keys().chain(gp_sgpr_phis.keys()).copied();
            for val in candidate_iter {
                if m0_only_values.contains(&val) {
                    continue;
                }
                let Some(cons) = consumers.get(&val) else {
                    continue;
                };
                if cons.is_empty() {
                    continue;
                }
                let all_m0_only = cons.iter().all(|c| match *c {
                    PrimConsumer::M0Init(src_val) => from_entry_sgpr.contains(&src_val),
                    PrimConsumer::Copy(dst_val) | PrimConsumer::Phi(dst_val) => {
                        m0_only_values.contains(&dst_val)
                    }
                    PrimConsumer::Other(_) => false,
                });
                if all_m0_only {
                    changed |= m0_only_values.insert(val);
                }
            }
            if !changed {
                break;
            }
        }

        for init in &m0_inits {
            if (entry_sgprs.contains_key(&init.src_val) || m0_only_values.contains(&init.src_val))
                && prim_mask_m0_inits_set.insert(init.offset)
            {
                prim_mask_m0_inits.push(init.offset);
            }
        }
        for (&dst_val, def) in &copy_defs {
            if m0_only_values.contains(&dst_val)
                && from_entry_sgpr.contains(&dst_val)
                && prim_mask_m0_inits_set.insert(def.offset)
            {
                prim_mask_m0_inits.push(def.offset);
            }
        }

        let classify_copy_skip = |start_val: Value| -> String {
            let Some(start_cons) = consumers.get(&start_val) else {
                return "no_m0_consumer".to_string();
            };
            if start_cons.is_empty() {
                return "no_m0_consumer".to_string();
            }
            let mut visited_vals = HashSet::new();
            let mut stack = vec![start_val];
            let mut saw_m0 = false;
            let mut saw_phi_cycle = false;
            let mut saw_non_entry = false;
            while let Some(v) = stack.pop() {
                if !visited_vals.insert(v) {
                    saw_phi_cycle = true;
                    continue;
                }
                let Some(cons) = consumers.get(&v) else {
                    continue;
                };
                for &c in cons {
                    match c {
                        PrimConsumer::M0Init(src_val) => {
                            saw_m0 = true;
                            if !from_entry_sgpr.contains(&src_val) {
                                saw_non_entry = true;
                            }
                        }
                        PrimConsumer::Copy(dst_val) | PrimConsumer::Phi(dst_val) => {
                            if !m0_only_values.contains(&dst_val) {
                                stack.push(dst_val);
                            }
                        }
                        PrimConsumer::Other("unverified_word") => {
                            return "unverified_word".to_string();
                        }
                        PrimConsumer::Other("m0_not_vintrp_only") => {
                            return "m0_not_vintrp_only".to_string();
                        }
                        PrimConsumer::Other(name) => {
                            return format!("non_m0_consumer({name})");
                        }
                    }
                }
            }
            if saw_phi_cycle {
                "phi_cycle".to_string()
            } else if saw_non_entry {
                "non_entry_src".to_string()
            } else if !saw_m0 {
                "no_m0_consumer".to_string()
            } else {
                "copy_depth_limit".to_string()
            }
        };

        for (sgpr, off) in unverified_entry_s_movs {
            if !prim_mask_m0_inits_set.contains(&off) {
                prim_skips
                    .entry(sgpr)
                    .or_insert_with(|| "unverified_word".to_string());
            }
        }
        for (sgpr, off, blocked_by) in entry_m0_candidates {
            if !prim_mask_m0_inits_set.contains(&off) {
                let reason = if blocked_by.is_some() {
                    "m0_not_vintrp_only"
                } else {
                    "non_entry_src"
                };
                prim_skips.entry(sgpr).or_insert_with(|| reason.to_string());
            }
        }
        for (sgpr, off, dst_val) in entry_copy_candidates {
            if !prim_mask_m0_inits_set.contains(&off) {
                prim_skips
                    .entry(sgpr)
                    .or_insert_with(|| classify_copy_skip(dst_val));
            }
        }
    }

    let mut phi_args: HashMap<Value, Vec<Value>> = HashMap::new();
    for block in &program.blocks {
        for phi in &block.phis {
            phi_args.insert(phi.value, phi.args.clone());
        }
    }

    let mut read_vgprs = BTreeSet::new();
    let mut read_sgprs = BTreeSet::new();
    let mut visited: HashSet<Value> = HashSet::new();
    let mut worklist: Vec<Value> = Vec::new();
    let mark_operand = |inst: &ir::Inst, op: Operand, wl: &mut Vec<Value>| match op {
        Operand::Vector { reg, dwords } => {
            for d in 0..dwords {
                let r = reg.saturating_add(d);
                if let Some(val) = inst.read(Reg::V(r)) {
                    wl.push(val);
                }
            }
        }
        Operand::Scalar { code, dwords } if code < FIRST_SPECIAL_SGPR => {
            for d in 0..dwords {
                let c = code.saturating_add(d);
                if c < FIRST_SPECIAL_SGPR
                    && let Some(val) = inst.read(Reg::S(c))
                {
                    wl.push(val);
                }
            }
        }
        _ => {}
    };
    let mark_indexed_vgprs = |inst: &ir::Inst, op: Operand, wl: &mut Vec<Value>| {
        if let Operand::Vector { reg, .. } = op {
            let start = u16::from(reg);
            let end = program.vgprs.min(u16::from(u8::MAX) + 1);
            for r in start..end {
                if let Some(val) = inst.read(Reg::V(r as u8)) {
                    wl.push(val);
                }
            }
        }
    };

    for block in &program.blocks {
        for inst in &block.insts {
            let name = inst.name();
            match &inst.fields {
                Fields::Sop { dst, src, .. } => {
                    if name == "s_swappc_b64" && elided_swappcs.contains(&inst.machine.offset) {
                        continue;
                    }
                    if name == "s_mov_b32" && prim_mask_m0_inits_set.contains(&inst.machine.offset)
                    {
                        continue;
                    }
                    // In Wave32, `*_b64` lane-mask ops targeting `vcc`/`exec` only
                    // consume the low 32-bit half (lanes 0..31) when `scc` is dead;
                    // skip the unwritten upper entry half when the low half is defined
                    // locally. For even-aligned GP SGPR-pair destinations, only skip
                    // an upper entry half that is NOT covered by `table1`/`user_data`
                    // so genuine 64-bit data ops with bound upper halves remain in
                    // `real_sgpr_reads` and get bound. `gfx10-spv` still fails closed
                    // during SPIR-V emission if it ever needs to materialize an
                    // unbound SGPR.
                    let scc_is_dead = inst
                        .write(Reg::Scc)
                        .is_none_or(|scc_val| use_counts.get(&scc_val).copied().unwrap_or(0) == 0);
                    let is_vcc_exec_dst = matches!(
                        dst,
                        Some(Operand::Scalar { code: d, .. }) if *d == 106 || *d == 126
                    );
                    let is_gp_pair_dst = matches!(
                        dst,
                        Some(Operand::Scalar { code: d, dwords: 2 })
                            if *d < FIRST_SPECIAL_SGPR && *d % 2 == 0
                    );
                    let is_wave32_mask_dst = !program.wave64
                        && scc_is_dead
                        && is_wave32_lane_mask_b64_op(name)
                        && (is_vcc_exec_dst || is_gp_pair_dst);
                    for &op in src {
                        let skip_hi = if is_wave32_mask_dst
                            && let Operand::Scalar { code, dwords: 2 } = op
                            && code < FIRST_SPECIAL_SGPR
                        {
                            let hi_code = code.saturating_add(1);
                            hi_code < FIRST_SPECIAL_SGPR
                                && (is_vcc_exec_dst || !covered_sgprs[hi_code as usize])
                                && inst
                                    .read(Reg::S(code))
                                    .is_some_and(|lo_val| !entry_sgprs.contains_key(&lo_val))
                                && inst
                                    .read(Reg::S(hi_code))
                                    .is_some_and(|hi_val| entry_sgprs.contains_key(&hi_val))
                        } else {
                            false
                        };
                        if skip_hi
                            && let Operand::Scalar { code, .. } = op
                            && let Some(lo_val) = inst.read(Reg::S(code))
                        {
                            worklist.push(lo_val);
                        } else {
                            mark_operand(inst, op, &mut worklist);
                        }
                    }
                    // Mirror `gfx10_spv::ir::effects()` RMW scalar ops that read `dst`.
                    if let Some(d) = *dst
                        && (name.starts_with("s_bitset")
                            || name.starts_with("s_cmov")
                            || matches!(name, "s_addk_i32" | "s_mulk_i32"))
                    {
                        mark_operand(inst, d, &mut worklist);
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
                        mark_operand(inst, op, &mut worklist);
                    }
                    mark_operand(inst, *base, &mut worklist);
                    mark_operand(inst, *soffset, &mut worklist);
                }
                Fields::Valu(v) => {
                    let (src_indexed, dst_indexed) = match name {
                        "v_movrels_b32" => (true, false),
                        "v_movreld_b32" => (false, true),
                        "v_movrelsd_b32" | "v_movrelsd_2_b32" | "v_swaprel_b32" => (true, true),
                        _ => (false, false),
                    };
                    for (i, &op) in v.src.iter().enumerate() {
                        if i == 0 && src_indexed {
                            mark_indexed_vgprs(inst, op, &mut worklist);
                        } else {
                            mark_operand(inst, op, &mut worklist);
                        }
                    }
                    // Mirror `gfx10_spv::ir::effects()` special VGPR reads.
                    if name == "v_movrels_b32"
                        && let Some(val) = inst.read(Reg::V(0))
                    {
                        worklist.push(val);
                    }
                    if name == "v_swap_b32"
                        && let Some(d) = v.dst
                    {
                        mark_operand(inst, d, &mut worklist);
                    }
                    if name == "v_swaprel_b32"
                        && let Some(d) = v.dst
                    {
                        mark_indexed_vgprs(inst, d, &mut worklist);
                    }
                    // `v_movreld_b32` and other `dst_indexed` ops can leave lanes
                    // unmodified across the indexed window; conservatively treat
                    // any `dst_indexed` register window as potentially read.
                    if dst_indexed
                        && name != "v_swaprel_b32"
                        && let Some(d) = v.dst
                    {
                        mark_indexed_vgprs(inst, d, &mut worklist);
                    }
                }
                Fields::Vintrp { src, .. } => {
                    mark_operand(inst, *src, &mut worklist);
                }
                Fields::Ds { addr, data, .. } => {
                    if let Some(op) = *addr {
                        mark_operand(inst, op, &mut worklist);
                    }
                    for &op in data {
                        mark_operand(inst, op, &mut worklist);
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
                        mark_operand(inst, *addr, &mut worklist);
                    }
                    if let Some(op) = *data
                        && (name.contains("_store_") || name.contains("_atomic_"))
                    {
                        mark_operand(inst, op, &mut worklist);
                    }
                    mark_operand(inst, *rsrc, &mut worklist);
                    mark_operand(inst, *soffset, &mut worklist);
                }
                Fields::Image {
                    data,
                    addr,
                    rsrc,
                    sampler,
                    ..
                } => {
                    if name.contains("_store") || name.contains("_atomic_") {
                        mark_operand(inst, *data, &mut worklist);
                    }
                    for &op in addr {
                        mark_operand(inst, op, &mut worklist);
                    }
                    mark_operand(inst, *rsrc, &mut worklist);
                    if let Some(op) = *sampler {
                        mark_operand(inst, op, &mut worklist);
                    }
                }
                Fields::Flat {
                    addr, data, saddr, ..
                } => {
                    if let Some(op) = *addr {
                        mark_operand(inst, op, &mut worklist);
                    }
                    if let Some(op) = *data {
                        mark_operand(inst, op, &mut worklist);
                    }
                    if let Some(op) = *saddr {
                        mark_operand(inst, op, &mut worklist);
                    }
                }
                Fields::Exp { src, .. } => {
                    for op in src.iter().flatten() {
                        mark_operand(inst, *op, &mut worklist);
                    }
                }
            }
        }
    }

    while let Some(val) = worklist.pop() {
        if !visited.insert(val) {
            continue;
        }
        if let Some(&r) = entry_vgprs.get(&val) {
            read_vgprs.insert(r);
        }
        if let Some(&c) = entry_sgprs.get(&val) {
            read_sgprs.insert(c);
        }
        if let Some(args) = phi_args.get(&val) {
            worklist.extend_from_slice(args);
        }
    }

    RealSourceReads {
        vgprs: read_vgprs,
        sgprs: read_sgprs,
        prim_mask_m0_inits,
        m0_other,
        prim_skips,
    }
}

/// Check whether an indexed `v_movrel*`/`v_swaprel_b32` window rooted at `base`
/// has a proving local write for a read at `read_loc = (block_idx, inst_idx)`.
///
/// Invariant:
/// - Either `base` itself has a direct non-swap, non-indexed local VGPR write in
///   the program (`local_written_vgprs.contains(&base)`), OR
/// - A *different* indirect-write instruction (`write_loc != read_loc`) writes
///   the exact same base register (`write_base == base`).
///
/// Excluding `write_loc == read_loc` prevents a lone `v_movreld*`/`v_swaprel_b32`
/// instruction from self-proving its own uninitialized destination window.
/// Matching `write_base == base` (rather than `write_base <= reg`) prevents an
/// unrelated indirect write at a lower VGPR window from falsely proving a higher
/// uninitialized window.
fn movrel_window_has_write(
    local_written_vgprs: &HashSet<u8>,
    movrel_write_bases: &[((usize, usize), u8)],
    read_loc: (usize, usize),
    base: u8,
) -> bool {
    local_written_vgprs.contains(&base)
        || movrel_write_bases
            .iter()
            .any(|&(write_loc, write_base)| write_loc != read_loc && write_base == base)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn staged_diag_deduper_budgets_are_independent_per_stage() {
        let sgpr: StagedDiagDeduper<u32> = StagedDiagDeduper::new(MAX_FSSM_SGPR_DIAG_LINES);
        for i in 0..MAX_FSSM_SGPR_DIAG_LINES {
            assert!(sgpr.try_acquire(Some(ShaderStage::Compute), i));
        }
        assert!(sgpr.is_full(Some(ShaderStage::Compute)));
        assert!(!sgpr.try_acquire(Some(ShaderStage::Compute), 999));
        for stage in [ShaderStage::Fragment, ShaderStage::Vertex] {
            assert!(!sgpr.is_full(Some(stage)));
            for i in 0..MAX_FSSM_SGPR_DIAG_LINES {
                assert!(sgpr.try_acquire(Some(stage), i));
            }
            assert_eq!(sgpr.emitted_count(Some(stage)), MAX_FSSM_SGPR_DIAG_LINES);
            assert!(!sgpr.try_acquire(Some(stage), 999));
        }
        assert!(!sgpr.is_full(None));
        assert!(sgpr.try_acquire(None, 0));
        assert_eq!(sgpr.emitted_count(None), 1);

        let hdr: StagedDiagDeduper<u32> = StagedDiagDeduper::new(MAX_FSSM_HDR_DIAG_LINES);
        for stage in [
            ShaderStage::Compute,
            ShaderStage::Fragment,
            ShaderStage::Vertex,
        ] {
            for i in 0..MAX_FSSM_HDR_DIAG_LINES {
                assert!(hdr.try_acquire(Some(stage), i));
            }
            assert!(hdr.is_full(Some(stage)));
            assert_eq!(hdr.emitted_count(Some(stage)), MAX_FSSM_HDR_DIAG_LINES);
        }

        let vgpr: StagedDiagDeduper<u32> = StagedDiagDeduper::new(MAX_FSSM_VGPR_DIAG_LINES);
        assert_eq!(MAX_FSSM_VGPR_DIAG_LINES, 32);
        for stage in [
            ShaderStage::Compute,
            ShaderStage::Fragment,
            ShaderStage::Vertex,
        ] {
            for i in 0..MAX_FSSM_VGPR_DIAG_LINES {
                assert!(vgpr.try_acquire(Some(stage), i));
            }
            assert!(vgpr.is_full(Some(stage)));
            assert_eq!(vgpr.emitted_count(Some(stage)), MAX_FSSM_VGPR_DIAG_LINES);
        }
    }

    #[test]
    fn normalize_spv_err_for_dedup_replaces_hex_pc_offsets() {
        assert_eq!(
            normalize_spv_err_for_dedup("GFX10 code at 0x0: s_movrels_b32 is not supported"),
            "GFX10 code at 0x<pc>: s_movrels_b32 is not supported"
        );
        assert_eq!(
            normalize_spv_err_for_dedup("GFX10 code at 0x1aF0: pc pointer read as data"),
            "GFX10 code at 0x<pc>: pc pointer read as data"
        );
        assert_eq!(
            normalize_spv_err_for_dedup("at 0xDEAD: first; at 0x09bf: second"),
            "at 0x<pc>: first; at 0x<pc>: second"
        );
        assert_eq!(normalize_spv_err_for_dedup("at 0x10:"), "at 0x<pc>:");
        // Non-matching strings remain unchanged.
        for unchanged in [
            "bad op without pc offset",
            "GFX10 code at 0x: empty hex",
            "GFX10 code at 0x12g: non-hex",
            "value 0x1234: not preceded by at",
        ] {
            assert_eq!(normalize_spv_err_for_dedup(unchanged), unchanged);
        }
    }

    #[test]
    fn spv_err_diag_deduper_isolates_stages_and_caps_samples_per_sig() {
        let deduper = SpvErrDiagDeduper::new(
            MAX_FSSM_SPV_ERR_DIAG_LINES,
            MAX_FSSM_SPV_ERR_SAMPLES_PER_SIG,
        );
        assert_eq!(MAX_FSSM_SPV_ERR_DIAG_LINES, 64);
        assert_eq!(MAX_FSSM_SPV_ERR_SAMPLES_PER_SIG, 4);

        let mk = |stage: ShaderStage, phase: &'static str, err: &str, sec: u32| {
            let norm = normalize_spv_err_for_dedup(err);
            let s = stage_label(Some(stage));
            (
                (s, phase, err.to_string(), (sec, 0x100, 0x120, 0, 0, None)),
                (s, phase, norm),
            )
        };

        // Exhaust Compute budget (16 distinct signatures x 4 samples = 64).
        for sig in 0..16u32 {
            for sample in 1..=MAX_FSSM_SPV_ERR_SAMPLES_PER_SIG {
                let err = format!("GFX10 code at 0x{:x}: cs_err_{sig}", sample * 0x10);
                let (exact, sig_key) = mk(ShaderStage::Compute, "emit_compute", &err, sample);
                assert_eq!(
                    deduper.try_acquire(Some(ShaderStage::Compute), exact, sig_key),
                    Some((sample, MAX_FSSM_SPV_ERR_SAMPLES_PER_SIG))
                );
            }
        }
        assert!(deduper.is_full(Some(ShaderStage::Compute)));
        assert_eq!(
            deduper.emitted_count(Some(ShaderStage::Compute)),
            MAX_FSSM_SPV_ERR_DIAG_LINES
        );
        let (extra_cs_exact, extra_cs_sig) = mk(
            ShaderStage::Compute,
            "emit_compute",
            "GFX10 code at 0x8: overflow",
            1,
        );
        assert_eq!(
            deduper.try_acquire(Some(ShaderStage::Compute), extra_cs_exact, extra_cs_sig),
            None
        );

        // Fragment still gets its full 64-line budget; 10 errors with the same
        // normalized signature at different PCs cap at 4, leaving room for others.
        assert!(!deduper.is_full(Some(ShaderStage::Fragment)));
        let mut emitted_same_sig = 0u32;
        for i in 1..=10u32 {
            let err = format!("GFX10 code at 0x{:x}: pc pointer read as data", i * 0x10);
            let (exact, sig_key) = mk(ShaderStage::Fragment, "ir_build", &err, i);
            let res =
                deduper.try_acquire(Some(ShaderStage::Fragment), exact.clone(), sig_key.clone());
            if i <= MAX_FSSM_SPV_ERR_SAMPLES_PER_SIG {
                assert_eq!(res, Some((i, MAX_FSSM_SPV_ERR_SAMPLES_PER_SIG)));
                emitted_same_sig += 1;
                // Exact duplicate (same err + hdr_fingerprint) never logs twice.
                assert_eq!(
                    deduper.try_acquire(Some(ShaderStage::Fragment), exact, sig_key),
                    None
                );
            } else {
                assert_eq!(res, None);
            }
        }
        assert_eq!(emitted_same_sig, MAX_FSSM_SPV_ERR_SAMPLES_PER_SIG);
        assert_eq!(
            deduper.emitted_count(Some(ShaderStage::Fragment)),
            MAX_FSSM_SPV_ERR_SAMPLES_PER_SIG
        );

        // A distinct signature in Fragment emits cleanly with sample 1/4.
        let (distinct_exact, distinct_sig) = mk(
            ShaderStage::Fragment,
            "emit_fragment",
            "GFX10 code at 0x200: distinct fragment failure",
            99,
        );
        assert_eq!(
            deduper.try_acquire(Some(ShaderStage::Fragment), distinct_exact, distinct_sig),
            Some((1, MAX_FSSM_SPV_ERR_SAMPLES_PER_SIG))
        );

        // Fill remaining Fragment budget and verify Vertex still has full 64 lines.
        let mut frag_total = deduper.emitted_count(Some(ShaderStage::Fragment));
        for sig in 0..80u32 {
            if frag_total >= MAX_FSSM_SPV_ERR_DIAG_LINES {
                break;
            }
            let err = format!("GFX10 code at 0x4: frag_other_{sig}");
            let (exact, sig_key) = mk(ShaderStage::Fragment, "emit_fragment", &err, sig);
            if deduper
                .try_acquire(Some(ShaderStage::Fragment), exact, sig_key)
                .is_some()
            {
                frag_total += 1;
            }
        }
        assert_eq!(frag_total, MAX_FSSM_SPV_ERR_DIAG_LINES);
        assert!(deduper.is_full(Some(ShaderStage::Fragment)));

        for i in 0..MAX_FSSM_SPV_ERR_DIAG_LINES {
            let err = format!("GFX10 code at 0x4: vert_err_{i}");
            let (exact, sig_key) = mk(ShaderStage::Vertex, "emit_vertex", &err, i);
            assert_eq!(
                deduper.try_acquire(Some(ShaderStage::Vertex), exact, sig_key),
                Some((1, MAX_FSSM_SPV_ERR_SAMPLES_PER_SIG))
            );
        }
        assert!(deduper.is_full(Some(ShaderStage::Vertex)));
        assert_eq!(
            deduper.emitted_count(Some(ShaderStage::Vertex)),
            MAX_FSSM_SPV_ERR_DIAG_LINES
        );
    }

    #[test]
    fn movrel_window_has_write_requires_distinct_inst_and_matching_base() {
        let mut local_written = HashSet::new();
        local_written.insert(6u8);
        let movrel_writes = vec![((0usize, 2usize), 8u8)];

        // Positive: direct local write to base.
        assert!(movrel_window_has_write(&local_written, &[], (0, 0), 6));
        // Positive: indirect write to same base from a different instruction in same block.
        assert!(movrel_window_has_write(
            &local_written,
            &movrel_writes,
            (0, 3),
            8
        ));
        // Positive: indirect write to same base from a different block (even same inst index).
        assert!(movrel_window_has_write(
            &local_written,
            &movrel_writes,
            (1, 2),
            8
        ));

        // Negative: same instruction cannot self-prove its own destination window.
        assert!(!movrel_window_has_write(
            &local_written,
            &movrel_writes,
            (0, 2),
            8
        ));
        // Negative: indirect write at a lower base (v8) does not prove v9 or v10.
        assert!(!movrel_window_has_write(
            &local_written,
            &movrel_writes,
            (0, 3),
            9
        ));
        assert!(!movrel_window_has_write(
            &local_written,
            &movrel_writes,
            (0, 3),
            10
        ));
        // Negative: indirect write at a higher base (v8) does not prove v7.
        assert!(!movrel_window_has_write(
            &local_written,
            &movrel_writes,
            (0, 3),
            7
        ));
        // Negative: direct write to a lower register (v6) does not prove v8.
        assert!(!movrel_window_has_write(&local_written, &[], (0, 3), 8));
    }

    #[test]
    fn diag_deduper_deduplicates_and_enforces_exact_cap() {
        let sgpr_deduper: DiagDeduper<u32> = DiagDeduper::new(MAX_FSSM_SGPR_DIAG_LINES);
        for i in 0..MAX_FSSM_SGPR_DIAG_LINES {
            assert!(!sgpr_deduper.is_full());
            assert!(sgpr_deduper.try_acquire(i), "first insert of {i}");
            // Duplicates must never consume cap slots.
            assert!(!sgpr_deduper.try_acquire(i), "duplicate insert of {i}");
        }
        assert!(sgpr_deduper.is_full());
        assert_eq!(sgpr_deduper.emitted_count(), MAX_FSSM_SGPR_DIAG_LINES);
        assert!(!sgpr_deduper.try_acquire(MAX_FSSM_SGPR_DIAG_LINES));
        assert!(!sgpr_deduper.try_acquire(MAX_FSSM_SGPR_DIAG_LINES + 1));

        let hdr_deduper: DiagDeduper<u32> = DiagDeduper::new(MAX_FSSM_HDR_DIAG_LINES);
        for i in 0..MAX_FSSM_HDR_DIAG_LINES {
            assert!(hdr_deduper.try_acquire(i));
            assert!(!hdr_deduper.try_acquire(i));
        }
        assert!(hdr_deduper.is_full());
        assert_eq!(hdr_deduper.emitted_count(), MAX_FSSM_HDR_DIAG_LINES);
        assert!(!hdr_deduper.try_acquire(MAX_FSSM_HDR_DIAG_LINES));

        let vgpr_deduper: DiagDeduper<u32> = DiagDeduper::new(MAX_FSSM_VGPR_DIAG_LINES);
        for i in 0..MAX_FSSM_VGPR_DIAG_LINES {
            assert!(vgpr_deduper.try_acquire(i));
            assert!(!vgpr_deduper.try_acquire(i));
        }
        assert!(vgpr_deduper.is_full());
        assert_eq!(vgpr_deduper.emitted_count(), MAX_FSSM_VGPR_DIAG_LINES);
        assert!(!vgpr_deduper.try_acquire(MAX_FSSM_VGPR_DIAG_LINES));

        let spv_err_deduper: DiagDeduper<u32> = DiagDeduper::new(MAX_FSSM_SPV_ERR_DIAG_LINES);
        for i in 0..MAX_FSSM_SPV_ERR_DIAG_LINES {
            assert!(spv_err_deduper.try_acquire(i));
            assert!(!spv_err_deduper.try_acquire(i));
        }
        assert!(spv_err_deduper.is_full());
        assert_eq!(spv_err_deduper.emitted_count(), MAX_FSSM_SPV_ERR_DIAG_LINES);
        assert!(!spv_err_deduper.try_acquire(MAX_FSSM_SPV_ERR_DIAG_LINES));
    }

    #[test]
    fn collect_uncovered_sgpr_insts_reports_unique_mnemonics_and_operands() {
        // s_load_dwordx4 s[4:7], s[0:1], 0x0  (SMEM op 0x02, sdata=4, sbase=0, soffset=NULL/125)
        // s_add_u32 s8, s2, s3
        // s_add_u32 s8, s2, s3 (duplicate mnemonic+dst+operands -> deduplicated)
        // s_add_u32 s9, s2, s3 (distinct dst -> reported separately)
        // s_endpgm
        let words = [
            0xF400_0000u32 | (0x02 << 18) | (4 << 6),
            125u32 << 25,
            0x8000_0000u32 | (8 << 16) | (3 << 8) | 2,
            0x8000_0000u32 | (8 << 16) | (3 << 8) | 2,
            0x8000_0000u32 | (9 << 16) | (3 << 8) | 2,
            S_ENDPGM,
        ];
        let mut isa = Vec::with_capacity(words.len() * 4);
        for w in words {
            isa.extend_from_slice(&w.to_le_bytes());
        }
        let program = ir::build(&isa, false, 256).expect("build ir");
        let insts = collect_uncovered_sgpr_insts(&program, &[0, 1, 2, 3]);
        assert_eq!(
            insts,
            vec![
                "s_load_dwordx4(s[0:1])".to_string(),
                "s_add_u32(s8<-s2,s3)".to_string(),
                "s_add_u32(s9<-s2,s3)".to_string(),
            ]
        );
        // Empty uncovered slice returns immediately with no entries.
        assert!(collect_uncovered_sgpr_insts(&program, &[]).is_empty());
    }

    #[test]
    fn collect_uncovered_sgpr_insts_caps_at_six_and_handles_rmw_sop() {
        // 7 distinct scalar ops reading different uncovered entry SGPRs s0..s6, plus RMW s_addk_i32 s7.
        let mut words = Vec::new();
        for s in 0u32..7 {
            words.push(0xBE80_0300 | ((s + 16) << 16) | s); // s_mov_b32 s(16+s), s(s)
        }
        words.push(0xB787_0004); // s_addk_i32 s7, 4
        words.push(S_ENDPGM);
        let mut isa = Vec::with_capacity(words.len() * 4);
        for w in words {
            isa.extend_from_slice(&w.to_le_bytes());
        }
        let insts = collect_uncovered_sgpr_insts_from_isa(&isa, &[0, 1, 2, 3, 4, 5, 6, 7])
            .expect("decode and analyze");
        assert_eq!(insts.len(), MAX_FSSM_DIAG_INSTS);
        assert_eq!(insts[0], "s_mov_b32(s16<-s0)");
        assert_eq!(insts[5], "s_mov_b32(s21<-s5)");

        let rmw_insts = collect_uncovered_sgpr_insts_from_isa(&isa, &[7]).expect("decode rmw");
        assert_eq!(rmw_insts, vec!["s_addk_i32(s7<-s7)".to_string()]);
    }

    #[test]
    fn collect_uncovered_sgpr_insts_resolves_phi_propagated_reads() {
        // Diamond CFG where entry s0 flows untouched along one branch and is
        // overwritten on the other, so the merge read sees a phi(1, entry s0):
        // [0] s_cbranch_scc1 +2  -> [3]
        // [1] s_mov_b32 s0, 1
        // [2] s_branch +1        -> [4]
        // [3] s_nop 0
        // [4] s_add_u32 s3, s0, s0
        // [5] s_endpgm
        let words = [
            0xBF85_0002u32,
            0xBE80_0300 | 0x81,
            0xBF82_0001u32,
            S_NOP_0,
            0x8000_0000 | (3 << 16),
            S_ENDPGM,
        ];
        let mut isa = Vec::with_capacity(words.len() * 4);
        for w in words {
            isa.extend_from_slice(&w.to_le_bytes());
        }
        let insts = collect_uncovered_sgpr_insts_from_isa(&isa, &[0]).expect("decode phi cfg");
        assert_eq!(insts, vec!["s_add_u32(s3<-s0)".to_string()]);
    }

    #[test]
    fn extract_fssm_ext_diag_enforces_isa_exclusion_and_bounds() {
        let code_off = 0x130usize;
        let code_size = 0x08usize;
        let code_end = code_off + code_size;
        let t1_cnt = 3u32;
        let ud_off = code_end + (t1_cnt as usize) * FSSM_USER_DATA_ENTRY_BYTES;
        let mut raw = vec![0u8; ud_off + 20];
        raw[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
        raw[0xC8..0xCC].copy_from_slice(&(code_size as u32).to_le_bytes());
        raw[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
        raw[0xF0..0xF4].copy_from_slice(&(ud_off as u32).to_le_bytes());
        raw[0xF8..0xFC].copy_from_slice(&t1_cnt.to_le_bytes());
        raw[0xFC..0x100].copy_from_slice(&1u32.to_le_bytes());
        for i in 0..12u32 {
            let off = 0x100 + (i as usize) * 4;
            raw[off..off + 4].copy_from_slice(&(0x2000 + i).to_le_bytes());
        }
        // ISA sentinel words inside [code_off, code_end).
        raw[code_off..code_off + 4].copy_from_slice(&0xDEAD_C0DEu32.to_le_bytes());
        raw[code_off + 4..code_end].copy_from_slice(&0xBADC_0DE0u32.to_le_bytes());
        for i in 0..15u32 {
            let off = code_end + (i as usize) * 4;
            raw[off..off + 4].copy_from_slice(&(0x3000 + i).to_le_bytes());
        }

        let hdr = FssmDiagHeader::from_raw(&raw, 9, code_off, code_end);
        let ext = extract_fssm_ext_diag(hdr, &raw);
        assert!(ext.valid_code_range);
        assert_eq!(ext.t1_cnt, 3);
        let h_words: Vec<&str> = ext.hdr_100_130.split(',').collect();
        assert_eq!(h_words.len(), 12);
        assert_eq!(h_words[0], "0x00002000");
        assert_eq!(h_words[11], "0x0000200b");
        let t1_words: Vec<&str> = ext.t1_sample.split(',').collect();
        assert_eq!(ext.t1_skip, 0);
        assert_eq!(t1_words.len(), 15);
        assert_eq!(t1_words[0], "0x00003000");
        assert_eq!(t1_words[14], "0x0000300e");
        assert!(!ext.hdr_100_130.contains("0xdeadc0de"));
        assert!(!ext.t1_sample.contains("0xdeadc0de"));

        // Mismatched code_size suppresses t1_sample and invalidates code range.
        let mut mismatch_raw = raw.clone();
        mismatch_raw[0xC8..0xCC].copy_from_slice(&((code_size + 4) as u32).to_le_bytes());
        let mismatch_ext = extract_fssm_ext_diag(hdr, &mismatch_raw);
        assert!(!mismatch_ext.valid_code_range);
        assert_eq!(mismatch_ext.t1_skip, 0);
        assert!(mismatch_ext.t1_sample.is_empty());

        // code_off == 0x100 yields empty hdr_100_130 and excludes ISA at 0x100.
        let hdr_100 = FssmDiagHeader::from_raw(&raw, 9, 0x100, 0x108);
        let ext_100 = extract_fssm_ext_diag(hdr_100, &raw);
        assert!(ext_100.hdr_100_130.is_empty());
        assert!(!ext_100.valid_code_range);
        assert_eq!(ext_100.t1_skip, 0);
        assert!(ext_100.t1_sample.is_empty());
    }

    #[test]
    fn extract_fssm_ext_diag_skips_leading_code_end_and_caps_at_40_dwords() {
        let code_off = 0x110usize;
        let code_size = 0x08usize;
        let code_end = code_off + code_size;
        let pad_dwords = 4usize;
        let t1_dwords = 45usize;
        let t1_cnt = 10u32;
        let ud_off = code_end + (pad_dwords + t1_dwords) * 4;
        let mut raw = vec![0u8; ud_off + 20];
        raw[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
        raw[0xC8..0xCC].copy_from_slice(&(code_size as u32).to_le_bytes());
        raw[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
        raw[0xF0..0xF4].copy_from_slice(&(ud_off as u32).to_le_bytes());
        raw[0xF8..0xFC].copy_from_slice(&t1_cnt.to_le_bytes());
        raw[0xFC..0x100].copy_from_slice(&1u32.to_le_bytes());
        // ISA sentinel words inside [code_off, code_end).
        raw[code_off..code_off + 4].copy_from_slice(&0xDEAD_C0DEu32.to_le_bytes());
        raw[code_off + 4..code_end].copy_from_slice(&0xBADC_0DE0u32.to_le_bytes());
        // Leading s_code_end padding at code_end.
        for i in 0..pad_dwords {
            let off = code_end + i * 4;
            raw[off..off + 4].copy_from_slice(&S_CODE_END.to_le_bytes());
        }
        // Table 1 payload words (more than 40 dwords), with an embedded s_code_end after non-pad.
        for i in 0..t1_dwords {
            let off = code_end + (pad_dwords + i) * 4;
            let word = if i == 2 {
                S_CODE_END
            } else {
                0x4000 + i as u32
            };
            raw[off..off + 4].copy_from_slice(&word.to_le_bytes());
        }
        // User-data sentinel after ud_off must not leak into t1_sample.
        raw[ud_off..ud_off + 4].copy_from_slice(&0xFEED_FACEu32.to_le_bytes());

        let hdr = FssmDiagHeader::from_raw(&raw, 9, code_off, code_end);
        let ext = extract_fssm_ext_diag(hdr, &raw);
        assert!(ext.valid_code_range);
        assert_eq!(ext.t1_cnt, t1_cnt);
        assert_eq!(ext.t1_skip, pad_dwords);
        let t1_words: Vec<&str> = ext.t1_sample.split(',').collect();
        assert_eq!(t1_words.len(), FSSM_T1_SAMPLE_MAX_DWORDS);
        assert_eq!(FSSM_T1_SAMPLE_MAX_DWORDS, 40);
        assert_eq!(t1_words[0], "0x00004000");
        assert_eq!(t1_words[2], "0xbf9f0000");
        assert_eq!(t1_words[39], "0x00004027");
        assert!(!ext.t1_sample.contains("0xdeadc0de"));
        assert!(!ext.t1_sample.contains("0xbadc0de0"));
        assert!(!ext.t1_sample.contains("0xfeedface"));

        // Padding-only region between code_end and ud_off reports t1_skip and empty t1_sample.
        let mut pad_only = vec![0u8; code_end + 3 * 4 + 20];
        let pad_ud_off = code_end + 3 * 4;
        pad_only[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
        pad_only[0xC8..0xCC].copy_from_slice(&(code_size as u32).to_le_bytes());
        pad_only[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
        pad_only[0xF0..0xF4].copy_from_slice(&(pad_ud_off as u32).to_le_bytes());
        pad_only[0xF8..0xFC].copy_from_slice(&2u32.to_le_bytes());
        pad_only[0xFC..0x100].copy_from_slice(&1u32.to_le_bytes());
        for i in 0..3usize {
            let off = code_end + i * 4;
            pad_only[off..off + 4].copy_from_slice(&S_CODE_END.to_le_bytes());
        }
        pad_only[pad_ud_off..pad_ud_off + 4].copy_from_slice(&0x9999_0001u32.to_le_bytes());
        let pad_hdr = FssmDiagHeader::from_raw(&pad_only, 4, code_off, code_end);
        let pad_ext = extract_fssm_ext_diag(pad_hdr, &pad_only);
        assert_eq!(pad_ext.t1_skip, 3);
        assert!(pad_ext.t1_sample.is_empty());

        // Small t1_cnt=1 with 2 leading s_code_end dwords still yields all 5 record dwords.
        let mut small_raw = vec![0u8; code_end + (2 + 5) * 4 + 20];
        let small_ud_off = code_end + (2 + 5) * 4;
        small_raw[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
        small_raw[0xC8..0xCC].copy_from_slice(&(code_size as u32).to_le_bytes());
        small_raw[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
        small_raw[0xF0..0xF4].copy_from_slice(&(small_ud_off as u32).to_le_bytes());
        small_raw[0xF8..0xFC].copy_from_slice(&1u32.to_le_bytes());
        small_raw[0xFC..0x100].copy_from_slice(&1u32.to_le_bytes());
        small_raw[code_end..code_end + 4].copy_from_slice(&S_CODE_END.to_le_bytes());
        small_raw[code_end + 4..code_end + 8].copy_from_slice(&S_CODE_END.to_le_bytes());
        for i in 0..5u32 {
            let off = code_end + (2 + i as usize) * 4;
            small_raw[off..off + 4].copy_from_slice(&(0x5000 + i).to_le_bytes());
        }
        let small_hdr = FssmDiagHeader::from_raw(&small_raw, 4, code_off, code_end);
        let small_ext = extract_fssm_ext_diag(small_hdr, &small_raw);
        assert_eq!(small_ext.t1_skip, 2);
        assert_eq!(
            small_ext.t1_sample,
            "0x00005000,0x00005001,0x00005002,0x00005003,0x00005004"
        );
    }

    #[test]
    fn swappc_inplace_ssa_values_are_distinct_and_skip_reason_is_reported() {
        let s_swappc = |dst: u32, src: u32| -> u32 { 0xBE80_2100 | (dst << 16) | src };
        let v_mov_sgpr = |vdst: u32, ssrc: u32| -> u32 { 0x7E00_0200 | (vdst << 17) | ssrc };
        let to_bytes = |words: &[u32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(words.len() * 4);
            for &w in words {
                out.extend_from_slice(&w.to_le_bytes());
            }
            out
        };

        // 1. Canonical in-place `s_swappc_b64 s[4:5], s[4:5]` reads entry SSA
        //    values for s4/s5 and writes distinct fresh SSA values.
        let isa_ok = to_bytes(&[s_swappc(4, 4), S_ENDPGM]);
        let decoded_ok = gfx10::decode(&isa_ok).expect("decode inplace swappc");
        let program_ok = ir::build(&isa_ok, false, 256).expect("build ir");
        let inst = &program_ok.blocks[0].insts[0];
        assert_eq!(inst.name(), "s_swappc_b64");
        assert_eq!(inst.reads.len(), 2);
        assert_eq!(inst.writes.len(), 2);
        let src_lo = inst.read(Reg::S(4)).expect("src s4");
        let src_hi = inst.read(Reg::S(5)).expect("src s5");
        let dst_lo = inst.write(Reg::S(4)).expect("dst s4");
        let dst_hi = inst.write(Reg::S(5)).expect("dst s5");
        assert!(program_ok.inputs.contains(&(Reg::S(4), src_lo)));
        assert!(program_ok.inputs.contains(&(Reg::S(5), src_hi)));
        assert_ne!(dst_lo, src_lo);
        assert_ne!(dst_lo, src_hi);
        assert_ne!(dst_hi, src_lo);
        assert_ne!(dst_hi, src_hi);
        assert_ne!(dst_lo, dst_hi);
        assert_eq!(
            collect_elidable_vs_prolog_swappcs(
                &program_ok,
                &decoded_ok,
                isa_ok.len(),
                ShaderStage::Vertex
            ),
            (vec![0], None)
        );
        // Non-vertex with `s_swappc_b64` reports `non_vertex`.
        assert_eq!(
            collect_elidable_vs_prolog_swappcs(
                &program_ok,
                &decoded_ok,
                isa_ok.len(),
                ShaderStage::Fragment
            ),
            (Vec::new(), Some("non_vertex"))
        );

        // 2. Post-call read of s4 reports `live_dst`.
        let isa_live = to_bytes(&[s_swappc(4, 4), v_mov_sgpr(1, 4), S_ENDPGM]);
        let decoded_live = gfx10::decode(&isa_live).expect("decode live_dst");
        let program_live = ir::build(&isa_live, false, 256).expect("build ir live_dst");
        assert_eq!(
            collect_elidable_vs_prolog_swappcs(
                &program_live,
                &decoded_live,
                isa_live.len(),
                ShaderStage::Vertex
            ),
            (Vec::new(), Some("live_dst"))
        );

        // 3. Reused entry source s4 with disjoint dst reports `reused_src`.
        let isa_reused = to_bytes(&[s_swappc(30, 4), v_mov_sgpr(1, 4), S_ENDPGM]);
        let decoded_reused = gfx10::decode(&isa_reused).expect("decode reused_src");
        let program_reused = ir::build(&isa_reused, false, 256).expect("build ir reused_src");
        assert_eq!(
            collect_elidable_vs_prolog_swappcs(
                &program_reused,
                &decoded_reused,
                isa_reused.len(),
                ShaderStage::Vertex
            ),
            (Vec::new(), Some("reused_src"))
        );

        // 4. Shader without `s_swappc_b64` returns `(vec![], None)` on any stage.
        let isa_plain = to_bytes(&[S_ENDPGM]);
        let decoded_plain = gfx10::decode(&isa_plain).expect("decode plain");
        let program_plain = ir::build(&isa_plain, false, 256).expect("build ir plain");
        assert_eq!(
            collect_elidable_vs_prolog_swappcs(
                &program_plain,
                &decoded_plain,
                isa_plain.len(),
                ShaderStage::Fragment
            ),
            (Vec::new(), None)
        );

        // 5. Additional skip reasons: outside_entry_block, entry_has_preds,
        //    after_control_flow, non_4byte_or_oob, odd_or_special_sgpr,
        //    non_entry_src, dup_dst.
        let isa_outside = to_bytes(&[0xBF85_0001, S_NOP_0, s_swappc(4, 4), S_ENDPGM]);
        let dec_outside = gfx10::decode(&isa_outside).expect("decode outside");
        let prog_outside = ir::build(&isa_outside, false, 256).expect("ir outside");
        assert_eq!(
            collect_elidable_vs_prolog_swappcs(
                &prog_outside,
                &dec_outside,
                isa_outside.len(),
                ShaderStage::Vertex
            ),
            (Vec::new(), Some("outside_entry_block"))
        );

        let mut prog_entry_pred = ir::build(&isa_ok, false, 256).expect("ir entry pred");
        prog_entry_pred.blocks[0].preds.push(0);
        assert_eq!(
            collect_elidable_vs_prolog_swappcs(
                &prog_entry_pred,
                &decoded_ok,
                isa_ok.len(),
                ShaderStage::Vertex
            ),
            (Vec::new(), Some("entry_has_preds"))
        );

        let isa_lit = to_bytes(&[s_swappc(30, 255), 0x1234_5678, S_ENDPGM]);
        let dec_lit = gfx10::decode(&isa_lit).expect("decode lit");
        let prog_lit = ir::build(&isa_lit, false, 256).expect("ir lit");
        assert_eq!(
            collect_elidable_vs_prolog_swappcs(
                &prog_lit,
                &dec_lit,
                isa_lit.len(),
                ShaderStage::Vertex
            ),
            (Vec::new(), Some("non_4byte_or_oob"))
        );

        let isa_odd = to_bytes(&[s_swappc(30, 5), S_ENDPGM]);
        let dec_odd = gfx10::decode(&isa_odd).expect("decode odd");
        let prog_odd = ir::build(&isa_odd, false, 256).expect("ir odd");
        assert_eq!(
            collect_elidable_vs_prolog_swappcs(
                &prog_odd,
                &dec_odd,
                isa_odd.len(),
                ShaderStage::Vertex
            ),
            (Vec::new(), Some("odd_or_special_sgpr"))
        );

        let isa_non_entry = to_bytes(&[
            0xBE80_0300 | (4 << 16) | 0x80,
            0xBE80_0300 | (5 << 16) | 0x80,
            s_swappc(30, 4),
            S_ENDPGM,
        ]);
        let dec_non_entry = gfx10::decode(&isa_non_entry).expect("decode non_entry");
        let prog_non_entry = ir::build(&isa_non_entry, false, 256).expect("ir non_entry");
        assert_eq!(
            collect_elidable_vs_prolog_swappcs(
                &prog_non_entry,
                &dec_non_entry,
                isa_non_entry.len(),
                ShaderStage::Vertex
            ),
            (Vec::new(), Some("non_entry_src"))
        );

        let isa_dup_dst = to_bytes(&[s_swappc(30, 4), s_swappc(30, 6), S_ENDPGM]);
        let dec_dup_dst = gfx10::decode(&isa_dup_dst).expect("decode dup_dst");
        let prog_dup_dst = ir::build(&isa_dup_dst, false, 256).expect("ir dup_dst");
        assert_eq!(
            collect_elidable_vs_prolog_swappcs(
                &prog_dup_dst,
                &dec_dup_dst,
                isa_dup_dst.len(),
                ShaderStage::Vertex
            ),
            (Vec::new(), Some("dup_dst"))
        );
    }

    #[test]
    fn prim_mask_rejects_unverified_decoded_word_and_reports_prim_skip() {
        let to_bytes = |words: &[u32]| -> Vec<u8> {
            let mut out = Vec::with_capacity(words.len() * 4);
            for &w in words {
                out.extend_from_slice(&w.to_le_bytes());
            }
            out
        };
        let s_mov = |dst: u32, src: u32| -> u32 { 0xBE80_0300 | (dst << 16) | src };

        let none_covered = [false; FIRST_SPECIAL_SGPR as usize];

        // 1. Valid `s_mov_b32 m0, s9` elided when `decoded` matches at offset 0.
        let isa_direct = to_bytes(&[s_mov(M0_SGPR as u32, 9), S_ENDPGM]);
        let dec_direct = gfx10::decode(&isa_direct).expect("decode direct");
        let prog_direct = ir::build(&isa_direct, false, 256).expect("ir direct");
        let reads_ok = collect_real_source_reads_inner(
            &prog_direct,
            &dec_direct,
            isa_direct.len(),
            ShaderStage::Fragment,
            &[],
            &none_covered,
        );
        assert_eq!(reads_ok.prim_mask_m0_inits, vec![0]);
        assert!(reads_ok.sgprs.is_empty());
        assert!(reads_ok.prim_skips.is_empty());

        // 2. Same IR but empty `decoded` slice (simulating a synthetic unspill move)
        //    must fail closed and report `prim_skip=unverified_word`.
        let reads_unverified = collect_real_source_reads_inner(
            &prog_direct,
            &[],
            isa_direct.len(),
            ShaderStage::Fragment,
            &[],
            &none_covered,
        );
        assert!(reads_unverified.prim_mask_m0_inits.is_empty());
        assert!(reads_unverified.sgprs.contains(&9));
        assert_eq!(
            reads_unverified.prim_skips.get(&9).map(String::as_str),
            Some("unverified_word")
        );

        // 3. Dead `s_mov_b32 s2, s9` with no consumers reports `no_m0_consumer`.
        let isa_dead = to_bytes(&[s_mov(2, 9), S_ENDPGM]);
        let dec_dead = gfx10::decode(&isa_dead).expect("decode dead");
        let prog_dead = ir::build(&isa_dead, false, 256).expect("ir dead");
        let reads_dead = collect_real_source_reads_inner(
            &prog_dead,
            &dec_dead,
            isa_dead.len(),
            ShaderStage::Fragment,
            &[],
            &none_covered,
        );
        assert!(reads_dead.prim_mask_m0_inits.is_empty());
        assert!(reads_dead.sgprs.contains(&9));
        assert_eq!(
            reads_dead.prim_skips.get(&9).map(String::as_str),
            Some("no_m0_consumer")
        );

        // 4. Phi-cycle copy chain (`s2` cycles through `s3 -> s2` in a loop
        //    while also feeding `m0`) must fail closed and report `prim_skip=phi_cycle`.
        let isa_loop = to_bytes(&[
            s_mov(2, 9),   // [0] entry s9 -> s2
            s_mov(124, 2), // [1] loop header: s_mov_b32 m0, s2
            s_mov(3, 2),   // [2] s_mov_b32 s3, s2
            s_mov(2, 3),   // [3] s_mov_b32 s2, s3 (back-edge value for s2 phi)
            0xBF89_FFFC,   // [4] s_cbranch_execnz -4 -> [1]
            S_ENDPGM,      // [5]
        ]);
        let dec_loop = gfx10::decode(&isa_loop).expect("decode loop");
        let prog_loop = ir::build(&isa_loop, false, 256).expect("ir loop");
        let reads_loop = collect_real_source_reads_inner(
            &prog_loop,
            &dec_loop,
            isa_loop.len(),
            ShaderStage::Fragment,
            &[],
            &none_covered,
        );
        assert!(reads_loop.sgprs.contains(&9));
        assert_eq!(
            reads_loop.prim_skips.get(&9).map(String::as_str),
            Some("phi_cycle")
        );
    }

    #[test]
    fn sanitize_diag_error_collapses_scrubs_and_caps() {
        assert_eq!(
            sanitize_diag_error("  bad\top\r\n   at  a/b\\c  "),
            "bad op at a_b_c"
        );
        let long = format!("prefix {} suffix", "x".repeat(96));
        let sanitized = sanitize_diag_error(&long);
        assert_eq!(sanitized.len(), MAX_FSSM_DIAG_ERR_CHARS);
        assert!(!sanitized.contains('\n'));
        assert!(!sanitized.contains('/'));
        assert!(!sanitized.contains('\\'));
        assert_eq!(sanitize_diag_error("e\u{00e9}f"), "e?f");
        assert_eq!(sanitize_diag_error("   \n\t  "), "");
    }

    #[test]
    fn format_fssm_io_from_builders_reports_w32_err_and_w64_ok() {
        // v_add_nc_u32 v3, v2, v1 ; s_endpgm
        let isa: Vec<u8> = [0x4A06_0302u32, S_ENDPGM]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        let decoded = gfx10::decode(&isa).expect("decode");
        let covered = [false; FIRST_SPECIAL_SGPR as usize];
        let summary = format_fssm_io_from_builders(
            isa.len(),
            &decoded,
            &covered,
            Err("line1\n  line2"),
            || ir::build(&isa, true, 256),
        );
        assert_eq!(
            summary,
            "w32=err(line1 line2),w64=ok(vgprs=[v1,v2],sgprs=[],lds=false)"
        );

        let both_err =
            format_fssm_io_from_builders(isa.len(), &decoded, &covered, Err("w32\tfail"), || {
                Err::<ir::Program, _>("w64\nfail")
            });
        assert_eq!(both_err, "w32=err(w32 fail),w64=err(w64 fail)");
    }

    #[test]
    fn detect_wave64_classifies_mask_ops() {
        let decode_words = |words: &[u32]| {
            let bytes: Vec<u8> = words.iter().copied().flat_map(u32::to_le_bytes).collect();
            gfx10::decode(&bytes).expect("decode")
        };
        let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
        let sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| {
            0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
        };
        let sopc =
            |op: u32, ssrc0: u32, ssrc1: u32| 0xBF00_0000 | (op << 16) | (ssrc1 << 8) | ssrc0;

        // Pure Wave64 mask ops -> Ok(true).
        assert!(matches!(
            detect_wave64(&decode_words(&[
                sop1(0x24, 0, 0x6A), // s_and_saveexec_b64 s[0:1], vcc
                S_ENDPGM,
            ])),
            Ok(true)
        ));
        assert!(matches!(
            detect_wave64(&decode_words(&[
                sop1(0x04, 0x7E, 0x6A), // s_mov_b64 exec, vcc
                S_ENDPGM,
            ])),
            Ok(true)
        ));
        assert!(matches!(
            detect_wave64(&decode_words(&[
                sop2(0x15, 0x6A, 0x7E, 0), // s_andn2_b64 vcc, exec, s[0:1]
                S_ENDPGM,
            ])),
            Ok(true)
        ));
        assert!(matches!(
            detect_wave64(&decode_words(&[
                sop1(0x10, 0, 0x6A), // s_bcnt1_i32_b64 s0, vcc
                S_ENDPGM,
            ])),
            Ok(true)
        ));
        assert!(matches!(
            detect_wave64(&decode_words(&[
                sop1(0x0A, 0, 0), // s_wqm_b64 s[0:1], s[0:1]
                S_ENDPGM,
            ])),
            Ok(true)
        ));
        assert!(matches!(
            detect_wave64(&decode_words(&[
                sop1(0x3A, 0, 0), // s_andn2_wrexec_b64 s[0:1], s[0:1]
                S_ENDPGM,
            ])),
            Ok(true)
        ));

        // Split Wave64 exec (exec_lo + exec_hi) -> Ok(true).
        assert!(matches!(
            detect_wave64(&decode_words(&[
                sop1(0x03, 0x7E, 0), // s_mov_b32 exec_lo, s0
                sop1(0x03, 0x7F, 1), // s_mov_b32 exec_hi, s1
                S_ENDPGM,
            ])),
            Ok(true)
        ));

        // Strong Wave64 + 32-bit low-half op -> Ok(true).
        assert!(matches!(
            detect_wave64(&decode_words(&[
                sop1(0x24, 0, 0x6A),    // s_and_saveexec_b64 s[0:1], vcc
                sop1(0x1D, 0x7E, 0x80), // s_bitset1_b32 exec_lo, 0
                S_ENDPGM,
            ])),
            Ok(true)
        ));

        // Non-_b64 2-dword SALU ops (_u64 / _i64) on vcc/exec -> Ok(true).
        assert!(matches!(
            detect_wave64(&decode_words(&[
                sopc(0x12, 0x6A, 0), // s_cmp_eq_u64 vcc, s[0:1]
                S_ENDPGM,
            ])),
            Ok(true)
        ));
        assert!(matches!(
            detect_wave64(&decode_words(&[
                sop2(0x23, 0x6A, 0, 2), // s_ashr_i64 vcc, s[0:1], s2
                S_ENDPGM,
            ])),
            Ok(true)
        ));

        // `vcc_hi` (107) is an ordinary scratch SGPR in Wave32 (gfx10-spv Ty::U32),
        // so it must NOT trigger Wave64 or conflict with Wave32-only saveexec_b32.
        assert!(matches!(
            detect_wave64(&decode_words(&[
                sop1(0x03, 0x6B, 0), // s_mov_b32 vcc_hi, s0
                S_ENDPGM,
            ])),
            Ok(false)
        ));
        assert!(matches!(
            detect_wave64(&decode_words(&[
                sop1(0x3C, 4, 0x7E), // s_and_saveexec_b32 s4, exec_lo
                sop1(0x03, 0x6B, 0), // s_mov_b32 vcc_hi, s0
                S_ENDPGM,
            ])),
            Ok(false)
        ));

        // VALU v_readlane_b32 / v_writelane_b32 referencing exec_hi (127) -> Ok(true).
        assert!(matches!(
            detect_wave64(&decode_words(&[
                0xD760_007F, // v_readlane_b32 exec_hi, v0, s0 (w0)
                0x0000_0100, // (w1)
                S_ENDPGM,
            ])),
            Ok(true)
        ));
        assert!(matches!(
            detect_wave64(&decode_words(&[
                0xD761_0000, // v_writelane_b32 v0, exec_hi, s0 (w0)
                0x0000_007F, // (w1)
                S_ENDPGM,
            ])),
            Ok(true)
        ));

        // Pure Wave32 mask ops -> Ok(false).
        assert!(matches!(
            detect_wave64(&decode_words(&[
                sop1(0x3C, 0, 0x7E), // s_and_saveexec_b32 s0, exec_lo
                S_ENDPGM,
            ])),
            Ok(false)
        ));
        assert!(matches!(
            detect_wave64(&decode_words(&[
                sop1(0x03, 0x7E, 0x6A), // s_mov_b32 exec_lo, vcc_lo
                S_ENDPGM,
            ])),
            Ok(false)
        ));
        assert!(matches!(
            detect_wave64(&decode_words(&[
                sop2(0x0E, 0x6A, 0x7E, 0), // s_and_b32 vcc_lo, exec_lo, s0
                S_ENDPGM,
            ])),
            Ok(false)
        ));
        assert!(matches!(
            detect_wave64(&decode_words(&[
                sop1(0x09, 0, 0), // s_wqm_b32 s0, s0
                S_ENDPGM,
            ])),
            Ok(false)
        ));

        // Wave32 strong + *_b64 lane-mask op (gfx10-spv Wave32 form) -> Ok(false).
        assert!(matches!(
            detect_wave64(&decode_words(&[
                sop1(0x3C, 0, 0x7E),    // s_and_saveexec_b32 s0, exec_lo
                sop2(0x0F, 0x6A, 0, 2), // s_and_b64 vcc, s[0:1], s[2:3]
                S_ENDPGM,
            ])),
            Ok(false)
        ));

        // Wave32-only saveexec_b32 resolves name-only saveexec_b64 mix to Wave32 (matching gfx10-spv).
        assert!(matches!(
            detect_wave64(&decode_words(&[
                sop1(0x24, 0, 0x6A), // s_and_saveexec_b64 s[0:1], vcc
                sop1(0x3C, 4, 0x7E), // s_and_saveexec_b32 s4, exec_lo
                S_ENDPGM,
            ])),
            Ok(false)
        ));

        // Explicit hi-half register (exec_hi) contradicting Wave32-only saveexec_b32 -> Err(Unsupported).
        assert!(matches!(
            detect_wave64(&decode_words(&[
                sop1(0x3C, 4, 0x7E), // s_and_saveexec_b32 s4, exec_lo
                sop1(0x03, 0x7F, 0), // s_mov_b32 exec_hi, s0
                S_ENDPGM,
            ])),
            Err(ShaderBridgeError::Unsupported(
                "NOBC FSSM shader mixes hi-half Wave64 mask registers with Wave32-only mask operations"
            ))
        ));

        // Ambiguous pair _b64 + low-half _b32 without strong indicator -> Err(Unsupported).
        assert!(matches!(
            detect_wave64(&decode_words(&[
                sop2(0x0F, 0x6A, 0, 2), // s_and_b64 vcc, s[0:1], s[2:3]
                sop1(0x03, 0x7E, 0),    // s_mov_b32 exec_lo, s0
                S_ENDPGM,
            ])),
            Err(ShaderBridgeError::Unsupported(
                "NOBC FSSM shader mixes 32-bit and 64-bit mask operations without unambiguous wave width"
            ))
        ));

        // SOPP s_cbranch_execz alone is wave-width-neutral -> Ok(false).
        assert!(matches!(
            detect_wave64(&decode_words(&[
                0xBF88_0001, // s_cbranch_execz +1 -> S_ENDPGM
                S_NOP_0,
                S_ENDPGM,
            ])),
            Ok(false)
        ));

        // Straight-line / non-mask _b64 or _b32 ops -> Ok(false).
        assert!(matches!(
            detect_wave64(&decode_words(&[
                0x4A06_0302u32,   // v_add_nc_u32 v3, v2, v1
                sop1(0x04, 0, 2), // s_mov_b64 s[0:1], s[2:3]
                sop1(0x03, 4, 5), // s_mov_b32 s4, s5
                S_ENDPGM,
            ])),
            Ok(false)
        ));
    }

    #[test]
    fn vertex_nobc_fssm_emits_op_fnegate_on_pos0_y() {
        use std::io::Write as _;
        use std::process::{Command, Stdio};

        use flate2::Compression;
        use flate2::write::ZlibEncoder;

        use crate::dxbc::parse_dxbc_container;
        use crate::shader::SPIRV_MAGIC;

        let vop1 = |op: u32, vdst: u32, src0: u32| 0x7E00_0000 | (vdst << 17) | (op << 9) | src0;
        let exp_pos0_done = |v0: u32, v1: u32, v2: u32, v3: u32| {
            let w0 = 0xF800_0000 | (1 << 11) | (12 << 4) | 0xF;
            let w1 = (v3 << 24) | (v2 << 16) | (v1 << 8) | v0;
            [w0, w1]
        };
        let words_to_bytes = |words: &[u32]| {
            let mut out = Vec::with_capacity(words.len() * 4);
            for &w in words {
                out.extend_from_slice(&w.to_le_bytes());
            }
            out
        };

        // Four distinct inline float constants so pos0.y (0.5) is unambiguous.
        let mut isa_words = vec![
            vop1(1, 1, 0x80), // v_mov_b32 v1, 0.0
            vop1(1, 2, 0xF0), // v_mov_b32 v2, 0.5
            vop1(1, 3, 0xF2), // v_mov_b32 v3, 1.0
            vop1(1, 4, 0xF4), // v_mov_b32 v4, 2.0
        ];
        isa_words.extend_from_slice(&exp_pos0_done(1, 2, 3, 4));
        isa_words.push(S_ENDPGM);
        isa_words.push(S_CODE_END);

        let isa = words_to_bytes(&isa_words);
        let code_off = FSSM_MIN_HEADER_BYTES;
        let code_size = isa.len();
        let code_end = code_off + code_size;
        let mut fssm = vec![0u8; code_end];
        fssm[0x00..0x04].copy_from_slice(&FSSM_MAGIC);
        fssm[0x04..0x08].copy_from_slice(&FSSM_VERSION.to_le_bytes());
        fssm[0x08..0x0C].copy_from_slice(&((code_end - 16) as u32).to_le_bytes());
        fssm[0x10..0x14].copy_from_slice(&3u32.to_le_bytes());
        fssm[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
        fssm[0xC8..0xCC].copy_from_slice(&(code_size as u32).to_le_bytes());
        fssm[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
        fssm[code_off..code_end].copy_from_slice(&isa);

        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&fssm).expect("zlib write");
        let compressed = enc.finish().expect("zlib finish");

        let mut xbch = vec![0u8; XBCH_HEADER_BYTES + compressed.len()];
        xbch[0x00..0x04].copy_from_slice(&XBCH_MAGIC);
        xbch[0x04..0x08].copy_from_slice(&XBCH_VERSION.to_le_bytes());
        xbch[0x08..0x0C].copy_from_slice(&(compressed.len() as u32).to_le_bytes());
        xbch[0x10..0x14].copy_from_slice(&(fssm.len() as u32).to_le_bytes());
        xbch[XBCH_HEADER_BYTES..].copy_from_slice(&compressed);

        let program_version = (1u32 << 16) | (6u32 << 4); // VS 6.0
        let total_dxil_len = 24 + NOBC_MAGIC.len() + xbch.len();
        let mut dxil = Vec::with_capacity(total_dxil_len);
        dxil.extend_from_slice(&program_version.to_le_bytes());
        dxil.extend_from_slice(&(total_dxil_len.div_ceil(4) as u32).to_le_bytes());
        dxil.extend_from_slice(b"DXIL");
        dxil.extend_from_slice(&0x0001_0000u32.to_le_bytes());
        dxil.extend_from_slice(&16u32.to_le_bytes());
        dxil.extend_from_slice(&(NOBC_MAGIC.len() as u32).to_le_bytes());
        dxil.extend_from_slice(&NOBC_MAGIC);
        dxil.extend_from_slice(&xbch);

        // Minimal OSG1 declaring SV_Position (sysval=1, float=3, reg=0, mask=0xF).
        let name = b"SV_Position\0";
        let mut osg1 = Vec::new();
        osg1.extend_from_slice(&1u32.to_le_bytes());
        osg1.extend_from_slice(&8u32.to_le_bytes());
        let name_off = 8 + 32;
        osg1.extend_from_slice(&0u32.to_le_bytes()); // stream
        osg1.extend_from_slice(&(name_off as u32).to_le_bytes());
        osg1.extend_from_slice(&0u32.to_le_bytes()); // semantic_index
        osg1.extend_from_slice(&1u32.to_le_bytes()); // SV_Position
        osg1.extend_from_slice(&3u32.to_le_bytes()); // float
        osg1.extend_from_slice(&0u32.to_le_bytes()); // register
        osg1.push(0xF); // mask
        osg1.push(0xF); // rw_mask
        osg1.extend_from_slice(&[0, 0, 0, 0, 0, 0]);
        osg1.extend_from_slice(name);
        while osg1.len() % 4 != 0 {
            osg1.push(0);
        }

        let chunks: [(&[u8; 4], &[u8]); 2] = [(b"OSG1", &osg1), (b"DXIL", &dxil)];
        let header_len = 32 + 4 * chunks.len();
        let mut body = Vec::new();
        let mut offsets = Vec::new();
        for (fourcc, payload) in chunks {
            offsets.push((header_len + body.len()) as u32);
            body.extend_from_slice(fourcc);
            body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            body.extend_from_slice(payload);
        }
        let mut dxbc = Vec::with_capacity(header_len + body.len());
        dxbc.extend_from_slice(b"DXBC");
        dxbc.extend_from_slice(&[0u8; 16]);
        dxbc.extend_from_slice(&1u32.to_le_bytes());
        dxbc.extend_from_slice(&((header_len + body.len()) as u32).to_le_bytes());
        dxbc.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
        for off in offsets {
            dxbc.extend_from_slice(&off.to_le_bytes());
        }
        dxbc.extend_from_slice(&body);

        let container = parse_dxbc_container(&dxbc).expect("parse minimal VS DXBC");
        let spv = compile_nobc_fssm_to_spirv(&container, &dxil, ShaderStage::Vertex, None)
            .expect("compile minimal VS");
        assert!(spv.len() >= 5, "SPIR-V header truncated");
        assert_eq!(spv[0], SPIRV_MAGIC);

        // Parse SPIR-V instructions to prove OpFNegate (127) negates pos0.y (0.5f32)
        // and feeds constituent 1 of the OpCompositeConstruct (80) stored to the
        // BuiltIn Position output variable, while x/z/w remain unnegated.
        const OP_CONSTANT: u32 = 43;
        const OP_STORE: u32 = 62;
        const OP_DECORATE: u32 = 71;
        const OP_COMPOSITE_CONSTRUCT: u32 = 80;
        const OP_COPY_OBJECT: u32 = 83;
        const OP_BITCAST: u32 = 124;
        const OP_FNEGATE: u32 = 127;
        const DECORATION_BUILTIN: u32 = 11;
        const BUILTIN_POSITION: u32 = 0;

        let mut position_var: Option<u32> = None;
        let mut scalar_consts: HashMap<u32, u32> = HashMap::new();
        let mut passthrough_src: HashMap<u32, u32> = HashMap::new();
        let mut fnegate_src: HashMap<u32, u32> = HashMap::new();
        let mut composites: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut position_store_val: Option<u32> = None;

        let mut idx = 5;
        while idx < spv.len() {
            let wc = (spv[idx] >> 16) as usize;
            let op = spv[idx] & 0xFFFF;
            assert!(wc >= 1 && idx + wc <= spv.len(), "malformed SPIR-V inst");
            let ops = &spv[idx + 1..idx + wc];
            match op {
                OP_DECORATE if ops.len() >= 3 && ops[1] == DECORATION_BUILTIN => {
                    if ops[2] == BUILTIN_POSITION {
                        position_var = Some(ops[0]);
                    }
                }
                OP_CONSTANT if ops.len() == 3 => {
                    scalar_consts.insert(ops[1], ops[2]);
                }
                OP_COPY_OBJECT | OP_BITCAST if ops.len() == 3 => {
                    passthrough_src.insert(ops[1], ops[2]);
                }
                OP_FNEGATE if ops.len() == 3 => {
                    fnegate_src.insert(ops[1], ops[2]);
                }
                OP_COMPOSITE_CONSTRUCT if ops.len() >= 2 => {
                    composites.insert(ops[1], ops[2..].to_vec());
                }
                OP_STORE if ops.len() >= 2 => {
                    if Some(ops[0]) == position_var {
                        position_store_val = Some(ops[1]);
                    }
                }
                _ => {}
            }
            idx += wc;
        }

        let resolve_const = |mut id: u32| -> Option<u32> {
            for _ in 0..8 {
                if let Some(&bits) = scalar_consts.get(&id) {
                    return Some(bits);
                }
                if let Some(&src) = passthrough_src.get(&id) {
                    id = src;
                } else {
                    break;
                }
            }
            None
        };

        let pos_var = position_var.expect("missing BuiltIn Position variable");
        assert!(
            position_store_val.is_some(),
            "missing OpStore to Position ({pos_var})"
        );
        let pos_vec_id = position_store_val.unwrap();
        let comps = composites
            .get(&pos_vec_id)
            .expect("Position store value must come from OpCompositeConstruct");
        assert_eq!(comps.len(), 4, "gl_Position must have 4 components");

        assert_eq!(
            resolve_const(comps[0]),
            Some(0.0f32.to_bits()),
            "pos0.x must stay 0.0"
        );
        assert_eq!(
            resolve_const(comps[2]),
            Some(1.0f32.to_bits()),
            "pos0.z must stay 1.0"
        );
        assert_eq!(
            resolve_const(comps[3]),
            Some(2.0f32.to_bits()),
            "pos0.w must stay 2.0"
        );

        let y_src = fnegate_src
            .get(&comps[1])
            .copied()
            .expect("pos0.y must come from OpFNegate (opcode 127)");
        assert_eq!(
            resolve_const(y_src),
            Some(0.5f32.to_bits()),
            "OpFNegate operand for pos0.y must be 0.5f32"
        );

        // Optional Khronos validator check when spirv-val is installed locally.
        if let Ok(mut child) = Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            let bytes = words_to_bytes(&spv);
            child
                .stdin
                .take()
                .expect("stdin")
                .write_all(&bytes)
                .expect("write spirv bytes");
            let out = child.wait_with_output().expect("wait spirv-val");
            assert!(
                out.status.success(),
                "spirv-val failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    #[test]
    fn fold_helpers_handle_gfx10_edge_cases() {
        assert_eq!(fold_s_bfm_b32(0, 0), 0);
        assert_eq!(fold_s_bfm_b32(0, 17), 0);
        assert_eq!(fold_s_bfm_b32(32, 0), 0, "width is masked by & 31");
        assert_eq!(fold_s_bfm_b32(4, 28), 0xF000_0000);
        assert_eq!(fold_s_bfm_b32(31, 1), 0xFFFF_FFFE);
        assert_eq!(fold_s_bfm_b32(3, 32 + 26), 0x1C00_0000);

        // s_bfe_u32 / s_bfe_i32: src1[4:0] = offset, src1[22:16] = width (0..=127)
        assert_eq!(fold_s_bfe(0x1234_5678, 16, false), 0, "width == 0");
        assert_eq!(fold_s_bfe(0x1234_5678, 16, true), 0, "width == 0");
        assert_eq!(fold_s_bfe(0x1234_5678, (8 << 16) | 0, false), 0x78);
        assert_eq!(fold_s_bfe(0x1234_5678, (32 << 16) | 0, false), 0x1234_5678);
        assert_eq!(fold_s_bfe(0x1234_5678, (8 << 16) | 28, false), 0x1);
        assert_eq!(fold_s_bfe(0xFFFF_FFFF, (127 << 16) | 31, false), 0x1);
        assert_eq!(fold_s_bfe(0x0000_0080, (8 << 16) | 0, true), 0xFFFF_FF80);
        assert_eq!(fold_s_bfe(0x8000_0000, (16 << 16) | 31, true), 0xFFFF_FFFF);

        let a = 0xF0F0_00FFu32;
        let b = 0x0FF0_0F0Fu32;
        for suffix in ["b32", "b64"] {
            assert_eq!(
                fold_scalar_bitwise_u32(&format!("s_and_{suffix}"), a, b),
                Some(a & b)
            );
            assert_eq!(
                fold_scalar_bitwise_u32(&format!("s_or_{suffix}"), a, b),
                Some(a | b)
            );
            assert_eq!(
                fold_scalar_bitwise_u32(&format!("s_xor_{suffix}"), a, b),
                Some(a ^ b)
            );
            assert_eq!(
                fold_scalar_bitwise_u32(&format!("s_andn2_{suffix}"), a, b),
                Some(a & !b)
            );
            assert_eq!(
                fold_scalar_bitwise_u32(&format!("s_orn2_{suffix}"), a, b),
                Some(a | !b)
            );
            assert_eq!(
                fold_scalar_bitwise_u32(&format!("s_nand_{suffix}"), a, b),
                Some(!(a & b))
            );
            assert_eq!(
                fold_scalar_bitwise_u32(&format!("s_nor_{suffix}"), a, b),
                Some(!(a | b))
            );
            assert_eq!(
                fold_scalar_bitwise_u32(&format!("s_xnor_{suffix}"), a, b),
                Some(!(a ^ b))
            );
        }
    }

    #[test]
    fn resolve_inline_static_samplers_folds_all_scalar_alu_and_invalidates_scc() {
        let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
        let sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| {
            0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
        };
        let sopk = |op: u32, sdst: u32, imm: i16| {
            0xB000_0000 | (op << 23) | (sdst << 16) | (imm as u16 as u32)
        };
        let s_lit = |sdst: u32, lit: u32| [sop1(0x03, sdst, 0xFF), lit];
        let run = |words: &[u32]| {
            let mut bytes = Vec::with_capacity(words.len() * 4);
            for w in words {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            let prog = ir::build(&bytes, false, 16).expect("build synthetic IR");
            resolve_inline_static_samplers(&prog, 0).expect("resolve inline static samplers")
        };

        // Case 1: 32-bit shift, shift-add, negated logic, bitfield, pack, mul, addk, mulk.
        let mut isa1 = vec![
            sop2(0x1E, 16, 128 + 1, 128 + 28), // s_lshl_b32 s16, 1, 28 -> 0x1000_0000
            sop2(0x20, 16, 16, 128 + 4),       // s_lshr_b32 s16, s16, 4 -> 0x0100_0000
            sop2(0x22, 16, 16, 128 + 2),       // s_ashr_i32 s16, s16, 2 -> 0x0040_0000
            sop2(0x2E, 16, 16, 128 + 1),       // s_lshl1_add_u32 -> 0x0080_0001
            sop2(0x2F, 16, 16, 128 + 2),       // s_lshl2_add_u32 -> 0x0200_0006
            sop2(0x30, 16, 16, 128 + 3),       // s_lshl3_add_u32 -> 0x1000_0033
            sop2(0x31, 16, 16, 128 + 4),       // s_lshl4_add_u32 -> 0x0000_0334
            sopk(0x0F, 16, -4),                // s_addk_i32 s16, -4 -> 0x0000_0330
            sopk(0x10, 16, 2),                 // s_mulk_i32 s16, 2 -> 0x0000_0660
            // s17: s_not_b32 + s_andn2 + s_orn2 + s_nand + s_nor + s_xnor
            sop1(0x07, 17, 128 + 0),        // !0 = 0xFFFF_FFFF
            sop2(0x14, 17, 17, 128 + 0x0F), // & !0x0F = 0xFFFF_FFF0
            sop2(0x16, 17, 128 + 0x05, 17), // 0x05 | !0xFFFF_FFF0 = 0x0F
            sop2(0x18, 17, 17, 128 + 0x03), // !(0x0F & 0x03) = 0xFFFF_FFFC
            sop2(0x1A, 17, 17, 128 + 0x01), // !(0xFFFF_FFFC | 1) = 0x02
            sop2(0x1C, 17, 17, 128 + 0x02), // !(2 ^ 2) = 0xFFFF_FFFF
                                            // s18: s_bfe_u32, s_bfe_i32, s_pack_ll/lh/hh_b32_b16
        ];
        isa1.extend_from_slice(&s_lit(20, 0x1234_5678));
        isa1.extend_from_slice(&s_lit(21, (8 << 16) | 8)); // offset 8, width 8 -> 0x56
        isa1.extend_from_slice(&s_lit(22, (8 << 16) | 0)); // offset 0, width 8 -> 0x78
        isa1.push(sop2(0x27, 18, 20, 21)); // s_bfe_u32 -> 0x56
        isa1.push(sop2(0x28, 23, 18, 22)); // s_bfe_i32 -> 0x56
        isa1.extend_from_slice(&s_lit(24, 0xAABB_1122));
        isa1.push(sop2(0x32, 18, 24, 23)); // s_pack_ll_b32_b16 -> 0x0056_1122
        isa1.push(sop2(0x33, 25, 18, 24)); // s_pack_lh_b32_b16 -> 0xAABB_1122
        isa1.push(sop2(0x34, 18, 25, 24)); // s_pack_hh_b32_b16 -> 0xAABB_AABB
        // s19: s_mul_i32, s_mul_hi_u32, s_mul_hi_i32
        isa1.extend_from_slice(&s_lit(26, 0x8000_0000));
        isa1.push(sop2(0x35, 19, 26, 128 + 4)); // s_mul_hi_u32(0x8000_0000, 4) -> 2
        isa1.push(sop2(0x36, 27, 26, 128 + 2)); // s_mul_hi_i32(-2^31, 2) -> -1
        isa1.push(sop2(0x26, 19, 19, 27)); // s_mul_i32(2, -1) -> 0xFFFF_FFFE
        isa1.extend_from_slice(&[
            0xF080_0F08, // image_sample v[6:9], v[4:5], s[4:11], s[16:19] dim:2D
            0x0081_0604,
            0xBF81_0000, // s_endpgm
        ]);
        let (samplers1, sites1) = run(&isa1);
        assert_eq!(sites1.len(), 1);
        assert_eq!(samplers1.len(), 1);
        assert_eq!(
            samplers1[0].words,
            [0x0000_0660, 0xFFFF_FFFF, 0xAABB_AABB, 0xFFFF_FFFE]
        );

        // Case 2: 64-bit shift, not, bitwise, bitset0/1.
        let mut isa2 = Vec::new();
        isa2.extend_from_slice(&s_lit(16, 0x0000_000F));
        isa2.extend_from_slice(&s_lit(17, 0x0000_0000));
        isa2.push(sop2(0x1F, 16, 16, 128 + 30)); // s_lshl_b64 -> 0x0000_0003_C000_0000
        isa2.push(sop2(0x21, 16, 16, 128 + 2)); // s_lshr_b64 -> 0x0000_0000_F000_0000
        isa2.push(sop1(0x1E, 16, 128 + 63)); // s_bitset1_b64 bit 63 -> 0x8000_0000_F000_0000
        isa2.push(sop2(0x23, 16, 16, 128 + 4)); // s_ashr_i64 -> 0xF800_0000_0F00_0000
        isa2.push(sop1(0x1C, 16, 128 + 27)); // s_bitset0_b64 bit 27 -> 0xF800_0000_0700_0000
        isa2.push(sop1(0x08, 16, 16)); // s_not_b64 -> 0x07FF_FFFF_F8FF_FFFF
        isa2.extend_from_slice(&s_lit(18, 0x0000_000F));
        isa2.extend_from_slice(&s_lit(19, 0x0000_0000));
        isa2.push(sop2(0x0F, 18, 18, 128 + 0x05)); // s_and_b64 -> 0x0000_0000_0000_0005
        isa2.push(sop2(0x11, 18, 18, 128 + 0x02)); // s_or_b64 -> 0x0000_0000_0000_0007
        isa2.push(sop2(0x13, 18, 18, 128 + 0x01)); // s_xor_b64 -> 0x0000_0000_0000_0006
        isa2.push(sop2(0x15, 18, 18, 128 + 0x02)); // s_andn2_b64 -> 0x0000_0000_0000_0004
        isa2.extend_from_slice(&[
            0xF080_0F08, // image_sample v[6:9], v[4:5], s[4:11], s[16:19] dim:2D
            0x0081_0604,
            0xBF81_0000,
        ]);
        let (samplers2, _) = run(&isa2);
        assert_eq!(samplers2.len(), 1);
        assert_eq!(
            samplers2[0].words,
            [0xF8FF_FFFF, 0x07FF_FFFF, 0x0000_0004, 0x0000_0000]
        );

        // Case 3: SCC overwrite by s_lshl_b32 between s_add_u32 and s_addc_u32 must
        // invalidate known-zero carry so PcRelHi does NOT fold .rodata.
        // Rodata starts at word 12 (byte 48, 16-byte aligned); pc+4 is 4 -> delta = 44.
        let isa3 = vec![
            sop1(0x1F, 12, 0),        // [0]    s_getpc_b64 s[12:13] (pc+4 = 4)
            sop2(0x00, 12, 12, 0xFF), // [1..2] s_add_u32 s12, s12, 44 (sets scc_zero = true)
            44,
            sop2(0x1E, 14, 128 + 1, 128 + 4), // [3]    s_lshl_b32 s14, 1, 4 (clobbers SCC)
            sop2(0x04, 13, 13, 128),          // [4]    s_addc_u32 s13, s13, 0 (unknown carry)
            0xF400_0000 | (0x02 << 18) | (16 << 6) | (12 >> 1), // [5..6] s_load_dwordx4
            0x7D << 25,
            0xF080_0F08, // [7..8] image_sample
            0x0081_0604,
            0xBF81_0000, // [9]    s_endpgm
            0xBF80_0000, // [10]   nop pad
            0xBF80_0000, // [11]   nop pad to byte 48
            0x0000_0092, // [12..15] rodata S# (4-byte and 16-byte aligned)
            0x00C0_0000,
            0x0840_0000,
            0x8000_0000,
        ];
        let (samplers3, sites3) = run(&isa3);
        assert!(
            samplers3.is_empty() && sites3.is_empty(),
            "SCC clobber by s_lshl_b32 must prevent s_addc_u32 from folding PcRelHi"
        );
    }

    #[test]
    fn resolve_inline_static_samplers_folds_brev_and_unary_sop1_bit_ops() {
        let sop1 = |op: u32, sdst: u32, ssrc0: u32| 0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0;
        let sop2 = |op: u32, sdst: u32, ssrc0: u32, ssrc1: u32| {
            0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
        };
        let s_lit = |sdst: u32, lit: u32| [sop1(0x03, sdst, 0xFF), lit];
        let run = |words: &[u32]| {
            let mut bytes = Vec::with_capacity(words.len() * 4);
            for w in words {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            let prog = ir::build(&bytes, false, 16).expect("build synthetic IR");
            resolve_inline_static_samplers(&prog, 0).expect("resolve inline static samplers")
        };

        // Case 1: s_brev_b32 for point-filtered SQ_IMG_SAMP_WORD2 patterns plus 0/1/MSB edges.
        for (imm, expected) in [
            (40u32, 0x1400_0000u32),
            (24, 0x1800_0000),
            (8, 0x1000_0000),
            (0, 0x0000_0000),
            (1, 0x8000_0000),
        ] {
            let mut isa = vec![
                sop1(0x03, 17, 128),
                sop1(0x0B, 18, 128 + imm), // s_brev_b32 s18, imm
            ];
            isa.extend_from_slice(&s_lit(16, 0x0000_0092));
            isa.extend_from_slice(&s_lit(20, 0x8000_0000));
            isa.push(sop1(0x0B, 19, 20)); // s_brev_b32 s19, 0x8000_0000 -> 1
            isa.extend_from_slice(&[
                0xF080_0F08, // image_sample v[6:9], v[4:5], s[4:11], s[16:19] dim:2D
                0x0081_0604,
                0xBF81_0000,
            ]);
            let (samplers, sites) = run(&isa);
            assert_eq!(sites.len(), 1);
            assert_eq!(samplers.len(), 1);
            assert_eq!(samplers[0].words, [0x0000_0092, 0, expected, 1]);
        }

        // Case 2: s_brev_b64 splits reversed 64-bit value back into (lo, hi).
        let mut isa_brev64 = Vec::new();
        isa_brev64.extend_from_slice(&s_lit(20, 0x9ABC_DEF0));
        isa_brev64.extend_from_slice(&s_lit(21, 0x1234_5678));
        isa_brev64.push(sop1(0x0C, 16, 20)); // s_brev_b64 s[16:17], s[20:21]
        isa_brev64.push(sop1(0x0C, 18, 128 + 40)); // s_brev_b64 s[18:19], 40 -> (0, 0x1400_0000)
        isa_brev64.extend_from_slice(&[0xF080_0F08, 0x0081_0604, 0xBF81_0000]);
        let rev64 = 0x1234_5678_9ABC_DEF0u64.reverse_bits();
        let (samplers_brev64, _) = run(&isa_brev64);
        assert_eq!(samplers_brev64.len(), 1);
        assert_eq!(
            samplers_brev64[0].words,
            [rev64 as u32, (rev64 >> 32) as u32, 0, 0x1400_0000]
        );

        // Case 3: s_abs_i32 (including i32::MIN), s_bcnt1_i32_b32, s_bcnt1_i32_b64.
        let mut isa_abs_bcnt = Vec::new();
        isa_abs_bcnt.extend_from_slice(&s_lit(20, i32::MIN as u32));
        isa_abs_bcnt.push(sop1(0x34, 16, 20)); // s_abs_i32(i32::MIN) -> 0x8000_0000
        isa_abs_bcnt.push(sop1(0x34, 17, 192 + 16)); // s_abs_i32(-16) -> 16
        isa_abs_bcnt.extend_from_slice(&s_lit(21, 0xA5A5_000F));
        isa_abs_bcnt.push(sop1(0x0F, 18, 21)); // s_bcnt1_i32_b32 -> 12
        isa_abs_bcnt.extend_from_slice(&s_lit(22, 0x0000_00F0));
        isa_abs_bcnt.extend_from_slice(&s_lit(23, 0x0F00_0000));
        isa_abs_bcnt.push(sop1(0x10, 19, 22)); // s_bcnt1_i32_b64 -> 8
        isa_abs_bcnt.extend_from_slice(&[0xF080_0F08, 0x0081_0604, 0xBF81_0000]);
        let (samplers_abs_bcnt, _) = run(&isa_abs_bcnt);
        assert_eq!(samplers_abs_bcnt.len(), 1);
        assert_eq!(samplers_abs_bcnt[0].words, [0x8000_0000, 16, 12, 8]);

        // Case 4: s_bcnt1_i32_b64 edge cases (0 -> 0, -1 -> 64) + s_abs_i32(0) -> 0 + s_bcnt1_i32_b32(u32::MAX) -> 32.
        let mut isa_bcnt_edges = Vec::new();
        isa_bcnt_edges.push(sop1(0x34, 16, 128)); // s_abs_i32(0) -> 0
        isa_bcnt_edges.push(sop1(0x0F, 17, 193)); // s_bcnt1_i32_b32(-1) -> 32
        isa_bcnt_edges.push(sop1(0x10, 18, 128)); // s_bcnt1_i32_b64(0) -> 0
        isa_bcnt_edges.push(sop1(0x10, 19, 193)); // s_bcnt1_i32_b64(-1) -> 64
        isa_bcnt_edges.extend_from_slice(&[0xF080_0F08, 0x0081_0604, 0xBF81_0000]);
        let (samplers_bcnt_edges, _) = run(&isa_bcnt_edges);
        assert_eq!(samplers_bcnt_edges.len(), 1);
        assert_eq!(samplers_bcnt_edges[0].words, [0, 32, 0, 64]);

        // Case 5: s_ff1_i32_b32/b64 and s_flbit_i32_b32/b64/i64 (zero & non-zero).
        let isa_scan0 = vec![
            sop1(0x13, 16, 128), // s_ff1_i32_b32(0) -> u32::MAX
            sop1(0x14, 17, 128), // s_ff1_i32_b64(0) -> u32::MAX
            sop1(0x15, 18, 128), // s_flbit_i32_b32(0) -> u32::MAX
            sop1(0x16, 19, 128), // s_flbit_i32_b64(0) -> u32::MAX
            0xF080_0F08,
            0x0081_0604,
            0xBF81_0000,
        ];
        let (samplers_scan0, _) = run(&isa_scan0);
        assert_eq!(samplers_scan0.len(), 1);
        assert_eq!(
            samplers_scan0[0].words,
            [u32::MAX, u32::MAX, u32::MAX, u32::MAX]
        );

        let mut isa_scan_nz = Vec::new();
        isa_scan_nz.extend_from_slice(&s_lit(20, 0x0010_0000));
        isa_scan_nz.push(sop1(0x13, 16, 20)); // s_ff1_i32_b32 -> 20
        isa_scan_nz.extend_from_slice(&s_lit(22, 0));
        isa_scan_nz.extend_from_slice(&s_lit(23, 0x0800_0000));
        isa_scan_nz.push(sop1(0x14, 17, 22)); // s_ff1_i32_b64 -> 59
        isa_scan_nz.push(sop1(0x15, 18, 128 + 16)); // s_flbit_i32_b32(16) -> 27
        isa_scan_nz.extend_from_slice(&s_lit(24, 0x8000_0000));
        isa_scan_nz.extend_from_slice(&s_lit(25, 0));
        isa_scan_nz.push(sop1(0x16, 19, 24)); // s_flbit_i32_b64(1 << 31) -> 32
        isa_scan_nz.extend_from_slice(&[0xF080_0F08, 0x0081_0604, 0xBF81_0000]);
        let (samplers_scan_nz, _) = run(&isa_scan_nz);
        assert_eq!(samplers_scan_nz.len(), 1);
        assert_eq!(samplers_scan_nz[0].words, [20, 59, 27, 32]);

        let mut isa_flbit_i64 = Vec::new();
        isa_flbit_i64.push(sop1(0x18, 16, 128)); // s_flbit_i32_i64(0) -> u32::MAX
        isa_flbit_i64.push(sop1(0x18, 17, 193)); // s_flbit_i32_i64(-1) -> u32::MAX
        isa_flbit_i64.push(sop1(0x18, 18, 194)); // s_flbit_i32_i64(-2) -> 63
        isa_flbit_i64.extend_from_slice(&s_lit(20, 0));
        isa_flbit_i64.extend_from_slice(&s_lit(21, 0x8000_0000));
        isa_flbit_i64.push(sop1(0x18, 19, 20)); // s_flbit_i32_i64(i64::MIN) -> 1
        isa_flbit_i64.extend_from_slice(&[0xF080_0F08, 0x0081_0604, 0xBF81_0000]);
        let (samplers_flbit_i64, _) = run(&isa_flbit_i64);
        assert_eq!(samplers_flbit_i64.len(), 1);
        assert_eq!(samplers_flbit_i64[0].words, [u32::MAX, u32::MAX, 63, 1]);

        // Case 6: SCC-clobber negative cases for every new SCC-writing op
        // (s_abs_i32, s_bcnt1_i32_b32, s_bcnt1_i32_b64), and preservation for s_brev_b32.
        let scc_case = |mid_inst: u32| {
            vec![
                sop1(0x1F, 12, 0),        // [0]    s_getpc_b64 s[12:13] (pc+4 = 4)
                sop2(0x00, 12, 12, 0xFF), // [1..2] s_add_u32 s12, s12, 44 (sets scc_zero = true)
                44,
                mid_inst, // [3]    candidate op between s_add_u32 and s_addc_u32
                sop2(0x04, 13, 13, 128), // [4]    s_addc_u32 s13, s13, 0
                0xF400_0000 | (0x02 << 18) | (16 << 6) | (12 >> 1), // [5..6] s_load_dwordx4
                0x7D << 25,
                0xF080_0F08, // [7..8] image_sample
                0x0081_0604,
                0xBF81_0000, // [9]    s_endpgm
                0xBF80_0000, // [10]   nop pad
                0xBF80_0000, // [11]   nop pad to byte 48
                0x0000_0092, // [12..15] rodata S# (16-byte aligned)
                0x00C0_0000,
                0x1400_0000,
                0x8000_0000,
            ]
        };
        for (label, clobber) in [
            ("s_abs_i32", sop1(0x34, 14, 193)),
            ("s_bcnt1_i32_b32", sop1(0x0F, 14, 128 + 3)),
            ("s_bcnt1_i32_b64", sop1(0x10, 14, 128 + 3)),
        ] {
            let (samplers, sites) = run(&scc_case(clobber));
            assert!(
                samplers.is_empty() && sites.is_empty(),
                "SCC clobber by {label} must prevent s_addc_u32 from folding PcRelHi"
            );
        }
        // s_brev_b32 has no SCC write in GFX10 / gfx10-spv, so scc_zero must remain intact.
        let (samplers_preserved, sites_preserved) = run(&scc_case(sop1(0x0B, 14, 128 + 40)));
        assert_eq!(sites_preserved.len(), 1);
        assert_eq!(samplers_preserved.len(), 1);
        assert_eq!(
            samplers_preserved[0].words,
            [0x0000_0092, 0x00C0_0000, 0x1400_0000, 0x8000_0000]
        );

        // Case 7: Entry SGPR through s_brev_b32 stays Bottom -> unlowered.
        let entry_brev = vec![
            sop1(0x03, 16, 128),
            sop1(0x03, 17, 128),
            sop1(0x0B, 18, 4), // s_brev_b32 s18, s4 (entry!)
            sop1(0x03, 19, 128),
            0xF080_0F08,
            0x0081_0604,
            0xBF81_0000,
        ];
        let (samplers_entry, sites_entry) = run(&entry_brev);
        assert!(samplers_entry.is_empty() && sites_entry.is_empty());
    }
}
