use super::super::*;
use super::cfg::{
    format_fssm_spv_err_cfg_summary, format_fssm_spv_err_ir_summary, is_cfg_structurizer_refusal,
};
use super::dedup::{
    EXP_TARGET_DIAG_DEDUPER, HDR_DIAG_DEDUPER, SGPR_DIAG_DEDUPER, SPV_ERR_DIAG_DEDUPER,
    VGPR_DIAG_DEDUPER, normalize_spv_err_for_dedup,
};
use super::fallback::emit_compute_with_fallback;
use super::format::{
    MAX_FSSM_SPV_ERR_CHARS, format_inst_operand_summary, format_isg_summary,
    format_mapped_vgprs_summary, format_root_sig_summary, format_sgpr_list, format_table1_summary,
    format_user_data_summary, format_vgpr_list, sanitize_diag_error, sanitize_diag_error_with_cap,
    stage_label, write_opt_hex,
};
use super::header::{
    FSSM_HDR_04_10_END, FSSM_HDR_04_10_START, FSSM_HDR_WINDOW_END_INCLUSIVE, FSSM_HDR_WINDOW_START,
    FssmDiagHeader, FssmPreambleDiag, extract_fssm_ext_diag, extract_fssm_ud_sample,
    format_bounded_dword_window, format_fssm_hdr_130_140_window, format_fssm_hdr_nz_window,
    format_fssm_tail_after_ud, inspect_fssm_code_preamble, read_fssm_t1_count,
};
use super::insts::{
    MAX_FSSM_DIAG_INSTS, collect_uncovered_sgpr_insts, collect_unmapped_vgpr_insts,
    err_op_name_for_sig, extract_spv_err_op_window, format_fssm_code_head_mnemonics,
    format_fssm_compute_io_summary, format_fssm_compute_io_summary_decoded, spv_err_offset,
};

pub(in super::super) struct FssmSgprDiagCtx<'a> {
    pub(in super::super) stage: ShaderStage,
    pub(in super::super) program: &'a ir::Program,
    pub(in super::super) unpacked: &'a UnpackedFssm,
    pub(in super::super) swappc_skip: Option<&'static str>,
    pub(in super::super) prim_skips: HashMap<u8, String>,
    pub(in super::super) m0_other: Option<&'static str>,
    pub(in super::super) suppress_diag: bool,
}

impl FssmSgprDiagCtx<'_> {
    pub(in super::super) fn prim_skip_for_uncovered(&self, uncovered: &[u8]) -> Option<String> {
        if self.stage != ShaderStage::Fragment || self.prim_skips.is_empty() {
            return None;
        }
        uncovered
            .iter()
            .find_map(|sgpr| self.prim_skips.get(sgpr).cloned())
    }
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
pub(in super::super) fn format_fssm_vgpr_diag_with_details(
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

pub(in super::super) fn maybe_emit_fssm_exp_target_diag(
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

pub(in super::super) fn maybe_emit_fssm_sgpr_diag(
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

pub(in super::super) fn maybe_emit_fssm_hdr_diag(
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

pub(in super::super) fn maybe_emit_fssm_mesh_hdr_diag(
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

pub(in super::super) fn maybe_emit_fssm_compute_hdr_diag(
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

pub(in super::super) struct FssmComputeW64EmitCtx<'a> {
    pub(in super::super) container: &'a DxbcContainer<'a>,
    pub(in super::super) decoded: &'a [gfx10::Instruction],
    pub(in super::super) covered_sgprs: &'a [bool; FIRST_SPECIAL_SGPR as usize],
    pub(in super::super) root_sig: Option<&'a NyrsRootSignature>,
    pub(in super::super) use_bvh_software_guest_va: bool,
    pub(in super::super) bvh_float_mode: BvhFloatMode,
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
        ctx.use_bvh_software_guest_va,
        ctx.bvh_float_mode,
        BvhTelemetry::Off,
        F32DenormMode::Software,
    )
    .map(|_| ())
    .map_err(|e| e.to_string())
}

#[allow(clippy::too_many_arguments)]
pub(in super::super) fn maybe_emit_fssm_spv_err_diag(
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
    let op_win = extract_spv_err_op_window(&unpacked.isa, err_offset, compiled_wave64);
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
            let _ = write!(
                line,
                " err_win_ops=[{}] err_inst={err_inst}",
                win.err_win_ops
            );
        }
    }
    if let Some(prog) = program
        && is_cfg_structurizer_refusal(err)
    {
        let cfg = format_fssm_spv_err_cfg_summary(prog, err_offset);
        let _ = write!(line, " cfg={cfg}");
    }
    if let (Some(prog), Some(off)) = (program, err_offset)
        && phase != "decode"
    {
        let err_ir = format_fssm_spv_err_ir_summary(prog, off, compiled_wave64);
        let _ = write!(line, " err_ir={{{err_ir}}}");
    }
    let _ = write!(line, " sig_sample={sample}/{max_samples}");
    eprintln!("{line}");
}

#[allow(clippy::too_many_arguments)]
pub(in super::super) fn maybe_emit_fssm_vgpr_diag(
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
