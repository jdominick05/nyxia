use super::super::*;
use super::format::{
    format_diag_operand, format_scalar_operand, format_sgpr_list, format_spv_err_win_ops,
    format_vector_operand, format_vgpr_list, sanitize_diag_error,
};

/// Maximum number of unique instruction mnemonics formatted in `fssm_sgpr_diag`.
pub(in super::super) const MAX_FSSM_DIAG_INSTS: usize = 6;

/// Number of instructions captured before the failing opcode in `err_win=[...]` and `err_win_ops=[...]`.
const FSSM_SPV_ERR_OP_WINDOW_BEFORE: usize = 8;

/// Number of instructions captured after the failing opcode in `err_win=[...]` and `err_win_ops=[...]`.
const FSSM_SPV_ERR_OP_WINDOW_AFTER: usize = 4;

/// Maximum number of decoded instruction mnemonics formatted in `code_head=[...]`.
const MAX_FSSM_CODE_HEAD_INSTS: usize = 16;

pub(in super::super) fn collect_uncovered_sgpr_insts(
    program: &ir::Program,
    uncovered: &[u8],
) -> Vec<String> {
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
pub(in super::super) fn collect_unmapped_vgpr_insts(
    program: &ir::Program,
    unmapped: &[u8],
) -> Vec<String> {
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

fn format_inst_mnemonic_or_tag(inst: &gfx10::Instruction) -> String {
    match inst.name() {
        Some(name) => format!("{name}@0x{:x}", inst.offset),
        None => format!(
            "{:?}:0x{:x}@0x{:x}",
            inst.encoding, inst.opcode, inst.offset
        ),
    }
}

pub(in super::super) struct FssmErrOpWindow {
    pub(in super::super) err_op: String,
    pub(in super::super) err_win: String,
    pub(in super::super) err_win_ops: String,
    pub(in super::super) center_inst: gfx10::Instruction,
}

pub(in super::super) fn spv_err_offset(err: &gfx10_spv::ShaderError) -> Option<usize> {
    match *err {
        gfx10_spv::ShaderError::Isa { offset, .. }
        | gfx10_spv::ShaderError::Unsupported { offset, .. } => Some(offset),
        gfx10_spv::ShaderError::NotDxbc | gfx10_spv::ShaderError::Malformed(_) => None,
    }
}

pub(super) fn err_op_name_for_sig(err_op: Option<&str>) -> String {
    match err_op {
        Some(s) => s.split('@').next().unwrap_or(s).to_string(),
        None => String::new(),
    }
}

pub(in super::super) fn extract_spv_err_op_window_from_decoded(
    decoded: &[gfx10::Instruction],
    offset: usize,
    wave64: bool,
) -> Option<FssmErrOpWindow> {
    let center = decoded.iter().position(|inst| {
        let byte_len = inst.words.len().saturating_mul(4);
        let end = inst.offset.saturating_add(byte_len);
        offset >= inst.offset && offset < end
    })?;
    let err_op = format_inst_mnemonic_or_tag(&decoded[center]);
    let start = center.saturating_sub(FSSM_SPV_ERR_OP_WINDOW_BEFORE);
    let end = center
        .saturating_add(FSSM_SPV_ERR_OP_WINDOW_AFTER)
        .saturating_add(1)
        .min(decoded.len());
    let window = &decoded[start..end];
    let mut err_win = String::new();
    for (i, inst) in window.iter().enumerate() {
        if i > 0 {
            err_win.push(',');
        }
        err_win.push_str(&format_inst_mnemonic_or_tag(inst));
    }
    let err_win_ops = format_spv_err_win_ops(window, center - start, wave64);
    Some(FssmErrOpWindow {
        err_op,
        err_win,
        err_win_ops,
        center_inst: decoded[center].clone(),
    })
}

pub(in super::super) fn extract_spv_err_op_window(
    isa: &[u8],
    offset: Option<usize>,
    wave64: bool,
) -> Option<FssmErrOpWindow> {
    let off = offset?;
    let decoded = gfx10::decode(isa).ok()?;
    extract_spv_err_op_window_from_decoded(&decoded, off, wave64)
}

pub(super) fn format_fssm_code_head_mnemonics(decoded: &[gfx10::Instruction]) -> String {
    let mut out = String::new();
    for (i, inst) in decoded.iter().take(MAX_FSSM_CODE_HEAD_INSTS).enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format_inst_mnemonic_or_tag(inst));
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

pub(in super::super) fn format_fssm_io_from_builders<
    E32: std::fmt::Display,
    E64: std::fmt::Display,
>(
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

pub(super) fn format_fssm_compute_io_summary_decoded(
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

pub(super) fn format_fssm_compute_io_summary(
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
