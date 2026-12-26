use super::super::*;
use super::format::{
    format_inst_operand_summary, format_scalar_operand, format_vector_operand, truncate_diag_ascii,
};

/// Maximum number of CFG blocks formatted in `cfg=...` in `fssm_spv_err_diag`.
const MAX_FSSM_SPV_ERR_CFG_BLOCKS: usize = 96;

/// Maximum character length of `cfg=...` in `fssm_spv_err_diag`.
const MAX_FSSM_SPV_ERR_CFG_CHARS: usize = 1500;

/// Maximum character length of `err_ir={...}` in `fssm_spv_err_diag`.
pub(in super::super) const MAX_FSSM_SPV_ERR_IR_CHARS: usize = 1536;

/// Structured predicate matching `gfx10-spv` CFG structurizer refusals.
///
/// Matches `ShaderError::Unsupported { what, .. }` rather than substrings on the
/// sanitized/truncated display message.
pub(in super::super) fn is_cfg_structurizer_refusal(err: &gfx10_spv::ShaderError) -> bool {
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

fn inst_contains_offset(inst: &ir::Inst, offset: usize) -> bool {
    let byte_len = inst.machine.words.len().saturating_mul(4);
    let end = inst.machine.offset.saturating_add(byte_len);
    offset >= inst.machine.offset && offset < end
}

fn find_first_block_for_offset(program: &ir::Program, offset: usize) -> Option<usize> {
    program.blocks.iter().position(|block| {
        block.offset == offset
            || block
                .insts
                .iter()
                .any(|inst| inst_contains_offset(inst, offset))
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

pub(in super::super) fn format_fssm_spv_err_cfg_summary_with_caps(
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
pub(in super::super) fn format_fssm_spv_err_cfg_summary(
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

fn exit_kind_label(exit: ir::Exit) -> &'static str {
    match exit {
        ir::Exit::Jump(_) => "jump",
        ir::Exit::Branch { .. } => "branch",
        ir::Exit::Indirect => "indirect",
        ir::Exit::End => "end",
    }
}

fn is_ordinary_phi_reg(reg: Reg) -> bool {
    matches!(reg, Reg::V(_)) || matches!(reg, Reg::S(c) if c < FIRST_SPECIAL_SGPR)
}

fn is_implicit_special_reg(reg: Reg) -> bool {
    match reg {
        Reg::Scc => true,
        Reg::S(c) => matches!(c, ir::VCC | 107 | ir::M0 | ir::EXEC | 127),
        Reg::V(_) => false,
    }
}

fn format_ir_reg(reg: Reg) -> String {
    match reg {
        Reg::S(c) => format_scalar_operand(c, 1),
        Reg::Scc => "scc".to_string(),
        Reg::V(r) => format_vector_operand(r, 1),
    }
}

fn format_ir_value_arm(
    val: Value,
    program: &ir::Program,
    inputs: &HashMap<Value, Reg>,
    phis: &HashMap<Value, (usize, &ir::Phi)>,
    inst_defs: &HashMap<Value, &ir::Inst>,
) -> String {
    if let Some(&reg) = inputs.get(&val) {
        format!("in({})", format_ir_reg(reg))
    } else if let Some(&(phi_block, _)) = phis.get(&val) {
        format!("phi(b{phi_block}@0x{:x})", program.blocks[phi_block].offset)
    } else if let Some(def_inst) = inst_defs.get(&val) {
        format!("op@0x{:x}", def_inst.machine.offset)
    } else {
        "undef".to_string()
    }
}

/// Format a compact, redacted, one-level symbolic SSA phi/def summary for
/// `err_ir={...}` in `fssm_spv_err_diag`, bounded to `max_chars`.
pub(in super::super) fn format_fssm_spv_err_ir_summary_with_cap(
    program: &ir::Program,
    err_offset: usize,
    wave64: bool,
    max_chars: usize,
) -> String {
    let Some(block_idx) = find_first_block_for_offset(program, err_offset) else {
        return truncate_diag_ascii(format!("b=none@0x{err_offset:x}"), max_chars);
    };

    let mut inputs: HashMap<Value, Reg> = HashMap::with_capacity(program.inputs.len());
    for &(reg, val) in &program.inputs {
        inputs.entry(val).or_insert(reg);
    }
    let mut phis: HashMap<Value, (usize, &ir::Phi)> = HashMap::new();
    let mut inst_defs: HashMap<Value, &ir::Inst> = HashMap::new();
    for (idx, block) in program.blocks.iter().enumerate() {
        for phi in &block.phis {
            phis.entry(phi.value).or_insert((idx, phi));
        }
        for inst in &block.insts {
            for &(_, val) in &inst.writes {
                inst_defs.entry(val).or_insert(inst);
            }
        }
    }

    let block = &program.blocks[block_idx];
    let is_start = block.offset == err_offset;
    let mut preds = String::new();
    for (i, &pred_idx) in block.preds.iter().enumerate() {
        if i > 0 {
            preds.push(',');
        }
        let term = program
            .blocks
            .get(pred_idx)
            .map_or("?", |p| exit_kind_label(p.exit));
        let _ = write!(preds, "{pred_idx}:{term}");
    }

    let mut out = format!(
        "b={block_idx}@0x{:x} start={is_start} preds=[{preds}]",
        block.offset
    );

    if is_start {
        let mut sorted_phis: Vec<&ir::Phi> = block.phis.iter().collect();
        sorted_phis.sort_by_key(|phi| !is_ordinary_phi_reg(phi.reg));
        out.push_str(" phis=[");
        for (i, phi) in sorted_phis.into_iter().enumerate() {
            if i > 0 {
                out.push(';');
            }
            let _ = write!(out, "{}(", format_ir_reg(phi.reg));
            for (j, &arg) in phi.args.iter().enumerate() {
                if j > 0 {
                    out.push(',');
                }
                out.push_str(&format_ir_value_arm(
                    arg, program, &inputs, &phis, &inst_defs,
                ));
            }
            out.push(')');
        }
        out.push(']');
    }

    if let Some(err_inst) = block
        .insts
        .iter()
        .find(|inst| inst_contains_offset(inst, err_offset))
    {
        let mut seen_regs = HashSet::new();
        out.push_str(" defs=[");
        let mut emitted = 0usize;
        for &(reg, val) in &err_inst.reads {
            if is_implicit_special_reg(reg) || !seen_regs.insert(reg) {
                continue;
            }
            if emitted > 0 {
                out.push(';');
            }
            let def_summary = if let Some(&in_reg) = inputs.get(&val) {
                format!("in({})", format_ir_reg(in_reg))
            } else if let Some(&(phi_block, phi)) = phis.get(&val) {
                let mut arms = String::new();
                for (j, &arg) in phi.args.iter().enumerate() {
                    if j > 0 {
                        arms.push(',');
                    }
                    arms.push_str(&format_ir_value_arm(
                        arg, program, &inputs, &phis, &inst_defs,
                    ));
                }
                format!(
                    "phi(b{phi_block}@0x{:x}:{arms})",
                    program.blocks[phi_block].offset
                )
            } else if let Some(def_inst) = inst_defs.get(&val) {
                format_inst_operand_summary(&def_inst.machine, wave64)
            } else {
                "undef".to_string()
            };
            let _ = write!(out, "{}={def_summary}", format_ir_reg(reg));
            emitted += 1;
        }
        out.push(']');
    }

    truncate_diag_ascii(out, max_chars)
}

/// Format a compact, redacted, one-level symbolic SSA phi/def summary for
/// `err_ir={...}` in `fssm_spv_err_diag`.
pub(in super::super) fn format_fssm_spv_err_ir_summary(
    program: &ir::Program,
    err_offset: usize,
    wave64: bool,
) -> String {
    format_fssm_spv_err_ir_summary_with_cap(program, err_offset, wave64, MAX_FSSM_SPV_ERR_IR_CHARS)
}
