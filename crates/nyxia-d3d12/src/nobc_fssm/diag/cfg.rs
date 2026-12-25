use super::super::*;
use super::format::truncate_diag_ascii;

/// Maximum number of CFG blocks formatted in `cfg=...` in `fssm_spv_err_diag`.
const MAX_FSSM_SPV_ERR_CFG_BLOCKS: usize = 96;

/// Maximum character length of `cfg=...` in `fssm_spv_err_diag`.
const MAX_FSSM_SPV_ERR_CFG_CHARS: usize = 1500;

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
