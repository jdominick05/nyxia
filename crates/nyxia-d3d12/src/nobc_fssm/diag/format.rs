use super::super::*;

/// Maximum number of `FssmUserDataEntry` items formatted in `fssm_sgpr_diag`.
const MAX_FSSM_DIAG_UD_ENTRIES: usize = 16;

/// Maximum number of `ISG` elements formatted in `fssm_vgpr_diag`.
const MAX_FSSM_VGPR_DIAG_ISG_ELEMENTS: usize = 16;

/// Maximum length of a sanitized semantic name formatted in `fssm_vgpr_diag`.
const MAX_FSSM_VGPR_DIAG_SEMANTIC_CHARS: usize = 32;

/// Maximum length of a sanitized `gfx10-spv` error string in `cs_io={...}`.
pub(in super::super) const MAX_FSSM_DIAG_ERR_CHARS: usize = 64;

/// Maximum length of a sanitized `gfx10-spv` error string in `fssm_spv_err_diag`.
pub(super) const MAX_FSSM_SPV_ERR_CHARS: usize = 128;

/// Maximum character length of `err_inst=...` in `fssm_spv_err_diag`.
const MAX_FSSM_SPV_ERR_INST_CHARS: usize = 160;

/// Maximum character length of `err_win_ops=[...]` in `fssm_spv_err_diag`.
pub(in super::super) const MAX_FSSM_SPV_ERR_WIN_OPS_CHARS: usize = 1024;

pub(in super::super) fn stage_label(stage: Option<ShaderStage>) -> &'static str {
    match stage {
        Some(ShaderStage::Vertex) => "vertex",
        Some(ShaderStage::Fragment) => "fragment",
        Some(ShaderStage::Compute) => "compute",
        Some(ShaderStage::Mesh) => "mesh",
        _ => "unknown",
    }
}

pub(super) fn write_opt_hex(out: &mut String, val: Option<u32>) {
    match val {
        Some(v) => {
            let _ = write!(out, "0x{v:x}");
        }
        None => out.push_str("none"),
    }
}

pub(super) fn format_sgpr_list(sgprs: &[u8]) -> String {
    let mut out = String::new();
    for (i, &sgpr) in sgprs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "s{sgpr}");
    }
    out
}

pub(super) fn format_vgpr_list(vgprs: &BTreeSet<u8>) -> String {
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

pub(super) fn format_isg_summary(inputs: &[DxbcSignatureElement]) -> String {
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

pub(in super::super) fn format_osg_summary(outputs: &[DxbcSignatureElement]) -> String {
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

pub(in super::super) fn format_mapped_vgprs_summary(mapped: &HashMap<u8, Input>) -> String {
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

pub(super) fn format_vector_operand(reg: u8, dwords: u8) -> String {
    if dwords <= 1 {
        format!("v{reg}")
    } else {
        format!("v[{reg}:{}]", reg.saturating_add(dwords - 1))
    }
}

pub(super) fn format_table1_summary(table1: &[FssmTable1Entry]) -> String {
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

pub(super) fn format_user_data_summary(user_data: &[FssmUserDataEntry]) -> String {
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

pub(super) fn format_root_sig_summary(root_sig: Option<&NyrsRootSignature>) -> String {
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

pub(super) fn format_scalar_operand(code: u8, dwords: u8) -> String {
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

pub(super) fn format_diag_operand(op: Operand) -> String {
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

pub(super) fn format_diag_operand_redacted(op: Operand) -> String {
    match op {
        Operand::Literal(_) => "lit".to_string(),
        other => format_diag_operand(other),
    }
}

pub(super) fn truncate_diag_ascii(mut s: String, max_chars: usize) -> String {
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
/// separators, raw instruction words, and raw 32-bit literal payloads (non-inline
/// `Operand::Literal(_)` values are redacted as `lit`).
pub(in super::super) fn format_inst_operand_summary(
    inst: &gfx10::Instruction,
    wave64: bool,
) -> String {
    let mnemonic = match inst.name() {
        Some(name) => name.to_string(),
        None => format!("{:?}:0x{:x}", inst.encoding, inst.opcode),
    };
    let mut dsts: Vec<String> = Vec::new();
    let mut srcs: Vec<String> = Vec::new();
    match inst.fields(wave64) {
        Fields::Sop { dst, src, imm } => {
            if let Some(d) = dst {
                dsts.push(format_diag_operand_redacted(d));
            }
            srcs.extend(src.into_iter().map(format_diag_operand_redacted));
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
                dsts.push(format_diag_operand_redacted(d));
            }
            srcs.push(format_diag_operand_redacted(base));
            srcs.push(format_diag_operand_redacted(soffset));
            if offset != 0 {
                srcs.push(format!("off({offset})"));
            }
        }
        Fields::Valu(v) => {
            if let Some(d) = v.dst {
                dsts.push(format_diag_operand_redacted(d));
            }
            if let Some(c) = v.carry {
                dsts.push(format_diag_operand_redacted(c));
            }
            srcs.extend(v.src.into_iter().map(format_diag_operand_redacted));
        }
        Fields::Vintrp { dst, src, attr } => {
            dsts.push(format_diag_operand_redacted(dst));
            srcs.push(format_diag_operand_redacted(src));
            srcs.push(format_diag_operand_redacted(attr));
        }
        Fields::Ds {
            dst, addr, data, ..
        } => {
            if let Some(d) = dst {
                dsts.push(format_diag_operand_redacted(d));
            }
            if let Some(a) = addr {
                srcs.push(format_diag_operand_redacted(a));
            }
            srcs.extend(data.into_iter().map(format_diag_operand_redacted));
        }
        Fields::Buffer {
            data,
            addr,
            rsrc,
            soffset,
            ..
        } => {
            if let Some(d) = data {
                dsts.push(format_diag_operand_redacted(d));
            }
            srcs.push(format_diag_operand_redacted(addr));
            srcs.push(format_diag_operand_redacted(rsrc));
            srcs.push(format_diag_operand_redacted(soffset));
        }
        Fields::Image {
            data,
            addr,
            rsrc,
            sampler,
            ..
        } => {
            dsts.push(format_diag_operand_redacted(data));
            srcs.extend(addr.into_iter().map(format_diag_operand_redacted));
            srcs.push(format_diag_operand_redacted(rsrc));
            if let Some(s) = sampler {
                srcs.push(format_diag_operand_redacted(s));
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
                dsts.push(format_diag_operand_redacted(d));
            }
            if let Some(a) = addr {
                srcs.push(format_diag_operand_redacted(a));
            }
            if let Some(d) = data {
                srcs.push(format_diag_operand_redacted(d));
            }
            if let Some(sa) = saddr {
                srcs.push(format_diag_operand_redacted(sa));
            }
        }
        Fields::Exp { target, src, .. } => {
            dsts.push(format!("exp{target}"));
            for op in src.into_iter().flatten() {
                srcs.push(format_diag_operand_redacted(op));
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

/// Format a bounded, semicolon-delimited symbolic operand window for `err_win_ops=[...]`.
///
/// Each entry uses [`format_inst_operand_summary`] (redacting non-inline literals as
/// `lit`) followed by `@0x<offset>`, with a leading `*` marking `center_in_window`.
pub(in super::super) fn format_spv_err_win_ops_with_cap(
    window: &[gfx10::Instruction],
    center_in_window: usize,
    wave64: bool,
    max_chars: usize,
) -> String {
    let mut out = String::new();
    for (i, inst) in window.iter().enumerate() {
        if i > 0 {
            out.push(';');
        }
        if i == center_in_window {
            out.push('*');
        }
        let summary = format_inst_operand_summary(inst, wave64);
        let _ = write!(out, "{summary}@0x{:x}", inst.offset);
    }
    truncate_diag_ascii(out, max_chars)
}

pub(super) fn format_spv_err_win_ops(
    window: &[gfx10::Instruction],
    center_in_window: usize,
    wave64: bool,
) -> String {
    format_spv_err_win_ops_with_cap(
        window,
        center_in_window,
        wave64,
        MAX_FSSM_SPV_ERR_WIN_OPS_CHARS,
    )
}

pub(in super::super) fn sanitize_diag_error(err: &str) -> String {
    sanitize_diag_error_with_cap(err, MAX_FSSM_DIAG_ERR_CHARS)
}

pub(super) fn sanitize_diag_error_with_cap(err: &str, max_chars: usize) -> String {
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
