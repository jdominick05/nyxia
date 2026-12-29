use super::super::*;

/// Start offset of the bounded `FSSM` header dword window dumped in `fssm_hdr_diag`.
pub(super) const FSSM_HDR_WINDOW_START: usize = 0xC0;

/// Inclusive offset of the final dword in the `fssm_hdr_diag` window (`0xC0..0x104`).
pub(super) const FSSM_HDR_WINDOW_END_INCLUSIVE: usize = 0x100;

/// Start offset of the extended `FSSM` header dword window (`0x100..0x130`).
const FSSM_HDR_EXT_WINDOW_START: usize = 0x100;

/// Exclusive end offset of the extended `FSSM` header dword window (`0x100..0x130`).
const FSSM_HDR_EXT_WINDOW_END: usize = 0x130;

/// Exclusive end offset of the wider extended `FSSM` header dword window (`0x100..0x160`).
const FSSM_HDR_100_160_END: usize = 0x160;

/// Start offset of the compute non-zero `FSSM` header register window (`0x10..0xC0`).
const FSSM_HDR_NZ_WINDOW_START: usize = 0x10;

/// Exclusive end offset of the compute non-zero `FSSM` header register window (`0x10..0xC0`).
const FSSM_HDR_NZ_WINDOW_END: usize = 0xC0;

/// Start offset of the compute `FSSM` header dword window (`0x04..0x10`).
pub(super) const FSSM_HDR_04_10_START: usize = 0x04;

/// Exclusive end offset of the compute `FSSM` header dword window (`0x04..0x10`).
pub(super) const FSSM_HDR_04_10_END: usize = 0x10;

/// Start offset of the compute extended `FSSM` header dword window (`0x130..0x140`).
const FSSM_HDR_130_140_START: usize = 0x130;

/// Exclusive end offset of the compute extended `FSSM` header dword window (`0x130..0x140`).
const FSSM_HDR_130_140_END: usize = 0x140;

/// Maximum number of LE `u32` dwords formatted in `tail_after_ud=[...]`.
const FSSM_TAIL_AFTER_UD_MAX_DWORDS: usize = 24;

/// Maximum number of non-zero header dword entries formatted in `hdr_nz=[...]`.
const MAX_FSSM_HDR_NZ_ENTRIES: usize = 32;

/// Offset of the `FSSM` Table 1 entry count field (`u32` LE).
pub(in super::super) const FSSM_T1_COUNT_OFFSET: usize = 0xF8;

/// Maximum number of sample dwords read from Table 1 after skipping leading `s_code_end`.
pub(in super::super) const FSSM_T1_SAMPLE_MAX_DWORDS: usize = 40;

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

pub(in super::super) struct FssmExtDiag {
    pub(in super::super) hdr_100_130: String,
    pub(in super::super) hdr_100_160: String,
    pub(in super::super) t1_cnt: u32,
    pub(in super::super) t1_skip: usize,
    pub(in super::super) t1_sample: String,
    pub(in super::super) valid_code_range: bool,
}

pub(super) fn format_bounded_dword_window(raw: &[u8], start: usize, end_limit: usize) -> String {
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

pub(super) fn format_fssm_hdr_nz_window(raw: &[u8], code_off: usize) -> String {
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

pub(super) fn format_fssm_hdr_130_140_window(raw: &[u8], code_off: usize) -> String {
    let limit = raw.len().min(code_off).min(FSSM_HDR_130_140_END);
    format_bounded_dword_window(raw, FSSM_HDR_130_140_START, limit)
}

pub(super) fn format_fssm_tail_after_ud(hdr: FssmDiagHeader, raw: &[u8]) -> String {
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
pub(super) struct FssmPreambleDiag {
    pub(super) len_ok: bool,
    hdr_match: bool,
    pub(super) tag4_match: bool,
    pub(super) tag7_match: bool,
    pub(super) stripped: bool,
}

impl FssmPreambleDiag {
    pub(super) fn format(self, isa_len: usize) -> String {
        format!(
            "len_ok={},hdr_match={},tag4_match={},tag7_match={},stripped={},isa_len=0x{isa_len:x}",
            self.len_ok, self.hdr_match, self.tag4_match, self.tag7_match, self.stripped,
        )
    }
}

pub(in super::super) fn is_recognized_preamble_hdr(
    pre_hdr: [u32; 4],
    stage: Option<ShaderStage>,
) -> bool {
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

pub(super) fn inspect_fssm_code_preamble<'a>(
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

/// Returns `true` only when `[hdr.code_off, hdr.code_end)` is strictly in bounds
/// of `raw`, non-empty, starts at or after the `0xF0` minimum header, and matches
/// the raw header's `code_off` (`+0xC0`), `code_size` (`+0xC8`), and `code_end` (`+0xE8`), which a
/// shader without a binding table leaves unset.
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
        && (raw_code_end == hdr.code_end || has_no_binding_table(raw, hdr.code_off, hdr.code_end))
        && hdr.code_off.checked_add(raw_code_size) == Some(hdr.code_end)
}

pub(super) fn read_fssm_t1_count(hdr: FssmDiagHeader, raw: &[u8]) -> u32 {
    if raw.len().min(hdr.code_off) >= FSSM_T1_COUNT_OFFSET + 4 {
        read_u32_le(raw, FSSM_T1_COUNT_OFFSET)
    } else {
        0
    }
}

pub(in super::super) fn extract_fssm_ext_diag(hdr: FssmDiagHeader, raw: &[u8]) -> FssmExtDiag {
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

pub(super) fn extract_fssm_ud_sample(
    hdr: FssmDiagHeader,
    raw: &[u8],
    valid_code_range: bool,
) -> String {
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
