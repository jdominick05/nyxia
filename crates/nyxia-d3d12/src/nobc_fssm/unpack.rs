use super::*;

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
    pub(super) fn sgpr_span(self) -> Option<(u8, u32)> {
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

pub(super) fn unpack_nobc_fssm_with_diag_ctx(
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
    let code_end = if code_end != computed_end && has_no_binding_table(raw, code_off, computed_end)
    {
        computed_end
    } else {
        code_end
    };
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

/// Whether the header says that the shader binds nothing. Every other image stores the end of
/// its code at `+0xE8`, where its binding table starts; a shader without bindings has no table and
/// leaves that 64-bit field unset, as it does the user-data offset, and counts no entries. The
/// code must still end in its `s_code_end` pad.
pub(super) fn has_no_binding_table(raw: &[u8], code_off: usize, computed_end: usize) -> bool {
    if code_off < FSSM_USER_DATA_HEADER_BYTES || raw.len() < FSSM_USER_DATA_HEADER_BYTES {
        return false;
    }
    let unset = [0xE8, 0xEC, 0xF0, 0xF4]
        .into_iter()
        .all(|at| read_u32_le(raw, at) == FSSM_NO_USER_DATA_OFFSET);
    unset
        && read_u32_le(raw, FSSM_T1_COUNT_OFFSET) == 0
        && read_u32_le(raw, 0xFC) == 0
        && raw
            .get(computed_end..computed_end.saturating_add(FSSM_TABLE1_CODE_END_BYTES))
            .is_some_and(|pad| pad.chunks_exact(4).all(|w| w == S_CODE_END.to_le_bytes()))
}

/// Minimum raw SGPR index accepted in `FSSM` Table 1 for `ShaderStage::Mesh`.
const FSSM_MESH_TABLE1_SGPR_BASE: u8 = 8;

/// Hardware SGPR bias added to `FSSM` Table 1 entries for `ShaderStage::Mesh`.
const FSSM_MESH_TABLE1_SGPR_BIAS: u8 = 8;

fn parse_fssm_user_data(
    raw: &[u8],
    code_off: usize,
    code_end: usize,
    stage: Option<ShaderStage>,
    section_count: u32,
    root_sig: Option<&NyrsRootSignature>,
) -> Result<FssmUserDataSource, ShaderBridgeError> {
    let res = parse_fssm_user_data_inner(raw, code_off, code_end, stage);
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

fn resolve_table1_sgpr_start(
    raw_sgpr_start: u8,
    stage: Option<ShaderStage>,
) -> Result<u8, ShaderBridgeError> {
    if stage == Some(ShaderStage::Mesh) {
        if raw_sgpr_start < FSSM_MESH_TABLE1_SGPR_BASE {
            return Err(ShaderBridgeError::Malformed(
                "FSSM Table 1 mesh SGPR overlaps system SGPRs",
            ));
        }
        raw_sgpr_start
            .checked_add(FSSM_MESH_TABLE1_SGPR_BIAS)
            .ok_or(ShaderBridgeError::Malformed(
                "FSSM Table 1 SGPR range out of bounds",
            ))
    } else {
        Ok(raw_sgpr_start)
    }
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
    stage: Option<ShaderStage>,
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
                let (raw_sgpr_start, param_index) = unpack_table1_sgpr_param(dw4)?;
                let sgpr_start = resolve_table1_sgpr_start(raw_sgpr_start, stage)?;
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
                let (raw_sgpr_start, param_index) = unpack_table1_sgpr_param(dw4)?;
                let sgpr_start = resolve_table1_sgpr_start(raw_sgpr_start, stage)?;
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
                let (raw_sgpr_start, param_index) = unpack_table1_sgpr_param(dw4)?;
                let sgpr_start = resolve_table1_sgpr_start(raw_sgpr_start, stage)?;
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
                let (raw_sgpr_start, hint_param) = unpack_table1_sgpr_param(dw4)?;
                let sgpr_start = resolve_table1_sgpr_start(raw_sgpr_start, stage)?;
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
                let (raw_sgpr_start, hint_param) = unpack_table1_sgpr_param(dw4)?;
                let sgpr_start = resolve_table1_sgpr_start(raw_sgpr_start, stage)?;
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
    stage: Option<ShaderStage>,
) -> Result<FssmUserDataSource, ShaderBridgeError> {
    // Minimal synthetic headers stop at 0xF0 with ISA immediately following,
    // so only inspect +0xF0/+0xF8/+0xFC when the code section starts at or after 0x100.
    if code_off < FSSM_USER_DATA_HEADER_BYTES || raw.len() < FSSM_USER_DATA_HEADER_BYTES {
        return Ok(FssmUserDataSource::Legacy(Vec::new()));
    }

    let user_data_off = read_u32_le(raw, 0xF0);
    let t1_cnt = read_u32_le(raw, FSSM_T1_COUNT_OFFSET);
    if let Some((t1_base, cnt)) = has_fssm_table1_layout(raw, code_end, user_data_off, t1_cnt)? {
        return parse_fssm_table1(raw, t1_base, cnt, stage).map(FssmUserDataSource::Table1);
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

pub(super) fn has_unrecognized_fssm_preamble(code: &[u8], stage: Option<ShaderStage>) -> bool {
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
pub(super) struct FssmComputeMeta {
    pub(super) user_sgpr: u8,
    pub(super) tgid_x_sgpr: Option<u8>,
    pub(super) tgid_y_sgpr: Option<u8>,
    pub(super) tgid_z_sgpr: Option<u8>,
    pub(super) tg_size_sgpr: Option<u8>,
    pub(super) tidig_comp_cnt: u8,
    pub(super) rsrc2: u32,
    pub(super) rsrc2_lds_bytes: u32,
    pub(super) local_size: [u32; 3],
    pub(super) system_sgpr_end: u8,
}

impl FssmComputeMeta {
    #[inline]
    pub(super) fn is_system_sgpr(self, sgpr: u8) -> bool {
        sgpr >= self.user_sgpr && sgpr < self.system_sgpr_end
    }
}

pub(super) fn parse_fssm_compute_meta(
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

pub(super) fn compute_lds_bytes(
    program: &ir::Program,
    rsrc2_lds_bytes: u32,
) -> Result<u32, ShaderBridgeError> {
    let ds_names: Vec<&str> = program
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|inst| matches!(inst.fields, Fields::Ds { .. }))
        .map(|inst| inst.name())
        .collect();
    if ds_names.is_empty() {
        Ok(0)
    } else if rsrc2_lds_bytes == 0 {
        if ds_names.iter().all(|name| is_lane_only_ds(name)) {
            Ok(0)
        } else {
            Ok(COMPUTE_LDS_FALLBACK_BYTES)
        }
    } else if rsrc2_lds_bytes <= MAX_COMPUTE_LDS_BYTES {
        Ok(rsrc2_lds_bytes)
    } else {
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM compute LDS size exceeds 64 KiB",
        ))
    }
}

pub(super) fn trim_trailing_code_end(code: &[u8]) -> &[u8] {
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

pub(super) fn read_u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}
