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

use std::collections::{BTreeSet, HashSet};
use std::io::Read;

use flate2::read::ZlibDecoder;
use gantry_host_api::pipeline::ShaderStage;
use gfx10_spv::gfx10::{self, Fields, Operand};
use gfx10_spv::io::{Barycentric, Input, Io};
use gfx10_spv::ir::{self, Reg, Value};
use gfx10_spv::spirv::{
    HeapBinding, HeapKind, ParamWidths, RootBlock, RootShape, SgprBinding, VertexOptions,
    emit_fragment_root_with, emit_vertex_root_with,
};

use crate::dxbc::DxbcContainer;
use crate::dxil::parse_dxil_program_header_raw;
use crate::root_sig::{NyrsRootSignature, RootParamMeta};
use crate::shader::ShaderBridgeError;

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
    /// Optional user-data SGPR binding entries parsed from `+0xF0` / `+0xFC`.
    pub user_data: Vec<FssmUserDataEntry>,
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
    let (stage, regions) = xbch_candidate_regions(dxil_bytes)?;
    // Prefer the pre-bitcode extension region when present, then fall back to the
    // post-NOBC tail, keeping decompression strictly bounded to the matched region.
    let region = regions.into_iter().find(|r| contains_xbch_magic(r)).ok_or(
        ShaderBridgeError::Malformed("NOBC DXIL chunk missing XBCH header"),
    )?;
    let (xbch_version, raw) = unpack_xbch_zlib(region, max_uncompressed)?;
    let parsed = parse_fssm_image(&raw)?;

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
    isa: Vec<u8>,
}

fn parse_fssm_image(raw: &[u8]) -> Result<ParsedFssmHeader, ShaderBridgeError> {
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
    let isa = strip_fssm_code_preamble(trimmed);
    let user_data = parse_fssm_user_data(raw, code_off, code_end)?;

    Ok(ParsedFssmHeader {
        version,
        body_len,
        section_count,
        code_off,
        code_size,
        code_end,
        user_data,
        isa: isa.to_vec(),
    })
}

fn parse_fssm_user_data(
    raw: &[u8],
    code_off: usize,
    code_end: usize,
) -> Result<Vec<FssmUserDataEntry>, ShaderBridgeError> {
    // Minimal synthetic headers stop at 0xF0 with ISA immediately following,
    // so only inspect +0xF0/+0xFC when the code section starts at or after 0x100.
    if code_off < FSSM_USER_DATA_HEADER_BYTES || raw.len() < FSSM_USER_DATA_HEADER_BYTES {
        return Ok(Vec::new());
    }

    let user_data_off = read_u32_le(raw, 0xF0);
    let user_data_count = read_u32_le(raw, 0xFC);

    if user_data_off == FSSM_NO_USER_DATA_OFFSET {
        if user_data_count != 0 {
            return Err(ShaderBridgeError::Malformed(
                "FSSM user-data table count non-zero with absent offset sentinel",
            ));
        }
        return Ok(Vec::new());
    }
    if user_data_count == 0 {
        return Ok(Vec::new());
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

    Ok(entries)
}

fn strip_fssm_code_preamble(code: &[u8]) -> &[u8] {
    if code.len() > FSSM_CODE_PREAMBLE_BYTES {
        let hdr = [
            read_u32_le(code, 0x00),
            read_u32_le(code, 0x04),
            read_u32_le(code, 0x08),
            read_u32_le(code, 0x0C),
        ];
        let dw4 = read_u32_le(code, 0x10);
        let dw7 = read_u32_le(code, 0x1C);
        if matches!(hdr, [0, 0, 0, 0] | [1, 1, 0, 0])
            && (dw4 >> 16) == FSSM_PREAMBLE_RECORD_TAG
            && (dw7 >> 16) == FSSM_PREAMBLE_RECORD_TAG
        {
            return &code[FSSM_CODE_PREAMBLE_BYTES..];
        }
    }
    code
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
    let unpacked = unpack_nobc_fssm(dxil_bytes)?;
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
    if !matches!(expected_stage, ShaderStage::Vertex | ShaderStage::Fragment) {
        return Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM stage requires unavailable metadata",
        ));
    }

    // Validate raw decoding upfront and build wave32 SSA IR.
    let _decoded = gfx10::decode(&unpacked.isa)?;
    let mut program = ir::build(&unpacked.isa, false, 256)?;

    validate_stage_exports(&program, expected_stage)?;

    let (real_vgpr_reads, real_sgpr_reads, prim_mask_m0_inits) =
        collect_real_source_reads(&program, expected_stage);
    let (root_block, bindings) =
        build_root_layout_and_bindings(&real_sgpr_reads, &unpacked.user_data, root_sig)?;

    // `gfx10-spv` ignores `m0` when lowering `v_interp_*`, yet rejects
    // `s_mov_b32 m0, s<N>` when `s<N>` has no root-block binding. Once analysis
    // proves `m0` is used solely for `Fields::Vintrp` in a fragment shader and
    // `s<N>` has no other reads, replace those exact 4-byte prolog copies with
    // `s_nop 0` (preserving all byte offsets) and rebuild the IR so `io_inputs`
    // matches the module emitted below.
    if !prim_mask_m0_inits.is_empty() {
        let mut patched_isa = unpacked.isa.clone();
        for off in prim_mask_m0_inits {
            let end = off
                .checked_add(4)
                .filter(|&e| e <= patched_isa.len())
                .ok_or(ShaderBridgeError::Malformed(
                    "NOBC FSSM instruction offset out of bounds",
                ))?;
            patched_isa[off..end].copy_from_slice(&S_NOP_0.to_le_bytes());
        }
        program = ir::build(&patched_isa, false, 256)?;
    }

    let io_inputs = derive_stage_inputs(&program, container, expected_stage, &real_vgpr_reads)?;
    let io = Io {
        inputs: io_inputs,
        interps: Vec::new(),
        exports: Vec::new(),
        initialized_sgprs: None,
    };

    let widths = ParamWidths::default();

    let module = match expected_stage {
        ShaderStage::Vertex => emit_vertex_root_with(
            &program,
            &io,
            &root_block,
            &bindings,
            VertexOptions::default(),
            &widths,
        )?,
        ShaderStage::Fragment => {
            emit_fragment_root_with(&program, &io, &root_block, &bindings, &widths)?
        }
        _ => unreachable!("guarded above"),
    };

    Ok(module.words)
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
                let count = u32::try_from(ranges.len()).ok().filter(|&c| c > 0).ok_or(
                    ShaderBridgeError::Unsupported(
                        "NOBC FSSM user SGPR binding layout unavailable: empty descriptor table",
                    ),
                )?;
                RootShape::Table(count)
            }
            RootParamMeta::ResourceHeap => RootShape::Heap(HeapKind::Resource),
            RootParamMeta::SamplerHeap => RootShape::Heap(HeapKind::Sampler),
        };
        shapes.push(shape);
    }
    Ok(RootBlock::layout(&shapes, !rs.static_samplers.is_empty())?)
}

fn build_root_layout_and_bindings(
    real_sgpr_reads: &BTreeSet<u8>,
    user_data: &[FssmUserDataEntry],
    root_sig: Option<&NyrsRootSignature>,
) -> Result<(RootBlock, Vec<(u8, SgprBinding)>), ShaderBridgeError> {
    if real_sgpr_reads.is_empty() {
        let root_block = match root_sig {
            Some(rs) => root_block_from_nyrs(rs)?,
            None => RootBlock::layout(&[], false)?,
        };
        return Ok((root_block, Vec::new()));
    }
    if user_data.is_empty() {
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
                    if entry.dword_count == 1
                        && entry.root_dword_offset % 2 == 0
                        && ((entry.root_dword_offset / 2) as usize) < ranges.len() =>
                {
                    bindings.push((
                        entry.sgpr_start as u8,
                        SgprBinding::TablePtr32 {
                            field,
                            range: entry.root_dword_offset / 2,
                        },
                    ));
                }
                RootParamMeta::Table { ranges, .. }
                    if entry.dword_count == 2
                        && entry.root_dword_offset % 2 == 0
                        && ((entry.root_dword_offset / 2) as usize) < ranges.len() =>
                {
                    let range = entry.root_dword_offset / 2;
                    bindings.push((
                        entry.sgpr_start as u8,
                        SgprBinding::TableLo { field, range },
                    ));
                    bindings.push((
                        (entry.sgpr_start + 1) as u8,
                        SgprBinding::TableHi { field, range },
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
            let has_user_attrs = container.inputs.iter().any(|el| {
                el.system_value_type == 0
                    && !matches!(
                        el.semantic_name.to_ascii_uppercase().as_str(),
                        "SV_VERTEXID" | "SV_INSTANCEID" | "SV_PRIMITIVEID"
                    )
            });
            for &reg in real_vgpr_reads {
                match reg {
                    0 if !has_user_attrs => {
                        if let Some(val) = find_input(Reg::V(0)) {
                            io_inputs.push((val, Input::VertexId));
                        }
                    }
                    3 if !has_user_attrs => {
                        if let Some(val) = find_input(Reg::V(3)) {
                            io_inputs.push((val, Input::InstanceId));
                        }
                    }
                    _ => {
                        return Err(ShaderBridgeError::Unsupported(
                            "NOBC FSSM vertex VGPR input mapping unavailable",
                        ));
                    }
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
            let mut mapped_bary = BTreeSet::new();
            if let Some(&i_reg) = bary_i.iter().next() {
                if let Some(val) = find_input(Reg::V(i_reg)) {
                    io_inputs.push((
                        val,
                        Input::Barycentric {
                            kind: Barycentric::PerspectiveCenter,
                            index: 0,
                        },
                    ));
                    mapped_bary.insert(i_reg);
                }
            }
            if let Some(&j_reg) = bary_j.iter().next() {
                if let Some(val) = find_input(Reg::V(j_reg)) {
                    io_inputs.push((
                        val,
                        Input::Barycentric {
                            kind: Barycentric::PerspectiveCenter,
                            index: 1,
                        },
                    ));
                    mapped_bary.insert(j_reg);
                }
            }
            for &reg in real_vgpr_reads {
                if !mapped_bary.contains(&reg) {
                    return Err(ShaderBridgeError::Unsupported(
                        "NOBC FSSM fragment VGPR input mapping unavailable",
                    ));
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

/// Identify entry input VGPRs and user SGPRs (`s0..s105`) that are actually read
/// as source operands before being overwritten. This avoids rejecting registers
/// that appear in `program.inputs` solely as inactive-lane old values of a
/// destination write (e.g. `v_mov_b32 v0, 1.0`).
fn collect_real_source_reads(
    program: &ir::Program,
    stage: ShaderStage,
) -> (BTreeSet<u8>, BTreeSet<u8>, Vec<usize>) {
    use std::collections::HashMap;

    // In GFX10.3 fragment shaders, the hardware passes `PRIM_MASK` in an entry
    // SGPR and the prolog copies it into `m0` solely for `v_interp_*`.
    let m0_only_for_vintrp = stage == ShaderStage::Fragment
        && !program.blocks.iter().flat_map(|b| &b.insts).any(|inst| {
            inst.read(Reg::S(M0_SGPR)).is_some()
                && !matches!(inst.fields, Fields::Vintrp { .. })
                && !matches!(
                    (&inst.fields, inst.name()),
                    (
                        Fields::Valu(_),
                        "v_interp_p1ll_f16" | "v_interp_p1lv_f16" | "v_interp_p2_f16"
                    )
                )
        });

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

    let mut phi_args: HashMap<Value, Vec<Value>> = HashMap::new();
    for block in &program.blocks {
        for phi in &block.phis {
            phi_args.insert(phi.value, phi.args.clone());
        }
    }

    let mut read_vgprs = BTreeSet::new();
    let mut read_sgprs = BTreeSet::new();
    let mut prim_mask_m0_inits = Vec::new();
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
                    let is_prim_mask_m0_init = m0_only_for_vintrp
                        && name == "s_mov_b32"
                        && inst.machine.words.len() == 1
                        && matches!(
                            (dst, src.as_slice()),
                            (
                                Some(Operand::Scalar {
                                    code: M0_SGPR,
                                    dwords: 1
                                }),
                                [Operand::Scalar { code, dwords: 1 }]
                            ) if *code < FIRST_SPECIAL_SGPR
                        );
                    if is_prim_mask_m0_init {
                        prim_mask_m0_inits.push(inst.machine.offset);
                        continue;
                    }
                    for &op in src {
                        mark_operand(inst, op, &mut worklist);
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

    (read_vgprs, read_sgprs, prim_mask_m0_inits)
}
