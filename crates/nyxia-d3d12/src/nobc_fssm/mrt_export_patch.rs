//! Fragment MRT export patch table (`FSSM` v0x101) and `OSG1` color output kinds.
//!
//! `FSSM` v0x101 fragment shaders may carry a patch table in their header that
//! replaces baked 16-bit compressed `mrt0..7` exports (Variant 4, `FP16_ABGR`,
//! containing `v_cvt_pkrtz_f16_f32` + `exp mrtN compr`) with uncompressed
//! 32-bit exports (Variant 9, `32_ABGR`, containing `s_nop 0` padding + a
//! single `exp mrtN` with `compr == 0`). Applying Variant 9 before decode
//! preserves full 32-bit precision for float targets and raw bit patterns for
//! integer targets.
//!
//! Header layout (`unpacked.raw`):
//! - `+0x25C` (`u32` LE): patch size in dwords (must equal `6`, i.e. 24 bytes).
//! - `+0x260`: array of up to 8 entries, stride `4 + 10 * 40 = 0x194` bytes:
//!   - `+0x00` (`u32` LE): `dw_off` measured from `code_off + 0x10` (after the
//!     4 zero header dwords of the `0x28`-byte `0xD580`-tagged preamble;
//!     `0xFFFF_FFFF` terminates the table).
//!   - `+0x04 + i * 40`: 24-byte instruction sequence for format variant `i`
//!     (`i = 4`: `FP16_ABGR`, `i = 9`: `32_ABGR`).
//!
//! Because `unpack.rs` strips the full `0x28`-byte `0xD580`-tagged preamble
//! from `raw[code_off..code_end]` to produce `unpacked.isa`, each table offset
//! translates into `unpacked.isa` via:
//! `isa_byte_off = (dw_off + 4) * 4 - 0x28` (checked arithmetic).
//!
//! All entries are validated strictly before `unpacked.isa` is mutated so any
//! unrecognized or mismatched table fails safe with zero modifications.

use gantry_host_api::pipeline::ShaderStage;
use gfx10_spv::ColorOutputKind;

use crate::dxbc::DxbcSignatureElement;
use crate::shader::ShaderBridgeError;

use super::{
    FSSM_CODE_PREAMBLE_BYTES, FSSM_PREAMBLE_RECORD_TAG, S_NOP_0, UnpackedFssm, read_u32_le,
    trim_trailing_code_end,
};

/// Minimum `code_off` required for the `FSSM` v0x101 fragment MRT patch table.
const FSSM_MRT_PATCH_MIN_CODE_OFF: usize = 0xEF8;

/// Offset of the `u32` LE patch length (in dwords) in the `FSSM` header.
const FSSM_MRT_PATCH_DWORDS_OFFSET: usize = 0x25C;

/// Start offset of the `FSSM` v0x101 fragment MRT export patch table.
const FSSM_MRT_PATCH_TABLE_OFFSET: usize = 0x260;

/// Expected patch length in dwords (`6` dwords = `24` bytes).
const FSSM_MRT_PATCH_EXPECTED_DWORDS: u32 = 6;

/// Byte length of each validated patch sequence (`6 * 4`).
const FSSM_MRT_PATCH_BYTES: usize = (FSSM_MRT_PATCH_EXPECTED_DWORDS as usize) * 4;

/// Byte stride between adjacent format variants within one patch table entry.
const FSSM_MRT_PATCH_VARIANT_STRIDE: usize = 40;

/// Number of format variants stored per patch table entry.
const FSSM_MRT_PATCH_VARIANT_COUNT: usize = 10;

/// Byte stride between adjacent MRT entries (`4 + 10 * 40 = 0x194`).
const FSSM_MRT_PATCH_ENTRY_STRIDE: usize =
    4 + FSSM_MRT_PATCH_VARIANT_COUNT * FSSM_MRT_PATCH_VARIANT_STRIDE;

/// Variant index for baked `FP16_ABGR` compressed MRT export.
const FSSM_MRT_PATCH_VARIANT_FP16_ABGR: usize = 4;

/// Variant index for replacement `32_ABGR` uncompressed MRT export.
const FSSM_MRT_PATCH_VARIANT_32_ABGR: usize = 9;

/// Sentinel dword offset terminating the MRT export patch table.
const FSSM_MRT_PATCH_SENTINEL: u32 = 0xFFFF_FFFF;

/// Maximum number of MRT entries walked in the patch table.
const FSSM_MRT_PATCH_MAX_ENTRIES: usize = 8;

/// Number of leading zero header dwords before `dw_off = 0` (`code_off + 0x10`).
const FSSM_MRT_PATCH_BASE_HEADER_DWORDS: usize = 4;

/// Byte length of the leading zero header dwords in the `0x28`-byte preamble.
const FSSM_MRT_PATCH_BASE_HEADER_BYTES: usize = FSSM_MRT_PATCH_BASE_HEADER_DWORDS * 4;

/// Top 6 opcode bits identifying a GFX10 `exp` instruction (`0xF800_0000` class).
const GFX10_EXP_TOP6: u32 = 0x3E;

/// `D3D_REGISTER_COMPONENT_TYPE` numeric codes from `OSG1`/`OSGN`.
const DXBC_COMPONENT_UINT32: u32 = 1;
const DXBC_COMPONENT_SINT32: u32 = 2;

/// Patch baked `FP16_ABGR` (Variant 4) fragment MRT export sequences in
/// `unpacked.isa` to their uncompressed `32_ABGR` (Variant 9) equivalents.
///
/// Returns the number of patched MRT slots, or `0` (leaving `unpacked.isa`
/// untouched) whenever the stage is not `Fragment`, no valid patch table or
/// stripped `0x28`-byte `0xD580` zero-header preamble is present, or any entry
/// fails strict atomic validation.
pub(super) fn patch_fragment_mrt_exports(unpacked: &mut UnpackedFssm, stage: ShaderStage) -> usize {
    if stage != ShaderStage::Fragment {
        return 0;
    }
    if unpacked.code_off < FSSM_MRT_PATCH_MIN_CODE_OFF
        || unpacked.code_end < unpacked.code_off
        || unpacked.raw.len() < unpacked.code_end
    {
        return 0;
    }
    if read_u32_le(&unpacked.raw, FSSM_MRT_PATCH_DWORDS_OFFSET) != FSSM_MRT_PATCH_EXPECTED_DWORDS {
        return 0;
    }

    // Confirm `unpack.rs` stripped the exact `0x28`-byte `0xD580`-tagged
    // preamble with a 4-dword zero header so `dw_off` translates reliably from
    // `code_off + 0x10` into `unpacked.isa`.
    let raw_code = &unpacked.raw[unpacked.code_off..unpacked.code_end];
    let trimmed = trim_trailing_code_end(raw_code);
    let Some(expected_trimmed_len) = unpacked.isa.len().checked_add(FSSM_CODE_PREAMBLE_BYTES)
    else {
        return 0;
    };
    if trimmed.len() != expected_trimmed_len || trimmed.len() <= FSSM_CODE_PREAMBLE_BYTES {
        return 0;
    }
    if !trimmed[..FSSM_MRT_PATCH_BASE_HEADER_BYTES]
        .iter()
        .all(|&b| b == 0)
    {
        return 0;
    }
    let dw4 = read_u32_le(trimmed, 0x10);
    let dw7 = read_u32_le(trimmed, 0x1C);
    if (dw4 >> 16) != FSSM_PREAMBLE_RECORD_TAG || (dw7 >> 16) != FSSM_PREAMBLE_RECORD_TAG {
        return 0;
    }

    let mut patches: Vec<(usize, [u8; FSSM_MRT_PATCH_BYTES])> = Vec::new();
    let mut pos = FSSM_MRT_PATCH_TABLE_OFFSET;

    for _ in 0..FSSM_MRT_PATCH_MAX_ENTRIES {
        let Some(dw_off_end) = pos.checked_add(4) else {
            return 0;
        };
        if dw_off_end > unpacked.code_off {
            break;
        }
        let dw_off = read_u32_le(&unpacked.raw, pos);
        if dw_off == FSSM_MRT_PATCH_SENTINEL {
            break;
        }

        let Some(entry_end) = pos.checked_add(FSSM_MRT_PATCH_ENTRY_STRIDE) else {
            return 0;
        };
        if entry_end > unpacked.code_off {
            return 0;
        }

        let v4_start = pos + 4 + FSSM_MRT_PATCH_VARIANT_FP16_ABGR * FSSM_MRT_PATCH_VARIANT_STRIDE;
        let v9_start = pos + 4 + FSSM_MRT_PATCH_VARIANT_32_ABGR * FSSM_MRT_PATCH_VARIANT_STRIDE;
        let v4 = &unpacked.raw[v4_start..v4_start + FSSM_MRT_PATCH_BYTES];
        let v9 = &unpacked.raw[v9_start..v9_start + FSSM_MRT_PATCH_BYTES];

        let Some(isa_byte_off) = (dw_off as usize)
            .checked_add(FSSM_MRT_PATCH_BASE_HEADER_DWORDS)
            .and_then(|d| d.checked_mul(4))
            .and_then(|off| off.checked_sub(FSSM_CODE_PREAMBLE_BYTES))
        else {
            return 0;
        };
        let Some(isa_byte_end) = isa_byte_off.checked_add(FSSM_MRT_PATCH_BYTES) else {
            return 0;
        };
        if isa_byte_end > unpacked.isa.len() {
            return 0;
        }

        if &unpacked.isa[isa_byte_off..isa_byte_end] != v4 {
            return 0;
        }
        if !is_valid_uncompressed_mrt_export_patch(v9) {
            return 0;
        }
        if patches.iter().any(|&(prev_off, _)| {
            prev_off < isa_byte_end && isa_byte_off < prev_off + FSSM_MRT_PATCH_BYTES
        }) {
            return 0;
        }

        let mut v9_bytes = [0u8; FSSM_MRT_PATCH_BYTES];
        v9_bytes.copy_from_slice(v9);
        patches.push((isa_byte_off, v9_bytes));
        pos = entry_end;
    }

    for &(isa_byte_off, ref v9_bytes) in &patches {
        unpacked.isa[isa_byte_off..isa_byte_off + FSSM_MRT_PATCH_BYTES].copy_from_slice(v9_bytes);
    }
    patches.len()
}

/// Validate that a 24-byte Variant 9 patch contains only `s_nop 0` padding and
/// exactly one 2-dword uncompressed `exp mrt0..7` instruction.
fn is_valid_uncompressed_mrt_export_patch(patch: &[u8]) -> bool {
    if patch.len() != FSSM_MRT_PATCH_BYTES {
        return false;
    }
    let dwords = [
        read_u32_le(patch, 0),
        read_u32_le(patch, 4),
        read_u32_le(patch, 8),
        read_u32_le(patch, 12),
        read_u32_le(patch, 16),
        read_u32_le(patch, 20),
    ];

    let mut k = 0usize;
    let mut exp_count = 0usize;
    while k < dwords.len() {
        let w = dwords[k];
        if w == S_NOP_0 {
            k += 1;
        } else if (w >> 26) == GFX10_EXP_TOP6 && k + 1 < dwords.len() {
            let compr = (w >> 10) & 1;
            let target = (w >> 4) & 0x3F;
            if compr != 0 || target > 7 {
                return false;
            }
            exp_count += 1;
            k += 2;
        } else {
            return false;
        }
    }

    k == dwords.len() && exp_count == 1
}

/// Derive per-slot [`ColorOutputKind`] entries for fragment `mrt0..7` from
/// `OSG1`/`OSGN` `SV_Target` output signature elements.
///
/// Keyed by `semantic_index` (`0..8`), mapping `D3D_REGISTER_COMPONENT_TYPE`
/// (`1` = `Uint`, `2` = `Sint`, otherwise `Float`). Fails closed on duplicate
/// `SV_Target` indices or indices `>= 8`. Non-`SV_Target` semantics are ignored.
pub(super) fn derive_fragment_color_output_kinds(
    outputs: &[DxbcSignatureElement],
) -> Result<[ColorOutputKind; 8], ShaderBridgeError> {
    let mut kinds = [ColorOutputKind::Float; 8];
    let mut seen = [false; 8];
    for el in outputs {
        if !el.semantic_name.eq_ignore_ascii_case("SV_Target") {
            continue;
        }
        let slot = usize::try_from(el.semantic_index)
            .ok()
            .filter(|&s| s < kinds.len())
            .ok_or(ShaderBridgeError::Malformed(
                "NOBC FSSM SV_Target semantic index out of range",
            ))?;
        if seen[slot] {
            return Err(ShaderBridgeError::Malformed(
                "NOBC FSSM duplicate SV_Target semantic index",
            ));
        }
        seen[slot] = true;
        kinds[slot] = match el.component_type {
            DXBC_COMPONENT_UINT32 => ColorOutputKind::Uint,
            DXBC_COMPONENT_SINT32 => ColorOutputKind::Sint,
            _ => ColorOutputKind::Float,
        };
    }
    Ok(kinds)
}

#[cfg(test)]
mod tests {
    use std::io::Write as _;
    use std::process::{Command, Stdio};

    use flate2::Compression;
    use flate2::write::ZlibEncoder;

    use super::*;
    use crate::dxbc::parse_dxbc_container;
    use crate::nobc_fssm::{
        FSSM_MAGIC, FSSM_VERSION, NOBC_MAGIC, S_ENDPGM, XBCH_HEADER_BYTES, XBCH_MAGIC,
        XBCH_VERSION, compile_nobc_fssm_to_spirv,
    };

    const FSSM_NO_USER_DATA_OFFSET: u32 = 0xDEAD_BEEF;

    /// Valid `0x28`-byte (10-dword) fragment preamble with 4 zero header dwords
    /// and two `0xD580`-tagged 12-byte metadata records.
    const FRAG_ZERO_PREAMBLE: [u32; 10] = [
        0,
        0,
        0,
        0,
        FSSM_PREAMBLE_RECORD_TAG << 16,
        0,
        0,
        FSSM_PREAMBLE_RECORD_TAG << 16,
        0,
        0,
    ];

    /// Dword delta between `code_off + 0x10` (`dw_off = 0`) and the first byte
    /// of post-preamble-strip `unpacked.isa` (`code_off + 0x28`).
    const PREAMBLE_TAIL_DWORDS: u32 =
        ((FSSM_CODE_PREAMBLE_BYTES - FSSM_MRT_PATCH_BASE_HEADER_BYTES) / 4) as u32;

    fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
        0x7E00_0000 | (vdst << 17) | (op << 9) | src0
    }

    fn v_mov_b32(vdst: u32, src0: u32) -> u32 {
        vop1(0x01, vdst, src0)
    }

    fn v_cvt_pkrtz_f16_f32(vdst: u32, src0: u32, vsrc1: u32) -> u32 {
        (0x2F << 25) | (vdst << 17) | (vsrc1 << 9) | src0
    }

    fn exp_words(target: u32, en: u32, compr: bool, done: bool, vm: bool, v: [u32; 4]) -> [u32; 2] {
        [
            0xF800_0000
                | (u32::from(vm) << 12)
                | (u32::from(done) << 11)
                | (u32::from(compr) << 10)
                | (target << 4)
                | en,
            v[0] | (v[1] << 8) | (v[2] << 16) | (v[3] << 24),
        ]
    }

    fn dwords_to_bytes<const N: usize>(words: [u32; N]) -> Vec<u8> {
        let mut out = Vec::with_capacity(N * 4);
        for w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    fn words_to_bytes(words: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(words.len() * 4);
        for w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    fn build_sig_chunk(elems: &[(&str, u32, u32, u32, u32, u8, u8)]) -> Vec<u8> {
        let table_len = 8 + elems.len() * 32;
        let mut chunk = vec![0u8; table_len];
        chunk[0..4].copy_from_slice(&(elems.len() as u32).to_le_bytes());
        chunk[4..8].copy_from_slice(&8u32.to_le_bytes());
        for (i, &(name, sem_idx, sv_ty, comp_ty, reg, mask, rw_mask)) in elems.iter().enumerate() {
            let name_off = chunk.len() as u32;
            chunk.extend_from_slice(name.as_bytes());
            chunk.push(0);
            let base = 8 + i * 32;
            chunk[base + 4..base + 8].copy_from_slice(&name_off.to_le_bytes());
            chunk[base + 8..base + 12].copy_from_slice(&sem_idx.to_le_bytes());
            chunk[base + 12..base + 16].copy_from_slice(&sv_ty.to_le_bytes());
            chunk[base + 16..base + 20].copy_from_slice(&comp_ty.to_le_bytes());
            chunk[base + 20..base + 24].copy_from_slice(&reg.to_le_bytes());
            chunk[base + 24] = mask;
            chunk[base + 25] = rw_mask;
        }
        chunk
    }

    fn build_dxbc(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"DXBC");
        buf.extend_from_slice(&[0u8; 16]); // digest
        buf.extend_from_slice(&1u32.to_le_bytes()); // version
        buf.extend_from_slice(&0u32.to_le_bytes()); // total_size placeholder
        buf.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
        let off_table_pos = buf.len();
        buf.resize(off_table_pos + chunks.len() * 4, 0);
        for (i, &(fourcc, payload)) in chunks.iter().enumerate() {
            let off = buf.len() as u32;
            buf[off_table_pos + i * 4..off_table_pos + i * 4 + 4]
                .copy_from_slice(&off.to_le_bytes());
            buf.extend_from_slice(fourcc);
            buf.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            buf.extend_from_slice(payload);
        }
        let total = buf.len() as u32;
        buf[24..28].copy_from_slice(&total.to_le_bytes());
        buf
    }

    fn write_patch_entry(raw: &mut [u8], idx: usize, dw_off: u32, v4: [u32; 6], v9: [u32; 6]) {
        let pos = FSSM_MRT_PATCH_TABLE_OFFSET + idx * FSSM_MRT_PATCH_ENTRY_STRIDE;
        raw[pos..pos + 4].copy_from_slice(&dw_off.to_le_bytes());
        let v4_off = pos + 4 + FSSM_MRT_PATCH_VARIANT_FP16_ABGR * FSSM_MRT_PATCH_VARIANT_STRIDE;
        raw[v4_off..v4_off + FSSM_MRT_PATCH_BYTES].copy_from_slice(&dwords_to_bytes(v4));
        let v9_off = pos + 4 + FSSM_MRT_PATCH_VARIANT_32_ABGR * FSSM_MRT_PATCH_VARIANT_STRIDE;
        raw[v9_off..v9_off + FSSM_MRT_PATCH_BYTES].copy_from_slice(&dwords_to_bytes(v9));
    }

    fn write_patch_sentinel(raw: &mut [u8], idx: usize) {
        let pos = FSSM_MRT_PATCH_TABLE_OFFSET + idx * FSSM_MRT_PATCH_ENTRY_STRIDE;
        raw[pos..pos + 4].copy_from_slice(&FSSM_MRT_PATCH_SENTINEL.to_le_bytes());
    }

    fn build_synthetic_patchable_fssm_dxbc(
        isa_body_words: &[u32],
        entries: &[(u32, [u32; 6], [u32; 6])],
        osg1_elems: &[(&str, u32, u32, u32, u32, u8, u8)],
    ) -> (Vec<u8>, Vec<u8>) {
        let mut raw_code_words =
            Vec::with_capacity(FRAG_ZERO_PREAMBLE.len() + isa_body_words.len());
        raw_code_words.extend_from_slice(&FRAG_ZERO_PREAMBLE);
        raw_code_words.extend_from_slice(isa_body_words);
        let raw_code = words_to_bytes(&raw_code_words);
        let code_off = FSSM_MRT_PATCH_MIN_CODE_OFF;
        let code_size = raw_code.len();
        let code_end = code_off + code_size;
        let mut fssm = vec![0u8; code_end];
        fssm[0x00..0x04].copy_from_slice(&FSSM_MAGIC);
        fssm[0x04..0x08].copy_from_slice(&FSSM_VERSION.to_le_bytes());
        fssm[0x08..0x0C].copy_from_slice(&((code_end - 16) as u32).to_le_bytes());
        fssm[0x10..0x14].copy_from_slice(&3u32.to_le_bytes());
        fssm[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
        fssm[0xC8..0xCC].copy_from_slice(&(code_size as u32).to_le_bytes());
        fssm[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
        fssm[0xF0..0xF4].copy_from_slice(&FSSM_NO_USER_DATA_OFFSET.to_le_bytes());
        fssm[FSSM_MRT_PATCH_DWORDS_OFFSET..FSSM_MRT_PATCH_DWORDS_OFFSET + 4]
            .copy_from_slice(&FSSM_MRT_PATCH_EXPECTED_DWORDS.to_le_bytes());
        for (i, &(dw_off, v4, v9)) in entries.iter().enumerate() {
            write_patch_entry(&mut fssm, i, dw_off, v4, v9);
        }
        write_patch_sentinel(&mut fssm, entries.len());
        fssm[code_off..code_end].copy_from_slice(&raw_code);

        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&fssm).expect("zlib write");
        let compressed = enc.finish().expect("zlib finish");

        let mut xbch = vec![0u8; XBCH_HEADER_BYTES + compressed.len()];
        xbch[0x00..0x04].copy_from_slice(&XBCH_MAGIC);
        xbch[0x04..0x08].copy_from_slice(&XBCH_VERSION.to_le_bytes());
        xbch[0x08..0x0C].copy_from_slice(&(compressed.len() as u32).to_le_bytes());
        xbch[0x10..0x14].copy_from_slice(&(fssm.len() as u32).to_le_bytes());
        xbch[XBCH_HEADER_BYTES..].copy_from_slice(&compressed);

        let program_version = 6u32 << 4; // Fragment (stage_kind = 0), SM 6.0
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

        let osg1 = build_sig_chunk(osg1_elems);
        let dxbc = build_dxbc(&[(b"OSG1", &osg1), (b"DXIL", &dxil)]);
        (dxbc, dxil)
    }

    fn validate_spirv_if_available(words: &[u32]) {
        let bytes = words_to_bytes(words);
        if let Ok(mut child) = Command::new("spirv-val")
            .arg("--target-env")
            .arg("vulkan1.3")
            .arg("-")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            child
                .stdin
                .as_mut()
                .expect("spirv-val stdin")
                .write_all(&bytes)
                .expect("write spirv-val stdin");
            let out = child.wait_with_output().expect("wait spirv-val");
            assert!(
                out.status.success(),
                "spirv-val failed: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    #[derive(Debug, PartialEq, Eq)]
    enum OutputVecKind {
        Float4,
        Uint4,
        Sint4,
    }

    fn inspect_fragment_spirv(
        words: &[u32],
    ) -> (
        usize,
        std::collections::BTreeMap<u32, OutputVecKind>,
        Vec<(u32, u32)>,
    ) {
        use std::collections::{BTreeMap, HashMap};

        const OP_EXT_INST_IMPORT: u32 = 11;
        const OP_EXT_INST: u32 = 12;
        const OP_TYPE_INT: u32 = 21;
        const OP_TYPE_FLOAT: u32 = 22;
        const OP_TYPE_VECTOR: u32 = 23;
        const OP_TYPE_POINTER: u32 = 32;
        const OP_VARIABLE: u32 = 59;
        const OP_DECORATE: u32 = 71;
        const OP_CONVERT_F_TO_U: u32 = 109;
        const OP_CONVERT_F_TO_S: u32 = 110;
        const OP_CONVERT_S_TO_F: u32 = 111;
        const OP_CONVERT_U_TO_F: u32 = 112;
        const SC_OUTPUT: u32 = 3;
        const DEC_LOCATION: u32 = 30;
        const GLSL_UNPACK_HALF_2X16: u32 = 58;

        let mut glsl_ext_id = None;
        let mut unpack_half_count = 0usize;
        let mut scalar_kinds: HashMap<u32, &'static str> = HashMap::new();
        let mut vec_kinds: HashMap<u32, OutputVecKind> = HashMap::new();
        let mut output_ptrs: HashMap<u32, u32> = HashMap::new();
        let mut output_vars: HashMap<u32, u32> = HashMap::new();
        let mut locations: HashMap<u32, u32> = HashMap::new();
        let mut conv_ops = Vec::new();

        let mut at = 5usize;
        while at < words.len() {
            let hdr = words[at];
            let wc = (hdr >> 16) as usize;
            let op = hdr & 0xFFFF;
            let ops = &words[at + 1..at + wc];
            match op {
                OP_EXT_INST_IMPORT => {
                    let bytes: Vec<u8> = ops[1..].iter().flat_map(|w| w.to_le_bytes()).collect();
                    if bytes.starts_with(b"GLSL.std.450\0") {
                        glsl_ext_id = Some(ops[0]);
                    }
                }
                OP_EXT_INST => {
                    if glsl_ext_id == Some(ops[2]) && ops[3] == GLSL_UNPACK_HALF_2X16 {
                        unpack_half_count += 1;
                    }
                }
                OP_TYPE_FLOAT if ops[1] == 32 => {
                    scalar_kinds.insert(ops[0], "f32");
                }
                OP_TYPE_INT if ops[1] == 32 => {
                    scalar_kinds.insert(ops[0], if ops[2] == 0 { "u32" } else { "i32" });
                }
                OP_TYPE_VECTOR if ops[2] == 4 => {
                    if let Some(&sk) = scalar_kinds.get(&ops[1]) {
                        let vk = match sk {
                            "f32" => OutputVecKind::Float4,
                            "u32" => OutputVecKind::Uint4,
                            "i32" => OutputVecKind::Sint4,
                            _ => unreachable!(),
                        };
                        vec_kinds.insert(ops[0], vk);
                    }
                }
                OP_TYPE_POINTER if ops[1] == SC_OUTPUT => {
                    output_ptrs.insert(ops[0], ops[2]);
                }
                OP_VARIABLE if ops[2] == SC_OUTPUT => {
                    output_vars.insert(ops[1], ops[0]);
                }
                OP_DECORATE if ops[1] == DEC_LOCATION => {
                    locations.insert(ops[0], ops[2]);
                }
                OP_CONVERT_F_TO_U | OP_CONVERT_F_TO_S | OP_CONVERT_S_TO_F | OP_CONVERT_U_TO_F => {
                    conv_ops.push((op, ops[1]));
                }
                _ => {}
            }
            at += wc;
        }

        let mut by_loc = BTreeMap::new();
        for (&var_id, &ptr_ty) in &output_vars {
            if let Some(&loc) = locations.get(&var_id)
                && let Some(&pointee) = output_ptrs.get(&ptr_ty)
                && let Some(kind) = vec_kinds.get(&pointee)
            {
                let k = match kind {
                    OutputVecKind::Float4 => OutputVecKind::Float4,
                    OutputVecKind::Uint4 => OutputVecKind::Uint4,
                    OutputVecKind::Sint4 => OutputVecKind::Sint4,
                };
                by_loc.insert(loc, k);
            }
        }
        (unpack_half_count, by_loc, conv_ops)
    }

    fn make_unpacked_for_unit_test(
        preamble: [u32; 10],
        isa_body: Vec<u8>,
        entries: &[(u32, [u32; 6], [u32; 6])],
    ) -> UnpackedFssm {
        let preamble_bytes = dwords_to_bytes(preamble);
        let code_off = FSSM_MRT_PATCH_MIN_CODE_OFF;
        let code_size = preamble_bytes.len() + isa_body.len();
        let code_end = code_off + code_size;
        let mut raw = vec![0u8; code_end];
        raw[FSSM_MRT_PATCH_DWORDS_OFFSET..FSSM_MRT_PATCH_DWORDS_OFFSET + 4]
            .copy_from_slice(&FSSM_MRT_PATCH_EXPECTED_DWORDS.to_le_bytes());
        for (i, &(dw_off, v4, v9)) in entries.iter().enumerate() {
            write_patch_entry(&mut raw, i, dw_off, v4, v9);
        }
        if entries.len() < FSSM_MRT_PATCH_MAX_ENTRIES {
            write_patch_sentinel(&mut raw, entries.len());
        }
        raw[code_off..code_off + preamble_bytes.len()].copy_from_slice(&preamble_bytes);
        raw[code_off + preamble_bytes.len()..code_end].copy_from_slice(&isa_body);
        UnpackedFssm {
            stage: Some(ShaderStage::Fragment),
            xbch_version: XBCH_VERSION,
            fssm_version: FSSM_VERSION,
            body_len: (code_end - 16) as u32,
            section_count: 3,
            code_off,
            code_size,
            code_end,
            user_data: Vec::new(),
            table1: Vec::new(),
            raw,
            isa: isa_body,
        }
    }

    #[test]
    fn e2e_fragment_two_mrt_float_and_uint_patches_to_uncompressed() {
        let e0_v4_exp = exp_words(0, 0xF, true, false, false, [12, 13, 0, 0]);
        let e0_v4 = [
            v_cvt_pkrtz_f16_f32(12, 256 + 4, 5),
            v_cvt_pkrtz_f16_f32(13, 256 + 6, 7),
            S_NOP_0,
            S_NOP_0,
            e0_v4_exp[0],
            e0_v4_exp[1],
        ];
        let e0_v9_exp = exp_words(0, 0xF, false, false, false, [4, 5, 6, 7]);
        let e0_v9 = [
            S_NOP_0,
            S_NOP_0,
            S_NOP_0,
            S_NOP_0,
            e0_v9_exp[0],
            e0_v9_exp[1],
        ];

        let e1_v4_exp = exp_words(1, 0xF, true, true, true, [14, 15, 0, 0]);
        let e1_v4 = [
            v_cvt_pkrtz_f16_f32(14, 256 + 8, 9),
            v_cvt_pkrtz_f16_f32(15, 256 + 10, 11),
            S_NOP_0,
            S_NOP_0,
            e1_v4_exp[0],
            e1_v4_exp[1],
        ];
        let e1_v9_exp = exp_words(1, 0xF, false, true, true, [8, 9, 10, 11]);
        let e1_v9 = [
            S_NOP_0,
            S_NOP_0,
            S_NOP_0,
            S_NOP_0,
            e1_v9_exp[0],
            e1_v9_exp[1],
        ];

        let mut isa_body = vec![
            v_mov_b32(4, 242), // 1.0f
            v_mov_b32(5, 240), // 0.5f
            v_mov_b32(6, 128), // 0
            v_mov_b32(7, 242), // 1.0f
            v_mov_b32(8, 128 + 7),
            v_mov_b32(9, 128 + 3),
            v_mov_b32(10, 128 + 1),
            v_mov_b32(11, 128 + 42),
        ];
        let dw_off_0 = isa_body.len() as u32 + PREAMBLE_TAIL_DWORDS;
        isa_body.extend_from_slice(&e0_v4);
        let dw_off_1 = isa_body.len() as u32 + PREAMBLE_TAIL_DWORDS;
        isa_body.extend_from_slice(&e1_v4);
        isa_body.push(S_ENDPGM);

        let (dxbc, dxil) = build_synthetic_patchable_fssm_dxbc(
            &isa_body,
            &[(dw_off_0, e0_v4, e0_v9), (dw_off_1, e1_v4, e1_v9)],
            &[
                ("SV_Target", 0, 0, 3, 0, 0xF, 0x0), // FLOAT32 -> Location 0
                ("SV_Target", 1, 0, 1, 1, 0xF, 0x0), // UINT32  -> Location 1
            ],
        );
        let container = parse_dxbc_container(&dxbc).expect("parse dxbc");
        let spv = compile_nobc_fssm_to_spirv(&container, &dxil, ShaderStage::Fragment, None)
            .expect("compile patched 2-MRT fragment shader");

        validate_spirv_if_available(&spv);
        let (unpack_half_count, outputs_by_loc, conv_ops) = inspect_fragment_spirv(&spv);
        assert_eq!(unpack_half_count, 0, "expected zero UnpackHalf2x16 ops");
        assert!(
            conv_ops.is_empty(),
            "expected zero float<->int conversions on direct MRT export, got {conv_ops:?}"
        );
        assert_eq!(outputs_by_loc.get(&0), Some(&OutputVecKind::Float4));
        assert_eq!(outputs_by_loc.get(&1), Some(&OutputVecKind::Uint4));
    }

    #[test]
    fn e2e_fragment_sint32_sv_target0_emits_ivec4() {
        let e0_v4_exp = exp_words(0, 0xF, true, true, true, [12, 13, 0, 0]);
        let e0_v4 = [
            v_cvt_pkrtz_f16_f32(12, 256 + 4, 5),
            v_cvt_pkrtz_f16_f32(13, 256 + 6, 7),
            S_NOP_0,
            S_NOP_0,
            e0_v4_exp[0],
            e0_v4_exp[1],
        ];
        let e0_v9_exp = exp_words(0, 0xF, false, true, true, [4, 5, 6, 7]);
        let e0_v9 = [
            S_NOP_0,
            S_NOP_0,
            S_NOP_0,
            S_NOP_0,
            e0_v9_exp[0],
            e0_v9_exp[1],
        ];

        let mut isa_body = vec![
            v_mov_b32(4, 193), // -1
            v_mov_b32(5, 194), // -2
            v_mov_b32(6, 128), // 0
            v_mov_b32(7, 128 + 9),
        ];
        let dw_off_0 = isa_body.len() as u32 + PREAMBLE_TAIL_DWORDS;
        isa_body.extend_from_slice(&e0_v4);
        isa_body.push(S_ENDPGM);

        let (dxbc, dxil) = build_synthetic_patchable_fssm_dxbc(
            &isa_body,
            &[(dw_off_0, e0_v4, e0_v9)],
            &[("SV_Target", 0, 0, 2, 0, 0xF, 0x0)], // SINT32 -> Location 0
        );
        let container = parse_dxbc_container(&dxbc).expect("parse dxbc");
        let spv = compile_nobc_fssm_to_spirv(&container, &dxil, ShaderStage::Fragment, None)
            .expect("compile patched SINT32 fragment shader");

        validate_spirv_if_available(&spv);
        let (unpack_half_count, outputs_by_loc, _) = inspect_fragment_spirv(&spv);
        assert_eq!(unpack_half_count, 0);
        assert_eq!(outputs_by_loc.get(&0), Some(&OutputVecKind::Sint4));
    }

    #[test]
    fn patch_fails_safe_without_table_or_preamble() {
        let e_v4_exp = exp_words(0, 0xF, true, true, true, [4, 5, 0, 0]);
        let v4 = [S_NOP_0, S_NOP_0, S_NOP_0, S_NOP_0, e_v4_exp[0], e_v4_exp[1]];
        let e_v9_exp = exp_words(0, 0xF, false, true, true, [4, 5, 6, 7]);
        let v9 = [S_NOP_0, S_NOP_0, S_NOP_0, S_NOP_0, e_v9_exp[0], e_v9_exp[1]];

        let mut isa_words = Vec::new();
        isa_words.extend_from_slice(&v4);
        isa_words.push(S_ENDPGM);
        let isa_bytes = words_to_bytes(&isa_words);
        let dw0 = PREAMBLE_TAIL_DWORDS;

        // code_off < 0xEF8
        let mut small =
            make_unpacked_for_unit_test(FRAG_ZERO_PREAMBLE, isa_bytes.clone(), &[(dw0, v4, v9)]);
        small.code_off = 0xEF4;
        assert_eq!(
            patch_fragment_mrt_exports(&mut small, ShaderStage::Fragment),
            0
        );
        assert_eq!(small.isa, isa_bytes);

        // patch_dwords != 6
        let mut bad_dw =
            make_unpacked_for_unit_test(FRAG_ZERO_PREAMBLE, isa_bytes.clone(), &[(dw0, v4, v9)]);
        bad_dw.raw[FSSM_MRT_PATCH_DWORDS_OFFSET..FSSM_MRT_PATCH_DWORDS_OFFSET + 4]
            .copy_from_slice(&5u32.to_le_bytes());
        assert_eq!(
            patch_fragment_mrt_exports(&mut bad_dw, ShaderStage::Fragment),
            0
        );
        assert_eq!(bad_dw.isa, isa_bytes);

        // Non-zero header in preamble
        let mut bad_hdr = FRAG_ZERO_PREAMBLE;
        bad_hdr[0] = 1;
        let mut u = make_unpacked_for_unit_test(bad_hdr, isa_bytes.clone(), &[(dw0, v4, v9)]);
        assert_eq!(patch_fragment_mrt_exports(&mut u, ShaderStage::Fragment), 0);
        assert_eq!(u.isa, isa_bytes);

        // Missing 0xD580 tag in preamble
        let mut bad_tag = FRAG_ZERO_PREAMBLE;
        bad_tag[4] = 0;
        let mut u = make_unpacked_for_unit_test(bad_tag, isa_bytes.clone(), &[(dw0, v4, v9)]);
        assert_eq!(patch_fragment_mrt_exports(&mut u, ShaderStage::Fragment), 0);
        assert_eq!(u.isa, isa_bytes);

        // dw_off pointing inside the stripped 0x28-byte preamble
        let mut u = make_unpacked_for_unit_test(
            FRAG_ZERO_PREAMBLE,
            isa_bytes.clone(),
            &[(dw0 - 1, v4, v9)],
        );
        assert_eq!(patch_fragment_mrt_exports(&mut u, ShaderStage::Fragment), 0);
        assert_eq!(u.isa, isa_bytes);

        // Non-fragment stages
        for stage in [ShaderStage::Vertex, ShaderStage::Compute, ShaderStage::Mesh] {
            let mut non_frag = make_unpacked_for_unit_test(
                FRAG_ZERO_PREAMBLE,
                isa_bytes.clone(),
                &[(dw0, v4, v9)],
            );
            assert_eq!(patch_fragment_mrt_exports(&mut non_frag, stage), 0);
            assert_eq!(non_frag.isa, isa_bytes);
        }
    }

    #[test]
    fn patch_is_atomic_on_second_entry_mismatch() {
        let e0_v4_exp = exp_words(0, 0xF, true, false, false, [12, 13, 0, 0]);
        let e0_v4 = [
            S_NOP_0,
            S_NOP_0,
            S_NOP_0,
            S_NOP_0,
            e0_v4_exp[0],
            e0_v4_exp[1],
        ];
        let e0_v9_exp = exp_words(0, 0xF, false, false, false, [4, 5, 6, 7]);
        let e0_v9 = [
            S_NOP_0,
            S_NOP_0,
            S_NOP_0,
            S_NOP_0,
            e0_v9_exp[0],
            e0_v9_exp[1],
        ];

        let e1_v4_exp = exp_words(1, 0xF, true, true, true, [14, 15, 0, 0]);
        let e1_v4 = [
            S_NOP_0,
            S_NOP_0,
            S_NOP_0,
            S_NOP_0,
            e1_v4_exp[0],
            e1_v4_exp[1],
        ];
        let mut e1_v4_wrong = e1_v4;
        e1_v4_wrong[0] = v_mov_b32(0, 128);
        let e1_v9_exp = exp_words(1, 0xF, false, true, true, [8, 9, 10, 11]);
        let e1_v9 = [
            S_NOP_0,
            S_NOP_0,
            S_NOP_0,
            S_NOP_0,
            e1_v9_exp[0],
            e1_v9_exp[1],
        ];

        let mut isa_words = Vec::new();
        isa_words.extend_from_slice(&e0_v4);
        isa_words.extend_from_slice(&e1_v4);
        isa_words.push(S_ENDPGM);
        let isa_bytes = words_to_bytes(&isa_words);

        let mut unpacked = make_unpacked_for_unit_test(
            FRAG_ZERO_PREAMBLE,
            isa_bytes.clone(),
            &[
                (PREAMBLE_TAIL_DWORDS, e0_v4, e0_v9),
                (PREAMBLE_TAIL_DWORDS + 6, e1_v4_wrong, e1_v9),
            ],
        );
        assert_eq!(
            patch_fragment_mrt_exports(&mut unpacked, ShaderStage::Fragment),
            0
        );
        assert_eq!(
            unpacked.isa, isa_bytes,
            "entry 0 must not be mutated when entry 1 mismatches"
        );
    }

    #[test]
    fn patch_rejects_invalid_variant9_and_overlapping_offsets() {
        let v4_exp = exp_words(0, 0xF, true, true, true, [4, 5, 0, 0]);
        let v4 = [S_NOP_0, S_NOP_0, S_NOP_0, S_NOP_0, v4_exp[0], v4_exp[1]];
        let valid_v9_exp = exp_words(0, 0xF, false, true, true, [4, 5, 6, 7]);
        let valid_v9 = [
            S_NOP_0,
            S_NOP_0,
            S_NOP_0,
            S_NOP_0,
            valid_v9_exp[0],
            valid_v9_exp[1],
        ];

        let mut isa_words = Vec::new();
        isa_words.extend_from_slice(&v4);
        isa_words.extend_from_slice(&v4);
        isa_words.push(S_ENDPGM);
        let isa_bytes = words_to_bytes(&isa_words);
        let dw0 = PREAMBLE_TAIL_DWORDS;

        // Variant 9 with compr == 1
        let compr_exp = exp_words(0, 0xF, true, true, true, [4, 5, 6, 7]);
        let bad_compr = [
            S_NOP_0,
            S_NOP_0,
            S_NOP_0,
            S_NOP_0,
            compr_exp[0],
            compr_exp[1],
        ];
        let mut u = make_unpacked_for_unit_test(
            FRAG_ZERO_PREAMBLE,
            isa_bytes.clone(),
            &[(dw0, v4, bad_compr)],
        );
        assert_eq!(patch_fragment_mrt_exports(&mut u, ShaderStage::Fragment), 0);
        assert_eq!(u.isa, isa_bytes);

        // Variant 9 with non-mrt target (target 8 = depth)
        let depth_exp = exp_words(8, 0x1, false, true, true, [4, 0, 0, 0]);
        let bad_target = [
            S_NOP_0,
            S_NOP_0,
            S_NOP_0,
            S_NOP_0,
            depth_exp[0],
            depth_exp[1],
        ];
        let mut u = make_unpacked_for_unit_test(
            FRAG_ZERO_PREAMBLE,
            isa_bytes.clone(),
            &[(dw0, v4, bad_target)],
        );
        assert_eq!(patch_fragment_mrt_exports(&mut u, ShaderStage::Fragment), 0);
        assert_eq!(u.isa, isa_bytes);

        // Variant 9 with non-s_nop/non-exp instruction
        let bad_op = [
            v_mov_b32(4, 128),
            S_NOP_0,
            S_NOP_0,
            S_NOP_0,
            valid_v9_exp[0],
            valid_v9_exp[1],
        ];
        let mut u = make_unpacked_for_unit_test(
            FRAG_ZERO_PREAMBLE,
            isa_bytes.clone(),
            &[(dw0, v4, bad_op)],
        );
        assert_eq!(patch_fragment_mrt_exports(&mut u, ShaderStage::Fragment), 0);
        assert_eq!(u.isa, isa_bytes);

        // Variant 9 with two exp instructions
        let two_exp = [
            valid_v9_exp[0],
            valid_v9_exp[1],
            S_NOP_0,
            S_NOP_0,
            valid_v9_exp[0],
            valid_v9_exp[1],
        ];
        let mut u = make_unpacked_for_unit_test(
            FRAG_ZERO_PREAMBLE,
            isa_bytes.clone(),
            &[(dw0, v4, two_exp)],
        );
        assert_eq!(patch_fragment_mrt_exports(&mut u, ShaderStage::Fragment), 0);
        assert_eq!(u.isa, isa_bytes);

        // Overlapping offsets (dw0 and dw0 + 2 overlap by 4 dwords)
        let overlap_isa_bytes = words_to_bytes(&[S_NOP_0; 12]);
        let nops = [S_NOP_0; 6];
        let mut u = make_unpacked_for_unit_test(
            FRAG_ZERO_PREAMBLE,
            overlap_isa_bytes.clone(),
            &[(dw0, nops, valid_v9), (dw0 + 2, nops, valid_v9)],
        );
        assert_eq!(patch_fragment_mrt_exports(&mut u, ShaderStage::Fragment), 0);
        assert_eq!(u.isa, overlap_isa_bytes);
    }

    #[test]
    fn derive_color_output_kinds_maps_sv_target_and_fails_closed() {
        let elem = |name: &str, sem_idx: u32, comp_ty: u32, reg: u32| DxbcSignatureElement {
            semantic_name: name.to_owned(),
            semantic_index: sem_idx,
            system_value_type: 0,
            component_type: comp_ty,
            register: reg,
            mask: 0xF,
            read_write_mask: 0,
        };
        let outputs = [
            elem("SV_Target", 0, 3, 0),  // Float
            elem("sv_target", 1, 1, 1),  // Uint (case-insensitive)
            elem("SV_TARGET", 2, 2, 2),  // Sint (case-insensitive)
            elem("SV_Depth", 0, 1, 3),   // ignored
            elem("SV_Target", 4, 99, 4), // unknown component type -> Float
        ];
        let kinds = derive_fragment_color_output_kinds(&outputs).expect("valid SV_Target outputs");
        assert_eq!(
            kinds,
            [
                ColorOutputKind::Float,
                ColorOutputKind::Uint,
                ColorOutputKind::Sint,
                ColorOutputKind::Float,
                ColorOutputKind::Float,
                ColorOutputKind::Float,
                ColorOutputKind::Float,
                ColorOutputKind::Float,
            ]
        );

        // Duplicate semantic_index fails closed.
        let dup = [elem("SV_Target", 1, 1, 1), elem("sv_target", 1, 3, 2)];
        assert!(matches!(
            derive_fragment_color_output_kinds(&dup),
            Err(ShaderBridgeError::Malformed(_))
        ));

        // Out-of-range semantic_index fails closed.
        let oor = [elem("SV_Target", 8, 1, 8)];
        assert!(matches!(
            derive_fragment_color_output_kinds(&oor),
            Err(ShaderBridgeError::Malformed(_))
        ));
    }
}
