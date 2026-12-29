//! Clean-room tests for stripped `NOBC` -> `XBCH` v3 -> `zlib` -> `FSSM` v0x101
//! unpacking, `gfx10-spv` compilation, `ShaderCache` routing, and `DxilScanner` telemetry.

use std::io::Write;
use std::process::{Command, Stdio};

use flate2::Compression;
use flate2::write::ZlibEncoder;
use gantry_host_api::descriptor::DescriptorKind;
use gantry_host_api::pipeline::{ShaderStage, TableRange};
use nyxia_d3d12::dxbc::{DxbcSignatureElement, parse_dxbc_container};
use nyxia_d3d12::dxil_scan::{DxilScanOptions, DxilScanner};
use nyxia_d3d12::nobc_fssm::{
    FSSM_MAGIC, FSSM_MIN_HEADER_BYTES, FSSM_VERSION, FssmDiagHeader, FssmTable1Entry,
    FssmUserDataEntry, MAX_FSSM_FALLBACK_DIAG_LINES, MAX_FSSM_HDR_DIAG_LINES,
    MAX_FSSM_SGPR_DIAG_LINES, MAX_FSSM_SPV_ERR_DIAG_LINES, MAX_FSSM_SPV_ERR_SAMPLES_PER_SIG,
    MAX_FSSM_UNCOMPRESSED_BYTES, MAX_FSSM_VGPR_DIAG_LINES, NOBC_MAGIC, S_CODE_END, S_ENDPGM,
    XBCH_HEADER_BYTES, XBCH_MAGIC, XBCH_VERSION, collect_uncovered_sgpr_insts_from_isa,
    compile_nobc_fssm_to_spirv, compile_nobc_fssm_to_spirv_with_meta, format_fssm_compute_hdr_diag,
    format_fssm_compute_spv_err_diag, format_fssm_hdr_diag, format_fssm_sgpr_diag,
    format_fssm_spv_err_diag, format_fssm_vgpr_diag, fssm_emit_counters, has_xbch_tail,
    is_nobc_dxil, unpack_nobc_fssm, unpack_nobc_fssm_with_limit,
};
use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
use nyxia_d3d12::shader::{SPIRV_MAGIC, ShaderBridgeError, ShaderCache};

const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
    0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
}

const fn vintrp(op: u32, vdst: u32, attr: u32, chan: u32, vsrc: u32) -> u32 {
    0xC800_0000 | (vdst << 18) | (op << 16) | (attr << 10) | (chan << 8) | vsrc
}

const fn exp_inst(
    target: u32,
    en: u32,
    v0: u32,
    v1: u32,
    v2: u32,
    v3: u32,
    compr: bool,
    done: bool,
    vm: bool,
) -> [u32; 2] {
    let w0 = 0xF800_0000
        | ((vm as u32) << 12)
        | ((done as u32) << 11)
        | ((compr as u32) << 10)
        | (target << 4)
        | en;
    let w1 = (v3 << 24) | (v2 << 16) | (v1 << 8) | v0;
    [w0, w1]
}

fn words_to_bytes(words: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(words.len() * 4);
    for &w in words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// Offset of the pixel input table in the shader header.
const PIXEL_TABLE_OFFSET: usize = 0x138;
/// A code offset behind both linkage tables.
const CODE_OFF_WITH_TABLES: usize = 0x2c0;

/// The pixel input table of a shader whose attribute `n` is parameter `n`; empty for code that
/// interpolates nothing.
fn identity_pixel_table(isa_words: &[u32]) -> Vec<u8> {
    let decoded = gfx10_spv::gfx10::decode(&words_to_bytes(isa_words)).unwrap_or_default();
    let mut attributes = std::collections::BTreeSet::new();
    for inst in &decoded {
        match inst.fields(false) {
            gfx10_spv::gfx10::Fields::Vintrp {
                attr: gfx10_spv::gfx10::Operand::Attr { index, .. },
                ..
            } => {
                attributes.insert(index);
            }
            gfx10_spv::gfx10::Fields::Valu(v) => {
                if let Some(&gfx10_spv::gfx10::Operand::Attr { index, .. }) = v.src.first() {
                    attributes.insert(index);
                }
            }
            _ => {}
        }
    }
    attributes
        .into_iter()
        .flat_map(|a| [6, 0, 0xF, a, 0, 0, a, 2])
        .collect()
}

fn build_fssm_image(isa_words: &[u32], section_count: u32) -> Vec<u8> {
    let table = identity_pixel_table(isa_words);
    build_fssm_image_with_table_bytes(isa_words, section_count, &table)
}

fn build_fssm_image_with_table_bytes(
    isa_words: &[u32],
    section_count: u32,
    table: &[u8],
) -> Vec<u8> {
    let isa = words_to_bytes(isa_words);
    let code_off = if table.is_empty() {
        FSSM_MIN_HEADER_BYTES
    } else {
        CODE_OFF_WITH_TABLES
    };
    let code_size = isa.len();
    let code_end = code_off + code_size;
    let mut raw = vec![0u8; code_end];
    if !table.is_empty() {
        raw[PIXEL_TABLE_OFFSET..PIXEL_TABLE_OFFSET + table.len()].copy_from_slice(table);
    }
    raw[0x00..0x04].copy_from_slice(&FSSM_MAGIC);
    raw[0x04..0x08].copy_from_slice(&FSSM_VERSION.to_le_bytes());
    raw[0x08..0x0C].copy_from_slice(&((code_end - 16) as u32).to_le_bytes());
    raw[0x10..0x14].copy_from_slice(&section_count.to_le_bytes());
    raw[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
    raw[0xC8..0xCC].copy_from_slice(&(code_size as u32).to_le_bytes());
    raw[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
    raw[code_off..code_end].copy_from_slice(&isa);
    raw
}

fn zlib_compress(data: &[u8]) -> Vec<u8> {
    let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
    enc.write_all(data).expect("zlib write");
    enc.finish().expect("zlib finish")
}

fn build_xbch_envelope(version: u32, compressed: &[u8], uncompressed_size: u32) -> Vec<u8> {
    let mut out = vec![0u8; XBCH_HEADER_BYTES + compressed.len()];
    out[0x00..0x04].copy_from_slice(&XBCH_MAGIC);
    out[0x04..0x08].copy_from_slice(&version.to_le_bytes());
    out[0x08..0x0C].copy_from_slice(&(compressed.len() as u32).to_le_bytes());
    out[0x10..0x14].copy_from_slice(&uncompressed_size.to_le_bytes());
    out[XBCH_HEADER_BYTES..].copy_from_slice(compressed);
    out
}

fn build_nobc_dxil_chunk(stage_kind: u16, major: u8, minor: u8, tail: &[u8]) -> Vec<u8> {
    let program_version =
        (u32::from(stage_kind) << 16) | (u32::from(major) << 4) | u32::from(minor);
    let bitcode_offset: u32 = 16; // starts at byte 24 (8 + 16)
    let bitcode_size: u32 = NOBC_MAGIC.len() as u32;
    let total_len = 24 + NOBC_MAGIC.len() + tail.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&program_version.to_le_bytes());
    out.extend_from_slice(&((total_len.div_ceil(4)) as u32).to_le_bytes());
    out.extend_from_slice(b"DXIL");
    out.extend_from_slice(&0x0001_0000u32.to_le_bytes());
    out.extend_from_slice(&bitcode_offset.to_le_bytes());
    out.extend_from_slice(&bitcode_size.to_le_bytes());
    out.extend_from_slice(&NOBC_MAGIC);
    out.extend_from_slice(tail);
    out
}

fn build_dxil_with_fssm(stage_kind: u16, isa_words: &[u32], xdat_prefix: &[u8]) -> Vec<u8> {
    let fssm = build_fssm_image(isa_words, 3);
    let comp = zlib_compress(&fssm);
    let mut tail = Vec::with_capacity(xdat_prefix.len() + XBCH_HEADER_BYTES + comp.len());
    tail.extend_from_slice(xdat_prefix);
    tail.extend_from_slice(&build_xbch_envelope(XBCH_VERSION, &comp, fssm.len() as u32));
    build_nobc_dxil_chunk(stage_kind, 6, 0, &tail)
}

fn build_pre_bitcode_nobc_dxil_chunk(
    stage_kind: u16,
    major: u8,
    minor: u8,
    pre_bitcode: &[u8],
) -> Vec<u8> {
    let program_version =
        (u32::from(stage_kind) << 16) | (u32::from(major) << 4) | u32::from(minor);
    let bitcode_offset = (16usize + pre_bitcode.len()) as u32;
    let bitcode_size: u32 = NOBC_MAGIC.len() as u32;
    let total_len = 24 + pre_bitcode.len() + NOBC_MAGIC.len();
    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&program_version.to_le_bytes());
    out.extend_from_slice(&((total_len.div_ceil(4)) as u32).to_le_bytes());
    out.extend_from_slice(b"DXIL");
    out.extend_from_slice(&0x0001_0000u32.to_le_bytes());
    out.extend_from_slice(&bitcode_offset.to_le_bytes());
    out.extend_from_slice(&bitcode_size.to_le_bytes());
    out.extend_from_slice(pre_bitcode);
    out.extend_from_slice(&NOBC_MAGIC);
    out
}

fn build_pre_bitcode_dxil_with_fssm(
    stage_kind: u16,
    isa_words: &[u32],
    xdat_prefix: &[u8],
) -> Vec<u8> {
    let fssm = build_fssm_image(isa_words, 3);
    let comp = zlib_compress(&fssm);
    let mut pre = Vec::with_capacity(xdat_prefix.len() + XBCH_HEADER_BYTES + comp.len());
    pre.extend_from_slice(xdat_prefix);
    pre.extend_from_slice(&build_xbch_envelope(XBCH_VERSION, &comp, fssm.len() as u32));
    build_pre_bitcode_nobc_dxil_chunk(stage_kind, 6, 0, &pre)
}

fn build_sig1_chunk(elements: &[(&str, u32, u32, u32, u32, u8)]) -> Vec<u8> {
    let stride = 32usize;
    let mut payload = vec![0u8; 8 + elements.len() * stride];
    payload[0..4].copy_from_slice(&(elements.len() as u32).to_le_bytes());
    payload[4..8].copy_from_slice(&8u32.to_le_bytes());
    for (i, &(name, sem_idx, sys_val, comp_ty, reg, mask)) in elements.iter().enumerate() {
        let name_off = payload.len() as u32;
        payload.extend_from_slice(name.as_bytes());
        payload.push(0);
        let base = 8 + i * stride;
        payload[base + 4..base + 8].copy_from_slice(&name_off.to_le_bytes());
        payload[base + 8..base + 12].copy_from_slice(&sem_idx.to_le_bytes());
        payload[base + 12..base + 16].copy_from_slice(&sys_val.to_le_bytes());
        payload[base + 16..base + 20].copy_from_slice(&comp_ty.to_le_bytes());
        payload[base + 20..base + 24].copy_from_slice(&reg.to_le_bytes());
        payload[base + 24] = mask & 0xF;
        payload[base + 25] = mask & 0xF;
    }
    payload
}

fn build_dxbc_container(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let table_end = 32 + chunks.len() * 4;
    let mut total_size = table_end;
    for &(_, payload) in chunks {
        total_size += 8 + payload.len();
    }
    let mut out = vec![0u8; 32];
    out[0..4].copy_from_slice(b"DXBC");
    out[24..28].copy_from_slice(&(total_size as u32).to_le_bytes());
    out[28..32].copy_from_slice(&(chunks.len() as u32).to_le_bytes());

    let mut offset = table_end;
    let mut body = Vec::with_capacity(total_size - table_end);
    for &(fourcc, payload) in chunks {
        out.extend_from_slice(&(offset as u32).to_le_bytes());
        body.extend_from_slice(fourcc);
        body.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        body.extend_from_slice(payload);
        offset += 8 + payload.len();
    }
    out.extend_from_slice(&body);
    out
}

fn validate_with_spirv_val(words: &[u32]) -> Option<String> {
    let bytes = words_to_bytes(words);
    let mut child = match Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(e) => panic!("failed to launch spirv-val: {e}"),
    };
    child
        .stdin
        .take()
        .expect("stdin")
        .write_all(&bytes)
        .expect("write spirv bytes");
    let out = child.wait_with_output().expect("wait spirv-val");
    if out.status.success() {
        None
    } else {
        Some(String::from_utf8_lossy(&out.stderr).into_owned())
    }
}

fn minimal_vs_isa() -> Vec<u32> {
    // v1 = 0.0, v2 = 0.5, v3 = 1.0
    // exp pos0 v1, v2, v1, v3 (done)
    // exp param0 v0 (VertexId), off, off, off
    // s_endpgm ; s_code_end ; s_code_end
    let mut words = vec![
        vop1(1, 1, 0x80), // v_mov_b32 v1, 0
        vop1(1, 2, 0xF0), // v_mov_b32 v2, 0.5
        vop1(1, 3, 0xF2), // v_mov_b32 v3, 1.0
    ];
    words.extend_from_slice(&exp_inst(12, 0xF, 1, 2, 1, 3, false, true, false));
    words.extend_from_slice(&exp_inst(32, 0x1, 0, 0, 0, 0, false, false, false));
    words.push(S_ENDPGM);
    words.push(S_CODE_END);
    words.push(S_CODE_END);
    words
}

fn minimal_ps_isa() -> Vec<u32> {
    // v0 = 1.0, v1 = 0.5, v2 = 0.0, v3 = 1.0
    // exp mrt0 v0, v1, v2, v3 (done)
    // s_endpgm ; s_code_end
    let mut words = vec![
        vop1(1, 0, 0xF2), // v_mov_b32 v0, 1.0
        vop1(1, 1, 0xF0), // v_mov_b32 v1, 0.5
        vop1(1, 2, 0x80), // v_mov_b32 v2, 0.0
        vop1(1, 3, 0xF2), // v_mov_b32 v3, 1.0
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, 0, 1, 2, 3, false, true, false));
    words.push(S_ENDPGM);
    words.push(S_CODE_END);
    words
}

fn interpolated_ps_isa() -> Vec<u32> {
    // v0, v1 = PerspectiveCenter i, j
    // v_interp_p1_f32 v2, v0, attr0.x
    // v_interp_p2_f32 v2, v1, attr0.x
    // v_interp_p1_f32 v3, v0, attr0.y
    // v_interp_p2_f32 v3, v1, attr0.y
    // v_mov_b32 v4, 0.0
    // v_mov_b32 v5, 1.0
    // exp mrt0 v2, v3, v4, v5 (done)
    let mut words = vec![
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vintrp(0, 3, 0, 1, 0),
        vintrp(1, 3, 0, 1, 1),
        vop1(1, 4, 0x80),
        vop1(1, 5, 0xF2),
    ];
    words.extend_from_slice(&exp_inst(0, 0xF, 2, 3, 4, 5, false, true, false));
    words.push(S_ENDPGM);
    words.push(S_CODE_END);
    words
}

#[test]
fn unpack_trims_trailing_code_end_and_handles_xdat_prefix() {
    let xdat_prefix = b"XDAT\x03\x00\x00\x00\x10\x00\x00\x00\x00\x00\x00\x00";
    let isa = minimal_vs_isa();
    let dxil = build_dxil_with_fssm(1, &isa, xdat_prefix);

    assert!(is_nobc_dxil(&dxil));
    assert!(has_xbch_tail(&dxil));

    let unpacked = unpack_nobc_fssm(&dxil).expect("unpack succeeds");
    assert_eq!(unpacked.stage, Some(ShaderStage::Vertex));
    assert_eq!(unpacked.xbch_version, XBCH_VERSION);
    assert_eq!(unpacked.fssm_version, FSSM_VERSION);
    assert_eq!(unpacked.section_count, 3);
    assert_eq!(unpacked.code_off, FSSM_MIN_HEADER_BYTES);
    assert_eq!(unpacked.code_size, isa.len() * 4);
    assert_eq!(unpacked.code_end, FSSM_MIN_HEADER_BYTES + isa.len() * 4);
    // Trailing 2 s_code_end words trimmed while s_endpgm remains.
    assert_eq!(unpacked.isa.len(), (isa.len() - 2) * 4);
    assert!(unpacked.isa.ends_with(&S_ENDPGM.to_le_bytes()));
}

#[test]
fn vertex_and_fragment_nobc_fssm_compile_and_validate() {
    let vs_isg = build_sig1_chunk(&[("SV_VertexID", 0, 6, 1, 0, 0x1)]);
    let vs_osg = build_sig1_chunk(&[
        ("SV_Position", 0, 1, 3, 0, 0xF),
        ("TEXCOORD", 0, 0, 3, 1, 0x1),
    ]);
    let vs_dxil = build_dxil_with_fssm(1, &minimal_vs_isa(), b"XDAT\x00\x00\x00\x00");
    let vs_dxbc = build_dxbc_container(&[
        (b"ISG1", &vs_isg),
        (b"OSG1", &vs_osg),
        (b"DXIL", &vs_dxil),
        (b"PRIV", b"synthetic-vs-priv"),
    ]);

    let ps_isg = build_sig1_chunk(&[("TEXCOORD", 0, 0, 3, 0, 0x3)]);
    let ps_osg = build_sig1_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    let ps_const_dxil = build_dxil_with_fssm(0, &minimal_ps_isa(), &[]);
    let ps_const_dxbc = build_dxbc_container(&[
        (b"ISG1", &ps_isg),
        (b"OSG1", &ps_osg),
        (b"DXIL", &ps_const_dxil),
        (b"PRIV", b"synthetic-ps-priv"),
    ]);

    let ps_interp_dxil = build_dxil_with_fssm(0, &interpolated_ps_isa(), &[]);
    let ps_interp_dxbc = build_dxbc_container(&[
        (b"ISG1", &ps_isg),
        (b"OSG1", &ps_osg),
        (b"DXIL", &ps_interp_dxil),
    ]);

    let vs_container = parse_dxbc_container(&vs_dxbc).expect("parse VS DXBC");
    assert_eq!(vs_container.priv_bytes, Some(&b"synthetic-vs-priv"[..]));
    let ps_container = parse_dxbc_container(&ps_const_dxbc).expect("parse PS DXBC");
    assert_eq!(ps_container.priv_bytes, Some(&b"synthetic-ps-priv"[..]));
    assert!(
        parse_dxbc_container(&ps_interp_dxbc)
            .unwrap()
            .priv_bytes
            .is_none()
    );

    let vs_spv = compile_nobc_fssm_to_spirv(&vs_container, &vs_dxil, ShaderStage::Vertex, None)
        .expect("compile VS");
    assert_eq!(vs_spv[0], SPIRV_MAGIC);
    assert_eq!(validate_with_spirv_val(&vs_spv), None, "VS spirv-val");

    let ps_spv =
        compile_nobc_fssm_to_spirv(&ps_container, &ps_const_dxil, ShaderStage::Fragment, None)
            .expect("compile const PS");
    assert_eq!(ps_spv[0], SPIRV_MAGIC);
    assert_eq!(validate_with_spirv_val(&ps_spv), None, "const PS spirv-val");

    let ps_interp_container = parse_dxbc_container(&ps_interp_dxbc).unwrap();
    let ps_interp_spv = compile_nobc_fssm_to_spirv(
        &ps_interp_container,
        &ps_interp_dxil,
        ShaderStage::Fragment,
        None,
    )
    .expect("compile interp PS");
    assert_eq!(ps_interp_spv[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&ps_interp_spv),
        None,
        "interp PS spirv-val"
    );

    // End-to-end ShaderCache path + cache hit check.
    let cache = ShaderCache::new();
    let r1 = cache
        .get_or_compile_with_root_info(&vs_dxbc, ShaderStage::Vertex, None)
        .expect("ShaderCache VS miss");
    assert!(!r1.cache_hit);
    assert_eq!(*r1.words, vs_spv);
    let r2 = cache
        .get_or_compile_with_root_info(&vs_dxbc, ShaderStage::Vertex, None)
        .expect("ShaderCache VS hit");
    assert!(r2.cache_hit);

    let p1 = cache
        .get_or_compile_with_root_info(&ps_const_dxbc, ShaderStage::Fragment, None)
        .expect("ShaderCache PS miss");
    assert!(!p1.cache_hit);
    assert_eq!(*p1.words, ps_spv);
    let p2 = cache
        .get_or_compile_with_root_info(&ps_const_dxbc, ShaderStage::Fragment, None)
        .expect("ShaderCache PS hit");
    assert!(p2.cache_hit);
}

#[test]
fn scanner_preserves_stripped_nobc_and_reports_fssm_telemetry() {
    let vs_isg = build_sig1_chunk(&[("SV_VertexID", 0, 6, 1, 0, 0x1)]);
    let vs_dxil = build_dxil_with_fssm(1, &minimal_vs_isa(), &[]);
    let vs_dxbc = build_dxbc_container(&[(b"ISG1", &vs_isg), (b"DXIL", &vs_dxil), (b"PRIV", b"p")]);

    let ps_dxil = build_dxil_with_fssm(0, &minimal_ps_isa(), &[]);
    let ps_dxbc = build_dxbc_container(&[(b"DXIL", &ps_dxil)]);

    // Valid FSSM that fails closed because it reads user SGPRs s0, s1.
    let sgpr_isa = [sop2(0, 2, 0, 1), vop1(1, 0, 2), S_ENDPGM];
    let sgpr_dxil = build_dxil_with_fssm(0, &sgpr_isa, &[]);
    let sgpr_dxbc = build_dxbc_container(&[(b"DXIL", &sgpr_dxil), (b"PRIV", b"p")]);

    let mut scanner = DxilScanner::new(DxilScanOptions {
        max_containers: None,
        spirv_val_requested: true,
    });
    scanner.set_spirv_val_available(true);
    let mut validator = |words: &[u32]| validate_with_spirv_val(words).map(|_| "invalid_spv");
    for c in [&vs_dxbc, &vs_dxbc, &ps_dxbc, &sgpr_dxbc] {
        scanner.scan_container_with_validator(c, &mut validator);
    }
    let sum = scanner.finish();

    // Backwards-compatible stripped_nobc counters remain unchanged.
    assert_eq!(sum.compile_outcomes_unique.stripped_nobc, 3);
    assert_eq!(sum.compile_outcomes_unique.stripped_nobc_with_priv, 2);
    assert_eq!(sum.compile_outcomes.stripped_nobc, 4);
    assert_eq!(sum.compile_outcomes.stripped_nobc_with_priv, 3);

    // New additive nobc_fssm telemetry.
    assert_eq!(sum.nobc_fssm.unpacked_unique, 3);
    assert_eq!(sum.nobc_fssm.compiled_ok_unique, 2);
    assert_eq!(sum.nobc_fssm.compiled_failed_unique, 1);
    assert_eq!(sum.nobc_fssm.spirv_val_passed_unique, 2);
    assert_eq!(sum.nobc_fssm.spirv_val_failed_unique, 0);
    assert_eq!(sum.nobc_fssm.failure_reasons.len(), 1);
    assert_eq!(
        sum.nobc_fssm.failure_reasons[0].reason,
        "NOBC FSSM user SGPR binding layout unavailable: missing user-data table"
    );
    assert_eq!(sum.nobc_fssm.failure_reasons[0].unique, 1);
    assert_eq!(sum.nobc_fssm.failure_reasons[0].total, 1);
}

#[test]
fn unpack_rejects_malformed_xbch_and_fssm_inputs() {
    let fssm = build_fssm_image(&minimal_ps_isa(), 1);
    let comp = zlib_compress(&fssm);

    // Missing XBCH header.
    let missing_xbch = build_nobc_dxil_chunk(0, 6, 0, b"XDAT\x00\x00\x00\x00");
    assert!(!has_xbch_tail(&missing_xbch));
    assert!(matches!(
        unpack_nobc_fssm(&missing_xbch),
        Err(ShaderBridgeError::Malformed(_))
    ));

    // Bad XBCH version.
    let bad_ver = build_nobc_dxil_chunk(0, 6, 0, &build_xbch_envelope(2, &comp, fssm.len() as u32));
    assert!(matches!(
        unpack_nobc_fssm(&bad_ver),
        Err(ShaderBridgeError::Unsupported(_))
    ));

    // Corrupt zlib stream.
    let corrupt_zlib = build_nobc_dxil_chunk(
        0,
        6,
        0,
        &build_xbch_envelope(XBCH_VERSION, b"\x78\x9c\xff\xff\xff", fssm.len() as u32),
    );
    assert!(matches!(
        unpack_nobc_fssm(&corrupt_zlib),
        Err(ShaderBridgeError::Malformed(_))
    ));

    // Zip bomb: declared uncompressed_size exceeds 16 MiB cap.
    let bomb_default = build_nobc_dxil_chunk(
        0,
        6,
        0,
        &build_xbch_envelope(
            XBCH_VERSION,
            &comp,
            (MAX_FSSM_UNCOMPRESSED_BYTES as u32) + 4,
        ),
    );
    assert!(matches!(
        unpack_nobc_fssm(&bomb_default),
        Err(ShaderBridgeError::Malformed(_))
    ));

    // Decompressed payload exceeds explicit small limit.
    let over_small_limit = build_nobc_dxil_chunk(
        0,
        6,
        0,
        &build_xbch_envelope(XBCH_VERSION, &comp, fssm.len() as u32),
    );
    assert!(matches!(
        unpack_nobc_fssm_with_limit(&over_small_limit, 64),
        Err(ShaderBridgeError::Malformed(_))
    ));

    // Uncompressed size mismatch.
    let mismatch = build_nobc_dxil_chunk(
        0,
        6,
        0,
        &build_xbch_envelope(XBCH_VERSION, &comp, (fssm.len() + 4) as u32),
    );
    assert!(matches!(
        unpack_nobc_fssm(&mismatch),
        Err(ShaderBridgeError::Malformed(_))
    ));

    // Truncated compressed stream.
    let mut trunc_env = build_xbch_envelope(XBCH_VERSION, &comp, fssm.len() as u32);
    trunc_env.truncate(trunc_env.len() - 2);
    let trunc_dxil = build_nobc_dxil_chunk(0, 6, 0, &trunc_env);
    assert!(matches!(
        unpack_nobc_fssm(&trunc_dxil),
        Err(ShaderBridgeError::Malformed(_))
    ));

    // Bad FSSM magic.
    let mut bad_magic_fssm = fssm.clone();
    bad_magic_fssm[0..4].copy_from_slice(b"NOPE");
    let bad_magic_dxil = build_nobc_dxil_chunk(
        0,
        6,
        0,
        &build_xbch_envelope(
            XBCH_VERSION,
            &zlib_compress(&bad_magic_fssm),
            bad_magic_fssm.len() as u32,
        ),
    );
    assert!(matches!(
        unpack_nobc_fssm(&bad_magic_dxil),
        Err(ShaderBridgeError::Malformed(_))
    ));

    // Bad FSSM version.
    let mut bad_fssm_ver = fssm.clone();
    bad_fssm_ver[0x04..0x08].copy_from_slice(&0x200u32.to_le_bytes());
    let bad_fssm_ver_dxil = build_nobc_dxil_chunk(
        0,
        6,
        0,
        &build_xbch_envelope(
            XBCH_VERSION,
            &zlib_compress(&bad_fssm_ver),
            bad_fssm_ver.len() as u32,
        ),
    );
    assert!(matches!(
        unpack_nobc_fssm(&bad_fssm_ver_dxil),
        Err(ShaderBridgeError::Unsupported(_))
    ));

    // Misaligned code_off.
    let mut misaligned = fssm.clone();
    let misaligned_len = misaligned.len() as u32;
    misaligned[0xC0..0xC4].copy_from_slice(&((FSSM_MIN_HEADER_BYTES + 2) as u32).to_le_bytes());
    misaligned[0xE8..0xEC].copy_from_slice(&misaligned_len.to_le_bytes());
    let misaligned_dxil = build_nobc_dxil_chunk(
        0,
        6,
        0,
        &build_xbch_envelope(
            XBCH_VERSION,
            &zlib_compress(&misaligned),
            misaligned.len() as u32,
        ),
    );
    assert!(matches!(
        unpack_nobc_fssm(&misaligned_dxil),
        Err(ShaderBridgeError::Malformed(_))
    ));

    // code_off + code_size != code_end.
    let mut bad_end = fssm.clone();
    let bad_end_val = (bad_end.len() - 4) as u32;
    bad_end[0xE8..0xEC].copy_from_slice(&bad_end_val.to_le_bytes());
    let bad_end_dxil = build_nobc_dxil_chunk(
        0,
        6,
        0,
        &build_xbch_envelope(XBCH_VERSION, &zlib_compress(&bad_end), bad_end.len() as u32),
    );
    assert!(matches!(
        unpack_nobc_fssm(&bad_end_dxil),
        Err(ShaderBridgeError::Malformed(_))
    ));

    // Truncated FSSM header (< 0xF0 bytes).
    let short_fssm = vec![0u8; 64];
    let short_dxil = build_nobc_dxil_chunk(
        0,
        6,
        0,
        &build_xbch_envelope(
            XBCH_VERSION,
            &zlib_compress(&short_fssm),
            short_fssm.len() as u32,
        ),
    );
    assert!(matches!(
        unpack_nobc_fssm(&short_dxil),
        Err(ShaderBridgeError::Malformed(_))
    ));

    // ISA containing only s_code_end padding.
    let pad_only_dxil = build_dxil_with_fssm(0, &[S_CODE_END, S_CODE_END], &[]);
    assert!(matches!(
        unpack_nobc_fssm(&pad_only_dxil),
        Err(ShaderBridgeError::Malformed(_))
    ));
}

#[test]
fn compile_fails_closed_on_stage_mismatch_compute_and_unmapped_inputs() {
    let ps_dxil = build_dxil_with_fssm(0, &minimal_ps_isa(), &[]);
    let ps_dxbc = build_dxbc_container(&[(b"DXIL", &ps_dxil)]);
    let ps_container = parse_dxbc_container(&ps_dxbc).unwrap();
    assert!(matches!(
        compile_nobc_fssm_to_spirv(&ps_container, &ps_dxil, ShaderStage::Vertex, None),
        Err(ShaderBridgeError::Malformed(_))
    ));

    // Compute stage metadata unavailable -> fails closed.
    let cs_dxil = build_dxil_with_fssm(5, &[S_ENDPGM], &[]);
    let cs_dxbc = build_dxbc_container(&[(b"DXIL", &cs_dxil)]);
    let cs_container = parse_dxbc_container(&cs_dxbc).unwrap();
    assert!(matches!(
        compile_nobc_fssm_to_spirv(&cs_container, &cs_dxil, ShaderStage::Compute, None),
        Err(ShaderBridgeError::Unsupported(_))
    ));

    // Vertex shader with generic attribute in ISG1 reading v0 (VertexId) now
    // compiles cleanly; reading unmapped v1 still fails closed.
    let vs_attr_isg = build_sig1_chunk(&[("POSITION", 0, 0, 3, 0, 0xF)]);
    let vs_dxil = build_dxil_with_fssm(1, &minimal_vs_isa(), &[]);
    let vs_attr_dxbc = build_dxbc_container(&[(b"ISG1", &vs_attr_isg), (b"DXIL", &vs_dxil)]);
    let vs_attr_container = parse_dxbc_container(&vs_attr_dxbc).unwrap();
    let vs_attr_spv =
        compile_nobc_fssm_to_spirv(&vs_attr_container, &vs_dxil, ShaderStage::Vertex, None)
            .expect("VS with POSITION in ISG1 reading v0 (VertexId) compiles");
    assert_eq!(vs_attr_spv[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&vs_attr_spv),
        None,
        "VS with POSITION in ISG1 reading v0 spirv-val"
    );

    let mut bad_vs_v1 = vec![vop1(1, 2, 0x100 + 1), vop1(1, 3, 0xF2)];
    bad_vs_v1.extend_from_slice(&exp_inst(12, 0xF, 2, 2, 2, 3, false, true, false));
    bad_vs_v1.push(S_ENDPGM);
    let bad_vs_v1_dxil = build_dxil_with_fssm(1, &bad_vs_v1, &[]);
    let bad_vs_v1_dxbc =
        build_dxbc_container(&[(b"ISG1", &vs_attr_isg), (b"DXIL", &bad_vs_v1_dxil)]);
    let bad_vs_v1_container = parse_dxbc_container(&bad_vs_v1_dxbc).unwrap();
    assert!(matches!(
        compile_nobc_fssm_to_spirv(
            &bad_vs_v1_container,
            &bad_vs_v1_dxil,
            ShaderStage::Vertex,
            None
        ),
        Err(ShaderBridgeError::Unsupported(_))
    ));

    // Fragment shader reading unmapped VGPR v2 (not barycentric) -> fails closed.
    let mut bad_ps = exp_inst(0, 0x1, 2, 0, 0, 0, false, true, false).to_vec();
    bad_ps.push(S_ENDPGM);
    let bad_ps_dxil = build_dxil_with_fssm(0, &bad_ps, &[]);
    let bad_ps_dxbc = build_dxbc_container(&[(b"DXIL", &bad_ps_dxil)]);
    let bad_ps_container = parse_dxbc_container(&bad_ps_dxbc).unwrap();
    assert!(matches!(
        compile_nobc_fssm_to_spirv(&bad_ps_container, &bad_ps_dxil, ShaderStage::Fragment, None),
        Err(ShaderBridgeError::Unsupported(_))
    ));

    // Header with unsupported shader kind (GS -> stage = None) fails closed instead of defaulting.
    let gs_dxil = build_dxil_with_fssm(2, &minimal_ps_isa(), &[]);
    let gs_dxbc = build_dxbc_container(&[(b"DXIL", &gs_dxil)]);
    let gs_container = parse_dxbc_container(&gs_dxbc).unwrap();
    assert!(matches!(
        compile_nobc_fssm_to_spirv(&gs_container, &gs_dxil, ShaderStage::Fragment, None),
        Err(ShaderBridgeError::Unsupported(_))
    ));

    // Vertex shader with `exp null` (9) or aux `pos1` (13) fails closed under ParamWidths::default().
    for bad_target in [9u32, 13u32] {
        let mut bad_vs = exp_inst(bad_target, 0xF, 0, 0, 0, 0, false, true, false).to_vec();
        bad_vs.push(S_ENDPGM);
        let bad_vs_dxil = build_dxil_with_fssm(1, &bad_vs, &[]);
        let bad_vs_dxbc = build_dxbc_container(&[(b"DXIL", &bad_vs_dxil)]);
        let bad_vs_container = parse_dxbc_container(&bad_vs_dxbc).unwrap();
        let err =
            compile_nobc_fssm_to_spirv(&bad_vs_container, &bad_vs_dxil, ShaderStage::Vertex, None)
                .expect_err("expected Unsupported for disallowed VS exp target");
        assert!(
            matches!(
                err,
                ShaderBridgeError::Unsupported("NOBC FSSM unsupported exp target for stage")
            ),
            "unexpected error for target {bad_target}: {err:?}"
        );
    }

    // RMW scalar op `s_addk_i32 s0, 4` reading entry user SGPR s0 fails closed.
    let mut rmw_sgpr = vec![
        0xB780_0004u32, // s_addk_i32 s0, 4
        vop1(1, 0, 0xF2),
    ];
    rmw_sgpr.extend_from_slice(&exp_inst(0, 0x1, 0, 0, 0, 0, false, true, false));
    rmw_sgpr.push(S_ENDPGM);
    let rmw_sgpr_dxil = build_dxil_with_fssm(0, &rmw_sgpr, &[]);
    let rmw_sgpr_dxbc = build_dxbc_container(&[(b"DXIL", &rmw_sgpr_dxil)]);
    let rmw_sgpr_container = parse_dxbc_container(&rmw_sgpr_dxbc).unwrap();
    let err = compile_nobc_fssm_to_spirv(
        &rmw_sgpr_container,
        &rmw_sgpr_dxil,
        ShaderStage::Fragment,
        None,
    )
    .expect_err("expected Unsupported for s_addk_i32 entry SGPR read");
    assert!(
        matches!(
            err,
            ShaderBridgeError::Unsupported(
                "NOBC FSSM user SGPR binding layout unavailable: missing user-data table"
            )
        ),
        "unexpected error for s_addk_i32: {err:?}"
    );

    // `v_swap_b32 v2, v3` reads its destination `v2` even when `v3` is freshly written.
    let mut swap_vgpr = vec![
        vop1(1, 3, 0xF2),         // v_mov_b32 v3, 1.0
        vop1(0x65, 2, 0x100 + 3), // v_swap_b32 v2, v3 (reads entry v2 via dst)
    ];
    swap_vgpr.extend_from_slice(&exp_inst(0, 0x1, 3, 0, 0, 0, false, true, false));
    swap_vgpr.push(S_ENDPGM);
    let swap_dxil = build_dxil_with_fssm(0, &swap_vgpr, &[]);
    let swap_dxbc = build_dxbc_container(&[(b"DXIL", &swap_dxil)]);
    let swap_container = parse_dxbc_container(&swap_dxbc).unwrap();
    let err = compile_nobc_fssm_to_spirv(&swap_container, &swap_dxil, ShaderStage::Fragment, None)
        .expect_err("expected Unsupported for v_swap_b32 entry dst read");
    assert!(
        matches!(
            err,
            ShaderBridgeError::Unsupported("NOBC FSSM fragment VGPR input mapping unavailable")
        ),
        "unexpected error for v_swap_b32: {err:?}"
    );

    // `v_movrels_b32 v4, v2` implicitly reads VGPR0 (and indexed window v[2..vgprs]).
    let mut movrels_vgpr = vec![
        vop1(1, 2, 0xF2),         // v_mov_b32 v2, 1.0
        vop1(0x43, 4, 0x100 + 2), // v_movrels_b32 v4, v2 (reads v0 + v[2..vgprs])
    ];
    movrels_vgpr.extend_from_slice(&exp_inst(0, 0x1, 4, 0, 0, 0, false, true, false));
    movrels_vgpr.push(S_ENDPGM);
    let movrels_dxil = build_dxil_with_fssm(0, &movrels_vgpr, &[]);
    let movrels_dxbc = build_dxbc_container(&[(b"DXIL", &movrels_dxil)]);
    let movrels_container = parse_dxbc_container(&movrels_dxbc).unwrap();
    let err = compile_nobc_fssm_to_spirv(
        &movrels_container,
        &movrels_dxil,
        ShaderStage::Fragment,
        None,
    )
    .expect_err("expected Unsupported for v_movrels_b32 implicit entry VGPR read");
    assert!(
        matches!(
            err,
            ShaderBridgeError::Unsupported("NOBC FSSM fragment VGPR input mapping unavailable")
        ),
        "unexpected error for v_movrels_b32: {err:?}"
    );
}

#[test]
fn pre_bitcode_xbch_layout_unpacks_compiles_and_reports_telemetry() {
    let xdat_prefix = b"XDAT\x03\x00\x00\x00\x10\x00\x00\x00\x00\x00\x00\x00";
    let vs_isa = minimal_vs_isa();
    let vs_dxil = build_pre_bitcode_dxil_with_fssm(1, &vs_isa, xdat_prefix);

    // Confirm bitcode_offset > 16, bitcode_size == 4, and b"NOBC" is the final 4 bytes.
    let bitcode_offset = u32::from_le_bytes(vs_dxil[16..20].try_into().unwrap()) as usize;
    let bitcode_size = u32::from_le_bytes(vs_dxil[20..24].try_into().unwrap()) as usize;
    let bitcode_start = 8 + bitcode_offset;
    assert!(bitcode_offset > 16);
    assert_eq!(bitcode_size, NOBC_MAGIC.len());
    assert_eq!(bitcode_start + NOBC_MAGIC.len(), vs_dxil.len());
    assert!(vs_dxil.ends_with(&NOBC_MAGIC));

    assert!(is_nobc_dxil(&vs_dxil));
    assert!(has_xbch_tail(&vs_dxil));

    let unpacked = unpack_nobc_fssm(&vs_dxil).expect("unpack pre-bitcode VS");
    assert_eq!(unpacked.stage, Some(ShaderStage::Vertex));
    assert_eq!(unpacked.xbch_version, XBCH_VERSION);
    assert_eq!(unpacked.fssm_version, FSSM_VERSION);
    assert_eq!(unpacked.isa.len(), (vs_isa.len() - 2) * 4);
    assert!(unpacked.isa.ends_with(&S_ENDPGM.to_le_bytes()));

    let vs_isg = build_sig1_chunk(&[("SV_VertexID", 0, 6, 1, 0, 0x1)]);
    let vs_osg = build_sig1_chunk(&[
        ("SV_Position", 0, 1, 3, 0, 0xF),
        ("TEXCOORD", 0, 0, 3, 1, 0x1),
    ]);
    let vs_dxbc = build_dxbc_container(&[
        (b"ISG1", &vs_isg),
        (b"OSG1", &vs_osg),
        (b"DXIL", &vs_dxil),
        (b"PRIV", b"synthetic-pre-vs"),
    ]);

    let ps_isg = build_sig1_chunk(&[("TEXCOORD", 0, 0, 3, 0, 0x3)]);
    let ps_osg = build_sig1_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    let ps_dxil = build_pre_bitcode_dxil_with_fssm(0, &minimal_ps_isa(), xdat_prefix);
    assert!(ps_dxil.ends_with(&NOBC_MAGIC));
    assert!(has_xbch_tail(&ps_dxil));
    let ps_dxbc =
        build_dxbc_container(&[(b"ISG1", &ps_isg), (b"OSG1", &ps_osg), (b"DXIL", &ps_dxil)]);

    let vs_container = parse_dxbc_container(&vs_dxbc).expect("parse VS DXBC");
    let vs_spv = compile_nobc_fssm_to_spirv(&vs_container, &vs_dxil, ShaderStage::Vertex, None)
        .expect("compile pre-bitcode VS");
    assert_eq!(vs_spv[0], SPIRV_MAGIC);
    assert_eq!(validate_with_spirv_val(&vs_spv), None, "pre VS spirv-val");

    let ps_container = parse_dxbc_container(&ps_dxbc).expect("parse PS DXBC");
    let ps_spv = compile_nobc_fssm_to_spirv(&ps_container, &ps_dxil, ShaderStage::Fragment, None)
        .expect("compile pre-bitcode PS");
    assert_eq!(ps_spv[0], SPIRV_MAGIC);
    assert_eq!(validate_with_spirv_val(&ps_spv), None, "pre PS spirv-val");

    // Pre-bitcode valid FSSM that fails closed because it reads user SGPRs s0, s1.
    let sgpr_isa = [sop2(0, 2, 0, 1), vop1(1, 0, 2), S_ENDPGM];
    let sgpr_dxil = build_pre_bitcode_dxil_with_fssm(0, &sgpr_isa, xdat_prefix);
    let sgpr_dxbc = build_dxbc_container(&[(b"DXIL", &sgpr_dxil)]);

    let mut scanner = DxilScanner::new(DxilScanOptions {
        max_containers: None,
        spirv_val_requested: true,
    });
    scanner.set_spirv_val_available(true);
    let mut validator = |words: &[u32]| validate_with_spirv_val(words).map(|_| "invalid_spv");
    for c in [&vs_dxbc, &ps_dxbc, &sgpr_dxbc] {
        scanner.scan_container_with_validator(c, &mut validator);
    }
    let sum = scanner.finish();

    assert_eq!(sum.compile_outcomes_unique.stripped_nobc, 3);
    assert_eq!(sum.nobc_fssm.unpacked_unique, 3);
    assert_eq!(sum.nobc_fssm.compiled_ok_unique, 2);
    assert_eq!(sum.nobc_fssm.compiled_failed_unique, 1);
    assert_eq!(sum.nobc_fssm.spirv_val_passed_unique, 2);
    assert_eq!(sum.nobc_fssm.spirv_val_failed_unique, 0);
}

#[test]
fn pre_bitcode_xbch_rejects_stream_crossing_nobc_boundary_and_short_offset() {
    let fssm = build_fssm_image(&minimal_ps_isa(), 1);
    let comp = zlib_compress(&fssm);

    // Claim compressed_size extends 4 bytes past bitcode_start into the trailing b"NOBC" sentinel.
    let mut env = build_xbch_envelope(XBCH_VERSION, &comp, fssm.len() as u32);
    let overstated_size = (comp.len() + NOBC_MAGIC.len()) as u32;
    env[0x08..0x0C].copy_from_slice(&overstated_size.to_le_bytes());

    let mut pre = b"XDAT\x00\x00\x00\x00".to_vec();
    pre.extend_from_slice(&env);
    let crossing_dxil = build_pre_bitcode_nobc_dxil_chunk(0, 6, 0, &pre);
    assert!(is_nobc_dxil(&crossing_dxil));
    assert!(has_xbch_tail(&crossing_dxil));
    assert!(matches!(
        unpack_nobc_fssm(&crossing_dxil),
        Err(ShaderBridgeError::Malformed(
            "truncated XBCH compressed stream"
        ))
    ));

    // bitcode_start < 24 overlaps the DxilProgramHeader -> fail closed.
    let mut overlapping = vec![0u8; 24];
    overlapping[0..4].copy_from_slice(&0x0000_0060u32.to_le_bytes());
    overlapping[4..8].copy_from_slice(&6u32.to_le_bytes());
    overlapping[8..12].copy_from_slice(b"DXIL");
    overlapping[12..16].copy_from_slice(&NOBC_MAGIC); // dxil_version bytes hold b"NOBC"
    overlapping[16..20].copy_from_slice(&4u32.to_le_bytes()); // bitcode_start = 8 + 4 = 12 < 24
    overlapping[20..24].copy_from_slice(&4u32.to_le_bytes()); // bitcode_size = 4 -> bc_end = 16
    // Put a valid XBCH envelope after byte 24 to prove we still fail closed on bad offset.
    overlapping.extend_from_slice(&build_xbch_envelope(XBCH_VERSION, &comp, fssm.len() as u32));
    assert!(is_nobc_dxil(&overlapping));
    assert!(!has_xbch_tail(&overlapping));
    assert!(matches!(
        unpack_nobc_fssm(&overlapping),
        Err(ShaderBridgeError::Malformed(
            "NOBC bitcode overlaps DXIL program header"
        ))
    ));
}

const S_INST_PREFETCH_3: u32 = 0xBFA0_0003;
const S_MOV_B32_M0_S10: u32 = 0xBEFC_030A; // s_mov_b32 m0, s10

const fn vop2(op: u32, vdst: u32, vsrc1: u32, src0: u32) -> u32 {
    (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

fn fssm_code_preamble(header: [u32; 4]) -> [u32; 10] {
    [
        header[0],
        header[1],
        header[2],
        header[3],
        0xD580_0001,
        0x0000_0000,
        0x0000_0000,
        0xD580_0002,
        0x0000_0000,
        0x0000_0000,
    ]
}

fn build_pre_bitcode_dxil_with_preamble(
    stage_kind: u16,
    header: [u32; 4],
    isa_words: &[u32],
) -> Vec<u8> {
    let mut words = fssm_code_preamble(header).to_vec();
    words.extend_from_slice(isa_words);
    build_pre_bitcode_dxil_with_fssm(stage_kind, &words, b"XDAT\x00\x00\x00\x00")
}

#[test]
fn fssm_code_preamble_is_stripped_while_preserving_header_offsets() {
    let isa = [S_INST_PREFETCH_3, S_ENDPGM, S_CODE_END];
    let gfx_dxil = build_pre_bitcode_dxil_with_preamble(0, [0, 0, 0, 0], &isa);
    let gfx = unpack_nobc_fssm(&gfx_dxil).expect("unpack graphics FSSM with preamble");
    assert_eq!(gfx.code_off, FSSM_MIN_HEADER_BYTES);
    assert_eq!(gfx.code_size, (10 + isa.len()) * 4);
    assert_eq!(gfx.code_end, FSSM_MIN_HEADER_BYTES + (10 + isa.len()) * 4);
    assert_eq!(
        gfx.isa,
        words_to_bytes(&[S_INST_PREFETCH_3, S_ENDPGM]),
        "graphics preamble and trailing s_code_end should be stripped"
    );

    let cs_dxil = build_pre_bitcode_dxil_with_preamble(5, [1, 1, 0, 0], &isa);
    let cs = unpack_nobc_fssm(&cs_dxil).expect("unpack compute FSSM with preamble");
    assert_eq!(cs.stage, Some(ShaderStage::Compute));
    assert_eq!(cs.code_size, (10 + isa.len()) * 4);
    assert_eq!(
        cs.isa,
        words_to_bytes(&[S_INST_PREFETCH_3, S_ENDPGM]),
        "compute preamble and trailing s_code_end should be stripped"
    );
}

#[test]
fn preamble_fragment_prim_mask_interp_mov_and_compressed_mrt_compile_and_validate() {
    let ps_isg = build_sig1_chunk(&[("TEXCOORD", 0, 0, 3, 0, 0xF)]);
    let ps_osg = build_sig1_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);

    // 1-channel v_interp_mov_f32 + v_cvt_pkrtz_f16_f32 + exp mrt0 compr done vm
    let mut ps1 = vec![
        S_INST_PREFETCH_3,
        S_MOV_B32_M0_S10,
        vintrp(2, 0, 0, 0, 2),   // v_interp_mov_f32 v0, p0, attr0.x
        vop2(0x2F, 0, 0, 0x100), // v_cvt_pkrtz_f16_f32 v0, v0, v0
    ];
    ps1.extend_from_slice(&exp_inst(0, 0xF, 0, 0, 0, 0, true, true, true));
    ps1.push(S_ENDPGM);
    ps1.push(S_CODE_END);

    let ps1_dxil = build_pre_bitcode_dxil_with_preamble(0, [0, 0, 0, 0], &ps1);
    let ps1_dxbc =
        build_dxbc_container(&[(b"ISG1", &ps_isg), (b"OSG1", &ps_osg), (b"DXIL", &ps1_dxil)]);
    let ps1_container = parse_dxbc_container(&ps1_dxbc).expect("parse PS1 DXBC");
    let ps1_spv =
        compile_nobc_fssm_to_spirv(&ps1_container, &ps1_dxil, ShaderStage::Fragment, None)
            .expect("compile 1-channel v_interp_mov_f32 PS");
    assert_eq!(ps1_spv[0], SPIRV_MAGIC);
    assert_eq!(validate_with_spirv_val(&ps1_spv), None, "PS1 spirv-val");

    // 4-channel v_interp_mov_f32 (attr0.xyzw) + 2x v_cvt_pkrtz_f16_f32 + exp mrt0 compr done vm
    let mut ps4 = vec![
        S_INST_PREFETCH_3,
        S_MOV_B32_M0_S10,
        vintrp(2, 0, 0, 0, 2),       // v_interp_mov_f32 v0, p0, attr0.x
        vintrp(2, 1, 0, 1, 2),       // v_interp_mov_f32 v1, p0, attr0.y
        vintrp(2, 2, 0, 2, 2),       // v_interp_mov_f32 v2, p0, attr0.z
        vintrp(2, 3, 0, 3, 2),       // v_interp_mov_f32 v3, p0, attr0.w
        vop2(0x2F, 0, 1, 0x100),     // v_cvt_pkrtz_f16_f32 v0, v0, v1
        vop2(0x2F, 1, 3, 0x100 + 2), // v_cvt_pkrtz_f16_f32 v1, v2, v3
    ];
    ps4.extend_from_slice(&exp_inst(0, 0xF, 0, 0, 1, 1, true, true, true));
    ps4.push(S_ENDPGM);
    ps4.push(S_CODE_END);

    let ps4_dxil = build_pre_bitcode_dxil_with_preamble(0, [0, 0, 0, 0], &ps4);
    let ps4_dxbc =
        build_dxbc_container(&[(b"ISG1", &ps_isg), (b"OSG1", &ps_osg), (b"DXIL", &ps4_dxil)]);
    let ps4_container = parse_dxbc_container(&ps4_dxbc).expect("parse PS4 DXBC");
    let ps4_spv =
        compile_nobc_fssm_to_spirv(&ps4_container, &ps4_dxil, ShaderStage::Fragment, None)
            .expect("compile 4-channel v_interp_mov_f32 PS");
    assert_eq!(ps4_spv[0], SPIRV_MAGIC);
    assert_eq!(validate_with_spirv_val(&ps4_spv), None, "PS4 spirv-val");
}

#[test]
fn prim_mask_m0_exception_fails_closed_when_reused_or_non_vintrp_or_non_fragment() {
    let ps_isg = build_sig1_chunk(&[("TEXCOORD", 0, 0, 3, 0, 0x1)]);
    let ps_osg = build_sig1_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);

    // 1. s10 used in BOTH s_mov_b32 m0, s10 AND s_add_u32 -> MUST fail with user SGPR error.
    let mut reused = vec![
        S_INST_PREFETCH_3,
        S_MOV_B32_M0_S10,
        sop2(0, 11, 10, 0x81), // s_add_u32 s11, s10, 1
        vintrp(2, 0, 0, 0, 2),
        vop1(1, 0, 11), // v_mov_b32 v0, s11
    ];
    reused.extend_from_slice(&exp_inst(0, 0x1, 0, 0, 0, 0, false, true, false));
    reused.push(S_ENDPGM);
    let reused_dxil = build_pre_bitcode_dxil_with_preamble(0, [0, 0, 0, 0], &reused);
    let reused_dxbc = build_dxbc_container(&[
        (b"ISG1", &ps_isg),
        (b"OSG1", &ps_osg),
        (b"DXIL", &reused_dxil),
    ]);
    let reused_container = parse_dxbc_container(&reused_dxbc).unwrap();
    let err =
        compile_nobc_fssm_to_spirv(&reused_container, &reused_dxil, ShaderStage::Fragment, None)
            .expect_err("reused s10 must fail closed");
    assert!(
        matches!(
            err,
            ShaderBridgeError::Unsupported(
                "NOBC FSSM user SGPR binding layout unavailable: missing user-data table"
            )
        ),
        "unexpected error for reused s10: {err:?}"
    );

    // 2. s_mov_b32 m0, s10 followed by v_movrels_b32 reading m0 -> MUST fail closed.
    let mut movrel = vec![
        S_INST_PREFETCH_3,
        S_MOV_B32_M0_S10,
        vop1(1, 2, 0xF2),         // v_mov_b32 v2, 1.0
        vop1(0x43, 4, 0x100 + 2), // v_movrels_b32 v4, v2 (reads m0)
    ];
    movrel.extend_from_slice(&exp_inst(0, 0x1, 4, 0, 0, 0, false, true, false));
    movrel.push(S_ENDPGM);
    let movrel_dxil = build_pre_bitcode_dxil_with_preamble(0, [0, 0, 0, 0], &movrel);
    let movrel_dxbc = build_dxbc_container(&[(b"DXIL", &movrel_dxil)]);
    let movrel_container = parse_dxbc_container(&movrel_dxbc).unwrap();
    let err =
        compile_nobc_fssm_to_spirv(&movrel_container, &movrel_dxil, ShaderStage::Fragment, None)
            .expect_err("v_movrels_b32 reading m0 must fail closed");
    assert!(
        matches!(err, ShaderBridgeError::Unsupported(_)),
        "unexpected error for v_movrels_b32 with m0: {err:?}"
    );

    // 3. Vertex shader with s_mov_b32 m0, s10 -> MUST still fail closed.
    let vs_isg = build_sig1_chunk(&[("SV_VertexID", 0, 6, 1, 0, 0x1)]);
    let vs_osg = build_sig1_chunk(&[("SV_Position", 0, 1, 3, 0, 0xF)]);
    let mut vs_m0 = vec![
        S_INST_PREFETCH_3,
        S_MOV_B32_M0_S10,
        vop1(1, 1, 0x80),
        vop1(1, 2, 0xF0),
        vop1(1, 3, 0xF2),
    ];
    vs_m0.extend_from_slice(&exp_inst(12, 0xF, 1, 2, 1, 3, false, true, false));
    vs_m0.push(S_ENDPGM);
    let vs_dxil = build_pre_bitcode_dxil_with_preamble(1, [0, 0, 0, 0], &vs_m0);
    let vs_dxbc =
        build_dxbc_container(&[(b"ISG1", &vs_isg), (b"OSG1", &vs_osg), (b"DXIL", &vs_dxil)]);
    let vs_container = parse_dxbc_container(&vs_dxbc).unwrap();
    let err = compile_nobc_fssm_to_spirv(&vs_container, &vs_dxil, ShaderStage::Vertex, None)
        .expect_err("vertex shader with s_mov_b32 m0, s10 must fail closed");
    assert!(
        matches!(
            err,
            ShaderBridgeError::Unsupported(
                "NOBC FSSM user SGPR binding layout unavailable: missing user-data table"
            )
        ),
        "unexpected error for VS s_mov_b32 m0, s10: {err:?}"
    );
}

const fn s_mov_b32(sdst: u32, ssrc: u32) -> u32 {
    0xBE80_0300 | (sdst << 16) | ssrc
}

const fn s_buffer_load_dword(sdata: u32, sbase: u32, offset: u32) -> [u32; 2] {
    [
        0xF400_0000 | (0x08 << 18) | (sdata << 6) | (sbase >> 1),
        (125u32 << 25) | (offset & 0x001F_FFFF),
    ]
}

const fn buffer_load_idxen(op: u32, vdata: u32, vaddr: u32, srsrc: u32, offset: u32) -> [u32; 2] {
    [
        0xE000_0000 | (op << 18) | (1 << 13) | (offset & 0xFFF),
        (0x80u32 << 24) | ((srsrc >> 2) << 16) | (vdata << 8) | vaddr,
    ]
}

fn build_fssm_image_with_user_data(
    isa_words: &[u32],
    section_count: u32,
    user_data_off_override: Option<u32>,
    user_data_count_override: Option<u32>,
    user_data: &[FssmUserDataEntry],
) -> Vec<u8> {
    let isa = words_to_bytes(isa_words);
    let table = identity_pixel_table(isa_words);
    let code_off = if table.is_empty() {
        0x100usize
    } else {
        CODE_OFF_WITH_TABLES
    };
    let code_size = isa.len();
    let code_end = code_off + code_size;
    let table_off = code_end;
    let table_bytes = user_data.len() * 20;
    let total_len = table_off + table_bytes;
    let mut raw = vec![0u8; total_len];
    raw[0x00..0x04].copy_from_slice(&FSSM_MAGIC);
    raw[0x04..0x08].copy_from_slice(&FSSM_VERSION.to_le_bytes());
    raw[0x08..0x0C].copy_from_slice(&((total_len - 16) as u32).to_le_bytes());
    raw[0x10..0x14].copy_from_slice(&section_count.to_le_bytes());
    raw[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
    raw[0xC8..0xCC].copy_from_slice(&(code_size as u32).to_le_bytes());
    raw[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
    let off_val = user_data_off_override.unwrap_or(if user_data.is_empty() {
        0xDEAD_BEEF
    } else {
        table_off as u32
    });
    let cnt_val = user_data_count_override.unwrap_or(user_data.len() as u32);
    raw[0xF0..0xF4].copy_from_slice(&off_val.to_le_bytes());
    raw[0xFC..0x100].copy_from_slice(&cnt_val.to_le_bytes());
    raw[code_off..code_end].copy_from_slice(&isa);
    if !table.is_empty() {
        raw[PIXEL_TABLE_OFFSET..PIXEL_TABLE_OFFSET + table.len()].copy_from_slice(&table);
    }
    for (i, entry) in user_data.iter().enumerate() {
        let base = table_off + i * 20;
        raw[base..base + 4].copy_from_slice(&entry.param_index.to_le_bytes());
        raw[base + 4..base + 8].copy_from_slice(&entry.dword_count.to_le_bytes());
        raw[base + 8..base + 12].copy_from_slice(&entry.root_dword_offset.to_le_bytes());
        raw[base + 12..base + 16].copy_from_slice(&entry.sgpr_start.to_le_bytes());
        raw[base + 16..base + 20].copy_from_slice(&entry.flags.to_le_bytes());
    }
    raw
}

fn wrap_fssm_in_nobc_dxil(stage_kind: u16, fssm: &[u8]) -> Vec<u8> {
    let comp = zlib_compress(fssm);
    let mut pre = b"XDAT\x00\x00\x00\x00".to_vec();
    pre.extend_from_slice(&build_xbch_envelope(XBCH_VERSION, &comp, fssm.len() as u32));
    build_pre_bitcode_nobc_dxil_chunk(stage_kind, 6, 0, &pre)
}

fn descriptor_vs_isa() -> Vec<u32> {
    // Reconstruct a 4-dword V# in s[0:3] from user SGPR pair s[8:9],
    // load scalar + indexed vertex data, and export pos0 + param0.
    let mut words = vec![
        s_mov_b32(0, 8),        // s_mov_b32 s0, s8
        sop2(0x10, 1, 9, 0xFF), // s_or_b32 s1, s9, 0x10000
        0x0001_0000,            // literal 0x10000
        s_mov_b32(2, 0xC1),     // s_mov_b32 s2, -1
        s_mov_b32(3, 0xFF),     // s_mov_b32 s3, 0x11014fac
        0x1101_4FAC,            // literal V# word 3
    ];
    words.extend_from_slice(&s_buffer_load_dword(4, 0, 0));
    words.extend_from_slice(&buffer_load_idxen(0x0F, 1, 0, 0, 0)); // buffer_load_dwordx3 v[1:3], v0, s[0:3], 0 idxen
    words.push(vop1(1, 4, 4)); // v_mov_b32 v4, s4
    words.extend_from_slice(&exp_inst(12, 0xF, 1, 2, 3, 4, false, true, false));
    words.extend_from_slice(&exp_inst(32, 0xF, 1, 2, 3, 4, false, false, false));
    words.push(S_ENDPGM);
    words.push(S_CODE_END);
    words
}

#[test]
fn vertex_shader_with_fssm_user_data_table_compiles_for_none_and_root_sig() {
    let vs_isg = build_sig1_chunk(&[("SV_VertexID", 0, 6, 1, 0, 0x1)]);
    let vs_osg = build_sig1_chunk(&[
        ("SV_Position", 0, 1, 3, 0, 0xF),
        ("TEXCOORD", 0, 0, 3, 1, 0xF),
    ]);
    let entry = FssmUserDataEntry {
        param_index: 0,
        dword_count: 2,
        root_dword_offset: 0,
        sgpr_start: 8,
        flags: 0,
    };
    let fssm = build_fssm_image_with_user_data(&descriptor_vs_isa(), 4, None, None, &[entry]);
    let vs_dxil = wrap_fssm_in_nobc_dxil(1, &fssm);
    let vs_dxbc =
        build_dxbc_container(&[(b"ISG1", &vs_isg), (b"OSG1", &vs_osg), (b"DXIL", &vs_dxil)]);
    let vs_container = parse_dxbc_container(&vs_dxbc).expect("parse VS DXBC");

    let unpacked = unpack_nobc_fssm(&vs_dxil).expect("unpack VS with user-data table");
    assert_eq!(unpacked.user_data, vec![entry]);

    // 1. Offline scanner path (`root_sig = None`).
    let spv_none = compile_nobc_fssm_to_spirv(&vs_container, &vs_dxil, ShaderStage::Vertex, None)
        .expect("compile stripped VS with root_sig = None");
    assert_eq!(spv_none[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&spv_none),
        None,
        "VS user_data (root_sig=None) spirv-val"
    );

    // 2. Runtime path (`root_sig = Some(Srv)`).
    let srv_root_sig = NyrsRootSignature {
        parameters: vec![RootParamMeta::Srv {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    };
    let spv_srv = compile_nobc_fssm_to_spirv(
        &vs_container,
        &vs_dxil,
        ShaderStage::Vertex,
        Some(&srv_root_sig),
    )
    .expect("compile stripped VS with SRV root signature");
    assert_eq!(spv_srv[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&spv_srv),
        None,
        "VS user_data (root_sig=Srv) spirv-val"
    );

    // 3. Runtime path (`root_sig = Some(Constants)` with non-zero root_dword_offset).
    let const_entry = FssmUserDataEntry {
        param_index: 0,
        dword_count: 2,
        root_dword_offset: 2,
        sgpr_start: 8,
        flags: 0,
    };
    let const_fssm =
        build_fssm_image_with_user_data(&descriptor_vs_isa(), 4, None, None, &[const_entry]);
    let const_dxil = wrap_fssm_in_nobc_dxil(1, &const_fssm);
    let const_dxbc = build_dxbc_container(&[
        (b"ISG1", &vs_isg),
        (b"OSG1", &vs_osg),
        (b"DXIL", &const_dxil),
    ]);
    let const_container = parse_dxbc_container(&const_dxbc).unwrap();
    let const_root_sig = NyrsRootSignature {
        parameters: vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 4,
        }],
        static_samplers: Vec::new(),
    };
    let spv_const = compile_nobc_fssm_to_spirv(
        &const_container,
        &const_dxil,
        ShaderStage::Vertex,
        Some(&const_root_sig),
    )
    .expect("compile stripped VS with Constants root signature");
    assert_eq!(spv_const[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&spv_const),
        None,
        "VS user_data (root_sig=Constants) spirv-val"
    );

    // 4. Unread user-data entry referencing a `Table` parameter is skipped when
    //    its SGPR range (`s10`) is disjoint from `real_sgpr_reads` (`s[8:9]`).
    let unread_table_entry = FssmUserDataEntry {
        param_index: 1,
        dword_count: 1,
        root_dword_offset: 0,
        sgpr_start: 10,
        flags: 0,
    };
    let mixed_fssm = build_fssm_image_with_user_data(
        &descriptor_vs_isa(),
        4,
        None,
        None,
        &[entry, unread_table_entry],
    );
    let mixed_dxil = wrap_fssm_in_nobc_dxil(1, &mixed_fssm);
    let mixed_dxbc = build_dxbc_container(&[
        (b"ISG1", &vs_isg),
        (b"OSG1", &vs_osg),
        (b"DXIL", &mixed_dxil),
    ]);
    let mixed_container = parse_dxbc_container(&mixed_dxbc).unwrap();
    let mixed_root_sig = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Srv {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 4)],
            },
        ],
        static_samplers: Vec::new(),
    };
    let spv_mixed = compile_nobc_fssm_to_spirv(
        &mixed_container,
        &mixed_dxil,
        ShaderStage::Vertex,
        Some(&mixed_root_sig),
    )
    .expect("compile stripped VS skipping unread Table user-data entry");
    assert_eq!(spv_mixed[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&spv_mixed),
        None,
        "VS user_data (unread Table skipped) spirv-val"
    );
}

#[test]
fn fssm_user_data_table_fails_closed_on_missing_partial_malformed_and_mismatched_roots() {
    let vs_isg = build_sig1_chunk(&[("SV_VertexID", 0, 6, 1, 0, 0x1)]);
    let vs_osg = build_sig1_chunk(&[
        ("SV_Position", 0, 1, 3, 0, 0xF),
        ("TEXCOORD", 0, 0, 3, 1, 0xF),
    ]);
    let isa = descriptor_vs_isa();

    // 1. Missing user-data table (`0xDEAD_BEEF`, count 0) -> Unsupported.
    let no_tbl_dxil = wrap_fssm_in_nobc_dxil(
        1,
        &build_fssm_image_with_user_data(&isa, 4, None, None, &[]),
    );
    let no_tbl_dxbc = build_dxbc_container(&[
        (b"ISG1", &vs_isg),
        (b"OSG1", &vs_osg),
        (b"DXIL", &no_tbl_dxil),
    ]);
    let no_tbl_container = parse_dxbc_container(&no_tbl_dxbc).unwrap();
    assert!(matches!(
        compile_nobc_fssm_to_spirv(&no_tbl_container, &no_tbl_dxil, ShaderStage::Vertex, None),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM user SGPR binding layout unavailable: missing user-data table"
        ))
    ));

    // 2. Partial coverage (covers only s8, not s9) -> Unsupported.
    let partial_entry = FssmUserDataEntry {
        param_index: 0,
        dword_count: 1,
        root_dword_offset: 0,
        sgpr_start: 8,
        flags: 0,
    };
    let partial_dxil = wrap_fssm_in_nobc_dxil(
        1,
        &build_fssm_image_with_user_data(&isa, 4, None, None, &[partial_entry]),
    );
    let partial_dxbc = build_dxbc_container(&[
        (b"ISG1", &vs_isg),
        (b"OSG1", &vs_osg),
        (b"DXIL", &partial_dxil),
    ]);
    let partial_container = parse_dxbc_container(&partial_dxbc).unwrap();
    assert!(matches!(
        compile_nobc_fssm_to_spirv(&partial_container, &partial_dxil, ShaderStage::Vertex, None),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM user SGPR binding layout unavailable: uncovered SGPR read"
        ))
    ));

    // 3. Malformed tables -> Malformed.
    let bad_sentinel_dxil = wrap_fssm_in_nobc_dxil(
        1,
        &build_fssm_image_with_user_data(&isa, 4, Some(0xDEAD_BEEF), Some(1), &[]),
    );
    assert!(matches!(
        unpack_nobc_fssm(&bad_sentinel_dxil),
        Err(ShaderBridgeError::Malformed(_))
    ));

    let oob_off_dxil = wrap_fssm_in_nobc_dxil(
        1,
        &build_fssm_image_with_user_data(&isa, 4, Some(0x4000), Some(1), &[]),
    );
    assert!(matches!(
        unpack_nobc_fssm(&oob_off_dxil),
        Err(ShaderBridgeError::Malformed(_))
    ));

    let overlap_dxil = wrap_fssm_in_nobc_dxil(
        1,
        &build_fssm_image_with_user_data(
            &isa,
            4,
            None,
            None,
            &[
                FssmUserDataEntry {
                    param_index: 0,
                    dword_count: 2,
                    root_dword_offset: 0,
                    sgpr_start: 8,
                    flags: 0,
                },
                FssmUserDataEntry {
                    param_index: 1,
                    dword_count: 2,
                    root_dword_offset: 0,
                    sgpr_start: 9,
                    flags: 0,
                },
            ],
        ),
    );
    assert!(matches!(
        unpack_nobc_fssm(&overlap_dxil),
        Err(ShaderBridgeError::Malformed(_))
    ));

    // 4. Valid table vs out-of-range or mismatched `root_sig` -> Unsupported.
    let valid_entry = FssmUserDataEntry {
        param_index: 0,
        dword_count: 2,
        root_dword_offset: 0,
        sgpr_start: 8,
        flags: 0,
    };
    let valid_dxil = wrap_fssm_in_nobc_dxil(
        1,
        &build_fssm_image_with_user_data(&isa, 4, None, None, &[valid_entry]),
    );
    let valid_dxbc = build_dxbc_container(&[
        (b"ISG1", &vs_isg),
        (b"OSG1", &vs_osg),
        (b"DXIL", &valid_dxil),
    ]);
    let valid_container = parse_dxbc_container(&valid_dxbc).unwrap();

    let empty_rs = NyrsRootSignature::default();
    assert!(matches!(
        compile_nobc_fssm_to_spirv(
            &valid_container,
            &valid_dxil,
            ShaderStage::Vertex,
            Some(&empty_rs),
        ),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM user SGPR binding layout unavailable: param_index out of bounds"
        ))
    ));

    // Non-zero root_dword_offset on ResourceHeap -> unsupported parameter entry shape.
    let nonzero_heap_entry = FssmUserDataEntry {
        param_index: 0,
        dword_count: 2,
        root_dword_offset: 1,
        sgpr_start: 8,
        flags: 0,
    };
    let nonzero_heap_dxil = wrap_fssm_in_nobc_dxil(
        1,
        &build_fssm_image_with_user_data(&isa, 4, None, None, &[nonzero_heap_entry]),
    );
    let nonzero_heap_dxbc = build_dxbc_container(&[
        (b"ISG1", &vs_isg),
        (b"OSG1", &vs_osg),
        (b"DXIL", &nonzero_heap_dxil),
    ]);
    let nonzero_heap_container = parse_dxbc_container(&nonzero_heap_dxbc).unwrap();
    let heap_rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::ResourceHeap],
        static_samplers: Vec::new(),
    };
    assert!(matches!(
        compile_nobc_fssm_to_spirv(
            &nonzero_heap_container,
            &nonzero_heap_dxil,
            ShaderStage::Vertex,
            Some(&heap_rs),
        ),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM user SGPR binding layout unavailable: unsupported parameter entry shape"
        ))
    ));

    let short_const_rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 1,
        }],
        static_samplers: Vec::new(),
    };
    assert!(matches!(
        compile_nobc_fssm_to_spirv(
            &valid_container,
            &valid_dxil,
            ShaderStage::Vertex,
            Some(&short_const_rs),
        ),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM user SGPR binding layout unavailable: unsupported parameter entry shape"
        ))
    ));

    let nonzero_srv_entry = FssmUserDataEntry {
        param_index: 0,
        dword_count: 2,
        root_dword_offset: 1,
        sgpr_start: 8,
        flags: 0,
    };
    let nonzero_srv_dxil = wrap_fssm_in_nobc_dxil(
        1,
        &build_fssm_image_with_user_data(&isa, 4, None, None, &[nonzero_srv_entry]),
    );
    let nonzero_srv_dxbc = build_dxbc_container(&[
        (b"ISG1", &vs_isg),
        (b"OSG1", &vs_osg),
        (b"DXIL", &nonzero_srv_dxil),
    ]);
    let nonzero_srv_container = parse_dxbc_container(&nonzero_srv_dxbc).unwrap();
    let srv_rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Srv {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    };
    assert!(matches!(
        compile_nobc_fssm_to_spirv(
            &nonzero_srv_container,
            &nonzero_srv_dxil,
            ShaderStage::Vertex,
            Some(&srv_rs),
        ),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM user SGPR binding layout unavailable: unsupported parameter entry shape"
        ))
    ));
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PushMemberKind {
    U32,
    UVec2,
    UVec4,
}

/// Extract the `(byte_offset, member_type)` layout of every `PushConstant`
/// `OpVariable` block struct declared in `words`.
fn extract_push_constant_blocks(words: &[u32]) -> Vec<Vec<(u32, PushMemberKind)>> {
    use std::collections::{HashMap, HashSet};

    assert!(words.len() >= 5, "SPIR-V module shorter than header");
    assert_eq!(words[0], SPIRV_MAGIC, "invalid SPIR-V magic");

    const OP_TYPE_INT: u16 = 21;
    const OP_TYPE_VECTOR: u16 = 23;
    const OP_TYPE_STRUCT: u16 = 30;
    const OP_TYPE_POINTER: u16 = 32;
    const OP_VARIABLE: u16 = 59;
    const OP_DECORATE: u16 = 71;
    const OP_MEMBER_DECORATE: u16 = 72;
    const SC_PUSH_CONSTANT: u32 = 9;
    const DEC_BLOCK: u32 = 2;
    const DEC_OFFSET: u32 = 35;

    let mut int32_ids: HashSet<u32> = HashSet::new();
    let mut member_types: HashMap<u32, PushMemberKind> = HashMap::new();
    let mut struct_members: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut block_structs: HashSet<u32> = HashSet::new();
    let mut member_offsets: HashMap<(u32, u32), u32> = HashMap::new();
    let mut push_ptr_pointees: HashMap<u32, u32> = HashMap::new();
    let mut push_vars: Vec<u32> = Vec::new();

    let mut i = 5usize;
    while i < words.len() {
        let word = words[i];
        let wc = (word >> 16) as usize;
        let op = (word & 0xFFFF) as u16;
        assert!(
            wc >= 1 && i + wc <= words.len(),
            "malformed SPIR-V word count"
        );
        let ops = &words[i + 1..i + wc];
        match op {
            OP_TYPE_INT if ops.len() >= 3 && ops[1] == 32 => {
                int32_ids.insert(ops[0]);
                member_types.insert(ops[0], PushMemberKind::U32);
            }
            OP_TYPE_VECTOR if ops.len() >= 3 && int32_ids.contains(&ops[1]) => match ops[2] {
                2 => {
                    member_types.insert(ops[0], PushMemberKind::UVec2);
                }
                4 => {
                    member_types.insert(ops[0], PushMemberKind::UVec4);
                }
                _ => {}
            },
            OP_TYPE_STRUCT if !ops.is_empty() => {
                struct_members.insert(ops[0], ops[1..].to_vec());
            }
            OP_TYPE_POINTER if ops.len() >= 3 && ops[1] == SC_PUSH_CONSTANT => {
                push_ptr_pointees.insert(ops[0], ops[2]);
            }
            OP_VARIABLE if ops.len() >= 3 && ops[2] == SC_PUSH_CONSTANT => {
                push_vars.push(ops[0]);
            }
            OP_DECORATE if ops.len() >= 2 && ops[1] == DEC_BLOCK => {
                block_structs.insert(ops[0]);
            }
            OP_MEMBER_DECORATE if ops.len() >= 4 && ops[2] == DEC_OFFSET => {
                member_offsets.insert((ops[0], ops[1]), ops[3]);
            }
            _ => {}
        }
        i += wc;
    }

    push_vars
        .into_iter()
        .map(|ptr_ty| {
            let struct_id = *push_ptr_pointees
                .get(&ptr_ty)
                .expect("PushConstant OpVariable type must be OpTypePointer PushConstant");
            assert!(
                block_structs.contains(&struct_id),
                "PushConstant struct %{struct_id} missing Block decoration"
            );
            let fields = struct_members
                .get(&struct_id)
                .expect("PushConstant pointee must be OpTypeStruct");
            let mut out = Vec::with_capacity(fields.len());
            for (idx, &ty_id) in fields.iter().enumerate() {
                let offset = *member_offsets
                    .get(&(struct_id, idx as u32))
                    .expect("PushConstant struct member missing Offset decoration");
                let kind = *member_types
                    .get(&ty_id)
                    .expect("PushConstant struct member must be u32/uvec2/uvec4");
                out.push((offset, kind));
            }
            out.sort_by_key(|&(off, _)| off);
            out
        })
        .collect()
}

fn synthetic_static_sampler(shader_register: u32) -> gantry_host_api::pipeline::StaticSampler {
    use gantry_host_api::descriptor::{AddressMode, BorderColor, Filter, SamplerDesc};
    gantry_host_api::pipeline::StaticSampler {
        shader_register,
        register_space: 0,
        desc: SamplerDesc {
            filter: Filter::Linear,
            mip_filter: Filter::Linear,
            address_u: AddressMode::Clamp,
            address_v: AddressMode::Clamp,
            address_w: AddressMode::Clamp,
            mip_lod_bias: 0.0,
            max_anisotropy: 1,
            compare: None,
            min_lod: 0.0,
            max_lod: 0.0,
            border_color: BorderColor::TransparentBlack,
        },
    }
}

fn shared_mixed_root_sig() -> NyrsRootSignature {
    NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Srv {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 3,
            },
            RootParamMeta::Table {
                shader_register: 1,
                register_space: 0,
                ranges: vec![
                    TableRange::new(DescriptorKind::ShaderResourceView, 4),
                    TableRange::new(DescriptorKind::UnorderedAccessView, 2),
                ],
            },
        ],
        static_samplers: vec![synthetic_static_sampler(0)],
    }
}

#[test]
fn zero_sgpr_ps_emits_root_block_matching_root_signature_and_keeps_offline_minimal() {
    let ps_isg = build_sig1_chunk(&[("TEXCOORD", 0, 0, 3, 0, 0xF)]);
    let ps_osg = build_sig1_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    let ps_dxil = build_dxil_with_fssm(0, &minimal_ps_isa(), &[]);
    let ps_dxbc =
        build_dxbc_container(&[(b"ISG1", &ps_isg), (b"OSG1", &ps_osg), (b"DXIL", &ps_dxil)]);
    let ps_container = parse_dxbc_container(&ps_dxbc).expect("parse PS DXBC");

    // 1. Offline mode (`root_sig = None`): unchanged minimal [(0, U32)] push block.
    let spv_none = compile_nobc_fssm_to_spirv(&ps_container, &ps_dxil, ShaderStage::Fragment, None)
        .expect("compile zero-SGPR PS with root_sig=None");
    assert_eq!(
        validate_with_spirv_val(&spv_none),
        None,
        "PS None spirv-val"
    );
    assert_eq!(
        extract_push_constant_blocks(&spv_none),
        vec![vec![(0, PushMemberKind::U32)]]
    );

    // 2. Empty `root_sig = Some(default)`: [(0, U32)].
    let empty_rs = NyrsRootSignature::default();
    let spv_empty = compile_nobc_fssm_to_spirv(
        &ps_container,
        &ps_dxil,
        ShaderStage::Fragment,
        Some(&empty_rs),
    )
    .expect("compile zero-SGPR PS with empty root_sig");
    assert_eq!(
        validate_with_spirv_val(&spv_empty),
        None,
        "PS empty rs spirv-val"
    );
    assert_eq!(
        extract_push_constant_blocks(&spv_empty),
        vec![vec![(0, PushMemberKind::U32)]]
    );

    // 3. Shared root sig (`Srv` + `Constants(3)` + `Table(2)` coalesced to `Table(1)` + static sampler).
    let mixed_rs = shared_mixed_root_sig();
    let expected_mixed = vec![
        (0, PushMemberKind::UVec4),  // Srv @ dword 0
        (16, PushMemberKind::U32),   // Constants[0] @ dword 4
        (20, PushMemberKind::U32),   // Constants[1] @ dword 5
        (24, PushMemberKind::U32),   // Constants[2] @ dword 6
        (32, PushMemberKind::UVec2), // Coalesced Table @ dword 8 (aligned to 2)
        (40, PushMemberKind::UVec2), // Static sampler table @ dword 10
    ];
    let spv_ps_mixed = compile_nobc_fssm_to_spirv(
        &ps_container,
        &ps_dxil,
        ShaderStage::Fragment,
        Some(&mixed_rs),
    )
    .expect("compile zero-SGPR PS with mixed root_sig");
    assert_eq!(
        validate_with_spirv_val(&spv_ps_mixed),
        None,
        "PS mixed rs spirv-val"
    );
    assert_eq!(
        extract_push_constant_blocks(&spv_ps_mixed),
        vec![expected_mixed.clone()]
    );

    // Verify stripped VS reading `s[8:9]` with the same root sig emits the exact same layout.
    let vs_isg = build_sig1_chunk(&[("SV_VertexID", 0, 6, 1, 0, 0x1)]);
    let vs_osg = build_sig1_chunk(&[
        ("SV_Position", 0, 1, 3, 0, 0xF),
        ("TEXCOORD", 0, 0, 3, 1, 0xF),
    ]);
    let vs_entry = FssmUserDataEntry {
        param_index: 0,
        dword_count: 2,
        root_dword_offset: 0,
        sgpr_start: 8,
        flags: 0,
    };
    let vs_dxil = wrap_fssm_in_nobc_dxil(
        1,
        &build_fssm_image_with_user_data(&descriptor_vs_isa(), 4, None, None, &[vs_entry]),
    );
    let vs_dxbc =
        build_dxbc_container(&[(b"ISG1", &vs_isg), (b"OSG1", &vs_osg), (b"DXIL", &vs_dxil)]);
    let vs_container = parse_dxbc_container(&vs_dxbc).expect("parse VS DXBC");
    let spv_vs_mixed = compile_nobc_fssm_to_spirv(
        &vs_container,
        &vs_dxil,
        ShaderStage::Vertex,
        Some(&mixed_rs),
    )
    .expect("compile VS with mixed root_sig");
    assert_eq!(
        validate_with_spirv_val(&spv_vs_mixed),
        None,
        "VS mixed rs spirv-val"
    );
    assert_eq!(
        extract_push_constant_blocks(&spv_vs_mixed),
        vec![expected_mixed.clone()]
    );

    // 4. All remaining root parameter variants + alignment padding (`Constants(1)` + `Cbv` +
    //    `Uav` + `ResourceHeap` + `SamplerHeap` + static sampler).
    let all_rs = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 1,
            },
            RootParamMeta::Cbv {
                shader_register: 1,
                register_space: 0,
            },
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::ResourceHeap,
            RootParamMeta::SamplerHeap,
        ],
        static_samplers: vec![synthetic_static_sampler(0)],
    };
    let expected_all = vec![
        (0, PushMemberKind::U32),    // Constants[0] @ dword 0
        (16, PushMemberKind::UVec4), // Cbv @ dword 4 (aligned to 4)
        (32, PushMemberKind::UVec4), // Uav @ dword 8
        (48, PushMemberKind::UVec4), // ResourceHeap @ dword 12
        (64, PushMemberKind::UVec4), // SamplerHeap @ dword 16
        (80, PushMemberKind::UVec2), // Static sampler table @ dword 20
    ];
    let spv_ps_all = compile_nobc_fssm_to_spirv(
        &ps_container,
        &ps_dxil,
        ShaderStage::Fragment,
        Some(&all_rs),
    )
    .expect("compile zero-SGPR PS with all root param variants");
    assert_eq!(
        validate_with_spirv_val(&spv_ps_all),
        None,
        "PS all variants rs spirv-val"
    );
    assert_eq!(
        extract_push_constant_blocks(&spv_ps_all),
        vec![expected_all]
    );

    // 5. Preamble PS whose only SGPR reference is `s_mov_b32 m0, s10` (so `real_sgpr_reads`
    //    is empty after stripping `prim_mask_m0_inits`) still emits the root signature block.
    let mut ps_m0 = vec![
        S_INST_PREFETCH_3,
        S_MOV_B32_M0_S10,
        vintrp(2, 0, 0, 0, 2),
        vop2(0x2F, 0, 0, 0x100),
    ];
    ps_m0.extend_from_slice(&exp_inst(0, 0xF, 0, 0, 0, 0, true, true, true));
    ps_m0.push(S_ENDPGM);
    ps_m0.push(S_CODE_END);
    let ps_m0_dxil = build_pre_bitcode_dxil_with_preamble(0, [0, 0, 0, 0], &ps_m0);
    let ps_m0_dxbc = build_dxbc_container(&[
        (b"ISG1", &ps_isg),
        (b"OSG1", &ps_osg),
        (b"DXIL", &ps_m0_dxil),
    ]);
    let ps_m0_container = parse_dxbc_container(&ps_m0_dxbc).expect("parse PS m0 DXBC");
    let spv_ps_m0 = compile_nobc_fssm_to_spirv(
        &ps_m0_container,
        &ps_m0_dxil,
        ShaderStage::Fragment,
        Some(&mixed_rs),
    )
    .expect("compile preamble m0 PS with mixed root_sig");
    assert_eq!(
        validate_with_spirv_val(&spv_ps_m0),
        None,
        "PS m0 mixed rs spirv-val"
    );
    assert_eq!(
        extract_push_constant_blocks(&spv_ps_m0),
        vec![expected_mixed]
    );

    // 6. Malformed root signatures still fail closed even when `real_sgpr_reads` is empty.
    let zero_const_rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 0,
        }],
        static_samplers: Vec::new(),
    };
    assert!(matches!(
        compile_nobc_fssm_to_spirv(
            &ps_container,
            &ps_dxil,
            ShaderStage::Fragment,
            Some(&zero_const_rs),
        ),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM user SGPR binding layout unavailable: empty root constants"
        ))
    ));
    let empty_table_rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: Vec::new(),
        }],
        static_samplers: Vec::new(),
    };
    assert!(matches!(
        compile_nobc_fssm_to_spirv(
            &ps_container,
            &ps_dxil,
            ShaderStage::Fragment,
            Some(&empty_table_rs),
        ),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM user SGPR binding layout unavailable: empty descriptor table"
        ))
    ));
}

#[test]
fn create_graphics_pipeline_state_pairs_sgpr_vs_and_zero_sgpr_ps_with_shared_root_sig() {
    use std::ffi::c_void;
    use std::sync::{Arc, Mutex};

    use gantry_host_api::HostGpu;
    use gantry_host_api::command::{
        Barrier, BufferCopy, BufferTextureCopy, CommandListKind, DescriptorTable, DispatchArgs,
        DrawArgs, DrawIndexedArgs, IndexBufferView, RenderPassDesc, RootConstants, RootDescriptor,
        ScissorRect, SubmitDesc, TextureCopy, VertexBufferView, Viewport,
    };
    use gantry_host_api::descriptor::{
        Descriptor, DescriptorCopy, DescriptorHeapDesc, DescriptorRange,
    };
    use gantry_host_api::device::{AdapterInfo, DeviceInfo, Features};
    use gantry_host_api::error::GpuResult;
    use gantry_host_api::handle::{
        BufferId, CommandListId, ComputePipelineId, DescriptorHeapId, FenceId, GraphicsPipelineId,
        HeapId, RootSignatureId, SwapchainId, TextureId, TextureViewId,
    };
    use gantry_host_api::mock::MockHost;
    use gantry_host_api::pipeline::{
        ComputePipelineDesc, GraphicsPipelineDesc, RootSignatureDesc, ShaderCode,
    };
    use gantry_host_api::resource::{
        BufferDesc, GpuAddress, MappedRange, MemoryHeapDesc, TextureDesc, TextureViewDesc,
    };
    use gantry_host_api::swapchain::{AcquiredImage, PresentResult, SwapchainDesc, SwapchainInfo};
    use nyxia_d3d12::com::{
        IID_ID3D12PIPELINE_STATE, IID_ID3D12ROOT_SIGNATURE, IUnknownVtbl, S_OK,
    };
    use nyxia_d3d12::device::create_device;
    use nyxia_d3d12::types::{
        D3D12_GRAPHICS_PIPELINE_STATE_DESC, D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        D3D12_SHADER_BYTECODE, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC,
    };

    struct CapturingHost {
        inner: MockHost,
        captured: Mutex<Vec<(Vec<u32>, Vec<u32>)>>,
    }

    impl CapturingHost {
        fn new() -> Self {
            Self {
                inner: MockHost::new(),
                captured: Mutex::new(Vec::new()),
            }
        }
    }

    impl HostGpu for CapturingHost {
        fn adapter_info(&self) -> &AdapterInfo {
            self.inner.adapter_info()
        }
        fn device_info(&self) -> DeviceInfo {
            self.inner.device_info()
        }
        fn features(&self) -> &Features {
            self.inner.features()
        }
        fn create_descriptor_heap(&self, desc: &DescriptorHeapDesc) -> GpuResult<DescriptorHeapId> {
            self.inner.create_descriptor_heap(desc)
        }
        fn destroy_descriptor_heap(&self, heap: DescriptorHeapId) {
            self.inner.destroy_descriptor_heap(heap);
        }
        fn create_buffer(&self, desc: &BufferDesc) -> GpuResult<BufferId> {
            self.inner.create_buffer(desc)
        }
        fn destroy_buffer(&self, buffer: BufferId) {
            self.inner.destroy_buffer(buffer);
        }
        fn buffer_desc(&self, buffer: BufferId) -> GpuResult<BufferDesc> {
            self.inner.buffer_desc(buffer)
        }
        fn buffer_address(&self, buffer: BufferId) -> GpuResult<GpuAddress> {
            self.inner.buffer_address(buffer)
        }
        fn map_buffer(
            &self,
            buffer: BufferId,
            offset: u64,
            size: u64,
        ) -> GpuResult<MappedRange<'_>> {
            self.inner.map_buffer(buffer, offset, size)
        }
        fn unmap_buffer(&self, range: MappedRange<'_>) {
            self.inner.unmap_buffer(range);
        }
        fn create_texture(&self, desc: &TextureDesc) -> GpuResult<TextureId> {
            self.inner.create_texture(desc)
        }
        fn destroy_texture(&self, texture: TextureId) {
            self.inner.destroy_texture(texture);
        }
        fn texture_desc(&self, texture: TextureId) -> GpuResult<TextureDesc> {
            self.inner.texture_desc(texture)
        }
        fn create_texture_view(&self, desc: &TextureViewDesc) -> GpuResult<TextureViewId> {
            self.inner.create_texture_view(desc)
        }
        fn destroy_texture_view(&self, view: TextureViewId) {
            self.inner.destroy_texture_view(view);
        }
        fn write_descriptors(
            &self,
            heap: DescriptorHeapId,
            first: u32,
            descriptors: &[Descriptor],
        ) -> GpuResult<()> {
            self.inner.write_descriptors(heap, first, descriptors)
        }
        fn copy_descriptors(&self, copies: &[DescriptorCopy]) -> GpuResult<()> {
            self.inner.copy_descriptors(copies)
        }
        fn descriptors_written(&self, range: DescriptorRange) {
            self.inner.descriptors_written(range);
        }
        fn create_root_signature(
            &self,
            desc: &RootSignatureDesc<'_>,
        ) -> GpuResult<RootSignatureId> {
            self.inner.create_root_signature(desc)
        }
        fn destroy_root_signature(&self, signature: RootSignatureId) {
            self.inner.destroy_root_signature(signature);
        }
        fn create_graphics_pipeline(
            &self,
            desc: &GraphicsPipelineDesc<'_>,
        ) -> GpuResult<GraphicsPipelineId> {
            let vs = match desc.vertex.code {
                ShaderCode::Spirv(words) => words.to_vec(),
                other => panic!("expected SPIR-V VS, got {:?}", other.format()),
            };
            let ps = match desc.fragment.code {
                ShaderCode::Spirv(words) => words.to_vec(),
                other => panic!("expected SPIR-V PS, got {:?}", other.format()),
            };
            self.captured.lock().unwrap().push((vs, ps));
            self.inner.create_graphics_pipeline(desc)
        }
        fn destroy_graphics_pipeline(&self, pipeline: GraphicsPipelineId) {
            self.inner.destroy_graphics_pipeline(pipeline);
        }
        fn create_compute_pipeline(
            &self,
            desc: &ComputePipelineDesc<'_>,
        ) -> GpuResult<ComputePipelineId> {
            self.inner.create_compute_pipeline(desc)
        }
        fn destroy_compute_pipeline(&self, pipeline: ComputePipelineId) {
            self.inner.destroy_compute_pipeline(pipeline);
        }
        fn create_command_list(&self, kind: CommandListKind) -> GpuResult<CommandListId> {
            self.inner.create_command_list(kind)
        }
        fn destroy_command_list(&self, list: CommandListId) {
            self.inner.destroy_command_list(list);
        }
        fn begin_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.begin_command_list(list)
        }
        fn end_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.end_command_list(list)
        }
        fn reset_command_list(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.reset_command_list(list)
        }
        fn barriers(&self, list: CommandListId, barriers: &[Barrier]) -> GpuResult<()> {
            self.inner.barriers(list, barriers)
        }
        fn copy_buffer(&self, list: CommandListId, copy: &BufferCopy) -> GpuResult<()> {
            self.inner.copy_buffer(list, copy)
        }
        fn copy_texture(&self, list: CommandListId, copy: &TextureCopy) -> GpuResult<()> {
            self.inner.copy_texture(list, copy)
        }
        fn copy_buffer_to_texture(
            &self,
            list: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_buffer_to_texture(list, copy)
        }
        fn copy_texture_to_buffer(
            &self,
            list: CommandListId,
            copy: &BufferTextureCopy,
        ) -> GpuResult<()> {
            self.inner.copy_texture_to_buffer(list, copy)
        }
        fn clear_render_target(
            &self,
            list: CommandListId,
            view: TextureViewId,
            color: [f32; 4],
        ) -> GpuResult<()> {
            self.inner.clear_render_target(list, view, color)
        }
        fn clear_depth_stencil(
            &self,
            list: CommandListId,
            view: TextureViewId,
            depth: f32,
            stencil: u8,
        ) -> GpuResult<()> {
            self.inner.clear_depth_stencil(list, view, depth, stencil)
        }
        fn begin_render_pass(
            &self,
            list: CommandListId,
            desc: &RenderPassDesc<'_>,
        ) -> GpuResult<()> {
            self.inner.begin_render_pass(list, desc)
        }
        fn end_render_pass(&self, list: CommandListId) -> GpuResult<()> {
            self.inner.end_render_pass(list)
        }
        fn set_viewports(&self, list: CommandListId, viewports: &[Viewport]) -> GpuResult<()> {
            self.inner.set_viewports(list, viewports)
        }
        fn set_scissors(&self, list: CommandListId, scissors: &[ScissorRect]) -> GpuResult<()> {
            self.inner.set_scissors(list, scissors)
        }
        fn bind_graphics_pipeline(
            &self,
            list: CommandListId,
            pipeline: GraphicsPipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_graphics_pipeline(list, pipeline)
        }
        fn bind_compute_pipeline(
            &self,
            list: CommandListId,
            pipeline: ComputePipelineId,
        ) -> GpuResult<()> {
            self.inner.bind_compute_pipeline(list, pipeline)
        }
        fn set_root_constants(
            &self,
            list: CommandListId,
            constants: RootConstants<'_>,
        ) -> GpuResult<()> {
            self.inner.set_root_constants(list, constants)
        }
        fn set_root_descriptor(
            &self,
            list: CommandListId,
            descriptor: RootDescriptor,
        ) -> GpuResult<()> {
            self.inner.set_root_descriptor(list, descriptor)
        }
        fn set_descriptor_table(
            &self,
            list: CommandListId,
            table: DescriptorTable<'_>,
        ) -> GpuResult<()> {
            self.inner.set_descriptor_table(list, table)
        }
        fn set_vertex_buffers(
            &self,
            list: CommandListId,
            first_slot: u32,
            views: &[VertexBufferView],
        ) -> GpuResult<()> {
            self.inner.set_vertex_buffers(list, first_slot, views)
        }
        fn set_index_buffer(&self, list: CommandListId, view: IndexBufferView) -> GpuResult<()> {
            self.inner.set_index_buffer(list, view)
        }
        fn draw(&self, list: CommandListId, args: DrawArgs) -> GpuResult<()> {
            self.inner.draw(list, args)
        }
        fn draw_indexed(&self, list: CommandListId, args: DrawIndexedArgs) -> GpuResult<()> {
            self.inner.draw_indexed(list, args)
        }
        fn dispatch(&self, list: CommandListId, args: DispatchArgs) -> GpuResult<()> {
            self.inner.dispatch(list, args)
        }
        fn create_fence(&self, initial_value: u64) -> GpuResult<FenceId> {
            self.inner.create_fence(initial_value)
        }
        fn destroy_fence(&self, fence: FenceId) {
            self.inner.destroy_fence(fence);
        }
        fn fence_value(&self, fence: FenceId) -> GpuResult<u64> {
            self.inner.fence_value(fence)
        }
        fn submit(&self, desc: &SubmitDesc<'_>) -> GpuResult<()> {
            self.inner.submit(desc)
        }
        fn wait_fence(&self, fence: FenceId, value: u64, timeout_ns: Option<u64>) -> GpuResult<()> {
            self.inner.wait_fence(fence, value, timeout_ns)
        }
        fn wait_idle(&self) -> GpuResult<()> {
            self.inner.wait_idle()
        }
        fn create_swapchain(&self, desc: &SwapchainDesc) -> GpuResult<SwapchainId> {
            self.inner.create_swapchain(desc)
        }
        fn destroy_swapchain(&self, swapchain: SwapchainId) {
            self.inner.destroy_swapchain(swapchain);
        }
        fn swapchain_info(&self, swapchain: SwapchainId) -> GpuResult<SwapchainInfo> {
            self.inner.swapchain_info(swapchain)
        }
        fn acquire_next_image(
            &self,
            swapchain: SwapchainId,
            timeout_ns: Option<u64>,
        ) -> GpuResult<AcquiredImage> {
            self.inner.acquire_next_image(swapchain, timeout_ns)
        }
        fn present(
            &self,
            swapchain: SwapchainId,
            image: AcquiredImage,
        ) -> GpuResult<PresentResult> {
            self.inner.present(swapchain, image)
        }
        fn resize_swapchain(
            &self,
            swapchain: SwapchainId,
            width: u32,
            height: u32,
        ) -> GpuResult<SwapchainInfo> {
            self.inner.resize_swapchain(swapchain, width, height)
        }
        fn create_heap(&self, desc: &MemoryHeapDesc) -> GpuResult<HeapId> {
            self.inner.create_heap(desc)
        }
        fn destroy_heap(&self, heap: HeapId) {
            self.inner.destroy_heap(heap);
        }
        fn create_placed_buffer(
            &self,
            heap: HeapId,
            offset: u64,
            desc: &BufferDesc,
        ) -> GpuResult<BufferId> {
            self.inner.create_placed_buffer(heap, offset, desc)
        }
    }

    let vs_isg = build_sig1_chunk(&[("SV_VertexID", 0, 6, 1, 0, 0x1)]);
    let vs_osg = build_sig1_chunk(&[
        ("SV_Position", 0, 1, 3, 0, 0xF),
        ("TEXCOORD", 0, 0, 3, 1, 0xF),
    ]);
    let vs_entry = FssmUserDataEntry {
        param_index: 0,
        dword_count: 2,
        root_dword_offset: 0,
        sgpr_start: 8,
        flags: 0,
    };
    let vs_dxil = wrap_fssm_in_nobc_dxil(
        1,
        &build_fssm_image_with_user_data(&descriptor_vs_isa(), 4, None, None, &[vs_entry]),
    );
    let vs_dxbc =
        build_dxbc_container(&[(b"ISG1", &vs_isg), (b"OSG1", &vs_osg), (b"DXIL", &vs_dxil)]);

    let ps_isg = build_sig1_chunk(&[("TEXCOORD", 0, 0, 3, 0, 0xF)]);
    let ps_osg = build_sig1_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    let ps_dxil = build_dxil_with_fssm(0, &minimal_ps_isa(), &[]);
    let ps_dxbc =
        build_dxbc_container(&[(b"ISG1", &ps_isg), (b"OSG1", &ps_osg), (b"DXIL", &ps_dxil)]);

    let host = Arc::new(CapturingHost::new());
    let dev = create_device(host.clone());
    // This test inspects the SPIR-V handed to the host at create time (eager diagnostic mode).
    dev.state.set_eager_pipelines(true);
    let dvt = unsafe { &*dev.vtbl };

    let rs_blob = shared_mixed_root_sig().encode();
    let mut rs_ptr: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        (dvt.create_root_signature)(
            dev.as_void_ptr(),
            0,
            rs_blob.as_ptr() as *const c_void,
            rs_blob.len(),
            &IID_ID3D12ROOT_SIGNATURE,
            &mut rs_ptr,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!rs_ptr.is_null());

    let mut desc: D3D12_GRAPHICS_PIPELINE_STATE_DESC = unsafe { std::mem::zeroed() };
    desc.root_signature = rs_ptr;
    desc.vs = D3D12_SHADER_BYTECODE {
        shader_bytecode: vs_dxbc.as_ptr() as *const c_void,
        byte_length: vs_dxbc.len(),
    };
    desc.ps = D3D12_SHADER_BYTECODE {
        shader_bytecode: ps_dxbc.as_ptr() as *const c_void,
        byte_length: ps_dxbc.len(),
    };
    desc.num_render_targets = 1;
    desc.rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    desc.primitive_topology_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    desc.sample_desc = DXGI_SAMPLE_DESC {
        count: 1,
        quality: 0,
    };

    let mut pso_ptr: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        (dvt.create_graphics_pipeline_state)(
            dev.as_void_ptr(),
            &desc,
            &IID_ID3D12PIPELINE_STATE,
            &mut pso_ptr,
        )
    };
    assert_eq!(hr, S_OK);
    assert!(!pso_ptr.is_null());

    let captured = host.captured.lock().unwrap();
    assert_eq!(captured.len(), 1);
    let (vs_words, ps_words) = &captured[0];
    assert_eq!(validate_with_spirv_val(vs_words), None, "PSO VS spirv-val");
    assert_eq!(validate_with_spirv_val(ps_words), None, "PSO PS spirv-val");

    let expected_layout = vec![vec![
        (0, PushMemberKind::UVec4),
        (16, PushMemberKind::U32),
        (20, PushMemberKind::U32),
        (24, PushMemberKind::U32),
        (32, PushMemberKind::UVec2),
        (40, PushMemberKind::UVec2),
    ]];
    assert_eq!(extract_push_constant_blocks(vs_words), expected_layout);
    assert_eq!(extract_push_constant_blocks(ps_words), expected_layout);

    unsafe {
        let pso_vtbl = *(pso_ptr as *const *const IUnknownVtbl);
        ((*pso_vtbl).release)(pso_ptr);
        let rs_vtbl = *(rs_ptr as *const *const IUnknownVtbl);
        ((*rs_vtbl).release)(rs_ptr);
    }
}

const fn s_load_dword(sdata: u32, sbase: u32, offset: u32) -> [u32; 2] {
    [
        0xF400_0000 | (sdata << 6) | (sbase >> 1),
        (125u32 << 25) | (offset & 0x001F_FFFF),
    ]
}

fn read_single_sgpr_ps_isa(src_sgpr: u32) -> Vec<u32> {
    let mut words = vec![
        s_mov_b32(src_sgpr + 1, 0x80), // high dword = 0 for 32-bit pointer form
    ];
    words.extend_from_slice(&s_load_dword(0, src_sgpr, 0));
    words.push(vop1(1, 0, 0)); // v_mov_b32 v0, s0
    words.push(vop1(1, 1, 0xF2)); // v_mov_b32 v1, 1.0
    words.extend_from_slice(&exp_inst(0, 0xF, 0, 1, 1, 1, false, true, false));
    words.push(S_ENDPGM);
    words.push(S_CODE_END);
    words
}

fn read_pair_sgpr_ps_isa(src_sgpr: u32) -> Vec<u32> {
    let mut words = Vec::new();
    words.extend_from_slice(&s_load_dword(0, src_sgpr, 0));
    words.push(vop1(1, 0, 0)); // v_mov_b32 v0, s0
    words.push(vop1(1, 1, 0xF2)); // v_mov_b32 v1, 1.0
    words.extend_from_slice(&exp_inst(0, 0xF, 0, 1, 1, 1, false, true, false));
    words.push(S_ENDPGM);
    words.push(S_CODE_END);
    words
}

/// Extract sorted, deduplicated member indices passed as the first index of
/// any `OpAccessChain` whose base is a `PushConstant` `OpVariable`.
fn extract_push_constant_member_indices(words: &[u32]) -> Vec<u32> {
    use std::collections::{BTreeSet, HashMap, HashSet};

    const OP_TYPE_INT: u16 = 21;
    const OP_CONSTANT: u16 = 43;
    const OP_VARIABLE: u16 = 59;
    const OP_ACCESS_CHAIN: u16 = 65;
    const SC_PUSH_CONSTANT: u32 = 9;

    let mut int32_types = HashSet::new();
    let mut int32_consts = HashMap::new();
    let mut push_vars = HashSet::new();
    let mut member_indices = BTreeSet::new();

    let mut i = 5usize;
    while i < words.len() {
        let word = words[i];
        let wc = (word >> 16) as usize;
        let op = (word & 0xFFFF) as u16;
        assert!(
            wc >= 1 && i + wc <= words.len(),
            "malformed SPIR-V word count"
        );
        let ops = &words[i + 1..i + wc];
        match op {
            OP_TYPE_INT if ops.len() >= 3 && ops[1] == 32 => {
                int32_types.insert(ops[0]);
            }
            OP_CONSTANT if ops.len() >= 3 && int32_types.contains(&ops[0]) => {
                int32_consts.insert(ops[1], ops[2]);
            }
            OP_VARIABLE if ops.len() >= 3 && ops[2] == SC_PUSH_CONSTANT => {
                push_vars.insert(ops[1]);
            }
            OP_ACCESS_CHAIN if ops.len() >= 4 && push_vars.contains(&ops[2]) => {
                if let Some(&member_idx) = int32_consts.get(&ops[3]) {
                    member_indices.insert(member_idx);
                }
            }
            _ => {}
        }
        i += wc;
    }

    member_indices.into_iter().collect()
}

#[test]
fn table_and_heap_user_data_bindings_compile_and_validate() {
    let ps_isg = build_sig1_chunk(&[("TEXCOORD", 0, 0, 3, 0, 0xF)]);
    let ps_osg = build_sig1_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);

    let table_rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![
                TableRange::new(DescriptorKind::ShaderResourceView, 4),
                TableRange::new(DescriptorKind::UnorderedAccessView, 2),
            ],
        }],
        static_samplers: Vec::new(),
    };
    let expected_table_layout = vec![vec![(0, PushMemberKind::UVec2)]];

    // 1. Table 1-SGPR TablePtr32 (coalesced to single range 0 @ offset 0; range 1 rejected).
    let entry_ptr32 = FssmUserDataEntry {
        param_index: 0,
        dword_count: 1,
        root_dword_offset: 0,
        sgpr_start: 8,
        flags: 0,
    };
    let dxil = wrap_fssm_in_nobc_dxil(
        0,
        &build_fssm_image_with_user_data(
            &read_single_sgpr_ps_isa(8),
            4,
            None,
            None,
            &[entry_ptr32],
        ),
    );
    let dxbc = build_dxbc_container(&[(b"ISG1", &ps_isg), (b"OSG1", &ps_osg), (b"DXIL", &dxil)]);
    let container = parse_dxbc_container(&dxbc).unwrap();
    let spv = compile_nobc_fssm_to_spirv(&container, &dxil, ShaderStage::Fragment, Some(&table_rs))
        .expect("TablePtr32 range 0 failed");
    assert_eq!(spv[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&spv),
        None,
        "TablePtr32 range 0 spirv-val"
    );
    assert_eq!(extract_push_constant_blocks(&spv), expected_table_layout);
    assert_eq!(
        extract_push_constant_member_indices(&spv),
        vec![0],
        "TablePtr32 range 0 should access push-constant member 0"
    );
    let bad_ptr32 = FssmUserDataEntry {
        root_dword_offset: 2,
        ..entry_ptr32
    };
    let bad_dxil = wrap_fssm_in_nobc_dxil(
        0,
        &build_fssm_image_with_user_data(&read_single_sgpr_ps_isa(8), 4, None, None, &[bad_ptr32]),
    );
    let bad_dxbc =
        build_dxbc_container(&[(b"ISG1", &ps_isg), (b"OSG1", &ps_osg), (b"DXIL", &bad_dxil)]);
    let bad_container = parse_dxbc_container(&bad_dxbc).unwrap();
    assert!(matches!(
        compile_nobc_fssm_to_spirv(
            &bad_container,
            &bad_dxil,
            ShaderStage::Fragment,
            Some(&table_rs)
        ),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM user SGPR binding layout unavailable: unsupported parameter entry shape"
        ))
    ));

    // 2. Table 2-SGPR TableLo/TableHi (coalesced to single range 0 @ offset 0; range 1 rejected).
    let entry_lohi = FssmUserDataEntry {
        param_index: 0,
        dword_count: 2,
        root_dword_offset: 0,
        sgpr_start: 8,
        flags: 0,
    };
    let dxil = wrap_fssm_in_nobc_dxil(
        0,
        &build_fssm_image_with_user_data(&read_pair_sgpr_ps_isa(8), 4, None, None, &[entry_lohi]),
    );
    let dxbc = build_dxbc_container(&[(b"ISG1", &ps_isg), (b"OSG1", &ps_osg), (b"DXIL", &dxil)]);
    let container = parse_dxbc_container(&dxbc).unwrap();
    let spv = compile_nobc_fssm_to_spirv(&container, &dxil, ShaderStage::Fragment, Some(&table_rs))
        .expect("TableLo/Hi range 0 failed");
    assert_eq!(spv[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&spv),
        None,
        "TableLo/Hi range 0 spirv-val"
    );
    assert_eq!(extract_push_constant_blocks(&spv), expected_table_layout);
    assert_eq!(
        extract_push_constant_member_indices(&spv),
        vec![0],
        "TableLo/Hi range 0 should access push-constant member 0"
    );
    let bad_lohi = FssmUserDataEntry {
        root_dword_offset: 2,
        ..entry_lohi
    };
    let bad_dxil = wrap_fssm_in_nobc_dxil(
        0,
        &build_fssm_image_with_user_data(&read_pair_sgpr_ps_isa(8), 4, None, None, &[bad_lohi]),
    );
    let bad_dxbc =
        build_dxbc_container(&[(b"ISG1", &ps_isg), (b"OSG1", &ps_osg), (b"DXIL", &bad_dxil)]);
    let bad_container = parse_dxbc_container(&bad_dxbc).unwrap();
    assert!(matches!(
        compile_nobc_fssm_to_spirv(
            &bad_container,
            &bad_dxil,
            ShaderStage::Fragment,
            Some(&table_rs)
        ),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM user SGPR binding layout unavailable: unsupported parameter entry shape"
        ))
    ));

    // 3. ResourceHeap & SamplerHeap: 1-SGPR Ptr32 and 2-SGPR Lo/Hi.
    for (label, param) in [
        ("ResourceHeap", RootParamMeta::ResourceHeap),
        ("SamplerHeap", RootParamMeta::SamplerHeap),
    ] {
        let heap_rs = NyrsRootSignature {
            parameters: vec![param],
            static_samplers: Vec::new(),
        };
        let expected_heap_layout = vec![vec![(0, PushMemberKind::UVec4)]];

        let entry_ptr32 = FssmUserDataEntry {
            param_index: 0,
            dword_count: 1,
            root_dword_offset: 0,
            sgpr_start: 8,
            flags: 0,
        };
        let dxil_32 = wrap_fssm_in_nobc_dxil(
            0,
            &build_fssm_image_with_user_data(
                &read_single_sgpr_ps_isa(8),
                4,
                None,
                None,
                &[entry_ptr32],
            ),
        );
        let dxbc_32 =
            build_dxbc_container(&[(b"ISG1", &ps_isg), (b"OSG1", &ps_osg), (b"DXIL", &dxil_32)]);
        let container_32 = parse_dxbc_container(&dxbc_32).unwrap();
        let spv_32 = compile_nobc_fssm_to_spirv(
            &container_32,
            &dxil_32,
            ShaderStage::Fragment,
            Some(&heap_rs),
        )
        .unwrap_or_else(|e| panic!("{label} Ptr32 failed: {e:?}"));
        assert_eq!(spv_32[0], SPIRV_MAGIC);
        assert_eq!(
            validate_with_spirv_val(&spv_32),
            None,
            "{label} Ptr32 spirv-val"
        );
        assert_eq!(extract_push_constant_blocks(&spv_32), expected_heap_layout);

        let entry_64 = FssmUserDataEntry {
            param_index: 0,
            dword_count: 2,
            root_dword_offset: 0,
            sgpr_start: 8,
            flags: 0,
        };
        let dxil_64 = wrap_fssm_in_nobc_dxil(
            0,
            &build_fssm_image_with_user_data(&read_pair_sgpr_ps_isa(8), 4, None, None, &[entry_64]),
        );
        let dxbc_64 =
            build_dxbc_container(&[(b"ISG1", &ps_isg), (b"OSG1", &ps_osg), (b"DXIL", &dxil_64)]);
        let container_64 = parse_dxbc_container(&dxbc_64).unwrap();
        let spv_64 = compile_nobc_fssm_to_spirv(
            &container_64,
            &dxil_64,
            ShaderStage::Fragment,
            Some(&heap_rs),
        )
        .unwrap_or_else(|e| panic!("{label} Lo/Hi failed: {e:?}"));
        assert_eq!(spv_64[0], SPIRV_MAGIC);
        assert_eq!(
            validate_with_spirv_val(&spv_64),
            None,
            "{label} Lo/Hi spirv-val"
        );
        assert_eq!(extract_push_constant_blocks(&spv_64), expected_heap_layout);
    }
}

#[test]
fn table_and_heap_reject_invalid_user_data_shapes_with_specific_diagnostics() {
    let ps_isg = build_sig1_chunk(&[("TEXCOORD", 0, 0, 3, 0, 0xF)]);
    let ps_osg = build_sig1_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);

    let table_rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![
                TableRange::new(DescriptorKind::ShaderResourceView, 4),
                TableRange::new(DescriptorKind::UnorderedAccessView, 2),
            ],
        }],
        static_samplers: Vec::new(),
    };

    let bad_table_cases = [
        (
            "TablePtr32 odd root_dword_offset",
            read_single_sgpr_ps_isa(8),
            FssmUserDataEntry {
                param_index: 0,
                dword_count: 1,
                root_dword_offset: 1,
                sgpr_start: 8,
                flags: 0,
            },
        ),
        (
            "TablePtr32 range out of bounds",
            read_single_sgpr_ps_isa(8),
            FssmUserDataEntry {
                param_index: 0,
                dword_count: 1,
                root_dword_offset: 4,
                sgpr_start: 8,
                flags: 0,
            },
        ),
        (
            "TableLo/Hi odd root_dword_offset",
            read_pair_sgpr_ps_isa(8),
            FssmUserDataEntry {
                param_index: 0,
                dword_count: 2,
                root_dword_offset: 1,
                sgpr_start: 8,
                flags: 0,
            },
        ),
        (
            "TableLo/Hi range out of bounds",
            read_pair_sgpr_ps_isa(8),
            FssmUserDataEntry {
                param_index: 0,
                dword_count: 2,
                root_dword_offset: 4,
                sgpr_start: 8,
                flags: 0,
            },
        ),
        (
            "Table unsupported dword_count 4",
            read_single_sgpr_ps_isa(8),
            FssmUserDataEntry {
                param_index: 0,
                dword_count: 4,
                root_dword_offset: 0,
                sgpr_start: 8,
                flags: 0,
            },
        ),
    ];

    for (label, isa, entry) in bad_table_cases {
        let dxil = wrap_fssm_in_nobc_dxil(
            0,
            &build_fssm_image_with_user_data(&isa, 4, None, None, &[entry]),
        );
        let dxbc =
            build_dxbc_container(&[(b"ISG1", &ps_isg), (b"OSG1", &ps_osg), (b"DXIL", &dxil)]);
        let container = parse_dxbc_container(&dxbc).unwrap();
        let err =
            compile_nobc_fssm_to_spirv(&container, &dxil, ShaderStage::Fragment, Some(&table_rs))
                .expect_err(label);
        assert!(
            matches!(
                err,
                ShaderBridgeError::Unsupported(
                    "NOBC FSSM user SGPR binding layout unavailable: unsupported parameter entry shape"
                )
            ),
            "{label}: unexpected error {err:?}"
        );
    }

    for (label, param) in [
        ("ResourceHeap", RootParamMeta::ResourceHeap),
        ("SamplerHeap", RootParamMeta::SamplerHeap),
    ] {
        let heap_rs = NyrsRootSignature {
            parameters: vec![param],
            static_samplers: Vec::new(),
        };
        let bad_heap_cases = [
            (
                "nonzero offset",
                FssmUserDataEntry {
                    param_index: 0,
                    dword_count: 1,
                    root_dword_offset: 1,
                    sgpr_start: 8,
                    flags: 0,
                },
            ),
            (
                "dword_count 4",
                FssmUserDataEntry {
                    param_index: 0,
                    dword_count: 4,
                    root_dword_offset: 0,
                    sgpr_start: 8,
                    flags: 0,
                },
            ),
        ];
        for (case, entry) in bad_heap_cases {
            let dxil = wrap_fssm_in_nobc_dxil(
                0,
                &build_fssm_image_with_user_data(
                    &read_single_sgpr_ps_isa(8),
                    4,
                    None,
                    None,
                    &[entry],
                ),
            );
            let dxbc =
                build_dxbc_container(&[(b"ISG1", &ps_isg), (b"OSG1", &ps_osg), (b"DXIL", &dxil)]);
            let container = parse_dxbc_container(&dxbc).unwrap();
            let err = compile_nobc_fssm_to_spirv(
                &container,
                &dxil,
                ShaderStage::Fragment,
                Some(&heap_rs),
            )
            .expect_err(&format!("{label} {case}"));
            assert!(
                matches!(
                    err,
                    ShaderBridgeError::Unsupported(
                        "NOBC FSSM user SGPR binding layout unavailable: unsupported parameter entry shape"
                    )
                ),
                "{label} {case}: unexpected error {err:?}"
            );
        }
    }
}

fn assert_diag_privacy_invariants(line: &str, expected_prefix: &str) {
    assert!(
        line.starts_with(expected_prefix),
        "unexpected prefix: {line}"
    );
    assert!(
        !line.contains('\n') && !line.contains('\r'),
        "diagnostic must be single-line: {line}"
    );
    assert!(
        !line.contains('/') && !line.contains('\\'),
        "diagnostic must not contain path separators: {line}"
    );
    assert!(
        !line.contains("byte_length") && !line.contains("code_size="),
        "diagnostic must not expose dynamic byte lengths: {line}"
    );
    assert!(
        !line.contains("0x00007f"),
        "diagnostic must not contain raw host pointers: {line}"
    );
}

#[test]
fn format_fssm_sgpr_diag_formats_all_fields_and_preserves_privacy() {
    let read: std::collections::BTreeSet<u8> = [0, 1, 2, 3].into_iter().collect();
    let user_data = vec![FssmUserDataEntry {
        param_index: 0,
        dword_count: 2,
        root_dword_offset: 0,
        sgpr_start: 2,
        flags: 0x10,
    }];
    let root_sig = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 4,
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![
                    TableRange::new(DescriptorKind::ShaderResourceView, 4),
                    TableRange::new(DescriptorKind::UnorderedAccessView, 2),
                ],
            },
            RootParamMeta::Cbv {
                shader_register: 1,
                register_space: 0,
            },
            RootParamMeta::ResourceHeap,
        ],
        static_samplers: Vec::new(),
    };
    let isa_words = [
        0xF400_0000u32 | (0x02 << 18) | (4 << 6), // s_load_dwordx4 s[4:7], s[0:1], 0x0
        125u32 << 25,
        S_ENDPGM,
    ];
    let isa_bytes = words_to_bytes(&isa_words);
    let insts = collect_uncovered_sgpr_insts_from_isa(&isa_bytes, &[0, 1]).expect("decode isa");
    assert_eq!(insts, vec!["s_load_dwordx4(s[0:1])".to_string()]);

    let code_off = 0x110usize;
    let code_end = code_off + isa_bytes.len();
    let t1_cnt = 1u32;
    let ud_off = code_end + 20;
    let mut raw = vec![0u8; ud_off + 20];
    raw[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
    raw[0xC8..0xCC].copy_from_slice(&(isa_bytes.len() as u32).to_le_bytes());
    raw[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
    raw[0xF0..0xF4].copy_from_slice(&(ud_off as u32).to_le_bytes());
    raw[0xF8..0xFC].copy_from_slice(&t1_cnt.to_le_bytes());
    raw[0xFC..0x100].copy_from_slice(&1u32.to_le_bytes());
    for i in 0..4u32 {
        let off = 0x100 + (i as usize) * 4;
        raw[off..off + 4].copy_from_slice(&(0x1100 + i).to_le_bytes());
    }
    raw[code_off..code_end].copy_from_slice(&isa_bytes);
    for i in 0..5u32 {
        let off = code_end + (i as usize) * 4;
        raw[off..off + 4].copy_from_slice(&(0x2200 + i).to_le_bytes());
    }
    for i in 0..5u32 {
        let off = ud_off + (i as usize) * 4;
        raw[off..off + 4].copy_from_slice(&(0x3300 + i).to_le_bytes());
    }

    let hdr = FssmDiagHeader::from_raw(&raw, 5, code_off, code_end);

    let line = format_fssm_sgpr_diag(
        ShaderStage::Fragment,
        "uncovered_sgpr",
        &[0, 1],
        &read,
        &user_data,
        Some(&root_sig),
        &insts,
        hdr,
        &raw,
        None,
    );
    assert_diag_privacy_invariants(&line, "[nyxia-d3d12] fssm_sgpr_diag ");
    assert!(!line.contains("swappc_skip="));
    assert_eq!(
        line,
        format!(
            "[nyxia-d3d12] fssm_sgpr_diag stage=fragment reason=uncovered_sgpr uncovered=[s0,s1] read=[s0,s1,s2,s3] ud=[(p=0,dw=2,off=0,s=2,f=0x10)] rs=[Const(4),Table(2),Cbv,ResHeap]+ss=0 insts=[s_load_dwordx4(s[0:1])] hdr={{sec=5,code_off=0x110,ud_off=0x{ud_off:x},ud_cnt=1}} hdr_100_130=[0x00001100,0x00001101,0x00001102,0x00001103] t1_cnt=1 t1_skip=0 t1_sample=[0x00002200,0x00002201,0x00002202,0x00002203,0x00002204] ud_sample=[0x00003300,0x00003301,0x00003302,0x00003303,0x00003304]"
        )
    );

    // When `swappc_skip` is `Some(reason)`, append ` swappc_skip=<reason>`.
    let line_skip = format_fssm_sgpr_diag(
        ShaderStage::Vertex,
        "uncovered_sgpr",
        &[0, 1],
        &read,
        &user_data,
        Some(&root_sig),
        &insts,
        hdr,
        &raw,
        Some("live_dst"),
    );
    assert_diag_privacy_invariants(&line_skip, "[nyxia-d3d12] fssm_sgpr_diag ");
    assert!(line_skip.ends_with(" swappc_skip=live_dst"));

    // Without root signature, and with >16 user-data entries and >6 insts, bounds are enforced.
    let many_ud: Vec<FssmUserDataEntry> = (0..18u32)
        .map(|i| FssmUserDataEntry {
            param_index: i,
            dword_count: 1,
            root_dword_offset: 0,
            sgpr_start: i,
            flags: 0,
        })
        .collect();
    let many_insts: Vec<String> = (0..8).map(|i| format!("s_mov_b32(s{i})")).collect();
    let mut min_raw = vec![0u8; 0xF4];
    min_raw[0xF0..0xF4].copy_from_slice(&0xDEAD_F00Du32.to_le_bytes());
    let minimal_hdr = FssmDiagHeader {
        section_count: 3,
        code_off: 0xF0,
        code_end: 0xF4,
        user_data_off: None,
        user_data_count: 0,
    };
    let line_none = format_fssm_sgpr_diag(
        ShaderStage::Vertex,
        "missing_user_data",
        &[0],
        &read,
        &many_ud,
        None,
        &many_insts,
        minimal_hdr,
        &min_raw,
        None,
    );
    assert_diag_privacy_invariants(&line_none, "[nyxia-d3d12] fssm_sgpr_diag ");
    assert!(line_none.contains("stage=vertex "));
    assert!(line_none.contains("rs=none "));
    assert!(line_none.contains(",+2] rs=none"));
    assert!(line_none.contains("insts=[s_mov_b32(s0),s_mov_b32(s1),s_mov_b32(s2),s_mov_b32(s3),s_mov_b32(s4),s_mov_b32(s5)] "));
    assert!(line_none.contains(
        "hdr={sec=3,code_off=0xf0,ud_off=none,ud_cnt=0} hdr_100_130=[] t1_cnt=0 t1_skip=0 t1_sample=[] ud_sample=[]"
    ));
    assert!(!line_none.contains("0xdeadf00d"));
}

#[test]
fn format_fssm_hdr_diag_dumps_bounded_header_and_ud_sample() {
    let code_off = 0x104usize;
    let code_end = 0x10Cusize;
    let ud_off = 0x10Cusize;
    let mut raw = vec![0u8; ud_off + 25 * 4];
    raw[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
    raw[0xC8..0xCC].copy_from_slice(&0x008u32.to_le_bytes());
    raw[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
    raw[0xF0..0xF4].copy_from_slice(&(ud_off as u32).to_le_bytes());
    raw[0xFC..0x100].copy_from_slice(&5u32.to_le_bytes());
    raw[0x100..0x104].copy_from_slice(&0xCAFE_BABEu32.to_le_bytes());
    // Sentinel ISA words inside [code_off, code_end) must never leak.
    raw[code_off..code_off + 4].copy_from_slice(&0xBADC_0DE1u32.to_le_bytes());
    raw[code_off + 4..code_end].copy_from_slice(&0xBADC_0DE2u32.to_le_bytes());
    for i in 0..25u32 {
        let pos = ud_off + (i as usize) * 4;
        raw[pos..pos + 4].copy_from_slice(&(0x1000 + i).to_le_bytes());
    }

    let hdr = FssmDiagHeader::from_raw(&raw, 7, code_off, code_end);
    assert_eq!(hdr.user_data_off, Some(ud_off as u32));
    assert_eq!(hdr.user_data_count, 5);

    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 4,
        }],
        static_samplers: Vec::new(),
    };
    let line = format_fssm_hdr_diag(
        Some(ShaderStage::Compute),
        "NOBC FSSM stage requires unavailable metadata",
        hdr,
        &raw,
        Some(&rs),
    );
    assert_diag_privacy_invariants(&line, "[nyxia-d3d12] fssm_hdr_diag ");
    assert!(line.contains("stage=compute "));
    assert!(line.contains("reason=NOBC FSSM stage requires unavailable metadata "));
    assert!(line.contains("rs=[Const(4)]+ss=0 "));
    assert!(line.contains("hdr={sec=7,code_off=0x104,code_end=0x10c,ud_off=0x10c,ud_cnt=5}"));
    // 17 dwords from 0xC0..0x104 inclusive because code_off >= 0x104.
    let hdr_start = line.find("hdr_c0_104=[").expect("hdr_c0_104") + "hdr_c0_104=[".len();
    let hdr_end = line[hdr_start..].find(']').expect("hdr close") + hdr_start;
    let hdr_items: Vec<&str> = line[hdr_start..hdr_end].split(',').collect();
    assert_eq!(hdr_items.len(), 17);
    assert_eq!(hdr_items[0], "0x00000104");
    assert_eq!(hdr_items[10], "0x0000010c");
    assert_eq!(hdr_items[12], "0x0000010c");
    assert_eq!(hdr_items[15], "0x00000005");
    assert_eq!(hdr_items[16], "0xcafebabe");
    // hdr_100_130 contains only 0x100 when code_off == 0x104.
    assert!(line.contains("hdr_100_130=[0xcafebabe] t1_cnt=0 t1_skip=0 t1_sample=[] "));
    assert!(!line.contains("0xbadc0de1") && !line.contains("0xbadc0de2"));

    // ud_sample capped at 20 dwords (4 entries of 20 bytes) even when 25 dwords exist.
    let ud_start = line.find("ud_sample=[").expect("ud_sample") + "ud_sample=[".len();
    let ud_end = line[ud_start..].find(']').expect("ud close") + ud_start;
    let ud_items: Vec<&str> = line[ud_start..ud_end].split(',').collect();
    assert_eq!(ud_items.len(), 20);
    assert_eq!(ud_items[0], "0x00001000");
    assert_eq!(ud_items[19], "0x00001013");

    // ud_sample clamps to user_data_count * 5 dwords (1 entry -> 5 dwords, not 20).
    let mut one_ud_raw = raw.clone();
    one_ud_raw[0xFC..0x100].copy_from_slice(&1u32.to_le_bytes());
    let one_ud_hdr = FssmDiagHeader::from_raw(&one_ud_raw, 7, code_off, code_end);
    let one_ud_line = format_fssm_hdr_diag(
        Some(ShaderStage::Compute),
        "NOBC FSSM stage requires unavailable metadata",
        one_ud_hdr,
        &one_ud_raw,
        None,
    );
    assert_diag_privacy_invariants(&one_ud_line, "[nyxia-d3d12] fssm_hdr_diag ");
    assert!(one_ud_line.contains("rs=none "));
    assert!(
        one_ud_line.ends_with("ud_sample=[0x00001000,0x00001001,0x00001002,0x00001003,0x00001004]")
    );

    // code_off == 0x100 stops hdr_c0_104 at 0xFC (16 dwords), leaves hdr_100_130 empty,
    // and excludes ISA sentinel at 0x100.
    let mut raw_100 = raw.clone();
    raw_100[0x100..0x104].copy_from_slice(&0xDEAD_C0DEu32.to_le_bytes());
    let hdr_100 = FssmDiagHeader::from_raw(&raw_100, 7, 0x100, 0x10C);
    let line_100 = format_fssm_hdr_diag(
        Some(ShaderStage::Compute),
        "NOBC FSSM stage requires unavailable metadata",
        hdr_100,
        &raw_100,
        None,
    );
    assert_diag_privacy_invariants(&line_100, "[nyxia-d3d12] fssm_hdr_diag ");
    let h100_start = line_100.find("hdr_c0_104=[").expect("hdr_c0_104") + "hdr_c0_104=[".len();
    let h100_end = line_100[h100_start..].find(']').expect("hdr close") + h100_start;
    let h100_items: Vec<&str> = line_100[h100_start..h100_end].split(',').collect();
    assert_eq!(h100_items.len(), 16);
    assert!(line_100.contains("hdr_100_130=[] "));
    assert!(!line_100.contains("0xdeadc0de"));

    // code_off < 0xC0 yields empty hdr_c0_104 and empty hdr_100_130.
    let hdr_low = FssmDiagHeader::from_raw(&raw_100, 1, 0xB8, 0xC0);
    let line_low = format_fssm_hdr_diag(
        Some(ShaderStage::Fragment),
        "FSSM code_off + code_size != code_end",
        hdr_low,
        &raw_100,
        None,
    );
    assert_diag_privacy_invariants(&line_low, "[nyxia-d3d12] fssm_hdr_diag ");
    assert!(line_low.contains("hdr_c0_104=[] hdr_100_130=[] t1_cnt=0 t1_skip=0 t1_sample=[] "));

    // Sentinel ud_off (0xDEAD_BEEF) yields empty ud_sample.
    let mut absent_raw = raw.clone();
    absent_raw[0xF0..0xF4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    absent_raw[0xFC..0x100].copy_from_slice(&0u32.to_le_bytes());
    let absent_hdr = FssmDiagHeader::from_raw(&absent_raw, 4, code_off, code_end);
    let absent_line = format_fssm_hdr_diag(
        None,
        "FSSM code_off + code_size != code_end",
        absent_hdr,
        &absent_raw,
        None,
    );
    assert_diag_privacy_invariants(&absent_line, "[nyxia-d3d12] fssm_hdr_diag ");
    assert!(absent_line.contains("stage=unknown "));
    assert!(absent_line.contains("ud_off=0xdeadbeef,ud_cnt=0"));
    assert!(absent_line.ends_with("ud_sample=[]"));

    // user_data_count == 0 yields empty ud_sample even with an in-bounds user_data_off.
    let zero_cnt_hdr = FssmDiagHeader {
        section_count: 4,
        code_off,
        code_end,
        user_data_off: Some(ud_off as u32),
        user_data_count: 0,
    };
    let zero_cnt_line = format_fssm_hdr_diag(
        Some(ShaderStage::Compute),
        "NOBC FSSM stage requires unavailable metadata",
        zero_cnt_hdr,
        &raw,
        None,
    );
    assert_diag_privacy_invariants(&zero_cnt_line, "[nyxia-d3d12] fssm_hdr_diag ");
    assert!(zero_cnt_line.ends_with("ud_sample=[]"));

    // user_data_off pointing into [code_off, code_end) yields empty ud_sample and no ISA bytes.
    let isa_ud_hdr = FssmDiagHeader {
        section_count: 4,
        code_off,
        code_end,
        user_data_off: Some(code_off as u32),
        user_data_count: 2,
    };
    let isa_ud_line = format_fssm_hdr_diag(
        Some(ShaderStage::Compute),
        "FSSM user-data table overlaps ISA section",
        isa_ud_hdr,
        &raw,
        None,
    );
    assert_diag_privacy_invariants(&isa_ud_line, "[nyxia-d3d12] fssm_hdr_diag ");
    assert!(isa_ud_line.ends_with("ud_sample=[]"));
    assert!(!isa_ud_line.contains("0xbadc0de1") && !isa_ud_line.contains("0xbadc0de2"));

    // ud_sample starting just before code_off stops at the ISA boundary without leaking ISA words.
    let pre_isa_ud_hdr = FssmDiagHeader {
        section_count: 4,
        code_off,
        code_end,
        user_data_off: Some(0x100),
        user_data_count: 2,
    };
    let pre_isa_ud_line = format_fssm_hdr_diag(
        Some(ShaderStage::Compute),
        "FSSM user-data table overlaps ISA section",
        pre_isa_ud_hdr,
        &raw,
        None,
    );
    assert_diag_privacy_invariants(&pre_isa_ud_line, "[nyxia-d3d12] fssm_hdr_diag ");
    assert!(pre_isa_ud_line.ends_with("ud_sample=[0xcafebabe]"));
    assert!(!pre_isa_ud_line.contains("0xbadc0de1"));

    // Minimal 0xF0 header stops hdr_c0_104 at 0xEC (12 dwords), emits empty hdr_100_130 /
    // t1_cnt=0 / t1_skip=0 / t1_sample=[], and excludes ISA bytes at 0xF0+.
    let mut min_raw = build_fssm_image(&minimal_ps_isa(), 2);
    min_raw[FSSM_MIN_HEADER_BYTES..FSSM_MIN_HEADER_BYTES + 4]
        .copy_from_slice(&0xDEAD_F00Du32.to_le_bytes());
    let min_hdr = FssmDiagHeader::from_raw(&min_raw, 2, FSSM_MIN_HEADER_BYTES, min_raw.len());
    assert_eq!(min_hdr.user_data_off, None);
    assert_eq!(min_hdr.user_data_count, 0);
    let min_line = format_fssm_hdr_diag(
        Some(ShaderStage::Fragment),
        "FSSM code_off + code_size != code_end",
        min_hdr,
        &min_raw,
        None,
    );
    assert_diag_privacy_invariants(&min_line, "[nyxia-d3d12] fssm_hdr_diag ");
    assert!(min_line.contains("ud_off=none,ud_cnt=0"));
    assert!(min_line.contains("hdr_100_130=[] t1_cnt=0 t1_skip=0 t1_sample=[] ud_sample=[]"));
    let min_start = min_line.find("hdr_c0_104=[").expect("hdr_c0_104") + "hdr_c0_104=[".len();
    let min_end = min_line[min_start..].find(']').expect("hdr close") + min_start;
    let min_items: Vec<&str> = min_line[min_start..min_end].split(',').collect();
    assert_eq!(min_items.len(), 12);
    assert!(!min_line.contains("0xdeadf00d"));
}

#[test]
fn format_fssm_hdr_diag_isa_exclusion_and_table1_boundaries() {
    // 1. code_off == 0xF0, 0x100, 0x110: sentinel ISA words at code_off never leak into
    //    hdr_c0_104 or hdr_100_130.
    for (code_off, expected_c0_len, expected_ext_len, expected_t1_cnt) in [
        (0xF0usize, 12usize, 0usize, 0u32),
        (0x100usize, 16usize, 0usize, 2u32),
        (0x110usize, 17usize, 4usize, 2u32),
    ] {
        let code_size = 8usize;
        let code_end = code_off + code_size;
        let mut raw = vec![0u8; code_end + 40];
        raw[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
        raw[0xC8..0xCC].copy_from_slice(&(code_size as u32).to_le_bytes());
        raw[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
        if code_off >= 0x100 {
            raw[0xF0..0xF4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
            raw[0xF8..0xFC].copy_from_slice(&2u32.to_le_bytes());
            raw[0xFC..0x100].copy_from_slice(&0u32.to_le_bytes());
        }
        // Fill extended header prefix before code_off.
        let mut off = 0x100usize;
        while off + 4 <= code_off {
            raw[off..off + 4].copy_from_slice(&(0x4000 + off as u32).to_le_bytes());
            off += 4;
        }
        // ISA sentinel bytes at code_off..code_end.
        raw[code_off..code_off + 4].copy_from_slice(&0xFACE_B00Cu32.to_le_bytes());
        raw[code_off + 4..code_end].copy_from_slice(&0xFACE_B00Du32.to_le_bytes());
        // Table 1 words immediately after code_end.
        for i in 0..10u32 {
            let pos = code_end + (i as usize) * 4;
            raw[pos..pos + 4].copy_from_slice(&(0x5000 + i).to_le_bytes());
        }

        let hdr = FssmDiagHeader::from_raw(&raw, 6, code_off, code_end);
        let line = format_fssm_hdr_diag(Some(ShaderStage::Vertex), "boundary", hdr, &raw, None);
        assert_diag_privacy_invariants(&line, "[nyxia-d3d12] fssm_hdr_diag ");
        assert!(!line.contains("0xfaceb00c") && !line.contains("0xfaceb00d"));

        let c0_s = line.find("hdr_c0_104=[").unwrap() + "hdr_c0_104=[".len();
        let c0_e = line[c0_s..].find(']').unwrap() + c0_s;
        let c0_items: Vec<&str> = line[c0_s..c0_e].split(',').collect();
        assert_eq!(c0_items.len(), expected_c0_len, "code_off=0x{code_off:x}");

        let e_s = line.find("hdr_100_130=[").unwrap() + "hdr_100_130=[".len();
        let e_e = line[e_s..].find(']').unwrap() + e_s;
        let ext_items: Vec<&str> = if e_s == e_e {
            Vec::new()
        } else {
            line[e_s..e_e].split(',').collect()
        };
        assert_eq!(ext_items.len(), expected_ext_len, "code_off=0x{code_off:x}");
        assert!(
            line.contains(&format!("t1_cnt={expected_t1_cnt} ")),
            "code_off=0x{code_off:x}: {line}"
        );
    }

    // 2. code_off + code_size != code_end suppresses BOTH t1_sample and ud_sample even
    //    when code_end < raw.len() and valid-looking bytes sit after code_end.
    let code_off = 0x130usize;
    let code_size = 0x08usize;
    let code_end = 0x140usize; // Mismatch: 0x130 + 0x08 != 0x140
    let ud_off = code_end + 20;
    let mut mismatch_raw = vec![0u8; ud_off + 20];
    mismatch_raw[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
    mismatch_raw[0xC8..0xCC].copy_from_slice(&(code_size as u32).to_le_bytes());
    mismatch_raw[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
    mismatch_raw[0xF0..0xF4].copy_from_slice(&(ud_off as u32).to_le_bytes());
    mismatch_raw[0xF8..0xFC].copy_from_slice(&1u32.to_le_bytes());
    mismatch_raw[0xFC..0x100].copy_from_slice(&1u32.to_le_bytes());
    for i in 0..12u32 {
        let pos = 0x100 + (i as usize) * 4;
        mismatch_raw[pos..pos + 4].copy_from_slice(&(0x6000 + i).to_le_bytes());
    }
    for pos in (code_off..mismatch_raw.len()).step_by(4) {
        mismatch_raw[pos..pos + 4].copy_from_slice(&0xDEAD_C0DEu32.to_le_bytes());
    }
    let mismatch_hdr = FssmDiagHeader::from_raw(&mismatch_raw, 8, code_off, code_end);
    let mismatch_line = format_fssm_hdr_diag(
        Some(ShaderStage::Compute),
        "FSSM code_off + code_size != code_end",
        mismatch_hdr,
        &mismatch_raw,
        None,
    );
    assert_diag_privacy_invariants(&mismatch_line, "[nyxia-d3d12] fssm_hdr_diag ");
    assert!(mismatch_line.contains("t1_cnt=1 t1_skip=0 t1_sample=[] ud_sample=[]"));
    assert!(!mismatch_line.contains("0xdeadc0de"));

    let mismatch_sgpr = format_fssm_sgpr_diag(
        ShaderStage::Compute,
        "uncovered_sgpr",
        &[0],
        &std::collections::BTreeSet::new(),
        &[],
        None,
        &[],
        mismatch_hdr,
        &mismatch_raw,
        None,
    );
    assert_diag_privacy_invariants(&mismatch_sgpr, "[nyxia-d3d12] fssm_sgpr_diag ");
    assert!(mismatch_sgpr.ends_with("t1_cnt=1 t1_skip=0 t1_sample=[] ud_sample=[]"));
    assert!(!mismatch_sgpr.contains("0xdeadc0de"));

    // 3. t1_cnt == 0 yields empty t1_sample even when bytes follow code_end.
    let mut zero_t1_raw = mismatch_raw.clone();
    let valid_end = code_off + code_size;
    zero_t1_raw[0xE8..0xEC].copy_from_slice(&(valid_end as u32).to_le_bytes());
    zero_t1_raw[0xF8..0xFC].copy_from_slice(&0u32.to_le_bytes());
    let zero_t1_hdr = FssmDiagHeader::from_raw(&zero_t1_raw, 8, code_off, valid_end);
    let zero_t1_line = format_fssm_hdr_diag(
        Some(ShaderStage::Compute),
        "zero_t1",
        zero_t1_hdr,
        &zero_t1_raw,
        None,
    );
    assert_diag_privacy_invariants(&zero_t1_line, "[nyxia-d3d12] fssm_hdr_diag ");
    assert!(zero_t1_line.contains("t1_cnt=0 t1_skip=0 t1_sample=[] "));

    // 4. t1_sample clamps by ud_off (e.g. only 2 dwords between code_end and ud_off even when
    //    t1_cnt declares 2 entries) and handles huge t1_cnt without overflow.
    let mut cap_t1_raw = vec![0u8; 0x160];
    let cap_end = 0x138usize;
    let cap_ud_off = 0x140usize;
    cap_t1_raw[0xC0..0xC4].copy_from_slice(&(0x130u32).to_le_bytes());
    cap_t1_raw[0xC8..0xCC].copy_from_slice(&(0x008u32).to_le_bytes());
    cap_t1_raw[0xE8..0xEC].copy_from_slice(&(cap_end as u32).to_le_bytes());
    cap_t1_raw[0xF0..0xF4].copy_from_slice(&(cap_ud_off as u32).to_le_bytes());
    cap_t1_raw[0xF8..0xFC].copy_from_slice(&u32::MAX.to_le_bytes());
    cap_t1_raw[0xFC..0x100].copy_from_slice(&1u32.to_le_bytes());
    cap_t1_raw[cap_end..cap_end + 4].copy_from_slice(&0x7001u32.to_le_bytes());
    cap_t1_raw[cap_end + 4..cap_end + 8].copy_from_slice(&0x7002u32.to_le_bytes());
    cap_t1_raw[cap_ud_off..cap_ud_off + 4].copy_from_slice(&0x8001u32.to_le_bytes());
    let cap_t1_hdr = FssmDiagHeader::from_raw(&cap_t1_raw, 8, 0x130, cap_end);
    let cap_t1_line = format_fssm_hdr_diag(
        Some(ShaderStage::Compute),
        "t1_cap",
        cap_t1_hdr,
        &cap_t1_raw,
        None,
    );
    assert_diag_privacy_invariants(&cap_t1_line, "[nyxia-d3d12] fssm_hdr_diag ");
    assert!(cap_t1_line.contains(
        "t1_cnt=4294967295 t1_skip=0 t1_sample=[0x00007001,0x00007002] ud_sample=[0x00008001"
    ));
}

const FSSM_DIAG_CHILD_ENV: &str = "NYXIA_FSSM_DIAG_CHILD";

fn run_fssm_diag_child(test_name: &str, trace_env: Option<&str>) -> String {
    let exe = std::env::current_exe().expect("current test executable");
    let mut cmd = Command::new(exe);
    cmd.args(["--exact", test_name, "--nocapture", "--test-threads=1"])
        .env(FSSM_DIAG_CHILD_ENV, "1");
    match trace_env {
        Some(val) => {
            cmd.env("NYXIA_TRACE_D3D12", val);
        }
        None => {
            cmd.env_remove("NYXIA_TRACE_D3D12");
        }
    }
    let out = cmd.output().expect("spawn child test");
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "child {test_name} failed:\nstdout:\n{}\nstderr:\n{stderr}",
        String::from_utf8_lossy(&out.stdout),
    );
    stderr
}

fn trigger_fssm_diags_inner() {
    let ps_isg = build_sig1_chunk(&[("TEXCOORD", 0, 0, 3, 0, 0xF)]);
    let ps_osg = build_sig1_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);

    // 1. Trigger uncovered_sgpr twice (identical) and verify dedup.
    let ud_cover_s2 = [FssmUserDataEntry {
        param_index: 0,
        dword_count: 2,
        root_dword_offset: 0,
        sgpr_start: 2,
        flags: 0,
    }];
    let sgpr_rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 4,
        }],
        static_samplers: Vec::new(),
    };
    let uncovered_isa = [sop2(0, 4, 0, 1), vop1(1, 0, 4), S_ENDPGM];
    let uncovered_fssm =
        build_fssm_image_with_user_data(&uncovered_isa, 3, None, None, &ud_cover_s2);
    let uncovered_dxil = wrap_fssm_in_nobc_dxil(0, &uncovered_fssm);
    let uncovered_dxbc = build_dxbc_container(&[
        (b"ISG1", &ps_isg),
        (b"OSG1", &ps_osg),
        (b"DXIL", &uncovered_dxil),
    ]);
    let uncovered_container = parse_dxbc_container(&uncovered_dxbc).unwrap();
    for _ in 0..2 {
        assert!(
            compile_nobc_fssm_to_spirv(
                &uncovered_container,
                &uncovered_dxil,
                ShaderStage::Fragment,
                Some(&sgpr_rs),
            )
            .is_err()
        );
    }

    // 2. Trigger >64 distinct uncovered SGPR patterns to verify cap enforcement.
    for s in 0..(MAX_FSSM_SGPR_DIAG_LINES + 6) {
        let sgpr = (s % 60) as u32;
        let sec = 10 + s;
        let mut isa = vec![sop2(0, 80, sgpr, sgpr + 1), vop1(1, 0, 80), S_ENDPGM];
        if s >= 60 {
            // Distinct covered SGPR entry so key differs even when sgpr index wraps.
            let extra_ud = [FssmUserDataEntry {
                param_index: 0,
                dword_count: 1,
                root_dword_offset: 0,
                sgpr_start: 70 + (s - 60),
                flags: 0,
            }];
            let fssm = build_fssm_image_with_user_data(&isa, sec, None, None, &extra_ud);
            let dxil = wrap_fssm_in_nobc_dxil(0, &fssm);
            let dxbc = build_dxbc_container(&[(b"DXIL", &dxil)]);
            let c = parse_dxbc_container(&dxbc).unwrap();
            let _ = compile_nobc_fssm_to_spirv(&c, &dxil, ShaderStage::Fragment, Some(&sgpr_rs));
        } else {
            isa.push(S_CODE_END);
            let fssm = build_fssm_image_with_user_data(&isa, sec, None, None, &ud_cover_s2);
            let dxil = wrap_fssm_in_nobc_dxil(0, &fssm);
            let dxbc = build_dxbc_container(&[(b"DXIL", &dxil)]);
            let c = parse_dxbc_container(&dxbc).unwrap();
            let _ = compile_nobc_fssm_to_spirv(&c, &dxil, ShaderStage::Fragment, Some(&sgpr_rs));
        }
    }

    // 3. Trigger >48 distinct header failures (compute stage + parse_fssm_user_data error).
    let cs_fssm = build_fssm_image_with_user_data(&[S_ENDPGM], 4, None, None, &[]);
    let cs_dxil = wrap_fssm_in_nobc_dxil(5, &cs_fssm);
    let cs_dxbc = build_dxbc_container(&[(b"DXIL", &cs_dxil)]);
    let cs_container = parse_dxbc_container(&cs_dxbc).unwrap();
    for _ in 0..2 {
        assert!(
            compile_nobc_fssm_to_spirv(
                &cs_container,
                &cs_dxil,
                ShaderStage::Compute,
                Some(&sgpr_rs)
            )
            .is_err()
        );
    }
    for i in 0..(MAX_FSSM_HDR_DIAG_LINES + 5) {
        let bad_fssm =
            build_fssm_image_with_user_data(&[S_ENDPGM], 100 + i, Some(0xDEAD_BEEF), Some(1), &[]);
        let bad_dxil = wrap_fssm_in_nobc_dxil(5, &bad_fssm);
        if i == 0 {
            let bad_dxbc = build_dxbc_container(&[(b"DXIL", &bad_dxil)]);
            let bad_c = parse_dxbc_container(&bad_dxbc).unwrap();
            assert!(
                compile_nobc_fssm_to_spirv(&bad_c, &bad_dxil, ShaderStage::Compute, Some(&sgpr_rs))
                    .is_err()
            );
        } else {
            assert!(unpack_nobc_fssm(&bad_dxil).is_err());
        }
    }
}

#[test]
fn fssm_diag_child_runner() {
    if std::env::var_os(FSSM_DIAG_CHILD_ENV).is_some() {
        trigger_fssm_diags_inner();
    }
}

#[test]
fn fssm_diag_trace_enabled_dedups_and_caps_and_disabled_emits_nothing() {
    let disabled_stderr = run_fssm_diag_child("fssm_diag_child_runner", None);
    assert!(
        !disabled_stderr.contains("[nyxia-d3d12] fssm_sgpr_diag"),
        "disabled path emitted sgpr diag:\n{disabled_stderr}"
    );
    assert!(
        !disabled_stderr.contains("[nyxia-d3d12] fssm_hdr_diag"),
        "disabled path emitted hdr diag:\n{disabled_stderr}"
    );

    let enabled_stderr = run_fssm_diag_child("fssm_diag_child_runner", Some("1"));
    let sgpr_lines: Vec<&str> = enabled_stderr
        .lines()
        .filter(|l| l.starts_with("[nyxia-d3d12] fssm_sgpr_diag "))
        .collect();
    let hdr_lines: Vec<&str> = enabled_stderr
        .lines()
        .filter(|l| l.starts_with("[nyxia-d3d12] fssm_hdr_diag "))
        .collect();

    assert_eq!(
        sgpr_lines.len(),
        MAX_FSSM_SGPR_DIAG_LINES as usize,
        "expected exactly {MAX_FSSM_SGPR_DIAG_LINES} unique sgpr diag lines, got {}",
        sgpr_lines.len()
    );
    assert_eq!(
        hdr_lines.len(),
        MAX_FSSM_HDR_DIAG_LINES as usize,
        "expected exactly {MAX_FSSM_HDR_DIAG_LINES} unique hdr diag lines, got {}",
        hdr_lines.len()
    );
    for line in &sgpr_lines {
        assert_diag_privacy_invariants(line, "[nyxia-d3d12] fssm_sgpr_diag ");
    }
    for line in &hdr_lines {
        assert_diag_privacy_invariants(line, "[nyxia-d3d12] fssm_hdr_diag ");
    }
    // First SGPR line must show our repeated uncovered_sgpr pattern exactly once.
    let first_sgpr = sgpr_lines[0];
    assert!(first_sgpr.contains("stage=fragment reason=uncovered_sgpr uncovered=[s0,s1] "));
    assert!(first_sgpr.contains("rs=[Const(4)]+ss=0 "));
    assert!(first_sgpr.contains("hdr={sec=3,code_off=0x100,"));
    assert!(first_sgpr.contains("hdr_100_130=[] t1_cnt=0 t1_skip=0 t1_sample=[] ud_sample=["));
    assert_eq!(
        sgpr_lines
            .iter()
            .filter(|l| l.contains("hdr={sec=3,code_off=0x100,"))
            .count(),
        1,
        "duplicate sgpr pattern should emit once"
    );
    // Compute header diag must label stage=compute and show rs, hdr_c0_104, and new fields.
    assert!(
        hdr_lines.iter().any(|l| l.contains(
            "stage=compute reason=NOBC FSSM stage requires unavailable metadata rs=[Const(4)]+ss=0 "
        ) && l
            .contains("hdr_100_130=[] t1_cnt=0 t1_skip=0 t1_sample=[] ud_sample=[]")),
        "missing compute hdr diag:\n{}",
        hdr_lines.join("\n")
    );
    assert!(
        hdr_lines.iter().any(|l| l.contains(
            "stage=compute reason=FSSM user-data table count non-zero with absent offset sentinel rs=[Const(4)]+ss=0 "
        )),
        "missing threaded root_sig on user-data parse hdr diag:\n{}",
        hdr_lines.join("\n")
    );
    assert!(
        hdr_lines.iter().any(|l| l.contains(
            "stage=compute reason=FSSM user-data table count non-zero with absent offset sentinel rs=none "
        )),
        "missing rs=none user-data parse hdr diag:\n{}",
        hdr_lines.join("\n")
    );
}

const fn s_swappc_b64(sdst: u32, ssrc: u32) -> u32 {
    0xBE80_2100 | (sdst << 16) | ssrc
}

const fn s_cbranch_scc1(simm16: i16) -> u32 {
    0xBF85_0000 | (simm16 as u16 as u32)
}

const fn s_nop(imm: u16) -> u32 {
    0xBF80_0000 | (imm as u32)
}

fn compile_vs_words(
    isa_words: &[u32],
    user_data: &[FssmUserDataEntry],
) -> Result<Vec<u32>, ShaderBridgeError> {
    let vs_isg = build_sig1_chunk(&[("SV_VertexID", 0, 6, 1, 0, 0x1)]);
    let vs_osg = build_sig1_chunk(&[("SV_Position", 0, 1, 3, 0, 0xF)]);
    let fssm = if user_data.is_empty() {
        build_fssm_image(isa_words, 3)
    } else {
        build_fssm_image_with_user_data(isa_words, 3, None, None, user_data)
    };
    let dxil = wrap_fssm_in_nobc_dxil(1, &fssm);
    let dxbc = build_dxbc_container(&[(b"ISG1", &vs_isg), (b"OSG1", &vs_osg), (b"DXIL", &dxil)]);
    let container = parse_dxbc_container(&dxbc).expect("parse VS DXBC");
    compile_nobc_fssm_to_spirv(&container, &dxil, ShaderStage::Vertex, None)
}

fn vs_pos_tail(extra_prefix: &[u32]) -> Vec<u32> {
    let mut words = extra_prefix.to_vec();
    words.push(vop1(1, 1, 0x80)); // v_mov_b32 v1, 0.0
    words.push(vop1(1, 2, 0xF0)); // v_mov_b32 v2, 0.5
    words.push(vop1(1, 3, 0xF2)); // v_mov_b32 v3, 1.0
    words.extend_from_slice(&exp_inst(12, 0xF, 1, 2, 1, 3, false, true, false));
    words.push(S_ENDPGM);
    words
}

#[test]
fn vs_prolog_swappc_dead_pair_compiles_and_validates() {
    for (dst, src) in [(30u32, 4u32), (28u32, 6u32)] {
        let isa = vs_pos_tail(&[s_swappc_b64(dst, src)]);
        let spv = compile_vs_words(&isa, &[]).unwrap_or_else(|e| {
            panic!(
                "s_swappc_b64 s[{dst}:{}], s[{src}:{}] failed: {e:?}",
                dst + 1,
                src + 1
            )
        });
        assert_eq!(spv[0], SPIRV_MAGIC);
        assert_eq!(
            validate_with_spirv_val(&spv),
            None,
            "spirv-val failed for s_swappc_b64 s[{dst}:{}], s[{src}:{}]",
            dst + 1,
            src + 1
        );
    }

    // Dead prolog s_swappc_b64 preceded by s_nop and followed by overwriting dst
    // (without reading dst) still satisfies zero-use invariant.
    let isa = vs_pos_tail(&[
        s_nop(0),
        s_swappc_b64(30, 4),
        s_mov_b32(30, 0x80),
        s_mov_b32(31, 0x80),
    ]);
    let spv = compile_vs_words(&isa, &[]).expect("dead swappc with overwrite compiles");
    assert_eq!(spv[0], SPIRV_MAGIC);
    assert_eq!(validate_with_spirv_val(&spv), None, "overwrite spirv-val");
}

#[test]
fn vs_prolog_swappc_fails_closed_when_dst_read() {
    for dst_read in [30u32, 31u32] {
        let isa = vs_pos_tail(&[
            s_swappc_b64(30, 4),
            vop1(1, 1, dst_read), // reads return-PC sgpr
        ]);
        assert!(
            compile_vs_words(&isa, &[]).is_err(),
            "expected failure when s{dst_read} is read"
        );
    }

    // Even when user_data covers s[4:5], reading s30 must stop elision so the
    // emitter rejects `s_swappc_b64` rather than silently dropping a live return PC.
    let ud_cover_s4_s5 = [FssmUserDataEntry {
        param_index: 0,
        dword_count: 2,
        root_dword_offset: 0,
        sgpr_start: 4,
        flags: 0,
    }];
    let isa = vs_pos_tail(&[s_swappc_b64(30, 4), vop1(1, 1, 30)]);
    let err = compile_vs_words(&isa, &ud_cover_s4_s5)
        .expect_err("live dst with covered src must fail closed");
    assert!(
        format!("{err:?}").contains("s_swappc_b64"),
        "expected gfx10-spv rejection of s_swappc_b64, got {err:?}"
    );
}

#[test]
fn vs_prolog_swappc_fails_closed_when_src_read_elsewhere() {
    for src_read in [4u32, 5u32] {
        let isa = vs_pos_tail(&[
            s_swappc_b64(30, 4),
            vop1(1, 1, src_read), // reads source sgpr elsewhere
        ]);
        assert!(
            compile_vs_words(&isa, &[]).is_err(),
            "expected failure when s{src_read} is read elsewhere"
        );
    }

    // Two s_swappc_b64 instructions sharing the same entry source pair s[4:5].
    let dup_src = vs_pos_tail(&[s_swappc_b64(30, 4), s_swappc_b64(28, 4)]);
    assert!(
        compile_vs_words(&dup_src, &[]).is_err(),
        "expected failure when two s_swappc_b64 share s[4:5]"
    );

    // Entry source s4 referenced via a phi merge after a branch.
    let phi_src = [
        s_swappc_b64(30, 4),
        s_cbranch_scc1(2), // skip overwrite
        s_mov_b32(4, 0x81),
        s_nop(0),
        vop1(1, 1, 4), // reads phi(1, entry s4)
        vop1(1, 2, 0xF0),
        vop1(1, 3, 0xF2),
        exp_inst(12, 0xF, 1, 2, 1, 3, false, true, false)[0],
        exp_inst(12, 0xF, 1, 2, 1, 3, false, true, false)[1],
        S_ENDPGM,
    ];
    assert!(
        compile_vs_words(&phi_src, &[]).is_err(),
        "expected failure when entry s4 flows into phi read"
    );
}

#[test]
fn fragment_prolog_swappc_fails_closed() {
    let mut isa = vec![s_swappc_b64(30, 4)];
    isa.extend_from_slice(&minimal_ps_isa());
    let ps_dxil = build_dxil_with_fssm(0, &isa, &[]);
    let ps_dxbc = build_dxbc_container(&[(b"DXIL", &ps_dxil)]);
    let ps_container = parse_dxbc_container(&ps_dxbc).expect("parse PS DXBC");
    assert!(
        compile_nobc_fssm_to_spirv(&ps_container, &ps_dxil, ShaderStage::Fragment, None).is_err(),
        "fragment s_swappc_b64 must fail closed"
    );
}

#[test]
fn vs_swappc_fails_closed_in_non_entry_or_looped_block() {
    // Non-entry block after conditional branch.
    let mut non_entry = vec![s_cbranch_scc1(1), s_nop(0), s_swappc_b64(30, 4)];
    non_entry.extend_from_slice(&vs_pos_tail(&[]));
    assert!(
        compile_vs_words(&non_entry, &[]).is_err(),
        "s_swappc_b64 in non-entry block must fail closed"
    );

    // Looped entry block (back-edge jumping to offset 0).
    let mut looped = vec![
        s_swappc_b64(30, 4),
        s_cbranch_scc1(-2), // target offset 0
    ];
    looped.extend_from_slice(&vs_pos_tail(&[]));
    assert!(
        compile_vs_words(&looped, &[]).is_err(),
        "s_swappc_b64 in looped entry block must fail closed"
    );

    // Both entry block 0 and non-entry block 1 contain s_swappc_b64.
    let mut both = vec![
        s_swappc_b64(30, 4),
        s_cbranch_scc1(1),
        s_nop(0),
        s_swappc_b64(28, 6),
    ];
    both.extend_from_slice(&vs_pos_tail(&[]));
    assert!(
        compile_vs_words(&both, &[]).is_err(),
        "entry s_swappc_b64 must not be elided when another appears in block 1"
    );
}

#[test]
fn vs_prolog_swappc_fails_closed_on_literal_odd_or_non_entry_src() {
    // Non-4-byte encoding with 32-bit literal operand (src0 = 255).
    assert!(
        compile_vs_words(&vs_pos_tail(&[s_swappc_b64(30, 255), 0x1234_5678]), &[]).is_err(),
        "8-byte literal s_swappc_b64 must fail closed"
    );

    // Odd-aligned source SGPR pair.
    assert!(
        compile_vs_words(&vs_pos_tail(&[s_swappc_b64(30, 5)]), &[]).is_err(),
        "odd-aligned src s_swappc_b64 must fail closed"
    );

    // Source SGPRs overwritten before s_swappc_b64 (not entry-level values).
    let non_entry_src = vs_pos_tail(&[s_mov_b32(4, 0x80), s_mov_b32(5, 0x80), s_swappc_b64(30, 4)]);
    assert!(
        compile_vs_words(&non_entry_src, &[]).is_err(),
        "non-entry src s_swappc_b64 must fail closed"
    );
}

#[test]
fn vs_prolog_swappc_inplace_compiles_and_validates() {
    // Canonical in-place `s_swappc_b64 s[N:N+1], s[N:N+1]` with constant tail.
    for pair in [4u32, 6u32] {
        let isa = vs_pos_tail(&[s_swappc_b64(pair, pair)]);
        let spv = compile_vs_words(&isa, &[]).unwrap_or_else(|e| {
            panic!(
                "in-place s_swappc_b64 s[{pair}:{}], s[{pair}:{}] failed: {e:?}",
                pair + 1,
                pair + 1
            )
        });
        assert_eq!(spv[0], SPIRV_MAGIC);
        assert_eq!(
            validate_with_spirv_val(&spv),
            None,
            "spirv-val failed for in-place s_swappc_b64 s[{pair}:{}], s[{pair}:{}]",
            pair + 1,
            pair + 1
        );
    }

    // In-place `s_swappc_b64 s[4:5], s[4:5]` with overwrite of s[4:5] afterwards
    // (zero uses of return-PC SSA values).
    let overwrite_isa = vs_pos_tail(&[
        s_nop(0),
        s_swappc_b64(4, 4),
        s_mov_b32(4, 0x80),
        s_mov_b32(5, 0x80),
    ]);
    let spv = compile_vs_words(&overwrite_isa, &[]).expect("in-place swappc with overwrite");
    assert_eq!(spv[0], SPIRV_MAGIC);
    assert_eq!(validate_with_spirv_val(&spv), None, "overwrite spirv-val");

    // In-place `s_swappc_b64 s[4:5], s[4:5]` with SV_VertexID (v0) read.
    let vs_isg = build_sig1_chunk(&[("SV_VertexID", 0, 6, 1, 0, 0x1)]);
    let vs_osg = build_sig1_chunk(&[
        ("SV_Position", 0, 1, 3, 0, 0xF),
        ("TEXCOORD", 0, 0, 3, 1, 0x1),
    ]);
    let mut vid_isa = vec![s_swappc_b64(4, 4)];
    vid_isa.extend_from_slice(&minimal_vs_isa());
    let dxil = wrap_fssm_in_nobc_dxil(1, &build_fssm_image(&vid_isa, 3));
    let dxbc = build_dxbc_container(&[(b"ISG1", &vs_isg), (b"OSG1", &vs_osg), (b"DXIL", &dxil)]);
    let container = parse_dxbc_container(&dxbc).expect("parse VS DXBC");
    let vid_spv = compile_nobc_fssm_to_spirv(&container, &dxil, ShaderStage::Vertex, None)
        .expect("in-place swappc VS reading SV_VertexID v0 must compile");
    assert_eq!(vid_spv[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&vid_spv),
        None,
        "spirv-val failed for in-place swappc VS reading v0"
    );
}

#[test]
fn vs_prolog_swappc_inplace_fails_closed_when_dst_read() {
    for dst_read in [4u32, 5u32] {
        let isa = vs_pos_tail(&[
            s_swappc_b64(4, 4),
            vop1(1, 1, dst_read), // reads post-call return-PC sgpr
        ]);
        assert!(
            compile_vs_words(&isa, &[]).is_err(),
            "expected failure when post-call s{dst_read} is read"
        );
    }

    // Even when user_data covers s[4:5], reading post-call s4 must stop elision
    // so gfx10-spv rejects `s_swappc_b64` rather than silently dropping a live return PC.
    let ud_cover_s4_s5 = [FssmUserDataEntry {
        param_index: 0,
        dword_count: 2,
        root_dword_offset: 0,
        sgpr_start: 4,
        flags: 0,
    }];
    let isa = vs_pos_tail(&[s_swappc_b64(4, 4), vop1(1, 1, 4)]);
    let err = compile_vs_words(&isa, &ud_cover_s4_s5)
        .expect_err("live in-place dst with covered src must fail closed");
    assert!(
        format!("{err:?}").contains("s_swappc_b64"),
        "expected gfx10-spv rejection of s_swappc_b64, got {err:?}"
    );
}

#[test]
fn vs_prolog_swappc_skip_diag_child_runner() {
    if std::env::var_os(FSSM_DIAG_CHILD_ENV).is_some() {
        // Case 1: in-place `s_swappc_b64 s[4:5], s[4:5]` with live post-call read of s4.
        let isa_live = vs_pos_tail(&[s_swappc_b64(4, 4), vop1(1, 1, 4)]);
        assert!(compile_vs_words(&isa_live, &[]).is_err());

        // Case 2: disjoint `s_swappc_b64 s[30:31], s[4:5]` with reused entry s4.
        let isa_reused = vs_pos_tail(&[s_swappc_b64(30, 4), vop1(1, 1, 4)]);
        let ud_cover_s0 = [FssmUserDataEntry {
            param_index: 0,
            dword_count: 1,
            root_dword_offset: 0,
            sgpr_start: 0,
            flags: 0,
        }];
        assert!(compile_vs_words(&isa_reused, &ud_cover_s0).is_err());
    }
}

#[test]
fn vs_prolog_swappc_skip_diag_reports_reason_when_rejected() {
    let stderr = run_fssm_diag_child("vs_prolog_swappc_skip_diag_child_runner", Some("1"));
    let sgpr_lines: Vec<&str> = stderr
        .lines()
        .filter(|l| l.starts_with("[nyxia-d3d12] fssm_sgpr_diag "))
        .collect();
    assert_eq!(sgpr_lines.len(), 2, "expected 2 diag lines, got:\n{stderr}");
    for line in &sgpr_lines {
        assert_diag_privacy_invariants(line, "[nyxia-d3d12] fssm_sgpr_diag ");
    }
    assert!(
        sgpr_lines
            .iter()
            .any(|l| l.contains("stage=vertex ") && l.ends_with(" swappc_skip=live_dst")),
        "missing swappc_skip=live_dst:\n{}",
        sgpr_lines.join("\n")
    );
    assert!(
        sgpr_lines
            .iter()
            .any(|l| l.contains("stage=vertex ") && l.ends_with(" swappc_skip=reused_src")),
        "missing swappc_skip=reused_src:\n{}",
        sgpr_lines.join("\n")
    );
}

#[test]
fn vs_prolog_swappc_elided_diag_child_runner() {
    if std::env::var_os(FSSM_DIAG_CHILD_ENV).is_some() {
        let ud_cover_s0 = [FssmUserDataEntry {
            param_index: 0,
            dword_count: 1,
            root_dword_offset: 0,
            sgpr_start: 0,
            flags: 0,
        }];
        // s_load_dwordx4 s[12:15], s[8:9], 0x0 (SMEM op 0x02, sdata=12, sbase=8, soffset=NULL/125)
        let isa = vs_pos_tail(&[
            s_swappc_b64(30, 4),
            0xF400_0000u32 | (0x02 << 18) | (12 << 6) | (8 >> 1),
            125u32 << 25,
        ]);
        assert!(compile_vs_words(&isa, &ud_cover_s0).is_err());
    }
}

#[test]
fn vs_prolog_swappc_elided_diag_reports_only_remaining_uncovered_sgpr() {
    let stderr = run_fssm_diag_child("vs_prolog_swappc_elided_diag_child_runner", Some("1"));
    let sgpr_lines: Vec<&str> = stderr
        .lines()
        .filter(|l| l.starts_with("[nyxia-d3d12] fssm_sgpr_diag "))
        .collect();
    assert_eq!(sgpr_lines.len(), 1, "expected 1 diag line, got:\n{stderr}");
    let line = sgpr_lines[0];
    assert_diag_privacy_invariants(line, "[nyxia-d3d12] fssm_sgpr_diag ");
    assert!(
        line.contains("stage=vertex reason=uncovered_sgpr uncovered=[s8,s9] read=[s8,s9] "),
        "unexpected diag line (expected s4,s5 elided):\n{line}"
    );
    assert!(
        line.contains("insts=[s_load_dwordx4(s[8:9])] "),
        "unexpected insts in diag line:\n{line}"
    );
    assert!(
        !line.contains("swappc_skip="),
        "elided swappc must not emit swappc_skip:\n{line}"
    );
}

#[test]
fn vs_prolog_swappc_elided_with_sv_vertex_id_compiles_and_validates() {
    let vs_isg = build_sig1_chunk(&[("SV_VertexID", 0, 6, 1, 0, 0x1)]);
    let vs_osg = build_sig1_chunk(&[
        ("SV_Position", 0, 1, 3, 0, 0xF),
        ("TEXCOORD", 0, 0, 3, 1, 0x1),
    ]);
    let mut isa = vec![s_swappc_b64(30, 4)];
    isa.extend_from_slice(&minimal_vs_isa()); // reads entry v0 (SV_VertexID) via exp param0
    let dxil = wrap_fssm_in_nobc_dxil(1, &build_fssm_image(&isa, 3));
    let dxbc = build_dxbc_container(&[(b"ISG1", &vs_isg), (b"OSG1", &vs_osg), (b"DXIL", &dxil)]);
    let container = parse_dxbc_container(&dxbc).expect("parse VS DXBC");
    let spv = compile_nobc_fssm_to_spirv(&container, &dxil, ShaderStage::Vertex, None)
        .expect("elided swappc VS reading SV_VertexID v0 must compile");
    assert_eq!(spv[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&spv),
        None,
        "spirv-val failed for elided swappc VS reading v0"
    );
}

#[test]
fn vs_prolog_swappc_elided_still_fails_closed_on_callee_vgpr_read() {
    // Even after eliding dead s_swappc_b64, reading entry v1 (a callee-loaded
    // attribute VGPR) must still fail closed in derive_stage_inputs.
    let mut isa = vec![
        s_swappc_b64(30, 4),
        vop1(1, 2, 0x100 + 1), // v_mov_b32 v2, v1 (reads entry v1)
        vop1(1, 3, 0xF2),
    ];
    isa.extend_from_slice(&exp_inst(12, 0xF, 2, 2, 2, 3, false, true, false));
    isa.push(S_ENDPGM);
    let err = compile_vs_words(&isa, &[]).expect_err("entry v1 read must fail closed");
    assert!(
        matches!(
            err,
            ShaderBridgeError::Unsupported("NOBC FSSM vertex VGPR input mapping unavailable")
        ),
        "unexpected error for entry v1 read: {err:?}"
    );
}

#[test]
fn vs_prolog_swappc_fails_closed_on_duplicate_dst_pair() {
    // Two s_swappc_b64 candidates with distinct sources (s[4:5], s[6:7]) sharing
    // the same destination return-PC pair s[30:31] must fail closed.
    let dup_dst = vs_pos_tail(&[s_swappc_b64(30, 4), s_swappc_b64(30, 6)]);
    assert!(
        compile_vs_words(&dup_dst, &[]).is_err(),
        "expected failure when two s_swappc_b64 share dst s[30:31]"
    );
}

#[test]
fn format_fssm_vgpr_diag_sanitizes_isg_and_formats_t1_skip_and_sample() {
    let read_vgprs: std::collections::BTreeSet<u8> = [0, 2, 5].into_iter().collect();
    let long_name = "ABCDEFGHIJKLMNOPQRSTUVWXYZ_0123456789_EXTRA";
    let inputs = vec![
        DxbcSignatureElement {
            semantic_name: "POSITION".to_string(),
            semantic_index: 0,
            system_value_type: 0,
            component_type: 3,
            register: 0,
            mask: 0xF,
            read_write_mask: 0xF,
        },
        DxbcSignatureElement {
            semantic_name: "TEX/COORD-bad\\name!".to_string(),
            semantic_index: 2,
            system_value_type: 0,
            component_type: 3,
            register: 1,
            mask: 0x3,
            read_write_mask: 0x1,
        },
        DxbcSignatureElement {
            semantic_name: "///---".to_string(),
            semantic_index: 0,
            system_value_type: 6,
            component_type: 1,
            register: 2,
            mask: 0x1,
            read_write_mask: 0x1,
        },
        DxbcSignatureElement {
            semantic_name: long_name.to_string(),
            semantic_index: 1,
            system_value_type: 0,
            component_type: 3,
            register: 3,
            mask: 0x7,
            read_write_mask: 0x3,
        },
    ];

    let code_off = 0x110usize;
    let code_size = 8usize;
    let code_end = code_off + code_size;
    let pad_dwords = 3usize;
    let t1_dwords = 5usize;
    let ud_off = code_end + (pad_dwords + t1_dwords) * 4;
    let mut raw = vec![0u8; ud_off + 20];
    raw[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
    raw[0xC8..0xCC].copy_from_slice(&(code_size as u32).to_le_bytes());
    raw[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
    raw[0xF0..0xF4].copy_from_slice(&(ud_off as u32).to_le_bytes());
    raw[0xF8..0xFC].copy_from_slice(&1u32.to_le_bytes());
    raw[0xFC..0x100].copy_from_slice(&1u32.to_le_bytes());
    raw[code_off..code_off + 4].copy_from_slice(&0xDEAD_C0DEu32.to_le_bytes());
    for i in 0..pad_dwords {
        let off = code_end + i * 4;
        raw[off..off + 4].copy_from_slice(&S_CODE_END.to_le_bytes());
    }
    for i in 0..t1_dwords {
        let off = code_end + (pad_dwords + i) * 4;
        raw[off..off + 4].copy_from_slice(&(0x6100 + i as u32).to_le_bytes());
    }
    let hdr = FssmDiagHeader::from_raw(&raw, 4, code_off, code_end);
    let line = format_fssm_vgpr_diag(
        ShaderStage::Vertex,
        "vertex_vgpr_unmapped",
        &read_vgprs,
        &inputs,
        hdr,
        &raw,
    );
    assert_diag_privacy_invariants(&line, "[nyxia-d3d12] fssm_vgpr_diag ");
    assert!(!line.contains("0xdeadc0de"));
    assert_eq!(
        line,
        format!(
            "[nyxia-d3d12] fssm_vgpr_diag stage=vertex reason=vertex_vgpr_unmapped read_vgprs=[v0,v2,v5] isg=[POSITION0:sv=0:r0:m0xf:rw0xf,TEXCOORDbadname2:sv=0:r1:m0x3:rw0x1,?0:sv=6:r2:m0x1:rw0x1,ABCDEFGHIJKLMNOPQRSTUVWXYZ_012341:sv=0:r3:m0x7:rw0x3] hdr={{sec=4,code_off=0x110,ud_off=0x{ud_off:x},ud_cnt=1}} hdr_100_160=[0x00000000,0x00000000,0x00000000,0x00000000] t1_cnt=1 t1_skip=3 t1_sample=[0x00006100,0x00006101,0x00006102,0x00006103,0x00006104]"
        )
    );

    // ISG element list caps at 16 entries with a remaining count suffix.
    let many_inputs: Vec<DxbcSignatureElement> = (0..19u32)
        .map(|i| DxbcSignatureElement {
            semantic_name: "ATTR".to_string(),
            semantic_index: i,
            system_value_type: 0,
            component_type: 3,
            register: i,
            mask: 0xF,
            read_write_mask: 0xF,
        })
        .collect();
    let capped_line = format_fssm_vgpr_diag(
        ShaderStage::Fragment,
        "fragment_vgpr_unmapped",
        &read_vgprs,
        &many_inputs,
        hdr,
        &raw,
    );
    assert_diag_privacy_invariants(&capped_line, "[nyxia-d3d12] fssm_vgpr_diag ");
    assert!(capped_line.contains("ATTR15:sv=0:r15:m0xf:rw0xf,+3] "));
    assert!(!capped_line.contains("ATTR16:"));
}

#[test]
fn fssm_vgpr_diag_child_runner() {
    if std::env::var_os(FSSM_DIAG_CHILD_ENV).is_none() {
        return;
    }
    // 1. Vertex unmapped VGPR repeated twice -> deduplicated to 1 line.
    let vs_isg = build_sig1_chunk(&[("POSITION", 0, 0, 3, 0, 0xF)]);
    let mut vs_isa = vec![vop1(1, 2, 0x100 + 1), vop1(1, 3, 0xF2)];
    vs_isa.extend_from_slice(&exp_inst(12, 0xF, 2, 2, 2, 3, false, true, false));
    vs_isa.push(S_ENDPGM);
    let vs_dxil = wrap_fssm_in_nobc_dxil(1, &build_fssm_image(&vs_isa, 2));
    let vs_dxbc = build_dxbc_container(&[(b"ISG1", &vs_isg), (b"DXIL", &vs_dxil)]);
    let vs_c = parse_dxbc_container(&vs_dxbc).unwrap();
    for _ in 0..2 {
        assert!(compile_nobc_fssm_to_spirv(&vs_c, &vs_dxil, ShaderStage::Vertex, None).is_err());
    }

    // 2. Fragment unmapped VGPR + distinct vertex shaders exceeding MAX_FSSM_VGPR_DIAG_LINES.
    let ps_isg = build_sig1_chunk(&[("TEXCOORD", 0, 0, 3, 0, 0x3)]);
    let mut ps_isa = exp_inst(0, 0x1, 2, 0, 0, 0, false, true, false).to_vec();
    ps_isa.push(S_ENDPGM);
    let ps_dxil = wrap_fssm_in_nobc_dxil(0, &build_fssm_image(&ps_isa, 3));
    let ps_dxbc = build_dxbc_container(&[(b"ISG1", &ps_isg), (b"DXIL", &ps_dxil)]);
    let ps_c = parse_dxbc_container(&ps_dxbc).unwrap();
    assert!(compile_nobc_fssm_to_spirv(&ps_c, &ps_dxil, ShaderStage::Fragment, None).is_err());

    for i in 0..(MAX_FSSM_VGPR_DIAG_LINES + 4) {
        let extra_dxil = wrap_fssm_in_nobc_dxil(1, &build_fssm_image(&vs_isa, 10 + i));
        let extra_dxbc = build_dxbc_container(&[(b"ISG1", &vs_isg), (b"DXIL", &extra_dxil)]);
        let extra_c = parse_dxbc_container(&extra_dxbc).unwrap();
        assert!(
            compile_nobc_fssm_to_spirv(&extra_c, &extra_dxil, ShaderStage::Vertex, None).is_err()
        );
    }
}

fn assert_spv_err_diag_line_with_sample(line: &str) -> (u32, u32) {
    let (prefix, sample_str) = line
        .rsplit_once(" sig_sample=")
        .unwrap_or_else(|| panic!("missing sig_sample=<k>/<max> suffix: {line}"));
    assert_diag_privacy_invariants(prefix, "[nyxia-d3d12] fssm_spv_err_diag ");
    let (k_str, max_str) = sample_str
        .split_once('/')
        .unwrap_or_else(|| panic!("malformed sig_sample value: {sample_str:?} in {line}"));
    let k: u32 = k_str
        .parse()
        .unwrap_or_else(|_| panic!("non-numeric sig_sample index: {k_str:?} in {line}"));
    let max: u32 = max_str
        .parse()
        .unwrap_or_else(|_| panic!("non-numeric sig_sample max: {max_str:?} in {line}"));
    assert_eq!(max, MAX_FSSM_SPV_ERR_SAMPLES_PER_SIG);
    assert!((1..=max).contains(&k), "sig_sample out of range: {line}");
    (k, max)
}

#[test]
fn fssm_vgpr_diag_trace_enabled_dedups_and_caps_and_disabled_emits_nothing() {
    let disabled_stderr = run_fssm_diag_child("fssm_vgpr_diag_child_runner", None);
    assert!(
        !disabled_stderr.contains("[nyxia-d3d12] fssm_vgpr_diag"),
        "disabled path emitted vgpr diag:\n{disabled_stderr}"
    );

    let enabled_stderr = run_fssm_diag_child("fssm_vgpr_diag_child_runner", Some("1"));
    let vgpr_lines: Vec<&str> = enabled_stderr
        .lines()
        .filter(|l| l.starts_with("[nyxia-d3d12] fssm_vgpr_diag "))
        .collect();
    let vertex_lines: Vec<&&str> = vgpr_lines
        .iter()
        .filter(|l| l.contains("stage=vertex "))
        .collect();
    let fragment_lines: Vec<&&str> = vgpr_lines
        .iter()
        .filter(|l| l.contains("stage=fragment "))
        .collect();
    assert_eq!(
        vertex_lines.len(),
        MAX_FSSM_VGPR_DIAG_LINES as usize,
        "expected exactly {MAX_FSSM_VGPR_DIAG_LINES} unique vertex vgpr diag lines, got {}:\n{enabled_stderr}",
        vertex_lines.len()
    );
    assert_eq!(
        fragment_lines.len(),
        1,
        "expected fragment vgpr diag line to have its own per-stage budget:\n{enabled_stderr}"
    );
    assert_eq!(
        vgpr_lines.len(),
        MAX_FSSM_VGPR_DIAG_LINES as usize + 1,
        "unexpected total vgpr diag lines:\n{enabled_stderr}"
    );
    for line in &vgpr_lines {
        assert_diag_privacy_invariants(line, "[nyxia-d3d12] fssm_vgpr_diag ");
    }
    assert!(
        vgpr_lines[0].contains(
            "stage=vertex reason=vertex_vgpr_unmapped read_vgprs=[v1] isg=[POSITION0:sv=0:r0:m0xf:rw0xf] "
        ) && vgpr_lines[0].contains("unmapped=[v1] mapped=[v0:VertexId,v3:InstanceId")
            && vgpr_lines[0].contains("vgpr_insts=[v_mov_b32(v1)]")
            && !vgpr_lines[0].contains("bary_i="),
        "unexpected first vgpr diag line:\n{}",
        vgpr_lines[0]
    );
    assert_eq!(
        vgpr_lines
            .iter()
            .filter(|l| l.contains("hdr={sec=2,code_off=0xf0,"))
            .count(),
        1,
        "duplicate vertex vgpr pattern should emit once"
    );
    assert!(
        vgpr_lines.iter().any(|l| l.contains(
            "stage=fragment reason=fragment_vgpr_unmapped read_vgprs=[v2] isg=[TEXCOORD0:sv=0:r0:m0x3:rw0x3] "
        ) && l.contains("unmapped=[v2] mapped=[] vgpr_insts=[exp(v2)] bary_i=[] bary_j=[]")),
        "missing fragment vgpr diag line:\n{}",
        vgpr_lines.join("\n")
    );
}

// --- Issue #331: FSSM v0x101 Table 1 SGPR bindings & ISG1 vertex attribute VGPRs ---

fn build_fssm_image_with_table1(
    isa_words: &[u32],
    section_count: u32,
    t1_records: &[[u32; 5]],
    table2_dwords: Option<&[u32]>,
    ud_off_override: Option<u32>,
    ud_count_override: Option<u32>,
) -> Vec<u8> {
    let isa = words_to_bytes(isa_words);
    let table = identity_pixel_table(isa_words);
    let code_off = if table.is_empty() {
        0x130usize
    } else {
        CODE_OFF_WITH_TABLES
    };
    let code_size = isa.len();
    let code_end = code_off + code_size;
    let t1_base = code_end + 16; // 4 x S_CODE_END separator
    let t1_bytes = t1_records.len() * 20;
    let t2_base = t1_base + t1_bytes;
    let t2_bytes = table2_dwords.map_or(0, |d| d.len() * 4);
    let total_len = t2_base + t2_bytes;

    let mut raw = vec![0u8; total_len];
    raw[0x00..0x04].copy_from_slice(&FSSM_MAGIC);
    raw[0x04..0x08].copy_from_slice(&FSSM_VERSION.to_le_bytes());
    raw[0x08..0x0C].copy_from_slice(&((total_len - 16) as u32).to_le_bytes());
    raw[0x10..0x14].copy_from_slice(&section_count.to_le_bytes());
    raw[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
    raw[0xC8..0xCC].copy_from_slice(&(code_size as u32).to_le_bytes());
    raw[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());

    let ud_off = ud_off_override.unwrap_or_else(|| {
        if table2_dwords.is_some() {
            (code_end + t1_bytes) as u32
        } else {
            0xDEAD_BEEF
        }
    });
    let ud_cnt = ud_count_override.unwrap_or_else(|| if table2_dwords.is_some() { 2 } else { 0 });
    raw[0xF0..0xF4].copy_from_slice(&ud_off.to_le_bytes());
    raw[0xF8..0xFC].copy_from_slice(&(t1_records.len() as u32).to_le_bytes());
    raw[0xFC..0x100].copy_from_slice(&ud_cnt.to_le_bytes());

    raw[code_off..code_end].copy_from_slice(&isa);
    if !table.is_empty() {
        raw[PIXEL_TABLE_OFFSET..PIXEL_TABLE_OFFSET + table.len()].copy_from_slice(&table);
    }
    for i in 0..4usize {
        let off = code_end + i * 4;
        raw[off..off + 4].copy_from_slice(&S_CODE_END.to_le_bytes());
    }
    for (i, rec) in t1_records.iter().enumerate() {
        let off = t1_base + i * 20;
        for (j, &dw) in rec.iter().enumerate() {
            raw[off + j * 4..off + (j + 1) * 4].copy_from_slice(&dw.to_le_bytes());
        }
    }
    if let Some(t2) = table2_dwords {
        for (i, &dw) in t2.iter().enumerate() {
            let off = t2_base + i * 4;
            raw[off..off + 4].copy_from_slice(&dw.to_le_bytes());
        }
    }
    raw
}

fn extract_input_locations(words: &[u32]) -> Vec<u32> {
    const OP_VARIABLE: u16 = 59;
    const OP_DECORATE: u16 = 71;
    const STORAGE_CLASS_INPUT: u32 = 1;
    const DECORATION_LOCATION: u32 = 30;

    let mut input_vars = std::collections::HashSet::new();
    let mut locations = std::collections::BTreeSet::new();

    let mut i = 5usize; // skip SPIR-V header
    while i < words.len() {
        let w = words[i];
        let count = (w >> 16) as usize;
        let op = (w & 0xFFFF) as u16;
        assert!(count > 0 && i + count <= words.len());
        if op == OP_VARIABLE && count >= 4 && words[i + 3] == STORAGE_CLASS_INPUT {
            input_vars.insert(words[i + 2]);
        }
        i += count;
    }

    i = 5;
    while i < words.len() {
        let w = words[i];
        let count = (w >> 16) as usize;
        let op = (w & 0xFFFF) as u16;
        if op == OP_DECORATE
            && count >= 4
            && words[i + 2] == DECORATION_LOCATION
            && input_vars.contains(&words[i + 1])
        {
            locations.insert(words[i + 3]);
        }
        i += count;
    }

    locations.into_iter().collect()
}

fn s_load_dwordx4(sdata: u32, sbase: u32, offset: u32) -> [u32; 2] {
    [
        0xF400_0000 | (0x02 << 18) | (sdata << 6) | (sbase >> 1),
        (125u32 << 25) | (offset & 0x001F_FFFF),
    ]
}

fn mixed_table1_root_sig() -> NyrsRootSignature {
    NyrsRootSignature {
        parameters: vec![
            // param 0: single-range descriptor table (Table(1))
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 4)],
            },
            // param 1: root constants (4 dwords)
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 4,
            },
            // param 2: resource heap (live shaders encode hint_param=0)
            RootParamMeta::ResourceHeap,
            // param 3: sampler heap (live shaders encode hint_param=0)
            RootParamMeta::SamplerHeap,
        ],
        static_samplers: Vec::new(),
    }
}

#[test]
fn table1_vs_with_table2_noise_dedups_and_compiles_valid_spirv() {
    let rs = mixed_table1_root_sig();

    // Table 1 records matching live FSSM v0x101 layout:
    // - Multiple kind=3 descriptor table entries sharing (param=0, sgpr=8, dw=1) at offsets 0x00, 0x08, 0x10
    // - kind=0 root constants (param=1, sgpr=9, dw=2, off=0)
    // - kind=4 static samplers (indices 0, 1, 2) consuming no SGPRs
    // - kind=5 resource heap (hint_param=0 -> resolves to param 2, sgpr=11, dw=1)
    // - kind=6 sampler heap (hint_param=0 -> resolves to param 3, sgpr=13, dw=1)
    let t1_records = [
        [3, 0x00, 1, 0, (0 << 8) | 8],
        [3, 0x08, 1, 0, (0 << 8) | 8],
        [3, 0x10, 1, 0, (0 << 8) | 8],
        [0, 0, 2, 0, (1 << 8) | 9],
        [4, 0, 0, 0, 0 << 8],
        [4, 0, 0, 0, 1 << 8],
        [4, 0, 0, 0, 2 << 8],
        [5, 0, 1, 0, 11], // hint_param=0 despite ResourceHeap at param 2
        [6, 0, 1, 0, 13], // hint_param=0 despite SamplerHeap at param 3
    ];
    // Table 2 payload containing words that previously tripped legacy SGPR range checks.
    let table2_noise = [
        0x300,
        0x302,
        0x0804,
        0xFFFF_FFFF,
        0x1234,
        0x300,
        0x302,
        0x0804,
        0xDEAD_BEEF,
        0x5678,
    ];

    // Vertex shader reading s8 via s_load_dwordx4(s[8:9]) after s_mov_b32 s9, 0.
    let mut isa = vec![s_mov_b32(9, 0x80)]; // s9 = 0
    isa.extend_from_slice(&s_load_dwordx4(12, 8, 0));
    isa.push(vop1(1, 0, 12));
    isa.push(vop1(1, 1, 13));
    isa.push(vop1(1, 2, 14));
    isa.push(vop1(1, 3, 15));
    isa.extend_from_slice(&exp_inst(12, 0xF, 0, 1, 2, 3, false, true, false));
    isa.push(S_ENDPGM);

    let fssm = build_fssm_image_with_table1(&isa, 7, &t1_records, Some(&table2_noise), None, None);
    let dxil = wrap_fssm_in_nobc_dxil(1, &fssm);
    let vs_osg = build_sig1_chunk(&[("SV_Position", 0, 1, 3, 0, 0xF)]);
    let dxbc = build_dxbc_container(&[(b"OSG1", &vs_osg), (b"DXIL", &dxil)]);
    let container = parse_dxbc_container(&dxbc).expect("parse VS DXBC");

    let unpacked = unpack_nobc_fssm(&dxil).expect("unpack Table 1 FSSM");
    assert!(unpacked.user_data.is_empty());
    assert_eq!(
        unpacked.table1,
        vec![
            FssmTable1Entry::Table {
                table_byte_offset: 0x00,
                dword_count: 1,
                param_index: 0,
                sgpr_start: 8,
            },
            FssmTable1Entry::Constants {
                root_dword_offset: 0,
                dword_count: 2,
                param_index: 1,
                sgpr_start: 9,
            },
            FssmTable1Entry::StaticSampler { sampler_index: 0 },
            FssmTable1Entry::StaticSampler { sampler_index: 1 },
            FssmTable1Entry::StaticSampler { sampler_index: 2 },
            FssmTable1Entry::ResourceHeap {
                dword_count: 1,
                hint_param: 0,
                sgpr_start: 11,
            },
            FssmTable1Entry::SamplerHeap {
                dword_count: 1,
                hint_param: 0,
                sgpr_start: 13,
            },
        ]
    );

    let spv = compile_nobc_fssm_to_spirv(&container, &dxil, ShaderStage::Vertex, Some(&rs))
        .expect("Table 1 VS with Table 2 noise compiles");
    assert_eq!(spv[0], SPIRV_MAGIC);
    assert_eq!(validate_with_spirv_val(&spv), None, "Table 1 VS spirv-val");

    // Also verify ud_off == 0xDEAD_BEEF (absent Table 2) compiles identically.
    let fssm_no_t2 = build_fssm_image_with_table1(&isa, 7, &t1_records, None, None, None);
    let dxil_no_t2 = wrap_fssm_in_nobc_dxil(1, &fssm_no_t2);
    let dxbc_no_t2 = build_dxbc_container(&[(b"OSG1", &vs_osg), (b"DXIL", &dxil_no_t2)]);
    let container_no_t2 = parse_dxbc_container(&dxbc_no_t2).expect("parse VS DXBC no T2");
    let spv_no_t2 = compile_nobc_fssm_to_spirv(
        &container_no_t2,
        &dxil_no_t2,
        ShaderStage::Vertex,
        Some(&rs),
    )
    .expect("Table 1 VS without Table 2 compiles");
    assert_eq!(spv_no_t2, spv);

    // Offline scanner path (root_sig = None) also succeeds.
    let spv_none = compile_nobc_fssm_to_spirv(&container, &dxil, ShaderStage::Vertex, None)
        .expect("Table 1 VS with root_sig=None compiles");
    assert_eq!(spv_none[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&spv_none),
        None,
        "Table 1 VS root_sig=None spirv-val"
    );
}

#[test]
fn table1_constants_and_heaps_bind_for_1_and_2_sgpr_forms() {
    let rs = mixed_table1_root_sig();
    let vs_osg = build_sig1_chunk(&[("SV_Position", 0, 1, 3, 0, 0xF)]);

    // 1-SGPR Constants (s8..s9), ResourceHeap (s10, hint=0 -> param 2), SamplerHeap (s12, hint=0 -> param 3).
    // Use s_load_dword through even-aligned heap pointer pairs (gfx10-spv rejects reading heap pointers as raw data).
    let t1_ptr32 = [
        [0, 0, 2, 0, (1 << 8) | 8],
        [5, 0, 1, 0, 10],
        [6, 0, 1, 0, 12],
    ];
    let mut isa_ptr32 = vec![
        s_mov_b32(11, 0x80), // high dword = 0 for ResourceHeap Ptr32 s[10:11]
        s_mov_b32(13, 0x80), // high dword = 0 for SamplerHeap Ptr32 s[12:13]
    ];
    isa_ptr32.extend_from_slice(&s_load_dword(16, 10, 0));
    isa_ptr32.extend_from_slice(&s_load_dword(17, 12, 0));
    isa_ptr32.push(vop1(1, 0, 8));
    isa_ptr32.push(vop1(1, 1, 9));
    isa_ptr32.push(vop1(1, 2, 16));
    isa_ptr32.push(vop1(1, 3, 17));
    isa_ptr32.extend_from_slice(&exp_inst(12, 0xF, 0, 1, 2, 3, false, true, false));
    isa_ptr32.push(S_ENDPGM);
    let dxil_32 = wrap_fssm_in_nobc_dxil(
        1,
        &build_fssm_image_with_table1(&isa_ptr32, 4, &t1_ptr32, None, None, None),
    );
    let dxbc_32 = build_dxbc_container(&[(b"OSG1", &vs_osg), (b"DXIL", &dxil_32)]);
    let c_32 = parse_dxbc_container(&dxbc_32).unwrap();
    let spv_32 = compile_nobc_fssm_to_spirv(&c_32, &dxil_32, ShaderStage::Vertex, Some(&rs))
        .expect("Table 1 constants + 1-SGPR heaps compile");
    assert_eq!(spv_32[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&spv_32),
        None,
        "Table 1 ptr32 heaps spirv-val"
    );

    // 2-SGPR Table (s[8:9]), ResourceHeap (s[10:11]), SamplerHeap (s[12:13]).
    let t1_64 = [
        [3, 0x00, 2, 0, (0 << 8) | 8],
        [3, 0x08, 2, 0, (0 << 8) | 8], // deduplicated
        [5, 0, 2, 0, 10],
        [6, 0, 2, 0, 12],
    ];
    let mut isa_64 = Vec::new();
    isa_64.extend_from_slice(&s_load_dwordx4(16, 8, 0));
    isa_64.extend_from_slice(&s_load_dword(20, 10, 0));
    isa_64.extend_from_slice(&s_load_dword(21, 12, 0));
    isa_64.push(vop1(1, 0, 16));
    isa_64.push(vop1(1, 1, 20));
    isa_64.push(vop1(1, 2, 21));
    isa_64.push(vop1(1, 3, 17));
    isa_64.extend_from_slice(&exp_inst(12, 0xF, 0, 1, 2, 3, false, true, false));
    isa_64.push(S_ENDPGM);
    let dxil_64 = wrap_fssm_in_nobc_dxil(
        1,
        &build_fssm_image_with_table1(&isa_64, 4, &t1_64, None, None, None),
    );
    let dxbc_64 = build_dxbc_container(&[(b"OSG1", &vs_osg), (b"DXIL", &dxil_64)]);
    let c_64 = parse_dxbc_container(&dxbc_64).unwrap();
    let spv_64 = compile_nobc_fssm_to_spirv(&c_64, &dxil_64, ShaderStage::Vertex, Some(&rs))
        .expect("Table 1 2-SGPR table + heaps compile");
    assert_eq!(spv_64[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&spv_64),
        None,
        "Table 1 64-bit table+heaps spirv-val"
    );
}

#[test]
fn vs_isg1_user_attributes_with_elided_swappc_compile_and_declare_locations() {
    let vs_isg = build_sig1_chunk(&[
        ("POSITION", 0, 0, 3, 0, 0x7), // v4..v6
        ("COLOR", 0, 0, 3, 1, 0xF),    // v8..v11
        ("TEXCOORD", 0, 0, 3, 2, 0x3), // v12..v13
    ]);
    let vs_osg = build_sig1_chunk(&[
        ("SV_Position", 0, 1, 3, 0, 0xF),
        ("COLOR", 0, 0, 3, 1, 0xF),
        ("TEXCOORD", 0, 0, 3, 2, 0x3),
    ]);

    let mut isa = vec![
        s_swappc_b64(4, 4),
        vop1(1, 16, 0x100 + 4),  // v4  -> POSITION.x (loc 0)
        vop1(1, 17, 0x100 + 5),  // v5  -> POSITION.y (loc 0)
        vop1(1, 18, 0x100 + 6),  // v6  -> POSITION.z (loc 0)
        vop1(1, 19, 0xF2),       // 1.0
        vop1(1, 20, 0x100 + 8),  // v8  -> COLOR.x (loc 1)
        vop1(1, 21, 0x100 + 9),  // v9  -> COLOR.y (loc 1)
        vop1(1, 22, 0x100 + 10), // v10 -> COLOR.z (loc 1)
        vop1(1, 23, 0x100 + 11), // v11 -> COLOR.w (loc 1)
        vop1(1, 24, 0x100 + 12), // v12 -> TEXCOORD.x (loc 2)
        vop1(1, 25, 0x100 + 13), // v13 -> TEXCOORD.y (loc 2)
    ];
    isa.extend_from_slice(&exp_inst(12, 0xF, 16, 17, 18, 19, false, true, false));
    isa.extend_from_slice(&exp_inst(32, 0xF, 20, 21, 22, 23, false, false, false));
    isa.extend_from_slice(&exp_inst(33, 0x3, 24, 25, 0, 0, false, false, false));
    isa.push(S_ENDPGM);

    let dxil = wrap_fssm_in_nobc_dxil(1, &build_fssm_image(&isa, 3));
    let dxbc = build_dxbc_container(&[(b"ISG1", &vs_isg), (b"OSG1", &vs_osg), (b"DXIL", &dxil)]);
    let container = parse_dxbc_container(&dxbc).expect("parse VS DXBC");
    let spv = compile_nobc_fssm_to_spirv(&container, &dxil, ShaderStage::Vertex, None)
        .expect("VS with ISG1 user attrs + elided swappc compiles");
    assert_eq!(spv[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&spv),
        None,
        "VS ISG1 user attrs spirv-val"
    );
    assert_eq!(extract_input_locations(&spv), vec![0, 1, 2]);
}

#[test]
fn vs_isg1_user_attributes_and_table1_fail_closed_on_invalid_cases() {
    // 1. Unmapped vertex VGPR reads: v1, v7 (outside POSITION0 mask 0x7), v14 (outside TEXCOORD0 mask 0x3).
    let vs_isg = build_sig1_chunk(&[("POSITION", 0, 0, 3, 0, 0x7), ("TEXCOORD", 0, 0, 3, 2, 0x3)]);
    let vs_osg = build_sig1_chunk(&[("SV_Position", 0, 1, 3, 0, 0xF)]);
    for bad_vgpr in [1u32, 7u32, 14u32] {
        let mut isa = vec![vop1(1, 20, 0x100 + bad_vgpr), vop1(1, 21, 0xF2)];
        isa.extend_from_slice(&exp_inst(12, 0xF, 20, 20, 20, 21, false, true, false));
        isa.push(S_ENDPGM);
        let dxil = wrap_fssm_in_nobc_dxil(1, &build_fssm_image(&isa, 2));
        let dxbc =
            build_dxbc_container(&[(b"ISG1", &vs_isg), (b"OSG1", &vs_osg), (b"DXIL", &dxil)]);
        let container = parse_dxbc_container(&dxbc).unwrap();
        let err = compile_nobc_fssm_to_spirv(&container, &dxil, ShaderStage::Vertex, None)
            .expect_err(&format!("expected failure for unmapped v{bad_vgpr}"));
        assert!(
            matches!(
                err,
                ShaderBridgeError::Unsupported("NOBC FSSM vertex VGPR input mapping unavailable")
            ),
            "unexpected error for v{bad_vgpr}: {err:?}"
        );
    }

    // 2. Duplicate ISG1 elements mapping to the same VGPR fail closed.
    let dup_isg = build_sig1_chunk(&[
        ("POSITION", 0, 0, 3, 0, 0x3),
        ("COLOR", 0, 0, 3, 0, 0x2), // collides on r0.y (v5)
    ]);
    let dup_dxil = wrap_fssm_in_nobc_dxil(1, &build_fssm_image(&minimal_vs_isa(), 2));
    let dup_dxbc = build_dxbc_container(&[
        (b"ISG1", &dup_isg),
        (b"OSG1", &vs_osg),
        (b"DXIL", &dup_dxil),
    ]);
    let dup_c = parse_dxbc_container(&dup_dxbc).unwrap();
    assert!(matches!(
        compile_nobc_fssm_to_spirv(&dup_c, &dup_dxil, ShaderStage::Vertex, None),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM vertex ISG1 attribute VGPR collision"
        ))
    ));

    // 3. Invalid ISG1 register (> 62) and zero mask fail closed.
    for bad_isg in [
        build_sig1_chunk(&[("POSITION", 0, 0, 3, 63, 0x1)]),
        build_sig1_chunk(&[("POSITION", 0, 0, 3, 0, 0x0)]),
    ] {
        let bad_dxbc = build_dxbc_container(&[
            (b"ISG1", &bad_isg),
            (b"OSG1", &vs_osg),
            (b"DXIL", &dup_dxil),
        ]);
        let bad_c = parse_dxbc_container(&bad_dxbc).unwrap();
        assert!(matches!(
            compile_nobc_fssm_to_spirv(&bad_c, &dup_dxil, ShaderStage::Vertex, None),
            Err(ShaderBridgeError::Unsupported(
                "NOBC FSSM vertex ISG1 attribute register or mask invalid"
            ))
        ));
    }

    // 4. Conflicting Table 1 SGPR records fail closed.
    let conflicting_tables: &[(&str, &[[u32; 5]])] = &[
        (
            "different kinds same SGPR",
            &[[3, 0, 1, 0, 8], [0, 0, 1, 0, (1 << 8) | 8]],
        ),
        (
            "different param_index same Table SGPR",
            &[[3, 0, 1, 0, (0 << 8) | 8], [3, 8, 1, 0, (1 << 8) | 8]],
        ),
        (
            "different dword_count same Table SGPR",
            &[[3, 0, 1, 0, (0 << 8) | 8], [3, 8, 2, 0, (0 << 8) | 8]],
        ),
        ("partial SGPR overlap", &[[0, 0, 2, 0, 8], [0, 0, 2, 0, 9]]),
        (
            "duplicate Constants same SGPR",
            &[[0, 0, 1, 0, 8], [0, 0, 1, 0, 8]],
        ),
    ];
    for &(label, recs) in conflicting_tables {
        let fssm = build_fssm_image_with_table1(&[S_ENDPGM], 2, recs, None, None, None);
        let dxil = wrap_fssm_in_nobc_dxil(1, &fssm);
        let err = unpack_nobc_fssm(&dxil).expect_err(&format!("expected overlap error: {label}"));
        assert!(
            matches!(
                err,
                ShaderBridgeError::Malformed("FSSM Table 1 entries have overlapping SGPRs")
            ),
            "{label}: unexpected error {err:?}"
        );
    }

    // 5. Unknown Table 1 kind fails closed with Unsupported.
    let unknown_dxil = wrap_fssm_in_nobc_dxil(
        1,
        &build_fssm_image_with_table1(&[S_ENDPGM], 2, &[[9, 0, 1, 0, 8]], None, None, None),
    );
    assert!(matches!(
        unpack_nobc_fssm(&unknown_dxil),
        Err(ShaderBridgeError::Unsupported(
            "unsupported FSSM Table 1 binding kind"
        ))
    ));

    // 6. Missing or ambiguous ResourceHeap / SamplerHeap in root signature fails closed.
    let mut read_s11 = vec![vop1(1, 0, 11), vop1(1, 1, 0xF2)];
    read_s11.extend_from_slice(&exp_inst(12, 0xF, 0, 0, 0, 1, false, true, false));
    read_s11.push(S_ENDPGM);
    for (kind, expected_msg) in [
        (
            5u32,
            "NOBC FSSM user SGPR binding layout unavailable: missing or ambiguous resource heap parameter",
        ),
        (
            6u32,
            "NOBC FSSM user SGPR binding layout unavailable: missing or ambiguous sampler heap parameter",
        ),
    ] {
        let dxil = wrap_fssm_in_nobc_dxil(
            1,
            &build_fssm_image_with_table1(&read_s11, 2, &[[kind, 0, 1, 0, 11]], None, None, None),
        );
        let dxbc = build_dxbc_container(&[(b"OSG1", &vs_osg), (b"DXIL", &dxil)]);
        let container = parse_dxbc_container(&dxbc).unwrap();
        let empty_rs = NyrsRootSignature {
            parameters: Vec::new(),
            static_samplers: Vec::new(),
        };
        let err_missing =
            compile_nobc_fssm_to_spirv(&container, &dxil, ShaderStage::Vertex, Some(&empty_rs))
                .expect_err("missing heap param must fail");
        assert!(
            matches!(err_missing, ShaderBridgeError::Unsupported(m) if m == expected_msg),
            "unexpected missing heap error: {err_missing:?}"
        );

        let dup_param = if kind == 5 {
            RootParamMeta::ResourceHeap
        } else {
            RootParamMeta::SamplerHeap
        };
        let ambig_rs = NyrsRootSignature {
            parameters: vec![dup_param.clone(), dup_param],
            static_samplers: Vec::new(),
        };
        // hint_param=5 misses both index 0 and index 1 -> ambiguous fallback fails closed.
        let ambig_dxil = wrap_fssm_in_nobc_dxil(
            1,
            &build_fssm_image_with_table1(
                &read_s11,
                2,
                &[[kind, 0, 1, 0, (5 << 8) | 11]],
                None,
                None,
                None,
            ),
        );
        let ambig_dxbc = build_dxbc_container(&[(b"OSG1", &vs_osg), (b"DXIL", &ambig_dxil)]);
        let ambig_c = parse_dxbc_container(&ambig_dxbc).unwrap();
        let err_ambig =
            compile_nobc_fssm_to_spirv(&ambig_c, &ambig_dxil, ShaderStage::Vertex, Some(&ambig_rs))
                .expect_err("ambiguous heap param must fail");
        assert!(
            matches!(err_ambig, ShaderBridgeError::Unsupported(m) if m == expected_msg),
            "unexpected ambiguous heap error: {err_ambig:?}"
        );
    }
}

#[test]
fn table1_uncovered_sgpr_diag_child_runner() {
    if std::env::var_os(FSSM_DIAG_CHILD_ENV).is_none() {
        return;
    }
    let vs_osg = build_sig1_chunk(&[("SV_Position", 0, 1, 3, 0, 0xF)]);
    let t1_records = [
        [3, 0, 1, 0, (0 << 8) | 8],
        [4, 0, 0, 0, 2 << 8],
        [5, 0, 1, 0, 11],
    ];
    let mut isa = vec![vop1(1, 0, 14), vop1(1, 1, 0xF2)]; // reads uncovered s14
    isa.extend_from_slice(&exp_inst(12, 0xF, 0, 0, 0, 1, false, true, false));
    isa.push(S_ENDPGM);
    let dxil = wrap_fssm_in_nobc_dxil(
        1,
        &build_fssm_image_with_table1(&isa, 5, &t1_records, None, None, None),
    );
    let dxbc = build_dxbc_container(&[(b"OSG1", &vs_osg), (b"DXIL", &dxil)]);
    let c = parse_dxbc_container(&dxbc).unwrap();
    assert!(compile_nobc_fssm_to_spirv(&c, &dxil, ShaderStage::Vertex, None).is_err());
}

#[test]
fn table1_uncovered_sgpr_diag_includes_table1_summary() {
    let stderr = run_fssm_diag_child("table1_uncovered_sgpr_diag_child_runner", Some("1"));
    let sgpr_lines: Vec<&str> = stderr
        .lines()
        .filter(|l| l.starts_with("[nyxia-d3d12] fssm_sgpr_diag "))
        .collect();
    assert_eq!(sgpr_lines.len(), 1, "expected 1 diag line, got:\n{stderr}");
    let line = sgpr_lines[0];
    assert_diag_privacy_invariants(line, "[nyxia-d3d12] fssm_sgpr_diag ");
    assert!(
        line.contains("uncovered=[s14] read=[s14] "),
        "unexpected uncovered sgpr diag:\n{line}"
    );
    assert!(
        line.contains(" t1=[t(p=0,dw=1,off=0x0,s=8),ss(2),rh(p=0,dw=1,s=11)]"),
        "missing t1 summary in diag line:\n{line}"
    );
}

#[test]
fn table1_root_descriptor_kind1_compiles_and_validates() {
    let vs_osg = build_sig1_chunk(&[("SV_Position", 0, 1, 3, 0, 0xF)]);
    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Srv {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    };

    // 1. dw2 = 2 (64-bit GPU VA root descriptor in s[8:9]).
    let t1_dw2 = [[1, 0, 2, 0, (0 << 8) | 8]];
    let mut isa_dw2 = Vec::new();
    isa_dw2.extend_from_slice(&s_load_dwordx4(12, 8, 0));
    isa_dw2.push(vop1(1, 0, 12));
    isa_dw2.push(vop1(1, 1, 13));
    isa_dw2.push(vop1(1, 2, 14));
    isa_dw2.push(vop1(1, 3, 15));
    isa_dw2.extend_from_slice(&exp_inst(12, 0xF, 0, 1, 2, 3, false, true, false));
    isa_dw2.push(S_ENDPGM);
    let dxil_dw2 = wrap_fssm_in_nobc_dxil(
        1,
        &build_fssm_image_with_table1(&isa_dw2, 3, &t1_dw2, None, None, None),
    );
    let unpacked_dw2 = unpack_nobc_fssm(&dxil_dw2).expect("unpack kind=1 dw2=2");
    assert_eq!(
        unpacked_dw2.table1,
        vec![FssmTable1Entry::Descriptor {
            root_dword_offset: 0,
            dword_count: 2,
            param_index: 0,
            sgpr_start: 8,
        }]
    );
    let dxbc_dw2 = build_dxbc_container(&[(b"OSG1", &vs_osg), (b"DXIL", &dxil_dw2)]);
    let c_dw2 = parse_dxbc_container(&dxbc_dw2).unwrap();
    let spv_dw2 = compile_nobc_fssm_to_spirv(&c_dw2, &dxil_dw2, ShaderStage::Vertex, Some(&rs))
        .expect("kind=1 dw2=2 compiles with rs=[Srv]");
    assert_eq!(spv_dw2[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&spv_dw2),
        None,
        "kind=1 dw2=2 spirv-val"
    );
    // Offline synthesis path (root_sig = None) synthesizes RootShape::Descriptor.
    let spv_dw2_none = compile_nobc_fssm_to_spirv(&c_dw2, &dxil_dw2, ShaderStage::Vertex, None)
        .expect("kind=1 dw2=2 compiles with root_sig=None");
    assert_eq!(spv_dw2_none[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&spv_dw2_none),
        None,
        "kind=1 dw2=2 root_sig=None spirv-val"
    );

    // 2. dw2 = 4 (4-dword V# root descriptor in s[8:11], read via s_buffer_load_dwordx4).
    let t1_dw4 = [[1, 0, 4, 0, (0 << 8) | 8]];
    let s_buffer_load_dwordx4 = |sdata: u32, sbase: u32, offset: u32| -> [u32; 2] {
        [
            0xF400_0000 | (0x0A << 18) | (sdata << 6) | (sbase >> 1),
            (125u32 << 25) | (offset & 0x001F_FFFF),
        ]
    };
    let mut isa_dw4 = Vec::new();
    isa_dw4.extend_from_slice(&s_buffer_load_dwordx4(12, 8, 0));
    isa_dw4.push(vop1(1, 0, 12));
    isa_dw4.push(vop1(1, 1, 13));
    isa_dw4.push(vop1(1, 2, 14));
    isa_dw4.push(vop1(1, 3, 15));
    isa_dw4.extend_from_slice(&exp_inst(12, 0xF, 0, 1, 2, 3, false, true, false));
    isa_dw4.push(S_ENDPGM);
    let dxil_dw4 = wrap_fssm_in_nobc_dxil(
        1,
        &build_fssm_image_with_table1(&isa_dw4, 3, &t1_dw4, None, None, None),
    );
    let unpacked_dw4 = unpack_nobc_fssm(&dxil_dw4).expect("unpack kind=1 dw2=4");
    assert_eq!(
        unpacked_dw4.table1,
        vec![FssmTable1Entry::Descriptor {
            root_dword_offset: 0,
            dword_count: 4,
            param_index: 0,
            sgpr_start: 8,
        }]
    );
    let dxbc_dw4 = build_dxbc_container(&[(b"OSG1", &vs_osg), (b"DXIL", &dxil_dw4)]);
    let c_dw4 = parse_dxbc_container(&dxbc_dw4).unwrap();
    let spv_dw4 = compile_nobc_fssm_to_spirv(&c_dw4, &dxil_dw4, ShaderStage::Vertex, Some(&rs))
        .expect("kind=1 dw2=4 compiles with rs=[Srv]");
    assert_eq!(spv_dw4[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&spv_dw4),
        None,
        "kind=1 dw2=4 spirv-val"
    );
    let spv_dw4_none = compile_nobc_fssm_to_spirv(&c_dw4, &dxil_dw4, ShaderStage::Vertex, None)
        .expect("kind=1 dw2=4 compiles with root_sig=None");
    assert_eq!(spv_dw4_none[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&spv_dw4_none),
        None,
        "kind=1 dw2=4 root_sig=None spirv-val"
    );

    // 3. Malformed kind=1 records fail closed.
    let bad_off_dxil = wrap_fssm_in_nobc_dxil(
        1,
        &build_fssm_image_with_table1(&[S_ENDPGM], 2, &[[1, 4, 2, 0, 8]], None, None, None),
    );
    assert!(matches!(
        unpack_nobc_fssm(&bad_off_dxil),
        Err(ShaderBridgeError::Malformed(
            "FSSM Table 1 descriptor entry has non-zero dword offset"
        ))
    ));
    for bad_dw in [0u32, 1, 3, 5] {
        let bad_dw_dxil = wrap_fssm_in_nobc_dxil(
            1,
            &build_fssm_image_with_table1(
                &[S_ENDPGM],
                2,
                &[[1, 0, bad_dw, 0, 8]],
                None,
                None,
                None,
            ),
        );
        assert!(matches!(
            unpack_nobc_fssm(&bad_dw_dxil),
            Err(ShaderBridgeError::Malformed(
                "FSSM Table 1 descriptor entry has invalid dword_count"
            ))
        ));
    }
    let const_rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 4,
        }],
        static_samplers: Vec::new(),
    };
    assert!(matches!(
        compile_nobc_fssm_to_spirv(&c_dw2, &dxil_dw2, ShaderStage::Vertex, Some(&const_rs)),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM user SGPR binding layout unavailable: unsupported parameter entry shape"
        ))
    ));
}

#[test]
fn table1_contiguous_multi_range_table_compiles_and_validates() {
    let vs_osg = build_sig1_chunk(&[("SV_Position", 0, 1, 3, 0, 0xF)]);
    let rs = NyrsRootSignature {
        parameters: vec![
            // param 0: contiguous 2-range CBV/SRV/UAV table
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![
                    TableRange::new(DescriptorKind::ShaderResourceView, 1),
                    TableRange::new(DescriptorKind::UnorderedAccessView, 2),
                ],
            },
            // param 1: root constants
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 2,
            },
            // param 2: sampler heap
            RootParamMeta::SamplerHeap,
        ],
        static_samplers: Vec::new(),
    };

    // Vertex ISA reads descriptors from BOTH range 0 (offset=0) AND range 1
    // (offset=32 and offset=64) via s8 = TablePtr32 { field: 0, range: 0 }.
    let t1_records = [
        [3, 0x00, 1, 0, (0 << 8) | 8],
        [3, 0x20, 1, 0, (0 << 8) | 8], // deduplicated
        [3, 0x40, 1, 0, (0 << 8) | 8], // deduplicated
        [0, 0, 2, 0, (1 << 8) | 10],
        [6, 0, 1, 0, 12],
    ];
    let mut isa = vec![s_mov_b32(9, 0x80)]; // s9 = 0 for 32-bit TablePtr32 s[8:9]
    isa.extend_from_slice(&s_load_dwordx4(16, 8, 0)); // range 0, offset 0
    isa.extend_from_slice(&s_load_dwordx4(20, 8, 32)); // range 1, offset 32
    isa.extend_from_slice(&s_load_dwordx4(24, 8, 64)); // range 1, offset 64
    isa.push(vop1(1, 0, 16));
    isa.push(vop1(1, 1, 20));
    isa.push(vop1(1, 2, 24));
    isa.push(vop1(1, 3, 10));
    isa.extend_from_slice(&exp_inst(12, 0xF, 0, 1, 2, 3, false, true, false));
    isa.push(S_ENDPGM);
    let dxil = wrap_fssm_in_nobc_dxil(
        1,
        &build_fssm_image_with_table1(&isa, 5, &t1_records, None, None, None),
    );
    let dxbc = build_dxbc_container(&[(b"OSG1", &vs_osg), (b"DXIL", &dxil)]);
    let c = parse_dxbc_container(&dxbc).unwrap();
    let spv = compile_nobc_fssm_to_spirv(&c, &dxil, ShaderStage::Vertex, Some(&rs))
        .expect("contiguous multi-range CBV/SRV/UAV table compiles");
    assert_eq!(spv[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&spv),
        None,
        "contiguous multi-range table spirv-val"
    );

    // All-Sampler multi-range Table(2) is also valid (same heap family).
    let sampler_rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![
                TableRange::new(DescriptorKind::Sampler, 2),
                TableRange::new(DescriptorKind::Sampler, 4),
            ],
        }],
        static_samplers: Vec::new(),
    };
    let mut samp_isa = vec![s_mov_b32(9, 0x80)];
    samp_isa.extend_from_slice(&s_load_dwordx4(16, 8, 0));
    samp_isa.extend_from_slice(&s_load_dwordx4(20, 8, 32));
    samp_isa.push(vop1(1, 0, 16));
    samp_isa.push(vop1(1, 1, 20));
    samp_isa.push(vop1(1, 2, 17));
    samp_isa.push(vop1(1, 3, 21));
    samp_isa.extend_from_slice(&exp_inst(12, 0xF, 0, 1, 2, 3, false, true, false));
    samp_isa.push(S_ENDPGM);
    let samp_dxil = wrap_fssm_in_nobc_dxil(
        1,
        &build_fssm_image_with_table1(&samp_isa, 3, &[[3, 0, 1, 0, 8]], None, None, None),
    );
    let samp_dxbc = build_dxbc_container(&[(b"OSG1", &vs_osg), (b"DXIL", &samp_dxil)]);
    let samp_c = parse_dxbc_container(&samp_dxbc).unwrap();
    let samp_spv =
        compile_nobc_fssm_to_spirv(&samp_c, &samp_dxil, ShaderStage::Vertex, Some(&sampler_rs))
            .expect("contiguous multi-range Sampler table compiles");
    assert_eq!(samp_spv[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&samp_spv),
        None,
        "contiguous multi-range sampler table spirv-val"
    );
}

#[test]
fn table1_rejects_mixed_heap_table_and_enforces_512_entry_cap() {
    let vs_osg = build_sig1_chunk(&[("SV_Position", 0, 1, 3, 0, 0xF)]);

    // 1. Mixed Sampler + ShaderResourceView ranges in one RootParamMeta::Table
    //    must still fail closed.
    let mixed_range_rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![
                TableRange::new(DescriptorKind::ShaderResourceView, 4),
                TableRange::new(DescriptorKind::Sampler, 2),
            ],
        }],
        static_samplers: Vec::new(),
    };
    let mut isa = vec![s_mov_b32(9, 0x80)]; // s9 = 0
    isa.extend_from_slice(&s_load_dwordx4(12, 8, 0));
    isa.push(vop1(1, 0, 12));
    isa.push(vop1(1, 1, 13));
    isa.push(vop1(1, 2, 14));
    isa.push(vop1(1, 3, 15));
    isa.extend_from_slice(&exp_inst(12, 0xF, 0, 1, 2, 3, false, true, false));
    isa.push(S_ENDPGM);
    let dxil = wrap_fssm_in_nobc_dxil(
        1,
        &build_fssm_image_with_table1(&isa, 3, &[[3, 0x00, 1, 0, 8]], None, None, None),
    );
    let dxbc = build_dxbc_container(&[(b"OSG1", &vs_osg), (b"DXIL", &dxil)]);
    let c = parse_dxbc_container(&dxbc).unwrap();
    let err = compile_nobc_fssm_to_spirv(&c, &dxil, ShaderStage::Vertex, Some(&mixed_range_rs))
        .expect_err("mixed-heap Table 1 descriptor table must fail closed");
    assert!(
        matches!(
            err,
            ShaderBridgeError::Unsupported(
                "NOBC FSSM Table 1 mixed descriptor-table heap kinds unsupported"
            )
        ),
        "unexpected error for mixed-heap table: {err:?}"
    );

    // 2. t1_cnt = 261 (large live shader count) unpacks cleanly.
    let recs_261: Vec<[u32; 5]> = (0..261u32).map(|i| [4, 0, 0, 0, i << 8]).collect();
    let fssm_261 = build_fssm_image_with_table1(&[S_ENDPGM], 2, &recs_261, None, None, None);
    let dxil_261 = wrap_fssm_in_nobc_dxil(1, &fssm_261);
    let unpacked_261 = unpack_nobc_fssm(&dxil_261).expect("t1_cnt = 261 must succeed");
    assert_eq!(unpacked_261.table1.len(), 261);

    // 3. 4x S_CODE_END signature with t1_cnt = 513 (> MAX_FSSM_TABLE1_ENTRIES = 512)
    //    fails explicitly instead of falling through to legacy ud_off parsing.
    let mut over_cap = build_fssm_image_with_table1(&[S_ENDPGM], 2, &[], None, None, None);
    over_cap[0xF8..0xFC].copy_from_slice(&513u32.to_le_bytes());
    let over_cap_dxil = wrap_fssm_in_nobc_dxil(1, &over_cap);
    let err_cap = unpack_nobc_fssm(&over_cap_dxil).expect_err("t1_cnt > 512 must fail");
    assert!(
        matches!(
            err_cap,
            ShaderBridgeError::Malformed("FSSM Table 1 entry count exceeds cap")
        ),
        "unexpected error for over-cap t1_cnt: {err_cap:?}"
    );

    // 4. 4x S_CODE_END signature with ud_off == code_end + t1_cnt * 20 and truncated
    //    Table 1 bytes fails explicitly instead of falling through to legacy ud_off parsing.
    let mut trunc =
        build_fssm_image_with_table1(&[S_ENDPGM], 2, &[[4, 0, 0, 0, 0]], None, None, None);
    let code_end = u32::from_le_bytes(trunc[0xE8..0xEC].try_into().unwrap());
    let t1_cnt = 2u32;
    let ud_off = code_end + t1_cnt * 20;
    trunc[0xF0..0xF4].copy_from_slice(&ud_off.to_le_bytes());
    trunc[0xF8..0xFC].copy_from_slice(&t1_cnt.to_le_bytes());
    let trunc_dxil = wrap_fssm_in_nobc_dxil(1, &trunc);
    let err_trunc = unpack_nobc_fssm(&trunc_dxil).expect_err("truncated Table 1 must fail");
    assert!(
        matches!(
            err_trunc,
            ShaderBridgeError::Malformed("FSSM Table 1 out of bounds")
        ),
        "unexpected error for truncated Table 1: {err_trunc:?}"
    );
}

#[test]
fn fragment_m0_other_and_sop_dst_diag_child_runner() {
    if std::env::var_os(FSSM_DIAG_CHILD_ENV).is_none() {
        return;
    }
    let ps_osg = build_sig1_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    let t1_records = [[1, 0, 2, 0, (0 << 8) | 12]];
    let mut isa = vec![
        s_mov_b32(124, 9),        // s_mov_b32 m0, s9 (uncovered s9)
        vop1(1, 2, 0xF2),         // v_mov_b32 v2, 1.0
        vop1(0x43, 4, 0x100 + 2), // v_movrels_b32 v4, v2 (non-v_interp m0 reader)
    ];
    isa.extend_from_slice(&exp_inst(0, 0x1, 4, 0, 0, 0, false, true, false));
    isa.push(S_ENDPGM);
    let dxil = wrap_fssm_in_nobc_dxil(
        0,
        &build_fssm_image_with_table1(&isa, 3, &t1_records, None, None, None),
    );
    let dxbc = build_dxbc_container(&[(b"OSG1", &ps_osg), (b"DXIL", &dxil)]);
    let c = parse_dxbc_container(&dxbc).unwrap();
    assert!(compile_nobc_fssm_to_spirv(&c, &dxil, ShaderStage::Fragment, None).is_err());
}

#[test]
fn fragment_m0_other_and_sop_dst_diag_reports_m0_owner_and_target() {
    let stderr = run_fssm_diag_child("fragment_m0_other_and_sop_dst_diag_child_runner", Some("1"));
    let sgpr_lines: Vec<&str> = stderr
        .lines()
        .filter(|l| l.starts_with("[nyxia-d3d12] fssm_sgpr_diag "))
        .collect();
    assert_eq!(sgpr_lines.len(), 1, "expected 1 diag line, got:\n{stderr}");
    let line = sgpr_lines[0];
    assert_diag_privacy_invariants(line, "[nyxia-d3d12] fssm_sgpr_diag ");
    assert!(
        line.contains("insts=[s_mov_b32(m0<-s9)] "),
        "missing s_mov_b32(m0<-s9) in diag line:\n{line}"
    );
    assert!(
        line.contains(" t1=[d(p=0,dw=2,s=12)]"),
        "missing d(p=0,dw=2,s=12) summary in diag line:\n{line}"
    );
    assert!(
        line.ends_with(" m0_other=v_movrels_b32"),
        "missing m0_other=v_movrels_b32 in diag line:\n{line}"
    );
}

// --- Issue #338: Fragment SV_Position, indirect PRIM_MASK copies, Wave32 lane-mask b64 ---

fn build_sig1_chunk_rw(elements: &[(&str, u32, u32, u32, u32, u8, u8)]) -> Vec<u8> {
    let stride = 32usize;
    let mut payload = vec![0u8; 8 + elements.len() * stride];
    payload[0..4].copy_from_slice(&(elements.len() as u32).to_le_bytes());
    payload[4..8].copy_from_slice(&8u32.to_le_bytes());
    for (i, &(name, sem_idx, sys_val, comp_ty, reg, mask, rw_mask)) in elements.iter().enumerate() {
        let name_off = payload.len() as u32;
        payload.extend_from_slice(name.as_bytes());
        payload.push(0);
        let base = 8 + i * stride;
        payload[base + 4..base + 8].copy_from_slice(&name_off.to_le_bytes());
        payload[base + 8..base + 12].copy_from_slice(&sem_idx.to_le_bytes());
        payload[base + 12..base + 16].copy_from_slice(&sys_val.to_le_bytes());
        payload[base + 16..base + 20].copy_from_slice(&comp_ty.to_le_bytes());
        payload[base + 20..base + 24].copy_from_slice(&reg.to_le_bytes());
        payload[base + 24] = mask & 0xF;
        payload[base + 25] = rw_mask & 0xF;
    }
    payload
}

fn has_builtin_decoration(words: &[u32], builtin: u32) -> bool {
    const OP_DECORATE: u16 = 71;
    const DEC_BUILTIN: u32 = 11;
    let mut i = 5usize;
    while i < words.len() {
        let op = (words[i] & 0xFFFF) as u16;
        let count = (words[i] >> 16) as usize;
        if count == 0 || i + count > words.len() {
            break;
        }
        if op == OP_DECORATE && count >= 4 && words[i + 2] == DEC_BUILTIN && words[i + 3] == builtin
        {
            return true;
        }
        i += count;
    }
    false
}

fn frag_coord_extract_indices(words: &[u32]) -> Vec<u32> {
    const OP_LOAD: u16 = 61;
    const OP_DECORATE: u16 = 71;
    const OP_COMPOSITE_EXTRACT: u16 = 81;
    const DEC_BUILTIN: u32 = 11;
    const BUILTIN_FRAG_COORD: u32 = 15;
    let mut frag_vars = std::collections::HashSet::new();
    let mut frag_loads = std::collections::HashSet::new();
    let mut indices = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let op = (words[i] & 0xFFFF) as u16;
        let count = (words[i] >> 16) as usize;
        if count == 0 || i + count > words.len() {
            break;
        }
        if op == OP_DECORATE
            && count >= 4
            && words[i + 2] == DEC_BUILTIN
            && words[i + 3] == BUILTIN_FRAG_COORD
        {
            frag_vars.insert(words[i + 1]);
        } else if op == OP_LOAD && count >= 4 && frag_vars.contains(&words[i + 3]) {
            frag_loads.insert(words[i + 2]);
        } else if op == OP_COMPOSITE_EXTRACT && count >= 5 && frag_loads.contains(&words[i + 3]) {
            indices.push(words[i + 4]);
        }
        i += count;
    }
    indices
}

fn compile_ps_with_isg(isg: &[u8], isa: &[u32]) -> Result<Vec<u32>, ShaderBridgeError> {
    let ps_osg = build_sig1_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    let dxil = build_dxil_with_fssm(0, isa, &[]);
    let dxbc = build_dxbc_container(&[(b"ISG1", isg), (b"OSG1", &ps_osg), (b"DXIL", &dxil)]);
    let c = parse_dxbc_container(&dxbc).expect("parse PS DXBC");
    compile_nobc_fssm_to_spirv(&c, &dxil, ShaderStage::Fragment, None)
}

#[test]
fn dxbc_signature_parses_read_write_mask_distinct_from_mask() {
    let isg1 = build_sig1_chunk_rw(&[("SV_Position", 0, 1, 3, 0, 0xF, 0x4)]);
    // Also construct a v0 ISGN chunk (24-byte stride).
    let mut isgn = vec![0u8; 8 + 24];
    isgn[0..4].copy_from_slice(&1u32.to_le_bytes());
    isgn[4..8].copy_from_slice(&8u32.to_le_bytes());
    let name_off = isgn.len() as u32;
    isgn.extend_from_slice(b"SV_Position\0");
    isgn[8..12].copy_from_slice(&name_off.to_le_bytes());
    isgn[16..20].copy_from_slice(&1u32.to_le_bytes()); // system_value_type
    isgn[20..24].copy_from_slice(&3u32.to_le_bytes()); // component_type
    isgn[28] = 0xF; // mask
    isgn[29] = 0x3; // read_write_mask

    let dxbc1 = build_dxbc_container(&[(b"ISG1", &isg1)]);
    let c1 = parse_dxbc_container(&dxbc1).expect("parse ISG1");
    assert_eq!(c1.inputs.len(), 1);
    assert_eq!(c1.inputs[0].mask, 0xF);
    assert_eq!(c1.inputs[0].read_write_mask, 0x4);

    let dxbc0 = build_dxbc_container(&[(b"ISGN", &isgn)]);
    let c0 = parse_dxbc_container(&dxbc0).expect("parse ISGN");
    assert_eq!(c0.inputs.len(), 1);
    assert_eq!(c0.inputs[0].mask, 0xF);
    assert_eq!(c0.inputs[0].read_write_mask, 0x3);
}

#[test]
fn fragment_sv_position_with_and_without_barycentrics_compiles_with_fragcoord() {
    const BUILTIN_FRAG_COORD: u32 = 15;

    // 1. Barycentrics (v0, v1) + SV_Position.xy (v2, v3) via rw_mask=0x3 and mask=0xF.
    for rw in [0x3u8, 0xFu8] {
        let isg = build_sig1_chunk_rw(&[
            ("TEXCOORD", 0, 0, 3, 0, 0x3, 0x3),
            ("SV_Position", 0, 1, 3, 1, 0xF, rw),
        ]);
        let mut isa = vec![
            vintrp(0, 4, 0, 0, 0), // v4 = attr0.x using v0 (i)
            vintrp(1, 4, 0, 0, 1), // v4 = attr0.x using v1 (j)
            vop1(1, 5, 0x100 + 2), // v5 = v2 (FragCoord.x)
            vop1(1, 6, 0x100 + 3), // v6 = v3 (FragCoord.y)
        ];
        isa.extend_from_slice(&exp_inst(0, 0x7, 4, 5, 6, 0, false, true, false));
        isa.push(S_ENDPGM);
        let spv = compile_ps_with_isg(&isg, &isa).expect("compile PS with bary + SV_Position.xy");
        assert_eq!(spv[0], SPIRV_MAGIC);
        assert!(
            has_builtin_decoration(&spv, BUILTIN_FRAG_COORD),
            "missing FragCoord builtin for rw=0x{rw:x}"
        );
        assert_eq!(
            validate_with_spirv_val(&spv),
            None,
            "bary + SV_Position.xy (rw=0x{rw:x}) spirv-val"
        );
    }

    // 2. Barycentrics (v0, v1) + SV_Position.xyz (v2, v3, v4) via rw_mask=0x7.
    let isg_xyz = build_sig1_chunk_rw(&[("SV_Position", 0, 1, 3, 0, 0xF, 0x7)]);
    let mut isa_xyz = vec![
        vintrp(0, 5, 0, 0, 0),
        vintrp(1, 5, 0, 0, 1),
        vop1(1, 6, 0x100 + 2),
        vop1(1, 7, 0x100 + 3),
        vop1(1, 8, 0x100 + 4),
    ];
    isa_xyz.extend_from_slice(&exp_inst(0, 0xF, 5, 6, 7, 8, false, true, false));
    isa_xyz.push(S_ENDPGM);
    let spv_xyz = compile_ps_with_isg(&isg_xyz, &isa_xyz).expect("compile SV_Position.xyz");
    assert!(has_builtin_decoration(&spv_xyz, BUILTIN_FRAG_COORD));
    let xyz_idx = frag_coord_extract_indices(&spv_xyz);
    assert!(xyz_idx.contains(&0), "expected FragCoord.x: {xyz_idx:?}");
    assert!(xyz_idx.contains(&1), "expected FragCoord.y: {xyz_idx:?}");
    assert!(xyz_idx.contains(&2), "expected FragCoord.z: {xyz_idx:?}");
    assert_eq!(
        validate_with_spirv_val(&spv_xyz),
        None,
        "SV_Position.xyz spirv-val"
    );

    // 3. SV_Position.z only (rw_mask=0x4, mask=0xF) maps v2 -> Position(2), not Position(0).
    let isg_z = build_sig1_chunk_rw(&[("SV_Position", 0, 1, 3, 0, 0xF, 0x4)]);
    let mut isa_z = vec![
        vintrp(0, 4, 0, 0, 0),
        vintrp(1, 4, 0, 0, 1),
        vop1(1, 5, 0x100 + 2),
    ];
    isa_z.extend_from_slice(&exp_inst(0, 0x3, 4, 5, 0, 0, false, true, false));
    isa_z.push(S_ENDPGM);
    let spv_z = compile_ps_with_isg(&isg_z, &isa_z).expect("compile SV_Position.z only");
    assert!(has_builtin_decoration(&spv_z, BUILTIN_FRAG_COORD));
    let z_idx = frag_coord_extract_indices(&spv_z);
    assert!(
        z_idx.contains(&2),
        "expected FragCoord.z extract (index 2): {z_idx:?}"
    );
    assert!(
        !z_idx.contains(&0),
        "must not map SV_Position.z to FragCoord.x (index 0): {z_idx:?}"
    );
    assert_eq!(
        validate_with_spirv_val(&spv_z),
        None,
        "SV_Position.z spirv-val"
    );

    // 4. No barycentrics: SV_Position.xy occupies v0, v1.
    let isg_no_bary = build_sig1_chunk_rw(&[("SV_Position", 0, 1, 3, 0, 0xF, 0x3)]);
    let mut isa_no_bary = vec![vop1(1, 4, 0x100), vop1(1, 5, 0x100 + 1)];
    isa_no_bary.extend_from_slice(&exp_inst(0, 0x3, 4, 5, 0, 0, false, true, false));
    isa_no_bary.push(S_ENDPGM);
    let spv_nb =
        compile_ps_with_isg(&isg_no_bary, &isa_no_bary).expect("compile no-bary SV_Position.xy");
    assert!(has_builtin_decoration(&spv_nb, BUILTIN_FRAG_COORD));
    assert_eq!(
        validate_with_spirv_val(&spv_nb),
        None,
        "no-bary SV_Position.xy spirv-val"
    );
}

#[test]
fn fragment_sv_position_fails_closed_for_missing_unsupported_or_unmapped() {
    // 1. Reading v2, v3 without SV_Position in ISG1.
    let isg_none = build_sig1_chunk_rw(&[("TEXCOORD", 0, 0, 3, 0, 0x3, 0x3)]);
    let mut isa_v2_v3 = vec![
        vintrp(0, 4, 0, 0, 0),
        vintrp(1, 4, 0, 0, 1),
        vop1(1, 5, 0x100 + 2),
        vop1(1, 6, 0x100 + 3),
    ];
    isa_v2_v3.extend_from_slice(&exp_inst(0, 0x7, 4, 5, 6, 0, false, true, false));
    isa_v2_v3.push(S_ENDPGM);
    assert!(matches!(
        compile_ps_with_isg(&isg_none, &isa_v2_v3),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM fragment VGPR input mapping unavailable"
        ))
    ));

    // 2. SV_IsFrontFace is supported; genuinely unsupported fragment system values fail closed.
    let isg_ff = build_sig1_chunk_rw(&[("SV_IsFrontFace", 0, 9u32, 1, 0, 0x1, 0x1)]);
    let mut isa_ff = vec![vop1(1, 4, 0x100 + 2)];
    isa_ff.extend_from_slice(&exp_inst(0, 0x1, 4, 0, 0, 0, false, true, false));
    isa_ff.push(S_ENDPGM);
    assert!(
        compile_ps_with_isg(&isg_ff, &isa_ff).is_ok(),
        "SV_IsFrontFace should map to Input::FrontFace and compile"
    );

    for (name, sv) in [("SV_SampleIndex", 10u32), ("SV_Coverage", 14u32)] {
        let isg_sv = build_sig1_chunk_rw(&[(name, 0, sv, 1, 0, 0x1, 0x1)]);
        let mut isa_sv = vec![vop1(1, 4, 0x100 + 2)];
        isa_sv.extend_from_slice(&exp_inst(0, 0x1, 4, 0, 0, 0, false, true, false));
        isa_sv.push(S_ENDPGM);
        assert!(
            matches!(
                compile_ps_with_isg(&isg_sv, &isa_sv),
                Err(ShaderBridgeError::Unsupported(
                    "NOBC FSSM fragment system value input unsupported"
                ))
            ),
            "expected fail-closed for {name}"
        );
    }

    // 3. Reading beyond declared mask (or beyond rw_mask when mask stops there) fails closed.
    let isg_xy_strict = build_sig1_chunk_rw(&[("SV_Position", 0, 1, 3, 0, 0x3, 0x3)]);
    let mut isa_v4 = vec![
        vintrp(0, 5, 0, 0, 0),
        vintrp(1, 5, 0, 0, 1),
        vop1(1, 6, 0x100 + 4),
    ];
    isa_v4.extend_from_slice(&exp_inst(0, 0x3, 5, 6, 0, 0, false, true, false));
    isa_v4.push(S_ENDPGM);
    assert!(matches!(
        compile_ps_with_isg(&isg_xy_strict, &isa_v4),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM fragment VGPR input mapping unavailable"
        ))
    ));

    // Reading v6 when SV_Position mask=0xF (covers at most v2..v5) also fails closed.
    let isg_xy = build_sig1_chunk_rw(&[("SV_Position", 0, 1, 3, 0, 0xF, 0x3)]);
    let mut isa_v6 = vec![
        vintrp(0, 5, 0, 0, 0),
        vintrp(1, 5, 0, 0, 1),
        vop1(1, 6, 0x100 + 6),
    ];
    isa_v6.extend_from_slice(&exp_inst(0, 0x3, 5, 6, 0, 0, false, true, false));
    isa_v6.push(S_ENDPGM);
    assert!(matches!(
        compile_ps_with_isg(&isg_xy, &isa_v6),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM fragment VGPR input mapping unavailable"
        ))
    ));

    // 4. Duplicate SV_Position entries fail closed.
    let isg_dup = build_sig1_chunk_rw(&[
        ("SV_Position", 0, 1, 3, 0, 0xF, 0x3),
        ("SV_Position", 1, 1, 3, 1, 0xF, 0x3),
    ]);
    assert!(matches!(
        compile_ps_with_isg(&isg_dup, &isa_v2_v3),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM fragment duplicate SV_Position input"
        ))
    ));
}

#[test]
fn fragment_indirect_prim_mask_copy_compiles_and_reused_copy_fails_closed() {
    let ps_isg = build_sig1_chunk_rw(&[("TEXCOORD", 0, 0, 3, 0, 0x3, 0x3)]);
    let ps_osg = build_sig1_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);

    // 1-hop: s_mov_b32 s2, s11 ; s_mov_b32 m0, s2 ; v_interp_p1/p2
    let mut isa_1hop = vec![
        s_mov_b32(2, 11),
        s_mov_b32(124, 2),
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
    ];
    isa_1hop.extend_from_slice(&exp_inst(0, 0x1, 2, 0, 0, 0, false, true, false));
    isa_1hop.push(S_ENDPGM);
    let spv_1hop = compile_ps_with_isg(&ps_isg, &isa_1hop).expect("compile 1-hop PRIM_MASK copy");
    assert_eq!(spv_1hop[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&spv_1hop),
        None,
        "1-hop PRIM_MASK copy spirv-val"
    );

    // 2-hop: s_mov_b32 s2, s11 ; s_mov_b32 s3, s2 ; s_mov_b32 m0, s3 ; v_interp_p1/p2
    let mut isa_2hop = vec![
        s_mov_b32(2, 11),
        s_mov_b32(3, 2),
        s_mov_b32(124, 3),
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
    ];
    isa_2hop.extend_from_slice(&exp_inst(0, 0x1, 2, 0, 0, 0, false, true, false));
    isa_2hop.push(S_ENDPGM);
    let spv_2hop = compile_ps_with_isg(&ps_isg, &isa_2hop).expect("compile 2-hop PRIM_MASK copy");
    assert_eq!(spv_2hop[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&spv_2hop),
        None,
        "2-hop PRIM_MASK copy spirv-val"
    );

    // Negative: s_mov_b32 s2, s11 where s2 is ALSO read by s_add_u32 s4, s2, 1.
    let mut isa_reused = vec![
        s_mov_b32(2, 11),
        sop2(0, 4, 2, 0x81), // s_add_u32 s4, s2, 1
        s_mov_b32(124, 2),
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vop1(1, 3, 4),
    ];
    isa_reused.extend_from_slice(&exp_inst(0, 0x3, 2, 3, 0, 0, false, true, false));
    isa_reused.push(S_ENDPGM);
    let t1_records = [[0, 0, 1, 0, 0]]; // covers s0 only, leaving s11 uncovered
    let dxil_reused = wrap_fssm_in_nobc_dxil(
        0,
        &build_fssm_image_with_table1(&isa_reused, 3, &t1_records, None, None, None),
    );
    let dxbc_reused = build_dxbc_container(&[
        (b"ISG1", &ps_isg),
        (b"OSG1", &ps_osg),
        (b"DXIL", &dxil_reused),
    ]);
    let c_reused = parse_dxbc_container(&dxbc_reused).unwrap();
    let err = compile_nobc_fssm_to_spirv(&c_reused, &dxil_reused, ShaderStage::Fragment, None)
        .expect_err("reused indirect PRIM_MASK temp must fail closed");
    assert!(
        matches!(
            err,
            ShaderBridgeError::Unsupported(
                "NOBC FSSM user SGPR binding layout unavailable: uncovered SGPR read"
            )
        ),
        "unexpected error for reused indirect copy: {err:?}"
    );

    // Multi-use in same block: s2 copied once from s11 and loaded into m0 twice
    // now compiles cleanly under dead-m0-only copy-chain elision.
    let mut isa_dup_m0 = vec![
        s_mov_b32(2, 11),
        s_mov_b32(124, 2),
        s_mov_b32(124, 2),
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
    ];
    isa_dup_m0.extend_from_slice(&exp_inst(0, 0x1, 2, 0, 0, 0, false, true, false));
    isa_dup_m0.push(S_ENDPGM);
    let dxil_dup = wrap_fssm_in_nobc_dxil(
        0,
        &build_fssm_image_with_table1(&isa_dup_m0, 3, &t1_records, None, None, None),
    );
    let dxbc_dup =
        build_dxbc_container(&[(b"ISG1", &ps_isg), (b"OSG1", &ps_osg), (b"DXIL", &dxil_dup)]);
    let c_dup = parse_dxbc_container(&dxbc_dup).unwrap();
    let spv_dup = compile_nobc_fssm_to_spirv(&c_dup, &dxil_dup, ShaderStage::Fragment, None)
        .expect("multi-use PRIM_MASK copy feeding only m0 must compile");
    assert_eq!(spv_dup[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&spv_dup),
        None,
        "multi-use same-block PRIM_MASK copy spirv-val"
    );
}

#[test]
fn wave32_lane_mask_b64_ignores_dead_high_half_and_fails_closed_otherwise() {
    let ps_isg = build_sig1_chunk_rw(&[("TEXCOORD", 0, 0, 3, 0, 0x3, 0x3)]);
    let ps_osg = build_sig1_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    let v_cndmask = |vdst: u32, src0: u32, vsrc1: u32| -> u32 {
        0x0200_0000 | (vdst << 17) | (vsrc1 << 9) | src0
    };

    // Positive: s0 written locally as a Wave32 lane mask, s1 never written,
    // s_and_b64 vcc, s[0:1], exec.
    let mut isa_ok = vec![
        0xBE80_3C7E, // s_and_saveexec_b32 s0, exec_lo (local Bool write; s1 unwritten)
        sop2(0x0F, 106, 0, 126), // s_and_b64 vcc, s[0:1], exec
        vop1(1, 2, 0x80), // v_mov_b32 v2, 0.0
        vop1(1, 3, 0xF2), // v_mov_b32 v3, 1.0
        v_cndmask(4, 0x100 + 2, 3), // v_cndmask_b32 v4, v2, v3, vcc
    ];
    isa_ok.extend_from_slice(&exp_inst(0, 0x1, 4, 0, 0, 0, false, true, false));
    isa_ok.push(S_ENDPGM);
    let spv_ok = compile_ps_with_isg(&ps_isg, &isa_ok)
        .expect("compile Wave32 s_and_b64 vcc, s[0:1], exec with local s0");
    assert_eq!(spv_ok[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&spv_ok),
        None,
        "Wave32 s_and_b64 vcc spirv-val"
    );

    // Negative 1: non-mask GP-pair destination s_and_b64 s[4:5], s[0:1], s[2:3]
    // with U32 inputs (s0 = -1, s2 = -1). `collect_real_source_reads` skips the
    // unwritten upper halves only under the Wave32 lane-mask rule; `gfx10-spv`
    // still fails closed when it has to emit a 64-bit op on unbound SGPRs.
    let mut isa_non_mask_dst = vec![
        s_mov_b32(0, 0xC1),
        s_mov_b32(2, 0xC1),
        sop2(0x0F, 4, 0, 2), // s_and_b64 s[4:5], s[0:1], s[2:3]
        vop1(1, 2, 4),
    ];
    isa_non_mask_dst.extend_from_slice(&exp_inst(0, 0x1, 2, 0, 0, 0, false, true, false));
    isa_non_mask_dst.push(S_ENDPGM);
    let t1_records = [[0, 0, 1, 0, 8]]; // covers s8 only
    let dxil_nm = wrap_fssm_in_nobc_dxil(
        0,
        &build_fssm_image_with_table1(&isa_non_mask_dst, 3, &t1_records, None, None, None),
    );
    let dxbc_nm =
        build_dxbc_container(&[(b"ISG1", &ps_isg), (b"OSG1", &ps_osg), (b"DXIL", &dxil_nm)]);
    let c_nm = parse_dxbc_container(&dxbc_nm).unwrap();
    let nm_err = compile_nobc_fssm_to_spirv(&c_nm, &dxil_nm, ShaderStage::Fragment, None)
        .expect_err("s_and_b64 s[4:5], s[0:1], s[2:3] with unbound s1/s3 must fail closed");
    assert!(
        matches!(nm_err, ShaderBridgeError::Gfx10Spv(_)),
        "expected gfx10-spv fail-closed error for s_and_b64 s[4:5], s[0:1], s[2:3]: {nm_err:?}"
    );

    // Negative 2: s_and_b64 vcc, s[0:1], exec where s0 IS an uncovered entry SGPR.
    let mut isa_entry_s0 = vec![
        sop2(0x0F, 106, 0, 126),
        vop1(1, 2, 0x80),
        vop1(1, 3, 0xF2),
        v_cndmask(4, 0x100 + 2, 3),
    ];
    isa_entry_s0.extend_from_slice(&exp_inst(0, 0x1, 4, 0, 0, 0, false, true, false));
    isa_entry_s0.push(S_ENDPGM);
    let dxil_es0 = wrap_fssm_in_nobc_dxil(
        0,
        &build_fssm_image_with_table1(&isa_entry_s0, 3, &t1_records, None, None, None),
    );
    let dxbc_es0 =
        build_dxbc_container(&[(b"ISG1", &ps_isg), (b"OSG1", &ps_osg), (b"DXIL", &dxil_es0)]);
    let c_es0 = parse_dxbc_container(&dxbc_es0).unwrap();
    assert!(matches!(
        compile_nobc_fssm_to_spirv(&c_es0, &dxil_es0, ShaderStage::Fragment, None),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM user SGPR binding layout unavailable: uncovered SGPR read"
        ))
    ));
}

// --- Issue #342: Multi-use PRIM_MASK copy chains, GP-pair Wave32 masks, unread fragment SV ---

#[test]
fn fragment_multi_use_prim_mask_copy_across_blocks_compiles_and_validates() {
    let ps_isg = build_sig1_chunk_rw(&[("TEXCOORD", 0, 0, 3, 0, 0x3, 0x3)]);
    let ps_osg = build_sig1_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    let t1_records = [[0, 0, 1, 0, 0]]; // covers s0 only; s9 (PRIM_MASK) is uncovered

    // B0: s_mov_b32 s2, s9 ; s_cbranch_execz +4 (-> B2)
    // B1: s_mov_b32 m0, s2 ; v_interp_p1_f32 v2, v0, attr0.x ; v_interp_p2_f32 v2, v1, attr0.x ; s_branch +3 (-> B3)
    // B2: s_mov_b32 m0, s2 ; v_interp_p1_f32 v2, v0, attr0.y ; v_interp_p2_f32 v2, v1, attr0.y
    // B3: exp mrt0 v2 ; s_endpgm
    let mut isa = vec![
        s_mov_b32(2, 9),       // [0] save PRIM_MASK s9 -> s2
        0xBF88_0004,           // [1] s_cbranch_execz +4 -> [6]
        s_mov_b32(124, 2),     // [2] B1: s_mov_b32 m0, s2
        vintrp(0, 2, 0, 0, 0), // [3]
        vintrp(1, 2, 0, 0, 1), // [4]
        0xBF82_0003,           // [5] s_branch +3 -> [9]
        s_mov_b32(124, 2),     // [6] B2: s_mov_b32 m0, s2
        vintrp(0, 2, 0, 1, 0), // [7]
        vintrp(1, 2, 0, 1, 1), // [8]
    ];
    isa.extend_from_slice(&exp_inst(0, 0x1, 2, 0, 0, 0, false, true, false)); // [9..=10]
    isa.push(S_ENDPGM);
    let dxil = wrap_fssm_in_nobc_dxil(
        0,
        &build_fssm_image_with_table1(&isa, 3, &t1_records, None, None, None),
    );
    let dxbc = build_dxbc_container(&[(b"ISG1", &ps_isg), (b"OSG1", &ps_osg), (b"DXIL", &dxil)]);
    let c = parse_dxbc_container(&dxbc).unwrap();
    let spv = compile_nobc_fssm_to_spirv(&c, &dxil, ShaderStage::Fragment, None)
        .expect("multi-block multi-use PRIM_MASK copy compiles");
    assert_eq!(spv[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&spv),
        None,
        "multi-block multi-use PRIM_MASK spirv-val"
    );
}

#[test]
fn fragment_prim_mask_non_m0_consumer_diag_child_runner() {
    if std::env::var_os(FSSM_DIAG_CHILD_ENV).is_none() {
        return;
    }
    let ps_isg = build_sig1_chunk_rw(&[("TEXCOORD", 0, 0, 3, 0, 0x3, 0x3)]);
    let ps_osg = build_sig1_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    let t1_records = [[0, 0, 1, 0, 0]]; // covers s0 only; s9 uncovered
    let mut isa = vec![
        s_mov_b32(2, 9),
        s_mov_b32(124, 2),
        sop2(0, 3, 2, 0x81), // s_add_u32 s3, s2, 1
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vop1(1, 3, 3),
    ];
    isa.extend_from_slice(&exp_inst(0, 0x3, 2, 3, 0, 0, false, true, false));
    isa.push(S_ENDPGM);
    let dxil = wrap_fssm_in_nobc_dxil(
        0,
        &build_fssm_image_with_table1(&isa, 3, &t1_records, None, None, None),
    );
    let dxbc = build_dxbc_container(&[(b"ISG1", &ps_isg), (b"OSG1", &ps_osg), (b"DXIL", &dxil)]);
    let c = parse_dxbc_container(&dxbc).unwrap();
    let err = compile_nobc_fssm_to_spirv(&c, &dxil, ShaderStage::Fragment, None)
        .expect_err("reused s2 must fail closed");
    assert!(matches!(
        err,
        ShaderBridgeError::Unsupported(
            "NOBC FSSM user SGPR binding layout unavailable: uncovered SGPR read"
        )
    ));
}

#[test]
fn fragment_prim_mask_non_m0_consumer_fails_closed_with_prim_skip_diag() {
    let stderr = run_fssm_diag_child(
        "fragment_prim_mask_non_m0_consumer_diag_child_runner",
        Some("1"),
    );
    let sgpr_lines: Vec<&str> = stderr
        .lines()
        .filter(|l| l.starts_with("[nyxia-d3d12] fssm_sgpr_diag "))
        .collect();
    assert_eq!(sgpr_lines.len(), 1, "expected 1 diag line, got:\n{stderr}");
    let line = sgpr_lines[0];
    assert_diag_privacy_invariants(line, "[nyxia-d3d12] fssm_sgpr_diag ");
    assert!(
        line.contains("prim_skip=non_m0_consumer(s_add_u32)"),
        "missing prim_skip=non_m0_consumer(s_add_u32) in diag line:\n{line}"
    );
}

#[test]
fn wave32_gp_pair_lane_mask_b64_compiles_and_live_scc_fails_closed() {
    let ps_isg = build_sig1_chunk_rw(&[("TEXCOORD", 0, 0, 3, 0, 0x3, 0x3)]);
    let ps_osg = build_sig1_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    let v_cndmask = |vdst: u32, src0: u32, vsrc1: u32| -> u32 {
        0x0200_0000 | (vdst << 17) | (vsrc1 << 9) | src0
    };

    // Positive: s0 defined locally, s1 unwritten, s_andn2_b64 s[0:1], exec, s[0:1]
    // followed by s_and_b64 vcc, s[0:1], exec with dead scc.
    let mut isa_ok = vec![
        0xBE80_3C7E,             // s_and_saveexec_b32 s0, exec_lo (local Bool; s1 unwritten)
        sop2(0x13, 0, 126, 0),   // s_andn2_b64 s[0:1], exec, s[0:1] (scc dead)
        sop2(0x0F, 106, 0, 126), // s_and_b64 vcc, s[0:1], exec (scc dead)
        vop1(1, 2, 0x80),
        vop1(1, 3, 0xF2),
        v_cndmask(4, 0x100 + 2, 3),
    ];
    isa_ok.extend_from_slice(&exp_inst(0, 0x1, 4, 0, 0, 0, false, true, false));
    isa_ok.push(S_ENDPGM);
    let spv_ok = compile_ps_with_isg(&ps_isg, &isa_ok)
        .expect("Wave32 GP-pair s_andn2_b64 + s_and_b64 vcc with dead scc compiles");
    assert_eq!(spv_ok[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&spv_ok),
        None,
        "Wave32 GP-pair s_andn2_b64 spirv-val"
    );

    // Negative: s_and_b64 vcc, s[0:1], exec where scc IS live (s_cbranch_scc1).
    let mut isa_live_scc = vec![
        0xBE80_3C7E,             // s_and_saveexec_b32 s0, exec_lo (s1 unwritten)
        sop2(0x0F, 106, 0, 126), // s_and_b64 vcc, s[0:1], exec (scc LIVE!)
        0xBF85_0001,             // s_cbranch_scc1 +1
        vop1(1, 4, 0x80),
        vop1(1, 4, 0xF2),
    ];
    isa_live_scc.extend_from_slice(&exp_inst(0, 0x1, 4, 0, 0, 0, false, true, false));
    isa_live_scc.push(S_ENDPGM);
    let t1_records = [[0, 0, 1, 0, 8]]; // covers s8 only, leaving s1 uncovered
    let dxil_live = wrap_fssm_in_nobc_dxil(
        0,
        &build_fssm_image_with_table1(&isa_live_scc, 3, &t1_records, None, None, None),
    );
    let dxbc_live = build_dxbc_container(&[
        (b"ISG1", &ps_isg),
        (b"OSG1", &ps_osg),
        (b"DXIL", &dxil_live),
    ]);
    let c_live = parse_dxbc_container(&dxbc_live).unwrap();
    assert!(matches!(
        compile_nobc_fssm_to_spirv(&c_live, &dxil_live, ShaderStage::Fragment, None),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM user SGPR binding layout unavailable: uncovered SGPR read"
        ))
    ));
}

#[test]
fn fragment_unread_sv_is_front_face_with_sv_position_compiles() {
    const BUILTIN_FRAG_COORD: u32 = 15;
    let isg = build_sig1_chunk_rw(&[
        ("SV_Position", 0, 1, 3, 0, 0xF, 0x3),
        ("SV_IsFrontFace", 0, 9, 1, 1, 0x1, 0x0),
    ]);
    let mut isa = vec![
        vintrp(0, 4, 0, 0, 0),
        vintrp(1, 4, 0, 0, 1),
        vop1(1, 5, 0x100 + 2),
        vop1(1, 6, 0x100 + 3),
    ];
    isa.extend_from_slice(&exp_inst(0, 0x7, 4, 5, 6, 0, false, true, false));
    isa.push(S_ENDPGM);
    let spv = compile_ps_with_isg(&isg, &isa)
        .expect("fragment with SV_Position (rw=0x3) and unread SV_IsFrontFace (rw=0x0) compiles");
    assert_eq!(spv[0], SPIRV_MAGIC);
    assert!(has_builtin_decoration(&spv, BUILTIN_FRAG_COORD));
    assert_eq!(
        validate_with_spirv_val(&spv),
        None,
        "unread SV_IsFrontFace spirv-val"
    );
}

#[test]
fn wave32_gp_pair_b64_keeps_bound_high_half_sgprs() {
    let ps_isg = build_sig1_chunk_rw(&[("TEXCOORD", 0, 0, 3, 0, 0x3, 0x3)]);
    let ps_osg = build_sig1_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    // Genuine 64-bit GP-pair op: s0/s2 defined locally, s1/s3 bound in table1.
    // Both halves of s[4:5] are exported so s1 and s3 MUST stay in real_sgpr_reads.
    let mut isa = vec![
        s_mov_b32(0, 0xC1),  // s_mov_b32 s0, -1 (local)
        s_mov_b32(2, 0xC1),  // s_mov_b32 s2, -1 (local)
        sop2(0x0F, 4, 0, 2), // s_and_b64 s[4:5], s[0:1], s[2:3] (scc dead)
        vop1(1, 2, 4),       // v_mov_b32 v2, s4
        vop1(1, 3, 5),       // v_mov_b32 v3, s5
    ];
    isa.extend_from_slice(&exp_inst(0, 0x3, 2, 3, 0, 0, false, true, false));
    isa.push(S_ENDPGM);
    // Cover s1 and s3 specifically (leaving s0 and s2 uncovered to confirm they are local).
    let t1_records = [
        [0, 0, 1, 0, 1], // param 0, dword 0 -> s1
        [0, 1, 1, 0, 3], // param 0, dword 1 -> s3
    ];
    let dxil = wrap_fssm_in_nobc_dxil(
        0,
        &build_fssm_image_with_table1(&isa, 3, &t1_records, None, None, None),
    );
    let dxbc = build_dxbc_container(&[(b"ISG1", &ps_isg), (b"OSG1", &ps_osg), (b"DXIL", &dxil)]);
    let c = parse_dxbc_container(&dxbc).unwrap();
    let spv = compile_nobc_fssm_to_spirv(&c, &dxil, ShaderStage::Fragment, None)
        .expect("Wave32 GP-pair s_and_b64 with bound s1/s3 must retain and bind high halves");
    assert_eq!(spv[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&spv),
        None,
        "Wave32 GP-pair s_and_b64 bound s1/s3 spirv-val"
    );
}

const fn ds_read_b32(vdst: u32, addr: u32) -> [u32; 2] {
    [0xD8D8_0000, (vdst << 24) | addr]
}

#[test]
fn format_fssm_compute_hdr_diag_includes_hdr_nz_table1_and_cs_io() {
    let code_off = 0x100usize;
    let mut isa_words = vec![
        sop2(0, 4, 0, 1),            // s_add_u32 s4, s0, s1 (reads s0, s1)
        vop2(0x25, 3, 1, 0x100 + 2), // v_add_nc_u32 v3, v2, v1 (reads v1, v2)
    ];
    isa_words.extend_from_slice(&ds_read_b32(4, 0)); // ds_read_b32 v4, v0 (reads v0 + LDS)
    isa_words.push(S_ENDPGM);
    let isa_bytes = words_to_bytes(&isa_words);
    let code_end = code_off + isa_bytes.len();
    let mut raw = vec![0u8; code_end];
    raw[0x00..0x04].copy_from_slice(&FSSM_MAGIC);
    raw[0x04..0x08].copy_from_slice(&FSSM_VERSION.to_le_bytes());
    // Sentinel before 0x10 must never appear in hdr_nz.
    raw[0x0C..0x10].copy_from_slice(&0xABCD_EF01u32.to_le_bytes());
    raw[0x10..0x14].copy_from_slice(&0x0000_0007u32.to_le_bytes());
    raw[0x2C..0x30].copy_from_slice(&0x0000_0040u32.to_le_bytes());
    raw[0xB8..0xBC].copy_from_slice(&0x0000_0008u32.to_le_bytes());
    raw[0xBC..0xC0].copy_from_slice(&0x0000_0100u32.to_le_bytes());
    raw[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
    raw[0xC8..0xCC].copy_from_slice(&(isa_bytes.len() as u32).to_le_bytes());
    raw[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
    raw[0xF0..0xF4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    raw[code_off..code_end].copy_from_slice(&isa_bytes);

    let hdr = FssmDiagHeader::from_raw(&raw, 7, code_off, code_end);
    let table1 = [
        FssmTable1Entry::Constants {
            root_dword_offset: 0,
            dword_count: 4,
            param_index: 0,
            sgpr_start: 0,
        },
        FssmTable1Entry::Descriptor {
            root_dword_offset: 0,
            dword_count: 2,
            param_index: 1,
            sgpr_start: 4,
        },
    ];
    let line = format_fssm_compute_hdr_diag(
        "NOBC FSSM stage requires unavailable metadata",
        hdr,
        &raw,
        &table1,
        &isa_bytes,
        &[],
        None,
    );
    assert_diag_privacy_invariants(&line, "[nyxia-d3d12] fssm_hdr_diag ");
    assert!(line.contains("stage=compute "));
    assert!(
        line.contains("hdr_nz=[0x10:0x00000007,0x2c:0x00000040,0xb8:0x00000008,0xbc:0x00000100]"),
        "unexpected hdr_nz: {line}"
    );
    assert!(
        line.contains("hdr_04_10=[0x00000101,0x00000000,0xabcdef01]"),
        "unexpected hdr_04_10: {line}"
    );
    assert!(
        line.contains("hdr_130_140=[]"),
        "unexpected hdr_130_140: {line}"
    );
    assert!(
        line.contains(&format!("raw_len=0x{:x}", raw.len())),
        "unexpected raw_len: {line}"
    );
    assert!(
        line.contains("tail_after_ud=[]"),
        "unexpected tail_after_ud: {line}"
    );
    assert!(
        line.contains(&format!(
            "preamble={{len_ok=false,hdr_match=false,tag4_match=false,tag7_match=false,stripped=false,isa_len=0x{:x}}}",
            isa_bytes.len()
        )),
        "unexpected preamble: {line}"
    );
    assert!(
        line.contains("code_head=[s_add_u32@0x0,v_add_nc_u32@0x4,ds_read_b32@0x8,s_endpgm@0x10]"),
        "unexpected mnemonic code_head: {line}"
    );
    assert!(
        !line.contains("cs_io_post_preamble="),
        "non-preamble compute shader should omit cs_io_post_preamble: {line}"
    );
    assert!(
        !line.contains("0xabcdef01,"),
        "word before 0x10 leaked into hdr_nz: {line}"
    );
    assert!(
        line.contains("t1=[c(p=0,dw=4,off=0,s=0),d(p=1,dw=2,s=4)]"),
        "unexpected t1: {line}"
    );
    assert!(
        line.contains("cs_io={w32=ok(vgprs=[v0,v1,v2],sgprs=[s0,s1],lds=true)}"),
        "unexpected cs_io: {line}"
    );

    // Non-LDS compute shader with empty Table 1 omits t1=[...] and reports lds=false.
    let simple_isa = words_to_bytes(&[vop2(0x25, 3, 1, 0x100), S_ENDPGM]);
    let simple_line = format_fssm_compute_hdr_diag(
        "NOBC FSSM stage requires unavailable metadata",
        hdr,
        &raw,
        &[],
        &simple_isa,
        &[],
        None,
    );
    assert_diag_privacy_invariants(&simple_line, "[nyxia-d3d12] fssm_hdr_diag ");
    assert!(
        !simple_line.contains(" t1=["),
        "empty t1 should be omitted: {simple_line}"
    );
    assert!(
        simple_line.contains("cs_io={w32=ok(vgprs=[v0,v1],sgprs=[],lds=false)}"),
        "unexpected simple cs_io: {simple_line}"
    );
    assert!(
        simple_line.contains("code_head=[v_add_nc_u32@0x0,s_endpgm@0x4]"),
        "expected mnemonic code_head: {simple_line}"
    );
    assert!(
        !simple_line.contains("isa_head=["),
        "raw isa_head must never be emitted: {simple_line}"
    );

    // Truncated/invalid ISA reports a sanitized decode_err without panicking or leaking raw words.
    let bad_isa_line = format_fssm_compute_hdr_diag(
        "NOBC FSSM stage requires unavailable metadata",
        hdr,
        &raw,
        &[],
        &[0xBA, 0x55, 0x1A],
        &[],
        None,
    );
    assert_diag_privacy_invariants(&bad_isa_line, "[nyxia-d3d12] fssm_hdr_diag ");
    let dec_start = bad_isa_line
        .find("cs_io={decode_err(")
        .expect("decode_err prefix");
    let dec_err_start = dec_start + "cs_io={decode_err(".len();
    let dec_err_end = bad_isa_line[dec_err_start..]
        .find(")}")
        .expect("decode_err close")
        + dec_err_start;
    let dec_err = &bad_isa_line[dec_err_start..dec_err_end];
    assert!(
        !dec_err.is_empty() && dec_err.len() <= 64,
        "unexpected decode_err length: {dec_err:?}"
    );
    assert!(
        !bad_isa_line.contains("ba551a"),
        "raw ISA bytes leaked: {bad_isa_line}"
    );

    // Validly decoded ISA using an IR-unsupported instruction fails both Wave32 and Wave64.
    let bad_ir_isa = words_to_bytes(&[0xBE80_2E01, S_ENDPGM]); // s_movrels_b32 s0, s1 ; s_endpgm
    let ir_err_line = format_fssm_compute_hdr_diag(
        "NOBC FSSM stage requires unavailable metadata",
        hdr,
        &raw,
        &[],
        &bad_ir_isa,
        &[],
        None,
    );
    assert_diag_privacy_invariants(&ir_err_line, "[nyxia-d3d12] fssm_hdr_diag ");
    assert!(
        ir_err_line.contains(
            "cs_io={w32=err(GFX10 code at 0x0: s_movrels_b32 is not supported),w64=err(GFX10 code at 0x0: s_movrels_b32 is not supported),first_op=s_movrels_b32@0x0}"
        ),
        "expected w32 and w64 ir errors with mnemonic-only first_op: {ir_err_line}"
    );
    assert!(
        !ir_err_line.contains("0xbe802e01"),
        "raw opcode dword must never leak into first_op: {ir_err_line}"
    );
}

#[test]
fn format_fssm_compute_hdr_diag_excludes_isa_and_caps_hdr_nz() {
    // 1. code_off inside 0x10..0xC0 strictly excludes ISA bytes at/after code_off.
    let code_off = 0x40usize;
    let code_end = 0x44usize;
    let mut overlap_raw = vec![0u8; 0x100];
    overlap_raw[0x10..0x14].copy_from_slice(&0x0000_0001u32.to_le_bytes());
    overlap_raw[0x3C..0x40].copy_from_slice(&0x0000_0002u32.to_le_bytes());
    overlap_raw[code_off..code_end].copy_from_slice(&0xBADC_0DE5u32.to_le_bytes());
    overlap_raw[0x44..0x48].copy_from_slice(&0xBADC_0DE6u32.to_le_bytes());
    let overlap_hdr = FssmDiagHeader::from_raw(&overlap_raw, 1, code_off, code_end);
    let overlap_line = format_fssm_compute_hdr_diag(
        "NOBC FSSM stage requires unavailable metadata",
        overlap_hdr,
        &overlap_raw,
        &[],
        &S_ENDPGM.to_le_bytes(),
        &[],
        None,
    );
    assert_diag_privacy_invariants(&overlap_line, "[nyxia-d3d12] fssm_hdr_diag ");
    assert!(
        overlap_line.contains("hdr_nz=[0x10:0x00000001,0x3c:0x00000002] "),
        "unexpected overlap hdr_nz: {overlap_line}"
    );
    assert!(
        !overlap_line.contains("0xbadc0de5") && !overlap_line.contains("0xbadc0de6"),
        "ISA bytes leaked into compute hdr diag: {overlap_line}"
    );

    // 2. All 44 dwords in 0x10..0xC0 non-zero -> capped at 32 entries with ,+12 suffix.
    let full_code_off = 0x100usize;
    let full_isa = S_ENDPGM.to_le_bytes();
    let full_code_end = full_code_off + full_isa.len();
    let mut full_raw = vec![0u8; full_code_end];
    for off in (0x10usize..0xC0).step_by(4) {
        full_raw[off..off + 4].copy_from_slice(&(0x1000 + off as u32).to_le_bytes());
    }
    full_raw[0xC0..0xC4].copy_from_slice(&(full_code_off as u32).to_le_bytes());
    full_raw[0xC8..0xCC].copy_from_slice(&(full_isa.len() as u32).to_le_bytes());
    full_raw[0xE8..0xEC].copy_from_slice(&(full_code_end as u32).to_le_bytes());
    full_raw[0xF0..0xF4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    full_raw[full_code_off..full_code_end].copy_from_slice(&full_isa);
    let full_hdr = FssmDiagHeader::from_raw(&full_raw, 1, full_code_off, full_code_end);
    let full_line = format_fssm_compute_hdr_diag(
        "NOBC FSSM stage requires unavailable metadata",
        full_hdr,
        &full_raw,
        &[],
        &full_isa,
        &[],
        None,
    );
    assert_diag_privacy_invariants(&full_line, "[nyxia-d3d12] fssm_hdr_diag ");
    let nz_start = full_line.find("hdr_nz=[").expect("hdr_nz") + "hdr_nz=[".len();
    let nz_end = full_line[nz_start..].find(']').expect("hdr_nz close") + nz_start;
    let nz_items: Vec<&str> = full_line[nz_start..nz_end].split(',').collect();
    assert_eq!(
        nz_items.len(),
        33,
        "expected 32 entries + +12: {nz_items:?}"
    );
    assert_eq!(nz_items[0], "0x10:0x00001010");
    assert_eq!(nz_items[31], "0x8c:0x0000108c");
    assert_eq!(nz_items[32], "+12");

    // 3. Short raw and code_off <= 0x10 stay safely in bounds.
    let short_raw = vec![0xFFu8; 0x12];
    let short_hdr = FssmDiagHeader::from_raw(&short_raw, 0, 0x10, 0x12);
    let short_line =
        format_fssm_compute_hdr_diag("short", short_hdr, &short_raw, &[], &full_isa, &[], None);
    assert_diag_privacy_invariants(&short_line, "[nyxia-d3d12] fssm_hdr_diag ");
    assert!(
        short_line.contains("hdr_nz=[] "),
        "expected empty hdr_nz: {short_line}"
    );
    assert!(
        short_line.contains("hdr_130_140=[] "),
        "expected empty hdr_130_140: {short_line}"
    );
    assert!(
        short_line.contains("tail_after_ud=[] "),
        "expected empty tail_after_ud: {short_line}"
    );
    assert!(
        short_line.contains("code_head=[s_endpgm@0x0] "),
        "expected decoded mnemonic code_head without raw ISA dwords: {short_line}"
    );
}

#[test]
fn format_fssm_compute_hdr_diag_logs_hdr_windows_and_tail_after_ud() {
    let code_off = 0x150usize;
    let isa_bytes = words_to_bytes(&[vop2(0x25, 3, 1, 0x100), S_ENDPGM]);
    let code_end = code_off + isa_bytes.len();
    let ud_off = code_end + 8; // leave 8-byte gap after ISA
    let ud_cnt = 1u32;
    let ud_end = ud_off + (ud_cnt as usize) * 20;

    // Build image with 3 full tail dwords + 2 trailing bytes after ud_end.
    let mut raw = vec![0u8; ud_end + 14];
    raw[0x00..0x04].copy_from_slice(&FSSM_MAGIC);
    raw[0x04..0x08].copy_from_slice(&FSSM_VERSION.to_le_bytes());
    raw[0x08..0x0C].copy_from_slice(&0x0000_0123u32.to_le_bytes());
    raw[0x0C..0x10].copy_from_slice(&0x0000_0456u32.to_le_bytes());
    raw[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
    raw[0xC8..0xCC].copy_from_slice(&(isa_bytes.len() as u32).to_le_bytes());
    raw[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
    raw[0xF0..0xF4].copy_from_slice(&(ud_off as u32).to_le_bytes());
    raw[0xFC..0x100].copy_from_slice(&ud_cnt.to_le_bytes());
    for (i, word) in [0x1111_0001u32, 0x1111_0002, 0x1111_0003, 0x1111_0004]
        .into_iter()
        .enumerate()
    {
        let off = 0x130 + i * 4;
        raw[off..off + 4].copy_from_slice(&word.to_le_bytes());
    }
    raw[0x140..0x144].copy_from_slice(&0x9999_9999u32.to_le_bytes());
    raw[code_off..code_end].copy_from_slice(&isa_bytes);
    for (i, word) in [0xAAAA_0001u32, 0xBBBB_0002, 0xCCCC_0003]
        .into_iter()
        .enumerate()
    {
        let off = ud_end + i * 4;
        raw[off..off + 4].copy_from_slice(&word.to_le_bytes());
    }
    raw[ud_end + 12] = 0xEE;
    raw[ud_end + 13] = 0xFF;

    let hdr = FssmDiagHeader::from_raw(&raw, 4, code_off, code_end);
    let line = format_fssm_compute_hdr_diag("tail-check", hdr, &raw, &[], &isa_bytes, &[], None);
    assert_diag_privacy_invariants(&line, "[nyxia-d3d12] fssm_hdr_diag ");
    assert!(
        line.contains("hdr_04_10=[0x00000101,0x00000123,0x00000456]"),
        "unexpected hdr_04_10: {line}"
    );
    assert!(
        line.contains("hdr_130_140=[0x11110001,0x11110002,0x11110003,0x11110004]"),
        "unexpected hdr_130_140: {line}"
    );
    assert!(!line.contains("0x99999999"), "word at 0x140 leaked: {line}");
    assert!(
        line.contains(&format!("raw_len=0x{:x}", raw.len())),
        "unexpected raw_len: {line}"
    );
    assert!(
        line.contains("tail_after_ud=[0xaaaa0001,0xbbbb0002,0xcccc0003]"),
        "unexpected tail_after_ud: {line}"
    );

    // Tail cap: 28 dwords -> emits 24 dwords followed by ,+4.
    let mut big_raw = raw.clone();
    big_raw.truncate(ud_end);
    for i in 0..28u32 {
        big_raw.extend_from_slice(&(0x2000_0000 + i).to_le_bytes());
    }
    let big_line =
        format_fssm_compute_hdr_diag("tail-cap", hdr, &big_raw, &[], &isa_bytes, &[], None);
    assert_diag_privacy_invariants(&big_line, "[nyxia-d3d12] fssm_hdr_diag ");
    let t_start =
        big_line.find("tail_after_ud=[").expect("tail_after_ud") + "tail_after_ud=[".len();
    let t_end = big_line[t_start..].find(']').expect("tail close") + t_start;
    let t_items: Vec<&str> = big_line[t_start..t_end].split(',').collect();
    assert_eq!(t_items.len(), 25, "expected 24 dwords + +4: {t_items:?}");
    assert_eq!(t_items[0], "0x20000000");
    assert_eq!(t_items[23], "0x20000017");
    assert_eq!(t_items[24], "+4");

    // ISA-overlap guard: ud_end inside ISA must emit empty tail_after_ud=[].
    let mut overlap_hdr = hdr;
    overlap_hdr.user_data_off = Some(code_off as u32);
    overlap_hdr.user_data_count = 0;
    let overlap_line = format_fssm_compute_hdr_diag(
        "tail-overlap",
        overlap_hdr,
        &raw,
        &[],
        &isa_bytes,
        &[],
        None,
    );
    assert!(
        overlap_line.contains("tail_after_ud=[] "),
        "ISA-overlapping ud_end must yield empty tail_after_ud: {overlap_line}"
    );

    // Inconsistent raw header code_size must suppress tail_after_ud=[].
    let mut bad_raw = raw.clone();
    bad_raw[0xC8..0xCC].copy_from_slice(&0x1234u32.to_le_bytes());
    let bad_line =
        format_fssm_compute_hdr_diag("tail-bad-code", hdr, &bad_raw, &[], &isa_bytes, &[], None);
    assert!(
        bad_line.contains("tail_after_ud=[] "),
        "inconsistent code range must yield empty tail_after_ud: {bad_line}"
    );

    // hdr_130_140 bounded by code_off=0x138 must stop before ISA bytes at 0x138.
    let mut mid_raw = vec![0u8; 0x140];
    mid_raw[0x130..0x134].copy_from_slice(&0x1234_0001u32.to_le_bytes());
    mid_raw[0x134..0x138].copy_from_slice(&0x1234_0002u32.to_le_bytes());
    mid_raw[0x138..0x13C].copy_from_slice(&0xBADC_0DE7u32.to_le_bytes());
    let mid_hdr = FssmDiagHeader::from_raw(&mid_raw, 1, 0x138, 0x13C);
    let mid_line =
        format_fssm_compute_hdr_diag("mid-hdr", mid_hdr, &mid_raw, &[], &isa_bytes, &[], None);
    assert!(
        mid_line.contains("hdr_130_140=[0x12340001,0x12340002] "),
        "hdr_130_140 must stop at code_off: {mid_line}"
    );
    assert!(
        !mid_line.contains("0xbadc0de7"),
        "ISA bytes leaked into hdr_130_140 or code_head: {mid_line}"
    );
}

const FSSM_CS_HDR_CHILD_ENV: &str = "NYXIA_FSSM_CS_HDR_CHILD";

#[test]
fn fssm_compute_hdr_diag_child_runner() {
    if std::env::var_os(FSSM_CS_HDR_CHILD_ENV).is_none() {
        return;
    }
    let mut isa = vec![vop2(0x25, 3, 1, 0x100)];
    isa.extend_from_slice(&ds_read_b32(4, 0));
    isa.push(S_ENDPGM);
    for reg_val in [0x0000_0040u32, 0x0000_0080u32] {
        let mut fssm = build_fssm_image_with_user_data(&isa, 9, None, None, &[]);
        fssm[0x2C..0x30].copy_from_slice(&reg_val.to_le_bytes());
        let dxil = wrap_fssm_in_nobc_dxil(5, &fssm);
        let dxbc = build_dxbc_container(&[(b"DXIL", &dxil)]);
        let container = parse_dxbc_container(&dxbc).unwrap();
        // Emit twice per distinct header to verify identical headers still dedup.
        for _ in 0..2 {
            assert!(matches!(
                compile_nobc_fssm_to_spirv(&container, &dxil, ShaderStage::Compute, None),
                Err(ShaderBridgeError::Unsupported(
                    "NOBC FSSM stage requires unavailable metadata"
                ))
            ));
        }
    }
}

#[test]
fn fssm_compute_hdr_diag_trace_emits_distinct_headers_and_fails_closed() {
    let exe = std::env::current_exe().expect("current test executable");
    let out = Command::new(exe)
        .args([
            "--exact",
            "fssm_compute_hdr_diag_child_runner",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(FSSM_CS_HDR_CHILD_ENV, "1")
        .env("NYXIA_TRACE_D3D12", "1")
        .output()
        .expect("spawn child test");
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "child failed:\nstdout:\n{}\nstderr:\n{stderr}",
        String::from_utf8_lossy(&out.stdout),
    );
    let hdr_lines: Vec<&str> = stderr
        .lines()
        .filter(|l| l.starts_with("[nyxia-d3d12] fssm_hdr_diag "))
        .collect();
    assert_eq!(
        hdr_lines.len(),
        2,
        "expected exactly 2 deduplicated lines for distinct 0x2c words:\n{stderr}"
    );
    for line in &hdr_lines {
        assert_diag_privacy_invariants(line, "[nyxia-d3d12] fssm_hdr_diag ");
        assert!(line.contains("cs_io={w32=ok(vgprs=[v0,v1],sgprs=[],lds=true)}"));
    }
    assert!(hdr_lines[0].contains("0x2c:0x00000040"));
    assert!(hdr_lines[1].contains("0x2c:0x00000080"));
}

#[test]
fn format_fssm_compute_hdr_diag_caps_code_head_and_reports_preamble_flags() {
    // 1. 20 decoded instructions -> code_head emits at most 16 mnemonics and zero raw dwords.
    let mut many_words: Vec<u32> = (0..19u32).map(|_| vop2(0x25, 3, 1, 0x100)).collect();
    many_words.push(S_ENDPGM);
    let many_bytes = words_to_bytes(&many_words);
    let code_off = 0x100usize;
    let code_end = code_off + many_bytes.len();
    let mut raw = vec![0u8; code_end];
    raw[0x00..0x04].copy_from_slice(&FSSM_MAGIC);
    raw[0x04..0x08].copy_from_slice(&FSSM_VERSION.to_le_bytes());
    raw[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
    raw[0xC8..0xCC].copy_from_slice(&(many_bytes.len() as u32).to_le_bytes());
    raw[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
    raw[0xF0..0xF4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    raw[code_off..code_end].copy_from_slice(&many_bytes);

    let hdr = FssmDiagHeader::from_raw(&raw, 2, code_off, code_end);
    let capped_line =
        format_fssm_compute_hdr_diag("cap-test", hdr, &raw, &[], &many_bytes, &[], None);
    assert_diag_privacy_invariants(&capped_line, "[nyxia-d3d12] fssm_hdr_diag ");
    let ch_start = capped_line.find("code_head=[").expect("code_head") + "code_head=[".len();
    let ch_end = capped_line[ch_start..].find(']').expect("code_head close") + ch_start;
    let ch_items: Vec<&str> = capped_line[ch_start..ch_end].split(',').collect();
    assert_eq!(ch_items.len(), 16, "expected 16 mnemonics: {ch_items:?}");
    assert_eq!(ch_items[0], "v_add_nc_u32@0x0");
    assert_eq!(ch_items[15], "v_add_nc_u32@0x3c");
    assert!(!capped_line.contains(&format!("0x{:08x}", vop2(0x25, 3, 1, 0x100))));
    assert!(!capped_line.contains(&format!("0x{S_ENDPGM:08x}")));

    // 2. Recognized preamble (0x28 bytes): stripped=true, zero raw preamble dwords,
    //    and no cs_io_post_preamble fallback needed.
    let mut with_preamble = vec![
        0x0000_0000u32,
        0x0000_0000,
        0x0000_0000,
        0x0000_0000,
        0xD580_0001,
        0x0000_0002,
        0x0000_0003,
        0xD580_0004,
        0x0000_0005,
        0x0000_0006,
    ];
    let body_words = [vop2(0x25, 3, 1, 0x100), S_ENDPGM];
    with_preamble.extend_from_slice(&body_words);
    let fssm = build_fssm_image_with_user_data(&with_preamble, 3, None, None, &[]);
    let dxil = wrap_fssm_in_nobc_dxil(5, &fssm);
    let unpacked = unpack_nobc_fssm(&dxil).expect("unpack preamble CS");
    let pre_hdr = FssmDiagHeader::from_raw(
        &unpacked.raw,
        unpacked.section_count,
        unpacked.code_off,
        unpacked.code_end,
    );
    let pre_line = format_fssm_compute_hdr_diag(
        "preamble",
        pre_hdr,
        &unpacked.raw,
        &unpacked.table1,
        &unpacked.isa,
        &unpacked.user_data,
        None,
    );
    assert_diag_privacy_invariants(&pre_line, "[nyxia-d3d12] fssm_hdr_diag ");
    assert!(
        pre_line.contains(&format!(
            "preamble={{len_ok=true,hdr_match=true,tag4_match=true,tag7_match=true,stripped=true,isa_len=0x{:x}}}",
            body_words.len() * 4
        )),
        "expected recognized preamble flags: {pre_line}"
    );
    assert!(
        pre_line.contains("code_head=[v_add_nc_u32@0x0,s_endpgm@0x4]"),
        "expected post-preamble mnemonics: {pre_line}"
    );
    assert!(!pre_line.contains("0xd5800001"));
    assert!(!pre_line.contains("cs_io_post_preamble="));

    // 3. Unrecognized preamble header with matching tag4/tag7 records: stripped=false,
    //    hdr_match=false, tag4_match=true, tag7_match=true, and appends cs_io_post_preamble.
    let mut alt_preamble = vec![
        0x0000_0002u32,
        0x0000_0002,
        0x0000_0000,
        0x0000_0001, // dw3 != 0 invalidates compute preamble header
        0xD580_0001,
        0x0000_0002,
        0x0000_0003,
        0xD580_0004,
        0x0000_0005,
        0x0000_0006,
    ];
    alt_preamble.extend_from_slice(&body_words);
    let alt_fssm = build_fssm_image_with_user_data(&alt_preamble, 3, None, None, &[]);
    let alt_dxil = wrap_fssm_in_nobc_dxil(5, &alt_fssm);
    let alt_unpacked = unpack_nobc_fssm(&alt_dxil).expect("unpack alt preamble CS");
    let alt_hdr = FssmDiagHeader::from_raw(
        &alt_unpacked.raw,
        alt_unpacked.section_count,
        alt_unpacked.code_off,
        alt_unpacked.code_end,
    );
    let alt_line = format_fssm_compute_hdr_diag(
        "alt-preamble",
        alt_hdr,
        &alt_unpacked.raw,
        &alt_unpacked.table1,
        &alt_unpacked.isa,
        &alt_unpacked.user_data,
        None,
    );
    assert_diag_privacy_invariants(&alt_line, "[nyxia-d3d12] fssm_hdr_diag ");
    assert!(
        alt_line.contains(&format!(
            "preamble={{len_ok=true,hdr_match=false,tag4_match=true,tag7_match=true,stripped=false,isa_len=0x{:x}}}",
            alt_preamble.len() * 4
        )),
        "expected unmatched hdr preamble flags: {alt_line}"
    );
    assert!(
        alt_line.contains("cs_io_post_preamble={w32=ok(vgprs=[v0,v1],sgprs=[],lds=false)}"),
        "expected post-preamble IO probe: {alt_line}"
    );
    assert!(!alt_line.contains("0xd5800001"));

    // 4. Inverted code_off >= code_end emits all-false preamble flags and empty code_head=[] safely.
    let mut bad_hdr = hdr;
    bad_hdr.code_off = code_end;
    bad_hdr.code_end = code_off;
    let empty_line = format_fssm_compute_hdr_diag("empty", bad_hdr, &raw, &[], &[], &[], None);
    assert!(empty_line.contains(
        "preamble={len_ok=false,hdr_match=false,tag4_match=false,tag7_match=false,stripped=false,isa_len=0x0}"
    ));
    assert!(empty_line.contains("code_head=[] "));
}

#[test]
fn format_fssm_spv_err_diag_sanitizes_and_includes_header_fields() {
    let code_off = 0x100usize;
    let code_end = 0x120usize;
    let mut raw = vec![0u8; code_end];
    raw[0xF8..0xFC].copy_from_slice(&5u32.to_le_bytes());
    raw[0xFC..0x100].copy_from_slice(&2u32.to_le_bytes());
    let hdr = FssmDiagHeader::from_raw(&raw, 4, code_off, code_end);

    let noisy = format!("  line1\n  C:\\path\\to/file\t\u{00e9} {}", "a".repeat(160));
    let line = format_fssm_spv_err_diag(ShaderStage::Fragment, "emit_fragment", &noisy, hdr, &raw);
    assert_diag_privacy_invariants(&line, "[nyxia-d3d12] fssm_spv_err_diag ");
    assert!(line.contains("stage=fragment phase=emit_fragment "));
    assert!(
        line.contains("hdr={sec=4,code_off=0x100,code_end=0x120,ud_cnt=2,t1_cnt=5}"),
        "unexpected hdr fields: {line}"
    );
    let err_start = line.find("err=").expect("err=") + "err=".len();
    let err_end = line[err_start..].find(" hdr={").expect("hdr={") + err_start;
    let err_val = &line[err_start..err_end];
    assert_eq!(err_val.len(), 128, "expected 128-char cap: {err_val:?}");
    assert!(err_val.starts_with("line1 C:_path_to_file ? "));
    assert!(err_val.is_ascii());

    // Short raw before +0xF8 reports t1_cnt=0 safely.
    let short_raw = vec![0u8; 0x80];
    let short_hdr = FssmDiagHeader::from_raw(&short_raw, 1, 0x80, 0x80);
    let short_line = format_fssm_spv_err_diag(
        ShaderStage::Vertex,
        "decode",
        "bad op",
        short_hdr,
        &short_raw,
    );
    assert_diag_privacy_invariants(&short_line, "[nyxia-d3d12] fssm_spv_err_diag ");
    assert!(short_line.contains("hdr={sec=1,code_off=0x80,code_end=0x80,ud_cnt=0,t1_cnt=0}"));
}

const FSSM_SPV_ERR_CHILD_ENV: &str = "NYXIA_FSSM_SPV_ERR_CHILD";

#[test]
fn fssm_spv_err_diag_child_runner() {
    if std::env::var_os(FSSM_SPV_ERR_CHILD_ENV).is_none() {
        return;
    }
    assert_eq!(MAX_FSSM_SPV_ERR_DIAG_LINES, 64);

    // Emit the same ir_build failure twice -> must deduplicate to 1 line.
    let ir_isa = [0xBE80_2E01u32, S_ENDPGM]; // s_movrels_b32 s0, s1
    let ir_fssm = build_fssm_image_with_user_data(&ir_isa, 3, None, None, &[]);
    let ir_dxil = wrap_fssm_in_nobc_dxil(0, &ir_fssm);
    let ir_dxbc = build_dxbc_container(&[(b"DXIL", &ir_dxil)]);
    let ir_container = parse_dxbc_container(&ir_dxbc).unwrap();
    for _ in 0..2 {
        assert!(matches!(
            compile_nobc_fssm_to_spirv(&ir_container, &ir_dxil, ShaderStage::Fragment, None),
            Err(ShaderBridgeError::Gfx10Spv(_))
        ));
    }

    // Emit a distinct decode failure (invalid/truncated multi-dword instruction).
    let dec_isa = [0xD400_0000u32]; // VOP3P / 2-dword encoding truncated to 1 dword
    let dec_fssm = build_fssm_image_with_user_data(&dec_isa, 3, None, None, &[]);
    let dec_dxil = wrap_fssm_in_nobc_dxil(0, &dec_fssm);
    let dec_dxbc = build_dxbc_container(&[(b"DXIL", &dec_dxil)]);
    let dec_container = parse_dxbc_container(&dec_dxbc).unwrap();
    for _ in 0..2 {
        assert!(matches!(
            compile_nobc_fssm_to_spirv(&dec_container, &dec_dxil, ShaderStage::Fragment, None),
            Err(ShaderBridgeError::Gfx10Spv(_))
        ));
    }
}

#[test]
fn fssm_spv_err_diag_trace_emits_deduped_sanitized_lines() {
    let exe = std::env::current_exe().expect("current test executable");

    // When tracing is disabled, zero fssm_spv_err_diag lines are emitted.
    let disabled_out = Command::new(&exe)
        .args([
            "--exact",
            "fssm_spv_err_diag_child_runner",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(FSSM_SPV_ERR_CHILD_ENV, "1")
        .env_remove("NYXIA_TRACE_D3D12")
        .output()
        .expect("spawn disabled child test");
    let disabled_stderr = String::from_utf8_lossy(&disabled_out.stderr).into_owned();
    assert!(
        disabled_out.status.success(),
        "disabled child failed:\nstdout:\n{}\nstderr:\n{disabled_stderr}",
        String::from_utf8_lossy(&disabled_out.stdout),
    );
    assert!(
        !disabled_stderr.contains("[nyxia-d3d12] fssm_spv_err_diag"),
        "disabled path emitted fssm_spv_err_diag:\n{disabled_stderr}"
    );

    let out = Command::new(exe)
        .args([
            "--exact",
            "fssm_spv_err_diag_child_runner",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(FSSM_SPV_ERR_CHILD_ENV, "1")
        .env("NYXIA_TRACE_D3D12", "1")
        .output()
        .expect("spawn child test");
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "child failed:\nstdout:\n{}\nstderr:\n{stderr}",
        String::from_utf8_lossy(&out.stdout),
    );
    let err_lines: Vec<&str> = stderr
        .lines()
        .filter(|l| l.starts_with("[nyxia-d3d12] fssm_spv_err_diag "))
        .collect();
    assert_eq!(
        err_lines.len(),
        2,
        "expected exactly 2 deduplicated fssm_spv_err_diag lines:\n{stderr}"
    );
    for line in &err_lines {
        assert_eq!(
            assert_spv_err_diag_line_with_sample(line),
            (1, MAX_FSSM_SPV_ERR_SAMPLES_PER_SIG)
        );
    }
    assert!(
        err_lines[0].contains("stage=fragment phase=ir_build err=GFX10 code at 0x0: s_movrels_b32 is not supported hdr={")
            && err_lines[0].contains(" err_op=s_movrels_b32@0x0 err_win=[s_movrels_b32@0x0,s_endpgm@0x4] err_win_ops=[*s_movrels_b32(s0<-s1)@0x0;s_endpgm(<-imm(0x0000))@0x4] err_inst=s_movrels_b32(s0<-s1) sig_sample="),
        "unexpected ir_build line: {}",
        err_lines[0]
    );
    assert!(
        err_lines[1].contains("stage=fragment phase=decode err=GFX10 code at 0x0:")
            && !err_lines[1].contains(" err_op=")
            && !err_lines[1].contains(" err_win_ops=")
            && !err_lines[1].contains(" err_inst=")
            && !err_lines[1].contains(" cfg=")
            && !err_lines[1].contains(" err_ir="),
        "unexpected decode line: {}",
        err_lines[1]
    );
}

const FSSM_SPV_ERR_CFG_CHILD_ENV: &str = "NYXIA_FSSM_SPV_ERR_CFG_CHILD";

#[test]
fn fssm_spv_err_cfg_diag_child_runner() {
    if std::env::var_os(FSSM_SPV_ERR_CFG_CHILD_ENV).is_none() {
        return;
    }
    // Entry falls through into an unconditional self-loop at 0x4, triggering
    // emit-stage CFG refusal ("loop without one exit") after ir::build succeeds.
    let cfg_isa = [0xBF80_0000u32, 0xBF82_FFFFu32, S_ENDPGM]; // s_nop 0; s_branch -1 (loops to 0x4)
    let cfg_fssm = build_compute_fssm_image(0x008A, 32, &cfg_isa, &[]);
    let cfg_dxil = wrap_fssm_in_nobc_dxil(5, &cfg_fssm);
    let cfg_dxbc = build_dxbc_container(&[(b"DXIL", &cfg_dxil)]);
    let cfg_container = parse_dxbc_container(&cfg_dxbc).unwrap();
    let res = compile_nobc_fssm_to_spirv(&cfg_container, &cfg_dxil, ShaderStage::Compute, None);
    assert!(
        matches!(
            res,
            Err(ShaderBridgeError::Gfx10Spv(
                gfx10_spv::ShaderError::Unsupported {
                    what: "loop without one exit",
                    ..
                }
            ))
        ),
        "expected CFG structurizer refusal, got {res:?}"
    );
}

#[test]
fn fssm_spv_err_cfg_diag_trace_emits_cfg_summary() {
    let exe = std::env::current_exe().expect("current test executable");
    let out = Command::new(exe)
        .args([
            "--exact",
            "fssm_spv_err_cfg_diag_child_runner",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(FSSM_SPV_ERR_CFG_CHILD_ENV, "1")
        .env("NYXIA_TRACE_D3D12", "1")
        .output()
        .expect("spawn child test");
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "child failed:\nstdout:\n{}\nstderr:\n{stderr}",
        String::from_utf8_lossy(&out.stdout),
    );
    let err_lines: Vec<&str> = stderr
        .lines()
        .filter(|l| l.starts_with("[nyxia-d3d12] fssm_spv_err_diag "))
        .collect();
    assert_eq!(
        err_lines.len(),
        1,
        "expected exactly 1 CFG fssm_spv_err_diag line:\n{stderr}"
    );
    let line = err_lines[0];
    assert_spv_err_diag_line_with_sample(line);
    assert!(
        line.contains("stage=compute phase=emit_compute ")
            && line.contains("loop without one exit")
            && line
                .contains(" err_win_ops=[s_nop(<-imm(0x0000))@0x0;*s_branch(<-imm(0xffff))@0x4]")
            && line.contains(" err_inst=s_branch(<-imm(0xffff))")
            && line.contains(" cfg=blocks=2 err_b=1 [b0@0x0p0->1; *b1@0x4p2->1]")
            && line.contains(
                " err_ir={b=1@0x4 start=true preds=[0:jump,1:jump] phis=[] defs=[]} sig_sample="
            ),
        "unexpected CFG diag line: {line}"
    );
}

// --- Issue #376: Native GFX10.3 compute NOBC FSSM compilation ---

const fn ds_write_b32(addr: u32, data0: u32) -> [u32; 2] {
    [0xD834_0000, (data0 << 8) | addr]
}

fn build_compute_fssm_image(
    rsrc2: u32,
    num_thread_x: u32,
    isa_words: &[u32],
    t1_records: &[[u32; 5]],
) -> Vec<u8> {
    let isa = words_to_bytes(isa_words);
    let code_off = 0x140usize;
    let code_size = isa.len();
    let code_end = code_off + code_size;
    let t1_base = code_end + 16; // 4 x S_CODE_END separator
    let t1_bytes = t1_records.len() * 20;
    let total_len = t1_base + t1_bytes;

    let mut raw = vec![0u8; total_len];
    raw[0x00..0x04].copy_from_slice(&FSSM_MAGIC);
    raw[0x04..0x08].copy_from_slice(&FSSM_VERSION.to_le_bytes());
    raw[0x08..0x0C].copy_from_slice(&((total_len - 16) as u32).to_le_bytes());
    raw[0x10..0x14].copy_from_slice(&9u32.to_le_bytes());
    raw[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
    raw[0xC8..0xCC].copy_from_slice(&(code_size as u32).to_le_bytes());
    raw[0xE8..0xEC].copy_from_slice(&(code_end as u32).to_le_bytes());
    raw[0xF0..0xF4].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    raw[0xF8..0xFC].copy_from_slice(&(t1_records.len() as u32).to_le_bytes());
    raw[0x138..0x13C].copy_from_slice(&rsrc2.to_le_bytes());
    raw[0x13C..0x140].copy_from_slice(&num_thread_x.to_le_bytes());

    raw[code_off..code_end].copy_from_slice(&isa);
    for i in 0..4usize {
        let off = code_end + i * 4;
        raw[off..off + 4].copy_from_slice(&S_CODE_END.to_le_bytes());
    }
    for (idx, rec) in t1_records.iter().enumerate() {
        let base = t1_base + idx * 20;
        for (j, word) in rec.iter().enumerate() {
            raw[base + j * 4..base + j * 4 + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
    raw
}

fn spirv_has_local_size(words: &[u32], x: u32, y: u32, z: u32) -> bool {
    const OP_EXECUTION_MODE: u32 = 16;
    const EXECUTION_MODE_LOCAL_SIZE: u32 = 17;
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = words[i] & 0xFFFF;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        if op == OP_EXECUTION_MODE
            && wc == 6
            && words[i + 2] == EXECUTION_MODE_LOCAL_SIZE
            && words[i + 3] == x
            && words[i + 4] == y
            && words[i + 5] == z
        {
            return true;
        }
        i += wc;
    }
    false
}

fn spirv_has_u32_array_len(words: &[u32], expected_len: u32) -> bool {
    const OP_TYPE_INT: u32 = 21;
    const OP_TYPE_ARRAY: u32 = 28;
    const OP_CONSTANT: u32 = 43;
    let mut u32_types = std::collections::HashSet::new();
    let mut matching_consts = std::collections::HashSet::new();
    let mut i = 5usize;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = words[i] & 0xFFFF;
        if wc == 0 || i + wc > words.len() {
            break;
        }
        match op {
            OP_TYPE_INT if wc == 4 && words[i + 2] == 32 && words[i + 3] == 0 => {
                u32_types.insert(words[i + 1]);
            }
            OP_CONSTANT
                if wc == 4 && u32_types.contains(&words[i + 1]) && words[i + 3] == expected_len =>
            {
                matching_consts.insert(words[i + 2]);
            }
            OP_TYPE_ARRAY
                if wc == 4
                    && u32_types.contains(&words[i + 2])
                    && matching_consts.contains(&words[i + 3]) =>
            {
                return true;
            }
            _ => {}
        }
        i += wc;
    }
    false
}

#[test]
fn compute_1d_table1_group_id_compiles_and_validates() {
    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 1)],
        }],
        static_samplers: Vec::new(),
    };
    // Table 1 entry: kind=3 descriptor table pointer (param=0, dw=1, sgpr=4).
    let t1_records = [[3, 0x00, 1, 0, (0 << 8) | 4]];
    // s4 = Table1 ptr32, s5 = GroupId(0) (user_sgpr=5, tgid_x_en=1, tidig_comp_cnt=0).
    let mut isa = vec![
        s_mov_b32(8, 4), // s8 = s4
        s_mov_b32(9, 0x80),
    ];
    isa.extend_from_slice(&s_load_dwordx4(12, 8, 0));
    isa.push(vop2(0x25, 2, 0, 5)); // v_add_nc_u32 v2, s5, v0
    isa.push(vop2(0x25, 3, 2, 12)); // v_add_nc_u32 v3, s12, v2
    isa.push(S_ENDPGM);
    isa.push(S_CODE_END);

    let fssm = build_compute_fssm_image(0x008A, 64, &isa, &t1_records);
    let dxil = wrap_fssm_in_nobc_dxil(5, &fssm);
    let dxbc = build_dxbc_container(&[(b"DXIL", &dxil)]);
    let container = parse_dxbc_container(&dxbc).expect("parse CS DXBC");

    let spv = compile_nobc_fssm_to_spirv(&container, &dxil, ShaderStage::Compute, Some(&rs))
        .expect("compile 1D compute FSSM");
    assert_eq!(spv[0], SPIRV_MAGIC);
    assert!(
        spirv_has_local_size(&spv, 64, 1, 1),
        "expected LocalSize 64 1 1"
    );
    assert_eq!(validate_with_spirv_val(&spv), None, "1D CS spirv-val");

    let cache = ShaderCache::new();
    let r1 = cache
        .get_or_compile_with_root_info(&dxbc, ShaderStage::Compute, Some(&rs))
        .expect("ShaderCache CS miss");
    assert!(!r1.cache_hit);
    assert_eq!(*r1.words, spv);
    let r2 = cache
        .get_or_compile_with_root_info(&dxbc, ShaderStage::Compute, Some(&rs))
        .expect("ShaderCache CS hit");
    assert!(r2.cache_hit);
}

#[test]
fn compute_2d_with_preamble_compiles_and_validates() {
    // 40-byte compute preamble declaring NUM_THREAD_Y=8, NUM_THREAD_Z=1.
    let mut isa = fssm_code_preamble([8, 1, 0, 0]).to_vec();
    // COMPUTE_PGM_RSRC2 = 0x098A: user_sgpr=5, tgid_x_en=1 (s5), tgid_y_en=1 (s6),
    // tidig_comp_cnt=1 (v0, v1).
    isa.push(vop2(0x25, 2, 0, 5)); // v_add_nc_u32 v2, s5, v0
    isa.push(vop2(0x25, 3, 1, 6)); // v_add_nc_u32 v3, s6, v1
    isa.push(vop2(0x25, 4, 2, 0x100 + 3)); // v_add_nc_u32 v4, v3, v2
    isa.push(S_ENDPGM);
    isa.push(S_CODE_END);

    let fssm = build_compute_fssm_image(0x098A, 8, &isa, &[]);
    let dxil = wrap_fssm_in_nobc_dxil(5, &fssm);
    let unpacked = unpack_nobc_fssm(&dxil).expect("unpack 2D compute FSSM");
    assert_eq!(unpacked.stage, Some(ShaderStage::Compute));
    assert_eq!(
        unpacked.isa.len(),
        4 * 4,
        "40-byte preamble and trailing s_code_end should be stripped"
    );

    let dxbc = build_dxbc_container(&[(b"DXIL", &dxil)]);
    let container = parse_dxbc_container(&dxbc).expect("parse 2D CS DXBC");
    let spv = compile_nobc_fssm_to_spirv(&container, &dxil, ShaderStage::Compute, None)
        .expect("compile 2D compute FSSM");
    assert_eq!(spv[0], SPIRV_MAGIC);
    assert!(
        spirv_has_local_size(&spv, 8, 8, 1),
        "expected LocalSize 8 8 1"
    );
    assert_eq!(validate_with_spirv_val(&spv), None, "2D CS spirv-val");
}

#[test]
fn compute_3d_with_preamble_compiles_and_validates() {
    // 40-byte compute preamble declaring NUM_THREAD_Y=4, NUM_THREAD_Z=4.
    let mut isa = fssm_code_preamble([4, 4, 0, 0]).to_vec();
    // user_sgpr=5, tgid_x_en=1 (s5), tgid_y_en=1 (s6), tgid_z_en=1 (s7),
    // tidig_comp_cnt=2 (v0, v1, v2).
    let rsrc2 = (5u32 << 1) | (1 << 7) | (1 << 8) | (1 << 9) | (2 << 11);
    isa.push(vop2(0x25, 3, 0, 5)); // v_add_nc_u32 v3, s5, v0
    isa.push(vop2(0x25, 4, 1, 6)); // v_add_nc_u32 v4, s6, v1
    isa.push(vop2(0x25, 5, 2, 7)); // v_add_nc_u32 v5, s7, v2
    isa.push(vop2(0x25, 6, 3, 0x100 + 4)); // v_add_nc_u32 v6, v4, v3
    isa.push(vop2(0x25, 7, 5, 0x100 + 6)); // v_add_nc_u32 v7, v6, v5
    isa.push(S_ENDPGM);
    isa.push(S_CODE_END);

    let fssm = build_compute_fssm_image(rsrc2, 4, &isa, &[]);
    let dxil = wrap_fssm_in_nobc_dxil(5, &fssm);
    let dxbc = build_dxbc_container(&[(b"DXIL", &dxil)]);
    let container = parse_dxbc_container(&dxbc).expect("parse 3D CS DXBC");
    let spv = compile_nobc_fssm_to_spirv(&container, &dxil, ShaderStage::Compute, None)
        .expect("compile 3D compute FSSM");
    assert_eq!(spv[0], SPIRV_MAGIC);
    assert!(
        spirv_has_local_size(&spv, 4, 4, 4),
        "expected LocalSize 4 4 4"
    );
    assert_eq!(validate_with_spirv_val(&spv), None, "3D CS spirv-val");
}

#[test]
fn compute_lds_uses_rsrc2_or_32k_fallback() {
    let mut isa = vec![vop1(1, 1, 0x80 + 42)]; // v_mov_b32 v1, 42
    isa.extend_from_slice(&ds_write_b32(0, 1));
    isa.extend_from_slice(&ds_read_b32(2, 0));
    isa.push(S_ENDPGM);

    // Explicit RSRC2.LDS_SIZE = 4 granules (4 * 512 = 2048 bytes = 512 dwords).
    let explicit_rsrc2 = (4u32 << 15) | 0x008A;
    let fssm_explicit = build_compute_fssm_image(explicit_rsrc2, 64, &isa, &[]);
    let dxil_explicit = wrap_fssm_in_nobc_dxil(5, &fssm_explicit);
    let dxbc_explicit = build_dxbc_container(&[(b"DXIL", &dxil_explicit)]);
    let container_explicit = parse_dxbc_container(&dxbc_explicit).unwrap();
    let spv_explicit = compile_nobc_fssm_to_spirv(
        &container_explicit,
        &dxil_explicit,
        ShaderStage::Compute,
        None,
    )
    .expect("compile explicit-LDS compute FSSM");
    assert_eq!(spv_explicit[0], SPIRV_MAGIC);
    assert!(
        spirv_has_u32_array_len(&spv_explicit, 512),
        "expected 512-dword (2048-byte) LDS array"
    );
    assert_eq!(
        validate_with_spirv_val(&spv_explicit),
        None,
        "explicit-LDS CS spirv-val"
    );

    // Zero RSRC2.LDS_SIZE falls back to 32 KiB (8192 dwords).
    let fssm_fallback = build_compute_fssm_image(0x008A, 64, &isa, &[]);
    let dxil_fallback = wrap_fssm_in_nobc_dxil(5, &fssm_fallback);
    let dxbc_fallback = build_dxbc_container(&[(b"DXIL", &dxil_fallback)]);
    let container_fallback = parse_dxbc_container(&dxbc_fallback).unwrap();
    let spv_fallback = compile_nobc_fssm_to_spirv(
        &container_fallback,
        &dxil_fallback,
        ShaderStage::Compute,
        None,
    )
    .expect("compile fallback-LDS compute FSSM");
    assert_eq!(spv_fallback[0], SPIRV_MAGIC);
    assert!(
        spirv_has_u32_array_len(&spv_fallback, 8192),
        "expected 8192-dword (32 KiB) fallback LDS array"
    );
    assert_eq!(
        validate_with_spirv_val(&spv_fallback),
        None,
        "fallback-LDS CS spirv-val"
    );
}

#[test]
fn compute_rejects_invalid_dimensions_unmapped_vgpr_overlap_and_group_info() {
    // 1. Workgroup dimension 0 rejected.
    let fssm_zero = build_compute_fssm_image(0x008A, 0, &[S_ENDPGM], &[]);
    let dxil_zero = wrap_fssm_in_nobc_dxil(5, &fssm_zero);
    let dxbc_zero = build_dxbc_container(&[(b"DXIL", &dxil_zero)]);
    let c_zero = parse_dxbc_container(&dxbc_zero).unwrap();
    assert!(matches!(
        compile_nobc_fssm_to_spirv(&c_zero, &dxil_zero, ShaderStage::Compute, None),
        Err(ShaderBridgeError::Malformed(
            "NOBC FSSM compute workgroup dimension out of range"
        ))
    ));

    // 2. Workgroup thread product > 1024 rejected.
    let mut big_isa = fssm_code_preamble([32, 1, 0, 0]).to_vec();
    big_isa.push(S_ENDPGM);
    let fssm_big = build_compute_fssm_image(0x008A, 64, &big_isa, &[]);
    let dxil_big = wrap_fssm_in_nobc_dxil(5, &fssm_big);
    let dxbc_big = build_dxbc_container(&[(b"DXIL", &dxil_big)]);
    let c_big = parse_dxbc_container(&dxbc_big).unwrap();
    assert!(matches!(
        compile_nobc_fssm_to_spirv(&c_big, &dxil_big, ShaderStage::Compute, None),
        Err(ShaderBridgeError::Malformed(
            "NOBC FSSM compute workgroup thread count exceeds 1024"
        ))
    ));

    // 3. Unmapped VGPR v1 when tidig_comp_cnt == 0 is NOT bound to
    // ThreadIdInGroup(1); direct read without prior definition fails closed in gfx10-spv.
    let unmapped_v1 = [vop2(0x25, 3, 1, 0x100), S_ENDPGM];
    let fssm_v1 = build_compute_fssm_image(0x008A, 64, &unmapped_v1, &[]);
    let dxil_v1 = wrap_fssm_in_nobc_dxil(5, &fssm_v1);
    let dxbc_v1 = build_dxbc_container(&[(b"DXIL", &dxil_v1)]);
    let c_v1 = parse_dxbc_container(&dxbc_v1).unwrap();
    let v1_err = compile_nobc_fssm_to_spirv(&c_v1, &dxil_v1, ShaderStage::Compute, None)
        .expect_err("direct unmapped v1 read with tidig_comp_cnt == 0 must fail closed");
    assert!(
        matches!(v1_err, ShaderBridgeError::Gfx10Spv(_)),
        "expected gfx10-spv error for direct unmapped v1 read, got: {v1_err:?}"
    );

    // 4. TG_SIZE_EN / GroupInfo read fails closed.
    let tg_size_rsrc2 = (1u32 << 10) | (5u32 << 1); // user_sgpr=5, tg_size_en=1 (s5)
    let read_s5 = [vop2(0x25, 2, 0, 5), S_ENDPGM];
    let fssm_tg = build_compute_fssm_image(tg_size_rsrc2, 64, &read_s5, &[]);
    let dxil_tg = wrap_fssm_in_nobc_dxil(5, &fssm_tg);
    let dxbc_tg = build_dxbc_container(&[(b"DXIL", &dxil_tg)]);
    let c_tg = parse_dxbc_container(&dxbc_tg).unwrap();
    assert!(matches!(
        compile_nobc_fssm_to_spirv(&c_tg, &dxil_tg, ShaderStage::Compute, None),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM compute TG_SIZE_EN / GroupInfo input unsupported"
        ))
    ));

    // 5. Reserved tidig_comp_cnt == 3 rejected.
    let bad_tidig_rsrc2 = (3u32 << 11) | 0x008A;
    let fssm_tidig = build_compute_fssm_image(bad_tidig_rsrc2, 64, &[S_ENDPGM], &[]);
    let dxil_tidig = wrap_fssm_in_nobc_dxil(5, &fssm_tidig);
    let dxbc_tidig = build_dxbc_container(&[(b"DXIL", &dxil_tidig)]);
    let c_tidig = parse_dxbc_container(&dxbc_tidig).unwrap();
    assert!(matches!(
        compile_nobc_fssm_to_spirv(&c_tidig, &dxil_tidig, ShaderStage::Compute, None),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM compute TIDIG_COMP_CNT unsupported"
        ))
    ));

    // 6. Export instruction in compute shader rejected.
    let mut bad_exp = exp_inst(0, 0xF, 0, 0, 0, 0, false, true, false).to_vec();
    bad_exp.push(S_ENDPGM);
    let fssm_exp = build_compute_fssm_image(0x008A, 64, &bad_exp, &[]);
    let dxil_exp = wrap_fssm_in_nobc_dxil(5, &fssm_exp);
    let dxbc_exp = build_dxbc_container(&[(b"DXIL", &dxil_exp)]);
    let c_exp = parse_dxbc_container(&dxbc_exp).unwrap();
    assert!(matches!(
        compile_nobc_fssm_to_spirv(&c_exp, &dxil_exp, ShaderStage::Compute, None),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM unsupported exp target for stage"
        ))
    ));

    // 7. Table 1 user-data SGPR span overlapping a system SGPR (s[4:5] vs s5=GroupId(0)) rejected.
    let rs_overlap = NyrsRootSignature {
        parameters: vec![RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 1)],
        }],
        static_samplers: Vec::new(),
    };
    let overlap_t1 = [[3, 0x00, 2, 0, (0 << 8) | 4]]; // covers s4..s6
    let overlap_isa = [s_mov_b32(8, 4), S_ENDPGM]; // reads s4 -> binds s4 and s5
    let fssm_overlap = build_compute_fssm_image(0x008A, 64, &overlap_isa, &overlap_t1);
    let dxil_overlap = wrap_fssm_in_nobc_dxil(5, &fssm_overlap);
    let dxbc_overlap = build_dxbc_container(&[(b"DXIL", &dxil_overlap)]);
    let c_overlap = parse_dxbc_container(&dxbc_overlap).unwrap();
    assert!(matches!(
        compile_nobc_fssm_to_spirv(
            &c_overlap,
            &dxil_overlap,
            ShaderStage::Compute,
            Some(&rs_overlap)
        ),
        Err(ShaderBridgeError::Malformed(
            "NOBC FSSM compute user-data SGPR overlaps system SGPR"
        ))
    ));

    // 8. Declared LDS > 64 KiB rejected instead of silently shrinking to 32 KiB.
    let mut lds_isa = vec![vop1(1, 1, 0x80 + 1)];
    lds_isa.extend_from_slice(&ds_read_b32(2, 0));
    lds_isa.push(S_ENDPGM);
    let over_lds_rsrc2 = (129u32 << 15) | 0x008A; // 129 * 512 = 66,048 bytes
    let fssm_over_lds = build_compute_fssm_image(over_lds_rsrc2, 64, &lds_isa, &[]);
    let dxil_over_lds = wrap_fssm_in_nobc_dxil(5, &fssm_over_lds);
    let dxbc_over_lds = build_dxbc_container(&[(b"DXIL", &dxil_over_lds)]);
    let c_over_lds = parse_dxbc_container(&dxbc_over_lds).unwrap();
    assert!(matches!(
        compile_nobc_fssm_to_spirv(&c_over_lds, &dxil_over_lds, ShaderStage::Compute, None),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM compute LDS size exceeds 64 KiB"
        ))
    ));

    // 9. Present-but-unrecognized preamble (0xD580 tags, dw3 != 0) rejected explicitly.
    let mut bad_pre_isa = fssm_code_preamble([8, 1, 0, 1]).to_vec();
    bad_pre_isa.push(S_ENDPGM);
    let fssm_bad_pre = build_compute_fssm_image(0x008A, 8, &bad_pre_isa, &[]);
    let dxil_bad_pre = wrap_fssm_in_nobc_dxil(5, &fssm_bad_pre);
    let dxbc_bad_pre = build_dxbc_container(&[(b"DXIL", &dxil_bad_pre)]);
    let c_bad_pre = parse_dxbc_container(&dxbc_bad_pre).unwrap();
    assert!(matches!(
        compile_nobc_fssm_to_spirv(&c_bad_pre, &dxil_bad_pre, ShaderStage::Compute, None),
        Err(ShaderBridgeError::Malformed(
            "NOBC FSSM compute preamble header unrecognized"
        ))
    ));

    // 10. Short compute header (code_off = 0x100 < 0x140) fails closed.
    let fssm_short = build_fssm_image_with_user_data(&[S_ENDPGM], 9, None, None, &[]);
    let dxil_short = wrap_fssm_in_nobc_dxil(5, &fssm_short);
    let dxbc_short = build_dxbc_container(&[(b"DXIL", &dxil_short)]);
    let c_short = parse_dxbc_container(&dxbc_short).unwrap();
    assert!(matches!(
        compile_nobc_fssm_to_spirv(&c_short, &dxil_short, ShaderStage::Compute, None),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM stage requires unavailable metadata"
        ))
    ));
}

// --- Issue #380: Compute scratch VGPRs, saveexec_b64 masks, Wave64 probe diagnostics ---

const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
    0xBE80_0000 | (sdst << 16) | (op << 8) | ssrc0
}

#[test]
fn compute_branch_phi_scratch_vgpr_compiles_and_validates() {
    // Conditional branch where scratch VGPR v8 is written only in the taken
    // block and read after the merge (creating a phi with uninitialized entry v8).
    // tidig_comp_cnt=0 (only v0 is hardware ThreadIdInGroup(0)).
    let isa = [
        0x7D88_0084,             // v_cmp_gt_u32 vcc, 4, v0
        0xBF88_0001,             // s_cbranch_execz +1 -> skip v8 write
        vop1(1, 8, 0x80 + 7),    // v_mov_b32 v8, 7
        vop2(0x25, 9, 0, 0x108), // v_add_nc_u32 v9, v8, v0 (reads merged phi v8)
        S_ENDPGM,
    ];
    let fssm = build_compute_fssm_image(0x008A, 64, &isa, &[]);
    let dxil = wrap_fssm_in_nobc_dxil(5, &fssm);
    let dxbc = build_dxbc_container(&[(b"DXIL", &dxil)]);
    let container = parse_dxbc_container(&dxbc).expect("parse CS DXBC");

    let spv = compile_nobc_fssm_to_spirv(&container, &dxil, ShaderStage::Compute, None)
        .expect("compute shader with conditional-branch phi scratch v8 compiles");
    assert_eq!(spv[0], SPIRV_MAGIC);
    assert!(spirv_has_local_size(&spv, 64, 1, 1));
    assert_eq!(
        validate_with_spirv_val(&spv),
        None,
        "compute phi scratch v8 spirv-val"
    );
}

#[test]
fn compute_branch_phi_scratch_sgpr_compiles_end_to_end_and_uncovered_fails_closed() {
    use nyxia_d3d12::nobc_fssm::compile_nobc_fssm_to_spirv_with_options_meta;
    use nyxia_d3d12::shader::ShaderCompileOptions;

    let s_mov_imm = |dst: u32, imm: u32| -> u32 { 0xBE80_0300 | (dst << 16) | (128 + imm) };

    // 1. Conditional branch where high scratch SGPR s37 (>= system_sgpr_end)
    //    is written only in the taken branch and consumed after the merge via phi.
    let isa_ok = [
        0x7D88_0084,          // v_cmp_gt_u32 vcc, 4, v0
        0xBF88_0001,          // s_cbranch_execz +1 -> skip s37 write
        s_mov_imm(37, 7),     // s_mov_b32 s37, 7
        sop2(0, 38, 37, 129), // s_add_u32 s38, s37, 1 (reads merged phi s37)
        S_ENDPGM,
    ];
    let fssm_ok = build_compute_fssm_image(0x008A, 64, &isa_ok, &[]);
    let dxil_ok = wrap_fssm_in_nobc_dxil(5, &fssm_ok);
    let dxbc_ok = build_dxbc_container(&[(b"DXIL", &dxil_ok)]);
    let container_ok = parse_dxbc_container(&dxbc_ok).expect("parse CS scratch SGPR DXBC");

    let compiled = compile_nobc_fssm_to_spirv_with_options_meta(
        &container_ok,
        &dxil_ok,
        ShaderStage::Compute,
        None,
        ShaderCompileOptions::default(),
    )
    .expect("compute shader with conditional-branch phi scratch s37 compiles end-to-end");
    assert_eq!(compiled.words[0], SPIRV_MAGIC);
    assert!(spirv_has_local_size(&compiled.words, 64, 1, 1));
    assert_eq!(
        validate_with_spirv_val(&compiled.words),
        None,
        "compute phi scratch s37 spirv-val"
    );

    // 2. Unconditional direct read of uncovered s37 must still fail closed.
    let isa_bad = [
        sop2(0, 38, 37, 129), // direct read of entry s37
        s_mov_imm(37, 7),
        S_ENDPGM,
    ];
    let fssm_bad = build_compute_fssm_image(0x008A, 64, &isa_bad, &[]);
    let dxil_bad = wrap_fssm_in_nobc_dxil(5, &fssm_bad);
    let dxbc_bad = build_dxbc_container(&[(b"DXIL", &dxil_bad)]);
    let container_bad = parse_dxbc_container(&dxbc_bad).expect("parse CS direct uncovered DXBC");
    assert!(
        compile_nobc_fssm_to_spirv_with_options_meta(
            &container_bad,
            &dxil_bad,
            ShaderStage::Compute,
            None,
            ShaderCompileOptions::default(),
        )
        .is_err(),
        "unconditional direct read of uncovered s37 must fail closed"
    );
}

#[test]
fn wave32_saveexec_b64_ignores_dead_high_half_and_fails_closed_on_live_scc() {
    let ps_isg = build_sig1_chunk_rw(&[("TEXCOORD", 0, 0, 3, 0, 0x3, 0x3)]);
    let ps_osg = build_sig1_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);

    // Positive (Wave32 Fragment): s0 locally defined as a Wave32 Bool lane mask, s1 unwritten.
    // `s_and_saveexec_b64 s[4:5], s[0:1]` and `s_or_saveexec_b64 s[6:7], s[4:5]`
    // with dead scc must skip the unwritten odd upper halves.
    let mut isa_ok = vec![
        sop1(0x3C, 0, 0x7E),  // s_and_saveexec_b32 s0, exec_lo (local s0; s1 unwritten)
        sop1(0x24, 4, 0),     // s_and_saveexec_b64 s[4:5], s[0:1] (scc dead)
        sop1(0x25, 6, 4),     // s_or_saveexec_b64 s[6:7], s[4:5] (scc dead)
        vop1(1, 2, 0x80 + 1), // v_mov_b32 v2, 1
    ];
    isa_ok.extend_from_slice(&exp_inst(0, 0x1, 2, 0, 0, 0, false, true, false));
    isa_ok.push(S_ENDPGM);
    let spv_ok = compile_ps_with_isg(&ps_isg, &isa_ok)
        .expect("Wave32 saveexec_b64 with local low half and dead scc compiles");
    assert_eq!(spv_ok[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&spv_ok),
        None,
        "Wave32 saveexec_b64 spirv-val"
    );

    // Negative (Wave32 Fragment): s_and_saveexec_b64 s[4:5], s[0:1] where scc IS live.
    let mut isa_live = vec![
        sop1(0x3C, 0, 0x7E), // s_and_saveexec_b32 s0, exec_lo (s1 unwritten)
        sop1(0x24, 4, 0),    // s_and_saveexec_b64 s[4:5], s[0:1] (scc LIVE!)
        0xBF85_0001,         // s_cbranch_scc1 +1
        vop1(1, 2, 0x80),
        vop1(1, 2, 0x80 + 1),
    ];
    isa_live.extend_from_slice(&exp_inst(0, 0x1, 2, 0, 0, 0, false, true, false));
    isa_live.push(S_ENDPGM);
    let dxil_live = wrap_fssm_in_nobc_dxil(0, &build_fssm_image(&isa_live, 3));
    let dxbc_live = build_dxbc_container(&[
        (b"ISG1", &ps_isg),
        (b"OSG1", &ps_osg),
        (b"DXIL", &dxil_live),
    ]);
    let c_live = parse_dxbc_container(&dxbc_live).unwrap();
    assert!(matches!(
        compile_nobc_fssm_to_spirv(&c_live, &dxil_live, ShaderStage::Fragment, None),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM user SGPR binding layout unavailable: missing user-data table"
        ))
    ));

    // Positive (Compute): Wave32-only saveexec_b32 resolves a name-only mix with
    // saveexec_b64 / or_saveexec_b64 to Wave32 (matching gfx10-spv), compiling cleanly.
    let isa_w32_cs = [
        sop1(0x3C, 0, 0x7E),  // s_and_saveexec_b32 s0, exec_lo
        sop1(0x24, 4, 0),     // s_and_saveexec_b64 s[4:5], s[0:1] (scc dead)
        sop1(0x25, 6, 4),     // s_or_saveexec_b64 s[6:7], s[4:5] (scc dead)
        vop1(1, 2, 0x80 + 1), // v_mov_b32 v2, 1
        S_ENDPGM,
    ];
    let fssm_w32_cs = build_compute_fssm_image(0x008A, 64, &isa_w32_cs, &[]);
    let dxil_w32_cs = wrap_fssm_in_nobc_dxil(5, &fssm_w32_cs);
    let dxbc_w32_cs = build_dxbc_container(&[(b"DXIL", &dxil_w32_cs)]);
    let c_w32_cs = parse_dxbc_container(&dxbc_w32_cs).unwrap();
    let spv_w32_cs =
        compile_nobc_fssm_to_spirv(&c_w32_cs, &dxil_w32_cs, ShaderStage::Compute, None)
            .expect("Wave32 compute shader with saveexec_b32 + saveexec_b64 compiles as Wave32");
    assert_eq!(spv_w32_cs[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&spv_w32_cs),
        None,
        "Wave32 compute saveexec_b32 + saveexec_b64 spirv-val"
    );

    // Negative (Compute): mixing explicit hi-half register (exec_hi) with
    // Wave32-only saveexec_b32 must fail closed.
    let isa_mixed_cs = [
        sop1(0x3C, 0, 0x7E),  // s_and_saveexec_b32 s0, exec_lo
        sop1(0x03, 0x7F, 0),  // s_mov_b32 exec_hi, s0
        vop1(1, 2, 0x80 + 1), // v_mov_b32 v2, 1
        S_ENDPGM,
    ];
    let fssm_cs = build_compute_fssm_image(0x008A, 64, &isa_mixed_cs, &[]);
    let dxil_cs = wrap_fssm_in_nobc_dxil(5, &fssm_cs);
    let dxbc_cs = build_dxbc_container(&[(b"DXIL", &dxil_cs)]);
    let c_cs = parse_dxbc_container(&dxbc_cs).unwrap();
    assert!(matches!(
        compile_nobc_fssm_to_spirv(&c_cs, &dxil_cs, ShaderStage::Compute, None),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM shader mixes hi-half Wave64 mask registers with Wave32-only mask operations"
        ))
    ));
}

#[test]
fn format_fssm_compute_spv_err_diag_formats_w64_probe_without_isa_dwords() {
    let code_off = 0x140usize;
    let code_end = 0x160usize;
    let sentinel_isa_dword: u32 = 0xDEAD_C0DE;
    let mut raw = vec![0u8; code_end];
    raw[0xF8..0xFC].copy_from_slice(&3u32.to_le_bytes());
    raw[0xFC..0x100].copy_from_slice(&1u32.to_le_bytes());
    raw[code_off..code_off + 4].copy_from_slice(&sentinel_isa_dword.to_le_bytes());
    let hdr = FssmDiagHeader::from_raw(&raw, 9, code_off, code_end);

    let line = format_fssm_compute_spv_err_diag(
        "emit_compute",
        "wave32 failure",
        hdr,
        &raw,
        Some([64, 2, 1]),
        Some(0x0000_098A),
        Ok(()),
        Some(Err("C:\\path\\err\nline2")),
    );
    assert_diag_privacy_invariants(&line, "[nyxia-d3d12] fssm_spv_err_diag ");
    assert!(line.contains("stage=compute phase=emit_compute err=wave32 failure "));
    assert!(line.contains("hdr={sec=9,code_off=0x140,code_end=0x160,ud_cnt=1,t1_cnt=3}"));
    assert!(
        line.contains("local=[64,2,1] rsrc2=0x0000098a w64_ir=ok w64_emit=err(C:_path_err line2)")
    );
    assert!(!line.contains("deadc0de") && !line.contains("DEADC0DE"));

    let ir_err_line = format_fssm_compute_spv_err_diag(
        "ir_build",
        "ir failed",
        hdr,
        &raw,
        Some([32, 1, 1]),
        Some(0x0000_008A),
        Err("GFX10 code at 0x0: unsupported\nop"),
        None,
    );
    assert_diag_privacy_invariants(&ir_err_line, "[nyxia-d3d12] fssm_spv_err_diag ");
    assert!(ir_err_line.contains("w64_ir=err(GFX10 code at 0x0: unsupported op)"));
    assert!(!ir_err_line.contains("w64_emit="));
    assert!(!ir_err_line.contains("deadc0de") && !ir_err_line.contains("DEADC0DE"));
}

const FSSM_CS_SPV_ERR_CHILD_ENV: &str = "NYXIA_FSSM_CS_SPV_ERR_CHILD";

#[test]
fn fssm_compute_spv_err_diag_child_runner() {
    if std::env::var_os(FSSM_CS_SPV_ERR_CHILD_ENV).is_none() {
        return;
    }
    // Emit the same compute ir_build failure twice -> must deduplicate to 1 line.
    let ir_isa = [0xBE80_2E01u32, S_ENDPGM]; // s_movrels_b32 s0, s1
    let ir_fssm = build_compute_fssm_image(0x008A, 64, &ir_isa, &[]);
    let ir_dxil = wrap_fssm_in_nobc_dxil(5, &ir_fssm);
    let ir_dxbc = build_dxbc_container(&[(b"DXIL", &ir_dxil)]);
    let ir_container = parse_dxbc_container(&ir_dxbc).unwrap();
    for _ in 0..2 {
        assert!(matches!(
            compile_nobc_fssm_to_spirv(&ir_container, &ir_dxil, ShaderStage::Compute, None),
            Err(ShaderBridgeError::Gfx10Spv(_))
        ));
    }

    // Emit a compute emit_compute failure (direct read of unmapped v1 with tidig_comp_cnt==0).
    let emit_isa = [vop2(0x25, 3, 1, 0x100), S_ENDPGM];
    let emit_fssm = build_compute_fssm_image(0x008A, 32, &emit_isa, &[]);
    let emit_dxil = wrap_fssm_in_nobc_dxil(5, &emit_fssm);
    let emit_dxbc = build_dxbc_container(&[(b"DXIL", &emit_dxil)]);
    let emit_container = parse_dxbc_container(&emit_dxbc).unwrap();
    for _ in 0..2 {
        assert!(matches!(
            compile_nobc_fssm_to_spirv(&emit_container, &emit_dxil, ShaderStage::Compute, None),
            Err(ShaderBridgeError::Gfx10Spv(_))
        ));
    }

    // Emit an already-Wave64 compute emit_compute failure: must report
    // `w64_ir=ok w64_emit=err(...)` directly without re-probing.
    let w64_emit_isa = [
        vop2(0x25, 3, 1, 0x100), // reads unmapped v1 with tidig_comp_cnt==0
        sop1(0x10, 0, 0x6A),     // s_bcnt1_i32_b64 s0, vcc (Wave64 mask op, no exec write)
        S_ENDPGM,
    ];
    let w64_emit_fssm = build_compute_fssm_image(0x008A, 64, &w64_emit_isa, &[]);
    let w64_emit_dxil = wrap_fssm_in_nobc_dxil(5, &w64_emit_fssm);
    let w64_emit_dxbc = build_dxbc_container(&[(b"DXIL", &w64_emit_dxil)]);
    let w64_emit_container = parse_dxbc_container(&w64_emit_dxbc).unwrap();
    let w64_res = compile_nobc_fssm_to_spirv(
        &w64_emit_container,
        &w64_emit_dxil,
        ShaderStage::Compute,
        None,
    );
    assert!(
        matches!(w64_res, Err(ShaderBridgeError::Gfx10Spv(_))),
        "expected Gfx10Spv error for already-Wave64 emit_compute failure, got: {w64_res:?}"
    );
}

#[test]
fn fssm_compute_spv_err_diag_trace_emits_w64_probe_and_no_isa_dwords() {
    let exe = std::env::current_exe().expect("current test executable");
    let out = Command::new(exe)
        .args([
            "--exact",
            "fssm_compute_spv_err_diag_child_runner",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(FSSM_CS_SPV_ERR_CHILD_ENV, "1")
        .env("NYXIA_TRACE_D3D12", "1")
        .output()
        .expect("spawn child test");
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "child failed:\nstdout:\n{}\nstderr:\n{stderr}",
        String::from_utf8_lossy(&out.stdout),
    );
    let err_lines: Vec<&str> = stderr
        .lines()
        .filter(|l| l.starts_with("[nyxia-d3d12] fssm_spv_err_diag "))
        .collect();
    assert_eq!(
        err_lines.len(),
        3,
        "expected exactly 3 deduplicated compute fssm_spv_err_diag lines:\n{stderr}"
    );
    for line in &err_lines {
        assert_spv_err_diag_line_with_sample(line);
        assert!(!line.contains("be802e01") && !line.contains("bf810000"));
        assert!(!line.contains("4a060201") && !line.contains("be80106a"));
    }
    assert!(
        err_lines[0].contains("stage=compute phase=ir_build ")
            && err_lines[0].contains("local=[64,1,1] rsrc2=0x0000008a w64_ir=err(")
            && err_lines[0].contains(
                " err_op=s_movrels_b32@0x0 err_win=[s_movrels_b32@0x0,s_endpgm@0x4] err_win_ops=[*s_movrels_b32(s0<-s1)@0x0;s_endpgm(<-imm(0x0000))@0x4] err_inst=s_movrels_b32(s0<-s1) sig_sample="
            ),
        "unexpected compute ir_build line: {}",
        err_lines[0]
    );
    assert!(
        err_lines[1].contains("stage=compute phase=emit_compute ")
            && err_lines[1].contains("local=[32,1,1] rsrc2=0x0000008a w64_ir=ok w64_emit=err("),
        "unexpected compute emit_compute line: {}",
        err_lines[1]
    );
    assert!(
        err_lines[2].contains("stage=compute phase=emit_compute ")
            && err_lines[2].contains("local=[64,1,1] rsrc2=0x0000008a w64_ir=ok w64_emit=err("),
        "unexpected already-Wave64 compute emit_compute line: {}",
        err_lines[2]
    );
}

#[test]
fn compute_wave64_fssm_compiles_validates_and_sets_subgroup_64() {
    // Wave64 compute shader:
    // - v_cmp_gt_u32 vcc, 4, v0
    // - s_and_saveexec_b64 s[0:1], vcc
    // - s_andn2_b64 s[2:3], s[0:1], vcc  (sets live SCC)
    // - s_cbranch_scc1 +1
    // - v_mov_b32 v2, 1
    // - s_mov_b64 exec, s[0:1]
    // - s_endpgm
    let isa = [
        0x7D88_0084,            // v_cmp_gt_u32 vcc, 4, v0
        sop1(0x24, 0, 0x6A),    // s_and_saveexec_b64 s[0:1], vcc
        sop2(0x15, 2, 0, 0x6A), // s_andn2_b64 s[2:3], s[0:1], vcc
        0xBF85_0001,            // s_cbranch_scc1 +1
        vop1(1, 2, 0x80 + 1),   // v_mov_b32 v2, 1
        sop1(0x04, 0x7E, 0),    // s_mov_b64 exec, s[0:1]
        S_ENDPGM,
    ];
    let fssm = build_compute_fssm_image(0x008A, 64, &isa, &[]);
    let dxil = wrap_fssm_in_nobc_dxil(5, &fssm);
    let dxbc = build_dxbc_container(&[(b"DXIL", &dxil)]);
    let container = parse_dxbc_container(&dxbc).expect("parse W64 CS DXBC");

    let compiled =
        compile_nobc_fssm_to_spirv_with_meta(&container, &dxil, ShaderStage::Compute, None)
            .expect("Wave64 compute shader compiles");
    assert_eq!(compiled.words[0], SPIRV_MAGIC);
    assert_eq!(compiled.required_subgroup_size, Some(64));
    assert!(spirv_has_local_size(&compiled.words, 64, 1, 1));
    assert_eq!(
        validate_with_spirv_val(&compiled.words),
        None,
        "Wave64 compute spirv-val"
    );

    // ShaderCache must preserve required_subgroup_size on both miss and hit.
    let cache = ShaderCache::new();
    let miss = cache
        .get_or_compile_with_root_info(&dxbc, ShaderStage::Compute, None)
        .expect("cache miss compile");
    assert!(!miss.cache_hit);
    assert_eq!(miss.required_subgroup_size, Some(64));
    let hit = cache
        .get_or_compile_with_root_info(&dxbc, ShaderStage::Compute, None)
        .expect("cache hit compile");
    assert!(hit.cache_hit);
    assert_eq!(hit.required_subgroup_size, Some(64));
}

#[test]
fn compute_v_movrels_compiles_and_validates() {
    let isa = [
        sop1(0x03, 124, 0x80),   // s_mov_b32 m0, 0
        vop1(1, 4, 0x80 + 10),   // v_mov_b32 v4, 10
        vop1(1, 5, 0x80 + 20),   // v_mov_b32 v5, 20
        vop1(0x43, 6, 0x104),    // v_movrels_b32 v6, v4
        vop2(0x25, 7, 6, 0x100), // v_add_nc_u32 v7, v0, v6
        S_ENDPGM,
    ];
    let fssm = build_compute_fssm_image(0x008A, 64, &isa, &[]);
    let dxil = wrap_fssm_in_nobc_dxil(5, &fssm);
    let dxbc = build_dxbc_container(&[(b"DXIL", &dxil)]);
    let container = parse_dxbc_container(&dxbc).expect("parse v_movrels CS DXBC");

    let spv = compile_nobc_fssm_to_spirv(&container, &dxil, ShaderStage::Compute, None)
        .expect("compute shader with v_movrels_b32 compiles");
    assert_eq!(spv[0], SPIRV_MAGIC);
    assert!(spirv_has_local_size(&spv, 64, 1, 1));
    assert_eq!(
        validate_with_spirv_val(&spv),
        None,
        "compute v_movrels_b32 spirv-val"
    );
}

// --- Issue #390: Wave64 fragment shaders, v2 SV_Position, scratch VGPRs, per-SSA m0 elision ---

#[test]
fn fragment_wave64_fssm_compiles_validates_and_sets_subgroup_64() {
    let ps_isg = build_sig1_chunk_rw(&[("TEXCOORD", 0, 0, 3, 0, 0x3, 0x3)]);
    let ps_osg = build_sig1_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    // Wave64 fragment shader:
    // - v_interp_p1/p2 v2 <- (v0, v1)
    // - v_cmp_gt_u32 vcc, 4, v2
    // - s_and_saveexec_b64 s[0:1], vcc
    // - s_and_b64 s[2:3], s[0:1], vcc (sets live SCC, reads odd upper half s1)
    // - s_cbranch_scc1 +1
    // - v_mov_b32 v2, 1.0
    // - s_mov_b64 exec, s[0:1]
    // - exp mrt0 v2 (done)
    // - s_endpgm
    let mut isa = vec![
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        0x7D88_0484,            // v_cmp_gt_u32 vcc, 4, v2
        sop1(0x24, 0, 0x6A),    // s_and_saveexec_b64 s[0:1], vcc
        sop2(0x0F, 2, 0, 0x6A), // s_and_b64 s[2:3], s[0:1], vcc
        0xBF85_0001,            // s_cbranch_scc1 +1
        vop1(1, 2, 0xF2),       // v_mov_b32 v2, 1.0
        sop1(0x04, 0x7E, 0),    // s_mov_b64 exec, s[0:1]
    ];
    isa.extend_from_slice(&exp_inst(0, 0x1, 2, 0, 0, 0, false, true, false));
    isa.push(S_ENDPGM);
    let dxil = wrap_fssm_in_nobc_dxil(0, &build_fssm_image(&isa, 3));
    let dxbc = build_dxbc_container(&[(b"ISG1", &ps_isg), (b"OSG1", &ps_osg), (b"DXIL", &dxil)]);
    let container = parse_dxbc_container(&dxbc).expect("parse W64 PS DXBC");

    let compiled =
        compile_nobc_fssm_to_spirv_with_meta(&container, &dxil, ShaderStage::Fragment, None)
            .expect("Wave64 fragment shader compiles");
    assert_eq!(compiled.words[0], SPIRV_MAGIC);
    assert_eq!(compiled.required_subgroup_size, Some(64));
    assert_eq!(
        validate_with_spirv_val(&compiled.words),
        None,
        "Wave64 fragment spirv-val"
    );
}

#[test]
fn fragment_sv_position_at_v2_without_barycentrics_compiles_and_validates() {
    const BUILTIN_FRAG_COORD: u32 = 15;
    // SV_Position.xy (rw_mask=0x3), NO v_interp_p1/p2 barycentrics, reading (v2, v3).
    let isg = build_sig1_chunk_rw(&[("SV_Position", 0, 1, 3, 0, 0xF, 0x3)]);
    let mut isa = vec![
        vop1(1, 6, 0x100 + 2), // v_mov_b32 v6, v2 (FragCoord.x)
        vop1(1, 7, 0x100 + 3), // v_mov_b32 v7, v3 (FragCoord.y)
    ];
    isa.extend_from_slice(&exp_inst(0, 0x3, 6, 7, 0, 0, false, true, false));
    isa.push(S_ENDPGM);
    let spv =
        compile_ps_with_isg(&isg, &isa).expect("no-bary SV_Position.xy at (v2, v3) must compile");
    assert_eq!(spv[0], SPIRV_MAGIC);
    assert!(has_builtin_decoration(&spv, BUILTIN_FRAG_COORD));
    let idx = frag_coord_extract_indices(&spv);
    assert!(idx.contains(&0), "expected FragCoord.x: {idx:?}");
    assert!(idx.contains(&1), "expected FragCoord.y: {idx:?}");
    assert_eq!(
        validate_with_spirv_val(&spv),
        None,
        "no-bary SV_Position.xy at (v2, v3) spirv-val"
    );
}

#[test]
fn fragment_conditional_scratch_phi_and_v_movrel_compile_and_validate() {
    let ps_isg = build_sig1_chunk_rw(&[("TEXCOORD", 0, 0, 3, 0, 0x3, 0x3)]);

    // 1. Conditional write to scratch VGPR v12 merged through a phi.
    let mut isa_phi = vec![
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        0x7D88_0484,         // v_cmp_gt_u32 vcc, 4, v2
        sop1(0x3C, 0, 0x7E), // s_and_saveexec_b32 s0, exec_lo
        0xBF88_0001,         // s_cbranch_execz +1
        vop1(1, 12, 0xF2),   // v_mov_b32 v12, 1.0 (written only on taken branch)
        sop1(0x03, 0x7E, 0), // s_mov_b32 exec_lo, s0
        vop1(1, 4, 0x100 + 12),
    ];
    isa_phi.extend_from_slice(&exp_inst(0, 0x1, 4, 0, 0, 0, false, true, false));
    isa_phi.push(S_ENDPGM);
    let spv_phi = compile_ps_with_isg(&ps_isg, &isa_phi)
        .expect("fragment shader with conditional scratch VGPR phi compiles");
    assert_eq!(spv_phi[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&spv_phi),
        None,
        "fragment conditional scratch phi spirv-val"
    );

    // 2. Indexed local array via v_movreld_b32 + v_movrels_b32 on v8..
    let mut isa_movrel = vec![
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vop1(1, 0, 0x80), // overwrite v0 after interp so v_movrels_b32 doesn't read raw bary
        sop1(0x03, 124, 0x80), // s_mov_b32 m0, 0
        vop1(1, 6, 0xF2), // v_mov_b32 v6, 1.0
        vop1(1, 8, 0x80), // v_mov_b32 v8, 0
        vop1(1, 9, 0xF0), // v_mov_b32 v9, 0.5
        vop1(0x42, 8, 0x106), // v_movreld_b32 v8, v6
        vop1(0x43, 4, 0x108), // v_movrels_b32 v4, v8
    ];
    isa_movrel.extend_from_slice(&exp_inst(0, 0x1, 4, 0, 0, 0, false, true, false));
    isa_movrel.push(S_ENDPGM);
    let spv_movrel = compile_ps_with_isg(&ps_isg, &isa_movrel)
        .expect("fragment shader with v_movreld_b32 + v_movrels_b32 on v8.. compiles");
    assert_eq!(spv_movrel[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&spv_movrel),
        None,
        "fragment v_movreld/v_movrels spirv-val"
    );
}

#[test]
fn fragment_per_ssa_m0_elision_elides_vintrp_and_rejects_shared_movreld() {
    let ps_isg = build_sig1_chunk_rw(&[("TEXCOORD", 0, 0, 3, 0, 0x3, 0x3)]);
    let ps_osg = build_sig1_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    let t1_records = [[0, 0, 1, 0, 0]]; // covers s0 only; s10 (PRIM_MASK) is uncovered

    // Positive: entry `s_mov_b32 m0, s10` feeds only `v_interp_*`, while a
    // distinct later `s_mov_b32 m0, 0` feeds `v_movreld_b32` + `v_movrels_b32`.
    let mut isa_ok = vec![
        s_mov_b32(124, 10), // m0_val_1 (PRIM_MASK, v_interp only -> elided)
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vop1(1, 0, 0x80), // overwrite v0 after interp so v_movrels_b32 doesn't read raw bary
        sop1(0x03, 124, 0x80), // m0_val_2 = 0 (v_movrel only -> kept)
        vop1(1, 8, 0x80),
        vop1(1, 9, 0xF0),
        vop1(0x42, 8, 0x102), // v_movreld_b32 v8, v2
        vop1(0x43, 4, 0x108), // v_movrels_b32 v4, v8
    ];
    isa_ok.extend_from_slice(&exp_inst(0, 0x1, 4, 0, 0, 0, false, true, false));
    isa_ok.push(S_ENDPGM);
    let dxil_ok = wrap_fssm_in_nobc_dxil(
        0,
        &build_fssm_image_with_table1(&isa_ok, 3, &t1_records, None, None, None),
    );
    let dxbc_ok =
        build_dxbc_container(&[(b"ISG1", &ps_isg), (b"OSG1", &ps_osg), (b"DXIL", &dxil_ok)]);
    let c_ok = parse_dxbc_container(&dxbc_ok).expect("parse per-SSA m0 PS DXBC");
    let spv_ok = compile_nobc_fssm_to_spirv(&c_ok, &dxil_ok, ShaderStage::Fragment, None)
        .expect("entry s_mov_b32 m0, s10 for v_interp must be elided despite later m0 overwrite");
    assert_eq!(spv_ok[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&spv_ok),
        None,
        "per-SSA m0 elision spirv-val"
    );

    // Negative: SAME `m0` SSA value flows into `v_movreld_b32` -> must fail closed.
    let mut isa_bad = vec![
        s_mov_b32(124, 10), // m0_val_1 (shared with v_movreld -> MUST NOT elide)
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vop1(1, 0, 0x80),
        vop1(1, 8, 0x80),
        vop1(1, 9, 0xF0),
        vop1(0x42, 8, 0x102), // v_movreld_b32 v8, v2 (reads m0_val_1!)
        vop1(0x43, 4, 0x108), // v_movrels_b32 v4, v8
    ];
    isa_bad.extend_from_slice(&exp_inst(0, 0x1, 4, 0, 0, 0, false, true, false));
    isa_bad.push(S_ENDPGM);
    let dxil_bad = wrap_fssm_in_nobc_dxil(
        0,
        &build_fssm_image_with_table1(&isa_bad, 3, &t1_records, None, None, None),
    );
    let dxbc_bad =
        build_dxbc_container(&[(b"ISG1", &ps_isg), (b"OSG1", &ps_osg), (b"DXIL", &dxil_bad)]);
    let c_bad = parse_dxbc_container(&dxbc_bad).expect("parse shared m0 PS DXBC");
    assert!(matches!(
        compile_nobc_fssm_to_spirv(&c_bad, &dxil_bad, ShaderStage::Fragment, None),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM user SGPR binding layout unavailable: uncovered SGPR read"
        ))
    ));
}

#[test]
fn fragment_direct_read_of_unwritten_high_vgpr_fails_closed() {
    let ps_isg = build_sig1_chunk_rw(&[("TEXCOORD", 0, 0, 3, 0, 0x3, 0x3)]);

    // 1. Direct read of unwritten-at-read v6 that is written later in the shader.
    let mut isa_read_before_write = vec![
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vop1(1, 4, 0x100 + 6), // direct read of entry v6 (unwritten here!)
        vop1(1, 6, 0xF2),      // later write to v6
    ];
    isa_read_before_write.extend_from_slice(&exp_inst(0, 0x1, 4, 0, 0, 0, false, true, false));
    isa_read_before_write.push(S_ENDPGM);
    assert!(matches!(
        compile_ps_with_isg(&ps_isg, &isa_read_before_write),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM fragment VGPR input mapping unavailable"
        ))
    ));

    // 2. Direct read of unwritten v6 alongside an unrelated v_movreld_b32 targeting v10.
    let mut isa_unrelated_movreld = vec![
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vop1(1, 0, 0x80),      // overwrite v0 after interp
        sop1(0x03, 124, 0x80), // s_mov_b32 m0, 0
        vop1(1, 4, 0x100 + 6), // direct read of entry v6 (unrelated to v10 window!)
        vop1(1, 10, 0x80),     // v_mov_b32 v10, 0
        vop1(0x42, 10, 0x102), // v_movreld_b32 v10, v2 (targets v10.., not v6)
        vop1(0x43, 5, 0x100 + 10),
    ];
    isa_unrelated_movreld.extend_from_slice(&exp_inst(0, 0x3, 4, 5, 0, 0, false, true, false));
    isa_unrelated_movreld.push(S_ENDPGM);
    assert!(matches!(
        compile_ps_with_isg(&ps_isg, &isa_unrelated_movreld),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM fragment VGPR input mapping unavailable"
        ))
    ));
}

#[test]
fn fragment_movrel_indirect_write_tightened_fails_closed() {
    let ps_isg = build_sig1_chunk_rw(&[("TEXCOORD", 0, 0, 3, 0, 0x3, 0x3)]);

    // 1. Lone v_movreld_b32 v8, v6 with no direct write to v8 must not self-prove v8.
    let mut isa_lone_movreld = vec![
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vop1(1, 0, 0x80),
        sop1(0x03, 124, 0x80), // s_mov_b32 m0, 0
        vop1(1, 6, 0xF2),      // v_mov_b32 v6, 1.0
        vop1(0x42, 8, 0x106),  // v_movreld_b32 v8, v6 (no prior write to v8!)
    ];
    isa_lone_movreld.extend_from_slice(&exp_inst(0, 0x1, 8, 0, 0, 0, false, true, false));
    isa_lone_movreld.push(S_ENDPGM);
    assert!(matches!(
        compile_ps_with_isg(&ps_isg, &isa_lone_movreld),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM fragment VGPR input mapping unavailable"
        ))
    ));

    // 2. Indirect write at lower base v6 must not prove uninitialized v8 window.
    //    Ordered after `v_movrels_b32 v4, v8` so `gfx10-spv` exposes entry `v8`
    //    on the read (under the old `d <= reg` check, `v6 <= v8` falsely passed).
    let mut isa_lower_base = vec![
        vintrp(0, 2, 0, 0, 0),
        vintrp(1, 2, 0, 0, 1),
        vop1(1, 0, 0x80),
        sop1(0x03, 124, 0x80), // s_mov_b32 m0, 0
        vop1(0x43, 4, 0x108),  // v_movrels_b32 v4, v8 (unwritten base 8)
        vop1(1, 6, 0x80),      // v_mov_b32 v6, 0
        vop1(0x42, 6, 0x102),  // v_movreld_b32 v6, v2 (base 6 < 8)
    ];
    isa_lower_base.extend_from_slice(&exp_inst(0, 0x1, 4, 0, 0, 0, false, true, false));
    isa_lower_base.push(S_ENDPGM);
    let res_lower = compile_ps_with_isg(&ps_isg, &isa_lower_base);
    assert!(
        matches!(
            res_lower,
            Err(ShaderBridgeError::Unsupported(
                "NOBC FSSM fragment VGPR input mapping unavailable"
            ))
        ),
        "unexpected result for isa_lower_base: {res_lower:?}"
    );
}

fn has_spirv_capability(words: &[u32], capability: u32) -> bool {
    const OP_CAPABILITY: u16 = 17;
    let mut i = 5usize;
    while i < words.len() {
        let op = (words[i] & 0xFFFF) as u16;
        let count = (words[i] >> 16) as usize;
        if count == 0 || i + count > words.len() {
            break;
        }
        if op == OP_CAPABILITY && count >= 2 && words[i + 1] == capability {
            return true;
        }
        i += count;
    }
    false
}

#[test]
fn fragment_raw_barycentric_read_emits_fragment_barycentric_khr() {
    const CAP_FRAGMENT_BARYCENTRIC_KHR: u32 = 5284;
    let ps_isg = build_sig1_chunk_rw(&[("TEXCOORD", 0, 0, 3, 0, 0x3, 0x3)]);

    // Interpolate attr0.x using (v0, v1) AND read raw v0/v1 directly into export.
    let mut raw_bary_isa = vec![
        vintrp(0, 2, 0, 0, 0), // v_interp_p1_f32 v2, v0, attr0.x
        vintrp(1, 2, 0, 0, 1), // v_interp_p2_f32 v2, v1, attr0.x
    ];
    raw_bary_isa.extend_from_slice(&exp_inst(0, 0x7, 0, 1, 2, 0, false, true, false));
    raw_bary_isa.push(S_ENDPGM);
    let spv = compile_ps_with_isg(&ps_isg, &raw_bary_isa)
        .expect("fragment raw barycentric read compiles with ParamWidths::with_raw_barycentrics");
    assert_eq!(spv[0], SPIRV_MAGIC);
    assert!(
        has_spirv_capability(&spv, CAP_FRAGMENT_BARYCENTRIC_KHR),
        "expected FragmentBarycentricKHR capability for raw barycentric read"
    );
    assert_eq!(
        validate_with_spirv_val(&spv),
        None,
        "raw barycentric PS spirv-val"
    );

    // Non-raw-barycentric PS must NOT emit FragmentBarycentricKHR.
    let mut plain_isa = vec![
        vintrp(0, 2, 0, 0, 0), // v_interp_p1_f32 v2, v0, attr0.x
        vintrp(1, 2, 0, 0, 1), // v_interp_p2_f32 v2, v1, attr0.x
    ];
    plain_isa.extend_from_slice(&exp_inst(0, 0x1, 2, 0, 0, 0, false, true, false));
    plain_isa.push(S_ENDPGM);
    let plain_spv =
        compile_ps_with_isg(&ps_isg, &plain_isa).expect("plain interpolated PS compiles");
    assert_eq!(plain_spv[0], SPIRV_MAGIC);
    assert!(
        !has_spirv_capability(&plain_spv, CAP_FRAGMENT_BARYCENTRIC_KHR),
        "plain interpolated PS must not emit FragmentBarycentricKHR"
    );
    assert_eq!(
        validate_with_spirv_val(&plain_spv),
        None,
        "plain interpolated PS spirv-val"
    );
}

#[test]
fn fragment_dpp_helper_lane_falls_back_to_approximate() {
    // Cross-quad fi=0 DPP inside s_wqm triggers `"dpp helper lane"` under Strict,
    // and compiles cleanly via the strict-first Approximate fallback.
    let ps_isg = build_sig1_chunk_rw(&[("SV_Position", 0, 1, 3, 0, 0xF, 0x1)]);
    let dpp16_row_shl1_fi0 = (0xFu32 << 28) | (0xFu32 << 24) | (0x101u32 << 8);
    let mut isa = vec![
        sop1(0x0A, 126, 126), // s_wqm_b64 exec, exec
        vop1(0x01, 1, 0x80),  // v_mov_b32 v1, 0
        0x7E02_02FA,          // v_mov_b32_dpp v1, v0 row_shl:1 fi:0
        dpp16_row_shl1_fi0,
    ];
    isa.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, false, true, true));
    isa.push(S_ENDPGM);
    let spv = compile_ps_with_isg(&ps_isg, &isa)
        .expect("fragment DPP helper lane compiles via Approximate fallback");
    assert_eq!(spv[0], SPIRV_MAGIC);
    assert!(
        has_builtin_decoration(&spv, 23),
        "expected HelperInvocation decoration under Approximate fallback"
    );
    assert_eq!(
        validate_with_spirv_val(&spv),
        None,
        "fragment DPP Approximate fallback spirv-val"
    );
}

#[test]
fn compute_bvh64_intersect_ray_falls_back_to_stub_miss() {
    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 1)],
        }],
        static_samplers: Vec::new(),
    };
    // Table 1 entry: kind=3 descriptor table pointer (param=0, dw=1, sgpr=4).
    let t1_records = [[3, 0x00, 1, 0, 4]];
    let mut isa = vec![s_mov_b32(8, 4), s_mov_b32(9, 0x80)];
    isa.extend_from_slice(&s_load_dwordx4(12, 8, 0));
    for reg in 1..=9u32 {
        isa.push(vop1(0x01, reg, 0x80)); // v_mov_b32 vN, 0
    }
    isa.push(0xF19C_9F01);
    isa.push(0x4003_1001); // image_bvh64_intersect_ray v[16:19], v[1:9], s[12:15] dmask:0xf unorm r128 a16
    isa.push(S_ENDPGM);
    isa.push(S_CODE_END);

    let fssm = build_compute_fssm_image(0x008A, 32, &isa, &t1_records);
    let dxil = wrap_fssm_in_nobc_dxil(5, &fssm);
    let dxbc = build_dxbc_container(&[(b"DXIL", &dxil)]);
    let container = parse_dxbc_container(&dxbc).expect("parse BVH64 CS DXBC");

    let spv = compile_nobc_fssm_to_spirv(&container, &dxil, ShaderStage::Compute, Some(&rs))
        .expect("compute image_bvh64_intersect_ray compiles via StubMiss fallback");
    assert_eq!(spv[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&spv),
        None,
        "compute BVH64 StubMiss fallback spirv-val"
    );
}

#[test]
fn compute_permlane_unlaunched_lane_falls_back_to_approximate() {
    // Partial wave (local_size=[16,1,1]) with s_or_saveexec_b64 + v_permlanex16_b32 fi:1
    // refuses `"permlane unlaunched lane"` under Strict and compiles under Approximate.
    let isa = [
        0x7E00_0280u32, // v_mov_b32 v0, 0
        0x7E02_0285,    // v_mov_b32 v1, 5
        0xBE8E_25C1,    // s_or_saveexec_b64 s[14:15], -1
        0xD778_0802,    // v_permlanex16_b32 v2, v1, 0, 0 fi:1
        (128 << 18) | (128 << 9) | 257,
        S_ENDPGM,
        S_CODE_END,
    ];
    let fssm = build_compute_fssm_image(0x0000, 16, &isa, &[]);
    let dxil = wrap_fssm_in_nobc_dxil(5, &fssm);
    let dxbc = build_dxbc_container(&[(b"DXIL", &dxil)]);
    let container = parse_dxbc_container(&dxbc).expect("parse permlane CS DXBC");

    let spv = compile_nobc_fssm_to_spirv(&container, &dxil, ShaderStage::Compute, None)
        .expect("compute permlane unlaunched lane compiles via Approximate fallback");
    assert_eq!(spv[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&spv),
        None,
        "compute permlane Approximate fallback spirv-val"
    );
}

#[test]
fn strict_passing_compute_and_fragment_stay_minimal_and_unsupported_fails_closed() {
    // Strict-passing Fragment emits no HelperInvocation (23) and no FragmentBarycentricKHR (5284).
    const BUILTIN_HELPER_INVOCATION: u32 = 23;
    const CAP_FRAGMENT_BARYCENTRIC_KHR: u32 = 5284;
    let ps_isg = build_sig1_chunk_rw(&[("TEXCOORD", 0, 0, 3, 0, 0x3, 0x3)]);
    let mut ps_isa = vec![vintrp(0, 2, 0, 0, 0), vintrp(1, 2, 0, 0, 1)];
    ps_isa.extend_from_slice(&exp_inst(0, 0x1, 2, 0, 0, 0, false, true, false));
    ps_isa.push(S_ENDPGM);
    let ps_spv = compile_ps_with_isg(&ps_isg, &ps_isa).expect("strict PS compiles");
    assert_eq!(ps_spv[0], SPIRV_MAGIC);
    assert!(
        !has_builtin_decoration(&ps_spv, BUILTIN_HELPER_INVOCATION),
        "strict PS must not gain HelperInvocation decoration"
    );
    assert!(
        !has_spirv_capability(&ps_spv, CAP_FRAGMENT_BARYCENTRIC_KHR),
        "strict PS must not gain FragmentBarycentricKHR capability"
    );
    assert_eq!(
        validate_with_spirv_val(&ps_spv),
        None,
        "strict PS spirv-val"
    );

    // Genuinely unsupported emission error (invalid BVH dmask=0x1, which StubMiss still refuses)
    // must fail closed with ShaderBridgeError::Gfx10Spv(_).
    let mut bad_bvh_isa = vec![
        s_mov_b32(12, 0x80),
        s_mov_b32(13, 0x80),
        s_mov_b32(14, 0x80),
        s_mov_b32(15, 0xFF),
        0x8000_0000, // TYPE = 8 (BVH) in T# dword 3
    ];
    for reg in 1..=9u32 {
        bad_bvh_isa.push(vop1(0x01, reg, 0x80));
    }
    bad_bvh_isa.push(0xF19C_9101); // dmask:0x1 (invalid for BVH64)
    bad_bvh_isa.push(0x4003_1001);
    bad_bvh_isa.push(S_ENDPGM);
    bad_bvh_isa.push(S_CODE_END);
    let bad_fssm = build_compute_fssm_image(0x0000, 32, &bad_bvh_isa, &[]);
    let bad_dxil = wrap_fssm_in_nobc_dxil(5, &bad_fssm);
    let bad_dxbc = build_dxbc_container(&[(b"DXIL", &bad_dxil)]);
    let bad_container = parse_dxbc_container(&bad_dxbc).expect("parse bad BVH64 CS DXBC");
    assert!(matches!(
        compile_nobc_fssm_to_spirv(&bad_container, &bad_dxil, ShaderStage::Compute, None),
        Err(ShaderBridgeError::Gfx10Spv(_))
    ));
}

const FSSM_FALLBACK_DIAG_CHILD_ENV: &str = "NYXIA_FSSM_FALLBACK_DIAG_CHILD";

#[test]
fn fssm_fallback_diag_and_counters_child_runner() {
    if std::env::var_os(FSSM_FALLBACK_DIAG_CHILD_ENV).is_none() {
        return;
    }
    assert_eq!(MAX_FSSM_FALLBACK_DIAG_LINES, 64);
    let before = fssm_emit_counters();
    assert_eq!(
        (
            before.strict_ok,
            before.approx_fallback_ok,
            before.bvh_software_ok,
            before.approx_and_bvh_software_ok,
            before.bvh_stub_fallback_ok,
            before.approx_and_bvh_stub_ok
        ),
        (0, 0, 0, 0, 0, 0)
    );

    // 1. Strict-passing Fragment (must NOT emit fssm_fallback_diag).
    let ps_isg = build_sig1_chunk_rw(&[("TEXCOORD", 0, 0, 3, 0, 0x3, 0x3)]);
    let mut ps_isa = vec![vintrp(0, 2, 0, 0, 0), vintrp(1, 2, 0, 0, 1)];
    ps_isa.extend_from_slice(&exp_inst(0, 0x1, 2, 0, 0, 0, false, true, false));
    ps_isa.push(S_ENDPGM);
    compile_ps_with_isg(&ps_isg, &ps_isa).expect("strict PS");

    // 2. Fragment DPP helper lane (run twice -> must dedupe to 1 diag line, count 2).
    let dpp_isg = build_sig1_chunk_rw(&[("SV_Position", 0, 1, 3, 0, 0xF, 0x1)]);
    let dpp16_row_shl1_fi0 = (0xFu32 << 28) | (0xFu32 << 24) | (0x101u32 << 8);
    let mut dpp_isa = vec![
        sop1(0x0A, 126, 126),
        vop1(0x01, 1, 0x80),
        0x7E02_02FA,
        dpp16_row_shl1_fi0,
    ];
    dpp_isa.extend_from_slice(&exp_inst(0, 0xF, 1, 1, 1, 1, false, true, true));
    dpp_isa.push(S_ENDPGM);
    for _ in 0..2 {
        compile_ps_with_isg(&dpp_isg, &dpp_isa).expect("dpp PS approx");
    }

    // 3. Compute BVH64 with root_sig -> default BvhMode::Software (`bvh_software_ok`, NOT a fallback).
    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 1)],
        }],
        static_samplers: Vec::new(),
    };
    let t1_records = [[3, 0x00, 1, 0, 4]];
    let mut bvh_isa = vec![s_mov_b32(8, 4), s_mov_b32(9, 0x80)];
    bvh_isa.extend_from_slice(&s_load_dwordx4(12, 8, 0));
    for reg in 1..=9u32 {
        bvh_isa.push(vop1(0x01, reg, 0x80));
    }
    bvh_isa.push(0xF19C_9F01);
    bvh_isa.push(0x4003_1001);
    bvh_isa.push(S_ENDPGM);
    bvh_isa.push(S_CODE_END);
    let bvh_fssm = build_compute_fssm_image(0x008A, 32, &bvh_isa, &t1_records);
    let bvh_dxil = wrap_fssm_in_nobc_dxil(5, &bvh_fssm);
    let bvh_dxbc = build_dxbc_container(&[(b"DXIL", &bvh_dxil)]);
    let bvh_container = parse_dxbc_container(&bvh_dxbc).unwrap();
    compile_nobc_fssm_to_spirv(&bvh_container, &bvh_dxil, ShaderStage::Compute, Some(&rs))
        .expect("bvh CS software");

    // 4. Compute permlane only -> approx.
    let perm_isa = [
        0x7E00_0280u32,
        0x7E02_0285,
        0xBE8E_25C1,
        0xD778_0802,
        (128 << 18) | (128 << 9) | 257,
        S_ENDPGM,
        S_CODE_END,
    ];
    let perm_fssm = build_compute_fssm_image(0x0000, 16, &perm_isa, &[]);
    let perm_dxil = wrap_fssm_in_nobc_dxil(5, &perm_fssm);
    let perm_dxbc = build_dxbc_container(&[(b"DXIL", &perm_dxil)]);
    let perm_container = parse_dxbc_container(&perm_dxbc).unwrap();
    compile_nobc_fssm_to_spirv(&perm_container, &perm_dxil, ShaderStage::Compute, None)
        .expect("perm CS");

    // 5. Compute BVH64 + permlane with root_sig -> approx+bvh_software.
    let mut both_isa = vec![s_mov_b32(8, 4), s_mov_b32(9, 0x80)];
    both_isa.extend_from_slice(&s_load_dwordx4(12, 8, 0));
    for reg in 0..=9u32 {
        both_isa.push(vop1(0x01, reg, 0x80));
    }
    both_isa.push(0xF19C_9F01);
    both_isa.push(0x4003_1001);
    both_isa.push(0xBE8E_25C1);
    both_isa.push(0xD778_0802);
    both_isa.push((128 << 18) | (128 << 9) | 257);
    both_isa.push(S_ENDPGM);
    both_isa.push(S_CODE_END);
    let both_fssm = build_compute_fssm_image(0x008A, 16, &both_isa, &t1_records);
    let both_dxil = wrap_fssm_in_nobc_dxil(5, &both_fssm);
    let both_dxbc = build_dxbc_container(&[(b"DXIL", &both_dxil)]);
    let both_container = parse_dxbc_container(&both_dxbc).unwrap();
    compile_nobc_fssm_to_spirv(&both_container, &both_dxil, ShaderStage::Compute, Some(&rs))
        .expect("bvh+perm CS software");

    // 6. Compute BVH64 without root_sig -> bvh_stub (no root sig for VA table -> StubMiss).
    let mut bvh_no_rs_isa = vec![
        s_mov_b32(12, 0x80),
        s_mov_b32(13, 0x80),
        s_mov_b32(14, 0x80),
        s_mov_b32(15, 0xFF),
        0x8000_0000,
    ];
    for reg in 1..=9u32 {
        bvh_no_rs_isa.push(vop1(0x01, reg, 0x80));
    }
    bvh_no_rs_isa.push(0xF19C_9F01);
    bvh_no_rs_isa.push(0x4003_1001);
    bvh_no_rs_isa.push(S_ENDPGM);
    bvh_no_rs_isa.push(S_CODE_END);
    let bvh_no_rs_fssm = build_compute_fssm_image(0x0000, 32, &bvh_no_rs_isa, &[]);
    let bvh_no_rs_dxil = wrap_fssm_in_nobc_dxil(5, &bvh_no_rs_fssm);
    let bvh_no_rs_dxbc = build_dxbc_container(&[(b"DXIL", &bvh_no_rs_dxil)]);
    let bvh_no_rs_container = parse_dxbc_container(&bvh_no_rs_dxbc).unwrap();
    compile_nobc_fssm_to_spirv(
        &bvh_no_rs_container,
        &bvh_no_rs_dxil,
        ShaderStage::Compute,
        None,
    )
    .expect("bvh CS no root_sig -> stub");

    // 7. Compute BVH64 + permlane with explicit force_bvh_stub -> approx+bvh_stub.
    nyxia_d3d12::nobc_fssm::compile_nobc_fssm_to_spirv_with_options_meta(
        &both_container,
        &both_dxil,
        ShaderStage::Compute,
        Some(&rs),
        nyxia_d3d12::shader::ShaderCompileOptions {
            force_bvh_stub: true,
            ..nyxia_d3d12::shader::ShaderCompileOptions::default()
        },
    )
    .expect("bvh+perm CS forced stub");

    let after = fssm_emit_counters();
    assert_eq!(after.strict_ok, 1, "strict_ok count");
    assert_eq!(after.approx_fallback_ok, 3, "approx_fallback_ok count");
    assert_eq!(after.bvh_software_ok, 1, "bvh_software_ok count");
    assert_eq!(
        after.approx_and_bvh_software_ok, 1,
        "approx_and_bvh_software_ok count"
    );
    assert_eq!(after.bvh_stub_fallback_ok, 1, "bvh_stub_fallback_ok count");
    assert_eq!(
        after.approx_and_bvh_stub_ok, 1,
        "approx_and_bvh_stub_ok count"
    );
}

const FSSM_FORCE_BVH_STUB_CHILD_ENV: &str = "NYXIA_FSSM_FORCE_BVH_STUB_CHILD";

#[test]
fn fssm_force_bvh_stub_env_child_runner() {
    if std::env::var_os(FSSM_FORCE_BVH_STUB_CHILD_ENV).is_none() {
        return;
    }
    assert!(nyxia_d3d12::fssm_force_bvh_stub_enabled());
    let before = fssm_emit_counters();
    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Table {
            shader_register: 0,
            register_space: 0,
            ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 1)],
        }],
        static_samplers: Vec::new(),
    };
    let t1_records = [[3, 0x00, 1, 0, 4]];
    let mut bvh_isa = vec![s_mov_b32(8, 4), s_mov_b32(9, 0x80)];
    bvh_isa.extend_from_slice(&s_load_dwordx4(12, 8, 0));
    for reg in 1..=9u32 {
        bvh_isa.push(vop1(0x01, reg, 0x80));
    }
    bvh_isa.push(0xF19C_9F01);
    bvh_isa.push(0x4003_1001);
    bvh_isa.push(S_ENDPGM);
    bvh_isa.push(S_CODE_END);
    let bvh_fssm = build_compute_fssm_image(0x008A, 32, &bvh_isa, &t1_records);
    let bvh_dxil = wrap_fssm_in_nobc_dxil(5, &bvh_fssm);
    let bvh_dxbc = build_dxbc_container(&[(b"DXIL", &bvh_dxil)]);
    let bvh_container = parse_dxbc_container(&bvh_dxbc).unwrap();
    let spv =
        compile_nobc_fssm_to_spirv(&bvh_container, &bvh_dxil, ShaderStage::Compute, Some(&rs))
            .expect("NYXIA_FORCE_BVH_STUB=1 compiles via StubMiss");
    let meta =
        nyxia_d3d12::pipeline::parse_compute_spirv_meta_with_roots(&spv, Some(&rs.parameters));
    assert!(
        !meta.uses_va_translated_bda,
        "NYXIA_FORCE_BVH_STUB=1 must keep StubMiss without VA table rewrite"
    );
    let after = fssm_emit_counters();
    assert_eq!(
        after.bvh_software_ok, before.bvh_software_ok,
        "StubMiss must NEVER increment bvh_software_ok"
    );
    assert_eq!(
        after.bvh_stub_fallback_ok,
        before.bvh_stub_fallback_ok + 1,
        "NYXIA_FORCE_BVH_STUB=1 must increment bvh_stub_fallback_ok"
    );
}

#[test]
fn fssm_force_bvh_stub_env_overrides_software_default() {
    let exe = std::env::current_exe().expect("current test executable");
    let out = Command::new(exe)
        .args([
            "--exact",
            "fssm_force_bvh_stub_env_child_runner",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(FSSM_FORCE_BVH_STUB_CHILD_ENV, "1")
        .env("NYXIA_FORCE_BVH_STUB", "1")
        .output()
        .expect("spawn child test");
    assert!(
        out.status.success(),
        "child failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr),
    );
}

#[test]
fn fssm_fallback_diag_and_counters_track_strict_vs_fallback() {
    let exe = std::env::current_exe().expect("current test executable");
    let out = Command::new(exe)
        .args([
            "--exact",
            "fssm_fallback_diag_and_counters_child_runner",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(FSSM_FALLBACK_DIAG_CHILD_ENV, "1")
        .env("NYXIA_TRACE_D3D12", "1")
        .output()
        .expect("spawn child test");
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "child failed:\nstdout:\n{}\nstderr:\n{stderr}",
        String::from_utf8_lossy(&out.stdout),
    );
    let lines: Vec<&str> = stderr
        .lines()
        .filter(|l| l.starts_with("[nyxia-d3d12] fssm_fallback_diag "))
        .collect();
    assert_eq!(
        lines.len(),
        5,
        "expected exactly 5 deduplicated fssm_fallback_diag lines:\n{stderr}"
    );
    for line in &lines {
        assert_diag_privacy_invariants(line, "[nyxia-d3d12] fssm_fallback_diag ");
    }
    assert!(
        lines
            .iter()
            .any(|l| l.contains("stage=fragment mode=approx strict_err="))
    );
    assert!(
        lines
            .iter()
            .any(|l| l.contains("stage=compute mode=approx+bvh_software strict_err="))
    );
    assert!(
        lines
            .iter()
            .any(|l| l.contains("stage=compute mode=bvh_stub strict_err="))
    );
    assert!(
        lines
            .iter()
            .any(|l| l.contains("stage=compute mode=approx strict_err="))
    );
    assert!(
        lines
            .iter()
            .any(|l| l.contains("stage=compute mode=approx+bvh_stub strict_err="))
    );
}

#[test]
fn compute_masked_image_sample_initial_gate_retries_approximate() {
    // Lane-varying mask stored inside the T# descriptor range triggers the
    // initial `"masked image sample"` gate under Strict (image.rs:1131, NOT
    // `"masked image sample helper lane"`). Retrying under Approximate must
    // advance past `"masked image sample"` and reach the later `"raw mask read"`
    // descriptor refusal (proving the fallback predicate matches the initial gate
    // while still failing closed on a genuinely invalid mask descriptor).
    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 16,
        }],
        static_samplers: Vec::new(),
    };
    // Table 1 entry: kind=0 root constants (param=0, dw=16, sgpr=4..=19).
    let t1_records = [[0, 0, 16, 0, 4]];
    let isa = [
        0x7E08_0280u32, // v_mov_b32 v4, 0
        0x7E0A_0280,    // v_mov_b32 v5, 0
        0x7D88_0088,    // v_cmp_gt_u32 vcc, 8, v0
        0xBE88_246A,    // s_and_saveexec_b64 s[8:9], vcc (lands in T# s[8:15])
        0xF080_0F08,    // image_sample v[6:9], v[4:5], s[8:15], s[16:19] dmask:0xf dim:2D
        0x0082_0604,
        S_ENDPGM,
        S_CODE_END,
    ];
    let fssm = build_compute_fssm_image(0x0000, 32, &isa, &t1_records);
    let dxil = wrap_fssm_in_nobc_dxil(5, &fssm);
    let dxbc = build_dxbc_container(&[(b"DXIL", &dxil)]);
    let container = parse_dxbc_container(&dxbc).expect("parse masked sample CS DXBC");

    let err = compile_nobc_fssm_to_spirv(&container, &dxil, ShaderStage::Compute, Some(&rs))
        .expect_err("raw mask descriptor must still fail closed after bypassing initial gate");
    assert!(
        matches!(
            err,
            ShaderBridgeError::Gfx10Spv(gfx10_spv::ShaderError::Unsupported {
                what: "raw mask read",
                ..
            })
        ),
        "expected Approximate retry to advance past 'masked image sample' to 'raw mask read', got {err:?}"
    );
}

#[test]
fn fragment_masked_image_sample_helper_lane_falls_back_to_approximate() {
    // Unfaithful global_load_dword (with a global_store_dword in the same shader)
    // feeding a narrowed-EXEC implicit image_sample triggers
    // `"masked image sample helper lane"` under Strict and compiles cleanly via
    // the strict-first Approximate fallback.
    let ps_isg = build_sig1_chunk_rw(&[("SV_Position", 0, 1, 3, 0, 0xF, 0x1)]);
    let ps_osg = build_sig1_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 16,
        }],
        static_samplers: Vec::new(),
    };
    let ud_entries = [FssmUserDataEntry {
        param_index: 0,
        dword_count: 16,
        root_dword_offset: 0,
        sgpr_start: 0,
        flags: 0,
    }];
    let mut isa = vec![
        sop1(0x04, 12, 126),  // s_mov_b64 s[12:13], exec
        sop1(0x0A, 126, 126), // s_wqm_b64 exec, exec
        vop1(0x01, 2, 0x80),  // v_mov_b32 v2, 0
        0xDC30_8000,          // global_load_dword v4, v2, s[14:15]
        0x040E_0002,
        vop1(0x01, 5, 0xF0),      // v_mov_b32 v5, 0.5
        sop2(0x0F, 126, 126, 12), // s_and_b64 exec, exec, s[12:13]
        0xDC70_8000,              // global_store_dword v2, v5, s[14:15]
        0x000E_0502,
        0x7C00_0000 | (0xD2 << 17) | (5 << 9) | 128, // v_cmpx_lt_f32 0, v5 (narrow EXEC)
        0xF080_0F08, // image_sample v[6:9], v[4:5], s[0:7], s[8:11] dim:2D
        0x0040_0604,
    ];
    isa.extend_from_slice(&exp_inst(0, 0xF, 6, 7, 8, 9, false, true, true));
    isa.push(S_ENDPGM);

    let fssm = build_fssm_image_with_user_data(&isa, 3, None, None, &ud_entries);
    let dxil = wrap_fssm_in_nobc_dxil(0, &fssm);
    let dxbc = build_dxbc_container(&[(b"ISG1", &ps_isg), (b"OSG1", &ps_osg), (b"DXIL", &dxil)]);
    let container = parse_dxbc_container(&dxbc).expect("parse masked sample PS DXBC");

    let before = fssm_emit_counters();
    let spv = compile_nobc_fssm_to_spirv(&container, &dxil, ShaderStage::Fragment, Some(&rs))
        .expect("fragment masked image sample compiles via Approximate fallback");
    let after = fssm_emit_counters();
    assert_eq!(spv[0], SPIRV_MAGIC);
    assert!(
        after.approx_fallback_ok > before.approx_fallback_ok,
        "expected approx_fallback_ok to increment (before={before:?}, after={after:?})"
    );
    assert_eq!(
        validate_with_spirv_val(&spv),
        None,
        "fragment masked image sample Approximate fallback spirv-val"
    );
}

// --- Issue #498: Wave64 vertex shaders ---

#[test]
fn vertex_wave64_fssm_compiles_validates_and_sets_subgroup_64() {
    let vs_isg = build_sig1_chunk(&[("SV_VertexID", 0, 6, 1, 0, 0x1)]);
    let vs_osg = build_sig1_chunk(&[("SV_Position", 0, 1, 3, 0, 0xF)]);
    // Wave64 vertex shader:
    // - v_mov_b32 v1, 0.0 (defined on all lanes before narrowing exec)
    // - v_cmp_gt_u32 vcc, 4, v0
    // - s_and_saveexec_b64 s[0:1], vcc
    // - s_and_b64 s[2:3], s[0:1], vcc (sets live SCC, reads odd upper half s1)
    // - s_cbranch_scc1 +1
    // - v_mov_b32 v1, 1.0
    // - s_mov_b64 exec, s[0:1]
    // - exp pos0 v1, v1, v1, v1 (done)
    // - s_endpgm
    let mut isa = vec![
        vop1(1, 1, 0x80),       // v_mov_b32 v1, 0.0
        0x7D88_0084,            // v_cmp_gt_u32 vcc, 4, v0
        sop1(0x24, 0, 0x6A),    // s_and_saveexec_b64 s[0:1], vcc
        sop2(0x0F, 2, 0, 0x6A), // s_and_b64 s[2:3], s[0:1], vcc
        0xBF85_0001,            // s_cbranch_scc1 +1
        vop1(1, 1, 0xF2),       // v_mov_b32 v1, 1.0
        sop1(0x04, 0x7E, 0),    // s_mov_b64 exec, s[0:1]
    ];
    isa.extend_from_slice(&exp_inst(12, 0xF, 1, 1, 1, 1, false, true, false));
    isa.push(S_ENDPGM);
    let dxil = wrap_fssm_in_nobc_dxil(1, &build_fssm_image(&isa, 3));
    let dxbc = build_dxbc_container(&[(b"ISG1", &vs_isg), (b"OSG1", &vs_osg), (b"DXIL", &dxil)]);
    let container = parse_dxbc_container(&dxbc).expect("parse W64 VS DXBC");

    let compiled =
        compile_nobc_fssm_to_spirv_with_meta(&container, &dxil, ShaderStage::Vertex, None)
            .expect("Wave64 vertex shader compiles");
    assert_eq!(compiled.words[0], SPIRV_MAGIC);
    assert_eq!(compiled.required_subgroup_size, Some(64));
    assert_eq!(
        validate_with_spirv_val(&compiled.words),
        None,
        "Wave64 vertex spirv-val"
    );

    // ShaderCache must preserve required_subgroup_size on both miss and hit.
    let cache = ShaderCache::new();
    let miss = cache
        .get_or_compile_with_root_info(&dxbc, ShaderStage::Vertex, None)
        .expect("cache miss compile");
    assert!(!miss.cache_hit);
    assert_eq!(miss.required_subgroup_size, Some(64));
    let hit = cache
        .get_or_compile_with_root_info(&dxbc, ShaderStage::Vertex, None)
        .expect("cache hit compile");
    assert!(hit.cache_hit);
    assert_eq!(hit.required_subgroup_size, Some(64));

    // Also verify patched-ISA rebuild (elided prolog s_swappc_b64) preserves wave64 = true.
    let s_swappc = |dst: u32, src: u32| -> u32 { 0xBE80_2100 | (dst << 16) | src };
    let mut patched_isa = vec![s_swappc(4, 4)];
    patched_isa.extend_from_slice(&isa);
    let patched_dxil = wrap_fssm_in_nobc_dxil(1, &build_fssm_image(&patched_isa, 3));
    let patched_dxbc = build_dxbc_container(&[
        (b"ISG1", &vs_isg),
        (b"OSG1", &vs_osg),
        (b"DXIL", &patched_dxil),
    ]);
    let patched_container = parse_dxbc_container(&patched_dxbc).expect("parse patched W64 VS DXBC");
    let patched_compiled = compile_nobc_fssm_to_spirv_with_meta(
        &patched_container,
        &patched_dxil,
        ShaderStage::Vertex,
        None,
    )
    .expect("Wave64 vertex shader with elided swappc compiles");
    assert_eq!(patched_compiled.words[0], SPIRV_MAGIC);
    assert_eq!(patched_compiled.required_subgroup_size, Some(64));
    assert_eq!(
        validate_with_spirv_val(&patched_compiled.words),
        None,
        "patched Wave64 vertex spirv-val"
    );
}

#[test]
fn vertex_wave32_fssm_keeps_wave32_and_mixed_masks_fail_closed() {
    let vs_isg = build_sig1_chunk(&[("SV_VertexID", 0, 6, 1, 0, 0x1)]);
    let vs_osg = build_sig1_chunk(&[("SV_Position", 0, 1, 3, 0, 0xF)]);
    let compile_vs = |isa: &[u32]| {
        let dxil = wrap_fssm_in_nobc_dxil(1, &build_fssm_image(isa, 3));
        let dxbc =
            build_dxbc_container(&[(b"ISG1", &vs_isg), (b"OSG1", &vs_osg), (b"DXIL", &dxil)]);
        let container = parse_dxbc_container(&dxbc).expect("parse VS DXBC");
        compile_nobc_fssm_to_spirv_with_meta(&container, &dxil, ShaderStage::Vertex, None)
    };

    // Wave32 vertex shader with Wave32-only mask op (`s_and_saveexec_b32`).
    let mut w32_isa = vec![
        vop1(1, 1, 0x80),    // v_mov_b32 v1, 0.0
        0x7D88_0084,         // v_cmp_gt_u32 vcc_lo, 4, v0
        sop1(0x3C, 0, 0x6A), // s_and_saveexec_b32 s0, vcc_lo
        0xBF85_0001,         // s_cbranch_scc1 +1
        vop1(1, 1, 0xF2),    // v_mov_b32 v1, 1.0
        sop1(0x03, 0x7E, 0), // s_mov_b32 exec_lo, s0
    ];
    w32_isa.extend_from_slice(&exp_inst(12, 0xF, 1, 1, 1, 1, false, true, false));
    w32_isa.push(S_ENDPGM);
    let w32 = compile_vs(&w32_isa).expect("Wave32 vertex shader compiles");
    assert_eq!(w32.words[0], SPIRV_MAGIC);
    assert_eq!(w32.required_subgroup_size, Some(32));
    assert_eq!(
        validate_with_spirv_val(&w32.words),
        None,
        "Wave32 vertex spirv-val"
    );

    // Explicit `exec_hi` contradicting Wave32-only `s_and_saveexec_b32` fails closed.
    let mut hi_w32_isa = vec![
        sop1(0x3C, 4, 0x7E), // s_and_saveexec_b32 s4, exec_lo
        sop1(0x03, 0x7F, 0), // s_mov_b32 exec_hi, s0
    ];
    hi_w32_isa.extend_from_slice(&exp_inst(12, 0xF, 0, 0, 0, 0, false, true, false));
    hi_w32_isa.push(S_ENDPGM);
    assert!(matches!(
        compile_vs(&hi_w32_isa),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM shader mixes hi-half Wave64 mask registers with Wave32-only mask operations"
        ))
    ));

    // Ambiguous 32-bit + 64-bit mask ops fail closed without unambiguous wave width.
    let mut mixed_isa = vec![
        sop2(0x0F, 0x6A, 0, 2), // s_and_b64 vcc, s[0:1], s[2:3]
        sop1(0x03, 0x7E, 0),    // s_mov_b32 exec_lo, s0
    ];
    mixed_isa.extend_from_slice(&exp_inst(12, 0xF, 0, 0, 0, 0, false, true, false));
    mixed_isa.push(S_ENDPGM);
    assert!(matches!(
        compile_vs(&mixed_isa),
        Err(ShaderBridgeError::Unsupported(
            "NOBC FSSM shader mixes 32-bit and 64-bit mask operations without unambiguous wave width"
        ))
    ));
}

// --- Issue #515: Inline constant GFX10 SQ_IMG_SAMP lowering via StaticSamplerSite ---

const fn sopk(op: u32, sdst: u32, simm16: i16) -> u32 {
    0xB000_0000 | (op << 23) | (sdst << 16) | (simm16 as u16 as u32)
}

fn s_mov_lit(sdst: u32, lit: u32) -> [u32; 2] {
    [sop1(0x03, sdst, 0xFF), lit]
}

const fn s_getpc_b64(sdst: u32) -> u32 {
    sop1(0x1F, sdst, 0)
}

const fn smem_load_x4_imm(sdata: u32, sbase: u32, offset: u32) -> [u32; 2] {
    // SMEM op 0x02 = s_load_dwordx4, sbase is SGPR index / 2, soffset = NULL (0x7D).
    let w0 = 0xF400_0000 | (0x02 << 18) | (sdata << 6) | (sbase >> 1);
    let w1 = (0x7D << 25) | (offset & 0x001F_FFFF);
    [w0, w1]
}

fn spirv_push_block_member_count(words: &[u32]) -> Option<usize> {
    let mut ptr_to_pointee = std::collections::HashMap::new();
    let mut struct_member_counts = std::collections::HashMap::new();
    let mut push_var_ty = None;
    let mut i = 5;
    while i < words.len() {
        let count = (words[i] >> 16) as usize;
        let op = words[i] & 0xFFFF;
        if count == 0 || i + count > words.len() {
            break;
        }
        let insn = &words[i..i + count];
        match op {
            30 if count >= 2 => {
                // OpTypeStruct id member0 ...
                struct_member_counts.insert(insn[1], count - 2);
            }
            32 if count == 4 => {
                // OpTypePointer id storage_class type
                ptr_to_pointee.insert(insn[1], insn[3]);
            }
            59 if count >= 4 && insn[3] == 9 => {
                // OpVariable result_type id PushConstant
                push_var_ty = Some(insn[1]);
            }
            _ => {}
        }
        i += count;
    }
    let struct_ty = ptr_to_pointee.get(&push_var_ty?)?;
    struct_member_counts.get(struct_ty).copied()
}

#[test]
fn compute_inline_sq_img_samp_four_immediates_lowers_via_static_sampler_site() {
    // Root sig has only an 8-dword T# (s[4:11]) and NO static samplers.
    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 8,
        }],
        static_samplers: Vec::new(),
    };
    let t1_records = [[0, 0, 8, 0, 4]];
    let s_words = [0x0000_0092u32, 0x00F0_0000, 0x0850_0000, 0x4000_0000];
    let mut isa = vec![
        vop1(1, 4, 0x80), // v_mov_b32 v4, 0
        vop1(1, 5, 0x80), // v_mov_b32 v5, 0
    ];
    for (i, &w) in s_words.iter().enumerate() {
        isa.extend_from_slice(&s_mov_lit(16 + i as u32, w));
    }
    isa.extend_from_slice(&[
        0xF080_0F08, // image_sample v[6:9], v[4:5], s[4:11], s[16:19] dmask:0xf dim:2D
        0x0081_0604,
        S_ENDPGM,
        S_CODE_END,
    ]);
    let fssm = build_compute_fssm_image(0x0000, 32, &isa, &t1_records);
    let dxil = wrap_fssm_in_nobc_dxil(5, &fssm);
    let dxbc = build_dxbc_container(&[(b"DXIL", &dxil)]);
    let container = parse_dxbc_container(&dxbc).expect("parse inline sampler CS DXBC");

    let compiled =
        compile_nobc_fssm_to_spirv_with_meta(&container, &dxil, ShaderStage::Compute, Some(&rs))
            .expect("compute inline SQ_IMG_SAMP compiles via StaticSamplerSite");
    assert_eq!(compiled.words[0], SPIRV_MAGIC);
    assert_eq!(compiled.inline_static_samplers.len(), 1);
    assert_eq!(compiled.inline_static_samplers[0].words, s_words);
    assert!(!compiled.inline_static_samplers[0].is_compare);
    assert_eq!(
        spirv_push_block_member_count(&compiled.words),
        Some(9),
        "expected 8 root constant u32 members + 1 trailing sampler_table uvec2"
    );
    assert_eq!(
        validate_with_spirv_val(&compiled.words),
        None,
        "compute inline SQ_IMG_SAMP spirv-val"
    );
}

#[test]
fn compute_inline_sq_img_samp_movk_copy_phi_and_dedup() {
    // Same descriptor built in two branches with s_movk_i32 + copies + phi merge
    // and sampled twice (image_sample + image_get_lod) -> 1 deduplicated entry.
    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 8,
        }],
        static_samplers: Vec::new(),
    };
    let t1_records = [[0, 0, 8, 0, 4]];
    let isa = vec![
        vop1(1, 4, 0x80),       // v_mov_b32 v4, 0
        vop1(1, 5, 0x80),       // v_mov_b32 v5, 0
        sopk(0x00, 16, 0x0092), // s_movk_i32 s16, 0x92
        sop1(0x03, 17, 0x80),   // s_mov_b32 s17, 0
        sopk(0x00, 18, 0x0000), // s_movk_i32 s18, 0
        sop1(0x03, 19, 0x80),   // s_mov_b32 s19, 0
        0xBF06_8004,            // s_cmp_eq_u32 s4, 0 (defines SCC)
        0xBF84_0003,            // s_cbranch_scc0 +3 (skip copy block)
        sop1(0x03, 20, 16),     // s_mov_b32 s20, s16
        sop1(0x03, 16, 20),     // s_mov_b32 s16, s20 (phi merge with same const 0x92)
        0xBF80_0000,            // s_nop 0
        0xF080_0F08,            // image_sample v[6:9], v[4:5], s[4:11], s[16:19] dim:2D
        0x0081_0604,
        0xF080_0F08, // image_sample v[10:13], v[4:5], s[4:11], s[16:19] dim:2D
        0x0081_0A04,
        S_ENDPGM,
        S_CODE_END,
    ];
    let fssm = build_compute_fssm_image(0x0000, 32, &isa, &t1_records);
    let dxil = wrap_fssm_in_nobc_dxil(5, &fssm);
    let dxbc = build_dxbc_container(&[(b"DXIL", &dxil)]);
    let container = parse_dxbc_container(&dxbc).expect("parse phi/movk CS DXBC");

    let compiled =
        compile_nobc_fssm_to_spirv_with_meta(&container, &dxil, ShaderStage::Compute, Some(&rs))
            .expect("movk/copy/phi inline samplers compile");
    assert_eq!(compiled.inline_static_samplers.len(), 1);
    assert_eq!(
        compiled.inline_static_samplers[0].words,
        [0x0000_0092, 0, 0, 0]
    );
    assert!(!compiled.inline_static_samplers[0].is_compare);
    assert_eq!(
        validate_with_spirv_val(&compiled.words),
        None,
        "movk/copy/phi spirv-val"
    );
}

#[test]
fn compute_inline_sq_img_samp_pc_rel_rodata_s_load_dwordx4() {
    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 8,
        }],
        static_samplers: Vec::new(),
    };
    let t1_records = [[0, 0, 8, 0, 4]];
    let rodata_words = [0x0000_0092u32, 0x00C0_0000, 0x0840_0000, 0x8000_0000];
    // Layout:
    // [0]     v_mov_b32 v4, 0
    // [1]     v_mov_b32 v5, 0
    // [2]     s_getpc_b64 s[12:13]  (pc+4 = 12)
    // [3..4]  s_add_u32 s12, s12, delta (offset 12..20)
    // [5]     s_addc_u32 s13, s13, 0
    // [6..7]  s_load_dwordx4 s[16:19], s[12:13], 0x0
    // [8..9]  image_sample v[6:9], v[4:5], s[4:11], s[16:19] dim:2D
    // [10]    s_endpgm
    // [11]    s_nop 0 (pad to 16-byte aligned .rodata at byte 48)
    // [12..15] rodata S# (bytes 48..64) -> delta from pc+4 (12) = 36
    let mut isa = vec![
        vop1(1, 4, 0x80),
        vop1(1, 5, 0x80),
        s_getpc_b64(12),
        sop2(0x00, 12, 12, 0xFF), // s_add_u32 s12, s12, lit(36)
        36,
        sop2(0x04, 13, 13, 0x80), // s_addc_u32 s13, s13, 0
    ];
    isa.extend_from_slice(&smem_load_x4_imm(16, 12, 0));
    isa.extend_from_slice(&[
        0xF080_0F08, // image_sample v[6:9], v[4:5], s[4:11], s[16:19] dim:2D
        0x0081_0604,
        S_ENDPGM,
        0xBF80_0000, // pad to byte 48
    ]);
    assert_eq!(isa.len() * 4, 48);
    isa.extend_from_slice(&rodata_words);

    let fssm = build_compute_fssm_image(0x0000, 32, &isa, &t1_records);
    let dxil = wrap_fssm_in_nobc_dxil(5, &fssm);
    let dxbc = build_dxbc_container(&[(b"DXIL", &dxil)]);
    let container = parse_dxbc_container(&dxbc).expect("parse rodata S# CS DXBC");

    let compiled =
        compile_nobc_fssm_to_spirv_with_meta(&container, &dxil, ShaderStage::Compute, Some(&rs))
            .expect("PC-relative .rodata s_load_dwordx4 inline sampler compiles");
    assert_eq!(compiled.inline_static_samplers.len(), 1);
    assert_eq!(compiled.inline_static_samplers[0].words, rodata_words);
    assert!(!compiled.inline_static_samplers[0].is_compare);
    assert_eq!(
        validate_with_spirv_val(&compiled.words),
        None,
        "PC-relative .rodata S# spirv-val"
    );
}

#[test]
fn vertex_fragment_compare_clamp_and_approx_retry_preserve_inline_static_samplers() {
    // 1. Vertex shader with inline SQ_IMG_SAMP + image_sample_lz compiles via
    //    `emit_vertex_root_with_options`.
    let vs_isg = build_sig1_chunk(&[("SV_VertexID", 0, 6, 1, 0, 0x1)]);
    let vs_osg = build_sig1_chunk(&[("SV_Position", 0, 1, 3, 0, 0xF)]);
    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 8,
        }],
        static_samplers: Vec::new(),
    };
    let ud_entries = [FssmUserDataEntry {
        param_index: 0,
        dword_count: 8,
        root_dword_offset: 0,
        sgpr_start: 0,
        flags: 0,
    }];
    let vs_s_words = [0x0000_0092u32, 0x00F0_0000, 0x0850_0000, 0];
    let mut vs_isa = vec![vop1(1, 4, 0x80), vop1(1, 5, 0x80)];
    for (i, &w) in vs_s_words.iter().enumerate() {
        vs_isa.extend_from_slice(&s_mov_lit(8 + i as u32, w));
    }
    // image_sample_lz (opcode 0x27) v[6:9], v[4:5], s[0:7], s[8:11] dmask:0xf dim:2D
    vs_isa.extend_from_slice(&[0xF09C_0F08, 0x0040_0604]);
    vs_isa.extend_from_slice(&exp_inst(12, 0xF, 6, 7, 8, 9, false, true, false));
    vs_isa.push(S_ENDPGM);
    let vs_fssm = build_fssm_image_with_user_data(&vs_isa, 3, None, None, &ud_entries);
    let vs_dxil = wrap_fssm_in_nobc_dxil(1, &vs_fssm);
    let vs_dxbc =
        build_dxbc_container(&[(b"ISG1", &vs_isg), (b"OSG1", &vs_osg), (b"DXIL", &vs_dxil)]);
    let vs_container = parse_dxbc_container(&vs_dxbc).expect("parse VS inline sampler DXBC");
    let vs_compiled = compile_nobc_fssm_to_spirv_with_meta(
        &vs_container,
        &vs_dxil,
        ShaderStage::Vertex,
        Some(&rs),
    )
    .expect("VS inline sampler compiles via emit_vertex_root_with_options");
    assert_eq!(vs_compiled.inline_static_samplers.len(), 1);
    assert_eq!(vs_compiled.inline_static_samplers[0].words, vs_s_words);
    assert!(!vs_compiled.inline_static_samplers[0].is_compare);
    assert_eq!(
        validate_with_spirv_val(&vs_compiled.words),
        None,
        "VS inline sampler spirv-val"
    );

    // 2. Fragment shader with `image_sample_cl` (clamp, NOT compare!) vs `image_gather4_c`
    //    (compare = true) AND forced Approximate retry via unfaithful global_load/store.
    let ps_isg = build_sig1_chunk_rw(&[("SV_Position", 0, 1, 3, 0, 0xF, 0x1)]);
    let ps_osg = build_sig1_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    let rs_ps = NyrsRootSignature {
        parameters: vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 10,
        }],
        static_samplers: Vec::new(),
    };
    let ud_ps = [FssmUserDataEntry {
        param_index: 0,
        dword_count: 10,
        root_dword_offset: 0,
        sgpr_start: 0,
        flags: 0,
    }];
    let ps_s_words = [0x0000_3092u32, 0x00F0_0000, 0x0850_0000, 0];
    let mut ps_isa = vec![
        sop1(0x04, 14, 126),  // s_mov_b64 s[14:15], exec
        sop1(0x0A, 126, 126), // s_wqm_b64 exec, exec
        vop1(0x01, 2, 0x80),  // v_mov_b32 v2, 0
        0xDC30_8000,          // global_load_dword v4, v2, s[8:9]
        0x0408_0002,
        vop1(0x01, 5, 0xF0),      // v_mov_b32 v5, 0.5
        vop1(0x01, 6, 0x80),      // v_mov_b32 v6, 0.0 (clamp / dref)
        sop2(0x0F, 126, 126, 14), // s_and_b64 exec, exec, s[14:15]
        0xDC70_8000,              // global_store_dword v2, v5, s[8:9]
        0x0008_0502,
        0x7C00_0000 | (0xD2 << 17) | (5 << 9) | 128, // v_cmpx_lt_f32 0, v5 (narrow EXEC)
    ];
    for (i, &w) in ps_s_words.iter().enumerate() {
        ps_isa.extend_from_slice(&s_mov_lit(16 + i as u32, w));
    }
    // image_sample_cl (opcode 0x21) v[7:10], v[4:6], s[0:7], s[16:19] dmask:0xf dim:2D
    ps_isa.extend_from_slice(&[0xF084_0F08, 0x0080_0704]);
    ps_isa.extend_from_slice(&exp_inst(0, 0xF, 7, 8, 9, 10, false, true, true));
    ps_isa.push(S_ENDPGM);
    let ps_fssm = build_fssm_image_with_user_data(&ps_isa, 3, None, None, &ud_ps);
    let ps_dxil = wrap_fssm_in_nobc_dxil(0, &ps_fssm);
    let ps_dxbc =
        build_dxbc_container(&[(b"ISG1", &ps_isg), (b"OSG1", &ps_osg), (b"DXIL", &ps_dxil)]);
    let ps_container = parse_dxbc_container(&ps_dxbc).expect("parse PS inline sample_cl DXBC");

    let before = fssm_emit_counters();
    let ps_compiled = compile_nobc_fssm_to_spirv_with_meta(
        &ps_container,
        &ps_dxil,
        ShaderStage::Fragment,
        Some(&rs_ps),
    )
    .expect("PS inline sample_cl compiles through Approximate retry");
    let after = fssm_emit_counters();
    assert!(after.approx_fallback_ok > before.approx_fallback_ok);
    assert_eq!(ps_compiled.inline_static_samplers.len(), 1);
    assert_eq!(ps_compiled.inline_static_samplers[0].words, ps_s_words);
    assert!(
        !ps_compiled.inline_static_samplers[0].is_compare,
        "`_cl` clamp modifier must NOT be treated as `_c` compare"
    );
    assert_eq!(
        validate_with_spirv_val(&ps_compiled.words),
        None,
        "PS inline sample_cl Approximate retry spirv-val"
    );

    // 3. `image_gather4_c_lz` (opcode 0x4f) MUST set `is_compare = true`.
    let mut g_isa = vec![vop1(1, 4, 0x80), vop1(1, 5, 0x80), vop1(1, 6, 0xF0)];
    for (i, &w) in ps_s_words.iter().enumerate() {
        g_isa.extend_from_slice(&s_mov_lit(8 + i as u32, w));
    }
    // image_gather4_c_lz v[7:10], v[4:6], s[0:7], s[8:11] dmask:0x1 dim:2D
    g_isa.extend_from_slice(&[0xF13C_0108, 0x0040_0704]);
    g_isa.extend_from_slice(&exp_inst(0, 0xF, 7, 8, 9, 10, false, true, true));
    g_isa.push(S_ENDPGM);
    let g_fssm = build_fssm_image_with_user_data(&g_isa, 3, None, None, &ud_entries);
    let g_dxil = wrap_fssm_in_nobc_dxil(0, &g_fssm);
    let g_dxbc =
        build_dxbc_container(&[(b"ISG1", &ps_isg), (b"OSG1", &ps_osg), (b"DXIL", &g_dxil)]);
    let g_container = parse_dxbc_container(&g_dxbc).expect("parse PS gather4_c_lz DXBC");
    let g_compiled = compile_nobc_fssm_to_spirv_with_meta(
        &g_container,
        &g_dxil,
        ShaderStage::Fragment,
        Some(&rs),
    )
    .expect("PS inline gather4_c_lz compiles");
    assert_eq!(g_compiled.inline_static_samplers.len(), 1);
    assert!(
        g_compiled.inline_static_samplers[0].is_compare,
        "`_c` token in image_gather4_c_lz must set is_compare = true"
    );
    assert_eq!(
        validate_with_spirv_val(&g_compiled.words),
        None,
        "PS inline gather4_c_lz spirv-val"
    );

    // 3b. `image_get_lod` (opcode 0x60) lowers via StaticSamplerSite in Fragment.
    let mut lod_isa = vec![vop1(1, 4, 0x80), vop1(1, 5, 0x80)];
    for (i, &w) in ps_s_words.iter().enumerate() {
        lod_isa.extend_from_slice(&s_mov_lit(8 + i as u32, w));
    }
    lod_isa.extend_from_slice(&[0xF180_0308, 0x0040_0704]); // image_get_lod v[7:8], v[4:5], s[0:7], s[8:11]
    lod_isa.extend_from_slice(&exp_inst(0, 0xF, 7, 8, 7, 8, false, true, true));
    lod_isa.push(S_ENDPGM);
    let lod_fssm = build_fssm_image_with_user_data(&lod_isa, 3, None, None, &ud_entries);
    let lod_dxil = wrap_fssm_in_nobc_dxil(0, &lod_fssm);
    let lod_dxbc =
        build_dxbc_container(&[(b"ISG1", &ps_isg), (b"OSG1", &ps_osg), (b"DXIL", &lod_dxil)]);
    let lod_container = parse_dxbc_container(&lod_dxbc).expect("parse PS image_get_lod DXBC");
    let lod_compiled = compile_nobc_fssm_to_spirv_with_meta(
        &lod_container,
        &lod_dxil,
        ShaderStage::Fragment,
        Some(&rs),
    )
    .expect("PS inline image_get_lod compiles");
    assert_eq!(lod_compiled.inline_static_samplers.len(), 1);
    assert!(!lod_compiled.inline_static_samplers[0].is_compare);
    assert_eq!(
        validate_with_spirv_val(&lod_compiled.words),
        None,
        "PS inline image_get_lod spirv-val"
    );

    // 4. Entry-SGPR-bound (dynamic) sampler remains completely untouched.
    let rs_dyn = NyrsRootSignature {
        parameters: vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 12,
        }],
        static_samplers: Vec::new(),
    };
    let ud_dyn = [FssmUserDataEntry {
        param_index: 0,
        dword_count: 12,
        root_dword_offset: 0,
        sgpr_start: 0,
        flags: 0,
    }];
    let mut dyn_isa = vec![
        vop1(1, 4, 0x80),
        vop1(1, 5, 0x80),
        0xF080_0F08, // image_sample v[6:9], v[4:5], s[0:7], s[8:11] dim:2D
        0x0040_0604,
    ];
    dyn_isa.extend_from_slice(&exp_inst(0, 0xF, 6, 7, 8, 9, false, true, true));
    dyn_isa.push(S_ENDPGM);
    let dyn_fssm = build_fssm_image_with_user_data(&dyn_isa, 3, None, None, &ud_dyn);
    let dyn_dxil = wrap_fssm_in_nobc_dxil(0, &dyn_fssm);
    let dyn_dxbc =
        build_dxbc_container(&[(b"ISG1", &ps_isg), (b"OSG1", &ps_osg), (b"DXIL", &dyn_dxil)]);
    let dyn_container = parse_dxbc_container(&dyn_dxbc).expect("parse dynamic sampler PS DXBC");
    let dyn_compiled = compile_nobc_fssm_to_spirv_with_meta(
        &dyn_container,
        &dyn_dxil,
        ShaderStage::Fragment,
        Some(&rs_dyn),
    )
    .expect("dynamic sampler PS compiles");
    assert!(dyn_compiled.inline_static_samplers.is_empty());

    // 5. ShaderCache key isolation for `force_sampler_table` and `inline_sampler_base_offset`.
    let cache = ShaderCache::new();
    let base_res = cache
        .get_or_compile_with_root_options_and_budget(
            &vs_dxbc,
            ShaderStage::Vertex,
            Some(&rs),
            nyxia_d3d12::shader::ShaderCompileOptions::default(),
            0,
        )
        .expect("cache VS default");
    let shifted_res = cache
        .get_or_compile_with_root_options_and_budget(
            &vs_dxbc,
            ShaderStage::Vertex,
            Some(&rs),
            nyxia_d3d12::shader::ShaderCompileOptions {
                force_sampler_table: false,
                inline_sampler_base_offset: Some(3),
                param_widths: None,
                ..Default::default()
            },
            0,
        )
        .expect("cache VS shifted base offset");
    assert!(!base_res.cache_hit);
    assert!(!shifted_res.cache_hit);
    assert_ne!(base_res.words, shifted_res.words);
    assert_eq!(cache.len(), 2);

    // Force-sampler-table on a PS with 0 inline samplers emits the trailing uvec2.
    let ps_empty_res = cache
        .get_or_compile_with_root_options_and_budget(
            &dyn_dxbc,
            ShaderStage::Fragment,
            Some(&rs_dyn),
            nyxia_d3d12::shader::ShaderCompileOptions::default(),
            0,
        )
        .expect("cache PS default");
    let ps_forced_res = cache
        .get_or_compile_with_root_options_and_budget(
            &dyn_dxbc,
            ShaderStage::Fragment,
            Some(&rs_dyn),
            nyxia_d3d12::shader::ShaderCompileOptions {
                force_sampler_table: true,
                inline_sampler_base_offset: None,
                param_widths: None,
                ..Default::default()
            },
            0,
        )
        .expect("cache PS forced sampler table");
    assert!(!ps_empty_res.cache_hit);
    assert!(!ps_forced_res.cache_hit);
    assert_eq!(spirv_push_block_member_count(&ps_empty_res.words), Some(12));
    assert_eq!(
        spirv_push_block_member_count(&ps_forced_res.words),
        Some(13)
    );
    assert_eq!(cache.len(), 4);
}

// --- Issue #521: Inline S# shift, bit-manipulation, pack, addk/mulk/mul, and cselect ---

#[test]
fn compute_inline_sq_img_samp_shift_builds_point_filtered_w2() {
    use gantry_host_api::descriptor::Filter;
    use nyxia_d3d12::shader::decode_sq_img_samp;

    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 8,
        }],
        static_samplers: Vec::new(),
    };
    let t1_records = [[0, 0, 8, 0, 4]];

    for (val, sh, expected_w2, expected_mip) in [
        (1u32, 28u32, 0x1000_0000u32, Filter::Nearest),
        (5u32, 26u32, 0x1400_0000u32, Filter::Nearest),
        (3u32, 27u32, 0x1800_0000u32, Filter::Linear),
    ] {
        let mut isa = vec![
            vop1(1, 4, 0x80),
            vop1(1, 5, 0x80),
            sopk(0x00, 16, 0x0092), // s_movk_i32 s16, 0x92
        ];
        isa.extend_from_slice(&s_mov_lit(17, 0x00F0_0000));
        isa.push(sop2(0x1E, 18, 128 + val, 128 + sh)); // s_lshl_b32 s18, val, sh
        isa.push(sop1(0x03, 19, 128)); // s_mov_b32 s19, 0
        isa.extend_from_slice(&[
            0xF080_0F08, // image_sample v[6:9], v[4:5], s[4:11], s[16:19] dim:2D
            0x0081_0604,
            S_ENDPGM,
            S_CODE_END,
        ]);

        let fssm = build_compute_fssm_image(0x0000, 32, &isa, &t1_records);
        let dxil = wrap_fssm_in_nobc_dxil(5, &fssm);
        let dxbc = build_dxbc_container(&[(b"DXIL", &dxil)]);
        let container = parse_dxbc_container(&dxbc).expect("parse shift inline S# CS DXBC");
        let compiled = compile_nobc_fssm_to_spirv_with_meta(
            &container,
            &dxil,
            ShaderStage::Compute,
            Some(&rs),
        )
        .expect("shift-built inline SQ_IMG_SAMP compiles");

        assert_eq!(compiled.inline_static_samplers.len(), 1);
        assert_eq!(
            compiled.inline_static_samplers[0].words,
            [0x0000_0092, 0x00F0_0000, expected_w2, 0]
        );
        let desc = decode_sq_img_samp(compiled.inline_static_samplers[0].words, false);
        assert_eq!(desc.min_filter, Filter::Nearest);
        assert_eq!(desc.mag_filter, Filter::Nearest);
        assert_eq!(desc.mip_filter, expected_mip);
        assert_eq!(
            validate_with_spirv_val(&compiled.words),
            None,
            "shift-built inline SQ_IMG_SAMP spirv-val"
        );
    }
}

#[test]
fn compute_inline_sq_img_samp_bitset_bfm_addk_mulk_mul_and_cselect() {
    use gantry_host_api::descriptor::Filter;
    use nyxia_d3d12::shader::decode_sq_img_samp;

    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 8,
        }],
        static_samplers: Vec::new(),
    };
    let t1_records = [[0, 0, 8, 0, 4]];

    // Build all 4 descriptor words via distinct scalar ALU paths:
    //   s16 (w0) = (0x0090 + 2) via s_addk_i32 -> 0x0000_0092
    //   s17 (w1) = s_mul_i32(0x1000, 0x00F0) = 0x00F0_0000 -> s_bitset1_b32 bit 0 -> s_bitset0_b32 bit 0 -> 0x00F0_0000
    //   s18 (w2) = s_bfm_b32(1, 28) = 0x1000_0000 -> s_bitset1_b32 bit 26 -> 0x1400_0000 (point min/mag/mip)
    //   s19 (w3) = s_mulk_i32(0x4000, 1) -> 0x4000_0000 -> s_cselect_b32(s19, s19) -> 0x4000_0000
    let mut isa = vec![
        vop1(1, 4, 0x80),
        vop1(1, 5, 0x80),
        sopk(0x00, 16, 0x0090), // s_movk_i32 s16, 0x0090
        sopk(0x0F, 16, 0x0002), // s_addk_i32 s16, +2 -> 0x0000_0092
    ];
    isa.extend_from_slice(&s_mov_lit(20, 0x0000_1000));
    isa.push(sop2(0x26, 17, 20, 0xFF)); // s_mul_i32 s17, s20, 0x00F0 -> 0x000F_0000
    isa.push(0x0000_00F0);
    isa.push(sop2(0x1E, 17, 17, 128 + 4)); // s_lshl_b32 s17, s17, 4 -> 0x00F0_0000
    isa.push(sop1(0x1D, 17, 128)); // s_bitset1_b32 s17, 0 -> 0x00F0_0001
    isa.push(sop1(0x1B, 17, 128)); // s_bitset0_b32 s17, 0 -> 0x00F0_0000
    isa.push(sop2(0x24, 18, 128 + 1, 128 + 28)); // s_bfm_b32 s18, 1, 28 -> 0x1000_0000
    isa.push(sop1(0x1D, 18, 128 + 26)); // s_bitset1_b32 s18, 26 -> 0x1400_0000
    isa.push(sopk(0x00, 21, 0x4000)); // s_movk_i32 s21, 0x4000
    isa.push(sopk(0x10, 21, 1)); // s_mulk_i32 s21, 1 -> 0x0000_4000
    isa.push(sop2(0x1E, 22, 21, 128 + 16)); // s_lshl_b32 s22, s21, 16 -> 0x4000_0000
    isa.push(0xBF06_8004); // s_cmp_eq_u32 s4, 0 (defines SCC for s_cselect_b32)
    isa.push(sop2(0x0A, 19, 22, 22)); // s_cselect_b32 s19, s22, s22 (ignores SCC)
    isa.extend_from_slice(&[
        0xF080_0F08, // image_sample v[6:9], v[4:5], s[4:11], s[16:19] dim:2D
        0x0081_0604,
        S_ENDPGM,
        S_CODE_END,
    ]);

    let fssm = build_compute_fssm_image(0x0000, 32, &isa, &t1_records);
    let dxil = wrap_fssm_in_nobc_dxil(5, &fssm);
    let dxbc = build_dxbc_container(&[(b"DXIL", &dxil)]);
    let container = parse_dxbc_container(&dxbc).expect("parse mixed ALU inline S# CS DXBC");
    let compiled =
        compile_nobc_fssm_to_spirv_with_meta(&container, &dxil, ShaderStage::Compute, Some(&rs))
            .expect("mixed ALU inline SQ_IMG_SAMP compiles");

    assert_eq!(compiled.inline_static_samplers.len(), 1);
    assert_eq!(
        compiled.inline_static_samplers[0].words,
        [0x0000_0092, 0x00F0_0000, 0x1400_0000, 0x4000_0000]
    );
    let desc = decode_sq_img_samp(compiled.inline_static_samplers[0].words, false);
    assert_eq!(desc.min_filter, Filter::Nearest);
    assert_eq!(desc.mag_filter, Filter::Nearest);
    assert_eq!(desc.mip_filter, Filter::Nearest);
    assert_eq!(
        validate_with_spirv_val(&compiled.words),
        None,
        "mixed ALU inline SQ_IMG_SAMP spirv-val"
    );
}

#[test]
fn compute_inline_sq_img_samp_pc_rel_rodata_via_s_addk_i32() {
    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 8,
        }],
        static_samplers: Vec::new(),
    };
    let t1_records = [[0, 0, 8, 0, 4]];
    let rodata_words = [0x0000_0092u32, 0x00F0_0000, 0x1000_0000, 0x4000_0000];
    // [0..1] v_mov_b32 v4/v5, 0
    // [2]    s_getpc_b64 s[12:13]  (pc+4 = 12)
    // [3]    s_addk_i32 s12, 36    (12 + 36 = 48, 16-byte aligned .rodata)
    // [4..5] s_load_dwordx4 s[16:19], s[12:13], 0
    // [6..7] image_sample
    // [8]    s_endpgm
    // [9..11] s_nop padding to byte 48
    // [12..15] rodata S# (bytes 48..64)
    let mut isa = vec![
        vop1(1, 4, 0x80),
        vop1(1, 5, 0x80),
        s_getpc_b64(12),
        sopk(0x0F, 12, 36), // s_addk_i32 s12, 36 (12 + 36 = 48)
    ];
    isa.extend_from_slice(&smem_load_x4_imm(16, 12, 0));
    isa.extend_from_slice(&[
        0xF080_0F08,
        0x0081_0604,
        S_ENDPGM,
        0xBF80_0000, // pad
        0xBF80_0000, // pad
        0xBF80_0000, // pad to byte 48
    ]);
    assert_eq!(isa.len() * 4, 48);
    isa.extend_from_slice(&rodata_words);

    let fssm = build_compute_fssm_image(0x0000, 32, &isa, &t1_records);
    let dxil = wrap_fssm_in_nobc_dxil(5, &fssm);
    let dxbc = build_dxbc_container(&[(b"DXIL", &dxil)]);
    let container = parse_dxbc_container(&dxbc).expect("parse s_addk rodata CS DXBC");

    let compiled =
        compile_nobc_fssm_to_spirv_with_meta(&container, &dxil, ShaderStage::Compute, Some(&rs))
            .expect("s_getpc_b64 + s_addk_i32 .rodata inline sampler compiles");
    assert_eq!(compiled.inline_static_samplers.len(), 1);
    assert_eq!(compiled.inline_static_samplers[0].words, rodata_words);
    assert_eq!(
        validate_with_spirv_val(&compiled.words),
        None,
        "s_addk_i32 rodata S# spirv-val"
    );
}

#[test]
fn compute_inline_sq_img_samp_shift_bit_negative_cases() {
    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 12,
        }],
        static_samplers: Vec::new(),
    };
    let t1_records = [[0, 0, 8, 0, 4]];

    // 1. Entry SGPR (s8) shifted via s_lshl_b32 stays Bottom -> unlowered.
    let entry_isa = vec![
        vop1(1, 4, 0x80),
        vop1(1, 5, 0x80),
        sopk(0x00, 16, 0x0092),
        sop1(0x03, 17, 128),
        sop2(0x1E, 18, 8, 128 + 26), // s_lshl_b32 s18, s8 (entry!), 26
        sop1(0x03, 19, 128),
        0xF080_0F08,
        0x0081_0604,
        S_ENDPGM,
        S_CODE_END,
    ];
    let fssm = build_compute_fssm_image(0x0000, 32, &entry_isa, &t1_records);
    let dxil = wrap_fssm_in_nobc_dxil(5, &fssm);
    let dxbc = build_dxbc_container(&[(b"DXIL", &dxil)]);
    let container = parse_dxbc_container(&dxbc).expect("parse entry shift DXBC");
    let compiled =
        compile_nobc_fssm_to_spirv_with_meta(&container, &dxil, ShaderStage::Compute, Some(&rs))
            .expect("entry-SGPR shift compiles without inline lowering");
    assert!(compiled.inline_static_samplers.is_empty());

    // 2. s_cselect_b32 with differing constant arms stays Bottom -> unlowered.
    let cselect_isa = vec![
        vop1(1, 4, 0x80),
        vop1(1, 5, 0x80),
        sopk(0x00, 16, 0x0092),
        sop1(0x03, 17, 128),
        0xBF06_8004,                      // s_cmp_eq_u32 s4, 0 (defines SCC)
        sop2(0x0A, 18, 128 + 1, 128 + 2), // s_cselect_b32 s18, 1, 2
        sop1(0x03, 19, 128),
        0xF080_0F08,
        0x0081_0604,
        S_ENDPGM,
        S_CODE_END,
    ];
    let fssm = build_compute_fssm_image(0x0000, 32, &cselect_isa, &t1_records);
    let dxil = wrap_fssm_in_nobc_dxil(5, &fssm);
    let dxbc = build_dxbc_container(&[(b"DXIL", &dxil)]);
    let container = parse_dxbc_container(&dxbc).expect("parse cselect diff DXBC");
    let compiled =
        compile_nobc_fssm_to_spirv_with_meta(&container, &dxil, ShaderStage::Compute, Some(&rs))
            .expect("differing cselect arms compile without inline lowering");
    assert!(compiled.inline_static_samplers.is_empty());

    // 3. Conflicting phi merged into s_bitset1_b32 stays Bottom -> unlowered.
    let phi_isa = vec![
        vop1(1, 4, 0x80),
        vop1(1, 5, 0x80),
        sopk(0x00, 16, 0x0092),
        sop1(0x03, 17, 128),
        sop1(0x03, 18, 128), // branch A: s18 = 0
        sop1(0x03, 19, 128),
        0xBF06_8004,              // s_cmp_eq_u32 s4, 0
        0xBF84_0001,              // s_cbranch_scc0 +1
        sop1(0x03, 18, 128 + 4),  // branch B: s18 = 4 (conflicts with 0!)
        sop1(0x1D, 18, 128 + 26), // s_bitset1_b32 s18, 26 (applied to conflicting phi)
        0xF080_0F08,
        0x0081_0604,
        S_ENDPGM,
        S_CODE_END,
    ];
    let fssm = build_compute_fssm_image(0x0000, 32, &phi_isa, &t1_records);
    let dxil = wrap_fssm_in_nobc_dxil(5, &fssm);
    let dxbc = build_dxbc_container(&[(b"DXIL", &dxil)]);
    let container = parse_dxbc_container(&dxbc).expect("parse conflicting phi bitset DXBC");
    let compiled =
        compile_nobc_fssm_to_spirv_with_meta(&container, &dxil, ShaderStage::Compute, Some(&rs))
            .expect("conflicting phi + bitset compiles without inline lowering");
    assert!(compiled.inline_static_samplers.is_empty());
}

// --- Issue #526: Inline S# s_brev_b32/b64 and emit-supported unary SOP1 bit ops ---

#[test]
fn fragment_inline_sq_img_samp_s_brev_b32_builds_point_filtered_w2() {
    use gantry_host_api::descriptor::Filter;
    use nyxia_d3d12::shader::decode_sq_img_samp;

    let ps_isg = build_sig1_chunk_rw(&[("SV_Position", 0, 1, 3, 0, 0xF, 0x1)]);
    let ps_osg = build_sig1_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 8,
        }],
        static_samplers: Vec::new(),
    };
    let ud = [FssmUserDataEntry {
        param_index: 0,
        dword_count: 8,
        root_dword_offset: 0,
        sgpr_start: 0,
        flags: 0,
    }];

    // Build [0x92, 0xc00000, 0x14000000, 0] with `s_brev_b32 s18, 40`.
    let mut isa = vec![
        vop1(1, 4, 0x80),
        vop1(1, 5, 0x80),
        sopk(0x00, 16, 0x0092), // s_movk_i32 s16, 0x92
    ];
    isa.extend_from_slice(&s_mov_lit(17, 0x00C0_0000));
    isa.push(sop1(0x0B, 18, 128 + 40)); // s_brev_b32 s18, 40 -> 0x1400_0000
    isa.push(sop1(0x03, 19, 128)); // s_mov_b32 s19, 0
    isa.extend_from_slice(&[
        0xF080_0F08, // image_sample v[6:9], v[4:5], s[0:7], s[16:19] dim:2D
        0x0080_0604,
    ]);
    isa.extend_from_slice(&exp_inst(0, 0xF, 6, 7, 8, 9, false, true, true));
    isa.push(S_ENDPGM);

    let fssm = build_fssm_image_with_user_data(&isa, 3, None, None, &ud);
    let dxil = wrap_fssm_in_nobc_dxil(0, &fssm);
    let dxbc = build_dxbc_container(&[(b"ISG1", &ps_isg), (b"OSG1", &ps_osg), (b"DXIL", &dxil)]);
    let container = parse_dxbc_container(&dxbc).expect("parse s_brev_b32 PS DXBC");
    let compiled =
        compile_nobc_fssm_to_spirv_with_meta(&container, &dxil, ShaderStage::Fragment, Some(&rs))
            .expect("s_brev_b32 inline SQ_IMG_SAMP fragment shader compiles");

    assert_eq!(compiled.inline_static_samplers.len(), 1);
    assert_eq!(
        compiled.inline_static_samplers[0].words,
        [0x0000_0092, 0x00C0_0000, 0x1400_0000, 0]
    );
    assert!(!compiled.inline_static_samplers[0].is_compare);
    let desc = decode_sq_img_samp(compiled.inline_static_samplers[0].words, false);
    assert_eq!(desc.min_filter, Filter::Nearest);
    assert_eq!(desc.mag_filter, Filter::Nearest);
    assert_eq!(desc.mip_filter, Filter::Nearest);
    assert_eq!(
        validate_with_spirv_val(&compiled.words),
        None,
        "s_brev_b32 inline SQ_IMG_SAMP PS spirv-val"
    );

    // Verify binding 1 (the sampler array) is NOT indexed with raw SQ_IMG_SAMP_WORD0 (0x92)
    // and IS accessed through the lowered StaticSamplerSite (index 0).
    let mut binding1_vars = std::collections::HashSet::new();
    let mut const_u32: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut binding1_const_indices = Vec::new();
    let mut i = 5;
    while i < compiled.words.len() {
        let header = compiled.words[i];
        let wc = (header >> 16) as usize;
        let op = header & 0xFFFF;
        assert!(wc >= 1 && i + wc <= compiled.words.len());
        let ops = &compiled.words[i + 1..i + wc];
        match op {
            // OpDecorate(target, Binding(33), binding)
            71 if ops.len() >= 3 && ops[1] == 33 && ops[2] == 1 => {
                binding1_vars.insert(ops[0]);
            }
            // OpConstant(type, id, value)
            43 if ops.len() == 3 => {
                const_u32.insert(ops[1], ops[2]);
            }
            // OpAccessChain / OpInBoundsAccessChain(type, id, base, index...)
            65 | 66 if ops.len() >= 4 && binding1_vars.contains(&ops[2]) => {
                if let Some(&val) = const_u32.get(&ops[3]) {
                    binding1_const_indices.push(val);
                }
            }
            _ => {}
        }
        i += wc;
    }
    assert!(
        !binding1_const_indices.contains(&0x92),
        "binding 1 must not be indexed with raw SQ_IMG_SAMP_WORD0 (0x92): {binding1_const_indices:?}"
    );
    assert!(
        !binding1_const_indices.iter().any(|&idx| idx != 0),
        "single inline static sampler must only index binding 1 slot 0: {binding1_const_indices:?}"
    );
}

// --- Issue #1001: Gantry 76a73ed regressions (gantry#214 EXEC phi, gantry#213 s_mov_b64 const_u32) ---

#[test]
fn compute_exec_phi_coerces_u32_arm_wave32_and_wave64() {
    // gantry#214 (0b00786): in compute shaders, an EXEC phi must stay pinned to
    // Ty::Bool and coerce Ty::U32 incoming edges in both Wave32 and Wave64.
    let rs = NyrsRootSignature {
        parameters: vec![RootParamMeta::Constants {
            shader_register: 0,
            register_space: 0,
            dword_count: 2,
        }],
        static_samplers: Vec::new(),
    };
    let t1_records = [[0, 0, 2, 0, 0]]; // s[0:1] = root constants (Ty::U32)

    let cases = [
        (
            "wave32",
            32u32,
            vec![
                0xBF06_8000,          // [0] s_cmp_eq_u32 s0, 0
                0xBF84_0003,          // [1] s_cbranch_scc0 +3 -> [5] (else)
                0x7D88_0084,          // [2] v_cmp_gt_u32 vcc, 4, v0
                sop1(0x3C, 12, 0x6A), // [3] s_and_saveexec_b32 s12, vcc (Ty::Bool arm)
                0xBF82_0001,          // [4] s_branch +1 -> [6] (merge)
                sop1(0x03, 0x7E, 0),  // [5] s_mov_b32 exec_lo, s0 (Ty::U32 source into EXEC phi)
                vop1(1, 2, 0x81),     // [6] v_mov_b32 v2, 1 (keeps EXEC live at merge)
                S_ENDPGM,
            ],
        ),
        (
            "wave64",
            64u32,
            vec![
                0xBF06_8000,          // [0] s_cmp_eq_u32 s0, 0
                0xBF84_0003,          // [1] s_cbranch_scc0 +3 -> [5] (else)
                0x7D88_0084,          // [2] v_cmp_gt_u32 vcc, 4, v0
                sop1(0x24, 12, 0x6A), // [3] s_and_saveexec_b64 s[12:13], vcc (Ty::Bool arm)
                0xBF82_0001,          // [4] s_branch +1 -> [6] (merge)
                sop1(0x04, 0x7E, 0),  // [5] s_mov_b64 exec, s[0:1] (Ty::U32 sources into EXEC phi)
                vop1(1, 2, 0x81),     // [6] v_mov_b32 v2, 1 (keeps EXEC live at merge)
                S_ENDPGM,
            ],
        ),
    ];

    for (label, threads_x, isa) in cases {
        let fssm = build_compute_fssm_image(0x008A, threads_x, &isa, &t1_records);
        let dxil = wrap_fssm_in_nobc_dxil(5, &fssm);
        let dxbc = build_dxbc_container(&[(b"DXIL", &dxil)]);
        let container = parse_dxbc_container(&dxbc).expect("parse compute EXEC phi DXBC");

        let compiled = compile_nobc_fssm_to_spirv_with_meta(
            &container,
            &dxil,
            ShaderStage::Compute,
            Some(&rs),
        )
        .unwrap_or_else(|e| panic!("{label} compute EXEC phi must compile: {e:?}"));
        assert_eq!(compiled.words[0], SPIRV_MAGIC);
        assert_eq!(
            validate_with_spirv_val(&compiled.words),
            None,
            "{label} compute EXEC phi spirv-val"
        );
    }
}

#[test]
fn compute_s_mov_b64_table_ptr_const_hi_propagates_across_phi() {
    // gantry#213 (76a73ed): collect_const_u32 propagates lo/hi halves of s_mov_b64
    // independently, preserving a constant high word (0) alongside a non-constant
    // TablePtr32 low word across a branch/phi join.
    let rs = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange {
                    kind: DescriptorKind::ConstantBufferView,
                    count: 1,
                }],
            },
            RootParamMeta::Constants {
                shader_register: 1,
                register_space: 0,
                dword_count: 1,
            },
        ],
        static_samplers: Vec::new(),
    };
    let t1_records = [
        [3, 0x00, 1, 0, 0],            // s0 = TablePtr32 (param 0, range 0, non-const lo)
        [0, 0x00, 1, 0, (1 << 8) | 1], // s1 = root constant (param 1, predicate)
    ];
    let mut isa = vec![
        s_mov_b32(2, 0),    // [0] s2 = s0 (TablePtr32 lo, non-const)
        s_mov_b32(6, 0),    // [1] s6 = s0 (TablePtr32 lo, non-const)
        0xBF06_8001,        // [2] s_cmp_eq_u32 s1, 0
        0xBF84_0003,        // [3] s_cbranch_scc0 +3 -> [7] (else)
        s_mov_b32(3, 0x80), // [4] s3 = 0 (const hi, branch-local)
        sop1(0x04, 4, 2),   // [5] s_mov_b64 s[4:5], s[2:3] (arm A)
        0xBF82_0002,        // [6] s_branch +2 -> [9] (merge)
        s_mov_b32(7, 0x80), // [7] s7 = 0 (const hi, branch-local)
        sop1(0x04, 4, 6),   // [8] s_mov_b64 s[4:5], s[6:7] (arm B)
    ];
    isa.extend_from_slice(&s_load_dwordx4(8, 4, 0)); // [9..10] load via joined s[4:5]
    isa.push(vop1(1, 0, 8)); // [11] keep loaded value live
    isa.push(S_ENDPGM);

    let fssm = build_compute_fssm_image(0x0000, 32, &isa, &t1_records);
    let dxil = wrap_fssm_in_nobc_dxil(5, &fssm);
    let dxbc = build_dxbc_container(&[(b"DXIL", &dxil)]);
    let container = parse_dxbc_container(&dxbc).expect("parse s_mov_b64 TablePtr32 phi DXBC");

    let compiled =
        compile_nobc_fssm_to_spirv_with_meta(&container, &dxil, ShaderStage::Compute, Some(&rs))
            .expect("s_mov_b64 TablePtr32 non-const lo + const hi phi must compile");
    assert_eq!(compiled.words[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&compiled.words),
        None,
        "s_mov_b64 TablePtr32 const hi phi spirv-val"
    );
}

// --- Issue #1007: Gantry e8455b7 regression (gantry#217 dead forward VGPR phi closure) ---

#[test]
fn compute_wave64_loop_pc_ptr_dead_forward_vgpr_phi_closure() {
    // gantry#217 (e8455b7): in Wave64 compute shaders, a loop-header PC-pointer
    // write followed by a conditional in-place load under narrowed EXEC feeding
    // dead forward mixed merge, loop-header, and loop-exit VGPR phis must
    // compile cleanly, while reading the exit phi must remain fail-closed with
    // "pc pointer read as data".
    const RODATA: [u32; 4] = [0xF300_0000, 0xF300_0001, 0xF300_0002, 0xF300_0003];
    const S_CMP_EQ_U32: u32 = 0xBF06_0000;
    const S_CMP_LT_U32: u32 = 0xBF0A_0000;
    const NULL_SADDR: u32 = 0x7D;

    let vop3b = |op: u32, vdst: u32, sdst: u32, s0: u32, s1: u32, s2: u32| -> [u32; 2] {
        [
            0xD500_0000 | (op << 16) | (sdst << 8) | vdst,
            (s2 << 18) | (s1 << 9) | s0,
        ]
    };
    let global_load_dword = |vdst: u32, vaddr: u32, saddr: u32| -> [u32; 2] {
        [0xDC30_8000, (vdst << 24) | (saddr << 16) | vaddr]
    };
    let global_store_dword = |vaddr: u32, vdata: u32, saddr: u32| -> [u32; 2] {
        [0xDC70_8000, (saddr << 16) | (vdata << 8) | vaddr]
    };

    let rs = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Uav {
                shader_register: 0,
                register_space: 0,
            },
            RootParamMeta::Constants {
                shader_register: 0,
                register_space: 0,
                dword_count: 2,
            },
        ],
        static_samplers: Vec::new(),
    };
    let t1_records = [
        [1, 0x00, 2, 0, 0],            // s[0:1] = output UAV base address
        [0, 0x00, 2, 0, (1 << 8) | 2], // s[2:3] = root constants (min_lane, skip_flag)
    ];

    let build_isa = |read_exit_phi: bool| -> Vec<u32> {
        let mut w = Vec::new();
        // s[42:43] = &RODATA[0]
        w.push(s_getpc_b64(40));
        let pc4 = w.len() as u32 * 4;
        let lit_rel = w.len() + 1;
        w.extend([sop2(0x00, 42, 40, 0xFF), 0]); // s42 = s40 + rel
        w.push(sop2(0x04, 43, 41, 0x80)); // s43 = s41 + carry

        // Outer narrowed EXEC E0: lane >= 1
        w.push(0x7D86_0081); // v_cmp_le_u32 vcc, 1, v0
        w.push(sop1(0x24, 16, 106)); // s_and_saveexec_b64 s[16:17], vcc

        // Skip edge (s3 == 0) jumps directly to exit_merge under E0, forming
        // a forward mixed VGPR phi `v44_exit = phi(in(v44), v44_pc)`.
        w.push(S_CMP_EQ_U32 | (0x80 << 8) | 3); // s_cmp_eq_u32 s3, 0
        let br_exit = w.len();
        w.push(0); // s_cbranch_scc1 -> exit_merge

        w.push(sop1(0x03, 20, 0x80)); // s20 = 0

        // Loop header (kept at E0): compute PC-relative .rodata pointer into v[44:45]
        let hdr = w.len();
        w.push(vop2(0x1A, 44, 0, 0x82)); // v_lshlrev_b32 v44, 2, v0 (lane * 4)
        w.push(vop1(0x01, 45, 0x80)); // v45 = 0
        w.extend(vop3b(0x30F, 44, 106, 42, 256 + 44, 0)); // v_add_co_u32 v44, vcc, s42, v44
        w.push(vop2(0x28, 45, 45, 43)); // v_add_co_ci_u32 v45, vcc, s43, v45, vcc
        w.push(vop2(0x1A, 10, 0, 0x82)); // v_lshlrev_b32 v10, 2, v0 (lane * 4)

        // Conditional in-place load under narrower EXEC E2 = E0 & (lane >= s2):
        // feeds dead forward mixed merge, loop-header, and exit phis.
        w.push(S_CMP_EQ_U32 | (0x80 << 8) | 20); // s_cmp_eq_u32 s20, 0
        let br_skip_load = w.len();
        w.push(0); // s_cbranch_scc1 -> merge
        w.push(0x7D86_0002); // v_cmp_le_u32 vcc, s2, v0
        w.push(sop1(0x24, 18, 106)); // s_and_saveexec_b64 s[18:19], vcc
        w.extend(global_load_dword(44, 44, NULL_SADDR)); // in-place v44 = rodata[lane]
        w.extend(global_store_dword(10, 44, 0)); // out[lane] = v44
        w.push(sop1(0x04, 126, 18)); // s_mov_b64 exec, s[18:19] (restore E0)
        let merge_lbl = w.len();
        w[br_skip_load] = s_cbranch_scc1((merge_lbl - br_skip_load - 1) as i16);

        w.push(sop2(0x00, 20, 20, 0x81)); // s20 += 1
        w.push(S_CMP_LT_U32 | (0x82 << 8) | 20); // s_cmp_lt_u32 s20, 2
        let back = w.len();
        w.push(s_cbranch_scc1((hdr as isize - back as isize - 1) as i16));

        let exit_lbl = w.len();
        w[br_exit] = s_cbranch_scc1((exit_lbl - br_exit - 1) as i16);
        if read_exit_phi {
            // Negative control: reading the forward exit phi escapes the dead closure
            w.push(vop1(0x01, 9, 256 + 44)); // v9 = v44
            w.push(vop2(0x1A, 10, 0, 0x82)); // v_lshlrev_b32 v10, 2, v0 (lane * 4)
            w.extend(global_store_dword(10, 9, 0)); // out[lane] = v9
        }
        w.push(S_ENDPGM);
        let rodata_off = w.len() * 4;
        w[lit_rel] = rodata_off as u32 - pc4;
        w.extend(RODATA);
        w
    };

    let pos_fssm = build_compute_fssm_image(0x008A, 64, &build_isa(false), &t1_records);
    let pos_dxil = wrap_fssm_in_nobc_dxil(5, &pos_fssm);
    let pos_dxbc = build_dxbc_container(&[(b"DXIL", &pos_dxil)]);
    let pos_container = parse_dxbc_container(&pos_dxbc).expect("parse dead forward phi DXBC");

    let compiled = compile_nobc_fssm_to_spirv_with_meta(
        &pos_container,
        &pos_dxil,
        ShaderStage::Compute,
        Some(&rs),
    )
    .expect("dead forward VGPR phi closure must compile on Wave64");
    assert_eq!(compiled.words[0], SPIRV_MAGIC);
    assert_eq!(
        validate_with_spirv_val(&compiled.words),
        None,
        "dead forward VGPR phi closure spirv-val"
    );

    let neg_fssm = build_compute_fssm_image(0x008A, 64, &build_isa(true), &t1_records);
    let neg_dxil = wrap_fssm_in_nobc_dxil(5, &neg_fssm);
    let neg_dxbc = build_dxbc_container(&[(b"DXIL", &neg_dxil)]);
    let neg_container = parse_dxbc_container(&neg_dxbc).expect("parse live exit phi DXBC");

    let err = compile_nobc_fssm_to_spirv_with_meta(
        &neg_container,
        &neg_dxil,
        ShaderStage::Compute,
        Some(&rs),
    )
    .expect_err("reading loop-exit mixed PC-pointer phi must stay fail-closed");
    let msg = format!("{err:?}");
    assert!(
        msg.contains("pc pointer read as data"),
        "expected 'pc pointer read as data' refusal, got: {msg}"
    );
}

/// A shader that binds nothing has no binding table: the table offset at `+0xE8` is unset, and
/// after the code come its `s_code_end` pad and further sections.
fn build_fssm_image_without_binding_table(isa_words: &[u32]) -> Vec<u8> {
    const UNSET: [u8; 4] = 0xDEAD_BEEFu32.to_le_bytes();
    let isa = words_to_bytes(isa_words);
    let code_off = 0x100usize;
    let code_end = code_off + isa.len();
    // The pad and a trailing section.
    let total_len = code_end + 16 + 32;
    let mut raw = vec![0u8; total_len];
    raw[0x00..0x04].copy_from_slice(&FSSM_MAGIC);
    raw[0x04..0x08].copy_from_slice(&FSSM_VERSION.to_le_bytes());
    raw[0x08..0x0C].copy_from_slice(&((total_len - 16) as u32).to_le_bytes());
    raw[0x10..0x14].copy_from_slice(&6u32.to_le_bytes());
    raw[0xC0..0xC4].copy_from_slice(&(code_off as u32).to_le_bytes());
    raw[0xC8..0xCC].copy_from_slice(&(isa.len() as u32).to_le_bytes());
    for at in [0xE8, 0xEC, 0xF0, 0xF4] {
        raw[at..at + 4].copy_from_slice(&UNSET);
    }
    raw[code_off..code_end].copy_from_slice(&isa);
    for word in raw[code_end..code_end + 16].chunks_exact_mut(4) {
        word.copy_from_slice(&S_CODE_END.to_le_bytes());
    }
    raw
}

#[test]
fn unpack_accepts_a_shader_without_a_binding_table() {
    let isa = [vop1(1, 0, 128), S_ENDPGM];
    let image = build_fssm_image_without_binding_table(&isa);
    let unpacked = unpack_nobc_fssm(&wrap_fssm_in_nobc_dxil(1, &image)).expect("unpack");
    assert_eq!(unpacked.code_end, 0x100 + isa.len() * 4);
    assert_eq!(unpacked.isa, words_to_bytes(&isa));
    assert!(unpacked.user_data.is_empty());
    assert!(unpacked.table1.is_empty());
}

#[test]
fn unpack_refuses_an_unset_code_end_that_contradicts_the_header() {
    let image = build_fssm_image_without_binding_table(&[vop1(1, 0, 128), S_ENDPGM]);
    let code_end = 0x108usize;
    let changed = |at: usize, value: u32| {
        let mut raw = image.clone();
        raw[at..at + 4].copy_from_slice(&value.to_le_bytes());
        raw
    };
    let mut cut = image.clone();
    cut.truncate(code_end + 12);
    let length = (cut.len() - 16) as u32;
    cut[0x08..0x0C].copy_from_slice(&length.to_le_bytes());
    for (name, raw) in [
        ("binding table entries are counted", changed(0xF8, 1)),
        ("user data entries are counted", changed(0xFC, 1)),
        ("a user data offset is given", changed(0xF0, 0x100)),
        ("only half of the code end is unset", changed(0xEC, 0)),
        (
            "only half of the user data offset is unset",
            changed(0xF4, 0),
        ),
        ("another code end", changed(0xE8, code_end as u32 + 4)),
        ("no pad after the code", changed(code_end, 0)),
        ("the image ends inside the pad", cut),
    ] {
        assert!(
            matches!(
                unpack_nobc_fssm(&wrap_fssm_in_nobc_dxil(1, &raw)),
                Err(ShaderBridgeError::Malformed(
                    "FSSM code_off + code_size != code_end"
                ))
            ),
            "{name}"
        );
    }
}

/// The attribute of an interpolation instruction is not the parameter it reads: the header
/// says which one it is.
#[test]
fn pixel_attributes_are_translated_to_the_parameters_the_header_names() {
    // Position in register 0 and a clip distance in register 1 stand in front of TEXCOORD in
    // register 2: attribute 0 has input slot 2, which is parameter 1.
    let isg1 = build_sig1_chunk(&[
        ("SV_Position", 0, 1, 3, 0, 0xF),
        ("SV_ClipDistance", 0, 2, 3, 1, 0x1),
        ("TEXCOORD", 0, 0, 3, 2, 0x3),
    ]);
    let osg1 = build_sig1_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    let compile = |table: &[u8]| {
        let fssm = build_fssm_image_with_table_bytes(&interpolated_ps_isa(), 3, table);
        let comp = zlib_compress(&fssm);
        let tail = build_xbch_envelope(XBCH_VERSION, &comp, fssm.len() as u32);
        let dxil = build_nobc_dxil_chunk(0, 6, 0, &tail);
        let dxbc = build_dxbc_container(&[(b"ISG1", &isg1), (b"OSG1", &osg1), (b"DXIL", &dxil)]);
        let container = parse_dxbc_container(&dxbc).expect("parse PS DXBC");
        compile_nobc_fssm_to_spirv(&container, &dxil, ShaderStage::Fragment, None)
    };
    let spv = compile(&[6, 2, 0x3, 0, 0, 0, 2, 2]).expect("compile PS");
    assert_eq!(validate_with_spirv_val(&spv), None, "PS spirv-val");
    assert_eq!(input_locations(&spv), [1]);

    // Without a table the attribute number is not taken for the parameter.
    let err = compile(&[]).expect_err("no table");
    assert!(
        matches!(
            err,
            ShaderBridgeError::Unsupported("NOBC FSSM pixel attribute has no input table entry")
        ),
        "{err:?}"
    );
}

/// `Location`s of the module's `Input` variables.
fn input_locations(words: &[u32]) -> Vec<u32> {
    const OP_VARIABLE: u32 = 59;
    const OP_DECORATE: u32 = 71;
    const STORAGE_INPUT: u32 = 1;
    const DEC_LOCATION: u32 = 30;
    let instructions = || {
        std::iter::successors(Some(5usize), |&i| {
            Some(i + (words[i] >> 16).max(1) as usize).filter(|&n| n < words.len())
        })
    };
    let inputs: Vec<u32> = instructions()
        .filter(|&i| words[i] & 0xFFFF == OP_VARIABLE && words[i + 3] == STORAGE_INPUT)
        .map(|i| words[i + 2])
        .collect();
    let mut locations: Vec<u32> = instructions()
        .filter(|&i| {
            words[i] & 0xFFFF == OP_DECORATE
                && words[i + 2] == DEC_LOCATION
                && inputs.contains(&words[i + 1])
        })
        .map(|i| words[i + 3])
        .collect();
    locations.sort_unstable();
    locations
}
