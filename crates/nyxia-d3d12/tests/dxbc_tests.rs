//! Unit tests for clean-room DXBC (`b"DXBC"`) container parsing and SM4/5 -> SPIR-V 1.6 translation.

use gantry_host_api::pipeline::ShaderStage;
use nyxia_d3d12::dxbc::{DXBC_MAGIC, compile_dxbc_to_spirv, parse_dxbc_container};
use nyxia_d3d12::shader::{SPIRV_MAGIC, ShaderBridgeError, ShaderCache};

fn build_sig_chunk(elements: &[(&str, u32, u32, u32, u32, u8)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(elements.len() as u32).to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    let str_base = 8 + elements.len() * 24;
    let mut strings = Vec::new();
    for &(name, sem_idx, sys_val, comp_ty, reg, mask) in elements {
        let name_off = str_base + strings.len();
        strings.extend_from_slice(name.as_bytes());
        strings.push(0);
        out.extend_from_slice(&(name_off as u32).to_le_bytes());
        out.extend_from_slice(&sem_idx.to_le_bytes());
        out.extend_from_slice(&sys_val.to_le_bytes());
        out.extend_from_slice(&comp_ty.to_le_bytes());
        out.extend_from_slice(&reg.to_le_bytes());
        out.push(mask);
        out.push(mask);
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    out.extend_from_slice(&strings);
    out
}

fn build_dxbc_container(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let header_size = 32 + chunks.len() * 4;
    let mut offsets = Vec::with_capacity(chunks.len());
    let mut cursor = header_size;
    for (_, payload) in chunks {
        offsets.push(cursor as u32);
        cursor += 8 + payload.len();
    }
    let mut out = Vec::with_capacity(cursor);
    out.extend_from_slice(&DXBC_MAGIC);
    out.extend_from_slice(&[0u8; 16]); // checksum
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&(cursor as u32).to_le_bytes());
    out.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    for off in offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    for (fourcc, payload) in chunks {
        out.extend_from_slice(*fourcc);
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(payload);
    }
    out
}

fn sm_inst(opcode: u16, extra_bits: u32, operands: &[u32]) -> Vec<u32> {
    let len = (1 + operands.len()) as u32;
    let mut words = Vec::with_capacity(len as usize);
    words.push(u32::from(opcode) | extra_bits | (len << 24));
    words.extend_from_slice(operands);
    words
}

fn op_mask(reg_type: u32, mask: u8, reg: u32) -> [u32; 2] {
    let tok = 2 | (u32::from(mask) << 4) | (reg_type << 12) | (1 << 20);
    [tok, reg]
}

fn op_swizzle(reg_type: u32, swiz: [u8; 4], reg: u32) -> [u32; 2] {
    let s = u32::from(swiz[0])
        | (u32::from(swiz[1]) << 2)
        | (u32::from(swiz[2]) << 4)
        | (u32::from(swiz[3]) << 6);
    let tok = 2 | (1 << 2) | (s << 4) | (reg_type << 12) | (1 << 20);
    [tok, reg]
}

fn op_swizzle_mod(reg_type: u32, swiz: [u8; 4], reg: u32, negate: bool, abs: bool) -> [u32; 3] {
    let s = u32::from(swiz[0])
        | (u32::from(swiz[1]) << 2)
        | (u32::from(swiz[2]) << 4)
        | (u32::from(swiz[3]) << 6);
    let tok = (1 << 31) | 2 | (1 << 2) | (s << 4) | (reg_type << 12) | (1 << 20);
    let ext = 1 | if negate { 1 << 6 } else { 0 } | if abs { 1 << 7 } else { 0 };
    [tok, ext, reg]
}

fn op_imm4(vals: [f32; 4]) -> [u32; 5] {
    let tok = 2 | (1 << 2) | (0xE4 << 4) | (4 << 12);
    [
        tok,
        vals[0].to_bits(),
        vals[1].to_bits(),
        vals[2].to_bits(),
        vals[3].to_bits(),
    ]
}

fn build_shex(prog_type: u16, major: u8, minor: u8, body_words: &[u32]) -> Vec<u8> {
    let ver = (u32::from(prog_type) << 16) | (u32::from(major) << 4) | u32::from(minor);
    let total_dwords = (2 + body_words.len()) as u32;
    let mut out = Vec::with_capacity(total_dwords as usize * 4);
    out.extend_from_slice(&ver.to_le_bytes());
    out.extend_from_slice(&total_dwords.to_le_bytes());
    for w in body_words {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

#[test]
fn dxbc_detects_dxil_container_cleanly() {
    let dxbc = build_dxbc_container(&[(b"DXIL", &[0x42, 0x43, 0xC0, 0xDE])]);
    let parsed = parse_dxbc_container(&dxbc).expect("parse DXBC");
    assert!(parsed.has_dxil);
    assert!(parsed.dxil_bytes.is_some());
    assert!(parsed.shader_bytes.is_none());

    let err = compile_dxbc_to_spirv(&dxbc, ShaderStage::Vertex).unwrap_err();
    assert!(matches!(err, ShaderBridgeError::Malformed(_)));
}

#[test]
fn dxbc_sm5_vertex_and_pixel_shaders_compile_to_spirv16() {
    let isgn = build_sig_chunk(&[("POSITION", 0, 0, 3, 0, 0xF), ("COLOR", 0, 0, 3, 1, 0xF)]);
    let osgn = build_sig_chunk(&[("SV_Position", 0, 1, 3, 0, 0xF), ("COLOR", 0, 0, 3, 1, 0xF)]);
    let mut vs_body = Vec::new();
    vs_body.extend(sm_inst(0x5F, 0, &op_mask(1, 0xF, 0))); // dcl_input v0
    vs_body.extend(sm_inst(0x5F, 0, &op_mask(1, 0xF, 1))); // dcl_input v1
    vs_body.extend(sm_inst(
        0x67,
        0,
        &[op_mask(2, 0xF, 0)[0], op_mask(2, 0xF, 0)[1], 1],
    )); // dcl_output_siv o0, position
    vs_body.extend(sm_inst(0x65, 0, &op_mask(2, 0xF, 1))); // dcl_output o1
    vs_body.extend(sm_inst(
        0x36,
        0,
        &[
            op_mask(2, 0xF, 0)[0],
            op_mask(2, 0xF, 0)[1],
            op_swizzle(1, [0, 1, 2, 3], 0)[0],
            op_swizzle(1, [0, 1, 2, 3], 0)[1],
        ],
    )); // mov o0, v0
    vs_body.extend(sm_inst(
        0x36,
        0,
        &[
            op_mask(2, 0xF, 1)[0],
            op_mask(2, 0xF, 1)[1],
            op_swizzle(1, [0, 1, 2, 3], 1)[0],
            op_swizzle(1, [0, 1, 2, 3], 1)[1],
        ],
    )); // mov o1, v1
    vs_body.extend(sm_inst(0x3E, 0, &[])); // ret
    let vs_shex = build_shex(1, 5, 0, &vs_body);
    let vs_dxbc = build_dxbc_container(&[(b"ISGN", &isgn), (b"OSGN", &osgn), (b"SHEX", &vs_shex)]);

    let vs_spv = compile_dxbc_to_spirv(&vs_dxbc, ShaderStage::Vertex).expect("compile VS DXBC");
    assert_eq!(vs_spv[0], SPIRV_MAGIC);
    assert_eq!(vs_spv[1], 0x0001_0600);

    // Pixel shader
    let ps_isgn = build_sig_chunk(&[("SV_Position", 0, 1, 3, 0, 0xF), ("COLOR", 0, 0, 3, 1, 0xF)]);
    let ps_osgn = build_sig_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    let mut ps_body = Vec::new();
    ps_body.extend(sm_inst(0x62, 2 << 11, &op_mask(1, 0xF, 1))); // dcl_input_ps linear v1
    ps_body.extend(sm_inst(0x65, 0, &op_mask(2, 0xF, 0))); // dcl_output o0
    ps_body.extend(sm_inst(
        0x36,
        0,
        &[
            op_mask(2, 0xF, 0)[0],
            op_mask(2, 0xF, 0)[1],
            op_swizzle(1, [0, 1, 2, 3], 1)[0],
            op_swizzle(1, [0, 1, 2, 3], 1)[1],
        ],
    )); // mov o0, v1
    ps_body.extend(sm_inst(0x3E, 0, &[])); // ret
    let ps_shex = build_shex(0, 5, 0, &ps_body);
    let ps_dxbc = build_dxbc_container(&[
        (b"ISGN", &ps_isgn),
        (b"OSGN", &ps_osgn),
        (b"SHEX", &ps_shex),
    ]);

    let cache = ShaderCache::new();
    let ps_spv = cache
        .get_or_compile(&ps_dxbc, ShaderStage::Fragment)
        .expect("ShaderCache DXBC PS");
    assert_eq!(ps_spv[0], SPIRV_MAGIC);
    assert_eq!(cache.misses(), 1);
    let ps_spv_2 = cache
        .get_or_compile(&ps_dxbc, ShaderStage::Fragment)
        .expect("ShaderCache hit");
    assert_eq!(cache.hits(), 1);
    assert_eq!(ps_spv, ps_spv_2);
}

#[test]
fn dxbc_sm5_compute_alu_and_descriptor_rejection() {
    // Compute shader exercising spec-accurate D3D10/11 opcodes:
    // dcl_thread_group (0x9B), dcl_temps (0x68), mov, add, mul_sat, mad, dp3 (0x10), dp4 (0x11),
    // min (0x33), max (0x34), rsq, sqrt, lt, ge, eq (0x18), ne, movc
    let mut cs_body = Vec::new();
    cs_body.extend(sm_inst(0x9B, 0, &[8, 8, 1])); // dcl_thread_group 8, 8, 1
    cs_body.extend(sm_inst(0x68, 0, &[3])); // dcl_temps 3

    let r0_dst = op_mask(0, 0xF, 0);
    let r1_dst = op_mask(0, 0xF, 1);
    let r2_dst = op_mask(0, 0xF, 2);
    let r0_src = op_swizzle(0, [0, 1, 2, 3], 0);
    let r1_src = op_swizzle(0, [0, 1, 2, 3], 1);
    let r2_src = op_swizzle(0, [0, 1, 2, 3], 2);
    let imm = op_imm4([1.0, 2.0, 3.0, 4.0]);

    cs_body.extend(sm_inst(
        0x36,
        0,
        &[r0_dst[0], r0_dst[1], imm[0], imm[1], imm[2], imm[3], imm[4]],
    )); // mov r0, l(...)
    cs_body.extend(sm_inst(
        0x00,
        0,
        &[
            r1_dst[0], r1_dst[1], r0_src[0], r0_src[1], imm[0], imm[1], imm[2], imm[3], imm[4],
        ],
    )); // add r1, r0, l(...)
    let r0_neg_abs = op_swizzle_mod(0, [0, 1, 2, 3], 0, true, true);
    cs_body.extend(sm_inst(
        0x38,
        1 << 13,
        &[
            r2_dst[0],
            r2_dst[1],
            r1_src[0],
            r1_src[1],
            r0_neg_abs[0],
            r0_neg_abs[1],
            r0_neg_abs[2],
        ],
    )); // mul_sat r2, r1, -|r0|
    cs_body.extend(sm_inst(
        0x32,
        0,
        &[
            r0_dst[0], r0_dst[1], r1_src[0], r1_src[1], r2_src[0], r2_src[1], imm[0], imm[1],
            imm[2], imm[3], imm[4],
        ],
    )); // mad
    cs_body.extend(sm_inst(
        0x10,
        0,
        &[
            r1_dst[0], r1_dst[1], r0_src[0], r0_src[1], r2_src[0], r2_src[1],
        ],
    )); // dp3 (0x10)
    cs_body.extend(sm_inst(
        0x11,
        0,
        &[
            r1_dst[0], r1_dst[1], r0_src[0], r0_src[1], r2_src[0], r2_src[1],
        ],
    )); // dp4 (0x11)
    cs_body.extend(sm_inst(
        0x33,
        0,
        &[
            r1_dst[0], r1_dst[1], r0_src[0], r0_src[1], r2_src[0], r2_src[1],
        ],
    )); // min (0x33)
    cs_body.extend(sm_inst(
        0x34,
        0,
        &[
            r1_dst[0], r1_dst[1], r0_src[0], r0_src[1], r2_src[0], r2_src[1],
        ],
    )); // max (0x34)
    cs_body.extend(sm_inst(
        0x44,
        0,
        &[r1_dst[0], r1_dst[1], r0_src[0], r0_src[1]],
    )); // rsq
    cs_body.extend(sm_inst(
        0x4B,
        0,
        &[r1_dst[0], r1_dst[1], r0_src[0], r0_src[1]],
    )); // sqrt
    cs_body.extend(sm_inst(
        0x31,
        0,
        &[
            r1_dst[0], r1_dst[1], r0_src[0], r0_src[1], r2_src[0], r2_src[1],
        ],
    )); // lt
    cs_body.extend(sm_inst(
        0x1D,
        0,
        &[
            r1_dst[0], r1_dst[1], r0_src[0], r0_src[1], r2_src[0], r2_src[1],
        ],
    )); // ge
    cs_body.extend(sm_inst(
        0x18,
        0,
        &[
            r1_dst[0], r1_dst[1], r0_src[0], r0_src[1], r2_src[0], r2_src[1],
        ],
    )); // eq (0x18)
    cs_body.extend(sm_inst(
        0x39,
        0,
        &[
            r1_dst[0], r1_dst[1], r0_src[0], r0_src[1], r2_src[0], r2_src[1],
        ],
    )); // ne
    cs_body.extend(sm_inst(
        0x37,
        0,
        &[
            r0_dst[0], r0_dst[1], r1_src[0], r1_src[1], r2_src[0], r2_src[1], imm[0], imm[1],
            imm[2], imm[3], imm[4],
        ],
    )); // movc
    cs_body.extend(sm_inst(0x3E, 0, &[])); // ret

    let cs_shex = build_shex(5, 5, 0, &cs_body);
    let cs_dxbc = build_dxbc_container(&[(b"SHEX", &cs_shex)]);
    let cs_spv = compile_dxbc_to_spirv(&cs_dxbc, ShaderStage::Compute).expect("compile CS DXBC");
    assert_eq!(cs_spv[0], SPIRV_MAGIC);
    assert_eq!(cs_spv[1], 0x0001_0600);

    // Shaders declaring constant buffers/textures/samplers are rejected cleanly as Unsupported
    let mut cb_body = Vec::new();
    cb_body.extend(sm_inst(0x9B, 0, &[1, 1, 1]));
    let cb_dcl_tok = 2 | (0xF << 4) | (8 << 12) | (2 << 20);
    cb_body.extend(sm_inst(0x59, 0, &[cb_dcl_tok, 0, 2])); // dcl_constantbuffer cb0[2]
    cb_body.extend(sm_inst(0x3E, 0, &[]));
    let cb_dxbc = build_dxbc_container(&[(b"SHEX", &build_shex(5, 5, 0, &cb_body))]);
    let err = compile_dxbc_to_spirv(&cb_dxbc, ShaderStage::Compute).unwrap_err();
    assert!(matches!(err, ShaderBridgeError::Unsupported(_)));
}

#[test]
fn dxbc_sm5_sampler_table_uses_16_byte_stride_for_s1() {
    use gantry_host_api::descriptor::DescriptorKind;
    use gantry_host_api::pipeline::TableRange;
    use nyxia_d3d12::dxbc::compile_dxbc_to_spirv_with_root;
    use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};

    let ps_isgn = build_sig_chunk(&[
        ("SV_Position", 0, 1, 3, 0, 0xF),
        ("TEXCOORD", 0, 0, 3, 1, 0x3),
    ]);
    let ps_osgn = build_sig_chunk(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    let mut ps_body = Vec::new();
    let samp_tok =
        |slot: u32| -> [u32; 2] { [2 | (1 << 2) | (0xE4 << 4) | (6 << 12) | (1 << 20), slot] };
    let res_tok =
        |slot: u32| -> [u32; 2] { [2 | (1 << 2) | (0xE4 << 4) | (7 << 12) | (1 << 20), slot] };
    // dcl_sampler s1
    ps_body.extend(sm_inst(0x5A, 0, &samp_tok(1)));
    // dcl_resource_texture2d t0
    ps_body.extend(sm_inst(
        0x58,
        2 << 11,
        &[res_tok(0)[0], res_tok(0)[1], 0x5555],
    ));
    // dcl_input_ps linear v1.xy
    ps_body.extend(sm_inst(0x62, 2 << 11, &op_mask(1, 0x3, 1)));
    // dcl_output o0
    ps_body.extend(sm_inst(0x65, 0, &op_mask(2, 0xF, 0)));
    // sample o0, v1, t0, s1
    ps_body.extend(sm_inst(
        0x45,
        0,
        &[
            op_mask(2, 0xF, 0)[0],
            op_mask(2, 0xF, 0)[1],
            op_swizzle(1, [0, 1, 2, 3], 1)[0],
            op_swizzle(1, [0, 1, 2, 3], 1)[1],
            res_tok(0)[0],
            res_tok(0)[1],
            samp_tok(1)[0],
            samp_tok(1)[1],
        ],
    ));
    ps_body.extend(sm_inst(0x3E, 0, &[]));
    let ps_dxbc = build_dxbc_container(&[
        (b"ISGN", &ps_isgn),
        (b"OSGN", &ps_osgn),
        (b"SHEX", &build_shex(0, 5, 0, &ps_body)),
    ]);

    let rs = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::ShaderResourceView, 1)],
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![TableRange::new(DescriptorKind::Sampler, 2)],
            },
        ],
        static_samplers: Vec::new(),
    };
    let spv = compile_dxbc_to_spirv_with_root(&ps_dxbc, ShaderStage::Fragment, Some(&rs))
        .expect("compile PS with s1");
    assert_eq!(spv[0], SPIRV_MAGIC);
    // Verify OpConstant %u32 16 is emitted for s1 (16-byte sampler heap stride), not 32.
    let has_const_16 = spv.windows(4).any(|w| (w[0] & 0xFFFF) == 43 && w[3] == 16);
    let has_const_32 = spv.windows(4).any(|w| (w[0] & 0xFFFF) == 43 && w[3] == 32);
    assert!(has_const_16, "expected 16-byte offset constant for s1");
    assert!(
        !has_const_32,
        "must not use 32-byte stride for sampler table"
    );
}
