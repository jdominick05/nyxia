use gantry_host_api::descriptor::DescriptorKind;
use gantry_host_api::pipeline::{ShaderStage, TableRange};

use crate::root_sig::{NyrsRootSignature, RootParamMeta};
use crate::shader::ShaderBridgeError;

use super::consts::{DEC_OFFSET, OP_MEMBER_DECORATE, OP_TYPE_POINTER, SC_PUSH_CONSTANT};
use super::{compile_dxbc_to_spirv_with_root, parse_dxbc_container, parse_dxbc_psv0_mesh_info};

fn build_sig(entries: &[(&str, u32, u32, u32, u32, u8)]) -> Vec<u8> {
    let count = entries.len();
    let header_size = 8 + count * 24;
    let mut names = Vec::new();
    let mut offs = Vec::new();
    for &(name, ..) in entries {
        offs.push((header_size + names.len()) as u32);
        names.extend_from_slice(name.as_bytes());
        names.push(0);
    }
    let mut out = Vec::with_capacity(header_size + names.len());
    out.extend_from_slice(&(count as u32).to_le_bytes());
    out.extend_from_slice(&8u32.to_le_bytes());
    for (i, &(_, sem_idx, sys_val, comp_type, reg, mask)) in entries.iter().enumerate() {
        out.extend_from_slice(&offs[i].to_le_bytes());
        out.extend_from_slice(&sem_idx.to_le_bytes());
        out.extend_from_slice(&sys_val.to_le_bytes());
        out.extend_from_slice(&comp_type.to_le_bytes());
        out.extend_from_slice(&reg.to_le_bytes());
        out.extend_from_slice(&[mask, mask, 0, 0]);
    }
    out.extend_from_slice(&names);
    out
}

fn build_container(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let header = 32 + chunks.len() * 4;
    let mut body = Vec::new();
    let mut offsets = Vec::new();
    for &(tag, data) in chunks {
        offsets.push((header + body.len()) as u32);
        body.extend_from_slice(tag);
        body.extend_from_slice(&(data.len() as u32).to_le_bytes());
        body.extend_from_slice(data);
    }
    let total = (header + body.len()) as u32;
    let mut out = Vec::with_capacity(total as usize);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&total.to_le_bytes());
    out.extend_from_slice(&(chunks.len() as u32).to_le_bytes());
    for off in offsets {
        out.extend_from_slice(&off.to_le_bytes());
    }
    out.extend_from_slice(&body);
    out
}

fn build_shex(stage: u32, major: u32, minor: u32, body: &[u32]) -> Vec<u8> {
    let len = (2 + body.len()) as u32;
    let mut words = Vec::with_capacity(len as usize);
    words.push((stage << 16) | (major << 4) | minor);
    words.push(len);
    words.extend_from_slice(body);
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    bytes
}

fn sm_inst(op: u32, flags: u32, operands: &[u32]) -> Vec<u32> {
    let len = 1 + operands.len() as u32;
    let mut out = Vec::with_capacity(len as usize);
    out.push(op | flags | (len << 24));
    out.extend_from_slice(operands);
    out
}

fn op_mask(kind: u32, mask: u32, idx: u32) -> [u32; 2] {
    [2 | (mask << 4) | (kind << 12) | (1 << 20), idx]
}

fn op_swiz(kind: u32, s: [u32; 4], idx: u32) -> [u32; 2] {
    let sw = s[0] | (s[1] << 2) | (s[2] << 4) | (s[3] << 6);
    [2 | (1 << 2) | (sw << 4) | (kind << 12) | (1 << 20), idx]
}

fn extract_push_member_offsets(spv: &[u32]) -> Vec<u32> {
    let mut pc_type_id = None;
    let mut i = 5;
    while i < spv.len() {
        let wc = (spv[i] >> 16) as usize;
        let op = spv[i] & 0xFFFF;
        if wc == 0 || i + wc > spv.len() {
            break;
        }
        if op == u32::from(OP_TYPE_POINTER) && wc >= 4 && spv[i + 2] == SC_PUSH_CONSTANT {
            pc_type_id = Some(spv[i + 3]);
            break;
        }
        i += wc;
    }
    let pc_type_id = pc_type_id.expect("expected PushConstant struct pointer type");
    let mut offsets = Vec::new();
    let mut j = 5;
    while j < spv.len() {
        let wc = (spv[j] >> 16) as usize;
        let op = spv[j] & 0xFFFF;
        if wc == 0 || j + wc > spv.len() {
            break;
        }
        if op == u32::from(OP_MEMBER_DECORATE)
            && wc >= 5
            && spv[j + 1] == pc_type_id
            && spv[j + 3] == DEC_OFFSET
        {
            offsets.push(spv[j + 4]);
        }
        j += wc;
    }
    offsets
}

#[test]
fn multi_range_tables_emit_single_uvec2_with_cumulative_byte_offsets() {
    let isgn = build_sig(&[
        ("SV_Position", 0, 1, 3, 0, 0xF),
        ("TEXCOORD", 0, 0, 3, 1, 0x3),
    ]);
    let osgn = build_sig(&[("SV_Target", 0, 0, 3, 0, 0xF)]);
    let samp_tok =
        |slot: u32| -> [u32; 2] { [2 | (1 << 2) | (0xE4 << 4) | (6 << 12) | (1 << 20), slot] };
    let res_tok =
        |slot: u32| -> [u32; 2] { [2 | (1 << 2) | (0xE4 << 4) | (7 << 12) | (1 << 20), slot] };
    let mut body = Vec::new();
    body.extend(sm_inst(0x5A, 0, &samp_tok(3)));
    body.extend(sm_inst(
        0x58,
        2 << 11,
        &[res_tok(0)[0], res_tok(0)[1], 0x5555],
    ));
    body.extend(sm_inst(0x62, 2 << 11, &op_mask(1, 0x3, 1)));
    body.extend(sm_inst(0x65, 0, &op_mask(2, 0xF, 0)));
    body.extend(sm_inst(
        0x45,
        0,
        &[
            op_mask(2, 0xF, 0)[0],
            op_mask(2, 0xF, 0)[1],
            op_swiz(1, [0, 1, 2, 3], 1)[0],
            op_swiz(1, [0, 1, 2, 3], 1)[1],
            res_tok(0)[0],
            res_tok(0)[1],
            samp_tok(3)[0],
            samp_tok(3)[1],
        ],
    ));
    body.extend(sm_inst(0x3E, 0, &[]));
    let dxbc = build_container(&[
        (b"ISGN", &isgn),
        (b"OSGN", &osgn),
        (b"SHEX", &build_shex(0, 5, 0, &body)),
    ]);

    // Table 0: [CBV:1, UAV:1, SRV:1] -> 1 uvec2 @ offset 0; SRV t0 is at slot 2 -> byte 64.
    // Table 1: [Sampler:2, Sampler:2] -> 1 uvec2 @ offset 8; Sampler s3 is at slot 3 -> byte 48.
    let rs = NyrsRootSignature {
        parameters: vec![
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![
                    TableRange::new(DescriptorKind::ConstantBufferView, 1),
                    TableRange::new(DescriptorKind::UnorderedAccessView, 1),
                    TableRange::new(DescriptorKind::ShaderResourceView, 1),
                ],
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 0,
                ranges: vec![
                    TableRange::new(DescriptorKind::Sampler, 2),
                    TableRange::new(DescriptorKind::Sampler, 2),
                ],
            },
            RootParamMeta::Table {
                shader_register: 0,
                register_space: 2,
                ranges: Vec::new(),
            },
        ],
        static_samplers: Vec::new(),
    };
    let spv = compile_dxbc_to_spirv_with_root(&dxbc, ShaderStage::Fragment, Some(&rs))
        .expect("compile multi-range PS");
    assert_eq!(extract_push_member_offsets(&spv), vec![0, 8]);
    let has_const_64 = spv.windows(4).any(|w| (w[0] & 0xFFFF) == 43 && w[3] == 64);
    let has_const_48 = spv.windows(4).any(|w| (w[0] & 0xFFFF) == 43 && w[3] == 48);
    assert!(has_const_64, "expected 64-byte cumulative offset for t0");
    assert!(has_const_48, "expected 48-byte cumulative offset for s3");
}

fn make_psv0_mesh(
    info_size: usize,
    group_shared: u32,
    max_verts: u16,
    max_prims: u16,
    stage: u8,
    topology: u8,
    threads: [u32; 3],
) -> Vec<u8> {
    let mut buf = vec![0u8; 4 + info_size];
    buf[0..4].copy_from_slice(&(info_size as u32).to_le_bytes());
    if info_size >= 16 {
        buf[4..8].copy_from_slice(&group_shared.to_le_bytes());
        buf[16..18].copy_from_slice(&max_verts.to_le_bytes());
        buf[18..20].copy_from_slice(&max_prims.to_le_bytes());
    }
    if info_size >= 36 {
        buf[4 + 0x18] = stage;
        buf[4 + 0x1A] = 1;
        buf[4 + 0x1B] = topology;
    }
    if info_size >= 48 {
        buf[4 + 0x24..4 + 0x28].copy_from_slice(&threads[0].to_le_bytes());
        buf[4 + 0x28..4 + 0x2C].copy_from_slice(&threads[1].to_le_bytes());
        buf[4 + 0x2C..4 + 0x30].copy_from_slice(&threads[2].to_le_bytes());
    }
    buf
}

#[test]
fn parse_dxbc_psv0_mesh_info_valid_and_fail_closed_cases() {
    let tri = make_psv0_mesh(48, 256, 64, 32, 13, 2, [32, 1, 1]);
    let info = parse_dxbc_psv0_mesh_info(&tri).expect("valid triangle PSV0");
    assert_eq!(info.group_shared_bytes_used, 256);
    assert_eq!(info.max_output_vertices, 64);
    assert_eq!(info.max_output_primitives, 32);
    assert_eq!(info.sig_prim_vectors, 1);
    assert_eq!(info.topology, gfx10_spv::spirv::MeshTopology::Triangles);
    assert_eq!(info.group_size, 32);

    let line = make_psv0_mesh(52, 0, 128, 64, 13, 1, [8, 4, 2]);
    let info_l = parse_dxbc_psv0_mesh_info(&line).expect("valid line PSV0");
    assert_eq!(info_l.topology, gfx10_spv::spirv::MeshTopology::Lines);
    assert_eq!(info_l.group_size, 64);

    // Truncated header / runtime info / v0 / v1.
    assert!(parse_dxbc_psv0_mesh_info(&[0u8; 2]).is_err());
    assert!(parse_dxbc_psv0_mesh_info(&tri[..20]).is_err());
    let v0_only = make_psv0_mesh(24, 0, 3, 1, 13, 2, [1, 1, 1]);
    assert!(parse_dxbc_psv0_mesh_info(&v0_only).is_err());
    let v1_only = make_psv0_mesh(36, 0, 3, 1, 13, 2, [1, 1, 1]);
    assert!(parse_dxbc_psv0_mesh_info(&v1_only).is_err());

    // Wrong stage.
    let wrong_stage = make_psv0_mesh(48, 0, 3, 1, 1, 2, [1, 1, 1]);
    assert!(parse_dxbc_psv0_mesh_info(&wrong_stage).is_err());

    // Unsupported/undefined topologies (0 = undefined, 3 = LastEntry sentinel).
    let undef_topo = make_psv0_mesh(48, 0, 3, 1, 13, 0, [1, 1, 1]);
    assert!(matches!(
        parse_dxbc_psv0_mesh_info(&undef_topo),
        Err(ShaderBridgeError::Unsupported(_))
    ));
    let pts_topo = make_psv0_mesh(48, 0, 3, 1, 13, 3, [1, 1, 1]);
    assert!(matches!(
        parse_dxbc_psv0_mesh_info(&pts_topo),
        Err(ShaderBridgeError::Unsupported(_))
    ));

    // Out-of-range vertex/primitive/threadgroup counts and multiplication overflow.
    for (mv, mp, th) in [
        (0, 1, [1, 1, 1]),
        (257, 1, [1, 1, 1]),
        (3, 0, [1, 1, 1]),
        (3, 257, [1, 1, 1]),
        (3, 1, [0, 1, 1]),
        (3, 1, [257, 1, 1]),
        (3, 1, [16, 17, 1]),
        (3, 1, [u32::MAX, 2, 1]),
    ] {
        let bad = make_psv0_mesh(48, 0, mv, mp, 13, 2, th);
        assert!(
            parse_dxbc_psv0_mesh_info(&bad).is_err(),
            "expected reject for mv={mv} mp={mp} th={th:?}"
        );
    }

    // Container capture of PSV0 chunk.
    let mut container_bytes = Vec::new();
    container_bytes.extend_from_slice(b"DXBC");
    container_bytes.extend_from_slice(&[0u8; 20]);
    let chunk_off = 32 + 4;
    let total = chunk_off + 8 + tri.len();
    container_bytes.extend_from_slice(&(total as u32).to_le_bytes());
    container_bytes.extend_from_slice(&1u32.to_le_bytes());
    container_bytes.extend_from_slice(&(chunk_off as u32).to_le_bytes());
    container_bytes.extend_from_slice(b"PSV0");
    container_bytes.extend_from_slice(&(tri.len() as u32).to_le_bytes());
    container_bytes.extend_from_slice(&tri);
    let parsed = parse_dxbc_container(&container_bytes).expect("parse DXBC with PSV0");
    assert_eq!(parsed.psv0_bytes, Some(tri.as_slice()));
}
