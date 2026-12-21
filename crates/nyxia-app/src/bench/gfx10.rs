use gantry_host_api::pipeline::ShaderStage;
use nyxia_d3d12::shader::{
    NyxsInput, NyxsInputKind, NyxsRootShape, NyxsSgprBinding, NyxsShaderPackage,
};

const NULL_SOFFSET: u32 = gfx10_spv::gfx10::NULL as u32;
pub(super) const LITERAL: u32 = 255;
pub(super) const S_ENDPGM: u32 = 0xBF81_0000;
pub(super) const S_BARRIER: u32 = 0xBF8A_0000;
pub(super) const S_WAITCNT_ZERO: u32 = 0xBF8C_0000;

pub(super) const F_ZERO: u32 = 128;
pub(super) const F_HALF: u32 = 240;
pub(super) const F_ONE: u32 = 242;
pub(super) const F_NEG_ONE: u32 = 243;
pub(super) const F_TWO: u32 = 244;

#[inline]
pub(super) const fn vgpr(n: u32) -> u32 {
    256 + n
}

#[inline]
pub(super) const fn inline_u32(val: u32) -> u32 {
    128 + val
}

pub(super) const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
    0x7E00_0000 | (vdst << 17) | (op << 9) | src0
}

pub(super) const fn vop2(op: u32, vdst: u32, vsrc1: u32, src0: u32) -> u32 {
    (op << 25) | (vdst << 17) | (vsrc1 << 9) | src0
}

pub(super) const fn vopc(op: u32, vsrc1: u32, src0: u32) -> u32 {
    0x7C00_0000 | (op << 17) | (vsrc1 << 9) | src0
}

pub(super) const fn sop2(op: u32, sdst: u32, ssrc1: u32, ssrc0: u32) -> u32 {
    0x8000_0000 | (op << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0
}

pub(super) const fn sopp(op: u32, simm16: i16) -> u32 {
    0xBF80_0000 | (op << 16) | ((simm16 as u16) as u32)
}

pub(super) const fn ds_write_b32(vaddr: u32, vdata: u32, offset0: u8) -> [u32; 2] {
    let w0 = 0xD800_0000 | (0x00D << 18) | (offset0 as u32);
    let w1 = ((vdata & 0xFF) << 8) | (vaddr & 0xFF);
    [w0, w1]
}

pub(super) const fn ds_read_b32(vdst: u32, vaddr: u32, offset0: u8) -> [u32; 2] {
    let w0 = 0xD800_0000 | (0x036 << 18) | (offset0 as u32);
    let w1 = ((vdst & 0xFF) << 24) | (vaddr & 0xFF);
    [w0, w1]
}

pub(super) const fn mubuf(
    opcode: u32,
    vdata: u32,
    vaddr: u32,
    srsrc_base: u32,
    offen: bool,
) -> [u32; 2] {
    let w0 = 0xE000_0000 | (opcode << 18) | if offen { 1 << 12 } else { 0 };
    let w1 = (NULL_SOFFSET << 24) | ((srsrc_base / 4) << 16) | (vdata << 8) | vaddr;
    [w0, w1]
}

pub(super) const fn mubuf_off(
    opcode: u32,
    vdata: u32,
    vaddr: u32,
    srsrc_base: u32,
    offset: u32,
) -> [u32; 2] {
    let w0 = 0xE000_0000 | (opcode << 18) | (offset & 0x0FFF);
    let w1 = (NULL_SOFFSET << 24) | ((srsrc_base / 4) << 16) | (vdata << 8) | vaddr;
    [w0, w1]
}

// ============================================================================
// Clean-room GFX10.3 NYXS shader builders (6 pages)
// ============================================================================

/// Helper: compute pixel coordinates `(v2=x, v3=y)` clamped to `(s0-1, s1-1)`
/// and byte offset `v4 = (y * s0 + x) * 4` for `256x256` or arbitrary `(s0, s1)`.
pub(super) fn emit_compute_coords(w: &mut Vec<u32>) {
    // v2 = x = (s4 << 3) | v0; v3 = y = (s5 << 3) | v1
    w.push(vop1(0x01, 2, 4)); // v_mov_b32 v2, s4 (GroupId X)
    w.push(vop2(0x1A, 2, 2, inline_u32(3))); // v_lshlrev_b32 v2, 3, v2
    w.push(vop2(0x1C, 2, 2, vgpr(0))); // v_or_b32 v2, v0, v2

    w.push(vop1(0x01, 3, 5)); // v_mov_b32 v3, s5 (GroupId Y)
    w.push(vop2(0x1A, 3, 3, inline_u32(3)));
    w.push(vop2(0x1C, 3, 3, vgpr(1)));

    // Clamp to s0-1 / s1-1
    w.push(vop1(0x01, 40, inline_u32(1)));
    w.push(vop2(0x26, 40, 40, 0)); // v40 = s0 - 1
    w.push(vop2(0x13, 2, 2, vgpr(40)));
    w.push(vop1(0x01, 40, inline_u32(1)));
    w.push(vop2(0x26, 40, 40, 1)); // v40 = s1 - 1
    w.push(vop2(0x13, 3, 3, vgpr(40)));

    // v4 = (y * s0 + x) * 4
    w.push(vop1(0x06, 4, vgpr(3)));
    w.push(vop1(0x06, 5, 0));
    w.push(vop2(0x08, 4, 4, vgpr(5)));
    w.push(vop1(0x06, 5, vgpr(2)));
    w.push(vop2(0x03, 4, 4, vgpr(5)));
    w.push(vop1(0x07, 4, vgpr(4)));
    w.push(vop2(0x1A, 4, 4, inline_u32(2)));
}

/// Helper: pack `(v20=r, v21=g, v22=b)` in `0.0..=1.0` into `v23` RGBA8 and store to `u0` (`s[8:11]`).
pub(super) fn emit_pack_and_store_rgba8(w: &mut Vec<u32>) {
    // Clamp each channel to [0, 1] via v_max_f32(..., 0.0) and v_min_f32(..., 1.0)
    for reg in [20u32, 21, 22] {
        w.push(vop2(0x10, reg, reg, F_ZERO)); // v_max_f32
        w.push(vop2(0x0F, reg, reg, F_ONE)); // v_min_f32
    }
    w.push(vop1(0x01, 40, LITERAL));
    w.push(255.0f32.to_bits());
    for (src, dst) in [(20u32, 24u32), (21, 25), (22, 26)] {
        w.push(vop2(0x08, dst, src, vgpr(40)));
        w.push(vop1(0x07, dst, vgpr(dst))); // v_cvt_u32_f32
    }
    w.push(vop2(0x1A, 25, 25, inline_u32(8)));
    w.push(vop2(0x1A, 26, 26, inline_u32(16)));
    w.push(vop2(0x1C, 23, 24, vgpr(25)));
    w.push(vop2(0x1C, 23, 23, vgpr(26)));
    w.push(vop1(0x01, 40, LITERAL));
    w.push(0xFF00_0000);
    w.push(vop2(0x1C, 23, 23, vgpr(40)));

    w.extend(mubuf(0x1C, 23, 4, 8, true)); // buffer_store_dword v23, v4, s[8:11], 0 offen
    w.push(S_WAITCNT_ZERO);
    w.push(S_ENDPGM);
}

pub(super) fn standard_bench_nyxs(
    code: &[u32],
    lds_dwords: u32,
    extra_uavs: usize,
    with_srv: bool,
) -> Vec<u8> {
    let mut root_shapes = vec![NyxsRootShape::Constants(4), NyxsRootShape::Descriptor];
    for _ in 0..extra_uavs {
        root_shapes.push(NyxsRootShape::Descriptor);
    }
    if with_srv {
        root_shapes.push(NyxsRootShape::Descriptor);
    }

    let mut sgpr_bindings = vec![
        (0, NyxsSgprBinding::Constant { field: 0, dword: 0 }),
        (1, NyxsSgprBinding::Constant { field: 0, dword: 1 }),
        (2, NyxsSgprBinding::Constant { field: 0, dword: 2 }),
        (3, NyxsSgprBinding::Constant { field: 0, dword: 3 }),
        (8, NyxsSgprBinding::Descriptor { field: 1, dword: 0 }),
        (9, NyxsSgprBinding::Descriptor { field: 1, dword: 1 }),
        (10, NyxsSgprBinding::Descriptor { field: 1, dword: 2 }),
        (11, NyxsSgprBinding::Descriptor { field: 1, dword: 3 }),
    ];
    let mut next_field = 2usize;
    let mut next_sgpr = 12u8;
    for _ in 0..extra_uavs {
        for dw in 0..4u8 {
            sgpr_bindings.push((
                next_sgpr + dw,
                NyxsSgprBinding::Descriptor {
                    field: next_field,
                    dword: u32::from(dw),
                },
            ));
        }
        next_field += 1;
        next_sgpr += 4;
    }
    if with_srv {
        for dw in 0..4u8 {
            sgpr_bindings.push((
                next_sgpr + dw,
                NyxsSgprBinding::Descriptor {
                    field: next_field,
                    dword: u32::from(dw),
                },
            ));
        }
    }

    NyxsShaderPackage {
        stage: ShaderStage::Compute,
        workgroup: [8, 8, 1],
        code: code.iter().flat_map(|w| w.to_le_bytes()).collect(),
        inputs: vec![
            NyxsInput {
                is_sgpr: false,
                reg: 0,
                kind: NyxsInputKind::ThreadIdInGroup(0),
            },
            NyxsInput {
                is_sgpr: false,
                reg: 1,
                kind: NyxsInputKind::ThreadIdInGroup(1),
            },
            NyxsInput {
                is_sgpr: true,
                reg: 4,
                kind: NyxsInputKind::GroupId(0),
            },
            NyxsInput {
                is_sgpr: true,
                reg: 5,
                kind: NyxsInputKind::GroupId(1),
            },
        ],
        exports: Vec::new(),
        root_shapes,
        sgpr_bindings,
        initialized_sgprs: None,
        lds_dwords,
        wave64: false,
        has_static_samplers: false,
    }
    .encode()
}
