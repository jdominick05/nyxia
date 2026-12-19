//! Synthetic DXIL CFG tests verifying structured control-flow lowering and SPIR-V 1.6 validity.

use std::collections::{HashMap, HashSet};

use gantry_host_api::pipeline::ShaderStage;
use nyxia_d3d12::dxil::{DXIL_MAGIC, LLVM_BITCODE_MAGIC, compile_dxil_to_spirv};
use nyxia_d3d12::shader::{SPIRV_MAGIC, ShaderBridgeError};

const OP_CAPABILITY: u16 = 17;
const CAP_INT64: u32 = 11;
const OP_LABEL: u16 = 248;
const OP_LOOP_MERGE: u16 = 246;
const OP_SELECTION_MERGE: u16 = 247;
const OP_BRANCH: u16 = 249;
const OP_BRANCH_CONDITIONAL: u16 = 250;
const OP_RETURN: u16 = 253;
const OP_UNREACHABLE: u16 = 255;
const OP_PHI: u16 = 245;

struct BitWriter {
    bytes: Vec<u8>,
    bit_pos: usize,
    width_stack: Vec<(u32, usize)>,
}

impl BitWriter {
    fn new() -> Self {
        Self {
            bytes: LLVM_BITCODE_MAGIC.to_vec(),
            bit_pos: 32,
            width_stack: vec![(2, 0)],
        }
    }

    fn cur_width(&self) -> u32 {
        self.width_stack.last().map_or(2, |w| w.0)
    }

    fn write_bits(&mut self, val: u64, width: u32) {
        for i in 0..width as usize {
            let bp = self.bit_pos + i;
            if bp / 8 >= self.bytes.len() {
                self.bytes.push(0);
            }
            if ((val >> i) & 1) != 0 {
                self.bytes[bp / 8] |= 1 << (bp % 8);
            }
        }
        self.bit_pos += width as usize;
    }

    fn write_vbr(&mut self, mut val: u64, width: u32) {
        let mask = (1u64 << (width - 1)) - 1;
        let cont = 1u64 << (width - 1);
        loop {
            let chunk = val & mask;
            val >>= width - 1;
            if val == 0 {
                self.write_bits(chunk, width);
                break;
            }
            self.write_bits(chunk | cont, width);
        }
    }

    fn align_32(&mut self) {
        let rem = self.bit_pos % 32;
        if rem != 0 {
            self.write_bits(0, (32 - rem) as u32);
        }
    }

    fn enter_subblock(&mut self, block_id: u32, new_width: u32) {
        let cw = self.cur_width();
        self.write_bits(1, cw);
        self.write_vbr(u64::from(block_id), 8);
        self.write_vbr(u64::from(new_width), 4);
        self.align_32();
        let size_pos = self.bit_pos;
        self.write_bits(0, 32);
        self.width_stack.push((new_width, size_pos));
    }

    fn end_block(&mut self) {
        let cw = self.cur_width();
        self.write_bits(0, cw);
        self.align_32();
        let (_, size_pos) = self.width_stack.pop().expect("block stack");
        let words = ((self.bit_pos - (size_pos + 32)) / 32) as u32;
        let byte_idx = size_pos / 8;
        self.bytes[byte_idx..byte_idx + 4].copy_from_slice(&words.to_le_bytes());
    }

    fn unabbrev(&mut self, code: u64, ops: &[u64]) {
        let cw = self.cur_width();
        self.write_bits(3, cw);
        self.write_vbr(code, 6);
        self.write_vbr(ops.len() as u64, 6);
        for &op in ops {
            self.write_vbr(op, 6);
        }
    }

    fn unabbrev_str(&mut self, code: u64, prefix: &[u64], s: &str) {
        let mut ops = prefix.to_vec();
        for &b in s.as_bytes() {
            ops.push(u64::from(b));
        }
        self.unabbrev(code, &ops);
    }

    fn phi(&mut self, ty_id: u64, cur_nv: u64, incoming: &[(u64, u64)]) {
        let mut ops = Vec::with_capacity(1 + incoming.len() * 2);
        ops.push(ty_id);
        for &(val, bb) in incoming {
            ops.push(encode_sign_rotated(cur_nv as i64 - val as i64));
            ops.push(bb);
        }
        self.unabbrev(16, &ops);
    }

    fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

fn encode_sign_rotated(v: i64) -> u64 {
    if v >= 0 {
        (v as u64) << 1
    } else {
        ((-v as u64) << 1) | 1
    }
}

fn build_dxil_chunk(kind: u16, major: u8, minor: u8, bitcode: &[u8]) -> Vec<u8> {
    let prog_ver = (u32::from(kind) << 16) | (u32::from(major) << 4) | u32::from(minor);
    let total_bytes = 24 + bitcode.len();
    let size_u32 = total_bytes.div_ceil(4) as u32;
    let mut out = Vec::with_capacity(size_u32 as usize * 4);
    out.extend_from_slice(&prog_ver.to_le_bytes());
    out.extend_from_slice(&size_u32.to_le_bytes());
    out.extend_from_slice(&DXIL_MAGIC.to_le_bytes());
    out.extend_from_slice(&0x0001_0000u32.to_le_bytes());
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&(bitcode.len() as u32).to_le_bytes());
    out.extend_from_slice(bitcode);
    while out.len() % 4 != 0 {
        out.push(0);
    }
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
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0u8; 16]);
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

/// Shared preamble for synthetic SM 6.0 compute shaders with `dx.op.threadId.i32`
/// and constants `0, 1, 2, 3, 4, 8, 93`.
struct SynthCs {
    bw: BitWriter,
    ty_i32: u64,
    ty_i1: u64,
    fn_tid: u64,
    c0: u64,
    c1: u64,
    c2: u64,
    c3: u64,
    c4: u64,
    c8: u64,
    c93: u64,
    nv: u64,
}

impl SynthCs {
    fn new(num_blocks: u64) -> Self {
        let mut bw = BitWriter::new();
        bw.enter_subblock(8, 4); // MODULE_BLOCK_ID
        bw.enter_subblock(17, 4); // TYPE_BLOCK_ID_NEW
        bw.unabbrev(2, &[]); // 0: void
        bw.unabbrev(7, &[32]); // 1: i32
        bw.unabbrev(7, &[1]); // 2: i1
        bw.unabbrev(21, &[0, 0]); // 3: void()
        bw.unabbrev(21, &[0, 1, 1, 1]); // 4: i32(i32, i32)
        bw.end_block();

        bw.unabbrev(8, &[3, 0, 0, 0]); // 0: main
        bw.unabbrev(8, &[4, 0, 1, 0]); // 1: dx.op.threadId.i32

        bw.enter_subblock(11, 4); // CONSTANTS_BLOCK_ID
        bw.unabbrev(1, &[1]); // i32
        bw.unabbrev(4, &[encode_sign_rotated(0)]); // 2: 0
        bw.unabbrev(4, &[encode_sign_rotated(1)]); // 3: 1
        bw.unabbrev(4, &[encode_sign_rotated(2)]); // 4: 2
        bw.unabbrev(4, &[encode_sign_rotated(3)]); // 5: 3
        bw.unabbrev(4, &[encode_sign_rotated(4)]); // 6: 4
        bw.unabbrev(4, &[encode_sign_rotated(8)]); // 7: 8
        bw.unabbrev(4, &[encode_sign_rotated(93)]); // 8: 93 (THREAD_ID)
        bw.end_block();

        bw.enter_subblock(14, 4); // VALUE_SYMTAB_BLOCK_ID
        bw.unabbrev_str(1, &[0], "main");
        bw.unabbrev_str(1, &[1], "dx.op.threadId.i32");
        bw.end_block();

        bw.enter_subblock(12, 4); // FUNCTION_BLOCK_ID
        bw.unabbrev(1, &[num_blocks]);

        Self {
            bw,
            ty_i32: 1,
            ty_i1: 2,
            fn_tid: 1,
            c0: 2,
            c1: 3,
            c2: 4,
            c3: 5,
            c4: 6,
            c8: 7,
            c93: 8,
            nv: 9,
        }
    }

    fn thread_id(&mut self) -> u64 {
        let id = self.nv;
        self.bw
            .unabbrev(34, &[0, 0, id - self.fn_tid, id - self.c93, id - self.c0]);
        self.nv += 1;
        id
    }

    fn binop(&mut self, lhs: u64, rhs: u64, op: u64) -> u64 {
        let id = self.nv;
        self.bw.unabbrev(2, &[id - lhs, id - rhs, op]);
        self.nv += 1;
        id
    }

    fn cmp(&mut self, lhs: u64, rhs: u64, pred: u64) -> u64 {
        let id = self.nv;
        self.bw.unabbrev(28, &[id - lhs, id - rhs, pred]);
        self.nv += 1;
        id
    }

    fn trunc_i1(&mut self, val: u64) -> u64 {
        let id = self.nv;
        self.bw.unabbrev(3, &[id - val, self.ty_i1, 0]);
        self.nv += 1;
        id
    }

    fn phi_i32(&mut self, incoming: &[(u64, u64)]) -> u64 {
        let id = self.nv;
        self.bw.phi(self.ty_i32, id, incoming);
        self.nv += 1;
        id
    }

    fn br(&mut self, dest: u64) {
        self.bw.unabbrev(11, &[dest]);
    }

    fn br_cond(&mut self, cond: u64, true_bb: u64, false_bb: u64) {
        self.bw.unabbrev(11, &[true_bb, false_bb, self.nv - cond]);
    }

    fn ret_void(&mut self) {
        self.bw.unabbrev(10, &[]);
    }

    fn finish_dxbc(mut self) -> Vec<u8> {
        self.bw.end_block(); // FUNCTION_BLOCK_ID
        self.bw.end_block(); // MODULE_BLOCK_ID
        let dxil = build_dxil_chunk(5, 6, 0, &self.bw.finish());
        build_dxbc_container(&[(b"DXIL", &dxil)])
    }
}

struct SpvInst<'a> {
    op: u16,
    ops: &'a [u32],
}

fn parse_spv(spv: &[u32]) -> Vec<SpvInst<'_>> {
    assert!(spv.len() >= 5, "SPIR-V too short");
    assert_eq!(spv[0], SPIRV_MAGIC, "bad SPIR-V magic");
    let mut out = Vec::new();
    let mut i = 5usize;
    while i < spv.len() {
        let wc = (spv[i] >> 16) as usize;
        let op = (spv[i] & 0xFFFF) as u16;
        assert!(
            wc >= 1 && i + wc <= spv.len(),
            "malformed SPIR-V word count"
        );
        out.push(SpvInst {
            op,
            ops: &spv[i + 1..i + wc],
        });
        i += wc;
    }
    out
}

struct BlockSummary {
    label: u32,
    loop_merges: Vec<(u32, u32)>,
    sel_merges: Vec<u32>,
    phis: Vec<(u32, Vec<(u32, u32)>)>,
    terminator: u16,
    term_ops: Vec<u32>,
}

fn parse_blocks(spv: &[u32]) -> Vec<BlockSummary> {
    let mut blocks = Vec::new();
    let mut cur: Option<BlockSummary> = None;
    for inst in parse_spv(spv) {
        match inst.op {
            OP_LABEL => {
                if let Some(prev) = cur.take() {
                    blocks.push(prev);
                }
                cur = Some(BlockSummary {
                    label: inst.ops[0],
                    loop_merges: Vec::new(),
                    sel_merges: Vec::new(),
                    phis: Vec::new(),
                    terminator: 0,
                    term_ops: Vec::new(),
                });
            }
            OP_LOOP_MERGE => {
                if let Some(b) = cur.as_mut() {
                    b.loop_merges.push((inst.ops[0], inst.ops[1]));
                }
            }
            OP_SELECTION_MERGE => {
                if let Some(b) = cur.as_mut() {
                    b.sel_merges.push(inst.ops[0]);
                }
            }
            OP_PHI => {
                if let Some(b) = cur.as_mut() {
                    let mut pairs = Vec::new();
                    for ch in inst.ops[2..].chunks_exact(2) {
                        pairs.push((ch[0], ch[1]));
                    }
                    b.phis.push((inst.ops[1], pairs));
                }
            }
            OP_BRANCH | OP_BRANCH_CONDITIONAL | OP_RETURN | OP_UNREACHABLE => {
                if let Some(mut b) = cur.take() {
                    b.terminator = inst.op;
                    b.term_ops = inst.ops.to_vec();
                    blocks.push(b);
                }
            }
            _ => {}
        }
    }
    if let Some(last) = cur {
        blocks.push(last);
    }
    blocks
}

fn assert_structured_spirv_invariants(name: &str, spv: &[u32]) -> Vec<BlockSummary> {
    // Reject Int64 capability.
    for inst in parse_spv(spv) {
        if inst.op == OP_CAPABILITY {
            assert_ne!(
                inst.ops.first().copied(),
                Some(CAP_INT64),
                "{name}: unexpected OpCapability Int64"
            );
        }
    }

    let blocks = parse_blocks(spv);
    let mut merges = HashSet::new();
    let mut conts = HashSet::new();
    for b in &blocks {
        assert!(
            !(b.loop_merges.len() > 0 && b.sel_merges.len() > 0),
            "{name}: block {} contains both OpLoopMerge and OpSelectionMerge",
            b.label
        );
        assert!(b.loop_merges.len() <= 1, "{name}: multiple OpLoopMerge");
        assert!(b.sel_merges.len() <= 1, "{name}: multiple OpSelectionMerge");
        for &(m, c) in &b.loop_merges {
            assert!(merges.insert(m), "{name}: duplicate merge block {m}");
            assert_ne!(m, c, "{name}: loop merge {m} equals continue {c}");
            conts.insert(c);
        }
        for &m in &b.sel_merges {
            assert!(merges.insert(m), "{name}: duplicate merge block {m}");
        }
        if b.terminator == OP_BRANCH_CONDITIONAL && b.term_ops[1] != b.term_ops[2] {
            assert!(
                !b.loop_merges.is_empty() || !b.sel_merges.is_empty(),
                "{name}: OpBranchConditional in {} missing merge instruction",
                b.label
            );
        }
    }
    for &c in &conts {
        assert!(
            !merges.contains(&c),
            "{name}: continue block {c} is also a merge block"
        );
    }

    // Run Khronos spirv-val --target-env vulkan1.3 if available.
    if let Ok(status) = std::process::Command::new("spirv-val")
        .arg("--version")
        .status()
    {
        if status.success() {
            let path = std::env::temp_dir().join(format!("nyxia_cfg_{name}.spv"));
            let bytes: Vec<u8> = spv.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(&path, bytes).expect("write spv");
            let out = std::process::Command::new("spirv-val")
                .arg("--target-env")
                .arg("vulkan1.3")
                .arg(&path)
                .output()
                .expect("run spirv-val");
            assert!(
                out.status.success(),
                "spirv-val failed for {name}:\n{}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    blocks
}

#[test]
fn cfg_shape_a1_do_while_direct_latch() {
    // 0 -> 1 (H) -> 2 (L) -> {3 (exit), 1 (H)}; 3: ret
    let mut cs = SynthCs::new(4);
    let tid = cs.thread_id();
    cs.br(1);

    // BB 1 (header): i = phi [0, 0], [next_i(12), 2]
    let i_phi = cs.phi_i32(&[(cs.c0, 0), (12, 2)]);
    cs.br(2);

    // BB 2 (latch): next_i = add i, 1; done = ult next_i, tid; br done, 3, 1
    let sum = cs.binop(i_phi, tid, 0);
    let _ = sum;
    let next_i = cs.binop(i_phi, cs.c1, 0);
    assert_eq!(next_i, 12);
    let done = cs.cmp(next_i, tid, 36);
    cs.br_cond(done, 3, 1);

    // BB 3 (exit): final_v = phi [next_i, 2]; ret
    let _final_v = cs.phi_i32(&[(next_i, 2)]);
    cs.ret_void();

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("compile Shape A1");
    let blocks = assert_structured_spirv_invariants("shape_a1", &spv);

    // Header OpPhi must reference synthetic continue block C_synth (not raw latch).
    let hdr = blocks
        .iter()
        .find(|b| !b.loop_merges.is_empty())
        .expect("loop header");
    let (merge_lbl, cont_lbl) = hdr.loop_merges[0];
    let hdr_preds: Vec<u32> = hdr.phis[0].1.iter().map(|p| p.1).collect();
    assert!(
        hdr_preds.contains(&cont_lbl),
        "header OpPhi must use C_synth {cont_lbl}, got {hdr_preds:?}"
    );
    let exit_blk = blocks.iter().find(|b| b.label == merge_lbl).expect("exit");
    let latch_blk = blocks
        .iter()
        .find(|b| !b.sel_merges.is_empty())
        .expect("latch");
    assert_eq!(exit_blk.phis[0].1[0].1, latch_blk.label);
}

#[test]
fn cfg_shape_a2_do_while_separate_continue() {
    // 0 -> 1 (H) -> 2 (L) -> {4 (exit), 3 (C)}; 3 -> 1; 4: ret
    // Includes an OpPhi in C fed by L (remapped to M_L) and another staying path P -> C.
    let mut cs = SynthCs::new(6);
    let tid = cs.thread_id();
    cs.br(1);

    // BB 1 (header): i = phi [0, 0], [next_i(15), 3]
    let i_phi = cs.phi_i32(&[(cs.c0, 0), (15, 3)]);
    let tmp_skip = cs.binop(i_phi, cs.c1, 10);
    let c_skip = cs.trunc_i1(tmp_skip);
    cs.br_cond(c_skip, 5, 2);

    // BB 2 (latch): cond = ult i, tid; br cond, 4, 3
    let cond = cs.cmp(i_phi, tid, 36);
    cs.br_cond(cond, 4, 3);

    // BB 3 (continue): step = phi [1, 2], [2, 5]; next_i = add i, step; br 1
    let step = cs.phi_i32(&[(cs.c1, 2), (cs.c2, 5)]);
    let next_i = cs.binop(i_phi, step, 0);
    assert_eq!(next_i, 15);
    cs.br(1);

    // BB 4 (exit): ret
    cs.ret_void();

    // BB 5 (alt continue edge P -> C): br 3
    let _ = step;
    cs.br(3);

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("compile Shape A2");
    assert_structured_spirv_invariants("shape_a2", &spv);
}

#[test]
fn cfg_shape_a3_early_break_single_and_multiblock() {
    // Single-block break: 0 -> 1 -> 2 (br c, 5, 3) -> 3 -> 4 (br 1); 5: ret
    {
        let mut cs = SynthCs::new(6);
        let tid = cs.thread_id();
        cs.br(1);
        let i_phi = cs.phi_i32(&[(cs.c0, 0), (13, 4)]);
        cs.br(2);
        let c = cs.cmp(i_phi, tid, 36);
        cs.br_cond(c, 5, 3);
        let tmp = cs.binop(i_phi, cs.c2, 0);
        cs.br(4);
        let next_i = cs.binop(tmp, cs.c1, 0);
        assert_eq!(next_i, 13);
        cs.br(1);
        cs.ret_void();
        let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
            .expect("compile Shape A3 single");
        assert_structured_spirv_invariants("shape_a3_single", &spv);
    }

    // Multi-block break: 0 -> 1 -> 2 (br c, 3, 5); 3 -> 4 -> 7; 5 -> 6 -> 1; 7: ret
    {
        let mut cs = SynthCs::new(8);
        let tid = cs.thread_id();
        cs.br(1);
        let i_phi = cs.phi_i32(&[(cs.c0, 0), (14, 6)]);
        cs.br(2);
        let c = cs.cmp(i_phi, tid, 36);
        cs.br_cond(c, 3, 5);
        let _w1 = cs.binop(i_phi, cs.c3, 0);
        cs.br(4);
        let _w2 = cs.binop(i_phi, cs.c4, 0);
        cs.br(7);
        cs.br(6);
        let next_i = cs.binop(i_phi, cs.c1, 0);
        assert_eq!(next_i, 14);
        cs.br(1);
        cs.ret_void();
        let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
            .expect("compile Shape A3 multi");
        assert_structured_spirv_invariants("shape_a3_multi", &spv);
    }
}

#[test]
fn cfg_shape_a_multi_latch_conditional() {
    // 0 -> 1 (H) -> {2 (L1), 3 (L2)}; L1 -> {4, 1}; L2 -> {4, 1}; 4: ret
    let mut cs = SynthCs::new(5);
    let tid = cs.thread_id();
    cs.br(1);

    let i_phi = cs.phi_i32(&[(cs.c0, 0), (13, 2), (15, 3)]);
    let tmp_p = cs.binop(i_phi, cs.c1, 10);
    let p = cs.trunc_i1(tmp_p);
    cs.br_cond(p, 2, 3);

    // BB 2 (L1)
    let n1 = cs.binop(i_phi, cs.c1, 0);
    assert_eq!(n1, 13);
    let c1 = cs.cmp(n1, tid, 36);
    cs.br_cond(c1, 4, 1);

    // BB 3 (L2)
    let n2 = cs.binop(i_phi, cs.c2, 0);
    assert_eq!(n2, 15);
    let c2 = cs.cmp(n2, tid, 36);
    cs.br_cond(c2, 4, 1);

    // BB 4 (exit)
    let _out = cs.phi_i32(&[(n1, 2), (n2, 3)]);
    cs.ret_void();

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("compile multi-latch conditional");
    assert_structured_spirv_invariants("shape_a_multi_latch", &spv);
}

#[test]
fn cfg_shape_b_loop_header_interior_selection() {
    // 0 -> 1 (H, split) -> {2 (A), 3 (J)}; 2 -> 3; 3 -> 4 (L) -> {5 (exit), 1}; 5: ret
    let mut cs = SynthCs::new(6);
    let tid = cs.thread_id();
    cs.br(1);

    let i_phi = cs.phi_i32(&[(cs.c0, 0), (15, 4)]);
    let tmp_hdr = cs.binop(i_phi, cs.c1, 10);
    let c_hdr = cs.trunc_i1(tmp_hdr);
    cs.br_cond(c_hdr, 2, 3);

    // BB 2 (A)
    let y = cs.binop(i_phi, cs.c2, 0);
    cs.br(3);

    // BB 3 (J): z = phi [i_phi, 1], [y, 2]
    let z = cs.phi_i32(&[(i_phi, 1), (y, 2)]);
    cs.br(4);

    // BB 4 (L)
    let next_i = cs.binop(z, cs.c1, 0);
    assert_eq!(next_i, 15);
    let done = cs.cmp(next_i, tid, 36);
    cs.br_cond(done, 5, 1);

    // BB 5 (exit)
    cs.ret_void();

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("compile Shape B");
    let blocks = assert_structured_spirv_invariants("shape_b", &spv);

    // Locate split header: H_hdr ends with OpBranch to H_body, H_body has OpSelectionMerge.
    let h_hdr = blocks
        .iter()
        .find(|b| !b.loop_merges.is_empty())
        .expect("H_hdr");
    assert_eq!(h_hdr.terminator, OP_BRANCH);
    let h_body_lbl = h_hdr.term_ops[0];
    let h_body = blocks
        .iter()
        .find(|b| b.label == h_body_lbl)
        .expect("H_body");
    assert_eq!(h_body.sel_merges.len(), 1);
    let join_lbl = h_body.sel_merges[0];
    let join = blocks.iter().find(|b| b.label == join_lbl).expect("join J");
    let j_preds: Vec<u32> = join.phis[0].1.iter().map(|p| p.1).collect();
    assert!(
        j_preds.contains(&h_body_lbl),
        "join OpPhi must reference H_body {h_body_lbl}, got {j_preds:?}"
    );
}

#[test]
fn cfg_shape_b_header_if_with_self_loop() {
    // 0 -> 1 (H, split) -> {1 (self-loop), 2}; 2 -> {3 (exit), 1}; 3: ret
    let mut cs = SynthCs::new(4);
    let tid = cs.thread_id();
    cs.br(1);

    let i_phi = cs.phi_i32(&[(cs.c0, 0), (11, 1), (14, 2)]);
    let inc = cs.binop(i_phi, cs.c1, 0);
    assert_eq!(inc, 11);
    let tmp_self = cs.binop(inc, cs.c1, 10);
    let c_self = cs.trunc_i1(tmp_self);
    cs.br_cond(c_self, 1, 2);

    let next_i = cs.binop(inc, cs.c2, 0);
    assert_eq!(next_i, 14);
    let done = cs.cmp(next_i, tid, 36);
    cs.br_cond(done, 3, 1);

    cs.ret_void();

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("compile Shape B self-loop");
    let blocks = assert_structured_spirv_invariants("shape_b_self_loop", &spv);

    let h_hdr = blocks
        .iter()
        .find(|b| !b.loop_merges.is_empty())
        .expect("H_hdr");
    let h_body_lbl = h_hdr.term_ops[0];
    let cont_lbl = h_hdr.loop_merges[0].1;
    let cont = blocks
        .iter()
        .find(|b| b.label == cont_lbl)
        .expect("C_synth");
    assert!(
        !cont.phis.is_empty(),
        "C_synth must merge self-loop & latch"
    );
    let pred_lbls: Vec<u32> = cont.phis[0].1.iter().map(|p| p.1).collect();
    let label_to_blk: HashMap<u32, &BlockSummary> = blocks.iter().map(|b| (b.label, b)).collect();
    let sources_match_h_body = pred_lbls.iter().any(|&pl| {
        pl == h_body_lbl || {
            label_to_blk
                .get(&pl)
                .is_some_and(|pb| pb.terminator == OP_BRANCH)
        }
    });
    assert!(sources_match_h_body, "C_synth must trace back to H_body");
}

#[test]
fn cfg_shape_c_nested_loops_shared_join_and_latches() {
    // 0 -> 1 (H_out, split) -> {2, 4 (J)}
    // 2 -> 3 (H_in1, bottom-tested) -> {4 (J), 3}
    // 4 (J) -> 5 (H_in2, bottom-tested) -> {6 (L_out), 5}
    // 6 (L_out) -> {7 (exit), 1}
    // 7: ret
    let mut cs = SynthCs::new(8);
    let tid = cs.thread_id();
    cs.br(1);

    // BB 1 (H_out)
    let outer_i = cs.phi_i32(&[(cs.c0, 0), (21, 6)]);
    let tmp_hdr = cs.binop(outer_i, cs.c1, 10);
    let c_hdr = cs.trunc_i1(tmp_hdr);
    cs.br_cond(c_hdr, 2, 4);

    // BB 2
    let start1 = cs.binop(outer_i, cs.c1, 0);
    cs.br(3);

    // BB 3 (H_in1)
    let in1_i = cs.phi_i32(&[(start1, 2), (15, 3)]);
    let in1_n = cs.binop(in1_i, cs.c1, 0);
    assert_eq!(in1_n, 15);
    let c1 = cs.cmp(in1_n, tid, 36);
    cs.br_cond(c1, 4, 3);

    // BB 4 (J): shared join of H_out_body and H_in1 exit!
    let j_val = cs.phi_i32(&[(outer_i, 1), (in1_n, 3)]);
    cs.br(5);

    // BB 5 (H_in2)
    let in2_i = cs.phi_i32(&[(j_val, 4), (19, 5)]);
    let in2_n = cs.binop(in2_i, cs.c2, 0);
    assert_eq!(in2_n, 19);
    let c2 = cs.cmp(in2_n, tid, 36);
    cs.br_cond(c2, 6, 5);

    // BB 6 (L_out)
    let outer_n = cs.binop(in2_n, cs.c1, 0);
    assert_eq!(outer_n, 21);
    let c_out = cs.cmp(outer_n, cs.c8, 36);
    cs.br_cond(c_out, 7, 1);

    // BB 7 (exit)
    let _final_v = cs.phi_i32(&[(outer_n, 6)]);
    cs.ret_void();

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("compile Shape C");
    assert_structured_spirv_invariants("shape_c", &spv);
}

#[test]
fn cfg_shape_d_chained_early_exits_with_phis() {
    // 0 -> {1, 4}, 1 -> {2, 4}, 2 -> {3, 4}, 3 -> 4, 4: phi + ret
    let mut cs = SynthCs::new(5);
    let tid = cs.thread_id();
    let c0 = cs.cmp(tid, cs.c0, 32);
    cs.br_cond(c0, 1, 4);

    let v1 = cs.binop(tid, cs.c1, 0);
    let c1 = cs.cmp(tid, cs.c1, 32);
    cs.br_cond(c1, 2, 4);

    let v2 = cs.binop(tid, cs.c2, 0);
    let c2 = cs.cmp(tid, tid, 36);
    let _ = c2;
    let c2b = cs.cmp(tid, cs.c2, 32);
    cs.br_cond(c2b, 3, 4);

    let v3 = cs.binop(tid, cs.c3, 0);
    cs.br(4);

    let _phi = cs.phi_i32(&[(cs.c0, 0), (v1, 1), (v2, 2), (v3, 3)]);
    cs.ret_void();

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("compile Shape D");
    let blocks = assert_structured_spirv_invariants("shape_d", &spv);

    // Three selection headers must have three pairwise-distinct merge blocks.
    let sel_merges: Vec<u32> = blocks
        .iter()
        .flat_map(|b| b.sel_merges.iter().copied())
        .collect();
    assert_eq!(
        sel_merges.len(),
        3,
        "expected 3 selection headers in Shape D"
    );
    let unique: HashSet<u32> = sel_merges.iter().copied().collect();
    assert_eq!(unique.len(), 3, "Shape D merges must be pairwise distinct");
}

#[test]
fn cfg_multiple_sel_merge_synth_same_loop() {
    // 0 -> 1 (H, split) -> {2, 3}
    // 2 -> {4, 5}; 3 -> {6, 7}
    // 4, 5, 6 -> 1; 7 -> {8, 1}; 8: ret
    let mut cs = SynthCs::new(9);
    let tid = cs.thread_id();
    cs.br(1);

    let i_phi = cs.phi_i32(&[(cs.c0, 0), (17, 4), (18, 5), (19, 6), (20, 7)]);
    let t0 = cs.binop(i_phi, cs.c1, 10);
    let p0 = cs.trunc_i1(t0);
    cs.br_cond(p0, 2, 3);

    let t1 = cs.binop(i_phi, cs.c2, 10);
    let p1 = cs.trunc_i1(t1);
    cs.br_cond(p1, 4, 5);

    let t2 = cs.binop(i_phi, cs.c3, 10);
    let p2 = cs.trunc_i1(t2);
    cs.br_cond(p2, 6, 7);

    let n4 = cs.binop(i_phi, cs.c1, 0);
    assert_eq!(n4, 17);
    cs.br(1);
    let n5 = cs.binop(i_phi, cs.c2, 0);
    assert_eq!(n5, 18);
    cs.br(1);
    let n6 = cs.binop(i_phi, cs.c3, 0);
    assert_eq!(n6, 19);
    cs.br(1);
    let n7 = cs.binop(i_phi, cs.c4, 0);
    assert_eq!(n7, 20);
    let done = cs.cmp(n7, tid, 36);
    cs.br_cond(done, 8, 1);

    cs.ret_void();

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("compile multiple sel_merge_synth");
    assert_structured_spirv_invariants("multi_sel_merge_synth", &spv);
}

#[test]
fn cfg_dual_return_branch_unreachable_merge() {
    let mut cs = SynthCs::new(3);
    let tid = cs.thread_id();
    let c = cs.cmp(tid, cs.c0, 32);
    cs.br_cond(c, 1, 2);
    cs.ret_void();
    cs.ret_void();

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("compile dual return");
    let blocks = assert_structured_spirv_invariants("dual_return", &spv);
    assert!(
        blocks.iter().any(|b| b.terminator == OP_UNREACHABLE),
        "dual return must emit an OpUnreachable merge block"
    );
}

#[test]
fn cfg_rejects_irreducible_cfg() {
    let mut cs = SynthCs::new(4);
    let tid = cs.thread_id();
    let c = cs.cmp(tid, cs.c0, 32);
    cs.br_cond(c, 1, 2);
    cs.br_cond(c, 2, 3);
    cs.br_cond(c, 1, 3);
    cs.ret_void();

    let err = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect_err("irreducible CFG must fail");
    assert!(matches!(
        err,
        ShaderBridgeError::UnsupportedDxil("irreducible control flow in DXIL")
    ));
}

#[test]
fn cfg_rejects_multi_exit_and_multilevel_break() {
    // Multi-exit loop: 0 -> 1; 1 -> {2, 3}; 2 -> {1, 4}; 3: ret; 4: ret
    {
        let mut cs = SynthCs::new(5);
        let tid = cs.thread_id();
        let c = cs.cmp(tid, cs.c0, 32);
        cs.br(1);
        cs.br_cond(c, 2, 3);
        cs.br_cond(c, 1, 4);
        cs.ret_void();
        cs.ret_void();

        let err = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
            .expect_err("multi-exit loop must fail");
        assert!(matches!(
            err,
            ShaderBridgeError::UnsupportedDxil("loop without structured exit in DXIL")
        ));
    }

    // Multi-level break: outer 1 exits to 4; inner 2 exits straight to 4.
    {
        let mut cs = SynthCs::new(5);
        let tid = cs.thread_id();
        let c = cs.cmp(tid, cs.c0, 32);
        cs.br(1);
        cs.br(2);
        cs.br_cond(c, 3, 4);
        cs.br_cond(c, 2, 1);
        cs.ret_void();

        let err = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
            .expect_err("multi-level break must fail");
        assert!(matches!(
            err,
            ShaderBridgeError::UnsupportedDxil("loop without structured exit in DXIL")
        ));
    }
}

#[test]
fn cfg_rejects_shared_join_diamond_without_dominated_merge() {
    // 0 -> {1, 4}, 1 -> {2, 3}, 2 -> 5, 3 -> 6, 4 -> {5, 6}, 5 -> 7, 6 -> 7, 7: ret
    // Block 1 has ipdom 7 but dominates no predecessor of 7, so it must fail closed
    // rather than synthesizing an unreachable orphan SelMerge trampoline.
    let mut cs = SynthCs::new(8);
    let tid = cs.thread_id();
    let c0 = cs.cmp(tid, cs.c0, 32);
    let c1 = cs.cmp(tid, cs.c1, 32);
    let c2 = cs.cmp(tid, cs.c2, 32);
    cs.br_cond(c0, 1, 4); // BB 0
    cs.br_cond(c1, 2, 3); // BB 1
    cs.br(5); // BB 2
    cs.br(6); // BB 3
    cs.br_cond(c2, 5, 6); // BB 4
    cs.br(7); // BB 5
    cs.br(7); // BB 6
    cs.ret_void(); // BB 7

    let err = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect_err("shared-join diamond without dominated merge must fail");
    assert!(matches!(
        err,
        ShaderBridgeError::UnsupportedDxil("branch without structured merge block in DXIL")
    ));
}

#[test]
fn cfg_outer_if_loop_with_dedicated_continue() {
    // 0 -> {1, 4}, 1 -> 2, 2 -> {4, 3}, 3 -> 1, 4: ret
    // Global backedge contraction turns 3 -> 1 into 3 -> 4 so ipdom[0] == 4 (not vexit).
    let mut cs = SynthCs::new(5);
    let tid = cs.thread_id();
    let enter = cs.cmp(tid, cs.c0, 32); // tid == 0
    cs.br_cond(enter, 1, 4);

    // BB 1 (loop header): i = phi [0, 0], [next_i(13), 3]
    let i_phi = cs.phi_i32(&[(cs.c0, 0), (13, 3)]);
    cs.br(2);

    // BB 2 (conditional latch): done = uge i, tid; br done, 4, 3
    let done = cs.cmp(i_phi, tid, 35);
    cs.br_cond(done, 4, 3);

    // BB 3 (dedicated continue block): next_i = i + 1; br 1
    let next_i = cs.binop(i_phi, cs.c1, 0);
    assert_eq!(next_i, 13);
    cs.br(1);

    // BB 4 (real exit): res = phi [0, 0], [i_phi, 2]; ret
    let _res = cs.phi_i32(&[(cs.c0, 0), (i_phi, 2)]);
    cs.ret_void();

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("compile outer if around loop with dedicated continue");
    let blocks = assert_structured_spirv_invariants("outer_if_ded_continue", &spv);

    assert!(
        blocks.iter().all(|b| b.terminator != OP_UNREACHABLE),
        "must not emit OpUnreachable trampoline"
    );
    let entry_merge = blocks[0]
        .sel_merges
        .first()
        .copied()
        .expect("entry OpSelectionMerge");
    let exit_blk = blocks
        .iter()
        .find(|b| b.label == entry_merge)
        .expect("real exit merge target");
    assert_eq!(
        exit_blk.terminator, OP_RETURN,
        "entry OpSelectionMerge must target the real exit block"
    );
    let loop_hdr = blocks
        .iter()
        .find(|b| !b.loop_merges.is_empty())
        .expect("loop header");
    let loop_merge_lbl = loop_hdr.loop_merges[0].0;
    assert_ne!(
        loop_merge_lbl, entry_merge,
        "loop merge trampoline must be distinct from entry selection merge"
    );
    let loop_merge_blk = blocks
        .iter()
        .find(|b| b.label == loop_merge_lbl)
        .expect("loop merge trampoline");
    assert_eq!(loop_merge_blk.terminator, OP_BRANCH);
    assert_eq!(
        loop_merge_blk.term_ops[0], entry_merge,
        "loop merge trampoline must branch to real exit block"
    );
}

#[test]
fn cfg_chained_early_exits_nested_bottom_tested_loops() {
    // 11-block topology:
    // 0 (B0) -> {1, 10}
    // 1 (B1) -> {10, 2}
    // 2 (H_out, split) -> {3, 6}
    // 3 (B_pre1) -> 4
    // 4 (H_in1) -> {6, 5}, 5 -> 4
    // 6 (J) -> 7
    // 7 (H_in2) -> {9, 8}, 8 -> 7
    // 9 (L_out) -> {10, 2}
    // 10 (Exit): ret
    let mut cs = SynthCs::new(11);
    let tid = cs.thread_id();

    // BB 0 (B0)
    let c_b0 = cs.cmp(tid, cs.c0, 32);
    cs.br_cond(c_b0, 10, 1);

    // BB 1 (B1)
    let c_b1 = cs.cmp(tid, cs.c1, 32);
    cs.br_cond(c_b1, 10, 2);

    // BB 2 (H_out, split): outer_i = phi [0, 1], [outer_n(26), 9]
    let outer_i = cs.phi_i32(&[(cs.c0, 1), (26, 9)]);
    let parity = cs.binop(outer_i, cs.c1, 10);
    let c_even = cs.cmp(parity, cs.c0, 32);
    cs.br_cond(c_even, 3, 6);

    // BB 3 (B_pre1)
    let start1 = cs.binop(outer_i, cs.c0, 0);
    cs.br(4);

    // BB 4 (H_in1): in1_i = phi [start1, 3], [in1_n(19), 5]
    let in1_i = cs.phi_i32(&[(start1, 3), (19, 5)]);
    let in1_sum = cs.binop(in1_i, cs.c1, 0);
    let c_in1 = cs.cmp(in1_sum, tid, 35);
    cs.br_cond(c_in1, 6, 5);

    // BB 5 (C_in1)
    let in1_n = cs.binop(in1_i, cs.c1, 0);
    assert_eq!(in1_n, 19);
    cs.br(4);

    // BB 6 (J)
    let j_val = cs.phi_i32(&[(outer_i, 2), (in1_sum, 4)]);
    cs.br(7);

    // BB 7 (H_in2): in2_i = phi [j_val, 6], [in2_n(25), 8]
    let in2_i = cs.phi_i32(&[(j_val, 6), (25, 8)]);
    let in2_sum = cs.binop(in2_i, cs.c2, 0);
    let lim2 = cs.binop(tid, cs.c4, 0);
    let c_in2 = cs.cmp(in2_sum, lim2, 35);
    cs.br_cond(c_in2, 9, 8);

    // BB 8 (C_in2)
    let in2_n = cs.binop(in2_i, cs.c2, 0);
    assert_eq!(in2_n, 25);
    cs.br(7);

    // BB 9 (L_out)
    let outer_n = cs.binop(in2_sum, cs.c1, 0);
    assert_eq!(outer_n, 26);
    let c_out = cs.cmp(outer_n, cs.c8, 35);
    cs.br_cond(c_out, 10, 2);

    // BB 10 (Exit)
    let _res = cs.phi_i32(&[(cs.c1, 0), (cs.c2, 1), (outer_n, 9)]);
    cs.ret_void();

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("compile chained early exits + nested bottom-tested loops");
    let blocks = assert_structured_spirv_invariants("chained_exits_nested_loops", &spv);

    assert!(
        blocks.iter().all(|b| b.terminator != OP_UNREACHABLE),
        "must not emit OpUnreachable blocks"
    );

    // B1's OpSelectionMerge targets the synthetic trampoline S_b1.
    let b0_lbl = blocks[0].label;
    let b1_lbl = blocks[0].term_ops[2];
    let b1_blk = blocks.iter().find(|b| b.label == b1_lbl).expect("B1 block");
    let s_b1_lbl = b1_blk.sel_merges[0];
    let exit_blk = blocks
        .iter()
        .find(|b| b.terminator == OP_RETURN)
        .expect("Exit block");
    assert_ne!(
        s_b1_lbl, exit_blk.label,
        "B1 must use synthetic SelMerge trampoline distinct from Exit"
    );
    let exit_phi_preds: Vec<u32> = exit_blk.phis[0].1.iter().map(|p| p.1).collect();
    assert_eq!(
        exit_phi_preds.len(),
        2,
        "Exit OpPhi must merge B0 and S_b1, got {exit_phi_preds:?}"
    );
    assert!(exit_phi_preds.contains(&b0_lbl));
    assert!(exit_phi_preds.contains(&s_b1_lbl));
}

#[test]
fn cfg_outer_loop_if_inner_loop_dedicated_continue_fwd_leaves() {
    // 0 -> 1, 1 (H_out, split) -> {2, 5}, 2 (H_in) -> {4, 3}, 3 -> 2, 4 -> 1, 5 -> {6, 1}, 6: ret
    let mut cs = SynthCs::new(7);
    let tid = cs.thread_id();
    cs.br(1);

    // BB 1 (H_out, split): outer_i = phi [0, 0], [l1_n(16), 4], [l2_n(17), 5]
    let outer_i = cs.phi_i32(&[(cs.c0, 0), (16, 4), (17, 5)]);
    let parity = cs.binop(outer_i, cs.c1, 10);
    let c_hdr = cs.cmp(parity, cs.c0, 32);
    cs.br_cond(c_hdr, 2, 5);

    // BB 2 (H_in): in_i = phi [outer_i, 1], [in_n(15), 3]
    let in_i = cs.phi_i32(&[(outer_i, 1), (15, 3)]);
    let c_in = cs.cmp(in_i, tid, 35);
    cs.br_cond(c_in, 4, 3);

    // BB 3 (C_in dedicated continue)
    let in_n = cs.binop(in_i, cs.c1, 0);
    assert_eq!(in_n, 15);
    cs.br(2);

    // BB 4 (L1)
    let l1_n = cs.binop(in_i, cs.c2, 0);
    assert_eq!(l1_n, 16);
    cs.br(1);

    // BB 5 (L2)
    let l2_n = cs.binop(outer_i, cs.c3, 0);
    assert_eq!(l2_n, 17);
    let c_out = cs.cmp(l2_n, cs.c8, 35);
    cs.br_cond(c_out, 6, 1);

    // BB 6 (Exit)
    cs.ret_void();

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("compile outer loop if + inner loop dedicated continue");
    let blocks = assert_structured_spirv_invariants("outer_loop_if_fwd_leaves", &spv);

    // Identify outer loop header: its continue block is synthetic and referenced by H_out's OpPhi.
    let outer_hdr = blocks
        .iter()
        .find(|b| !b.loop_merges.is_empty() && b.phis.iter().any(|p| p.1.len() == 2))
        .expect("outer loop header");
    let outer_cont = outer_hdr.loop_merges[0].1;
    let hdr_phi_preds: Vec<u32> = outer_hdr.phis[0].1.iter().map(|p| p.1).collect();
    assert!(
        hdr_phi_preds.contains(&outer_cont),
        "H_out OpPhi must reference synthetic continue block {outer_cont}, got {hdr_phi_preds:?}"
    );
}

fn build_chained_early_exits_nested_loops_vk_dxbc() -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.enter_subblock(8, 4); // MODULE_BLOCK_ID

    // TYPE_BLOCK_ID_NEW
    bw.enter_subblock(17, 4);
    let ty_void = 0u64;
    let ty_i32 = 1u64;
    let ty_i8 = 2u64;
    let ty_i1 = 3u64;
    let ty_handle = 4u64;
    let ty_main = 5u64;
    let ty_tid = 6u64;
    let ty_ch = 7u64;
    let ty_raw_st = 8u64;

    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(7, &[8]); // 2: i8
    bw.unabbrev(7, &[1]); // 3: i1
    bw.unabbrev(6, &[]); // 4: handle
    bw.unabbrev(21, &[0, ty_void]); // 5: void()
    bw.unabbrev(21, &[0, ty_i32, ty_i32, ty_i32]); // 6: threadId
    bw.unabbrev(21, &[0, ty_handle, ty_i32, ty_i8, ty_i32, ty_i32, ty_i1]); // 7: createHandle
    bw.unabbrev(
        21,
        &[
            0, ty_void, ty_i32, ty_handle, ty_i32, ty_i32, ty_i32, ty_i32, ty_i32, ty_i32, ty_i8,
            ty_i32,
        ],
    ); // 8: rawBufferStore.i32
    bw.end_block();

    // Functions (values 0..4)
    let fn_main = 0u64;
    let fn_tid = 1u64;
    let fn_ch = 2u64;
    let fn_raw_st = 3u64;
    bw.unabbrev(8, &[ty_main, 0, 0, 0]);
    bw.unabbrev(8, &[ty_tid, 0, 1, 0]);
    bw.unabbrev(8, &[ty_ch, 0, 1, 0]);
    bw.unabbrev(8, &[ty_raw_st, 0, 1, 0]);

    // CONSTANTS_BLOCK_ID (values 4..)
    bw.enter_subblock(11, 4);
    let mut nc = 4u64;
    let mut push_c = |bw: &mut BitWriter, v: i64| -> u64 {
        let id = nc;
        nc += 1;
        bw.unabbrev(4, &[encode_sign_rotated(v)]);
        id
    };

    bw.unabbrev(1, &[ty_i32]);
    let c_0 = push_c(&mut bw, 0);
    let c_1 = push_c(&mut bw, 1);
    let c_2 = push_c(&mut bw, 2);
    let c_4 = push_c(&mut bw, 4);
    let c_5 = push_c(&mut bw, 5);
    let c_11 = push_c(&mut bw, 11);
    let c_12 = push_c(&mut bw, 12);
    let c_100 = push_c(&mut bw, 100);
    let c_200 = push_c(&mut bw, 200);
    let c_op_ch = push_c(&mut bw, 57);
    let c_op_tid = push_c(&mut bw, 93);
    let c_op_raw_st = push_c(&mut bw, 140);

    bw.unabbrev(1, &[ty_i8]);
    let c_i8_uav = push_c(&mut bw, 1);
    let c_i8_mask1 = push_c(&mut bw, 1);

    bw.unabbrev(1, &[ty_i1]);
    let c_i1_false = push_c(&mut bw, 0);
    drop(push_c);

    bw.unabbrev(1, &[ty_i32]);
    let c_undef_i32 = nc;
    nc += 1;
    bw.unabbrev(3, &[]);
    bw.end_block();

    // VALUE_SYMTAB_BLOCK_ID
    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[fn_main], "main");
    bw.unabbrev_str(1, &[fn_tid], "dx.op.threadId.i32");
    bw.unabbrev_str(1, &[fn_ch], "dx.op.createHandle");
    bw.unabbrev_str(1, &[fn_raw_st], "dx.op.rawBufferStore.i32");
    bw.end_block();

    // METADATA_BLOCK_ID
    bw.enter_subblock(15, 4);
    bw.unabbrev_str(1, &[], "u0"); // md 0
    bw.unabbrev(2, &[1, c_0]); // md 1: 0
    bw.unabbrev(2, &[1, c_1]); // md 2: 1
    bw.unabbrev(2, &[1, c_4]); // md 3: 4 (numThreads tag)
    bw.unabbrev(2, &[1, c_12]); // md 4: unused
    bw.unabbrev(2, &[1, c_11]); // md 5: 11 (RawBuffer)
    bw.unabbrev(3, &[2, 0, 1, 2, 2, 3, 6]); // md 6: u0 binding (range 0, space 0, reg 0, count 1)
    bw.unabbrev(3, &[7]); // md 7: uav list
    bw.unabbrev(3, &[0, 8, 0, 0]); // md 8: dx.resources
    bw.unabbrev(3, &[3, 3, 3]); // md 9: [1, 1, 1]
    bw.unabbrev(3, &[4, 10]); // md 10: props
    bw.unabbrev(3, &[0, 0, 0, 0, 11]); // md 11: entryPoint
    bw.unabbrev_str(4, &[], "dx.resources");
    bw.unabbrev(10, &[8]);
    bw.unabbrev_str(4, &[], "dx.entryPoints");
    bw.unabbrev(10, &[11]);
    bw.end_block();

    // FUNCTION_BLOCK_ID: 11 blocks (0..10)
    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[11]);
    let mut nv = nc;
    let rel = |t: u64, c: u64| c - t;

    // BB 0 (B0): tid, h_uav, if tid == 0 -> Exit(10) else B1(1)
    let tid = nv;
    bw.unabbrev(
        34,
        &[0, 0, rel(fn_tid, nv), rel(c_op_tid, nv), rel(c_0, nv)],
    );
    nv += 1;
    let h_uav = nv;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(fn_ch, nv),
            rel(c_op_ch, nv),
            rel(c_i8_uav, nv),
            rel(c_0, nv),
            rel(c_0, nv),
            rel(c_i1_false, nv),
        ],
    );
    nv += 1;
    let c_b0 = nv;
    bw.unabbrev(28, &[rel(tid, nv), rel(c_0, nv), 32]);
    nv += 1;
    bw.unabbrev(11, &[10, 1, rel(c_b0, nv)]);

    // BB 1 (B1): if tid == 1 -> Exit(10) else H_out(2)
    let c_b1 = nv;
    bw.unabbrev(28, &[rel(tid, nv), rel(c_1, nv), 32]);
    nv += 1;
    bw.unabbrev(11, &[10, 2, rel(c_b1, nv)]);

    // Pre-compute forward SSA id for outer_n, in1_n, in2_n via exact offsets.
    // BB 2 (H_out): outer_i (+0), parity (+1), c_even (+2)
    let outer_i = nv;
    let in1_i_id = nv + 4;
    let in1_n_id = nv + 7;
    let in2_i_id = nv + 9;
    let in2_n_id = nv + 13;
    let outer_n_id = nv + 14;

    bw.phi(ty_i32, nv, &[(c_0, 1), (outer_n_id, 9)]);
    nv += 1;
    let parity = nv;
    bw.unabbrev(2, &[rel(outer_i, nv), rel(c_1, nv), 10]); // & 1
    nv += 1;
    let c_even = nv;
    bw.unabbrev(28, &[rel(parity, nv), rel(c_0, nv), 32]); // == 0
    nv += 1;
    bw.unabbrev(11, &[3, 6, rel(c_even, nv)]);

    // BB 3 (B_pre1): start1 (+3) = outer_i + 0
    let start1 = nv;
    bw.unabbrev(2, &[rel(outer_i, nv), rel(c_0, nv), 0]);
    nv += 1;
    bw.unabbrev(11, &[4]);

    // BB 4 (H_in1): in1_i (+4), in1_sum (+5), c_in1 (+6)
    assert_eq!(nv, in1_i_id);
    let in1_i = nv;
    bw.phi(ty_i32, nv, &[(start1, 3), (in1_n_id, 5)]);
    nv += 1;
    let in1_sum = nv;
    bw.unabbrev(2, &[rel(in1_i, nv), rel(c_1, nv), 0]);
    nv += 1;
    let c_in1 = nv;
    bw.unabbrev(28, &[rel(in1_sum, nv), rel(tid, nv), 35]); // in1_sum >=u tid
    nv += 1;
    bw.unabbrev(11, &[6, 5, rel(c_in1, nv)]);

    // BB 5 (C_in1): in1_n (+7) = in1_i + 1
    assert_eq!(nv, in1_n_id);
    bw.unabbrev(2, &[rel(in1_i, nv), rel(c_1, nv), 0]);
    nv += 1;
    bw.unabbrev(11, &[4]);

    // BB 6 (J): j_val (+8) = phi [outer_i, 2], [in1_sum, 4]
    let j_val = nv;
    bw.phi(ty_i32, nv, &[(outer_i, 2), (in1_sum, 4)]);
    nv += 1;
    bw.unabbrev(11, &[7]);

    // BB 7 (H_in2): in2_i (+9), in2_sum (+10), lim2 (+11), c_in2 (+12)
    assert_eq!(nv, in2_i_id);
    let in2_i = nv;
    bw.phi(ty_i32, nv, &[(j_val, 6), (in2_n_id, 8)]);
    nv += 1;
    let in2_sum = nv;
    bw.unabbrev(2, &[rel(in2_i, nv), rel(c_2, nv), 0]);
    nv += 1;
    let lim2 = nv;
    bw.unabbrev(2, &[rel(tid, nv), rel(c_5, nv), 0]); // tid + 5
    nv += 1;
    let c_in2 = nv;
    bw.unabbrev(28, &[rel(in2_sum, nv), rel(lim2, nv), 35]); // in2_sum >=u (tid + 5)
    nv += 1;
    bw.unabbrev(11, &[9, 8, rel(c_in2, nv)]);

    // BB 8 (C_in2): in2_n (+13) = in2_i + 2
    assert_eq!(nv, in2_n_id);
    bw.unabbrev(2, &[rel(in2_i, nv), rel(c_2, nv), 0]);
    nv += 1;
    bw.unabbrev(11, &[7]);

    // BB 9 (L_out): outer_n (+14) = in2_sum + 1, c_out (+15) = outer_n >=u 12
    assert_eq!(nv, outer_n_id);
    let outer_n = nv;
    bw.unabbrev(2, &[rel(in2_sum, nv), rel(c_1, nv), 0]);
    nv += 1;
    let c_out = nv;
    bw.unabbrev(28, &[rel(outer_n, nv), rel(c_12, nv), 35]);
    nv += 1;
    bw.unabbrev(11, &[10, 2, rel(c_out, nv)]);

    // BB 10 (Exit): res = phi [100, 0], [200, 1], [outer_n, 9]; rawBufferStore.i32; ret
    let res = nv;
    bw.phi(ty_i32, nv, &[(c_100, 0), (c_200, 1), (outer_n, 9)]);
    nv += 1;
    let byte_off = nv;
    bw.unabbrev(2, &[rel(tid, nv), rel(c_4, nv), 2]); // tid * 4
    nv += 1;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(fn_raw_st, nv),
            rel(c_op_raw_st, nv),
            rel(h_uav, nv),
            rel(byte_off, nv),
            rel(c_undef_i32, nv),
            rel(res, nv),
            rel(c_undef_i32, nv),
            rel(c_undef_i32, nv),
            rel(c_undef_i32, nv),
            rel(c_i8_mask1, nv),
            rel(c_4, nv),
        ],
    );
    bw.unabbrev(10, &[]); // ret void
    bw.end_block(); // FUNCTION_BLOCK_ID
    bw.end_block(); // MODULE_BLOCK_ID

    let dxil = build_dxil_chunk(5, 6, 0, &bw.finish());
    build_dxbc_container(&[(b"DXIL", &dxil)])
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD"]
fn cfg_chained_early_exits_nested_loops_vk_e2e() {
    use std::ffi::c_void;
    use std::sync::Arc;

    use gantry_host::context::{Context, validation_errors};
    use gantry_host::vkhost::VkHost;
    use gantry_host_api::HostGpu;
    use nyxia_d3d12::com::{
        IID_ID3D12COMMAND_ALLOCATOR, IID_ID3D12COMMAND_QUEUE, IID_ID3D12FENCE,
        IID_ID3D12GRAPHICS_COMMAND_LIST, IID_ID3D12PIPELINE_STATE, IID_ID3D12RESOURCE,
        IID_ID3D12ROOT_SIGNATURE, IUnknownVtbl, S_OK,
    };
    use nyxia_d3d12::create_device;
    use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
    use nyxia_d3d12::types::{
        D3D12_COMMAND_LIST_TYPE_COMPUTE, D3D12_COMMAND_QUEUE_DESC,
        D3D12_COMPUTE_PIPELINE_STATE_DESC, D3D12_FENCE_FLAG_NONE, D3D12_HEAP_FLAG_NONE,
        D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_READBACK,
        D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_DESC,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_SHADER_BYTECODE,
    };

    unsafe fn com_release(ptr: *mut c_void) {
        let vt = unsafe { &*(*(ptr as *const *const IUnknownVtbl)) };
        unsafe { (vt.release)(ptr) };
    }

    let nyrs_meta = NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    };
    let cs_dxbc = build_chained_early_exits_nested_loops_vk_dxbc();
    let spv = compile_dxil_to_spirv(&cs_dxbc, ShaderStage::Compute, Some(&nyrs_meta))
        .expect("compile E2E chained early exits + nested loops");
    let blocks = assert_structured_spirv_invariants("chained_exits_nested_loops_vk_e2e", &spv);
    assert!(
        blocks.iter().all(|b| b.terminator != OP_UNREACHABLE),
        "E2E shader must not emit OpUnreachable blocks"
    );

    let baseline = validation_errors();
    let ctx = Context::new(true, None, None).expect("Vulkan context with validation");
    let host: Arc<dyn HostGpu> = Arc::new(VkHost::new(ctx).expect("VkHost"));
    let adapter_name = host.adapter_info().name.clone();
    let dev = create_device(Arc::clone(&host));

    const LANES: usize = 8;
    const UAV_BYTES: u64 = (LANES * 4) as u64;

    unsafe {
        let dvt = &*dev.vtbl;
        let dp = dev.as_void_ptr();

        let mut queue_ptr: *mut c_void = std::ptr::null_mut();
        let qdesc = D3D12_COMMAND_QUEUE_DESC {
            ty: D3D12_COMMAND_LIST_TYPE_COMPUTE,
            ..Default::default()
        };
        assert_eq!(
            (dvt.create_command_queue)(dp, &qdesc, &IID_ID3D12COMMAND_QUEUE, &mut queue_ptr),
            S_OK
        );
        let mut alloc_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_allocator)(
                dp,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                &IID_ID3D12COMMAND_ALLOCATOR,
                &mut alloc_ptr
            ),
            S_OK
        );
        let mut cl_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_command_list)(
                dp,
                0,
                D3D12_COMMAND_LIST_TYPE_COMPUTE,
                alloc_ptr,
                std::ptr::null_mut(),
                &IID_ID3D12GRAPHICS_COMMAND_LIST,
                &mut cl_ptr
            ),
            S_OK
        );
        let mut fence_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_fence)(
                dp,
                0,
                D3D12_FENCE_FLAG_NONE,
                &IID_ID3D12FENCE,
                &mut fence_ptr
            ),
            S_OK
        );

        let default_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_DEFAULT);
        let readback_hp = D3D12_HEAP_PROPERTIES::new(D3D12_HEAP_TYPE_READBACK);

        let mut uav_ptr: *mut c_void = std::ptr::null_mut();
        let mut readback_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &default_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(UAV_BYTES, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut uav_ptr
            ),
            S_OK
        );
        assert_eq!(
            (dvt.create_committed_resource)(
                dp,
                &readback_hp,
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC::buffer(UAV_BYTES, 0),
                D3D12_RESOURCE_STATE_COPY_DEST,
                std::ptr::null(),
                &IID_ID3D12RESOURCE,
                &mut readback_ptr
            ),
            S_OK
        );

        let uav_vt = &*(*(uav_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let uav_va = (uav_vt.get_gpu_virtual_address)(uav_ptr);

        let nyrs = nyrs_meta.encode();
        let mut rs_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_root_signature)(
                dp,
                0,
                nyrs.as_ptr() as *const c_void,
                nyrs.len(),
                &IID_ID3D12ROOT_SIGNATURE,
                &mut rs_ptr
            ),
            S_OK
        );

        let pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
            root_signature: rs_ptr,
            cs: D3D12_SHADER_BYTECODE {
                shader_bytecode: cs_dxbc.as_ptr() as *const c_void,
                byte_length: cs_dxbc.len(),
            },
            node_mask: 0,
            cached_pso: std::ptr::null(),
            cached_pso_size: 0,
            flags: 0,
        };
        let mut pso_ptr: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (dvt.create_compute_pipeline_state)(
                dp,
                &pso_desc,
                &IID_ID3D12PIPELINE_STATE,
                &mut pso_ptr
            ),
            S_OK
        );

        let cl_vt = &*(*(cl_ptr as *const nyxia_d3d12::cmdlist::ID3D12GraphicsCommandList)).vtbl;
        (cl_vt.set_pipeline_state)(cl_ptr, pso_ptr);
        (cl_vt.set_compute_root_signature)(cl_ptr, rs_ptr);
        (cl_vt.set_compute_root_unordered_access_view)(cl_ptr, 0, uav_va);
        (cl_vt.dispatch)(cl_ptr, LANES as u32, 1, 1);

        let b_readback = [D3D12_RESOURCE_BARRIER::transition(
            uav_ptr,
            D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )];
        (cl_vt.resource_barrier)(cl_ptr, 1, b_readback.as_ptr());
        (cl_vt.copy_buffer_region)(cl_ptr, readback_ptr, 0, uav_ptr, 0, UAV_BYTES);
        assert_eq!((cl_vt.close)(cl_ptr), S_OK);

        let q_vt = &*(*(queue_ptr as *const nyxia_d3d12::queue::ID3D12CommandQueue)).vtbl;
        let lists = [cl_ptr];
        (q_vt.execute_command_lists)(queue_ptr, 1, lists.as_ptr());
        assert_eq!((q_vt.signal)(queue_ptr, fence_ptr, 1), S_OK);
        let f_vt = &*(*(fence_ptr as *const nyxia_d3d12::fence::ID3D12Fence)).vtbl;
        assert_eq!(
            (f_vt.set_event_on_completion)(fence_ptr, 1, std::ptr::null_mut()),
            S_OK
        );

        let rb_vt = &*(*(readback_ptr as *const nyxia_d3d12::resource::ID3D12Resource)).vtbl;
        let mut rb_map: *mut c_void = std::ptr::null_mut();
        assert_eq!(
            (rb_vt.map)(readback_ptr, 0, std::ptr::null(), &mut rb_map),
            S_OK
        );
        let mut got = [0u32; LANES];
        std::ptr::copy_nonoverlapping(
            rb_map as *const u8,
            got.as_mut_ptr() as *mut u8,
            UAV_BYTES as usize,
        );
        (rb_vt.unmap)(readback_ptr, 0, std::ptr::null());

        let expected: [u32; LANES] = [100, 200, 12, 14, 14, 12, 13, 14];
        assert_eq!(
            got, expected,
            "readback mismatch for chained early exits + nested loops"
        );

        com_release(pso_ptr);
        com_release(rs_ptr);
        com_release(readback_ptr);
        com_release(uav_ptr);
        com_release(fence_ptr);
        com_release(cl_ptr);
        com_release(alloc_ptr);
        com_release(queue_ptr);
    }

    drop(dev);
    drop(host);
    let errs = validation_errors().saturating_sub(baseline);
    println!(
        "cfg_chained_early_exits_nested_loops_vk_e2e PASS: adapter={adapter_name} | validation_errors={errs}"
    );
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}
