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
