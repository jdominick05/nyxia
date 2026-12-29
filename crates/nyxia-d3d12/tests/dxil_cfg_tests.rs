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

    fn phi_i1(&mut self, incoming: &[(u64, u64)]) -> u64 {
        let id = self.nv;
        self.bw.phi(self.ty_i1, id, incoming);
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

    fn switch(&mut self, cond_ty: u64, cond: u64, default_bb: u64, cases: &[(u64, u64)]) {
        let mut ops = Vec::with_capacity(3 + cases.len() * 2);
        ops.push(cond_ty);
        ops.push(self.nv - cond);
        ops.push(default_bb);
        for &(val_abs_id, bb) in cases {
            ops.push(val_abs_id); // ABSOLUTE value ID (not relative!)
            ops.push(bb);
        }
        self.bw.unabbrev(12, &ops);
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
    validate_with_spirv_val(name, spv);

    blocks
}

fn validate_with_spirv_val(name: &str, spv: &[u32]) {
    let version_out = match std::process::Command::new("spirv-val")
        .arg("--version")
        .output()
    {
        Ok(out) => out,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return,
        Err(err) => panic!("failed to probe spirv-val for {name}: {err}"),
    };
    if !version_out.status.success() {
        return;
    }
    let path = std::env::temp_dir().join(format!("nyxia_cfg_{name}.spv"));
    let bytes: Vec<u8> = spv.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(&path, bytes).expect("write spv");
    let out = match std::process::Command::new("spirv-val")
        .arg("--target-env")
        .arg("vulkan1.3")
        .arg(&path)
        .output()
    {
        Ok(out) => out,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return,
        Err(err) => panic!("run spirv-val for {name}: {err}"),
    };
    assert!(
        out.status.success(),
        "spirv-val failed for {name}:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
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

/// Several split loop headers in one function take their labels from one set.
/// Every translation of the same input must number them the same way, or the
/// same shader yields different SPIR-V from run to run.
#[test]
fn cfg_translation_is_the_same_on_every_run() {
    const LOOPS: u64 = 6;
    // 0 -> H0; H(k) -> {H(k), T(k)}; T(k) -> {P(k), H(k)}; P(k) -> H(k + 1) or ret.
    let mut cs = SynthCs::new(1 + 3 * LOOPS);
    let tid = cs.thread_id();
    cs.br(1);
    let mut next_value = tid + 1;
    for k in 0..LOOPS {
        let (header, tail, pad) = (1 + 3 * k, 2 + 3 * k, 3 + 3 * k);
        let (phi, inc, latch) = (next_value, next_value + 1, next_value + 4);
        assert_eq!(
            cs.phi_i32(&[(cs.c0, 3 * k), (inc, header), (latch, tail)]),
            phi
        );
        assert_eq!(cs.binop(phi, cs.c1, 0), inc);
        let low = cs.binop(inc, cs.c1, 10);
        let again = cs.trunc_i1(low);
        cs.br_cond(again, header, tail);

        assert_eq!(cs.binop(inc, cs.c2, 0), latch);
        let done = cs.cmp(latch, tid, 36);
        next_value = done + 1;
        cs.br_cond(done, pad, header);

        if k + 1 == LOOPS {
            cs.ret_void();
        } else {
            cs.br(pad + 1);
        }
    }
    let dxbc = cs.finish_dxbc();

    let translate =
        || compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None).expect("compile chained loops");
    let first = translate();
    let blocks = assert_structured_spirv_invariants("chained_split_loops", &first);
    let loops = blocks.iter().filter(|b| !b.loop_merges.is_empty()).count();
    assert_eq!(loops, LOOPS as usize);
    for run in 1..16 {
        assert_eq!(translate(), first, "run {run} differs");
    }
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
fn cfg_normalizes_two_entry_irreducible_cfg() {
    let mut cs = SynthCs::new(4);
    let tid = cs.thread_id();
    let c = cs.cmp(tid, cs.c0, 32);
    cs.br_cond(c, 1, 2);
    cs.br_cond(c, 2, 3);
    cs.br_cond(c, 1, 3);
    cs.ret_void();

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("2-entry irreducible CFG must normalize and compile");
    assert_structured_spirv_invariants("irred_2_entry_basic", &spv);
    assert_phi_predecessors_complete("irred_2_entry_basic", &spv);
}

#[test]
fn cfg_accepts_multi_exit_and_multilevel_break() {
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

        let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
            .expect("multi-exit loop should compile");
        assert_structured_spirv_invariants("multi_exit_basic", &spv);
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

        let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
            .expect("multi-level break should compile");
        assert_structured_spirv_invariants("multilevel_break_basic", &spv);
    }
}

#[test]
fn cfg_normalizes_shared_join_diamond_without_dominated_merge() {
    // 0 -> {1, 4}, 1 -> {2, 3}, 2 -> 5, 3 -> 6, 4 -> {5, 6}, 5 -> 7, 6 -> 7, 7: ret
    // Previously rejected; now normalized into nested structured selections.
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

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("overlapping shared-join diamond should normalize cleanly");
    assert_structured_spirv_invariants("shared_join_diamond_normalized", &spv);
    assert_phi_predecessors_complete("shared_join_diamond_normalized", &spv);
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

// ============================================================================
// Issue #225: DXIL switch terminators & multi-exit structured loop test suite
// ============================================================================

fn build_switch_with_constants_dxbc(
    cond_width: u32,
    num_blocks: u64,
    case_consts: &[i64],
    build_body: impl FnOnce(&mut BitWriter, u64, u64, u64, &[u64], u64),
) -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.enter_subblock(8, 4); // MODULE_BLOCK_ID
    bw.enter_subblock(17, 4); // TYPE_BLOCK_ID_NEW
    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(7, &[1]); // 2: i1
    bw.unabbrev(21, &[0, 0]); // 3: void()
    bw.unabbrev(21, &[0, 1, 1, 1]); // 4: i32(i32, i32)
    let ty_cond = if cond_width == 32 {
        1
    } else if cond_width == 1 {
        2
    } else {
        bw.unabbrev(7, &[u64::from(cond_width)]);
        5
    };
    bw.end_block();

    bw.unabbrev(8, &[3, 0, 0, 0]); // 0: main
    bw.unabbrev(8, &[4, 0, 1, 0]); // 1: dx.op.threadId.i32

    bw.enter_subblock(11, 4); // CONSTANTS_BLOCK_ID
    bw.unabbrev(1, &[1]); // i32
    bw.unabbrev(4, &[encode_sign_rotated(0)]); // 2: i32 0
    bw.unabbrev(4, &[encode_sign_rotated(93)]); // 3: i32 93 (THREAD_ID)
    let mut next_val = 4u64;
    if cond_width != 32 {
        bw.unabbrev(1, &[ty_cond]);
    }
    let mut c_ids = Vec::with_capacity(case_consts.len());
    for &cv in case_consts {
        bw.unabbrev(4, &[encode_sign_rotated(cv)]);
        c_ids.push(next_val);
        next_val += 1;
    }
    bw.end_block();

    bw.enter_subblock(14, 4); // VALUE_SYMTAB_BLOCK_ID
    bw.unabbrev_str(1, &[0], "main");
    bw.unabbrev_str(1, &[1], "dx.op.threadId.i32");
    bw.end_block();

    bw.enter_subblock(12, 4); // FUNCTION_BLOCK_ID
    bw.unabbrev(1, &[num_blocks]);
    build_body(
        &mut bw, ty_cond, 1, /* fn_tid */
        3, /* c93 */
        &c_ids, next_val,
    );
    bw.end_block();
    bw.end_block();
    build_dxbc_container(&[(b"DXIL", &build_dxil_chunk(5, 6, 0, &bw.finish()))])
}

fn emit_switch_rec(
    bw: &mut BitWriter,
    nv: u64,
    ty: u64,
    cond: u64,
    def_bb: u64,
    cases: &[(u64, u64)],
) {
    let mut ops = Vec::with_capacity(3 + cases.len() * 2);
    ops.push(ty);
    ops.push(nv - cond);
    ops.push(def_bb);
    for &(abs_val_id, bb) in cases {
        ops.push(abs_val_id);
        ops.push(bb);
    }
    bw.unabbrev(12, &ops);
}

#[test]
fn switch_decode_standard_and_legacy_magic_rejected() {
    // Standard format: relative cond ID vs ABSOLUTE case_val ID.
    let dxbc =
        build_switch_with_constants_dxbc(32, 3, &[7, 42], |bw, ty_i32, fn_tid, c93, cs, mut nv| {
            let tid = nv;
            bw.unabbrev(34, &[0, 0, nv - fn_tid, nv - c93, nv - 2]);
            nv += 1;
            // Case values are absolute IDs cs[0]=4, cs[1]=5 (NOT nv-4 / nv-5).
            emit_switch_rec(bw, nv, ty_i32, tid, 2, &[(cs[0], 1), (cs[1], 2)]);
            bw.unabbrev(11, &[2]); // 1 -> 2
            bw.unabbrev(10, &[]); // 2: ret
        });
    let spv = compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None).expect("standard switch");
    assert_structured_spirv_invariants("switch_decode_std", &spv);

    // Historical SWITCH_INST_MAGIC (0x4B5 << 16) header fails closed.
    let dxbc_magic =
        build_switch_with_constants_dxbc(32, 1, &[], |bw, ty_i32, fn_tid, c93, _, mut nv| {
            let tid = nv;
            bw.unabbrev(34, &[0, 0, nv - fn_tid, nv - c93, nv - 2]);
            nv += 1;
            bw.unabbrev(12, &[(0x4B5u64 << 16) | ty_i32, nv - tid, 0]);
        });
    let err = compile_dxil_to_spirv(&dxbc_magic, ShaderStage::Compute, None)
        .expect_err("magic switch must fail");
    assert!(matches!(
        err,
        ShaderBridgeError::UnsupportedDxil("switch case-range format is not supported in DXIL")
    ));
}

#[test]
fn switch_malformed_and_cap_rejected() {
    // 1. Truncated (ops.len() < 3)
    {
        let dxbc = build_switch_with_constants_dxbc(32, 1, &[], |bw, ty_i32, _, _, _, _| {
            bw.unabbrev(12, &[ty_i32, 0]);
        });
        assert!(matches!(
            compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None),
            Err(ShaderBridgeError::Malformed("truncated DXIL switch record"))
        ));
    }
    // 2. Odd operand count (4 operands)
    {
        let dxbc = build_switch_with_constants_dxbc(32, 1, &[1], |bw, ty_i32, _, _, cs, _| {
            bw.unabbrev(12, &[ty_i32, 0, 0, cs[0]]);
        });
        assert!(matches!(
            compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None),
            Err(ShaderBridgeError::Malformed("truncated DXIL switch record"))
        ));
    }
    // 3. OOB default_bb
    {
        let dxbc =
            build_switch_with_constants_dxbc(32, 1, &[], |bw, ty_i32, fn_tid, c93, _, mut nv| {
                let tid = nv;
                bw.unabbrev(34, &[0, 0, nv - fn_tid, nv - c93, nv - 2]);
                nv += 1;
                emit_switch_rec(bw, nv, ty_i32, tid, 99, &[]);
            });
        assert!(matches!(
            compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None),
            Err(ShaderBridgeError::Malformed(
                "DXIL branch target out of bounds"
            ))
        ));
    }
    // 4. OOB case_bb
    {
        let dxbc =
            build_switch_with_constants_dxbc(32, 2, &[1], |bw, ty_i32, fn_tid, c93, cs, mut nv| {
                let tid = nv;
                bw.unabbrev(34, &[0, 0, nv - fn_tid, nv - c93, nv - 2]);
                nv += 1;
                emit_switch_rec(bw, nv, ty_i32, tid, 1, &[(cs[0], 99)]);
                bw.unabbrev(10, &[]);
            });
        assert!(matches!(
            compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None),
            Err(ShaderBridgeError::Malformed(
                "DXIL branch target out of bounds"
            ))
        ));
    }
    // 5. Non-integer cond_ty (void = 0)
    {
        let dxbc = build_switch_with_constants_dxbc(32, 1, &[], |bw, _, _, _, _, _| {
            bw.unabbrev(12, &[0, 0, 0]);
        });
        assert!(matches!(
            compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None),
            Err(ShaderBridgeError::UnsupportedDxil(
                "non-integer switch condition type in DXIL"
            ))
        ));
    }
    // 6. Non-constant case_val (pointing at `tid` instruction)
    {
        let dxbc =
            build_switch_with_constants_dxbc(32, 2, &[], |bw, ty_i32, fn_tid, c93, _, mut nv| {
                let tid = nv;
                bw.unabbrev(34, &[0, 0, nv - fn_tid, nv - c93, nv - 2]);
                nv += 1;
                emit_switch_rec(bw, nv, ty_i32, tid, 1, &[(tid, 1)]);
                bw.unabbrev(10, &[]);
            });
        assert!(matches!(
            compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None),
            Err(ShaderBridgeError::Malformed(
                "non-constant DXIL switch case value"
            ))
        ));
    }
    // 7. Duplicate case literal
    {
        let dxbc = build_switch_with_constants_dxbc(
            32,
            2,
            &[5, 5],
            |bw, ty_i32, fn_tid, c93, cs, mut nv| {
                let tid = nv;
                bw.unabbrev(34, &[0, 0, nv - fn_tid, nv - c93, nv - 2]);
                nv += 1;
                emit_switch_rec(bw, nv, ty_i32, tid, 1, &[(cs[0], 1), (cs[1], 1)]);
                bw.unabbrev(10, &[]);
            },
        );
        assert!(matches!(
            compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None),
            Err(ShaderBridgeError::Malformed(
                "duplicate DXIL switch case literal"
            ))
        ));
    }
    // 8. Over-cap cases (> 256)
    {
        let vals: Vec<i64> = (0..257).collect();
        let dxbc = build_switch_with_constants_dxbc(
            32,
            2,
            &vals,
            |bw, ty_i32, fn_tid, c93, cs, mut nv| {
                let tid = nv;
                bw.unabbrev(34, &[0, 0, nv - fn_tid, nv - c93, nv - 2]);
                nv += 1;
                let cases: Vec<(u64, u64)> = cs.iter().map(|&c| (c, 1)).collect();
                emit_switch_rec(bw, nv, ty_i32, tid, 1, &cases);
                bw.unabbrev(10, &[]);
            },
        );
        assert!(matches!(
            compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None),
            Err(ShaderBridgeError::UnsupportedDxil(
                "switch case count exceeds limit in DXIL"
            ))
        ));
    }
}

#[test]
fn switch_basic_disjoint_with_phis() {
    let mut cs = SynthCs::new(5);
    let tid = cs.thread_id();
    cs.switch(cs.ty_i32, tid, 3, &[(cs.c0, 1), (cs.c1, 2), (cs.c2, 3)]);
    let v1 = cs.binop(tid, cs.c1, 0);
    cs.br(4); // 1
    let v2 = cs.binop(tid, cs.c2, 0);
    cs.br(4); // 2
    let v3 = cs.binop(tid, cs.c3, 0);
    cs.br(4); // 3
    let _p = cs.phi_i32(&[(v1, 1), (v2, 2), (v3, 3)]);
    cs.ret_void(); // 4

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("4-way disjoint switch with phi");
    let blocks = assert_structured_spirv_invariants("switch_basic_disjoint_phis", &spv);
    assert!(blocks.iter().all(|b| b.terminator != OP_UNREACHABLE));
}

#[test]
fn switch_duplicate_targets_and_default_to_merge() {
    // 1. Multiple cases targeting same block + case targeting default_bb + default_bb == merge_bb.
    {
        let mut cs = SynthCs::new(4);
        let tid = cs.thread_id();
        cs.switch(
            cs.ty_i32,
            tid,
            3,
            &[(cs.c0, 1), (cs.c1, 1), (cs.c2, 2), (cs.c3, 3)],
        );
        let v1 = cs.binop(tid, cs.c8, 0);
        cs.br(3); // 1
        let v2 = cs.binop(tid, cs.c4, 0);
        cs.br(3); // 2
        let _p = cs.phi_i32(&[(v1, 1), (v2, 2), (tid, 0)]);
        cs.ret_void(); // 3

        let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
            .expect("dup targets + default==merge");
        assert_structured_spirv_invariants("switch_dup_def_merge", &spv);
    }

    // 2. Degenerate switch: all cases target default_bb -> folds to Br.
    {
        let mut cs = SynthCs::new(2);
        let tid = cs.thread_id();
        cs.switch(cs.ty_i32, tid, 1, &[(cs.c0, 1), (cs.c1, 1)]);
        let _p = cs.phi_i32(&[(tid, 0)]);
        cs.ret_void();

        let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
            .expect("degenerate switch folds to Br");
        assert_structured_spirv_invariants("switch_degenerate_br", &spv);
    }
}

#[test]
fn switch_i8_i16_and_i64_selectors() {
    for width in [1u32, 8, 16, 64] {
        let lits: &[i64] = if width == 1 { &[0, 1] } else { &[0, 1, 2] };
        let dxbc = build_switch_with_constants_dxbc(
            width,
            4,
            lits,
            |bw, ty_cond, fn_tid, c93, cs, mut nv| {
                let tid = nv;
                bw.unabbrev(34, &[0, 0, nv - fn_tid, nv - c93, nv - 2]);
                nv += 1;
                // Cast i32 -> ty_cond (trunc for <=16, zext for 64).
                let cast_op = if width == 64 { 2 } else { 0 };
                let cond = nv;
                bw.unabbrev(3, &[nv - tid, ty_cond, cast_op]);
                nv += 1;
                let mut cases = vec![(cs[0], 1), (cs[1], 2)];
                if cs.len() > 2 {
                    cases.push((cs[2], 3));
                }
                emit_switch_rec(bw, nv, ty_cond, cond, 3, &cases);
                bw.unabbrev(11, &[3]); // 1 -> 3
                bw.unabbrev(11, &[3]); // 2 -> 3
                bw.unabbrev(10, &[]); // 3: ret
            },
        );
        let spv = compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None)
            .unwrap_or_else(|e| panic!("switch i{width} failed: {e:?}"));
        assert_structured_spirv_invariants(&format!("switch_i{width}"), &spv);
    }
}

#[test]
fn switch_negative_and_wide_case_values() {
    let vals = [-1i64, i32::MIN as i64, u32::MAX as i64];
    let dxbc = build_switch_with_constants_dxbc(
        32,
        4,
        &[-1, i32::MIN as i64],
        |bw, ty_i32, fn_tid, c93, cs, mut nv| {
            let tid = nv;
            bw.unabbrev(34, &[0, 0, nv - fn_tid, nv - c93, nv - 2]);
            nv += 1;
            emit_switch_rec(bw, nv, ty_i32, tid, 3, &[(cs[0], 1), (cs[1], 2)]);
            bw.unabbrev(11, &[3]);
            bw.unabbrev(11, &[3]);
            bw.unabbrev(10, &[]);
        },
    );
    let spv = compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None)
        .expect("negative and i32::MIN switch");
    assert_structured_spirv_invariants("switch_neg_min", &spv);

    // Distinct u32::MAX & -1 masked to 32 bits must be detected as duplicate!
    let _ = vals;
    let dxbc_dup = build_switch_with_constants_dxbc(
        32,
        2,
        &[-1, u32::MAX as i64],
        |bw, ty_i32, fn_tid, c93, cs, mut nv| {
            let tid = nv;
            bw.unabbrev(34, &[0, 0, nv - fn_tid, nv - c93, nv - 2]);
            nv += 1;
            emit_switch_rec(bw, nv, ty_i32, tid, 1, &[(cs[0], 1), (cs[1], 1)]);
            bw.unabbrev(10, &[]);
        },
    );
    assert!(matches!(
        compile_dxil_to_spirv(&dxbc_dup, ShaderStage::Compute, None),
        Err(ShaderBridgeError::Malformed(
            "duplicate DXIL switch case literal"
        ))
    ));
}

#[test]
fn switch_acyclic_and_conditional_fallthrough() {
    // 1. Linear fallthrough: case 0 -> A(1) -> B(2), case 1 -> B(2), default -> M(3), with phi in B.
    {
        let mut cs = SynthCs::new(4);
        let tid = cs.thread_id();
        cs.switch(cs.ty_i32, tid, 3, &[(cs.c0, 1), (cs.c1, 2)]);
        let va = cs.binop(tid, cs.c2, 0);
        cs.br(2); // 1 (A -> B)
        let _pb = cs.phi_i32(&[(tid, 0), (va, 1)]);
        cs.br(3); // 2 (B -> M)
        cs.ret_void(); // 3 (M)

        let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
            .expect("linear fallthrough switch");
        assert_structured_spirv_invariants("switch_linear_ft", &spv);
    }

    // 2. Conditional fallthrough: case 0 -> A(1) -> {B(2), M(3)}, case 1 -> B(2), default -> M(3).
    {
        let mut cs = SynthCs::new(4);
        let tid = cs.thread_id();
        let flag = cs.trunc_i1(tid);
        cs.switch(cs.ty_i32, tid, 3, &[(cs.c0, 1), (cs.c1, 2)]);
        let va = cs.binop(tid, cs.c4, 0);
        cs.br_cond(flag, 2, 3); // 1 (A -> {B, M})
        let pb = cs.phi_i32(&[(tid, 0), (va, 1)]);
        cs.br(3); // 2 (B -> M)
        let _pm = cs.phi_i32(&[(tid, 0), (va, 1), (pb, 2)]);
        cs.ret_void(); // 3 (M)

        let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
            .expect("conditional fallthrough switch");
        assert_structured_spirv_invariants("switch_cond_ft", &spv);
    }
}

#[test]
fn switch_cyclic_fallthrough_normalized() {
    // case 0 -> A(1), case 1 -> B(2), A -> B, B -> A (irreducible mutual cycle).
    // Now lowered via plain dispatch and normalized by `normalize_irreducible_cfgs`.
    let mut cs = SynthCs::new(4);
    let tid = cs.thread_id();
    let flag = cs.trunc_i1(tid);
    cs.switch(cs.ty_i32, tid, 3, &[(cs.c0, 1), (cs.c1, 2)]);
    cs.br_cond(flag, 2, 3); // 1 (A -> {B, M})
    cs.br_cond(flag, 1, 3); // 2 (B -> {A, M})
    cs.ret_void(); // 3 (M)

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("cyclic switch fallthrough must normalize cleanly");
    assert_structured_spirv_invariants("switch_cyclic_fallthrough_normalized", &spv);
    assert_phi_predecessors_complete("switch_cyclic_fallthrough_normalized", &spv);
}

#[test]
fn switch_inside_loop_mixed_arms_and_header() {
    // 1. Switch inside loop mixing stay(2), continue(3), break(4), early-ret(5).
    {
        let mut cs = SynthCs::new(6);
        let tid = cs.thread_id();
        cs.br(1); // 0
        cs.switch(cs.ty_i32, tid, 2, &[(cs.c0, 3), (cs.c1, 4), (cs.c2, 5)]); // 1 (loop header)
        cs.br(3); // 2 (stay)
        cs.br(1); // 3 (continue latch)
        cs.ret_void(); // 4 (break/exit 1)
        cs.ret_void(); // 5 (early ret/exit 2)

        let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
            .expect("switch as loop header with mixed arms");
        assert_structured_spirv_invariants("switch_loop_hdr_mixed", &spv);
    }

    // 2. Large disjoint switch (> 8 targets) exercises balanced BST path.
    {
        let vals: Vec<i64> = (0..12).collect();
        let dxbc = build_switch_with_constants_dxbc(
            32,
            14,
            &vals,
            |bw, ty_i32, fn_tid, c93, cs, mut nv| {
                let tid = nv;
                bw.unabbrev(34, &[0, 0, nv - fn_tid, nv - c93, nv - 2]);
                nv += 1;
                let cases: Vec<(u64, u64)> = cs
                    .iter()
                    .enumerate()
                    .map(|(i, &c)| (c, (i + 1) as u64))
                    .collect();
                emit_switch_rec(bw, nv, ty_i32, tid, 13, &cases);
                for _ in 1..=12 {
                    bw.unabbrev(11, &[13]);
                }
                bw.unabbrev(10, &[]); // 13: merge/ret
            },
        );
        let spv = compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None)
            .expect("12-way disjoint BST switch");
        assert_structured_spirv_invariants("switch_disjoint_bst_12", &spv);
    }
}

#[test]
fn switch_in_inlined_helper() {
    let mut bw = BitWriter::new();
    bw.enter_subblock(8, 4);
    bw.enter_subblock(17, 4);
    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(7, &[1]); // 2: i1
    bw.unabbrev(21, &[0, 0]); // 3: void()
    bw.unabbrev(21, &[0, 1]); // 4: i32()
    bw.unabbrev(21, &[0, 1, 1]); // 5: i32(i32)
    bw.unabbrev(21, &[0, 1, 1, 1]); // 6: i32(i32, i32)
    bw.end_block();

    bw.unabbrev(8, &[3, 0, 0, 0]); // 0: main
    bw.unabbrev(8, &[5, 0, 0, 0]); // 1: helper(i32) -> i32
    bw.unabbrev(8, &[6, 0, 1, 0]); // 2: dx.op.threadId.i32

    bw.enter_subblock(11, 4);
    bw.unabbrev(1, &[1]);
    bw.unabbrev(4, &[encode_sign_rotated(0)]); // 3: 0
    bw.unabbrev(4, &[encode_sign_rotated(1)]); // 4: 1
    bw.unabbrev(4, &[encode_sign_rotated(2)]); // 5: 2
    bw.unabbrev(4, &[encode_sign_rotated(93)]); // 6: 93
    bw.end_block();

    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[0], "main");
    bw.unabbrev_str(1, &[1], "helper_sw");
    bw.unabbrev_str(1, &[2], "dx.op.threadId.i32");
    bw.end_block();

    // main: calls helper_sw(tid)
    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[1]);
    let mut nv = 7u64;
    let tid = nv;
    bw.unabbrev(34, &[0, 0, nv - 2, nv - 6, nv - 3]);
    nv += 1;
    let _res = nv;
    bw.unabbrev(34, &[0, 0, nv - 1, nv - tid]);
    nv += 1;
    let _ = nv;
    bw.unabbrev(10, &[]);
    bw.end_block();

    // helper_sw(x): switch(x) { 0 -> 1, 1 -> 2, default -> 3 }, phi merge at 3
    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[4]);
    let x = 7u64;
    let mut hnv = 8u64;
    emit_switch_rec(&mut bw, hnv, 1, x, 3, &[(3, 1), (4, 2)]);
    let v1 = hnv;
    bw.unabbrev(2, &[hnv - x, hnv - 4, 0]);
    hnv += 1;
    bw.unabbrev(11, &[3]); // 1
    let v2 = hnv;
    bw.unabbrev(2, &[hnv - x, hnv - 5, 0]);
    hnv += 1;
    bw.unabbrev(11, &[3]); // 2
    let p = hnv;
    bw.phi(1, hnv, &[(v1, 1), (v2, 2), (x, 0)]);
    hnv += 1;
    bw.unabbrev(10, &[0, hnv - p]); // 3: ret i32 p
    bw.end_block();

    bw.end_block();
    let dxbc = build_dxbc_container(&[(b"DXIL", &build_dxil_chunk(5, 6, 0, &bw.finish()))]);
    let spv =
        compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None).expect("switch in inlined helper");
    assert_structured_spirv_invariants("switch_inlined_helper", &spv);
}

#[test]
fn loop_multi_exit_distinct_returns_with_phis() {
    // 3-exit loop with OpPhi values defined inside non-dominating inner-loop branches (Trap 4a).
    let mut cs = SynthCs::new(7);
    let tid = cs.thread_id();
    cs.br(1); // 0
    let c0 = cs.cmp(tid, cs.c0, 32);
    cs.br_cond(c0, 2, 4); // 1: header -> body(2) or exit0(4)
    let inner_v = cs.binop(tid, cs.c2, 0);
    let c1 = cs.cmp(inner_v, cs.c3, 32);
    cs.br_cond(c1, 3, 5); // 2 -> latch(3) or exit1(5)
    let latch_v = cs.binop(inner_v, cs.c1, 0);
    let c2 = cs.cmp(latch_v, cs.c8, 36);
    cs.br_cond(c2, 1, 6); // 3 -> header(1) or exit2(6)
    let _p4 = cs.phi_i32(&[(tid, 1)]);
    cs.ret_void(); // 4: exit0
    let _p5 = cs.phi_i32(&[(inner_v, 2)]);
    cs.ret_void(); // 5: exit1
    let _p6 = cs.phi_i32(&[(latch_v, 3)]);
    cs.ret_void(); // 6: exit2

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("3-exit loop with non-dominating inner-loop phis");
    assert_structured_spirv_invariants("loop_3exit_phis", &spv);
}

#[test]
fn loop_multi_exit_reconverging_post_loop() {
    // 0 -> 1; 1 -> {2, 3}; 2 -> {1, 4}; 3 -> 5; 4 -> 5; 5: phi + ret.
    let mut cs = SynthCs::new(6);
    let tid = cs.thread_id();
    cs.br(1); // 0
    let c0 = cs.cmp(tid, cs.c0, 32);
    cs.br_cond(c0, 2, 3); // 1
    let v2 = cs.binop(tid, cs.c1, 0);
    let c1 = cs.cmp(v2, cs.c4, 36);
    cs.br_cond(c1, 1, 4); // 2
    let v3 = cs.binop(tid, cs.c2, 0);
    cs.br(5); // 3
    let v4 = cs.binop(v2, cs.c3, 0);
    cs.br(5); // 4
    let _p5 = cs.phi_i32(&[(v3, 3), (v4, 4)]);
    cs.ret_void(); // 5

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("reconverging multi-exit loop");
    assert_structured_spirv_invariants("loop_multi_exit_reconv", &spv);
}

#[test]
fn loop_multi_exit_fallthrough_e0_to_e1() {
    // Trap 4d: E0(3) -> E1(4) -> ret.
    let mut cs = SynthCs::new(5);
    let tid = cs.thread_id();
    cs.br(1); // 0
    let c0 = cs.cmp(tid, cs.c0, 32);
    cs.br_cond(c0, 2, 3); // 1
    let v2 = cs.binop(tid, cs.c1, 0);
    let c1 = cs.cmp(v2, cs.c4, 36);
    cs.br_cond(c1, 1, 4); // 2
    let v3 = cs.binop(tid, cs.c3, 0);
    cs.br(4); // 3 (E0 -> E1)
    let _p4 = cs.phi_i32(&[(v2, 2), (v3, 3)]);
    cs.ret_void(); // 4 (E1)

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("multi-exit fallthrough E0 -> E1");
    assert_structured_spirv_invariants("loop_multi_exit_e0_e1", &spv);
}

#[test]
fn loop_multi_exit_normal_plus_ret_inside_outer_if() {
    // Trap 4c: 0 -> {1, 5}, 1 -> {2, 3(ret)}, 2 -> {1, 4}, 3: ret, 4 -> 5, 5: ret.
    let mut cs = SynthCs::new(6);
    let tid = cs.thread_id();
    let c0 = cs.cmp(tid, cs.c0, 32);
    cs.br_cond(c0, 1, 5); // 0
    let c1 = cs.cmp(tid, cs.c1, 32);
    cs.br_cond(c1, 2, 3); // 1
    let c2 = cs.cmp(tid, cs.c2, 32);
    cs.br_cond(c2, 1, 4); // 2
    cs.ret_void(); // 3
    cs.br(5); // 4
    cs.ret_void(); // 5

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("Trap 4c outer-if multi-exit loop");
    assert_structured_spirv_invariants("loop_trap_4c", &spv);
}

#[test]
fn loop_multi_exit_shared_external_leaf_exit() {
    // Trap 4b: 0 -> {1, E0(3)}, 1 -> {2, E0(3)}, 2 -> {1, E1(4)}, 3: ret, 4: ret.
    let mut cs = SynthCs::new(5);
    let tid = cs.thread_id();
    let c0 = cs.cmp(tid, cs.c0, 32);
    cs.br_cond(c0, 1, 3); // 0
    let c1 = cs.cmp(tid, cs.c1, 32);
    cs.br_cond(c1, 2, 3); // 1
    let c2 = cs.cmp(tid, cs.c2, 32);
    cs.br_cond(c2, 1, 4); // 2
    let _p3 = cs.phi_i32(&[(tid, 0), (tid, 1)]);
    cs.ret_void(); // 3 (shared leaf exit)
    cs.ret_void(); // 4

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("Trap 4b shared external leaf exit");
    assert_structured_spirv_invariants("loop_trap_4b_leaf", &spv);
}

#[test]
fn loop_return_only_and_infinite_merge() {
    // 1. Top-level return-only loop: 0 -> 1; 1 -> {1, 2}; 2: ret (Wait: infinite = 0 -> 1; 1 -> 1).
    {
        let mut cs = SynthCs::new(2);
        let _tid = cs.thread_id();
        cs.br(1); // 0
        cs.br(1); // 1 (pure infinite loop)

        let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
            .expect("top-level infinite loop");
        assert_structured_spirv_invariants("loop_infinite_top", &spv);
    }

    // 2. Nested infinite loop inside outer loop.
    {
        let mut cs = SynthCs::new(4);
        let tid = cs.thread_id();
        let c = cs.cmp(tid, cs.c0, 32);
        cs.br(1); // 0
        cs.br_cond(c, 2, 3); // 1 (outer header)
        cs.br(2); // 2 (inner infinite loop)
        cs.br(1); // 3 (outer latch)

        let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
            .expect("nested infinite loop");
        assert_structured_spirv_invariants("loop_infinite_nested", &spv);
    }
}

#[test]
fn loop_nested_multilevel_break_and_continue() {
    // 1. 2-level nested loop: inner has both local exit (4) and direct outer exit (5).
    {
        let mut cs = SynthCs::new(6);
        let tid = cs.thread_id();
        let c0 = cs.cmp(tid, cs.c0, 32);
        let c1 = cs.cmp(tid, cs.c1, 32);
        let c2 = cs.cmp(tid, cs.c2, 32);
        cs.br(1); // 0
        cs.br(2); // 1 (outer header)
        cs.br_cond(c0, 3, 5); // 2 (inner header -> body or direct outer exit 5!)
        cs.br_cond(c1, 2, 4); // 3 (inner latch or local exit 4)
        cs.br_cond(c2, 1, 5); // 4 (outer latch or outer exit 5)
        cs.ret_void(); // 5

        let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
            .expect("2-level mixed local + outer break");
        assert_structured_spirv_invariants("loop_2lvl_break", &spv);
    }

    // 2. 3-level nested loop: innermost (3) breaks straight to outermost exit (5).
    {
        let mut cs = SynthCs::new(6);
        let tid = cs.thread_id();
        let c0 = cs.cmp(tid, cs.c0, 32);
        let c1 = cs.cmp(tid, cs.c1, 32);
        cs.br(1); // 0
        cs.br(2); // 1 (outermost)
        cs.br(3); // 2 (middle)
        cs.br_cond(c0, 4, 5); // 3 (innermost -> body or straight to outermost exit 5!)
        cs.br_cond(c1, 3, 2); // 4 (inner or middle latch)
        cs.ret_void(); // 5

        let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
            .expect("3-level direct outer break");
        assert_structured_spirv_invariants("loop_3lvl_break", &spv);
    }
}

#[test]
fn loop_nested_break_with_switch() {
    // Switch inside inner loop targeting inner body(3), outer continue(4), and outer exit(5).
    let mut cs = SynthCs::new(6);
    let tid = cs.thread_id();
    let c0 = cs.cmp(tid, cs.c0, 32);
    cs.br(1); // 0
    cs.br(2); // 1 (outer)
    cs.switch(cs.ty_i32, tid, 3, &[(cs.c0, 4), (cs.c1, 5)]); // 2 (inner header switch)
    cs.br(2); // 3 (inner continue)
    cs.br_cond(c0, 1, 5); // 4 (outer continue or exit)
    cs.ret_void(); // 5 (outer exit)

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("switch inside nested loop multi-level break");
    assert_structured_spirv_invariants("loop_nested_switch_break", &spv);
}

#[test]
fn loop_rejects_irreducible_and_complex_non_dominated_exit() {
    // 1. Simple irreducible 2-entry loop now normalizes, compiles, and passes spirv-val.
    {
        let mut cs = SynthCs::new(4);
        let tid = cs.thread_id();
        let c = cs.cmp(tid, cs.c0, 32);
        cs.br_cond(c, 1, 2);
        cs.br_cond(c, 2, 3);
        cs.br_cond(c, 1, 3);
        cs.ret_void();
        let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
            .expect("2-entry irreducible loop must normalize");
        assert_structured_spirv_invariants("loop_irred_2_entry", &spv);
        assert_phi_predecessors_complete("loop_irred_2_entry", &spv);
    }

    // 2. Non-dominated non-leaf exit (cannot be cloned) fails closed.
    {
        let mut cs = SynthCs::new(6);
        let tid = cs.thread_id();
        let c = cs.cmp(tid, cs.c0, 32);
        cs.br_cond(c, 1, 3); // 0 -> {1, 3}
        cs.br_cond(c, 2, 3); // 1 -> {2, 3}
        cs.br_cond(c, 1, 4); // 2 -> {1, 4}
        cs.br_cond(c, 5, 5); // 3: non-leaf (BrCond)
        cs.ret_void(); // 4
        cs.ret_void(); // 5
        assert!(matches!(
            compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None),
            Err(ShaderBridgeError::UnsupportedDxil(
                "loop without structured exit in DXIL"
            ))
        ));
    }

    // 3. Over-cap loop exits (> MAX_LOOP_EXITS = 64) fails closed.
    {
        let n_exits: u64 = 65;
        let num_blocks = 1 + n_exits + n_exits;
        let mut cs = SynthCs::new(num_blocks);
        let tid = cs.thread_id();
        let c = cs.cmp(tid, cs.c0, 32);
        cs.br(1); // 0 -> 1
        for i in 0..n_exits {
            let hdr = 1 + i;
            let exit_bb = 1 + n_exits + i;
            let next_hdr = if i + 1 < n_exits { 1 + i + 1 } else { 1 };
            cs.br_cond(c, next_hdr, exit_bb);
            let _ = hdr;
        }
        for _ in 0..n_exits {
            cs.ret_void();
        }
        assert!(matches!(
            compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None),
            Err(ShaderBridgeError::UnsupportedDxil(
                "loop without structured exit in DXIL"
            ))
        ));
    }
}

/// Shared Vulkan 1.3 compute E2E runner (8 lanes, 1 RW UAV at `u0`, zero validation errors).
fn run_vk_uav8_e2e(name: &str, cs_dxbc: &[u8], expected: [u32; 8]) {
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
    let spv = compile_dxil_to_spirv(cs_dxbc, ShaderStage::Compute, Some(&nyrs_meta))
        .unwrap_or_else(|e| panic!("compile {name}: {e:?}"));
    let blocks = assert_structured_spirv_invariants(name, &spv);
    assert!(
        blocks.iter().all(|b| b.terminator != OP_UNREACHABLE),
        "{name}: E2E shader must not emit OpUnreachable blocks"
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

        let default_hp = D3D12_HEAP_PROPERTIES {
            ty: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let readback_hp = D3D12_HEAP_PROPERTIES {
            ty: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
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

        assert_eq!(got, expected, "readback mismatch for {name}");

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
    println!("{name} PASS: adapter={adapter_name} | validation_errors={errs}");
    assert_eq!(errs, 0, "expected 0 Vulkan validation errors, got {errs}");
}

/// Build an SM 6.0 compute shader with `u0` RawBuffer UAV and 8-lane `switch` + fallthrough.
fn build_switch_and_fallthrough_vk_dxbc() -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.enter_subblock(8, 4);
    bw.enter_subblock(17, 4);
    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(7, &[8]); // 2: i8
    bw.unabbrev(7, &[1]); // 3: i1
    let ty_handle = 4;
    bw.unabbrev(18, &[1, 0]);
    bw.unabbrev(21, &[0, 0]); // 5: void()
    bw.unabbrev(21, &[0, 1, 1, 1]); // 6: tid
    bw.unabbrev(21, &[0, 4, 1, 2, 1, 1, 3]); // 7: createHandle
    bw.unabbrev(21, &[0, 0, 1, 4, 1, 1, 1, 1, 1, 1, 1, 2]); // 8: rawBufferStore.i32
    bw.end_block();

    bw.unabbrev(8, &[5, 0, 0, 0]); // 0: main
    bw.unabbrev(8, &[6, 0, 1, 0]); // 1: tid
    bw.unabbrev(8, &[7, 0, 1, 0]); // 2: createHandle
    bw.unabbrev(8, &[8, 0, 1, 0]); // 3: rawBufferStore

    bw.enter_subblock(11, 4);
    let mut nc = 4u64;
    let mut push_c = |bw: &mut BitWriter, v: i64| -> u64 {
        let id = nc;
        nc += 1;
        bw.unabbrev(4, &[encode_sign_rotated(v)]);
        id
    };
    bw.unabbrev(1, &[1]);
    let c0 = push_c(&mut bw, 0);
    let c1 = push_c(&mut bw, 1);
    let c2 = push_c(&mut bw, 2);
    let c3 = push_c(&mut bw, 3);
    let c4 = push_c(&mut bw, 4);
    let c5 = push_c(&mut bw, 5);
    let c6 = push_c(&mut bw, 6);
    let c10 = push_c(&mut bw, 10);
    let c11 = push_c(&mut bw, 11);
    let c20 = push_c(&mut bw, 20);
    let c30 = push_c(&mut bw, 30);
    let c40 = push_c(&mut bw, 40);
    let c99 = push_c(&mut bw, 99);
    let c_op_ch = push_c(&mut bw, 57);
    let c_op_tid = push_c(&mut bw, 93);
    let c_op_st = push_c(&mut bw, 140);
    bw.unabbrev(1, &[2]);
    let c_i8_uav = push_c(&mut bw, 1);
    let c_i8_mask = push_c(&mut bw, 1);
    bw.unabbrev(1, &[3]);
    let c_i1_false = push_c(&mut bw, 0);
    drop(push_c);
    bw.unabbrev(1, &[1]);
    let c_undef = nc;
    nc += 1;
    bw.unabbrev(3, &[]);
    bw.end_block();

    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[0], "main");
    bw.unabbrev_str(1, &[1], "dx.op.threadId.i32");
    bw.unabbrev_str(1, &[2], "dx.op.createHandle");
    bw.unabbrev_str(1, &[3], "dx.op.rawBufferStore.i32");
    bw.end_block();

    bw.enter_subblock(15, 4);
    bw.unabbrev_str(1, &[], "u0");
    bw.unabbrev(2, &[1, c0]);
    bw.unabbrev(2, &[1, c1]);
    bw.unabbrev(2, &[1, c4]);
    bw.unabbrev(2, &[1, c10]);
    bw.unabbrev(2, &[1, c11]);
    bw.unabbrev(3, &[2, 0, 1, 2, 2, 3, 6]);
    bw.unabbrev(3, &[7]);
    bw.unabbrev(3, &[0, 8, 0, 0]);
    bw.unabbrev(3, &[3, 3, 3]);
    bw.unabbrev(3, &[4, 10]);
    bw.unabbrev(3, &[0, 0, 0, 0, 11]);
    bw.unabbrev_str(4, &[], "dx.resources");
    bw.unabbrev(10, &[8]);
    bw.unabbrev_str(4, &[], "dx.entryPoints");
    bw.unabbrev(10, &[11]);
    bw.end_block();

    // 7 blocks:
    //   0: switch(tid):
    //        0       -> 1 (unique: +10) -> 6
    //        1, 2    -> 2 (dup target: +20) -> 6
    //        3       -> 3 (linear fallthrough -> 4!)
    //        4       -> 4 (phi(tid, 3) + 30) -> 6
    //        5       -> 5 (cond fallthrough: if odd -> 4 else -> 6 with 40)
    //        6       -> 4 (cond target sharing 4!)
    //        default -> 6 (99)
    // Wait: let's make lane 5 conditional fallthrough to 4, lane 6 non-fallthrough, lane 7 default!
    // Actually:
    //   case 0 -> 1: 10 -> 6
    //   case 1, 2 -> 2: 20 -> 6
    //   case 3 -> 3: v3 = 30 -> falls through to 4!
    //   case 4 -> 4: p4 = phi [0: 11, 3: v3, 5: 40]; out = p4 + 1 -> 6
    //   case 5, 6 -> 5: if (tid == 5) -> 4 else -> 6 (with 40)
    //   default -> 6 (99)
    // Expected:
    //   lane 0: 10
    //   lane 1: 20
    //   lane 2: 20
    //   lane 3: 30 + 1 = 31
    //   lane 4: 11 + 1 = 12
    //   lane 5: 40 + 1 = 41
    //   lane 6: 40
    //   lane 7: 99
    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[7]);
    let mut nv = nc;
    let rel = |t: u64, c: u64| c - t;

    let tid = nv;
    bw.unabbrev(34, &[0, 0, rel(1, nv), rel(c_op_tid, nv), rel(c0, nv)]);
    nv += 1;
    let h_uav = nv;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(2, nv),
            rel(c_op_ch, nv),
            rel(c_i8_uav, nv),
            rel(c0, nv),
            rel(c0, nv),
            rel(c_i1_false, nv),
        ],
    );
    nv += 1;
    emit_switch_rec(
        &mut bw,
        nv,
        1,
        tid,
        6,
        &[
            (c0, 1),
            (c1, 2),
            (c2, 2),
            (c3, 3),
            (c4, 4),
            (c5, 5),
            (c6, 5),
        ],
    );

    // BB 1: unique case 0 -> 10
    bw.unabbrev(11, &[6]);
    // BB 2: dup case 1,2 -> 20
    bw.unabbrev(11, &[6]);
    // BB 3: linear fallthrough -> 4 (supplies c30)
    bw.unabbrev(11, &[4]);
    // BB 5: wait — blocks are emitted sequentially: BB 3 -> BB 4 -> BB 5 -> BB 6!
    // Emit BB 4 first:
    //   p4 = phi [0: c11, 3: c30, 5: c40]
    //   v4 = p4 + 1
    //   br 6
    let p4 = nv;
    bw.phi(1, nv, &[(c11, 0), (c30, 3), (c40, 5)]);
    nv += 1;
    let v4 = nv;
    bw.unabbrev(2, &[rel(p4, nv), rel(c1, nv), 0]);
    nv += 1;
    bw.unabbrev(11, &[6]);

    // BB 5: if tid == 5 -> 4 else -> 6 (with c40)
    let is_5 = nv;
    bw.unabbrev(28, &[rel(tid, nv), rel(c5, nv), 32]);
    nv += 1;
    bw.unabbrev(11, &[4, 6, rel(is_5, nv)]);

    // BB 6: merge + rawBufferStore(h_uav, tid * 4, 0, res, ...)
    let res = nv;
    bw.phi(1, nv, &[(c99, 0), (c10, 1), (c20, 2), (v4, 4), (c40, 5)]);
    nv += 1;
    let off = nv;
    bw.unabbrev(2, &[rel(tid, nv), rel(c2, nv), 7]); // tid << 2
    nv += 1;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(3, nv),
            rel(c_op_st, nv),
            rel(h_uav, nv),
            rel(off, nv),
            rel(c0, nv),
            rel(res, nv),
            rel(c_undef, nv),
            rel(c_undef, nv),
            rel(c_undef, nv),
            rel(c_i8_mask, nv),
        ],
    );
    let _ = ty_handle;
    bw.unabbrev(10, &[]);
    bw.end_block();
    bw.end_block();
    build_dxbc_container(&[(b"DXIL", &build_dxil_chunk(5, 6, 0, &bw.finish()))])
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD"]
fn cfg_switch_and_fallthrough_vk_e2e() {
    let dxbc = build_switch_and_fallthrough_vk_dxbc();
    run_vk_uav8_e2e(
        "cfg_switch_and_fallthrough_vk_e2e",
        &dxbc,
        [10, 20, 20, 31, 12, 41, 40, 99],
    );
}

/// Build an SM 6.0 compute shader exercising a 3-exit loop (early return with
/// non-dominating inner-loop OpPhi, mid-loop break into post-loop add, normal
/// completion) plus a nested inner loop performing a direct multi-level break.
fn build_multi_exit_nested_loop_vk_dxbc() -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.enter_subblock(8, 4);
    bw.enter_subblock(17, 4);
    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(7, &[8]); // 2: i8
    bw.unabbrev(7, &[1]); // 3: i1
    bw.unabbrev(18, &[1, 0]); // 4: handle
    bw.unabbrev(21, &[0, 0]); // 5: void()
    bw.unabbrev(21, &[0, 1, 1, 1]); // 6: tid
    bw.unabbrev(21, &[0, 4, 1, 2, 1, 1, 3]); // 7: createHandle
    bw.unabbrev(21, &[0, 0, 1, 4, 1, 1, 1, 1, 1, 1, 1, 2]); // 8: rawBufferStore.i32
    bw.end_block();

    bw.unabbrev(8, &[5, 0, 0, 0]);
    bw.unabbrev(8, &[6, 0, 1, 0]);
    bw.unabbrev(8, &[7, 0, 1, 0]);
    bw.unabbrev(8, &[8, 0, 1, 0]);

    bw.enter_subblock(11, 4);
    let mut nc = 4u64;
    let mut push_c = |bw: &mut BitWriter, v: i64| -> u64 {
        let id = nc;
        nc += 1;
        bw.unabbrev(4, &[encode_sign_rotated(v)]);
        id
    };
    bw.unabbrev(1, &[1]);
    let c0 = push_c(&mut bw, 0);
    let c1 = push_c(&mut bw, 1);
    let c2 = push_c(&mut bw, 2);
    let c3 = push_c(&mut bw, 3);
    let c4 = push_c(&mut bw, 4);
    let c5 = push_c(&mut bw, 5);
    let c6 = push_c(&mut bw, 6);
    let c10 = push_c(&mut bw, 10);
    let c11 = push_c(&mut bw, 11);
    let c100 = push_c(&mut bw, 100);
    let c200 = push_c(&mut bw, 200);
    let c300 = push_c(&mut bw, 300);
    let c400 = push_c(&mut bw, 400);
    let c_op_ch = push_c(&mut bw, 57);
    let c_op_tid = push_c(&mut bw, 93);
    let c_op_st = push_c(&mut bw, 140);
    bw.unabbrev(1, &[2]);
    let c_i8_uav = push_c(&mut bw, 1);
    let c_i8_mask = push_c(&mut bw, 1);
    bw.unabbrev(1, &[3]);
    let c_i1_false = push_c(&mut bw, 0);
    drop(push_c);
    bw.unabbrev(1, &[1]);
    let c_undef = nc;
    nc += 1;
    bw.unabbrev(3, &[]);
    bw.end_block();

    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[0], "main");
    bw.unabbrev_str(1, &[1], "dx.op.threadId.i32");
    bw.unabbrev_str(1, &[2], "dx.op.createHandle");
    bw.unabbrev_str(1, &[3], "dx.op.rawBufferStore.i32");
    bw.end_block();

    bw.enter_subblock(15, 4);
    bw.unabbrev_str(1, &[], "u0");
    bw.unabbrev(2, &[1, c0]);
    bw.unabbrev(2, &[1, c1]);
    bw.unabbrev(2, &[1, c4]);
    bw.unabbrev(2, &[1, c10]);
    bw.unabbrev(2, &[1, c11]);
    bw.unabbrev(3, &[2, 0, 1, 2, 2, 3, 6]);
    bw.unabbrev(3, &[7]);
    bw.unabbrev(3, &[0, 8, 0, 0]);
    bw.unabbrev(3, &[3, 3, 3]);
    bw.unabbrev(3, &[4, 10]);
    bw.unabbrev(3, &[0, 0, 0, 0, 11]);
    bw.unabbrev_str(4, &[], "dx.resources");
    bw.unabbrev(10, &[8]);
    bw.unabbrev_str(4, &[], "dx.entryPoints");
    bw.unabbrev(10, &[11]);
    bw.end_block();

    // CFG (10 blocks):
    //   0: tid, h_uav, off; if tid < 5 -> 1 (3-exit loop) else -> 7 (nested multilevel break)
    //   1 (outer 3-exit loop): i = phi [0: 0, 3: i_next]; acc = phi [0: 0, 3: acc_next]
    //      if tid == 0 -> 4 (exit 0: store 100+tid; ret)
    //      else -> 2
    //   2: inner_v = tid * 2 + i; if tid == 1 && i == 1 -> 5 (exit 1: store 200+inner_v; ret)
    //      else -> 3
    //   3: i_next = i + 1; acc_next = acc + inner_v; if i_next < 3 -> 1 else -> 6 (exit 2: store 300+acc_next; ret)
    //   4: store 100; ret
    //   5: store 200 + phi_5; ret
    //   6: store 300 + phi_6; ret
    //   7 (outer loop): k = phi [0: 0, 9: k1]; if k >= 3 -> 9b? Let's keep 10 blocks:
    //      0 -> {1, 7}
    //      1 -> {2, 4}   (exit 0: tid == 0 -> 100)
    //      2 -> {3, 5}   (exit 1: tid == 1 -> 200 + inner_v; tid == 2 & i==1 -> 200 + inner_v)
    //      3 -> {1, 6}   (exit 2: i_next == 3 -> 300 + acc_next)
    //      4: store 100, ret
    //      5: store 200 + p5, ret
    //      6: store 300 + p6, ret
    //      7 (outer hdr): k = phi [0: 0, 8: k1]; br 8
    //      8 (inner hdr): if tid == 6 -> 9 (direct multi-level break to outer exit 9!) else -> 9? Wait:
    //         need loop backedge on 8!
    //         8: j = phi [7: 0, 8: j1]; j1 = j+1; if tid == 5 && j==1 -> 9 (multi-level break!); else if j < 2 -> 8 else -> 9
    //   Actually cleaner: 10 blocks:
    //      7 (outer): k = phi [0: 0, 9: k1]; br 8
    //      8 (inner): if tid == 5 -> 10 (direct multi-level break out of 7!); else -> 9
    //      9 (outer latch): k1 = k + 1; if k1 < tid - 4 -> 7 else -> 10
    //     10: store 400 + k, ret!
    // Wait: let's compute expected for all 8 lanes:
    //   lane 0: exits at bb1 -> 100
    //   lane 1: i=0 -> inner_v=2, exits at bb2 (if tid==1) -> 200 + 2 = 202
    //   lane 2: i=0 (iv=4), i=1 (iv=5 -> exits bb2 if tid==2 && i==1!) -> 200 + 5 = 205
    //   lane 3: i=0 (iv=6), i=1 (iv=7), i=2 (iv=8), acc=21 -> exits bb3 -> 321
    //   lane 4: i=0 (iv=8), i=1 (iv=9), i=2 (iv=10), acc=27 -> exits bb3 -> 327
    //   lane 5: outer k=0 -> inner breaks straight out to 10! -> 400 + 0 = 400
    //   lane 6: outer k=0 (k1=1 < 2 -> loop!), k=1 (k1=2 >= 2 -> exit!) -> 400 + 2 = 402
    //   lane 7: outer k=0 (1<3), k=1 (2<3), k=2 (3>=3 -> exit!) -> 400 + 3 = 403
    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[13]);
    let mut nv = nc;
    let rel = |t: u64, c: u64| c - t;

    let emit_store = |bw: &mut BitWriter, nv: &mut u64, h: u64, off: u64, val: u64| {
        bw.unabbrev(
            34,
            &[
                0,
                0,
                rel(3, *nv),
                rel(c_op_st, *nv),
                rel(h, *nv),
                rel(off, *nv),
                rel(c0, *nv),
                rel(val, *nv),
                rel(c_undef, *nv),
                rel(c_undef, *nv),
                rel(c_undef, *nv),
                rel(c_i8_mask, *nv),
            ],
        );
        // void call does not increment nv
    };

    // BB 0
    let tid = nv;
    bw.unabbrev(34, &[0, 0, rel(1, nv), rel(c_op_tid, nv), rel(c0, nv)]);
    nv += 1;
    let h_uav = nv;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(2, nv),
            rel(c_op_ch, nv),
            rel(c_i8_uav, nv),
            rel(c0, nv),
            rel(c0, nv),
            rel(c_i1_false, nv),
        ],
    );
    nv += 1;
    let off = nv;
    bw.unabbrev(2, &[rel(tid, nv), rel(c2, nv), 7]); // tid << 2
    nv += 1;
    let lt5 = nv;
    bw.unabbrev(28, &[rel(tid, nv), rel(c5, nv), 36]); // ult 5
    nv += 1;
    bw.unabbrev(11, &[1, 7, rel(lt5, nv)]);

    // BB 1: loop hdr (3-exit loop)
    let i_phi = nv;
    //   bb1: i_phi, acc_phi, is0 (3 IDs)
    //   bb2: tid2, iv, is1, is2, i_is1, t2_i1, ex1 (7 IDs)
    //   bb3: i_next (+10), acc_next (+11)
    let i_next_id = i_phi + 10;
    let acc_next_id = i_phi + 11;
    bw.phi(1, nv, &[(c0, 0), (i_next_id, 3)]);
    nv += 1;
    let acc_phi = nv;
    bw.phi(1, nv, &[(c0, 0), (acc_next_id, 3)]);
    nv += 1;
    let is0 = nv;
    bw.unabbrev(28, &[rel(tid, nv), rel(c0, nv), 32]);
    nv += 1;
    bw.unabbrev(11, &[4, 2, rel(is0, nv)]);

    // BB 2
    let tid2 = nv;
    bw.unabbrev(2, &[rel(tid, nv), rel(c1, nv), 7]); // tid * 2
    nv += 1;
    let iv = nv;
    bw.unabbrev(2, &[rel(tid2, nv), rel(i_phi, nv), 0]); // tid*2 + i
    nv += 1;
    let is1 = nv;
    bw.unabbrev(28, &[rel(tid, nv), rel(c1, nv), 32]);
    nv += 1;
    let is2 = nv;
    bw.unabbrev(28, &[rel(tid, nv), rel(c2, nv), 32]);
    nv += 1;
    let i_is1 = nv;
    bw.unabbrev(28, &[rel(i_phi, nv), rel(c1, nv), 32]);
    nv += 1;
    let t2_i1 = nv;
    bw.unabbrev(2, &[rel(is2, nv), rel(i_is1, nv), 10]); // AND
    nv += 1;
    let ex1 = nv;
    bw.unabbrev(2, &[rel(is1, nv), rel(t2_i1, nv), 11]); // OR
    nv += 1;
    bw.unabbrev(11, &[5, 3, rel(ex1, nv)]);

    // BB 3
    let i_next = nv;
    assert_eq!(i_next, i_next_id);
    bw.unabbrev(2, &[rel(i_phi, nv), rel(c1, nv), 0]);
    nv += 1;
    let acc_next = nv;
    assert_eq!(acc_next, acc_next_id);
    bw.unabbrev(2, &[rel(acc_phi, nv), rel(iv, nv), 0]);
    nv += 1;
    let i_lt3 = nv;
    bw.unabbrev(28, &[rel(i_next, nv), rel(c3, nv), 36]);
    nv += 1;
    bw.unabbrev(11, &[1, 6, rel(i_lt3, nv)]);

    // BB 4 (exit 0: lane 0 -> 100)
    emit_store(&mut bw, &mut nv, h_uav, off, c100);
    bw.unabbrev(11, &[12]);

    // BB 5 (exit 1: lane 1 -> 202, lane 2 -> 205)
    let p5 = nv;
    bw.phi(1, nv, &[(iv, 2)]);
    nv += 1;
    let v5 = nv;
    bw.unabbrev(2, &[rel(p5, nv), rel(c200, nv), 0]);
    nv += 1;
    emit_store(&mut bw, &mut nv, h_uav, off, v5);
    bw.unabbrev(11, &[12]);

    // BB 6 (exit 2: lane 3 -> 321, lane 4 -> 327)
    let p6 = nv;
    bw.phi(1, nv, &[(acc_next, 3)]);
    nv += 1;
    let v6 = nv;
    bw.unabbrev(2, &[rel(p6, nv), rel(c300, nv), 0]);
    nv += 1;
    emit_store(&mut bw, &mut nv, h_uav, off, v6);
    bw.unabbrev(11, &[12]);

    // BB 7 (outer loop hdr for lanes 5..7)
    //   bb7: k_phi, br 8
    //   bb8 (inner loop hdr): j_phi, is5, br_cond (lane 5 -> direct multi-level break to 11!)
    //   bb9 (inner latch): j1, j_lt2, br_cond -> 8 | 10
    //   bb10 (outer latch): k1, lim, k_lt, br_cond -> 7 | 11
    let k_phi = nv;
    let k1_id = k_phi + 5; // bb8: j_phi, is5; bb9: j1, j_lt2; bb10: k1
    bw.phi(1, nv, &[(c0, 0), (k1_id, 10)]);
    nv += 1;
    bw.unabbrev(11, &[8]);

    // BB 8 (inner loop hdr: genuine nested inner loop with direct outer exit to 11 on lane 5)
    let j_phi = nv;
    let j1_id = j_phi + 2; // bb8: is5; bb9: j1
    bw.phi(1, nv, &[(c0, 7), (j1_id, 9)]);
    nv += 1;
    let is5 = nv;
    bw.unabbrev(28, &[rel(tid, nv), rel(c5, nv), 32]);
    nv += 1;
    bw.unabbrev(11, &[11, 9, rel(is5, nv)]);

    // BB 9 (inner loop body/latch: run 2 inner iterations, then exit to outer latch 10)
    let j1 = nv;
    assert_eq!(j1, j1_id);
    bw.unabbrev(2, &[rel(j_phi, nv), rel(c1, nv), 0]);
    nv += 1;
    let j_lt2 = nv;
    bw.unabbrev(28, &[rel(j1, nv), rel(c2, nv), 36]);
    nv += 1;
    bw.unabbrev(11, &[8, 10, rel(j_lt2, nv)]);

    // BB 10 (outer latch: k1 = k + 1; if k1 < tid - 4 -> 7 else -> 11)
    let k1 = nv;
    assert_eq!(k1, k1_id);
    bw.unabbrev(2, &[rel(k_phi, nv), rel(c1, nv), 0]);
    nv += 1;
    let lim = nv;
    bw.unabbrev(2, &[rel(tid, nv), rel(c4, nv), 1]); // tid - 4
    nv += 1;
    let k_lt = nv;
    bw.unabbrev(28, &[rel(k1, nv), rel(lim, nv), 36]);
    nv += 1;
    bw.unabbrev(11, &[7, 11, rel(k_lt, nv)]);

    // BB 11 (outer exit: 400 + k)
    let p11 = nv;
    bw.phi(1, nv, &[(k_phi, 8), (k1, 10)]);
    nv += 1;
    let v11 = nv;
    bw.unabbrev(2, &[rel(p11, nv), rel(c400, nv), 0]);
    nv += 1;
    emit_store(&mut bw, &mut nv, h_uav, off, v11);
    bw.unabbrev(11, &[12]);

    // BB 12 (shared exit)
    bw.unabbrev(10, &[]);

    let _ = c6;
    bw.end_block();
    bw.end_block();
    build_dxbc_container(&[(b"DXIL", &build_dxil_chunk(5, 6, 0, &bw.finish()))])
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD"]
fn cfg_multi_exit_nested_loop_vk_e2e() {
    let dxbc = build_multi_exit_nested_loop_vk_dxbc();
    run_vk_uav8_e2e(
        "cfg_multi_exit_nested_loop_vk_e2e",
        &dxbc,
        [100, 202, 205, 321, 327, 400, 402, 403],
    );
}

fn assert_phi_predecessors_complete(name: &str, spv: &[u32]) {
    let mut preds_by_lbl: HashMap<u32, HashSet<u32>> = HashMap::new();
    let mut cur_lbl = 0u32;
    for inst in parse_spv(spv) {
        match inst.op {
            OP_LABEL => cur_lbl = inst.ops[0],
            OP_BRANCH => {
                preds_by_lbl.entry(inst.ops[0]).or_default().insert(cur_lbl);
            }
            OP_BRANCH_CONDITIONAL => {
                preds_by_lbl.entry(inst.ops[1]).or_default().insert(cur_lbl);
                preds_by_lbl.entry(inst.ops[2]).or_default().insert(cur_lbl);
            }
            _ => {}
        }
    }
    cur_lbl = 0;
    for inst in parse_spv(spv) {
        if inst.op == OP_LABEL {
            cur_lbl = inst.ops[0];
        } else if inst.op == OP_PHI {
            let expected = preds_by_lbl.get(&cur_lbl).cloned().unwrap_or_default();
            let got: HashSet<u32> = inst.ops[2..].chunks_exact(2).map(|p| p[1]).collect();
            assert_eq!(
                got, expected,
                "{name}: OpPhi in block %{cur_lbl} has mismatched predecessors: got={got:?}, expected={expected:?}"
            );
        }
    }
}

#[test]
fn switch_case_b_target_is_loop_header_with_latch_phi() {
    // 0 (switch_bb): switch(tid) { 0 -> 1(A), 1 -> 2(B), default -> 4(M) }
    // 1 (A): va = tid + 2; br 2(B)
    // 2 (B, loop hdr): p = phi [0: tid, 1: va, 3: v_latch]; br_cond (p < 8), 3(L), 4(M)
    // 3 (L, latch in region[1]): v_latch = p + 1; br 2(B)
    // 4 (M): ret
    let mut cs = SynthCs::new(5);
    let tid = cs.thread_id();
    cs.switch(cs.ty_i32, tid, 4, &[(cs.c0, 1), (cs.c1, 2)]);
    let va = cs.binop(tid, cs.c2, 0);
    cs.br(2); // 1 (A -> B)
    let p = cs.nv;
    let v_latch_id = p + 2; // bb2: p, cmp; bb3: v_latch
    cs.phi_i32(&[(tid, 0), (va, 1), (v_latch_id, 3)]);
    let lt8 = cs.cmp(p, cs.c8, 36);
    cs.br_cond(lt8, 3, 4); // 2 (B)
    let v_latch = cs.binop(p, cs.c1, 0);
    assert_eq!(v_latch, v_latch_id);
    cs.br(2); // 3 (L -> B backedge)
    cs.ret_void(); // 4 (M)

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("Case B target loop header with latch-fed phi");
    assert_structured_spirv_invariants("switch_case_b_loop_hdr_phi", &spv);
    assert_phi_predecessors_complete("switch_case_b_loop_hdr_phi", &spv);
}

#[test]
fn switch_case_b_multi_exit_with_outer_loop_header_boundary() {
    // Inner loop (2, 3) has 3 exits: 1 (outer loop header continue), 4 (E1), 5 (E2),
    // with E1 -> E2 fallthrough AND E1 -> 1 (backedge to outer header, overlapping D_2 target).
    let mut cs = SynthCs::new(6);
    let tid = cs.thread_id();
    let c1 = cs.cmp(tid, cs.c1, 32);
    let c2 = cs.cmp(tid, cs.c2, 32);
    cs.br(1); // 0
    // bb1: p1 = phi [0: tid, 2: tid, 4: v4]
    let p1 = cs.nv;
    let v4_id = p1 + 1; // bb2: no val; bb3: no val; bb4: v4
    cs.phi_i32(&[(tid, 0), (tid, 2), (v4_id, 4)]);
    cs.br(2); // 1 (outer header)
    cs.switch(cs.ty_i32, tid, 1, &[(cs.c0, 3), (cs.c1, 4), (cs.c2, 5)]); // 2 (inner header)
    cs.br_cond(c1, 2, 4); // 3 (inner latch or E1)
    let v4 = cs.binop(p1, cs.c1, 0);
    assert_eq!(v4, v4_id);
    cs.br_cond(c2, 5, 1); // 4 (E1 -> E2 or back to outer header 1!)
    cs.ret_void(); // 5 (E2)

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("Case B multi-exit dispatch with outer loop header target/boundary");
    assert_structured_spirv_invariants("switch_case_b_outer_hdr_boundary", &spv);
    assert_phi_predecessors_complete("switch_case_b_outer_hdr_boundary", &spv);
}

#[test]
fn switch_malformed_cond_rejected() {
    // 1. Relative cond encoding 0 (points to unallocated func_next_val).
    {
        let dxbc = build_switch_with_constants_dxbc(32, 1, &[], |bw, ty_i32, _, _, _, _| {
            bw.unabbrev(12, &[ty_i32, 0, 0]);
        });
        assert!(matches!(
            compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None),
            Err(ShaderBridgeError::Malformed(
                "DXIL switch condition value out of bounds"
            ))
        ));
    }
    // 2. Relative cond encoding > func_next_val.
    {
        let dxbc = build_switch_with_constants_dxbc(32, 1, &[], |bw, ty_i32, _, _, _, _| {
            bw.unabbrev(12, &[ty_i32, 999, 0]);
        });
        assert!(matches!(
            compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None),
            Err(ShaderBridgeError::Malformed(
                "DXIL switch condition value out of bounds"
            ))
        ));
    }
    // 3. Condition value type mismatch (`cond_ty = i32`, `cond` is `i1`).
    {
        let dxbc =
            build_switch_with_constants_dxbc(32, 1, &[], |bw, ty_i32, fn_tid, c93, _, mut nv| {
                let tid = nv;
                bw.unabbrev(34, &[0, 0, nv - fn_tid, nv - c93, nv - 2]);
                nv += 1;
                let is_zero = nv;
                bw.unabbrev(28, &[nv - tid, nv - 2, 32]); // i1
                nv += 1;
                emit_switch_rec(bw, nv, ty_i32, is_zero, 0, &[]);
            });
        assert!(matches!(
            compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None),
            Err(ShaderBridgeError::Malformed(
                "DXIL switch condition type mismatch"
            ))
        ));
    }
}

// ============================================================================
// Issue #235: Overlapping acyclic selection diamond normalization tests
// ============================================================================

#[test]
fn cfg_overlapping_diamond_shape1_short_circuit_or() {
    // if (c0 || c1) { T } else { M }
    // 0 -> {T=2, B=1}, 1 -> {T=2, M=3}, 2 -> 3, 3: ret
    let mut cs = SynthCs::new(4);
    let tid = cs.thread_id();
    let c0 = cs.cmp(tid, cs.c0, 32);
    let c1 = cs.cmp(tid, cs.c1, 32);
    cs.br_cond(c0, 2, 1); // BB 0 (H)
    let vb = cs.binop(tid, cs.c2, 0);
    cs.br_cond(c1, 2, 3); // BB 1 (B)
    let pt = cs.phi_i32(&[(tid, 0), (vb, 1)]);
    let vt = cs.binop(pt, cs.c1, 0);
    cs.br(3); // BB 2 (T)
    let _pm = cs.phi_i32(&[(vb, 1), (vt, 2)]);
    cs.ret_void(); // BB 3 (M)

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("Shape 1 short-circuit OR should compile");
    assert_structured_spirv_invariants("overlap_shape1_or", &spv);
    assert_phi_predecessors_complete("overlap_shape1_or", &spv);
}

#[test]
fn cfg_overlapping_diamond_shape2_nested_short_circuit() {
    // if (c0 || (c1 && c2)) { T } else { M }
    // 0 -> {T=3, B1=1}, 1 -> {B2=2, M=4}, 2 -> {M=4, T=3}, 3 -> 4, 4: ret
    let mut cs = SynthCs::new(5);
    let tid = cs.thread_id();
    let c0 = cs.cmp(tid, cs.c0, 32);
    let c1 = cs.cmp(tid, cs.c1, 32);
    let c2 = cs.cmp(tid, cs.c2, 32);
    cs.br_cond(c0, 3, 1); // BB 0 (H)
    let v1 = cs.binop(tid, cs.c1, 0);
    cs.br_cond(c1, 2, 4); // BB 1 (B1)
    let v2 = cs.binop(v1, cs.c2, 0);
    cs.br_cond(c2, 4, 3); // BB 2 (B2)
    let pt = cs.phi_i32(&[(tid, 0), (v2, 2)]);
    let vt = cs.binop(pt, cs.c3, 0);
    cs.br(4); // BB 3 (T)
    let _pm = cs.phi_i32(&[(v1, 1), (v2, 2), (vt, 3)]);
    cs.ret_void(); // BB 4 (M)

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("Shape 2 nested short-circuit should compile");
    assert_structured_spirv_invariants("overlap_shape2_nested", &spv);
    assert_phi_predecessors_complete("overlap_shape2_nested", &spv);
}

#[test]
fn cfg_overlapping_diamond_shape3_shared_tail_early_return() {
    // if-else with shared tail + early-return bypass:
    // 0 -> {Arm1=1, Arm2=3}, 1 -> S=2, 2 -> {T=4, Ret=5}, 3 -> T=4, 4 -> Ret=5, 5: ret
    let mut cs = SynthCs::new(6);
    let tid = cs.thread_id();
    let c0 = cs.cmp(tid, cs.c0, 32);
    let c1 = cs.cmp(tid, cs.c1, 32);
    cs.br_cond(c0, 1, 3); // BB 0 (H)
    let v1 = cs.binop(tid, cs.c2, 0);
    cs.br(2); // BB 1 (Arm1)
    let vs = cs.binop(v1, cs.c1, 0);
    cs.br_cond(c1, 4, 5); // BB 2 (S)
    let v2 = cs.binop(tid, cs.c3, 0);
    cs.br(4); // BB 3 (Arm2)
    let pt = cs.phi_i32(&[(vs, 2), (v2, 3)]);
    let vt = cs.binop(pt, cs.c4, 0);
    cs.br(5); // BB 4 (T)
    let _pm = cs.phi_i32(&[(vs, 2), (vt, 4)]);
    cs.ret_void(); // BB 5 (Ret)

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("Shape 3 shared-tail early-return bypass should compile");
    assert_structured_spirv_invariants("overlap_shape3_bypass", &spv);
    assert_phi_predecessors_complete("overlap_shape3_bypass", &spv);
}

#[test]
fn cfg_overlapping_diamond_in_loop_with_break_and_continue() {
    // Loop L (header BB 1, exit BB 8, continue BB 7):
    //   0 -> 1
    //   1 -> {H=2, LE=8}
    //   2 -> {T=5, B1=3}
    //   3 -> {B2=4, LE=8}  (structured break out of loop!)
    //   4 -> {T=5, M=6}    (overlapping exit to T!)
    //   5 -> {M=6, LC=7}   (structured continue inside T!)
    //   6 -> 7
    //   7 -> 1
    //   8: ret
    let mut cs = SynthCs::new(9);
    let tid = cs.thread_id();
    let c0 = cs.cmp(tid, cs.c0, 32);
    let c1 = cs.cmp(tid, cs.c1, 32);
    let c2 = cs.cmp(tid, cs.c2, 32);
    let c3 = cs.cmp(tid, cs.c3, 32);
    cs.br(1); // BB 0
    // BB 1 (loop header): i = phi [0, 0], [next_i, 7]
    let i_phi = cs.nv;
    let next_i_id = i_phi + 8; // bb1:i,done; bb2:0; bb3:v3; bb4:v4; bb5:pt,vt; bb6:pm; bb7:lc_val,next_i
    cs.phi_i32(&[(cs.c0, 0), (next_i_id, 7)]);
    let done = cs.cmp(i_phi, cs.c8, 36);
    cs.br_cond(done, 8, 2); // BB 1
    cs.br_cond(c0, 5, 3); // BB 2 (H)
    let v3 = cs.binop(i_phi, cs.c1, 0);
    cs.br_cond(c1, 4, 8); // BB 3 (B1 -> break LE=8)
    let v4 = cs.binop(v3, cs.c2, 0);
    cs.br_cond(c2, 5, 6); // BB 4 (B2 -> overlapping T=5 or M=6)
    let pt = cs.phi_i32(&[(i_phi, 2), (v4, 4)]);
    let vt = cs.binop(pt, cs.c3, 0);
    cs.br_cond(c3, 6, 7); // BB 5 (T -> M=6 or continue LC=7)
    let pm = cs.phi_i32(&[(v4, 4), (vt, 5)]);
    cs.br(7); // BB 6 (M)
    let lc_val = cs.phi_i32(&[(vt, 5), (pm, 6)]);
    let next_i = cs.binop(lc_val, cs.c1, 0);
    assert_eq!(next_i, next_i_id);
    cs.br(1); // BB 7 (LC)
    let _le_val = cs.phi_i32(&[(i_phi, 1), (v3, 3)]);
    cs.ret_void(); // BB 8 (LE)

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("overlapping diamond inside loop with break/continue should compile");
    assert_structured_spirv_invariants("overlap_in_loop_break_cont", &spv);
    assert_phi_predecessors_complete("overlap_in_loop_break_cont", &spv);
}

#[test]
fn cfg_overlapping_diamond_nested_two_joins_sink_first() {
    // Two overlapping joins where T reaches U (`T -> U`) and R reaches BOTH T and U:
    // 0 -> {1, 2}, 1 -> {T=3, M=5}, 2 -> {T=3, U=4}, 3 -> 4, 4 -> 5, 5: ret
    // Cutting T first without peeling U would create a cycle; sink-first must peel U then T.
    let mut cs = SynthCs::new(6);
    let tid = cs.thread_id();
    let c0 = cs.cmp(tid, cs.c0, 32);
    let c1 = cs.cmp(tid, cs.c1, 32);
    let c2 = cs.cmp(tid, cs.c2, 32);
    cs.br_cond(c0, 1, 2); // BB 0
    let v1 = cs.binop(tid, cs.c1, 0);
    cs.br_cond(c1, 3, 5); // BB 1
    let v2 = cs.binop(tid, cs.c2, 0);
    cs.br_cond(c2, 3, 4); // BB 2
    let pt = cs.phi_i32(&[(v1, 1), (v2, 2)]);
    let vt = cs.binop(pt, cs.c3, 0);
    cs.br(4); // BB 3 (T)
    let pu = cs.phi_i32(&[(v2, 2), (vt, 3)]);
    let vu = cs.binop(pu, cs.c4, 0);
    cs.br(5); // BB 4 (U)
    let _pm = cs.phi_i32(&[(v1, 1), (vu, 4)]);
    cs.ret_void(); // BB 5 (M)

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("nested two-join overlapping diamond (T -> U) should compile");
    assert_structured_spirv_invariants("overlap_nested_two_joins", &spv);
    assert_phi_predecessors_complete("overlap_nested_two_joins", &spv);
}

#[test]
fn cfg_overlapping_diamond_with_i1_and_i32_phis() {
    // Shape 1 with i1 and i32 phis across T and M.
    let mut cs = SynthCs::new(4);
    let tid = cs.thread_id();
    let c0 = cs.cmp(tid, cs.c0, 32);
    let c1 = cs.cmp(tid, cs.c1, 32);
    let c2 = cs.cmp(tid, cs.c2, 32);
    cs.br_cond(c0, 2, 1); // BB 0
    let vb = cs.binop(tid, cs.c2, 0);
    cs.br_cond(c1, 2, 3); // BB 1
    let p_bool = cs.phi_i1(&[(c0, 0), (c2, 1)]);
    let p_i32 = cs.phi_i32(&[(tid, 0), (vb, 1)]);
    let vt = cs.binop(p_i32, cs.c1, 0);
    cs.br(3); // BB 2 (T)
    let _m_bool = cs.phi_i1(&[(c1, 1), (p_bool, 2)]);
    let _m_i32 = cs.phi_i32(&[(vb, 1), (vt, 2)]);
    cs.ret_void(); // BB 3 (M)

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("overlapping diamond with i1+i32 phis should compile");
    assert_structured_spirv_invariants("overlap_i1_i32_phis", &spv);
    assert_phi_predecessors_complete("overlap_i1_i32_phis", &spv);
}

#[test]
fn cfg_overlapping_diamond_three_way_exit_dispatch() {
    // Three-target pre_merge dispatch (`exits = [E1, T, M]`) where E1 and T are
    // disjoint branches both converging to M = ipdom[0]:
    //   0 -> {1, 2}, 1 -> {T=3, E1=4}, 2 -> {T=3, M=5}, 3 -> 5, 4 -> 5, 5: ret
    let mut cs = SynthCs::new(6);
    let tid = cs.thread_id();
    let c0 = cs.cmp(tid, cs.c0, 32);
    let c1 = cs.cmp(tid, cs.c1, 32);
    let c2 = cs.cmp(tid, cs.c2, 32);
    cs.br_cond(c0, 1, 2); // BB 0 (H)
    let v1 = cs.binop(tid, cs.c1, 0);
    cs.br_cond(c1, 3, 4); // BB 1
    let v2 = cs.binop(tid, cs.c2, 0);
    cs.br_cond(c2, 3, 5); // BB 2
    let pt = cs.phi_i32(&[(v1, 1), (v2, 2)]);
    let vt = cs.binop(pt, cs.c3, 0);
    cs.br(5); // BB 3 (T)
    let ve = cs.binop(v1, cs.c4, 0);
    cs.br(5); // BB 4 (E1)
    let _pm = cs.phi_i32(&[(v2, 2), (vt, 3), (ve, 4)]);
    cs.ret_void(); // BB 5 (M)

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("three-way overlapping diamond dispatch should compile");
    assert_structured_spirv_invariants("overlap_three_way_dispatch", &spv);
    assert_phi_predecessors_complete("overlap_three_way_dispatch", &spv);
}

#[test]
fn cfg_overlapping_diamond_target_is_loop_header_with_latch_phi() {
    // Shape 1 where the shared join T (BB 2) is itself an inner loop header
    // whose OpPhi receives both entry edges from R (BB 0, BB 1) and a backedge
    // from its own latch (BB 3):
    //   0 -> {T=2, B=1}, 1 -> {T=2, M=4}, 2 -> {L=3, M=4}, 3 -> 2, 4: ret
    let mut cs = SynthCs::new(5);
    let tid = cs.thread_id();
    let c0 = cs.cmp(tid, cs.c0, 32);
    let c1 = cs.cmp(tid, cs.c1, 32);
    cs.br_cond(c0, 2, 1); // BB 0 (H)
    let vb = cs.binop(tid, cs.c2, 0);
    cs.br_cond(c1, 2, 4); // BB 1 (B)
    let p_hdr = cs.nv;
    let v_latch_id = p_hdr + 2; // bb2: p_hdr, cmp; bb3: v_latch
    cs.phi_i32(&[(tid, 0), (vb, 1), (v_latch_id, 3)]);
    let lt8 = cs.cmp(p_hdr, cs.c8, 36);
    cs.br_cond(lt8, 3, 4); // BB 2 (T = loop header)
    let v_latch = cs.binop(p_hdr, cs.c1, 0);
    assert_eq!(v_latch, v_latch_id);
    cs.br(2); // BB 3 (L -> backedge to T=2)
    let _pm = cs.phi_i32(&[(vb, 1), (p_hdr, 2)]);
    cs.ret_void(); // BB 4 (M)

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("overlapping diamond targeting loop header with latch phi should compile");
    assert_structured_spirv_invariants("overlap_target_loop_hdr", &spv);
    assert_phi_predecessors_complete("overlap_target_loop_hdr", &spv);
}

/// Build an SM 6.0 compute shader exercising all 3 overlapping acyclic selection
/// diamond shapes sequentially over the full 8-row truth table `(c0, c1, c2)`
/// derived from bits 0..2 of `tid`, packing `(r1 | (r2 << 8) | (r3 << 16))` to `u0[tid]`.
fn build_overlapping_diamonds_vk_dxbc() -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.enter_subblock(8, 4);
    bw.enter_subblock(17, 4);
    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(7, &[8]); // 2: i8
    bw.unabbrev(7, &[1]); // 3: i1
    bw.unabbrev(18, &[1, 0]); // 4: handle
    bw.unabbrev(21, &[0, 0]); // 5: void()
    bw.unabbrev(21, &[0, 1, 1, 1]); // 6: tid
    bw.unabbrev(21, &[0, 4, 1, 2, 1, 1, 3]); // 7: createHandle
    bw.unabbrev(21, &[0, 0, 1, 4, 1, 1, 1, 1, 1, 1, 1, 2]); // 8: rawBufferStore.i32
    bw.end_block();

    bw.unabbrev(8, &[5, 0, 0, 0]);
    bw.unabbrev(8, &[6, 0, 1, 0]);
    bw.unabbrev(8, &[7, 0, 1, 0]);
    bw.unabbrev(8, &[8, 0, 1, 0]);

    // Constants
    bw.enter_subblock(11, 4);
    bw.unabbrev(1, &[1]); // i32
    let mut nc = 4u64;
    let mut ci32 = |bw: &mut BitWriter, v: i64| {
        let id = nc;
        bw.unabbrev(4, &[encode_sign_rotated(v)]);
        nc += 1;
        id
    };
    let c0 = ci32(&mut bw, 0);
    let c1 = ci32(&mut bw, 1);
    let c2 = ci32(&mut bw, 2);
    let c3 = ci32(&mut bw, 3);
    let c4 = ci32(&mut bw, 4);
    let c5 = ci32(&mut bw, 5);
    let c6 = ci32(&mut bw, 6);
    let c8 = ci32(&mut bw, 8);
    let c10 = ci32(&mut bw, 10);
    let c16 = ci32(&mut bw, 16);
    let c20 = ci32(&mut bw, 20);
    let c30 = ci32(&mut bw, 30);
    let c40 = ci32(&mut bw, 40);
    let c50 = ci32(&mut bw, 50);
    let c60 = ci32(&mut bw, 60);
    let c_op_tid = ci32(&mut bw, 93);
    let c_op_ch = ci32(&mut bw, 57);
    let c_op_st = ci32(&mut bw, 140);
    let c_undef = nc;
    bw.unabbrev(3, &[]);
    nc += 1;
    bw.unabbrev(1, &[2]); // i8
    let c_i8_uav = nc;
    bw.unabbrev(4, &[encode_sign_rotated(1)]);
    nc += 1;
    let c_i8_mask = nc;
    bw.unabbrev(4, &[encode_sign_rotated(1)]);
    nc += 1;
    bw.unabbrev(1, &[3]); // i1
    let c_i1_false = nc;
    bw.unabbrev(4, &[encode_sign_rotated(0)]);
    nc += 1;
    bw.end_block();

    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[0], "main");
    bw.unabbrev_str(1, &[1], "dx.op.threadId.i32");
    bw.unabbrev_str(1, &[2], "dx.op.createHandle");
    bw.unabbrev_str(1, &[3], "dx.op.rawBufferStore.i32");
    bw.end_block();

    // 16 blocks:
    //   BB 0: entry + Shape 1 H (0 -> {T1=2, B1=1})
    //   BB 1: Shape 1 B (1 -> {T1=2, M1=3})
    //   BB 2: Shape 1 T (2 -> M1=3)
    //   BB 3: M1 / Shape 2 H (3 -> {T2=6, B2a=4})
    //   BB 4: Shape 2 B1 (4 -> {B2b=5, M2=7})
    //   BB 5: Shape 2 B2 (5 -> {M2=7, T2=6})
    //   BB 6: Shape 2 T (6 -> M2=7)
    //   BB 7: M2 / Shape 3 H (7 -> {Arm1=8, Arm2=10})
    //   BB 8: Shape 3 Arm1 (8 -> S3=9)
    //   BB 9: Shape 3 S (9 -> {T3=11, M3=12})
    //   BB 10: Shape 3 Arm2 (10 -> T3=11)
    //   BB 11: Shape 3 T (11 -> M3=12)
    //   BB 12: M3 + pack + rawBufferStore + ret
    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[13]);
    let mut nv = nc;
    let rel = |t: u64, c: u64| c - t;

    // BB 0: tid, h_uav, c0, c1, c2, br c0, 2, 1
    let tid = nv;
    bw.unabbrev(34, &[0, 0, rel(1, nv), rel(c_op_tid, nv), rel(c0, nv)]);
    nv += 1;
    let h_uav = nv;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(2, nv),
            rel(c_op_ch, nv),
            rel(c_i8_uav, nv),
            rel(c0, nv),
            rel(c0, nv),
            rel(c_i1_false, nv),
        ],
    );
    nv += 1;
    let b0 = nv;
    bw.unabbrev(2, &[rel(tid, nv), rel(c1, nv), 10]); // tid & 1
    nv += 1;
    let cb0 = nv;
    bw.unabbrev(28, &[rel(b0, nv), rel(c0, nv), 33]); // != 0
    nv += 1;
    let b1 = nv;
    bw.unabbrev(2, &[rel(tid, nv), rel(c2, nv), 10]); // tid & 2
    nv += 1;
    let cb1 = nv;
    bw.unabbrev(28, &[rel(b1, nv), rel(c0, nv), 33]); // != 0
    nv += 1;
    let b2 = nv;
    bw.unabbrev(2, &[rel(tid, nv), rel(c4, nv), 10]); // tid & 4
    nv += 1;
    let cb2 = nv;
    bw.unabbrev(28, &[rel(b2, nv), rel(c0, nv), 33]); // != 0
    nv += 1;
    bw.unabbrev(11, &[2, 1, rel(cb0, nv)]); // BB 0

    // BB 1: br cb1, 2, 3
    bw.unabbrev(11, &[2, 3, rel(cb1, nv)]);

    // BB 2 (T1): t1 = phi [0: 10, 1: 20]; w1 = t1 + 1; br 3
    let t1 = nv;
    bw.phi(1, nv, &[(c10, 0), (c20, 1)]);
    nv += 1;
    let w1 = nv;
    bw.unabbrev(2, &[rel(t1, nv), rel(c1, nv), 0]);
    nv += 1;
    bw.unabbrev(11, &[3]);

    // BB 3 (M1 / Shape 2 H): r1 = phi [1: 3, 2: w1]; br cb0, 6, 4
    let r1 = nv;
    bw.phi(1, nv, &[(c3, 1), (w1, 2)]);
    nv += 1;
    bw.unabbrev(11, &[6, 4, rel(cb0, nv)]);

    // BB 4 (Shape 2 B1): br cb1, 5, 7
    bw.unabbrev(11, &[5, 7, rel(cb1, nv)]);

    // BB 5 (Shape 2 B2): br cb2, 7, 6 (note: cb2 true -> M2 with 5, false -> T2 with 40? Match test!)
    // Use br cb2, 6, 7 so c2=1 -> T2 (40+2=42), c2=0 -> M2 (5).
    bw.unabbrev(11, &[6, 7, rel(cb2, nv)]);

    // BB 6 (T2): t2 = phi [3: 30, 5: 40]; w2 = t2 + 2; br 7
    let t2 = nv;
    bw.phi(1, nv, &[(c30, 3), (c40, 5)]);
    nv += 1;
    let w2 = nv;
    bw.unabbrev(2, &[rel(t2, nv), rel(c2, nv), 0]);
    nv += 1;
    bw.unabbrev(11, &[7]);

    // BB 7 (M2 / Shape 3 H): r2 = phi [4: 4, 5: 5, 6: w2]; br cb0, 8, 10
    let r2 = nv;
    bw.phi(1, nv, &[(c4, 4), (c5, 5), (w2, 6)]);
    nv += 1;
    bw.unabbrev(11, &[8, 10, rel(cb0, nv)]);

    // BB 8 (Arm1): br 9
    bw.unabbrev(11, &[9]);

    // BB 9 (S3): br cb1, 11, 12
    bw.unabbrev(11, &[11, 12, rel(cb1, nv)]);

    // BB 10 (Arm2): br 11
    bw.unabbrev(11, &[11]);

    // BB 11 (T3): t3 = phi [9: 50, 10: 60]; w3 = t3 + 3; br 12
    let t3 = nv;
    bw.phi(1, nv, &[(c50, 9), (c60, 10)]);
    nv += 1;
    let w3 = nv;
    bw.unabbrev(2, &[rel(t3, nv), rel(c3, nv), 0]);
    nv += 1;
    bw.unabbrev(11, &[12]);

    // BB 12 (M3): r3 = phi [9: 6, 11: w3]; pack = r1 | (r2 << 8) | (r3 << 16); store
    let r3 = nv;
    bw.phi(1, nv, &[(c6, 9), (w3, 11)]);
    nv += 1;
    let s2 = nv;
    bw.unabbrev(2, &[rel(r2, nv), rel(c8, nv), 7]); // r2 << 8
    nv += 1;
    let s3 = nv;
    bw.unabbrev(2, &[rel(r3, nv), rel(c16, nv), 7]); // r3 << 16
    nv += 1;
    let p12 = nv;
    bw.unabbrev(2, &[rel(r1, nv), rel(s2, nv), 11]); // or
    nv += 1;
    let packed = nv;
    bw.unabbrev(2, &[rel(p12, nv), rel(s3, nv), 11]); // or
    nv += 1;
    let off = nv;
    bw.unabbrev(2, &[rel(tid, nv), rel(c2, nv), 7]); // tid << 2
    nv += 1;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(3, nv),
            rel(c_op_st, nv),
            rel(h_uav, nv),
            rel(off, nv),
            rel(c0, nv),
            rel(packed, nv),
            rel(c_undef, nv),
            rel(c_undef, nv),
            rel(c_undef, nv),
            rel(c_i8_mask, nv),
        ],
    );
    bw.unabbrev(10, &[]);
    bw.end_block();
    bw.end_block();
    build_dxbc_container(&[(b"DXIL", &build_dxil_chunk(5, 6, 0, &bw.finish()))])
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD"]
fn cfg_overlapping_diamonds_vk_e2e() {
    let dxbc = build_overlapping_diamonds_vk_dxbc();
    let pack = |r1: u32, r2: u32, r3: u32| r1 | (r2 << 8) | (r3 << 16);
    let expected = [
        pack(3, 4, 63),   // 0: 000
        pack(11, 32, 6),  // 1: 100
        pack(21, 5, 63),  // 2: 010
        pack(11, 32, 53), // 3: 110
        pack(3, 4, 63),   // 4: 001
        pack(11, 32, 6),  // 5: 101
        pack(21, 42, 63), // 6: 011
        pack(11, 32, 53), // 7: 111
    ];
    run_vk_uav8_e2e("cfg_overlapping_diamonds_vk_e2e", &dxbc, expected);
}

#[test]
fn cfg_irreducible_two_entry_with_phis_and_multi_exit() {
    // 0 -> {1(A), 2(B)}
    // 1(A): a = phi [0: 1, 2: next_b]; va = a + 2; br_cond (va < tid), 2(B), 3(exit1)
    // 2(B): b = phi [0: 3, 1: va]; next_b = b + 1; br_cond (next_b < tid), 1(A), 4(exit2)
    // 3(exit1): ret
    // 4(exit2): ret
    let mut cs = SynthCs::new(5);
    let tid = cs.thread_id();
    let enter_a = cs.cmp(tid, cs.c0, 32); // == 0
    cs.br_cond(enter_a, 1, 2);

    // BB 1 (A): next_b will be ID 15 (let's verify with assert_eq!).
    let a = cs.phi_i32(&[(cs.c1, 0), (15, 2)]);
    let va = cs.binop(a, cs.c2, 0);
    let ca = cs.cmp(va, tid, 36);
    cs.br_cond(ca, 2, 3);

    // BB 2 (B)
    let b = cs.phi_i32(&[(cs.c3, 0), (va, 1)]);
    let next_b = cs.binop(b, cs.c1, 0);
    assert_eq!(next_b, 15);
    let cb = cs.cmp(next_b, tid, 36);
    cs.br_cond(cb, 1, 4);

    // BB 3, 4 (distinct exits -> tests normalize_irreducible_cfgs + normalize_multi_exit_loops)
    cs.ret_void();
    cs.ret_void();

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("2-entry irreducible loop with phis & multi-exit");
    assert_structured_spirv_invariants("irred_2_entry_phis_multi_exit", &spv);
    assert_phi_predecessors_complete("irred_2_entry_phis_multi_exit", &spv);
}

#[test]
fn cfg_irreducible_three_entry_loop_with_phis() {
    // 0 -> {1(A), 6(disp)}
    // 6 -> {2(B), 3(C)}
    // 1(A): pa = phi [0: 1, 2: vb, 3: vc]; va = pa + 1; br_cond (va < tid), 2(B), 4(exit)
    // 2(B): pb = phi [6: 2, 1: va, 3: vc]; vb = pb + 2; br_cond (vb < tid), 3(C), 1(A)
    // 3(C): pc = phi [6: 3, 2: vb]; vc = pc + 3; br_cond (vc < tid), 1(A), 4(exit)
    // 4(exit): ret
    let mut cs = SynthCs::new(6);
    let tid = cs.thread_id();
    let b0 = cs.binop(tid, cs.c1, 10);
    let c0 = cs.trunc_i1(b0);
    let b1 = cs.binop(tid, cs.c2, 10);
    let c1 = cs.trunc_i1(b1);
    cs.br_cond(c0, 1, 5);

    // BB 1 (A): vb=18, vc=21
    let pa = cs.phi_i32(&[(cs.c1, 0), (18, 2), (21, 3)]);
    let va = cs.binop(pa, cs.c1, 0);
    let ca = cs.cmp(va, tid, 36);
    cs.br_cond(ca, 2, 4);

    // BB 2 (B)
    let pb = cs.phi_i32(&[(cs.c2, 5), (va, 1), (21, 3)]);
    let vb = cs.binop(pb, cs.c2, 0);
    assert_eq!(vb, 18);
    let cb = cs.cmp(vb, tid, 36);
    cs.br_cond(cb, 3, 1);

    // BB 3 (C)
    let pc = cs.phi_i32(&[(cs.c3, 5), (vb, 2)]);
    let vc = cs.binop(pc, cs.c3, 0);
    assert_eq!(vc, 21);
    let cc = cs.cmp(vc, tid, 36);
    cs.br_cond(cc, 1, 4);

    // BB 4 (exit)
    cs.ret_void();

    // BB 5 (disp -> B or C)
    cs.br_cond(c1, 2, 3);

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("3-entry irreducible loop with phis");
    assert_structured_spirv_invariants("irred_3_entry_phis", &spv);
    assert_phi_predecessors_complete("irred_3_entry_phis", &spv);
}

#[test]
fn cfg_irreducible_nested_in_reducible_outer_loop() {
    // Outer reducible loop header H(1) containing inner irreducible SCC {A(2), B(3)}.
    // 0 -> 1(H)
    // 1(H): oi = phi [0: 0, 2: va, 3: vb]; br_cond (oi & 1), 2(A), 3(B)
    // 2(A): pa = phi [1: oi, 3: vb]; va = pa + 1; br_cond (va < tid), 3(B), 4(outer_latch)
    // 3(B): pb = phi [1: oi, 2: va]; vb = pb + 2; br_cond (vb < tid), 2(A), 1(H) (outer continue!)
    // 4(outer_latch): br_cond (va < 8), 1(H), 5(exit) (outer break!)
    // 5(exit): out = phi [4: va]; ret
    let mut cs = SynthCs::new(6);
    let tid = cs.thread_id();
    cs.br(1);

    // BB 1 (H): va=14, vb=17
    let oi = cs.phi_i32(&[(cs.c0, 0), (17, 3), (14, 4)]);
    let tmp = cs.binop(oi, cs.c1, 10);
    let sel = cs.trunc_i1(tmp);
    cs.br_cond(sel, 2, 3);

    // BB 2 (A)
    let pa = cs.phi_i32(&[(oi, 1), (17, 3)]);
    let va = cs.binop(pa, cs.c1, 0);
    assert_eq!(va, 14);
    let ca = cs.cmp(va, tid, 36);
    cs.br_cond(ca, 3, 4);

    // BB 3 (B) — backedge to H(1) is an outer continue from inside the irreducible SCC!
    let pb = cs.phi_i32(&[(oi, 1), (va, 2)]);
    let vb = cs.binop(pb, cs.c2, 0);
    assert_eq!(vb, 17);
    let cb = cs.cmp(vb, tid, 36);
    cs.br_cond(cb, 2, 1);

    // BB 4 (outer latch)
    let cl = cs.cmp(va, cs.c8, 36);
    cs.br_cond(cl, 1, 5);

    // BB 5 (exit)
    let _out = cs.phi_i32(&[(va, 4)]);
    cs.ret_void();

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("irreducible loop nested inside reducible outer loop");
    assert_structured_spirv_invariants("irred_nested_outer_loop", &spv);
    assert_phi_predecessors_complete("irred_nested_outer_loop", &spv);
}

#[test]
fn cfg_irreducible_self_loop_and_dual_entry_edge() {
    // 0 -> {1(A), 2(B)}
    // 1(A): pa = phi [0: 0, 1: va, 2: vb]; va = pa + 1; br_cond (va < tid), 1(A), 2(B)
    //       (A has a self-loop AND edge to B — two entry targets from A!)
    // 2(B): pb = phi [0: 1, 1: va]; vb = pb + 2; br_cond (vb < tid), 1(A), 3(exit)
    // 3(exit): ret
    let mut cs = SynthCs::new(4);
    let tid = cs.thread_id();
    let c = cs.cmp(tid, cs.c0, 32);
    cs.br_cond(c, 1, 2);

    let pa = cs.phi_i32(&[(cs.c0, 0), (12, 1), (15, 2)]);
    let va = cs.binop(pa, cs.c1, 0);
    assert_eq!(va, 12);
    let ca = cs.cmp(va, tid, 36);
    cs.br_cond(ca, 1, 2);

    let pb = cs.phi_i32(&[(cs.c1, 0), (va, 1)]);
    let vb = cs.binop(pb, cs.c2, 0);
    assert_eq!(vb, 15);
    let cb = cs.cmp(vb, tid, 36);
    cs.br_cond(cb, 1, 3);

    cs.ret_void();

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("irreducible loop with self-loop and dual-entry branch");
    assert_structured_spirv_invariants("irred_self_loop_dual", &spv);
    assert_phi_predecessors_complete("irred_self_loop_dual", &spv);
}

#[test]
fn cfg_irreducible_cross_entry_i64_f32_i32_phis() {
    // Tests i64, f32, and i32 OpPhis lifted across an irreducible 2-entry SCC
    // (including cross-entry value flow: def in A used in B's phi, def in B used in A's phi).
    let mut bw = BitWriter::new();
    bw.enter_subblock(8, 4); // MODULE_BLOCK_ID
    bw.enter_subblock(17, 4); // TYPE_BLOCK_ID_NEW
    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(7, &[64]); // 2: i64
    bw.unabbrev(3, &[]); // 3: float (f32)
    bw.unabbrev(7, &[1]); // 4: i1
    bw.unabbrev(21, &[0, 0]); // 5: void()
    bw.unabbrev(21, &[0, 1, 1, 1]); // 6: i32(i32, i32)
    bw.end_block();

    bw.unabbrev(8, &[5, 0, 0, 0]); // 0: main
    bw.unabbrev(8, &[6, 0, 1, 0]); // 1: dx.op.threadId.i32

    bw.enter_subblock(11, 4); // CONSTANTS_BLOCK_ID
    bw.unabbrev(1, &[1]); // i32
    let c0 = 2u64;
    bw.unabbrev(4, &[encode_sign_rotated(0)]);
    let c1 = 3u64;
    bw.unabbrev(4, &[encode_sign_rotated(1)]);
    let c93 = 4u64;
    bw.unabbrev(4, &[encode_sign_rotated(93)]);
    bw.unabbrev(1, &[2]); // i64
    let c0_64 = 5u64;
    bw.unabbrev(4, &[encode_sign_rotated(0)]);
    let c1_64 = 6u64;
    bw.unabbrev(4, &[encode_sign_rotated(1)]);
    bw.unabbrev(1, &[3]); // f32
    let c1_f32 = 7u64;
    bw.unabbrev(6, &[1.0f32.to_bits() as u64]);
    let c2_f32 = 8u64;
    bw.unabbrev(6, &[2.0f32.to_bits() as u64]);
    bw.end_block();

    bw.enter_subblock(14, 4); // VALUE_SYMTAB_BLOCK_ID
    bw.unabbrev_str(1, &[0], "main");
    bw.unabbrev_str(1, &[1], "dx.op.threadId.i32");
    bw.end_block();

    bw.enter_subblock(12, 4); // FUNCTION_BLOCK_ID
    bw.unabbrev(1, &[4]); // 0: entry, 1: A, 2: B, 3: exit
    let mut nv = 9u64;
    let rel = |t: u64, c: u64| c - t;

    // BB 0: tid, cond, br_cond 1, 2
    let tid = nv;
    bw.unabbrev(34, &[0, 0, rel(1, nv), rel(c93, nv), rel(c0, nv)]);
    nv += 1;
    let cond = nv;
    bw.unabbrev(28, &[rel(tid, nv), rel(c0, nv), 32]);
    nv += 1;
    bw.unabbrev(11, &[1, 2, rel(cond, nv)]);

    // BB 1 (A): i32, i64, f32 phis; forward ids for B: next_i32=19, next_i64=20, next_f32=21
    let a_i32 = nv;
    bw.phi(1, nv, &[(c0, 0), (19, 2)]);
    nv += 1;
    let a_i64 = nv;
    bw.phi(2, nv, &[(c0_64, 0), (20, 2)]);
    nv += 1;
    let a_f32 = nv;
    bw.phi(3, nv, &[(c1_f32, 0), (21, 2)]);
    nv += 1;
    let va_i32 = nv;
    bw.unabbrev(2, &[rel(a_i32, nv), rel(c1, nv), 0]);
    nv += 1;
    let ca = nv;
    bw.unabbrev(28, &[rel(va_i32, nv), rel(tid, nv), 36]);
    nv += 1;
    bw.unabbrev(11, &[2, 3, rel(ca, nv)]);

    // BB 2 (B): cross-entry uses of a_i64, a_f32, va_i32
    let b_i32 = nv;
    bw.phi(1, nv, &[(c1, 0), (va_i32, 1)]);
    nv += 1;
    let b_i64 = nv;
    bw.phi(2, nv, &[(c1_64, 0), (a_i64, 1)]);
    nv += 1;
    let b_f32 = nv;
    bw.phi(3, nv, &[(c2_f32, 0), (a_f32, 1)]);
    nv += 1;
    let next_i32 = nv;
    assert_eq!(next_i32, 19);
    bw.unabbrev(2, &[rel(b_i32, nv), rel(c1, nv), 0]);
    nv += 1;
    let next_i64 = nv;
    assert_eq!(next_i64, 20);
    bw.unabbrev(2, &[rel(b_i64, nv), rel(c1_64, nv), 0]);
    nv += 1;
    let next_f32 = nv;
    assert_eq!(next_f32, 21);
    bw.unabbrev(2, &[rel(b_f32, nv), rel(c1_f32, nv), 0]);
    nv += 1;
    let cb = nv;
    bw.unabbrev(28, &[rel(next_i32, nv), rel(tid, nv), 36]);
    nv += 1;
    bw.unabbrev(11, &[1, 3, rel(cb, nv)]);

    // BB 3 (exit)
    bw.unabbrev(10, &[]);
    bw.end_block();
    bw.end_block();

    let dxbc = build_dxbc_container(&[(b"DXIL", &build_dxil_chunk(5, 6, 0, &bw.finish()))]);
    let spv = compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None)
        .expect("cross-entry i64/f32/i32 phis in irreducible loop");
    assert_structured_spirv_invariants("irred_cross_entry_i64_f32_i32", &spv);
    assert_phi_predecessors_complete("irred_cross_entry_i64_f32_i32", &spv);
}

#[test]
fn cfg_irreducible_exceeds_max_entries_fails_closed() {
    // Build a 17-entry irreducible SCC (> MAX_IRRED_ENTRIES = 16):
    // Entry cascade: 0 -> {E_0, D_1}, D_1 -> {E_1, D_2}, ..., D_15 -> {E_15, E_16}.
    // Cycle: E_0 -> {E_1, exit}, E_1 -> {E_2, exit}, ..., E_16 -> {E_0, exit}.
    let n_entries: u64 = 17;
    let num_blocks = 1 + (n_entries - 2) + n_entries + 1;
    let disp_base = 1u64;
    let entry_base = disp_base + (n_entries - 2);
    let exit_bb = entry_base + n_entries;
    let mut cs = SynthCs::new(num_blocks);
    let tid = cs.thread_id();
    let c = cs.cmp(tid, cs.c0, 32);

    // BB 0 -> E_0 or D_1
    cs.br_cond(c, entry_base, disp_base);
    // Dispatch chain D_1..D_15 -> E_i or next
    for i in 1..n_entries - 1 {
        let false_bb = if i + 2 == n_entries {
            entry_base + n_entries - 1
        } else {
            disp_base + i
        };
        cs.br_cond(c, entry_base + i, false_bb);
    }
    // Cycle E_0 -> E_1 -> ... -> E_16 -> E_0, each also exiting to exit_bb
    for i in 0..n_entries {
        let next_e = entry_base + ((i + 1) % n_entries);
        cs.br_cond(c, next_e, exit_bb);
    }
    cs.ret_void();

    let err = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect_err("17-entry irreducible SCC must fail closed");
    assert!(matches!(
        err,
        ShaderBridgeError::UnsupportedDxil("irreducible control flow in DXIL")
    ));
}

/// Build an SM 6.0 compute shader exercising BOTH a 2-entry irreducible loop
/// (across both entry paths) AND a 3-entry irreducible loop (across all 3 entry
/// paths and varying iteration counts), packing `(r2 | (r3 << 16))` to `u0[tid]`.
fn build_irreducible_cfg_vk_dxbc() -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.enter_subblock(8, 4);
    bw.enter_subblock(17, 4);
    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(7, &[8]); // 2: i8
    bw.unabbrev(7, &[1]); // 3: i1
    bw.unabbrev(18, &[1, 0]); // 4: handle
    bw.unabbrev(21, &[0, 0]); // 5: void()
    bw.unabbrev(21, &[0, 1, 1, 1]); // 6: tid
    bw.unabbrev(21, &[0, 4, 1, 2, 1, 1, 3]); // 7: createHandle
    bw.unabbrev(21, &[0, 0, 1, 4, 1, 1, 1, 1, 1, 1, 1, 2]); // 8: rawBufferStore.i32
    bw.end_block();

    bw.unabbrev(8, &[5, 0, 0, 0]);
    bw.unabbrev(8, &[6, 0, 1, 0]);
    bw.unabbrev(8, &[7, 0, 1, 0]);
    bw.unabbrev(8, &[8, 0, 1, 0]);

    bw.enter_subblock(11, 4);
    bw.unabbrev(1, &[1]); // i32
    let mut nc = 4u64;
    let mut ci32 = |bw: &mut BitWriter, v: i64| {
        let id = nc;
        bw.unabbrev(4, &[encode_sign_rotated(v)]);
        nc += 1;
        id
    };
    let c0 = ci32(&mut bw, 0);
    let c1 = ci32(&mut bw, 1);
    let c2 = ci32(&mut bw, 2);
    let c3 = ci32(&mut bw, 3);
    let c5 = ci32(&mut bw, 5);
    let c10 = ci32(&mut bw, 10);
    let c16 = ci32(&mut bw, 16);
    let c_op_tid = ci32(&mut bw, 93);
    let c_op_ch = ci32(&mut bw, 57);
    let c_op_st = ci32(&mut bw, 140);
    let c_undef = nc;
    bw.unabbrev(3, &[]);
    nc += 1;
    bw.unabbrev(1, &[2]); // i8
    let c_i8_uav = nc;
    bw.unabbrev(4, &[encode_sign_rotated(1)]);
    nc += 1;
    let c_i8_mask = nc;
    bw.unabbrev(4, &[encode_sign_rotated(1)]);
    nc += 1;
    bw.unabbrev(1, &[3]); // i1
    let c_i1_false = nc;
    bw.unabbrev(4, &[encode_sign_rotated(0)]);
    nc += 1;
    bw.end_block();

    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[0], "main");
    bw.unabbrev_str(1, &[1], "dx.op.threadId.i32");
    bw.unabbrev_str(1, &[2], "dx.op.createHandle");
    bw.unabbrev_str(1, &[3], "dx.op.rawBufferStore.i32");
    bw.end_block();

    // 10 blocks:
    //   0: entry -> (tid & 1) == 0 ? 1(A2) : 2(B2)
    //   1(A2): a2 = phi [0: 1, 2: next_b2]; va2 = a2 + 2; br (va2 < tid + 3), 2(B2), 3(M2)
    //   2(B2): b2 = phi [0: 3, 1: va2]; next_b2 = b2 + 1; br (next_b2 < tid + 3), 1(A2), 3(M2)
    //   3(M2): r2 = phi [1: va2, 2: next_b2];
    //          mode3 = tid % 3 (via select/cmp for small tid 0..7);
    //          br (mode3 == 0), 4(A3), 5(Disp3)
    //   5(Disp3): br (mode3 == 1), 6(B3), 7(C3)
    //   4(A3): a3 = phi [3: 10, 6: vb3, 7: vc3]; va3 = a3 + 1; br (va3 < limit3), 6(B3), 8(M3)
    //   6(B3): b3 = phi [5: 20, 4: va3]; vb3 = b3 + 2; br (vb3 < limit3), 7(C3), 8(M3)
    //   7(C3): c3 = phi [5: 30, 6: vb3]; vc3 = c3 + 3; br (vc3 < limit3), 4(A3), 8(M3)
    //   8(M3): r3 = phi [4: va3, 6: vb3, 7: vc3]; store (r2 | (r3 << 16)) to u0[tid]; ret
    // Wait: let's keep block numbering clean & exact:
    //   0: entry
    //   1: A2
    //   2: B2
    //   3: M2
    //   4: Disp3
    //   5: A3
    //   6: B3
    //   7: C3
    //   8: M3
    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[9]);
    let mut nv = nc;
    let rel = |t: u64, c: u64| c - t;

    // BB 0: tid, h_uav, limit2 = tid + 3, enter_a2 = (tid & 1) == 0, br enter_a2, 1, 2
    let tid = nv;
    bw.unabbrev(34, &[0, 0, rel(1, nv), rel(c_op_tid, nv), rel(c0, nv)]);
    nv += 1;
    let h_uav = nv;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(2, nv),
            rel(c_op_ch, nv),
            rel(c_i8_uav, nv),
            rel(c0, nv),
            rel(c0, nv),
            rel(c_i1_false, nv),
        ],
    );
    nv += 1;
    let limit2 = nv;
    bw.unabbrev(2, &[rel(tid, nv), rel(c3, nv), 0]); // tid + 3
    nv += 1;
    let b0 = nv;
    bw.unabbrev(2, &[rel(tid, nv), rel(c1, nv), 10]); // tid & 1
    nv += 1;
    let enter_a2 = nv;
    bw.unabbrev(28, &[rel(b0, nv), rel(c0, nv), 32]); // == 0
    nv += 1;
    bw.unabbrev(11, &[1, 2, rel(enter_a2, nv)]);

    // BB 1 (A2): next_b2 will be nv + 4
    let next_b2_fwd = nv + 4;
    let a2 = nv;
    bw.phi(1, nv, &[(c1, 0), (next_b2_fwd, 2)]);
    nv += 1;
    let va2 = nv;
    bw.unabbrev(2, &[rel(a2, nv), rel(c2, nv), 0]); // a2 + 2
    nv += 1;
    let ca2 = nv;
    bw.unabbrev(28, &[rel(va2, nv), rel(limit2, nv), 36]); // ult limit2
    nv += 1;
    bw.unabbrev(11, &[2, 3, rel(ca2, nv)]);

    // BB 2 (B2)
    let b2 = nv;
    bw.phi(1, nv, &[(c3, 0), (va2, 1)]);
    nv += 1;
    let next_b2 = nv;
    assert_eq!(next_b2, next_b2_fwd);
    bw.unabbrev(2, &[rel(b2, nv), rel(c1, nv), 0]); // b2 + 1
    nv += 1;
    let cb2 = nv;
    bw.unabbrev(28, &[rel(next_b2, nv), rel(limit2, nv), 36]); // ult limit2
    nv += 1;
    bw.unabbrev(11, &[1, 3, rel(cb2, nv)]);

    // BB 3 (M2): r2, mode3 = tid % 3 (urem opcode 5), limit3 = tid + 10
    let r2 = nv;
    bw.phi(1, nv, &[(va2, 1), (next_b2, 2)]);
    nv += 1;
    let mode3 = nv;
    bw.unabbrev(2, &[rel(tid, nv), rel(c3, nv), 5]); // tid urem 3
    nv += 1;
    let limit3 = nv;
    bw.unabbrev(2, &[rel(tid, nv), rel(c10, nv), 0]); // tid + 10
    nv += 1;
    let is_m0 = nv;
    bw.unabbrev(28, &[rel(mode3, nv), rel(c0, nv), 32]); // == 0
    nv += 1;
    bw.unabbrev(11, &[5, 4, rel(is_m0, nv)]);

    // BB 4 (Disp3): br (mode3 == 1), 6(B3), 7(C3)
    let is_m1 = nv;
    bw.unabbrev(28, &[rel(mode3, nv), rel(c1, nv), 32]); // == 1
    nv += 1;
    bw.unabbrev(11, &[6, 7, rel(is_m1, nv)]);

    // BB 5 (A3): a3 = phi [3: 0, 6: vb3, 7: vc3]; va3 = a3 + 1; br (va3 < limit3), 6, 8
    //   vb3 = nv + 4, vc3 = nv + 7
    let vb3_fwd = nv + 4;
    let vc3_fwd = nv + 7;
    let a3 = nv;
    bw.phi(1, nv, &[(c0, 3), (vb3_fwd, 6), (vc3_fwd, 7)]);
    nv += 1;
    let va3 = nv;
    bw.unabbrev(2, &[rel(a3, nv), rel(c1, nv), 0]); // a3 + 1
    nv += 1;
    let ca3 = nv;
    bw.unabbrev(28, &[rel(va3, nv), rel(limit3, nv), 36]);
    nv += 1;
    bw.unabbrev(11, &[6, 8, rel(ca3, nv)]);

    // BB 6 (B3): b3 = phi [4: 2, 5: va3]; vb3 = b3 + 2; br (vb3 < limit3), 7, 8
    let b3 = nv;
    bw.phi(1, nv, &[(c2, 4), (va3, 5)]);
    nv += 1;
    let vb3 = nv;
    assert_eq!(vb3, vb3_fwd);
    bw.unabbrev(2, &[rel(b3, nv), rel(c2, nv), 0]); // b3 + 2
    nv += 1;
    let cb3 = nv;
    bw.unabbrev(28, &[rel(vb3, nv), rel(limit3, nv), 36]);
    nv += 1;
    bw.unabbrev(11, &[7, 8, rel(cb3, nv)]);

    // BB 7 (C3): c3 = phi [4: 5, 6: vb3]; vc3 = c3 + 3; br (vc3 < limit3), 5, 8
    let c3_phi = nv;
    bw.phi(1, nv, &[(c5, 4), (vb3, 6)]);
    nv += 1;
    let vc3 = nv;
    assert_eq!(vc3, vc3_fwd);
    bw.unabbrev(2, &[rel(c3_phi, nv), rel(c3, nv), 0]); // c3 + 3
    nv += 1;
    let cc3 = nv;
    bw.unabbrev(28, &[rel(vc3, nv), rel(limit3, nv), 36]);
    nv += 1;
    bw.unabbrev(11, &[5, 8, rel(cc3, nv)]);

    // BB 8 (M3): r3 = phi [5: va3, 6: vb3, 7: vc3]; pack = r2 | (r3 << 16); store; ret
    let r3 = nv;
    bw.phi(1, nv, &[(va3, 5), (vb3, 6), (vc3, 7)]);
    nv += 1;
    let sh = nv;
    bw.unabbrev(2, &[rel(r3, nv), rel(c16, nv), 7]); // shl
    nv += 1;
    let packed = nv;
    bw.unabbrev(2, &[rel(r2, nv), rel(sh, nv), 11]); // or
    nv += 1;
    let off = nv;
    bw.unabbrev(2, &[rel(tid, nv), rel(c2, nv), 7]); // tid << 2
    nv += 1;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(3, nv),
            rel(c_op_st, nv),
            rel(h_uav, nv),
            rel(off, nv),
            rel(c0, nv),
            rel(packed, nv),
            rel(c_undef, nv),
            rel(c_undef, nv),
            rel(c_undef, nv),
            rel(c_i8_mask, nv),
        ],
    );
    bw.unabbrev(10, &[]);
    bw.end_block();
    bw.end_block();
    build_dxbc_container(&[(b"DXIL", &build_dxil_chunk(5, 6, 0, &bw.finish()))])
}

#[test]
fn cfg_irreducible_doubly_nested_scc() {
    // Outer irreducible SCC {1(A), 2(B), 3(C), 4(D)} with entries {1, 2}.
    // After wrapping {1, 2, 3, 4} with dispatch header D1, stripping D1 reveals
    // inner irreducible SCC {3(C), 4(D)} with entries {3, 4} (entered from 1 and 2).
    // Requires 2 iterations of normalize_irreducible_cfgs!
    //   0 -> {1, 2}
    //   1 -> {2, 3}
    //   2 -> {1, 4}
    //   3 -> {4, 5(exit)}
    //   4 -> {3, 1}
    //   5: ret
    let mut cs = SynthCs::new(6);
    let tid = cs.thread_id();
    let c = cs.cmp(tid, cs.c0, 32);
    cs.br_cond(c, 1, 2);
    cs.br_cond(c, 2, 3); // 1
    cs.br_cond(c, 1, 4); // 2
    cs.br_cond(c, 4, 5); // 3
    cs.br_cond(c, 3, 1); // 4
    cs.ret_void(); // 5

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("doubly nested irreducible SCC must normalize in 2 iterations");
    assert_structured_spirv_invariants("irred_doubly_nested", &spv);
    assert_phi_predecessors_complete("irred_doubly_nested", &spv);
}

#[test]
fn cfg_irreducible_non_scalar_handle_phi_fails_closed() {
    // Entry block 1 of an irreducible 2-entry loop has a non-scalar Handle OpPhi.
    // Must fail closed with UnsupportedDxil("irreducible control flow in DXIL").
    let mut bw = BitWriter::new();
    bw.enter_subblock(8, 4);
    bw.enter_subblock(17, 4);
    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(7, &[8]); // 2: i8
    bw.unabbrev(7, &[1]); // 3: i1
    bw.unabbrev(18, &[1, 0]); // 4: handle
    bw.unabbrev(21, &[0, 0]); // 5: void()
    bw.unabbrev(21, &[0, 1, 1, 1]); // 6: tid
    bw.unabbrev(21, &[0, 4, 1, 2, 1, 1, 3]); // 7: createHandle
    bw.end_block();

    bw.unabbrev(8, &[5, 0, 0, 0]);
    bw.unabbrev(8, &[6, 0, 1, 0]);
    bw.unabbrev(8, &[7, 0, 1, 0]);

    bw.enter_subblock(11, 4);
    bw.unabbrev(1, &[1]); // i32
    let c0 = 3u64;
    bw.unabbrev(4, &[encode_sign_rotated(0)]);
    let c_op_tid = 4u64;
    bw.unabbrev(4, &[encode_sign_rotated(93)]);
    let c_op_ch = 5u64;
    bw.unabbrev(4, &[encode_sign_rotated(57)]);
    bw.unabbrev(1, &[2]); // i8
    let c_i8_uav = 6u64;
    bw.unabbrev(4, &[encode_sign_rotated(1)]);
    bw.unabbrev(1, &[3]); // i1
    let c_i1_false = 7u64;
    bw.unabbrev(4, &[encode_sign_rotated(0)]);
    bw.end_block();

    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[0], "main");
    bw.unabbrev_str(1, &[1], "dx.op.threadId.i32");
    bw.unabbrev_str(1, &[2], "dx.op.createHandle");
    bw.end_block();

    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[4]);
    let mut nv = 8u64;
    let rel = |t: u64, c: u64| c - t;
    let tid = nv;
    bw.unabbrev(34, &[0, 0, rel(1, nv), rel(c_op_tid, nv), rel(c0, nv)]);
    nv += 1;
    let h0 = nv;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(2, nv),
            rel(c_op_ch, nv),
            rel(c_i8_uav, nv),
            rel(c0, nv),
            rel(c0, nv),
            rel(c_i1_false, nv),
        ],
    );
    nv += 1;
    let c = nv;
    bw.unabbrev(28, &[rel(tid, nv), rel(c0, nv), 32]);
    nv += 1;
    bw.unabbrev(11, &[1, 2, rel(c, nv)]);

    // BB 1: handle phi!
    let _hp = nv;
    bw.phi(4, nv, &[(h0, 0), (h0, 2)]);
    nv += 1;
    bw.unabbrev(11, &[2, 3, rel(c, nv)]);
    // BB 2
    bw.unabbrev(11, &[1, 3, rel(c, nv)]);
    // BB 3
    bw.unabbrev(10, &[]);
    bw.end_block();
    bw.end_block();

    let dxbc = build_dxbc_container(&[(b"DXIL", &build_dxil_chunk(5, 6, 0, &bw.finish()))]);
    let err = compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None)
        .expect_err("non-scalar Handle phi in irreducible entry must fail closed");
    assert!(
        matches!(
            err,
            ShaderBridgeError::UnsupportedDxil("irreducible control flow in DXIL")
        ),
        "unexpected error: {err:?}"
    );
}

#[test]
fn cfg_irreducible_vk_shader_validates() {
    use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
    let nyrs_meta = NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    };
    let dxbc = build_irreducible_cfg_vk_dxbc();
    let spv = compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, Some(&nyrs_meta))
        .expect("compile irreducible VK E2E shader");
    assert_structured_spirv_invariants("irred_vk_e2e_shader", &spv);
    assert_phi_predecessors_complete("irred_vk_e2e_shader", &spv);
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD"]
fn cfg_irreducible_vk_e2e() {
    let dxbc = build_irreducible_cfg_vk_dxbc();
    let sim = |tid: u32| -> u32 {
        // 2-entry loop
        let limit2 = tid + 3;
        let mut cur2 = if (tid & 1) == 0 { (0, 1u32) } else { (1, 3u32) };
        let r2 = loop {
            match cur2.0 {
                0 => {
                    let v = cur2.1 + 2;
                    if v < limit2 {
                        cur2 = (1, v);
                    } else {
                        break v;
                    }
                }
                _ => {
                    let v = cur2.1 + 1;
                    if v < limit2 {
                        cur2 = (0, v);
                    } else {
                        break v;
                    }
                }
            }
        };
        // 3-entry loop
        let limit3 = tid + 10;
        let mut cur3 = match tid % 3 {
            0 => (0, 0u32),
            1 => (1, 2u32),
            _ => (2, 5u32),
        };
        let r3 = loop {
            match cur3.0 {
                0 => {
                    let v = cur3.1 + 1;
                    if v < limit3 {
                        cur3 = (1, v);
                    } else {
                        break v;
                    }
                }
                1 => {
                    let v = cur3.1 + 2;
                    if v < limit3 {
                        cur3 = (2, v);
                    } else {
                        break v;
                    }
                }
                _ => {
                    let v = cur3.1 + 3;
                    if v < limit3 {
                        cur3 = (0, v);
                    } else {
                        break v;
                    }
                }
            }
        };
        r2 | (r3 << 16)
    };
    let expected: [u32; 8] = std::array::from_fn(|i| sim(i as u32));
    run_vk_uav8_e2e("cfg_irreducible_vk_e2e", &dxbc, expected);
}

#[test]
fn cfg_switch_plus_separate_irreducible_loop() {
    // Function contains BOTH a switch with OpPhi at its merge block AND a
    // separate irreducible 2-entry loop with OpPhis.
    //   0: switch (tid & 3) { 0 -> 1, 1 -> 2, default -> 3 }
    //   1: v1 = tid + 1; br 4
    //   2: v2 = tid + 2; br 4
    //   3: v3 = tid + 3; br 4
    //   4: sw_res = phi [1: v1, 2: v2, 3: v3]; br (tid == 0), 5, 6
    //   5(A): a = phi [4: sw_res, 6: vb]; va = a + 2; br (va < tid), 6, 7
    //   6(B): b = phi [4: 3, 5: va]; vb = b + 1; br (vb < tid), 5, 7
    //   7: _out = phi [5: va, 6: vb]; ret
    let mut cs = SynthCs::new(8);
    let tid = cs.thread_id();
    let sel = cs.binop(tid, cs.c3, 10); // tid & 3
    let enter_a = cs.cmp(tid, cs.c0, 32);
    cs.switch(cs.ty_i32, sel, 3, &[(cs.c0, 1), (cs.c1, 2)]);

    let v1 = cs.binop(tid, cs.c1, 0); // BB 1
    cs.br(4);
    let v2 = cs.binop(tid, cs.c2, 0); // BB 2
    cs.br(4);
    let v3 = cs.binop(tid, cs.c3, 0); // BB 3
    cs.br(4);

    let sw_res = cs.phi_i32(&[(v1, 1), (v2, 2), (v3, 3)]); // BB 4
    cs.br_cond(enter_a, 5, 6);

    let vb_fwd = cs.nv + 4;
    let a = cs.phi_i32(&[(sw_res, 4), (vb_fwd, 6)]); // BB 5
    let va = cs.binop(a, cs.c2, 0);
    let ca = cs.cmp(va, tid, 36);
    cs.br_cond(ca, 6, 7);

    let b = cs.phi_i32(&[(cs.c3, 4), (va, 5)]); // BB 6
    let vb = cs.binop(b, cs.c1, 0);
    assert_eq!(vb, vb_fwd);
    let cb = cs.cmp(vb, tid, 36);
    cs.br_cond(cb, 5, 7);

    let _out = cs.phi_i32(&[(va, 5), (vb, 6)]); // BB 7
    cs.ret_void();

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("switch plus separate irreducible loop must compile");
    assert_structured_spirv_invariants("switch_plus_separate_irred", &spv);
    assert_phi_predecessors_complete("switch_plus_separate_irred", &spv);
}

#[test]
fn cfg_cyclic_switch_state_machine_with_phis() {
    // Cyclic 3-state switch state machine with OpPhis in every state and merge:
    //   0: switch (tid & 3) { 0 -> 1(S0), 1 -> 2(S1), default -> 3(S2) }
    //   1(S0): p0 = phi [0: 1, 3: v2]; v0 = p0 + 1; br (v0 < limit), 2(S1), 4(M)
    //   2(S1): p1 = phi [0: 2, 1: v0]; v1 = p1 + 2; br (v1 < limit), 3(S2), 4(M)
    //   3(S2): p2 = phi [0: 3, 2: v1]; v2 = p2 + 3; br (v2 < limit), 1(S0), 4(M)
    //   4(M):  _r = phi [1: v0, 2: v1, 3: v2]; ret
    let mut cs = SynthCs::new(5);
    let tid = cs.thread_id();
    let sel = cs.binop(tid, cs.c3, 10);
    let limit = cs.binop(tid, cs.c8, 0);
    cs.switch(cs.ty_i32, sel, 3, &[(cs.c0, 1), (cs.c1, 2)]);

    let v2_fwd = cs.nv + 7;
    let p0 = cs.phi_i32(&[(cs.c1, 0), (v2_fwd, 3)]); // BB 1
    let v0 = cs.binop(p0, cs.c1, 0);
    let c0 = cs.cmp(v0, limit, 36);
    cs.br_cond(c0, 2, 4);

    let p1 = cs.phi_i32(&[(cs.c2, 0), (v0, 1)]); // BB 2
    let v1 = cs.binop(p1, cs.c2, 0);
    let c1 = cs.cmp(v1, limit, 36);
    cs.br_cond(c1, 3, 4);

    let p2 = cs.phi_i32(&[(cs.c3, 0), (v1, 2)]); // BB 3
    let v2 = cs.binop(p2, cs.c3, 0);
    assert_eq!(v2, v2_fwd);
    let c2 = cs.cmp(v2, limit, 36);
    cs.br_cond(c2, 1, 4);

    let _r = cs.phi_i32(&[(v0, 1), (v1, 2), (v2, 3)]); // BB 4
    cs.ret_void();

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("cyclic switch state machine with phis must compile");
    assert_structured_spirv_invariants("cyclic_switch_sm_phis", &spv);
    assert_phi_predecessors_complete("cyclic_switch_sm_phis", &spv);
}

#[test]
fn cfg_switch_inside_irreducible_loop() {
    // Switch directly inside an irreducible 2-entry loop {1(A), 2(B)} with OpPhis,
    // where `case 0` jumps directly to the other SCC-entry block `2(B)` while
    // `case 1` stays forward in the loop via `3(C) -> 2(B)` and `default` exits:
    //   0: br (tid == 0), 1(A), 2(B)
    //   1(A): a = phi [0: 1, 2: vb]; va = a + 1;
    //         switch (va & 3) { 0 -> 2(B), 1 -> 3(C), default -> 4(M) }
    //   2(B): b = phi [0: 2, 1: va, 3: vc]; vb = b + 2; br (vb < limit), 1(A), 4(M)
    //   3(C): vc = va + 3; br 2(B)
    //   4(M): _r = phi [1: va, 2: vb]; ret
    let mut cs = SynthCs::new(5);
    let tid = cs.thread_id();
    let enter_a = cs.cmp(tid, cs.c0, 32);
    let limit = cs.binop(tid, cs.c8, 0);
    cs.br_cond(enter_a, 1, 2);

    let vb_fwd = cs.nv + 4;
    let vc_fwd = cs.nv + 6;
    let a = cs.phi_i32(&[(cs.c1, 0), (vb_fwd, 2)]); // BB 1
    let va = cs.binop(a, cs.c1, 0);
    let sel = cs.binop(va, cs.c3, 10);
    cs.switch(cs.ty_i32, sel, 4, &[(cs.c0, 2), (cs.c1, 3)]);

    let b = cs.phi_i32(&[(cs.c2, 0), (va, 1), (vc_fwd, 3)]); // BB 2
    let vb = cs.binop(b, cs.c2, 0);
    assert_eq!(vb, vb_fwd);
    let cb = cs.cmp(vb, limit, 36);
    cs.br_cond(cb, 1, 4);

    let vc = cs.binop(va, cs.c3, 0); // BB 3
    assert_eq!(vc, vc_fwd);
    cs.br(2);

    let _r = cs.phi_i32(&[(va, 1), (vb, 2)]); // BB 4
    cs.ret_void();

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("switch inside irreducible loop with direct case-to-entry must compile");
    assert_structured_spirv_invariants("switch_inside_irred_loop", &spv);
    assert_phi_predecessors_complete("switch_inside_irred_loop", &spv);
}

#[test]
fn cfg_switch_inside_irreducible_loop_via_trampoline() {
    // Variant routing `case 0` via an intermediate block `3(C) -> 2(B)` instead of
    // jumping directly to the other SCC entry.
    let mut cs = SynthCs::new(6);
    let tid = cs.thread_id();
    let enter_a = cs.cmp(tid, cs.c0, 32);
    let limit = cs.binop(tid, cs.c8, 0);
    cs.br_cond(enter_a, 1, 2);

    let vb_fwd = cs.nv + 4;
    let ve_fwd = cs.nv + 7;
    let a = cs.phi_i32(&[(cs.c1, 0), (vb_fwd, 2)]); // BB 1
    let va = cs.binop(a, cs.c1, 0);
    let sel = cs.binop(va, cs.c3, 10);
    cs.switch(cs.ty_i32, sel, 4, &[(cs.c0, 3), (cs.c1, 5)]);

    let b = cs.phi_i32(&[(cs.c2, 0), (va, 3), (ve_fwd, 5)]); // BB 2
    let vb = cs.binop(b, cs.c2, 0);
    assert_eq!(vb, vb_fwd);
    let cb = cs.cmp(vb, limit, 36);
    cs.br_cond(cb, 1, 4);

    cs.br(2); // BB 3

    let _r = cs.phi_i32(&[(va, 1), (vb, 2)]); // BB 4
    cs.ret_void();

    let ve = cs.binop(va, cs.c3, 0); // BB 5
    assert_eq!(ve, ve_fwd);
    cs.br(2);

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("switch inside irreducible loop via trampoline must compile");
    assert_structured_spirv_invariants("switch_inside_irred_loop_trampoline", &spv);
    assert_phi_predecessors_complete("switch_inside_irred_loop_trampoline", &spv);
}

#[test]
fn cfg_switch_bst_in_irreducible_loop() {
    // 10-target switch (> LINEAR_SWITCH_GROUP_LIMIT = 8, forcing BST path in
    // `lower_switch_plain_dispatch`) whose first two targets form an irreducible
    // cycle, with OpPhi at default/merge block receiving from BST leaves.
    let mut bw = BitWriter::new();
    bw.enter_subblock(8, 4);
    bw.enter_subblock(17, 4);
    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(7, &[1]); // 2: i1
    bw.unabbrev(21, &[0, 0]); // 3: void()
    bw.unabbrev(21, &[0, 1, 1, 1]); // 4: i32(i32, i32)
    bw.end_block();

    bw.unabbrev(8, &[3, 0, 0, 0]);
    bw.unabbrev(8, &[4, 0, 1, 0]);

    bw.enter_subblock(11, 4);
    bw.unabbrev(1, &[1]); // i32
    for v in 0..10i64 {
        bw.unabbrev(4, &[encode_sign_rotated(v)]); // 2..11
    }
    bw.unabbrev(4, &[encode_sign_rotated(93)]); // 12: THREAD_ID
    bw.end_block();

    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[0], "main");
    bw.unabbrev_str(1, &[1], "dx.op.threadId.i32");
    bw.end_block();

    // Blocks:
    //   0: switch tid, default=11(M) [ 0->1, 1->2, ..., 9->10 ]
    //   1: br_cond flag, 2, 11
    //   2: br_cond flag, 1, 11
    //   3..10: br 11
    //   11(M): phi from 1..10 (and 0 via default leaves); ret
    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[12]);
    let mut nv = 13u64;
    let tid = nv;
    bw.unabbrev(34, &[0, 0, tid - 1, tid - 12, tid - 2]);
    nv += 1;
    let flag = nv;
    bw.unabbrev(3, &[flag - tid, 2, 0]);
    nv += 1;
    let mut sw_ops = vec![1u64, nv - tid, 11];
    for i in 0..10u64 {
        sw_ops.push(2 + i);
        sw_ops.push(1 + i);
    }
    bw.unabbrev(12, &sw_ops);
    bw.unabbrev(11, &[2, 11, nv - flag]); // 1
    bw.unabbrev(11, &[1, 11, nv - flag]); // 2
    for _ in 3..=10 {
        bw.unabbrev(11, &[11]);
    }
    // 11(M): phi picking constants from every incoming block including default (0)
    let incoming: Vec<(u64, u64)> = (0..=10u64).map(|bb| (2 + (bb % 10), bb)).collect();
    bw.phi(1, nv, &incoming);
    bw.unabbrev(10, &[]);
    bw.end_block();
    bw.end_block();

    let dxbc = build_dxbc_container(&[(b"DXIL", &build_dxil_chunk(5, 6, 0, &bw.finish()))]);
    let spv = compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None)
        .expect("BST switch with irreducible cycle must compile");
    assert_structured_spirv_invariants("switch_bst_irred_loop", &spv);
    assert_phi_predecessors_complete("switch_bst_irred_loop", &spv);
}

#[test]
fn cfg_irreducible_exact_max_iters_succeeds() {
    // Exactly 32 (`MAX_IRRED_ITERS`) sequential 2-entry irreducible SCCs:
    // the post-loop reducibility check must accept this instead of failing.
    let n_loops = 32u64;
    let exit_bb = 1 + n_loops * 3;
    let mut cs = SynthCs::new(exit_bb + 1);
    let tid = cs.thread_id();
    let c = cs.cmp(tid, cs.c0, 32);
    cs.br(1);
    for i in 0..n_loops {
        let entry = 1 + i * 3;
        let a = entry + 1;
        let b = entry + 2;
        let next = entry + 3;
        cs.br_cond(c, a, b); // entry
        cs.br_cond(c, b, next); // a
        cs.br_cond(c, a, next); // b
    }
    cs.ret_void(); // exit_bb

    let spv = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect("exactly MAX_IRRED_ITERS irreducible SCCs must succeed");
    assert_structured_spirv_invariants("irred_exact_max_iters", &spv);
    assert_phi_predecessors_complete("irred_exact_max_iters", &spv);
}

#[test]
fn cfg_irreducible_exceeds_max_iters_fails_closed() {
    // 33 (`MAX_IRRED_ITERS + 1`) sequential 2-entry irreducible SCCs must still fail closed.
    let n_loops = 33u64;
    let exit_bb = 1 + n_loops * 3;
    let mut cs = SynthCs::new(exit_bb + 1);
    let tid = cs.thread_id();
    let c = cs.cmp(tid, cs.c0, 32);
    cs.br(1);
    for i in 0..n_loops {
        let entry = 1 + i * 3;
        let a = entry + 1;
        let b = entry + 2;
        let next = entry + 3;
        cs.br_cond(c, a, b);
        cs.br_cond(c, b, next);
        cs.br_cond(c, a, next);
    }
    cs.ret_void();

    let err = compile_dxil_to_spirv(&cs.finish_dxbc(), ShaderStage::Compute, None)
        .expect_err("MAX_IRRED_ITERS + 1 irreducible SCCs must fail closed");
    assert!(matches!(
        err,
        ShaderBridgeError::UnsupportedDxil("irreducible control flow in DXIL")
    ));
}

/// Synthetic DXIL compute shader combining:
/// 1) A cyclic 3-state `switch` state machine (`0 -> 1 -> 2 -> 0` with `OpPhi`s)
/// 2) A separate 2-entry irreducible loop (`A <-> B`) followed by a `switch`
///
/// Packs `(sm_res | (sw_irred_res << 16))` to `u0[tid]`.
fn build_switch_irred_vk_dxbc() -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.enter_subblock(8, 4);
    bw.enter_subblock(17, 4);
    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(7, &[8]); // 2: i8
    bw.unabbrev(7, &[1]); // 3: i1
    bw.unabbrev(18, &[1, 0]); // 4: handle
    bw.unabbrev(21, &[0, 0]); // 5: void()
    bw.unabbrev(21, &[0, 1, 1, 1]); // 6: tid
    bw.unabbrev(21, &[0, 4, 1, 2, 1, 1, 3]); // 7: createHandle
    bw.unabbrev(21, &[0, 0, 1, 4, 1, 1, 1, 1, 1, 1, 1, 2]); // 8: rawBufferStore.i32
    bw.end_block();

    bw.unabbrev(8, &[5, 0, 0, 0]);
    bw.unabbrev(8, &[6, 0, 1, 0]);
    bw.unabbrev(8, &[7, 0, 1, 0]);
    bw.unabbrev(8, &[8, 0, 1, 0]);

    bw.enter_subblock(11, 4);
    bw.unabbrev(1, &[1]); // i32
    let mut nc = 4u64;
    let mut ci32 = |bw: &mut BitWriter, v: i64| {
        let id = nc;
        bw.unabbrev(4, &[encode_sign_rotated(v)]);
        nc += 1;
        id
    };
    let c0 = ci32(&mut bw, 0);
    let c1 = ci32(&mut bw, 1);
    let c2 = ci32(&mut bw, 2);
    let c3 = ci32(&mut bw, 3);
    let c5 = ci32(&mut bw, 5);
    let c10 = ci32(&mut bw, 10);
    let c16 = ci32(&mut bw, 16);
    let c20 = ci32(&mut bw, 20);
    let c30 = ci32(&mut bw, 30);
    let c40 = ci32(&mut bw, 40);
    let c_op_tid = ci32(&mut bw, 93);
    let c_op_ch = ci32(&mut bw, 57);
    let c_op_st = ci32(&mut bw, 140);
    let c_undef = nc;
    bw.unabbrev(3, &[]);
    nc += 1;
    bw.unabbrev(1, &[2]); // i8
    let c_i8_uav = nc;
    bw.unabbrev(4, &[encode_sign_rotated(1)]);
    nc += 1;
    let c_i8_mask = nc;
    bw.unabbrev(4, &[encode_sign_rotated(1)]);
    nc += 1;
    bw.unabbrev(1, &[3]); // i1
    let c_i1_false = nc;
    bw.unabbrev(4, &[encode_sign_rotated(0)]);
    nc += 1;
    bw.end_block();

    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[0], "main");
    bw.unabbrev_str(1, &[1], "dx.op.threadId.i32");
    bw.unabbrev_str(1, &[2], "dx.op.createHandle");
    bw.unabbrev_str(1, &[3], "dx.op.rawBufferStore.i32");
    bw.end_block();

    // 13 blocks:
    //   0: entry -> switch (tid urem 3) { 0 -> 1(S0), 1 -> 2(S1), default -> 3(S2) }
    //   1(S0): p0 = phi [0: 1, 3: v2]; v0 = p0 + 1; br (v0 < limit), 2(S1), 4(M1)
    //   2(S1): p1 = phi [0: 2, 1: v0]; v1 = p1 + 2; br (v1 < limit), 3(S2), 4(M1)
    //   3(S2): p2 = phi [0: 3, 2: v1]; v2 = p2 + 3; br (v2 < limit), 1(S0), 4(M1)
    //   4(M1): sm_res = phi [1: v0, 2: v1, 3: v2]; br ((tid & 1) == 0), 5(A), 6(B)
    //   5(A):  a = phi [4: 1, 6: vb]; va = a + 2; br (va < limit2), 6(B), 7(M2)
    //   6(B):  b = phi [4: 3, 5: va]; vb = b + 1; br (vb < limit2), 5(A), 7(M2)
    //   7(M2): r2 = phi [5: va, 6: vb]; switch (tid & 3) { 0->8, 1->9, 2->10, default->11 }
    //   8..11: add constant {10, 20, 30, 40} to r2; br 12(OUT)
    //   12(OUT): sw_irred_res = phi; store (sm_res | (sw_irred_res << 16)) to u0[tid]; ret
    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[13]);
    let mut nv = nc;
    let rel = |t: u64, c: u64| c - t;

    // BB 0
    let tid = nv;
    bw.unabbrev(34, &[0, 0, rel(1, nv), rel(c_op_tid, nv), rel(c0, nv)]);
    nv += 1;
    let h_uav = nv;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(2, nv),
            rel(c_op_ch, nv),
            rel(c_i8_uav, nv),
            rel(c0, nv),
            rel(c0, nv),
            rel(c_i1_false, nv),
        ],
    );
    nv += 1;
    let mode3 = nv;
    bw.unabbrev(2, &[rel(tid, nv), rel(c3, nv), 5]); // tid urem 3
    nv += 1;
    let limit = nv;
    bw.unabbrev(2, &[rel(tid, nv), rel(c5, nv), 0]); // tid + 5
    nv += 1;
    let limit2 = nv;
    bw.unabbrev(2, &[rel(tid, nv), rel(c3, nv), 0]); // tid + 3
    nv += 1;
    bw.unabbrev(12, &[1, nv - mode3, 3, c0, 1, c1, 2]);

    // BB 1 (S0)
    let v2_fwd = nv + 7;
    let p0 = nv;
    bw.phi(1, nv, &[(c1, 0), (v2_fwd, 3)]);
    nv += 1;
    let v0 = nv;
    bw.unabbrev(2, &[rel(p0, nv), rel(c1, nv), 0]);
    nv += 1;
    let cmp0 = nv;
    bw.unabbrev(28, &[rel(v0, nv), rel(limit, nv), 36]);
    nv += 1;
    bw.unabbrev(11, &[2, 4, rel(cmp0, nv)]);

    // BB 2 (S1)
    let p1 = nv;
    bw.phi(1, nv, &[(c2, 0), (v0, 1)]);
    nv += 1;
    let v1 = nv;
    bw.unabbrev(2, &[rel(p1, nv), rel(c2, nv), 0]);
    nv += 1;
    let cmp1 = nv;
    bw.unabbrev(28, &[rel(v1, nv), rel(limit, nv), 36]);
    nv += 1;
    bw.unabbrev(11, &[3, 4, rel(cmp1, nv)]);

    // BB 3 (S2)
    let p2 = nv;
    bw.phi(1, nv, &[(c3, 0), (v1, 2)]);
    nv += 1;
    let v2 = nv;
    assert_eq!(v2, v2_fwd);
    bw.unabbrev(2, &[rel(p2, nv), rel(c3, nv), 0]);
    nv += 1;
    let cmp2 = nv;
    bw.unabbrev(28, &[rel(v2, nv), rel(limit, nv), 36]);
    nv += 1;
    bw.unabbrev(11, &[1, 4, rel(cmp2, nv)]);

    // BB 4 (M1)
    let sm_res = nv;
    bw.phi(1, nv, &[(v0, 1), (v1, 2), (v2, 3)]);
    nv += 1;
    let bit0 = nv;
    bw.unabbrev(2, &[rel(tid, nv), rel(c1, nv), 10]); // tid & 1
    nv += 1;
    let enter_a = nv;
    bw.unabbrev(28, &[rel(bit0, nv), rel(c0, nv), 32]);
    nv += 1;
    bw.unabbrev(11, &[5, 6, rel(enter_a, nv)]);

    // BB 5 (A)
    let vb_fwd = nv + 4;
    let a = nv;
    bw.phi(1, nv, &[(c1, 4), (vb_fwd, 6)]);
    nv += 1;
    let va = nv;
    bw.unabbrev(2, &[rel(a, nv), rel(c2, nv), 0]);
    nv += 1;
    let ca = nv;
    bw.unabbrev(28, &[rel(va, nv), rel(limit2, nv), 36]);
    nv += 1;
    bw.unabbrev(11, &[6, 7, rel(ca, nv)]);

    // BB 6 (B)
    let b = nv;
    bw.phi(1, nv, &[(c3, 4), (va, 5)]);
    nv += 1;
    let vb = nv;
    assert_eq!(vb, vb_fwd);
    bw.unabbrev(2, &[rel(b, nv), rel(c1, nv), 0]);
    nv += 1;
    let cb = nv;
    bw.unabbrev(28, &[rel(vb, nv), rel(limit2, nv), 36]);
    nv += 1;
    bw.unabbrev(11, &[5, 7, rel(cb, nv)]);

    // BB 7 (M2)
    let r2 = nv;
    bw.phi(1, nv, &[(va, 5), (vb, 6)]);
    nv += 1;
    let sel4 = nv;
    bw.unabbrev(2, &[rel(tid, nv), rel(c3, nv), 10]); // tid & 3
    nv += 1;
    bw.unabbrev(12, &[1, nv - sel4, 11, c0, 8, c1, 9, c2, 10]);

    // BB 8..11
    let mut arm_vals = Vec::with_capacity(4);
    for addend in [c10, c20, c30, c40] {
        let av = nv;
        bw.unabbrev(2, &[rel(r2, nv), rel(addend, nv), 0]);
        nv += 1;
        bw.unabbrev(11, &[12]);
        arm_vals.push(av);
    }

    // BB 12 (OUT)
    let sw_irred_res = nv;
    bw.phi(
        1,
        nv,
        &[
            (arm_vals[0], 8),
            (arm_vals[1], 9),
            (arm_vals[2], 10),
            (arm_vals[3], 11),
        ],
    );
    nv += 1;
    let sh = nv;
    bw.unabbrev(2, &[rel(sw_irred_res, nv), rel(c16, nv), 7]);
    nv += 1;
    let packed = nv;
    bw.unabbrev(2, &[rel(sm_res, nv), rel(sh, nv), 11]);
    nv += 1;
    let off = nv;
    bw.unabbrev(2, &[rel(tid, nv), rel(c2, nv), 7]);
    nv += 1;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(3, nv),
            rel(c_op_st, nv),
            rel(h_uav, nv),
            rel(off, nv),
            rel(c0, nv),
            rel(packed, nv),
            rel(c_undef, nv),
            rel(c_undef, nv),
            rel(c_undef, nv),
            rel(c_i8_mask, nv),
        ],
    );
    bw.unabbrev(10, &[]);
    bw.end_block();
    bw.end_block();
    build_dxbc_container(&[(b"DXIL", &build_dxil_chunk(5, 6, 0, &bw.finish()))])
}

#[test]
fn cfg_switch_irred_vk_shader_validates() {
    use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
    let nyrs_meta = NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    };
    let dxbc = build_switch_irred_vk_dxbc();
    let spv = compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, Some(&nyrs_meta))
        .expect("compile switch + irreducible VK E2E shader");
    assert_structured_spirv_invariants("switch_irred_vk_e2e_shader", &spv);
    assert_phi_predecessors_complete("switch_irred_vk_e2e_shader", &spv);
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD"]
fn cfg_switch_irred_vk_e2e() {
    let dxbc = build_switch_irred_vk_dxbc();
    let sim = |tid: u32| -> u32 {
        let limit = tid + 5;
        let mut sm = match tid % 3 {
            0 => (0u32, 1u32),
            1 => (1u32, 2u32),
            _ => (2u32, 3u32),
        };
        let sm_res = loop {
            match sm.0 {
                0 => {
                    let v = sm.1 + 1;
                    if v < limit {
                        sm = (1, v);
                    } else {
                        break v;
                    }
                }
                1 => {
                    let v = sm.1 + 2;
                    if v < limit {
                        sm = (2, v);
                    } else {
                        break v;
                    }
                }
                _ => {
                    let v = sm.1 + 3;
                    if v < limit {
                        sm = (0, v);
                    } else {
                        break v;
                    }
                }
            }
        };

        let limit2 = tid + 3;
        let mut cur = if (tid & 1) == 0 {
            (0u32, 1u32)
        } else {
            (1u32, 3u32)
        };
        let r2 = loop {
            match cur.0 {
                0 => {
                    let v = cur.1 + 2;
                    if v < limit2 {
                        cur = (1, v);
                    } else {
                        break v;
                    }
                }
                _ => {
                    let v = cur.1 + 1;
                    if v < limit2 {
                        cur = (0, v);
                    } else {
                        break v;
                    }
                }
            }
        };
        let sw_irred_res = r2
            + match tid & 3 {
                0 => 10,
                1 => 20,
                2 => 30,
                _ => 40,
            };
        sm_res | (sw_irred_res << 16)
    };
    let expected: [u32; 8] = std::array::from_fn(|i| sim(i as u32));
    run_vk_uav8_e2e("cfg_switch_irred_vk_e2e", &dxbc, expected);
}

/// Synthetic DXIL compute shader containing a `switch` directly inside a
/// 2-entry irreducible loop `{1(A), 2(B)}`, where `case 0` jumps directly to
/// entry `2(B)`, `case 1` stays forward via `3(C) -> 2(B)`, and `default`
/// exits to `4(M)`. Stores the resulting `OpPhi` value to `u0[tid]`.
fn build_direct_switch_irred_vk_dxbc() -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.enter_subblock(8, 4);
    bw.enter_subblock(17, 4);
    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(7, &[8]); // 2: i8
    bw.unabbrev(7, &[1]); // 3: i1
    bw.unabbrev(18, &[1, 0]); // 4: handle
    bw.unabbrev(21, &[0, 0]); // 5: void()
    bw.unabbrev(21, &[0, 1, 1, 1]); // 6: tid
    bw.unabbrev(21, &[0, 4, 1, 2, 1, 1, 3]); // 7: createHandle
    bw.unabbrev(21, &[0, 0, 1, 4, 1, 1, 1, 1, 1, 1, 1, 2]); // 8: rawBufferStore.i32
    bw.end_block();

    bw.unabbrev(8, &[5, 0, 0, 0]);
    bw.unabbrev(8, &[6, 0, 1, 0]);
    bw.unabbrev(8, &[7, 0, 1, 0]);
    bw.unabbrev(8, &[8, 0, 1, 0]);

    bw.enter_subblock(11, 4);
    bw.unabbrev(1, &[1]); // i32
    let mut nc = 4u64;
    let mut ci32 = |bw: &mut BitWriter, v: i64| {
        let id = nc;
        bw.unabbrev(4, &[encode_sign_rotated(v)]);
        nc += 1;
        id
    };
    let c0 = ci32(&mut bw, 0);
    let c1 = ci32(&mut bw, 1);
    let c2 = ci32(&mut bw, 2);
    let c3 = ci32(&mut bw, 3);
    let c8 = ci32(&mut bw, 8);
    let c_op_tid = ci32(&mut bw, 93);
    let c_op_ch = ci32(&mut bw, 57);
    let c_op_st = ci32(&mut bw, 140);
    let c_undef = nc;
    bw.unabbrev(3, &[]);
    nc += 1;
    bw.unabbrev(1, &[2]); // i8
    let c_i8_uav = nc;
    bw.unabbrev(4, &[encode_sign_rotated(1)]);
    nc += 1;
    let c_i8_mask = nc;
    bw.unabbrev(4, &[encode_sign_rotated(1)]);
    nc += 1;
    bw.unabbrev(1, &[3]); // i1
    let c_i1_false = nc;
    bw.unabbrev(4, &[encode_sign_rotated(0)]);
    nc += 1;
    bw.end_block();

    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[0], "main");
    bw.unabbrev_str(1, &[1], "dx.op.threadId.i32");
    bw.unabbrev_str(1, &[2], "dx.op.createHandle");
    bw.unabbrev_str(1, &[3], "dx.op.rawBufferStore.i32");
    bw.end_block();

    // Blocks:
    //   0: br ((tid & 1) == 0), 1(A), 2(B)
    //   1(A): a = phi [0: 1, 2: vb]; va = a + 1;
    //         switch (va & 3) { 0 -> 2(B), 1 -> 3(C), default -> 4(M) }
    //   2(B): b = phi [0: 2, 1: va, 3: vc]; vb = b + 2; br (vb < limit), 1(A), 4(M)
    //   3(C): vc = va + 3; br 2(B)
    //   4(M): r = phi [1: va, 2: vb]; store r to u0[tid]; ret
    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[5]);
    let mut nv = nc;
    let rel = |t: u64, c: u64| c - t;

    let tid = nv;
    bw.unabbrev(34, &[0, 0, rel(1, nv), rel(c_op_tid, nv), rel(c0, nv)]);
    nv += 1;
    let h_uav = nv;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(2, nv),
            rel(c_op_ch, nv),
            rel(c_i8_uav, nv),
            rel(c0, nv),
            rel(c0, nv),
            rel(c_i1_false, nv),
        ],
    );
    nv += 1;
    let bit0 = nv;
    bw.unabbrev(2, &[rel(tid, nv), rel(c1, nv), 10]); // tid & 1
    nv += 1;
    let enter_a = nv;
    bw.unabbrev(28, &[rel(bit0, nv), rel(c0, nv), 32]); // == 0
    nv += 1;
    let limit = nv;
    bw.unabbrev(2, &[rel(tid, nv), rel(c8, nv), 0]); // tid + 8
    nv += 1;
    bw.unabbrev(11, &[1, 2, rel(enter_a, nv)]);

    // BB 1 (A)
    let vb_fwd = nv + 4;
    let vc_fwd = nv + 6;
    let a = nv;
    bw.phi(1, nv, &[(c1, 0), (vb_fwd, 2)]);
    nv += 1;
    let va = nv;
    bw.unabbrev(2, &[rel(a, nv), rel(c1, nv), 0]); // a + 1
    nv += 1;
    let sel = nv;
    bw.unabbrev(2, &[rel(va, nv), rel(c3, nv), 10]); // va & 3
    nv += 1;
    bw.unabbrev(12, &[1, nv - sel, 4, c0, 2, c1, 3]);

    // BB 2 (B)
    let b = nv;
    bw.phi(1, nv, &[(c2, 0), (va, 1), (vc_fwd, 3)]);
    nv += 1;
    let vb = nv;
    assert_eq!(vb, vb_fwd);
    bw.unabbrev(2, &[rel(b, nv), rel(c2, nv), 0]); // b + 2
    nv += 1;
    let cb = nv;
    bw.unabbrev(28, &[rel(vb, nv), rel(limit, nv), 36]); // vb < limit
    nv += 1;
    bw.unabbrev(11, &[1, 4, rel(cb, nv)]);

    // BB 3 (C)
    let vc = nv;
    assert_eq!(vc, vc_fwd);
    bw.unabbrev(2, &[rel(va, nv), rel(c3, nv), 0]); // va + 3
    nv += 1;
    bw.unabbrev(11, &[2]);

    // BB 4 (M)
    let r = nv;
    bw.phi(1, nv, &[(va, 1), (vb, 2)]);
    nv += 1;
    let off = nv;
    bw.unabbrev(2, &[rel(tid, nv), rel(c2, nv), 7]); // tid << 2
    nv += 1;
    bw.unabbrev(
        34,
        &[
            0,
            0,
            rel(3, nv),
            rel(c_op_st, nv),
            rel(h_uav, nv),
            rel(off, nv),
            rel(c0, nv),
            rel(r, nv),
            rel(c_undef, nv),
            rel(c_undef, nv),
            rel(c_undef, nv),
            rel(c_i8_mask, nv),
        ],
    );
    bw.unabbrev(10, &[]);
    bw.end_block();
    bw.end_block();
    build_dxbc_container(&[(b"DXIL", &build_dxil_chunk(5, 6, 0, &bw.finish()))])
}

#[test]
fn cfg_direct_switch_irred_vk_shader_validates() {
    use nyxia_d3d12::root_sig::{NyrsRootSignature, RootParamMeta};
    let nyrs_meta = NyrsRootSignature {
        parameters: vec![RootParamMeta::Uav {
            shader_register: 0,
            register_space: 0,
        }],
        static_samplers: Vec::new(),
    };
    let dxbc = build_direct_switch_irred_vk_dxbc();
    let spv = compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, Some(&nyrs_meta))
        .expect("compile direct case-to-entry switch in irreducible loop shader");
    assert_structured_spirv_invariants("direct_switch_irred_vk_e2e_shader", &spv);
    assert_phi_predecessors_complete("direct_switch_irred_vk_e2e_shader", &spv);
}

#[test]
#[ignore = "requires Vulkan 1.3 ICD"]
fn cfg_direct_switch_irred_vk_e2e() {
    let dxbc = build_direct_switch_irred_vk_dxbc();
    let sim = |tid: u32| -> u32 {
        let limit = tid + 8;
        let mut state = if (tid & 1) == 0 {
            (0u32, 1u32)
        } else {
            (1u32, 2u32)
        };
        loop {
            match state.0 {
                0 => {
                    let va = state.1 + 1;
                    match va & 3 {
                        0 => state = (1, va),
                        1 => state = (1, va + 3),
                        _ => break va,
                    }
                }
                _ => {
                    let vb = state.1 + 2;
                    if vb < limit {
                        state = (0, vb);
                    } else {
                        break vb;
                    }
                }
            }
        }
    };
    let expected: [u32; 8] = std::array::from_fn(|i| sim(i as u32));
    run_vk_uav8_e2e("cfg_direct_switch_irred_vk_e2e", &dxbc, expected);
}
