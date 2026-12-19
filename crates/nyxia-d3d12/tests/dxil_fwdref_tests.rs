//! Clean-room unit tests for LLVM 3.7 DXIL forward-referenced relative value IDs
//! and value-type pairs in function bodies (Issue #247).

use gantry_host_api::pipeline::ShaderStage;
use nyxia_d3d12::dxbc::DXBC_MAGIC;
use nyxia_d3d12::dxil::{
    DXIL_MAGIC, LLVM_BITCODE_MAGIC, compile_dxil_to_spirv, parse_dxil_bitcode,
    parse_dxil_program_header,
};
use nyxia_d3d12::shader::{SPIRV_MAGIC, ShaderBridgeError};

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
            } else {
                self.write_bits(chunk | cont, width);
            }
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

    fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

/// LLVM 3.7 32-bit unsigned wrapping relative encoding.
fn rel_u32(target: usize, next_val: usize) -> u64 {
    (next_val as u32).wrapping_sub(target as u32) as u64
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
    out.extend_from_slice(&DXBC_MAGIC);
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

fn validate_with_spirv_val(name: &str, spv: &[u32]) {
    assert!(spv.len() >= 5, "{name}: SPIR-V too short");
    assert_eq!(spv[0], SPIRV_MAGIC, "{name}: bad SPIR-V magic");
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
    let path = std::env::temp_dir().join(format!("nyxia_fwdref_{name}.spv"));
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
    let _ = std::fs::remove_file(&path);
    assert!(
        out.status.success(),
        "spirv-val failed for {name}:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

// Type table layout used by `build_cs_with_body`:
// 0: void
// 1: i32
// 2: f32
// 3: i1
// 4: i32*
// 5: f32*
// 6: [4 x i32]
// 7: [4 x i32]*
// 8: fn void()
// 9: fn i32(i32, i32)           (@dx.op.threadId.i32)
// 10: fn i32()                  (optional helper)
// 11: fn i32()*                 (pointer to fn i32())
const TY_VOID: u64 = 0;
const TY_I32: u64 = 1;
const TY_F32: u64 = 2;
const TY_I1: u64 = 3;
const TY_PTR_I32: u64 = 4;
const TY_ARR4_I32: u64 = 5;
const TY_PTR_ARR4_I32: u64 = 6;
const TY_FN_VOID: u64 = 7;
const TY_FN_TID: u64 = 8;
const TY_FN_RET_I32: u64 = 9;
const TY_PTR_FN_RET_I32: u64 = 10;

// Global value table layout in `build_cs_with_body`:
// 0: @dx.op.threadId.i32
// 1: @main
// 2: i32 0
// 3: i32 1
// 4: i32 2
// 5: i32 93
// 6: i1 true
const FN_TID: usize = 0;
const FN_MAIN: usize = 1;
const C0: usize = 2;
const C1: usize = 3;
const C2: usize = 4;
const C93: usize = 5;
const C_TRUE: usize = 6;
const FIRST_LOCAL: usize = 7;

fn build_cs_bitcode(num_blocks: u64, emit_body: impl FnOnce(&mut BitWriter)) -> Vec<u8> {
    let mut bw = BitWriter::new();
    bw.enter_subblock(8, 4); // MODULE_BLOCK_ID

    bw.enter_subblock(17, 4); // TYPE_BLOCK_ID_NEW
    bw.unabbrev(1, &[11]); // NUMENTRY
    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(3, &[]); // 2: f32
    bw.unabbrev(7, &[1]); // 3: i1
    bw.unabbrev(8, &[TY_I32, 0]); // 4: i32*
    bw.unabbrev(11, &[4, TY_I32]); // 5: [4 x i32]
    bw.unabbrev(8, &[TY_ARR4_I32, 0]); // 6: [4 x i32]*
    bw.unabbrev(21, &[0, TY_VOID]); // 7: void()
    bw.unabbrev(21, &[0, TY_I32, TY_I32, TY_I32]); // 8: i32(i32, i32)
    bw.unabbrev(21, &[0, TY_I32]); // 9: i32()
    bw.unabbrev(8, &[TY_FN_RET_I32, 0]); // 10: i32()*
    bw.end_block();

    // Functions
    bw.unabbrev(8, &[TY_FN_TID, 0, 1, 0, 0, 0]); // 0: proto @dx.op.threadId.i32
    bw.unabbrev(8, &[TY_FN_VOID, 0, 0, 0, 0, 0]); // 1: def @main

    // CONSTANTS_BLOCK (11)
    bw.enter_subblock(11, 4);
    bw.unabbrev(1, &[TY_I32]);
    bw.unabbrev(4, &[0]); // 2: i32 0
    bw.unabbrev(4, &[2]); // 3: i32 1
    bw.unabbrev(4, &[4]); // 4: i32 2
    bw.unabbrev(4, &[93 << 1]); // 5: i32 93
    bw.unabbrev(1, &[TY_I1]);
    bw.unabbrev(4, &[2]); // 6: i1 true
    bw.end_block();

    // VALUE_SYMTAB_BLOCK (14)
    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[FN_TID as u64], "dx.op.threadId.i32");
    bw.unabbrev_str(1, &[FN_MAIN as u64], "main");
    bw.end_block();

    // METADATA_BLOCK (15)
    bw.enter_subblock(15, 4);
    bw.unabbrev(2, &[TY_FN_VOID, FN_MAIN as u64]); // md 0: @main
    bw.unabbrev_str(1, &[], "main"); // md 1: "main"
    bw.unabbrev(3, &[1, 2, 0, 0, 0]); // md 2: entry point
    bw.unabbrev_str(4, &[], "dx.entryPoints"); // name
    bw.unabbrev(10, &[2]); // named md
    bw.end_block();

    // FUNCTION_BLOCK (12) for @main
    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[num_blocks]); // DECLAREBLOCKS
    emit_body(&mut bw);
    bw.end_block();

    bw.end_block(); // MODULE_BLOCK_ID
    bw.finish()
}

fn cs_dxbc_from_bitcode(bitcode: Vec<u8>) -> Vec<u8> {
    let dxil = build_dxil_chunk(5, 6, 0, &bitcode);
    build_dxbc_container(&[(b"DXIL", &dxil)])
}

fn compile_and_validate(name: &str, num_blocks: u64, emit_body: impl FnOnce(&mut BitWriter)) {
    let dxbc = cs_dxbc_from_bitcode(build_cs_bitcode(num_blocks, emit_body));
    let spv = compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None)
        .unwrap_or_else(|e| panic!("{name}: compile failed: {e:?}"));
    validate_with_spirv_val(name, &spv);
}

fn expect_malformed(name: &str, res: Result<Vec<u32>, ShaderBridgeError>) {
    match res {
        Err(ShaderBridgeError::Malformed(_)) => {}
        other => panic!("{name}: expected Err(Malformed(_)), got {other:?}"),
    }
}

fn emit_tid(bw: &mut BitWriter, nv: &mut usize) -> usize {
    let id = *nv;
    bw.unabbrev(
        34,
        &[0, 0, rel_u32(FN_TID, id), rel_u32(C93, id), rel_u32(C0, id)],
    );
    *nv += 1;
    id
}

#[test]
fn fwdref_binop_lhs_and_rhs_dominating_block() {
    // CFG: bb0 -> bb2 (produces v_a, v_b) -> bb1 (consumes v_a as lhs vtp, v_b as rhs rel)
    compile_and_validate("binop_fwd", 3, |bw| {
        let mut nv = FIRST_LOCAL;
        // bb0:
        let tid = emit_tid(bw, &mut nv);
        bw.unabbrev(11, &[2]); // br bb2

        // bb1 (index 1, dominated by bb2):
        let v_a = nv + 1;
        let v_b = nv + 2;
        // binop add i32 %v_a (fwd vtp), %v_b (fwd rel)
        bw.unabbrev(2, &[rel_u32(v_a, nv), TY_I32, rel_u32(v_b, nv), 0]);
        nv += 1;
        bw.unabbrev(10, &[]); // ret void

        // bb2 (index 2, dominates bb1):
        assert_eq!(nv, v_a);
        bw.unabbrev(2, &[rel_u32(tid, nv), rel_u32(C1, nv), 0]);
        nv += 1;
        assert_eq!(nv, v_b);
        bw.unabbrev(2, &[rel_u32(tid, nv), rel_u32(C2, nv), 0]);
        bw.unabbrev(11, &[1]); // br bb1
    });
}

#[test]
fn fwdref_cast_dominating_block() {
    compile_and_validate("cast_fwd", 3, |bw| {
        let mut nv = FIRST_LOCAL;
        let tid = emit_tid(bw, &mut nv);
        bw.unabbrev(11, &[2]); // br bb2

        // bb1: uitofp i32 %v_a (fwd vtp) to float
        let v_a = nv + 1;
        bw.unabbrev(3, &[rel_u32(v_a, nv), TY_I32, TY_F32, 6]);
        nv += 1;
        bw.unabbrev(10, &[]);

        // bb2:
        assert_eq!(nv, v_a);
        bw.unabbrev(2, &[rel_u32(tid, nv), rel_u32(C1, nv), 0]);
        bw.unabbrev(11, &[1]);
    });
}

#[test]
fn fwdref_cmp2_lhs_and_rhs_dominating_block() {
    compile_and_validate("cmp2_fwd", 3, |bw| {
        let mut nv = FIRST_LOCAL;
        let tid = emit_tid(bw, &mut nv);
        bw.unabbrev(11, &[2]); // br bb2

        // bb1: icmp eq i32 %v_a (fwd vtp), %v_b (fwd rel)
        let v_a = nv + 1;
        let v_b = nv + 2;
        bw.unabbrev(28, &[rel_u32(v_a, nv), TY_I32, rel_u32(v_b, nv), 32]);
        nv += 1;
        bw.unabbrev(10, &[]);

        // bb2:
        assert_eq!(nv, v_a);
        bw.unabbrev(2, &[rel_u32(tid, nv), rel_u32(C1, nv), 0]);
        nv += 1;
        assert_eq!(nv, v_b);
        bw.unabbrev(2, &[rel_u32(tid, nv), rel_u32(C2, nv), 0]);
        bw.unabbrev(11, &[1]);
    });
}

#[test]
fn fwdref_vselect_tval_fval_and_cond_dominating_block() {
    compile_and_validate("vselect_fwd", 3, |bw| {
        let mut nv = FIRST_LOCAL;
        let tid = emit_tid(bw, &mut nv);
        bw.unabbrev(11, &[2]); // br bb2

        // bb1: select i1 %v_cond (fwd vtp), i32 %v_t (fwd vtp), i32 %v_f (fwd rel)
        let v_t = nv + 1;
        let v_f = nv + 2;
        let v_cond = nv + 3;
        bw.unabbrev(
            29,
            &[
                rel_u32(v_t, nv),
                TY_I32,
                rel_u32(v_f, nv),
                rel_u32(v_cond, nv),
                TY_I1,
            ],
        );
        nv += 1;
        bw.unabbrev(10, &[]);

        // bb2:
        assert_eq!(nv, v_t);
        bw.unabbrev(2, &[rel_u32(tid, nv), rel_u32(C1, nv), 0]);
        nv += 1;
        assert_eq!(nv, v_f);
        bw.unabbrev(2, &[rel_u32(tid, nv), rel_u32(C2, nv), 0]);
        nv += 1;
        assert_eq!(nv, v_cond);
        bw.unabbrev(28, &[rel_u32(tid, nv), rel_u32(C0, nv), 32]);
        bw.unabbrev(11, &[1]);
    });
}

#[test]
fn fwdref_load_legacy_and_typed_dominating_block() {
    // Legacy 3-word LOAD ([ptr_vtp, align, isVolatile]) with forward-ref ptr.
    compile_and_validate("load_legacy_fwd", 3, |bw| {
        let mut nv = FIRST_LOCAL;
        bw.unabbrev(11, &[2]); // br bb2

        // bb1: legacy load from forward-ref alloca ptr
        let v_ptr = nv + 1;
        bw.unabbrev(20, &[rel_u32(v_ptr, nv), TY_PTR_I32, 0, 0]);
        nv += 1;
        bw.unabbrev(10, &[]);

        // bb2: alloca i32 (explicit_type bit 6 set)
        assert_eq!(nv, v_ptr);
        bw.unabbrev(19, &[TY_I32, TY_I32, C1 as u64, 0x40]);
        nv += 1;
        bw.unabbrev(44, &[rel_u32(v_ptr, nv), rel_u32(C1, nv), 0, 0]);
        bw.unabbrev(11, &[1]);
    });

    // Typed 4-word LOAD ([ptr_vtp, loaded_ty, align, isVolatile]) with forward-ref ptr.
    compile_and_validate("load_typed_fwd", 3, |bw| {
        let mut nv = FIRST_LOCAL;
        bw.unabbrev(11, &[2]); // br bb2

        // bb1: typed load from forward-ref alloca ptr
        let v_ptr = nv + 1;
        bw.unabbrev(20, &[rel_u32(v_ptr, nv), TY_PTR_I32, TY_I32, 0, 0]);
        nv += 1;
        bw.unabbrev(10, &[]);

        // bb2:
        assert_eq!(nv, v_ptr);
        bw.unabbrev(19, &[TY_I32, TY_I32, C1 as u64, 0x40]);
        nv += 1;
        bw.unabbrev(44, &[rel_u32(v_ptr, nv), rel_u32(C2, nv), 0, 0]);
        bw.unabbrev(11, &[1]);
    });
}

#[test]
fn fwdref_store_and_store_old_dominating_block() {
    // FUNC_CODE_INST_STORE (44): both ptr and val are value-type pairs.
    compile_and_validate("store_fwd", 3, |bw| {
        let mut nv = FIRST_LOCAL;
        let tid = emit_tid(bw, &mut nv);
        bw.unabbrev(11, &[2]); // br bb2

        // bb1: store i32 %v_val (fwd vtp), i32* %v_ptr (fwd vtp)
        // Note: store is void so nv == v_ptr -> enc = 0 (forward ref)!
        let v_ptr = nv;
        let v_val = nv + 1;
        bw.unabbrev(
            44,
            &[
                rel_u32(v_ptr, nv),
                TY_PTR_I32,
                rel_u32(v_val, nv),
                TY_I32,
                0,
                0,
            ],
        );
        bw.unabbrev(10, &[]);

        // bb2:
        assert_eq!(nv, v_ptr);
        bw.unabbrev(19, &[TY_I32, TY_I32, C1 as u64, 0x40]);
        nv += 1;
        assert_eq!(nv, v_val);
        bw.unabbrev(2, &[rel_u32(tid, nv), rel_u32(C1, nv), 0]);
        bw.unabbrev(11, &[1]);
    });

    // FUNC_CODE_INST_STORE_OLD (24): ptr is value-type pair, val is single-word wrapping rel.
    compile_and_validate("store_old_fwd", 3, |bw| {
        let mut nv = FIRST_LOCAL;
        let tid = emit_tid(bw, &mut nv);
        bw.unabbrev(11, &[2]); // br bb2

        let v_ptr = nv;
        let v_val = nv + 1;
        bw.unabbrev(
            24,
            &[rel_u32(v_ptr, nv), TY_PTR_I32, rel_u32(v_val, nv), 0, 0],
        );
        bw.unabbrev(10, &[]);

        assert_eq!(nv, v_ptr);
        bw.unabbrev(19, &[TY_I32, TY_I32, C1 as u64, 0x40]);
        nv += 1;
        assert_eq!(nv, v_val);
        bw.unabbrev(2, &[rel_u32(tid, nv), rel_u32(C2, nv), 0]);
        bw.unabbrev(11, &[1]);
    });
}

#[test]
fn fwdref_gep_ptr_and_index_dominating_block() {
    compile_and_validate("gep_fwd", 3, |bw| {
        let mut nv = FIRST_LOCAL;
        let tid = emit_tid(bw, &mut nv);
        bw.unabbrev(11, &[2]); // br bb2

        // bb1: gep inbounds [4 x i32], [4 x i32]* %v_arr (fwd vtp), i32 0 (back), i32 %v_idx (fwd vtp)
        let v_arr = nv + 2;
        let v_idx = nv + 3;
        let gep = nv;
        bw.unabbrev(
            43,
            &[
                1,
                TY_ARR4_I32,
                rel_u32(v_arr, nv),
                TY_PTR_ARR4_I32,
                rel_u32(C0, nv),
                rel_u32(v_idx, nv),
                TY_I32,
            ],
        );
        nv += 1;
        bw.unabbrev(20, &[rel_u32(gep, nv), TY_I32, 0, 0]);
        nv += 1;
        bw.unabbrev(10, &[]);

        // bb2:
        assert_eq!(nv, v_arr);
        bw.unabbrev(19, &[TY_ARR4_I32, TY_I32, C1 as u64, 0x40]);
        nv += 1;
        assert_eq!(nv, v_idx);
        bw.unabbrev(2, &[rel_u32(tid, nv), rel_u32(C1, nv), 0]);
        bw.unabbrev(11, &[1]);
    });
}

#[test]
fn fwdref_call_arg_dominating_block() {
    compile_and_validate("call_arg_fwd", 3, |bw| {
        let mut nv = FIRST_LOCAL;
        let tid = emit_tid(bw, &mut nv);
        bw.unabbrev(11, &[2]); // br bb2

        // bb1: call @dx.op.threadId.i32(93, %v_axis (fwd rel))
        let v_axis = nv + 1;
        bw.unabbrev(
            34,
            &[
                0,
                0,
                rel_u32(FN_TID, nv),
                rel_u32(C93, nv),
                rel_u32(v_axis, nv),
            ],
        );
        nv += 1;
        bw.unabbrev(10, &[]);

        // bb2:
        assert_eq!(nv, v_axis);
        bw.unabbrev(2, &[rel_u32(tid, nv), rel_u32(C0, nv), 0]);
        bw.unabbrev(11, &[1]);
    });
}

#[test]
fn fwdref_call_callee_parses_with_explicit_ptr_ty() {
    // Verify CALL (has_fnty = 0) consumes the explicit callee pointer type word
    // when callee is a forward reference, deriving the exact return type (`i32`).
    let bitcode = build_cs_bitcode(3, |bw| {
        let mut nv = FIRST_LOCAL;
        bw.unabbrev(11, &[2]); // br bb2

        // bb1: call i32 %v_callee (fwd vtp with TY_PTR_FN_RET_I32)
        // If ret_ty were wrongly decoded as void, nv would not advance and
        // `v_callee` would be off by one at END_BLOCK validation!
        let v_callee = nv + 1;
        bw.unabbrev(34, &[0, 0, rel_u32(v_callee, nv), TY_PTR_FN_RET_I32]);
        nv += 1;
        bw.unabbrev(10, &[]);

        // bb2: define placeholder value at v_callee so bounds check passes.
        assert_eq!(nv, v_callee);
        bw.unabbrev(19, &[TY_I32, TY_I32, C1 as u64, 0x40]);
        bw.unabbrev(11, &[1]);
    });
    let dxbc = cs_dxbc_from_bitcode(bitcode);
    let (header, bc) = parse_dxil_program_header(&dxbc[32 + 4 + 8..]).expect("header");
    let module = parse_dxil_bitcode(header, bc).expect("parse forward-ref callee");
    assert_eq!(module.header.stage, ShaderStage::Compute);
}

#[test]
fn fwdref_br_cond_dominating_block() {
    // CFG: bb0 -> bb2 (computes cond) -> bb1 (br cond, bb3, bb4) -> {bb3, bb4}: ret
    compile_and_validate("br_cond_fwd", 5, |bw| {
        let mut nv = FIRST_LOCAL;
        let tid = emit_tid(bw, &mut nv);
        bw.unabbrev(11, &[2]); // br bb2

        // bb1: conditional branch on forward-ref i1 cond defined in bb2 (enc = 0).
        let v_cond = nv;
        bw.unabbrev(11, &[3, 4, rel_u32(v_cond, nv)]);

        // bb2:
        assert_eq!(nv, v_cond);
        bw.unabbrev(28, &[rel_u32(tid, nv), rel_u32(C0, nv), 32]);
        bw.unabbrev(11, &[1]); // br bb1

        // bb3:
        bw.unabbrev(10, &[]);
        // bb4:
        bw.unabbrev(10, &[]);
    });
}

#[test]
fn fwdref_switch_cond_dominating_block() {
    // CFG: bb0 -> bb2 (computes i32 sel) -> bb1 (switch sel, bb3 [0 -> bb4])
    compile_and_validate("switch_cond_fwd", 5, |bw| {
        let mut nv = FIRST_LOCAL;
        let tid = emit_tid(bw, &mut nv);
        bw.unabbrev(11, &[2]); // br bb2

        // bb1: switch on forward-ref i32 defined in bb2 (enc = 0).
        let v_sel = nv;
        bw.unabbrev(12, &[TY_I32, rel_u32(v_sel, nv), 3, C0 as u64, 4]);

        // bb2:
        assert_eq!(nv, v_sel);
        bw.unabbrev(2, &[rel_u32(tid, nv), rel_u32(C1, nv), 0]);
        bw.unabbrev(11, &[1]); // br bb1

        // bb3:
        bw.unabbrev(10, &[]);
        // bb4:
        bw.unabbrev(10, &[]);
    });
}

#[test]
fn fwdref_ret_helper_dominating_block() {
    // Helper function returns i32 from bb2 in bb1 via forward-ref RET, called by @main.
    let mut bw = BitWriter::new();
    bw.enter_subblock(8, 4);

    bw.enter_subblock(17, 4);
    bw.unabbrev(1, &[6]);
    bw.unabbrev(2, &[]); // 0: void
    bw.unabbrev(7, &[32]); // 1: i32
    bw.unabbrev(7, &[1]); // 2: i1
    bw.unabbrev(21, &[0, 0]); // 3: void()
    bw.unabbrev(21, &[0, 1]); // 4: i32()
    bw.unabbrev(21, &[0, 1, 1, 1]); // 5: i32(i32, i32)
    bw.end_block();

    bw.unabbrev(8, &[5, 0, 1, 0, 0, 0]); // 0: proto @dx.op.threadId.i32
    bw.unabbrev(8, &[4, 0, 0, 0, 0, 0]); // 1: def @helper -> i32
    bw.unabbrev(8, &[3, 0, 0, 0, 0, 0]); // 2: def @main -> void

    bw.enter_subblock(11, 4);
    bw.unabbrev(1, &[1]);
    bw.unabbrev(4, &[0]); // 3: i32 0
    bw.unabbrev(4, &[2]); // 4: i32 1
    bw.unabbrev(4, &[93 << 1]); // 5: i32 93
    bw.end_block();

    bw.enter_subblock(14, 4);
    bw.unabbrev_str(1, &[0], "dx.op.threadId.i32");
    bw.unabbrev_str(1, &[1], "helper");
    bw.unabbrev_str(1, &[2], "main");
    bw.end_block();

    bw.enter_subblock(15, 4);
    bw.unabbrev(2, &[3, 2]);
    bw.unabbrev_str(1, &[], "main");
    bw.unabbrev(3, &[1, 2, 0, 0, 0]);
    bw.unabbrev_str(4, &[], "dx.entryPoints");
    bw.unabbrev(10, &[2]);
    bw.end_block();

    // @helper body: bb0 -> bb2 (defines v_ret) -> bb1 (ret v_ret)
    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[3]);
    let mut nv = 6usize;
    let tid = nv;
    bw.unabbrev(34, &[0, 0, rel_u32(0, nv), rel_u32(5, nv), rel_u32(3, nv)]);
    nv += 1;
    bw.unabbrev(11, &[2]); // bb0 -> bb2
    let v_ret = nv;
    bw.unabbrev(10, &[1, rel_u32(v_ret, nv)]); // bb1: ret i32 %v_ret (enc = 0)
    bw.unabbrev(2, &[rel_u32(tid, nv), rel_u32(4, nv), 0]); // bb2: %v_ret = add %tid, 1
    bw.unabbrev(11, &[1]); // bb2 -> bb1
    bw.end_block();

    // @main body: calls @helper()
    bw.enter_subblock(12, 4);
    bw.unabbrev(1, &[1]);
    let nv = 6usize;
    bw.unabbrev(34, &[0, 0, rel_u32(1, nv)]);
    bw.unabbrev(10, &[]);
    bw.end_block();

    bw.end_block();
    let dxbc = cs_dxbc_from_bitcode(bw.finish());
    let spv = compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None)
        .expect("helper forward-ref ret compiles");
    validate_with_spirv_val("ret_helper_fwd", &spv);
}

#[test]
fn fwdref_truncated_value_type_pair_rejected() {
    let cases: &[(&str, u64, &[u64])] = &[
        ("binop_lhs", 2, &[0]),
        ("cast_val", 3, &[0]),
        ("cmp2_lhs", 28, &[0]),
        ("vselect_tval", 29, &[0]),
        (
            "vselect_cond",
            29,
            &[rel_u32(C1, FIRST_LOCAL), rel_u32(C0, FIRST_LOCAL), 0],
        ),
        ("gep_ptr", 43, &[1, TY_ARR4_I32, 0]),
        (
            "gep_idx",
            43,
            &[1, TY_ARR4_I32, rel_u32(C0, FIRST_LOCAL), 0],
        ),
        ("load_ptr", 20, &[0]),
        ("store_ptr", 44, &[0]),
        ("store_val", 44, &[rel_u32(C0, FIRST_LOCAL), 0]),
        ("call_callee", 34, &[0, 0, 0]),
    ];
    for &(name, code, ops) in cases {
        let dxbc = cs_dxbc_from_bitcode(build_cs_bitcode(1, |bw| {
            bw.unabbrev(code, ops);
            bw.unabbrev(10, &[]);
        }));
        expect_malformed(
            name,
            compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None),
        );
    }
}

#[test]
fn fwdref_invalid_type_id_rejected() {
    let bad = 999u64;
    let cases: &[(&str, u64, &[u64])] = &[
        ("binop_lhs", 2, &[0, bad, rel_u32(C0, FIRST_LOCAL), 0]),
        ("cast_val", 3, &[0, bad, TY_F32, 6]),
        ("cmp2_lhs", 28, &[0, bad, rel_u32(C0, FIRST_LOCAL), 32]),
        (
            "vselect_tval",
            29,
            &[
                0,
                bad,
                rel_u32(C0, FIRST_LOCAL),
                rel_u32(C_TRUE, FIRST_LOCAL),
            ],
        ),
        (
            "vselect_cond",
            29,
            &[rel_u32(C1, FIRST_LOCAL), rel_u32(C0, FIRST_LOCAL), 0, bad],
        ),
        (
            "gep_ptr",
            43,
            &[1, TY_ARR4_I32, 0, bad, rel_u32(C0, FIRST_LOCAL)],
        ),
        (
            "gep_idx",
            43,
            &[1, TY_ARR4_I32, rel_u32(C0, FIRST_LOCAL), 0, bad],
        ),
        ("load_ptr", 20, &[0, bad, 0, 0]),
        ("store_ptr", 44, &[0, bad, rel_u32(C0, FIRST_LOCAL), 0, 0]),
        ("store_val", 44, &[rel_u32(C0, FIRST_LOCAL), 0, bad, 0, 0]),
        ("call_callee", 34, &[0, 0, 0, bad]),
    ];
    for &(name, code, ops) in cases {
        let dxbc = cs_dxbc_from_bitcode(build_cs_bitcode(1, |bw| {
            bw.unabbrev(code, ops);
            bw.unabbrev(10, &[]);
        }));
        expect_malformed(
            name,
            compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None),
        );
    }
}

#[test]
fn fwdref_rel_encoding_above_u32_max_rejected() {
    let over_u32 = 1u64 << 32;
    let cases: &[(&str, u64, &[u64])] = &[
        ("binop_rhs", 2, &[rel_u32(C0, FIRST_LOCAL), over_u32, 0]),
        ("cmp2_rhs", 28, &[rel_u32(C0, FIRST_LOCAL), over_u32, 32]),
        (
            "vselect_fval",
            29,
            &[
                rel_u32(C1, FIRST_LOCAL),
                over_u32,
                rel_u32(C_TRUE, FIRST_LOCAL),
            ],
        ),
        (
            "store_old_val",
            24,
            &[rel_u32(C0, FIRST_LOCAL), over_u32, 0, 0],
        ),
        (
            "call_arg",
            34,
            &[
                0,
                0,
                rel_u32(FN_TID, FIRST_LOCAL),
                rel_u32(C93, FIRST_LOCAL),
                over_u32,
            ],
        ),
        ("br_cond", 11, &[0, 0, over_u32]),
        ("ret_val", 10, &[TY_I32, over_u32]),
        ("switch_cond", 12, &[TY_I32, over_u32, 0]),
        (
            "atomicrmw_val",
            38,
            &[rel_u32(C0, FIRST_LOCAL), over_u32, 0, 0, 0, 0],
        ),
    ];
    for &(name, code, ops) in cases {
        let dxbc = cs_dxbc_from_bitcode(build_cs_bitcode(1, |bw| {
            bw.unabbrev(code, ops);
            if code != 10 && code != 11 && code != 12 {
                bw.unabbrev(10, &[]);
            }
        }));
        expect_malformed(
            name,
            compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None),
        );
    }
}

#[test]
fn fwdref_unresolved_after_func_end_rejected() {
    let bad_fwd = rel_u32(FIRST_LOCAL + 99, FIRST_LOCAL);
    let cases: &[(&str, u64, &[u64])] = &[
        (
            "binop_lhs",
            2,
            &[bad_fwd, TY_I32, rel_u32(C0, FIRST_LOCAL), 0],
        ),
        ("load_ptr", 20, &[bad_fwd, TY_PTR_I32, 0, 0]),
        (
            "store_ptr",
            44,
            &[bad_fwd, TY_PTR_I32, rel_u32(C0, FIRST_LOCAL), 0, 0],
        ),
        ("br_cond", 11, &[0, 0, bad_fwd]),
        ("switch_cond", 12, &[TY_I32, bad_fwd, 0]),
        ("ret_val", 10, &[TY_I32, bad_fwd]),
        (
            "atomicrmw_ptr",
            38,
            &[bad_fwd, TY_PTR_I32, rel_u32(C0, FIRST_LOCAL), 0, 0, 0, 0],
        ),
    ];
    for &(name, code, ops) in cases {
        let dxbc = cs_dxbc_from_bitcode(build_cs_bitcode(1, |bw| {
            bw.unabbrev(code, ops);
            if code != 10 && code != 11 && code != 12 {
                bw.unabbrev(10, &[]);
            }
        }));
        expect_malformed(
            name,
            compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None),
        );
    }
}

#[test]
fn fwdref_switch_cond_type_mismatch_rejected() {
    // bb0 -> bb2 (defines i1) -> bb1 (switch expecting i32)
    let dxbc = cs_dxbc_from_bitcode(build_cs_bitcode(4, |bw| {
        let mut nv = FIRST_LOCAL;
        let tid = emit_tid(bw, &mut nv);
        bw.unabbrev(11, &[2]); // br bb2

        let v_i1 = nv;
        bw.unabbrev(12, &[TY_I32, rel_u32(v_i1, nv), 3]);

        bw.unabbrev(28, &[rel_u32(tid, nv), rel_u32(C0, nv), 32]); // i1
        bw.unabbrev(11, &[1]);

        bw.unabbrev(10, &[]);
    }));
    assert!(matches!(
        compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None),
        Err(ShaderBridgeError::Malformed(
            "DXIL switch condition type mismatch"
        ))
    ));
}

#[test]
fn fwdref_non_dominating_block_rejected_at_emit() {
    // CFG: bb0 -> {bb1, bb2}; bb1 uses value defined in bb2 (sibling, NOT dominating!).
    // Parser succeeds (v_b < val_types.len()), emitter fails closed.
    let dxbc = cs_dxbc_from_bitcode(build_cs_bitcode(3, |bw| {
        let mut nv = FIRST_LOCAL;
        let tid = emit_tid(bw, &mut nv);
        let cond = nv;
        bw.unabbrev(28, &[rel_u32(tid, nv), rel_u32(C0, nv), 32]);
        nv += 1;
        bw.unabbrev(11, &[1, 2, rel_u32(cond, nv)]);

        // bb1: uses v_b defined in sibling bb2
        let v_b = nv + 1;
        bw.unabbrev(2, &[rel_u32(v_b, nv), TY_I32, rel_u32(C1, nv), 0]);
        nv += 1;
        bw.unabbrev(10, &[]);

        // bb2: defines v_b
        assert_eq!(nv, v_b);
        bw.unabbrev(2, &[rel_u32(tid, nv), rel_u32(C2, nv), 0]);
        bw.unabbrev(10, &[]);
    }));
    let res = compile_dxil_to_spirv(&dxbc, ShaderStage::Compute, None);
    assert!(
        matches!(
            res,
            Err(ShaderBridgeError::Malformed("unresolved DXIL SSA value"))
        ),
        "expected unresolved DXIL SSA value, got {res:?}"
    );
}
